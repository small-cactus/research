from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.precision_transformer_internal import PPTransformerLM as BasePPTransformerLM, PPConfig


@dataclass
class PPHybridGateConfig(PPConfig):
    # Gate driven by token-level surprise (NLL)
    nll_lam: float = 0.05
    nll_k_g: float = 1.0
    nll_delta_e_scale: float = 1.0
    # Combine internal error and token-level error
    w_internal: float = 0.5
    w_token: float = 0.5


def _causal_ema_scan(x: torch.Tensor, lam: float, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    B, T, _ = x.shape
    y = torch.zeros_like(x)
    prev = torch.zeros((B, 1, 1), device=x.device, dtype=x.dtype) if x0 is None else x0
    for t in range(T):
        prev = (1.0 - lam) * prev + lam * x[:, t:t+1, :]
        y[:, t:t+1, :] = prev
    return y


class PPTransformerLMHybridGate(nn.Module):
    """
    Hybrid gate: combine internal update error with token-level surprise.
    - Gate G_seq from NLL diff
    - Error energy e(t) from weighted sum of internal e and NLL diff
    """
    def __init__(self, cfg: PPHybridGateConfig):
        super().__init__()
        self.cfg = cfg
        self.base = BasePPTransformerLM(cfg)
        self.base.cfg.use_delta_e = True

    def _extract_internal_e(self, aux: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        # Use layer0 attn/MLP error if available
        attn_e = aux.get("layer0_attn_e")
        mlp_e = aux.get("layer0_mlp_e")
        if attn_e is None and mlp_e is None:
            return None
        if attn_e is None:
            return mlp_e
        if mlp_e is None:
            return attn_e
        return 0.5 * (attn_e + mlp_e)

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        **_: Dict
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Pass 1: get logits + internal e
        logits1, aux1 = self.base(idx, return_aux=True, return_full_states=True)

        # NLL-based gate
        logp = F.log_softmax(logits1, dim=-1)
        tgt = idx[:, 1:]
        logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        nll = -logp_next
        nll_seq = torch.zeros((idx.size(0), idx.size(1), 1), device=idx.device, dtype=logp.dtype)
        nll_seq[:, 1:, 0] = nll

        bar = _causal_ema_scan(nll_seq, self.cfg.nll_lam)
        g = nll_seq - bar
        G_seq = torch.sigmoid(self.cfg.nll_k_g * g).detach()
        nll_delta = (torch.abs(g) * self.cfg.nll_delta_e_scale)

        internal_e = self._extract_internal_e(aux1)
        if internal_e is None:
            delta_e_seq = nll_delta
        else:
            delta_e_seq = (self.cfg.w_internal * internal_e + self.cfg.w_token * nll_delta)
        delta_e_seq = delta_e_seq.detach()

        # Pass 2: use hybrid gate + hybrid error
        logits, aux = self.base(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            gate_override=G_seq,
            delta_e_override=delta_e_seq,
        )
        return logits, aux
