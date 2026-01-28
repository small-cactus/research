from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.precision_transformer_internal import PPTransformerLM as BasePPTransformerLM, PPConfig


@dataclass
class PPTokenGateConfig(PPConfig):
    # Gate driven by token-level surprise (NLL)
    nll_lam: float = 0.05
    nll_k_g: float = 1.0
    nll_delta_e_scale: float = 1.0


def _causal_ema_scan(x: torch.Tensor, lam: float, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    B, T, _ = x.shape
    y = torch.zeros_like(x)
    prev = torch.zeros((B, 1, 1), device=x.device, dtype=x.dtype) if x0 is None else x0
    for t in range(T):
        prev = (1.0 - lam) * prev + lam * x[:, t:t+1, :]
        y[:, t:t+1, :] = prev
    return y


class PPTransformerLMTokenGate(nn.Module):
    """
    Wrapper around PPTransformerLM that drives the adaptive gate with
    token-level surprise (NLL) instead of internal update error.
    """
    def __init__(self, cfg: PPTokenGateConfig):
        super().__init__()
        self.cfg = cfg
        self.base = BasePPTransformerLM(cfg)
        # Ensure base uses external delta_e when provided
        self.base.cfg.use_delta_e = True

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        **_: Dict
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Pass 1: get logits for NLL-based gate
        logits1, _ = self.base(idx, return_aux=False, return_full_states=False)
        logp = F.log_softmax(logits1, dim=-1)
        tgt = idx[:, 1:]
        logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        nll = -logp_next
        nll_seq = torch.zeros((idx.size(0), idx.size(1), 1), device=idx.device, dtype=logp.dtype)
        nll_seq[:, 1:, 0] = nll

        bar = _causal_ema_scan(nll_seq, self.cfg.nll_lam)
        g = nll_seq - bar
        G_seq = torch.sigmoid(self.cfg.nll_k_g * g).detach()
        delta_e_seq = (torch.abs(g) * self.cfg.nll_delta_e_scale).detach()

        # Pass 2: run with gate override
        logits, aux = self.base(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            gate_override=G_seq,
            delta_e_override=delta_e_seq,
        )
        return logits, aux
