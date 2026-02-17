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
# Helper to disable compilation for recurrent loops (forces graph break)
def _disable_compile(fn):
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
        return torch.compiler.disable(fn)
    elif hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
        return torch._dynamo.disable(fn)
    return fn

def _causal_ema_scan(x: torch.Tensor, lam: float, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Parallel causal EMA scan using log-time associative scan (Hillis-Steele).
    y[t] = (1-lam)*y[t-1] + lam*x[t]
    """
    B, T, D = x.shape
    alpha = 1.0 - lam
    
    # Base term: lam * x[t]
    y = lam * x
    
    # Perform parallel scan with doubling
    cur_alpha = alpha
    t_step = 1
    while t_step < T:
        y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        cur_alpha = cur_alpha * cur_alpha
        t_step *= 2
        
    if x0 is not None:
        t_idx = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        decay = torch.pow(alpha, t_idx)
        y = y + decay * x0
        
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
