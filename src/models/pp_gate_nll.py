from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Tuple

import torch


@dataclass
class NLLGateConfig:
    lam_delta: float = 0.05
    k_g: float = 1.0
    delta_e_scale: float = 1.0


def _causal_ema_scan(x: torch.Tensor, lam: float, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    B, T, _ = x.shape
    y = torch.zeros_like(x)
    prev = torch.zeros((B, 1, 1), device=x.device, dtype=x.dtype) if x0 is None else x0
    for t in range(T):
        prev = (1.0 - lam) * prev + lam * x[:, t:t+1, :]
        y[:, t:t+1, :] = prev
    return y


def build_nll_gate(nll_seq: torch.Tensor, cfg: NLLGateConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    # nll_seq: [B,T,1]
    bar = _causal_ema_scan(nll_seq, cfg.lam_delta)
    g = nll_seq - bar
    G_seq = torch.sigmoid(cfg.k_g * g)
    delta_e_seq = torch.abs(g) * cfg.delta_e_scale
    return G_seq, delta_e_seq
