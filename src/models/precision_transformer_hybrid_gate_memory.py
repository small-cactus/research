"""Perturbation A: Persistent-Memory Hybrid Gate.

Adds `n_memory_tokens` learnable memory tokens that are prepended to the
attention context.  They participate in self-attention (giving every real
token extra persistent places to read/write) but are *stripped* before
computing logits/loss, so the output shape is unchanged from the baseline
hybrid gate.

Nothing else is changed — TD, router, and signal combination work exactly
as in the baseline ``PPTransformerLMHybridGate``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.precision_transformer_hybrid_gate import (
    PPHybridGateConfig,
    PPTransformerLMHybridGate,
)


@dataclass
class PPHybridGateMemoryConfig(PPHybridGateConfig):
    """Extends the baseline config with the number of persistent memory tokens."""
    n_memory_tokens: int = 4


def _extend_override(
    override: Optional[torch.Tensor],
    B: int, M: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Extend a [B, T, ...] tensor to [B, M+T, ...] with neutral-gate padding."""
    if override is None:
        return None
    if isinstance(override, (list, tuple)):
        return [_extend_override(v, B, M, device) for v in override]
    if not isinstance(override, torch.Tensor):
        return override
    if override.dim() < 2:
        return override
    pad_shape = list(override.shape)
    pad_shape[1] = M
    pad = torch.full(pad_shape, 0.5, device=device, dtype=override.dtype)
    return torch.cat([pad, override], dim=1)


def _extend_delta_override(
    override: Optional[Any],
    B: int, M: int,
    device: torch.device,
) -> Optional[Any]:
    """Extend delta_e_override (tensor, list, or dict) to M+T length."""
    if override is None:
        return None
    if isinstance(override, dict):
        return {k: _extend_delta_override(v, B, M, device) for k, v in override.items()}
    if isinstance(override, (list, tuple)):
        return [_extend_delta_override(v, B, M, device) for v in override]
    if isinstance(override, torch.Tensor):
        return _extend_override(override, B, M, device)
    return override


def _strip_aux(aux: Dict[str, torch.Tensor], M: int) -> Dict[str, torch.Tensor]:
    """Strip the first M positions from all ≥2-D tensors in aux."""
    out: Dict[str, torch.Tensor] = {}
    for k, v in aux.items():
        if isinstance(v, torch.Tensor) and v.dim() >= 2 and v.shape[1] > M:
            out[k] = v[:, M:]
        else:
            out[k] = v
    return out


class PPTransformerLMHybridGateMemory(PPTransformerLMHybridGate):
    """Hybrid-gate model with persistent memory tokens.

    The key trick: we inflate ``cfg.max_seq_len`` by ``n_memory_tokens``
    **before** the parent ``__init__`` allocates position embeddings.
    Then every forward call prepends M dummy tokens (ID 0) to the input,
    runs the full hybrid-gate pipeline on the extended sequence, and
    strips the first M positions from all outputs so the external
    interface is identical to the baseline.
    """

    def __init__(self, cfg: PPHybridGateMemoryConfig):
        # Inflate max_seq_len so that the base pos_emb table is big enough
        # to accommodate M extra memory positions.
        self._user_max_seq_len = cfg.max_seq_len
        self._n_memory = cfg.n_memory_tokens
        cfg = copy.copy(cfg)
        cfg.max_seq_len = cfg.max_seq_len + cfg.n_memory_tokens
        super().__init__(cfg)

    # ------------------------------------------------------------------
    # Override forward to inject and strip memory tokens
    # ------------------------------------------------------------------
    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        return_td_loss: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        M = self._n_memory

        # Prepend M dummy token IDs (0) — these get their own learned
        # tok_emb + pos_emb vectors that serve as the persistent memory.
        mem_pad = torch.zeros(B, M, dtype=idx.dtype, device=idx.device)
        idx_ext = torch.cat([mem_pad, idx], dim=1)  # [B, M+T]

        # Run the normal hybrid-gate forward on the extended sequence.
        logits_ext, aux_ext = super().forward(
            idx_ext,
            return_aux=return_aux,
            return_full_states=return_full_states,
            return_td_loss=return_td_loss,
            **kwargs,
        )

        # Strip memory positions from logits → [B, T, V]
        logits = logits_ext[:, M:, :].contiguous()

        # Strip memory positions from aux tensors
        aux = _strip_aux(aux_ext, M)

        return logits, aux

