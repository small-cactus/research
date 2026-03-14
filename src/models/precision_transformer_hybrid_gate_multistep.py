"""Perturbation B: Multi-Step Prediction Hybrid Gate.

Adds auxiliary cross-entropy losses at longer horizons (h=2 and h=4, by
default) to the standard next-token objective.  The richer learning signal
encourages internal representations that capture longer-range structure.

The auxiliary head *reuses the existing LM head weights* — no extra
parameters.  The multi-step loss is stored in ``aux["multistep_loss"]``
so that ``train.py`` can weight and add it to the primary loss.

At evaluation time (``return_aux=False``), the multi-step head is skipped,
so there is zero overhead.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.precision_transformer_hybrid_gate import (
    PPHybridGateConfig,
    PPTransformerLMHybridGate,
)


@dataclass
class PPHybridGateMultistepConfig(PPHybridGateConfig):
    """Extends the baseline config with multi-step prediction settings."""
    multistep_aux_weight: float = 0.1
    multistep_horizons: List[int] = field(default_factory=lambda: [2, 4])


class PPTransformerLMHybridGateMultistep(PPTransformerLMHybridGate):
    """Hybrid-gate model with multi-step prediction auxiliary losses.

    During training, after the normal hybrid-gate forward pass produces
    logits, this model computes cross-entropy against target tokens at
    horizons h=2 and h=4 (configurable).  The auxiliary loss is returned
    in ``aux["multistep_loss"]`` for ``train.py`` to add to the primary
    CE loss.

    The model reuses the existing LM head (``self.base.lm_head``) for all
    horizons — no additional parameters are introduced.
    """

    def __init__(self, cfg: PPHybridGateMultistepConfig):
        super().__init__(cfg)

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        return_td_loss: bool = False,
        compute_multistep: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Run the full baseline hybrid-gate forward.
        logits, aux = super().forward(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            return_td_loss=return_td_loss,
            **kwargs,
        )

        # Compute multi-step auxiliary losses during training.
        if compute_multistep and self.training:
            ms_loss = self._compute_multistep_loss(logits, idx)
            aux = dict(aux)  # make mutable copy if not already
            aux["multistep_loss"] = ms_loss

        return logits, aux

    def _compute_multistep_loss(
        self,
        logits: torch.Tensor,
        idx: torch.Tensor,
    ) -> torch.Tensor:
        """Compute average CE loss for targets at each configured horizon.

        For horizon h, the target at position t is ``idx[:, t+h]``.  The
        logits at position t predict that future token.  Only positions
        where the target is available (t + h < T) are included.
        """
        B, T, V = logits.shape
        total_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        n_horizons = 0

        for h in self.cfg.multistep_horizons:
            if h >= T:
                continue
            # Logits at positions [0 … T-h-1] predict token at [h … T-1].
            pred = logits[:, :T - h, :]        # [B, T-h, V]
            tgt = idx[:, h:]                   # [B, T-h]
            loss_h = F.cross_entropy(
                pred.reshape(-1, V),
                tgt.reshape(-1),
            )
            total_loss = total_loss + loss_h
            n_horizons += 1

        if n_horizons > 0:
            total_loss = total_loss / n_horizons

        return total_loss
