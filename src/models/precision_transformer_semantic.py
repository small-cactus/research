from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os

import numpy as np
import torch
import torch.nn as nn

from src.models.precision_transformer_internal import PPConfig
from src.models.precision_transformer_internal import PPTransformerLM as BasePPTransformerLM


@dataclass
class PPSemanticConfig(PPConfig):
    # Reuse existing CLI-tunable gate scalars.
    nll_lam: float = 0.05
    nll_k_g: float = 2.0
    nll_delta_e_scale: float = 1.0

    # Winning semantic signal settings (ground-truth-selected pca_subspace).
    semantic_eps: float = 1e-8
    semantic_basis_path: str = "outputs/semantic_basis_winner.npy"
    semantic_basis_rank: int = 8
    semantic_use_lagged_centering: bool = True
    semantic_use_zscore: bool = True


def _causal_ema_scan(x: torch.Tensor, lam: float, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Parallel causal EMA scan over sequence length.
    y[t] = (1-lam)*y[t-1] + lam*x[t]
    """
    _, T, _ = x.shape
    alpha = 1.0 - lam
    y = lam * x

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


class PPTransformerLMSemantic(nn.Module):
    """
    Two-pass semantic controller using tested PCA-subspace score:
    score_l(t) = || U_l(t) B ||_2
    where U_l(t) is layer-l residual write and B is an offline-selected
    low-rank semantic basis (from benchmark).
    """

    def __init__(self, cfg: PPSemanticConfig):
        super().__init__()
        self.cfg = cfg
        self.base = BasePPTransformerLM(cfg)
        self.base.cfg.use_delta_e = True
        self.register_buffer("semantic_basis", self._load_or_build_basis(cfg), persistent=False)

    def _load_or_build_basis(self, cfg: PPSemanticConfig) -> torch.Tensor:
        d = int(cfg.d_model)
        r = max(1, int(cfg.semantic_basis_rank))
        basis = None

        p = cfg.semantic_basis_path
        if p and os.path.exists(p):
            try:
                arr = np.load(p)
                if arr.ndim == 1:
                    arr = arr[:, None]
                if arr.ndim == 2 and arr.shape[0] == d:
                    basis = torch.from_numpy(arr.astype(np.float32))
            except Exception:
                basis = None

        if basis is None:
            # Deterministic fallback: top-r right singular vectors of token embedding.
            with torch.no_grad():
                w = self.base.tok_emb.weight.detach().float()  # [V,D]
                _, _, vh = torch.linalg.svd(w, full_matrices=False)
                basis = vh[: min(r, vh.shape[0]), :].T.contiguous()

        # Orthonormalize columns.
        q, _ = torch.linalg.qr(basis, mode="reduced")
        if q.shape[1] > r:
            q = q[:, :r]
        return q

    def _collect_updates(
        self,
        idx: torch.Tensor,
    ) -> List[torch.Tensor]:
        blocks = self.base.blocks
        n_layers = len(blocks)
        pre_inputs: List[Optional[torch.Tensor]] = [None] * n_layers
        updates: List[Optional[torch.Tensor]] = [None] * n_layers

        handles = []
        for li, blk in enumerate(blocks):
            def _mk_pre(i):
                def _pre_hook(module, inputs):
                    pre_inputs[i] = inputs[0].detach()
                    return None
                return _pre_hook

            def _mk_post(i):
                def _post_hook(module, inputs, output):
                    x_in = pre_inputs[i]
                    if x_in is None:
                        return None
                    x_out = output[0] if isinstance(output, tuple) else output
                    x_out = x_out.detach()
                    updates[i] = x_out - x_in
                    return None
                return _post_hook

            handles.append(blk.register_forward_pre_hook(_mk_pre(li)))
            handles.append(blk.register_forward_hook(_mk_post(li)))

        try:
            with torch.no_grad():
                _ = self.base(idx, return_aux=False, return_full_states=False)
        finally:
            for h in handles:
                h.remove()

        out: List[torch.Tensor] = []
        for u in updates:
            if u is None:
                B, T = idx.shape
                out.append(torch.zeros((B, T, self.cfg.d_model), device=idx.device, dtype=self.base.tok_emb.weight.dtype))
            else:
                out.append(u)
        return out

    def _build_semantic_controls(
        self,
        updates: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], Dict[str, torch.Tensor]]:
        eps = float(self.cfg.semantic_eps)
        gates: List[torch.Tensor] = []
        deltas: List[torch.Tensor] = []

        all_scores = []
        all_centered = []
        all_normed = []
        all_active = []

        for u in updates:
            Bmat = self.semantic_basis.to(device=u.device, dtype=u.dtype)  # [D,r]
            # score = ||u B||_2, shape [B,T,1]
            z = torch.matmul(u, Bmat)
            score = torch.sqrt(torch.clamp((z * z).sum(dim=-1, keepdim=True), min=eps))
            bar = _causal_ema_scan(score, self.cfg.nll_lam)  # includes current step
            if self.cfg.semantic_use_lagged_centering:
                # Control at t should compare to baseline up to t-1.
                bar_prev = torch.cat([bar[:, :1, :], bar[:, :-1, :]], dim=1)
                centered = score - bar_prev
            else:
                centered = score - bar

            if self.cfg.semantic_use_zscore:
                var = _causal_ema_scan(centered * centered, self.cfg.nll_lam)
                normed = centered / torch.sqrt(torch.clamp(var, min=eps))
            else:
                normed = centered

            gate = torch.sigmoid(float(self.cfg.nll_k_g) * normed).detach()
            delta = torch.relu(normed) * float(self.cfg.nll_delta_e_scale)
            delta = delta.detach()

            gates.append(gate)
            deltas.append(delta)
            all_scores.append(score)
            all_centered.append(centered)
            all_normed.append(normed)
            all_active.append((delta > 0).float())

        score_cat = torch.cat(all_scores, dim=1)
        centered_cat = torch.cat(all_centered, dim=1)
        normed_cat = torch.cat(all_normed, dim=1)
        active_cat = torch.cat(all_active, dim=1)

        stats = {
            "semantic_signal_mean": score_cat.mean().detach(),
            "semantic_signal_std": score_cat.std(unbiased=False).detach(),
            "semantic_centered_mean": centered_cat.mean().detach(),
            "semantic_centered_std": centered_cat.std(unbiased=False).detach(),
            "semantic_normed_mean": normed_cat.mean().detach(),
            "semantic_normed_std": normed_cat.std(unbiased=False).detach(),
            "semantic_active_frac": active_cat.mean().detach(),
            # Ground-truth-selected control uses normalized surprise over semantic score.
            "semantic_meaning_score": torch.relu(normed_cat).mean().detach(),
        }
        return gates, deltas, stats

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        gate_override: Optional[torch.Tensor] = None,
        delta_e_override: Optional[torch.Tensor] = None,
        **_: Dict,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        need_auto = isinstance(gate_override, type(None)) or isinstance(delta_e_override, type(None))
        semantic_stats: Dict[str, torch.Tensor] = {}

        if need_auto:
            with torch.no_grad():
                updates = self._collect_updates(idx)
                auto_gate, auto_delta_e, semantic_stats = self._build_semantic_controls(updates)
            gate = auto_gate if gate_override is None else gate_override
            delta_e = auto_delta_e if delta_e_override is None else delta_e_override
        else:
            gate = gate_override
            delta_e = delta_e_override

        logits, aux = self.base(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            gate_override=gate,
            delta_e_override=delta_e,
        )

        if return_aux and semantic_stats:
            aux = dict(aux)
            aux.update(semantic_stats)
            if return_full_states:
                if isinstance(gate, list):
                    for li, g in enumerate(gate):
                        aux[f"semantic_gate_layer{li}"] = g.detach()
                if isinstance(delta_e, list):
                    for li, de in enumerate(delta_e):
                        aux[f"semantic_delta_e_layer{li}"] = de.detach()
        return logits, aux
