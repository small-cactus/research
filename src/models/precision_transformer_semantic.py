from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.precision_transformer_internal import PPConfig
from src.models.precision_transformer_internal import PPTransformerLM as BasePPTransformerLM


@dataclass
class PPSemanticConfig(PPConfig):
    # Score shaping.
    nll_lam: float = 0.05
    nll_k_g: float = 2.0
    nll_delta_e_scale: float = 1.0
    semantic_eps: float = 1e-8

    # Local basis (per-layer) settings.
    semantic_basis_path: str = "outputs/semantic_basis_winner.npy"
    semantic_basis_rank: int = 8
    semantic_cov_ema: float = 0.05
    semantic_basis_update_interval: int = 16

    # Control settings.
    semantic_component_only: bool = True
    semantic_k_alpha: float = 0.20  # eta in K <- K0 - eta * slope
    semantic_rest_enable: bool = False
    semantic_rest_k_alpha: float = 0.10
    semantic_rest_band: float = 0.10
    semantic_use_lagged_centering: bool = True
    semantic_use_zscore: bool = True

    # Objective-aligned slope probe (finite-difference dL/dK).
    semantic_probe_enable: bool = True
    semantic_probe_interval: int = 1
    semantic_probe_layers: str = "3"
    semantic_probe_delta: float = 0.10
    semantic_probe_leverage_q: float = 0.70
    semantic_probe_batch_size: int = 0  # 0 => use full batch for probe passes
    semantic_slope_tau: float = 0.02
    semantic_slope_step_clip: float = 0.25
    semantic_objective_mode: str = "mi_kl"  # nll | pseudo | mi_kl
    semantic_probe_kl_lam: float = 0.25


def _causal_ema_scan(x: torch.Tensor, lam: float) -> torch.Tensor:
    _, T, _ = x.shape
    alpha = 1.0 - lam
    y = lam * x
    cur_alpha = alpha
    t_step = 1
    while t_step < T:
        y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        cur_alpha = cur_alpha * cur_alpha
        t_step *= 2
    return y


class PPTransformerLMSemantic(nn.Module):
    """
    Objective-aligned semantic controller:
    - Local per-layer bases from this model's own innovation statistics.
    - Score built from innovation d=(u-u_hat), not fused residual writes.
    - Optional sign probe uses entropy+KL surrogate to decide direction.
    - Control acts only on projected semantic component in fusion.
    """

    def __init__(self, cfg: PPSemanticConfig):
        super().__init__()
        self.cfg = cfg
        self.base = BasePPTransformerLM(cfg)
        self.base.cfg.use_delta_e = True

        L = int(cfg.n_layers)
        D = int(cfg.d_model)
        R = max(1, int(cfg.semantic_basis_rank))

        init_basis = self._load_or_build_shared_basis(cfg, D, R)  # [D,R]
        init_basis = init_basis.float()
        init_basis = torch.linalg.qr(init_basis, mode="reduced")[0][:, :R]
        basis_stack = init_basis.unsqueeze(0).repeat(L, 1, 1).contiguous()  # [L,D,R]
        cov_stack = torch.eye(D, dtype=torch.float32).unsqueeze(0).repeat(L, 1, 1) * 1e-4  # [L,D,D]

        self.register_buffer("semantic_basis_stack", basis_stack, persistent=False)
        self.register_buffer("semantic_cov_stack", cov_stack, persistent=False)
        self.register_buffer("semantic_step", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("semantic_forward_step", torch.zeros((), dtype=torch.long), persistent=False)

    def _load_or_build_shared_basis(self, cfg: PPSemanticConfig, d: int, r: int) -> torch.Tensor:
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

        with torch.no_grad():
            w = self.base.tok_emb.weight.detach().float()  # [V,D]
            _, _, vh = torch.linalg.svd(w, full_matrices=False)
            svd_basis = vh[: min(max(r, 1), vh.shape[0]), :].T.contiguous()  # [D,<=r]
            if basis is None:
                basis = svd_basis
            else:
                basis = basis.float()
                if basis.dim() == 1:
                    basis = basis[:, None]
                if basis.shape[1] < r:
                    merged = torch.cat([basis, svd_basis], dim=1)
                    basis = torch.linalg.qr(merged, mode="reduced")[0][:, :r]
                else:
                    basis = basis[:, :r]
        return basis

    def _parse_probe_layers(self) -> List[int]:
        s = str(self.cfg.semantic_probe_layers).strip()
        if not s:
            return []
        out: List[int] = []
        for tok in s.split(","):
            tok = tok.strip()
            if tok == "":
                continue
            try:
                out.append(int(tok))
            except Exception:
                continue
        L = int(self.cfg.n_layers)
        return [i for i in out if 0 <= i < L]

    def _get_layer_basis_list(self, device: torch.device, dtype: torch.dtype) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for li in range(self.semantic_basis_stack.shape[0]):
            # geqrf/qr is not implemented for bf16 on CUDA, so orthonormalize in fp32.
            b = self.semantic_basis_stack[li].to(device=device, dtype=torch.float32)
            b = torch.linalg.qr(b, mode="reduced")[0]
            if dtype != torch.float32:
                b = b.to(dtype=dtype)
            out.append(b)
        return out

    def _extract_first_pass(
        self, idx: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], List[torch.Tensor], List[Dict[str, torch.Tensor]]]:
        logits0, aux0 = self.base(
            idx,
            return_aux=True,
            return_full_states=False,
            return_innovation=True,
        )
        L = int(self.cfg.n_layers)
        innovations: List[torch.Tensor] = []
        k_base: List[Dict[str, torch.Tensor]] = []
        for li in range(L):
            d_attn = aux0.get(f"layer{li}_attn_d")
            d_mlp = aux0.get(f"layer{li}_mlp_d")
            k_attn = aux0.get(f"layer{li}_attn_K")
            k_mlp = aux0.get(f"layer{li}_mlp_K")
            if d_attn is None or d_mlp is None or k_attn is None or k_mlp is None:
                raise RuntimeError("first-pass innovation/K traces missing; ensure return_innovation is enabled")
            innovations.append(0.5 * (d_attn + d_mlp))
            k_base.append({"attn": k_attn, "mlp": k_mlp})
        return logits0, aux0, innovations, k_base

    def _update_local_bases(self, innovations: List[torch.Tensor]) -> None:
        # Keep dynamic basis updates out of torch.compile graphs.
        try:
            if hasattr(torch, "compiler") and torch.compiler.is_compiling():
                return
        except Exception:
            try:
                if torch._dynamo.is_compiling():
                    return
            except Exception:
                pass

        beta = float(self.cfg.semantic_cov_ema)
        interval = max(1, int(self.cfg.semantic_basis_update_interval))
        self.semantic_step = self.semantic_step + 1
        do_update = bool(int(self.semantic_step.item()) % interval == 0)

        with torch.no_grad():
            for li, d_seq in enumerate(innovations):
                x = d_seq[:, -1, :].detach().float()  # [B,D]
                x = x - x.mean(dim=0, keepdim=True)
                cov_batch = (x.transpose(0, 1) @ x) / max(float(x.shape[0]), 1.0)  # [D,D]
                cov_old = self.semantic_cov_stack[li]
                self.semantic_cov_stack[li] = (1.0 - beta) * cov_old + beta * cov_batch

                if do_update:
                    evals, evecs = torch.linalg.eigh(self.semantic_cov_stack[li])
                    r = self.semantic_basis_stack.shape[-1]
                    idx = torch.argsort(evals, descending=True)[:r]
                    b = evecs[:, idx]
                    b = torch.linalg.qr(b, mode="reduced")[0][:, :r]
                    self.semantic_basis_stack[li].copy_(b)

    def _driver_from_innovation(self, d_seq: torch.Tensor, basis: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        eps = float(self.cfg.semantic_eps)
        z = torch.matmul(d_seq, basis)  # [B,T,r]
        score = torch.sqrt(torch.clamp((z * z).sum(dim=-1, keepdim=True), min=eps))  # [B,T,1]
        bar = _causal_ema_scan(score, float(self.cfg.nll_lam))
        if self.cfg.semantic_use_lagged_centering:
            bar_prev = torch.cat([bar[:, :1, :], bar[:, :-1, :]], dim=1)
            centered = score - bar_prev
        else:
            centered = score - bar
        if self.cfg.semantic_use_zscore:
            var = _causal_ema_scan(centered * centered, float(self.cfg.nll_lam))
            normed = centered / torch.sqrt(torch.clamp(var, min=eps))
        else:
            normed = centered
        # Bounded magnitude to avoid exploding K updates.
        h = torch.tanh(normed)
        stats = {
            "score_mean": score.mean().detach(),
            "score_std": score.std(unbiased=False).detach(),
            "centered_mean": centered.mean().detach(),
            "centered_std": centered.std(unbiased=False).detach(),
            "normed_mean": normed.mean().detach(),
            "normed_std": normed.std(unbiased=False).detach(),
            "h_mean": h.mean().detach(),
            "h_std": h.std(unbiased=False).detach(),
        }
        return h, stats

    def _objective_per_sample(self, logits: torch.Tensor, logits0: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        mode = str(self.cfg.semantic_objective_mode).strip().lower()
        if mode == "nll" and logits.shape[1] > 1 and idx.shape[1] > 1:
            # Teacher-forced objective.
            logp = F.log_softmax(logits[:, :-1, :], dim=-1)  # [B,T-1,V]
            tgt = idx[:, 1:].unsqueeze(-1)  # [B,T-1,1]
            nll = -logp.gather(dim=-1, index=tgt).squeeze(-1)  # [B,T-1]
            return nll.mean(dim=-1)  # [B]

        # Inference-safe pseudo / belief-only objectives.
        # Common terms on the last-token predictive distribution.
        lam = float(self.cfg.semantic_probe_kl_lam)
        logp = F.log_softmax(logits[:, -1, :], dim=-1)
        p = torch.exp(logp)
        logp0 = F.log_softmax(logits0[:, -1, :], dim=-1).detach()
        KL = (p * (logp - logp0)).sum(dim=-1)  # [B]

        if mode == "mi_kl":
            # No-ground-truth proxy from report2/report3:
            # maximize context-sensitive information I_model while keeping trust-region
            # to baseline belief (KL to p0). We minimize:
            # L = -KL(p || p_bar) + lam * KL(p || p0).
            if p.shape[0] > 1:
                p_bar = torch.clamp(p.mean(dim=0, keepdim=True).detach(), min=1e-9)
                info = (p * (logp - torch.log(p_bar))).sum(dim=-1)
                return -info + lam * KL
            # Batch-1 fallback uses pseudo target + trust penalty.

        # Pseudo objective:
        # L = -log pK(y*) + lambda * KL(pK || p0), y*=argmax(p0).
        y_star = torch.argmax(logp0, dim=-1, keepdim=True)
        nll_star = -logp.gather(dim=-1, index=y_star).squeeze(-1)  # [B]
        return nll_star + lam * KL

    def _build_k_overrides(
        self,
        idx: torch.Tensor,
        logits0: torch.Tensor,
        innovations: List[torch.Tensor],
        k_base: List[Dict[str, torch.Tensor]],
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[Dict[str, torch.Tensor]], List[torch.Tensor], Dict[str, torch.Tensor]]:
        device = idx.device
        dtype = logits0.dtype
        L = int(self.cfg.n_layers)
        eta_sem = float(self.cfg.semantic_k_alpha)
        eta_rest = float(self.cfg.semantic_rest_k_alpha)
        probe_delta = float(self.cfg.semantic_probe_delta)
        lev_q = float(self.cfg.semantic_probe_leverage_q)
        probe_batch_size = max(0, int(getattr(self.cfg, "semantic_probe_batch_size", 0)))
        slope_tau = float(self.cfg.semantic_slope_tau)
        step_clip = float(self.cfg.semantic_slope_step_clip)
        rest_band = max(0.0, float(self.cfg.semantic_rest_band))
        rest_enable = bool(self.cfg.semantic_rest_enable and self.cfg.semantic_component_only)
        probe_layers = set(self._parse_probe_layers())
        do_probe = bool(self.cfg.semantic_probe_enable and len(probe_layers) > 0)

        basis_list = self._get_layer_basis_list(device=device, dtype=dtype)
        k_target_sem: List[Dict[str, torch.Tensor]] = []
        k_target_rest: List[Dict[str, torch.Tensor]] = []
        stats: Dict[str, torch.Tensor] = {}

        # Precompute per-layer magnitude driver.
        h_layers: List[torch.Tensor] = []
        sem_ratio_means: List[torch.Tensor] = []
        for li in range(L):
            h, st = self._driver_from_innovation(innovations[li], basis_list[li])
            h_layers.append(h)
            d_seq = innovations[li]
            b = basis_list[li]
            z = torch.matmul(d_seq, b)
            d_sem = torch.matmul(z, b.transpose(0, 1))
            d_norm = torch.linalg.vector_norm(d_seq, dim=-1)
            d_sem_norm = torch.linalg.vector_norm(d_sem, dim=-1)
            ratio = d_sem_norm / (d_norm + 1e-9)
            sem_ratio_means.append(ratio.mean().detach())
            stats[f"semantic_layer{li}_score_mean"] = st["score_mean"]
            stats[f"semantic_layer{li}_score_std"] = st["score_std"]
            stats[f"semantic_layer{li}_normed_mean"] = st["normed_mean"]
            stats[f"semantic_layer{li}_normed_std"] = st["normed_std"]
            stats[f"semantic_layer{li}_sem_ratio_mean"] = ratio.mean().detach()
            stats[f"semantic_layer{li}_sem_ratio_median"] = ratio.median().detach()

        # Optional objective-aligned slope probe per selected layer.
        step_layers_sem: List[torch.Tensor] = []
        step_layers_rest: List[torch.Tensor] = []
        active_rates: List[torch.Tensor] = []
        for li in range(L):
            B, _, _ = h_layers[li].shape
            step_sem = torch.zeros((B, 1, 1), device=device, dtype=dtype)
            step_rest = torch.zeros((B, 1, 1), device=device, dtype=dtype)
            lev_mask = torch.ones((B, 1, 1), device=device, dtype=dtype)
            if do_probe and li in probe_layers:
                h = h_layers[li]  # [B,T,1], used for leverage only
                lev = h.abs().mean(dim=1, keepdim=True)  # [B,1,1]
                q = min(1.0, max(0.0, float(lev_q)))
                lev_thr = torch.quantile(lev.view(-1), q)
                lev_mask = (lev >= lev_thr).to(dtype=dtype)  # [B,1,1]
                probe_idx = torch.arange(B, device=device)
                if probe_batch_size > 0 and probe_batch_size < B:
                    lev_vec = lev.view(B)
                    probe_idx = torch.topk(lev_vec, k=probe_batch_size, largest=True, sorted=False).indices
                idx_probe = idx.index_select(0, probe_idx)
                logits0_probe = logits0.index_select(0, probe_idx)
                lev_mask_probe = lev_mask.index_select(0, probe_idx)
                k_base_probe = []
                for lj in range(L):
                    k_base_probe.append(
                        {
                            "attn": k_base[lj]["attn"].index_select(0, probe_idx),
                            "mlp": k_base[lj]["mlp"].index_select(0, probe_idx),
                        }
                    )

                kp = [{"attn": None, "mlp": None} for _ in range(L)]
                km = [{"attn": None, "mlp": None} for _ in range(L)]
                kp[li]["attn"] = torch.clamp(k_base_probe[li]["attn"] + probe_delta * lev_mask_probe, 0.0, 1.0)
                kp[li]["mlp"] = torch.clamp(k_base_probe[li]["mlp"] + probe_delta * lev_mask_probe, 0.0, 1.0)
                km[li]["attn"] = torch.clamp(k_base_probe[li]["attn"] - probe_delta * lev_mask_probe, 0.0, 1.0)
                km[li]["mlp"] = torch.clamp(k_base_probe[li]["mlp"] - probe_delta * lev_mask_probe, 0.0, 1.0)

                with torch.no_grad():
                    lp, _ = self.base(
                        idx_probe,
                        return_aux=False,
                        return_full_states=False,
                        k_override=kp,
                        k_base_override=k_base_probe,
                        basis_override=basis_list,
                        component_only=bool(self.cfg.semantic_component_only),
                    )
                    lm, _ = self.base(
                        idx_probe,
                        return_aux=False,
                        return_full_states=False,
                        k_override=km,
                        k_base_override=k_base_probe,
                        basis_override=basis_list,
                        component_only=bool(self.cfg.semantic_component_only),
                    )
                Lp_probe = self._objective_per_sample(lp, logits0_probe, idx_probe)
                Lm_probe = self._objective_per_sample(lm, logits0_probe, idx_probe)
                dL_fd_probe = (Lp_probe - Lm_probe)
                slope_probe = ((Lp_probe - Lm_probe) / (2.0 * probe_delta)).unsqueeze(-1).unsqueeze(-1)  # [Bp,1,1]
                trust_probe = (slope_probe.abs() >= slope_tau).to(dtype=dtype)
                step_sem_probe = (-eta_sem * slope_probe) * trust_probe * lev_mask_probe
                if step_clip > 0:
                    step_sem_probe = torch.clamp(step_sem_probe, -step_clip, step_clip)
                step_sem = torch.zeros((B, 1, 1), device=device, dtype=dtype)
                step_sem = step_sem.index_copy(0, probe_idx, step_sem_probe.to(dtype=dtype))
                slope = torch.zeros((B, 1, 1), device=device, dtype=dtype).index_copy(0, probe_idx, slope_probe.to(dtype=dtype))
                trust = torch.zeros((B, 1, 1), device=device, dtype=dtype).index_copy(0, probe_idx, trust_probe.to(dtype=dtype))
                Lp = torch.zeros((B,), device=device, dtype=dtype).index_copy(0, probe_idx, Lp_probe.to(dtype=dtype))
                Lm = torch.zeros((B,), device=device, dtype=dtype).index_copy(0, probe_idx, Lm_probe.to(dtype=dtype))
                dL_fd = torch.zeros((B,), device=device, dtype=dtype).index_copy(0, probe_idx, dL_fd_probe.to(dtype=dtype))

                if rest_enable:
                    kp_rest = [{"attn": None, "mlp": None} for _ in range(L)]
                    km_rest = [{"attn": None, "mlp": None} for _ in range(L)]
                    kb_p = [{"attn": None, "mlp": None} for _ in range(L)]
                    kb_m = [{"attn": None, "mlp": None} for _ in range(L)]
                    kp_rest[li]["attn"] = k_base_probe[li]["attn"]
                    kp_rest[li]["mlp"] = k_base_probe[li]["mlp"]
                    km_rest[li]["attn"] = k_base_probe[li]["attn"]
                    km_rest[li]["mlp"] = k_base_probe[li]["mlp"]
                    kb_p[li]["attn"] = torch.clamp(k_base_probe[li]["attn"] + probe_delta * lev_mask_probe, 0.0, 1.0)
                    kb_p[li]["mlp"] = torch.clamp(k_base_probe[li]["mlp"] + probe_delta * lev_mask_probe, 0.0, 1.0)
                    kb_m[li]["attn"] = torch.clamp(k_base_probe[li]["attn"] - probe_delta * lev_mask_probe, 0.0, 1.0)
                    kb_m[li]["mlp"] = torch.clamp(k_base_probe[li]["mlp"] - probe_delta * lev_mask_probe, 0.0, 1.0)
                    with torch.no_grad():
                        lp_r, _ = self.base(
                            idx_probe,
                            return_aux=False,
                            return_full_states=False,
                            k_override=kp_rest,
                            k_base_override=kb_p,
                            basis_override=basis_list,
                            component_only=bool(self.cfg.semantic_component_only),
                        )
                        lm_r, _ = self.base(
                            idx_probe,
                            return_aux=False,
                            return_full_states=False,
                            k_override=km_rest,
                            k_base_override=kb_m,
                            basis_override=basis_list,
                            component_only=bool(self.cfg.semantic_component_only),
                        )
                    Lp_r_probe = self._objective_per_sample(lp_r, logits0_probe, idx_probe)
                    Lm_r_probe = self._objective_per_sample(lm_r, logits0_probe, idx_probe)
                    slope_rest_probe = ((Lp_r_probe - Lm_r_probe) / (2.0 * probe_delta)).unsqueeze(-1).unsqueeze(-1)
                    trust_rest_probe = (slope_rest_probe.abs() >= slope_tau).to(dtype=dtype)
                    step_rest_probe = (-eta_rest * slope_rest_probe) * trust_rest_probe * lev_mask_probe
                    if rest_band > 0:
                        step_rest_probe = torch.clamp(step_rest_probe, -rest_band, rest_band)
                    step_rest = torch.zeros((B, 1, 1), device=device, dtype=dtype).index_copy(0, probe_idx, step_rest_probe.to(dtype=dtype))
                    slope_rest = torch.zeros((B, 1, 1), device=device, dtype=dtype).index_copy(0, probe_idx, slope_rest_probe.to(dtype=dtype))
                    trust_rest = torch.zeros((B, 1, 1), device=device, dtype=dtype).index_copy(0, probe_idx, trust_rest_probe.to(dtype=dtype))
                    Lp_r = torch.zeros((B,), device=device, dtype=dtype).index_copy(0, probe_idx, Lp_r_probe.to(dtype=dtype))
                    Lm_r = torch.zeros((B,), device=device, dtype=dtype).index_copy(0, probe_idx, Lm_r_probe.to(dtype=dtype))
                    stats[f"semantic_probe_layer{li}_rest_slope_mean"] = slope_rest.mean().detach()
                    stats[f"semantic_probe_layer{li}_rest_slope_abs_mean"] = slope_rest.abs().mean().detach()
                    stats[f"semantic_probe_layer{li}_rest_slope_sq_mean"] = (slope_rest * slope_rest).mean().detach()
                    stats[f"semantic_probe_layer{li}_rest_trust_frac"] = trust_rest.mean().detach()
                    stats[f"semantic_probe_layer{li}_rest_lp"] = Lp_r.mean().detach()
                    stats[f"semantic_probe_layer{li}_rest_lm"] = Lm_r.mean().detach()
                    stats[f"semantic_probe_layer{li}_rest_fd_abs_mean"] = (Lp_r - Lm_r).abs().mean().detach()

                stats[f"semantic_probe_layer{li}_lp"] = Lp.mean().detach()
                stats[f"semantic_probe_layer{li}_lm"] = Lm.mean().detach()
                stats[f"semantic_probe_layer{li}_slope_mean"] = slope.mean().detach()
                stats[f"semantic_probe_layer{li}_slope_abs_mean"] = slope.abs().mean().detach()
                stats[f"semantic_probe_layer{li}_slope_sq_mean"] = (slope * slope).mean().detach()
                stats[f"semantic_probe_layer{li}_fd_abs_mean"] = dL_fd.abs().mean().detach()
                stats[f"semantic_probe_layer{li}_trust_frac"] = trust.mean().detach()
                stats[f"semantic_probe_layer{li}_lev_frac"] = lev_mask.mean().detach()
                stats[f"semantic_probe_layer{li}_active_frac"] = (trust * lev_mask).mean().detach()
                stats[f"semantic_probe_layer{li}_batch_used"] = torch.tensor(float(idx_probe.shape[0]), device=device)
                lp_shift = (lp - logits0_probe).abs().mean(dim=(1, 2))
                lm_shift = (lm - logits0_probe).abs().mean(dim=(1, 2))
                stats[f"semantic_probe_layer{li}_logit_shift_mean"] = (0.5 * (lp_shift + lm_shift)).mean().detach()
            step_layers_sem.append(step_sem)
            step_layers_rest.append(step_rest)
            active_rates.append(((step_sem.abs() > 0).to(dtype=dtype)).mean().detach())

        # Build final target K around baseline K0.
        for li in range(L):
            step_sem = step_layers_sem[li]
            step_rest = step_layers_rest[li]
            base_attn = k_base[li]["attn"]
            base_mlp = k_base[li]["mlp"]
            k_attn_sem = torch.clamp(base_attn + step_sem, 0.0, 1.0)
            k_mlp_sem = torch.clamp(base_mlp + step_sem, 0.0, 1.0)
            k_target_sem.append({"attn": k_attn_sem.detach(), "mlp": k_mlp_sem.detach()})

            if rest_enable:
                lo_attn = torch.clamp(base_attn - rest_band, 0.0, 1.0)
                hi_attn = torch.clamp(base_attn + rest_band, 0.0, 1.0)
                lo_mlp = torch.clamp(base_mlp - rest_band, 0.0, 1.0)
                hi_mlp = torch.clamp(base_mlp + rest_band, 0.0, 1.0)
                k_attn_rest = torch.clamp(base_attn + step_rest, min=lo_attn, max=hi_attn)
                k_mlp_rest = torch.clamp(base_mlp + step_rest, min=lo_mlp, max=hi_mlp)
            else:
                k_attn_rest = base_attn
                k_mlp_rest = base_mlp
            k_target_rest.append({"attn": k_attn_rest.detach(), "mlp": k_mlp_rest.detach()})

            dk_sem = 0.5 * ((k_attn_sem - base_attn).abs() + (k_mlp_sem - base_mlp).abs())
            dk_rest = 0.5 * ((k_attn_rest - base_attn).abs() + (k_mlp_rest - base_mlp).abs())
            stats[f"semantic_layer{li}_k_sem_delta_abs_mean"] = dk_sem.mean().detach()
            stats[f"semantic_layer{li}_k_sem_delta_abs_max"] = dk_sem.max().detach()
            stats[f"semantic_layer{li}_k_rest_delta_abs_mean"] = dk_rest.mean().detach()
            stats[f"semantic_layer{li}_k_rest_delta_abs_max"] = dk_rest.max().detach()

        all_h = torch.cat(h_layers, dim=1)
        stats["semantic_meaning_score"] = torch.relu(all_h).mean().detach()
        stats["semantic_driver_mean"] = all_h.mean().detach()
        stats["semantic_driver_std"] = all_h.std(unbiased=False).detach()
        stats["semantic_sem_ratio_global_mean"] = torch.stack(sem_ratio_means).mean().detach()
        stats["semantic_active_frac_global_mean"] = torch.stack(active_rates).mean().detach()
        return k_target_sem, k_target_rest, basis_list, stats

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        gate_override: Optional[torch.Tensor] = None,
        delta_e_override: Optional[torch.Tensor] = None,
        **_: Dict,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Backward-compatible pass-through if caller explicitly sets legacy overrides.
        if gate_override is not None or delta_e_override is not None:
            return self.base(
                idx,
                return_aux=return_aux,
                return_full_states=return_full_states,
                gate_override=gate_override,
                delta_e_override=delta_e_override,
            )

        probe_layers = self._parse_probe_layers()
        if (not bool(self.cfg.semantic_probe_enable)) or (len(probe_layers) == 0):
            logits, aux = self.base(
                idx,
                return_aux=return_aux,
                return_full_states=return_full_states,
            )
            if return_aux:
                aux = dict(aux)
                aux["semantic_probe_disabled"] = torch.tensor(1.0, device=idx.device)
            return logits, aux

        interval = max(1, int(getattr(self.cfg, "semantic_probe_interval", 1)))
        if interval > 1:
            self.semantic_forward_step = self.semantic_forward_step + 1
            if int(self.semantic_forward_step.item()) % interval != 0:
                logits, aux = self.base(
                    idx,
                    return_aux=return_aux,
                    return_full_states=return_full_states,
                )
                if return_aux:
                    aux = dict(aux)
                    aux["semantic_probe_skipped"] = torch.tensor(1.0, device=idx.device)
                return logits, aux

        with torch.no_grad():
            logits0, _aux0, innovations, k_base = self._extract_first_pass(idx)
            self._update_local_bases(innovations)
            k_target, k_rest_target, basis_list, semantic_stats = self._build_k_overrides(idx, logits0, innovations, k_base)

        logits, aux = self.base(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            k_override=k_target,
            k_base_override=k_rest_target,
            basis_override=basis_list,
            component_only=bool(self.cfg.semantic_component_only),
        )

        if return_aux:
            aux = dict(aux)
            semantic_stats["semantic_logit_shift_mean"] = (logits - logits0).abs().mean().detach()
            semantic_stats["semantic_logit_shift_last_mean"] = (logits[:, -1, :] - logits0[:, -1, :]).abs().mean().detach()
            aux.update(semantic_stats)
            if return_full_states:
                for li, kv in enumerate(k_target):
                    aux[f"semantic_k_attn_layer{li}"] = kv["attn"].detach()
                    aux[f"semantic_k_mlp_layer{li}"] = kv["mlp"].detach()
                    aux[f"semantic_k_rest_attn_layer{li}"] = k_rest_target[li]["attn"].detach()
                    aux[f"semantic_k_rest_mlp_layer{li}"] = k_rest_target[li]["mlp"].detach()
        return logits, aux
