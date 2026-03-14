from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.precision_transformer_internal import PPTransformerLM as BasePPTransformerLM, PPConfig
from src.models.trajectory_doubt import TrajectoryDoubt, TrajectoryDoubtConfig


@dataclass
class PPHybridGateConfig(PPConfig):
    # Gate driven by token-level surprise (NLL)
    nll_lam: float = 0.05
    nll_k_g: float = 1.0
    nll_delta_e_scale: float = 1.0
    # Combine internal error and token-level error
    w_internal: float = 0.5
    w_token: float = 0.5
    # === Hybrid experimental toggles ===
    use_true_internal_e: bool = False
    per_layer_internal_e: bool = False
    per_sublayer_hybrid_e: bool = False
    decouple_gate_energy: bool = False
    hybrid_norm_mode: str = "none"  # none | mean | median | ema
    hybrid_norm_lam: float = 0.05
    hybrid_norm_eps: float = 1e-6
    one_pass_token_proxy: bool = False
    two_pass_nll_alignment: bool = False
    # === Trajectory Doubt (high-level predictor) ===
    td_enabled: bool = False
    td_variant: str = "legacy"  # legacy | regime_v2 | sticky_hmm
    td_proj_dim: int = 128
    td_event_dim: int = 32
    td_k_step: int = 8
    td_tau_s: float = 0.05
    td_tau_td: float = 0.05
    td_baseline_lam: float = 0.01
    td_a: float = 0.7
    td_b: float = 0.3
    td_w1: float = 1.0
    td_w2: float = 1.0
    td_w4: float = 1.0
    td_mlp_hidden: int = 128
    td_detach_h: bool = True
    td_loss_w_pred: float = 1.0
    # Deprecated alias for older commands; ignored if td_loss_w_pred is set.
    td_loss_w_mhp: Optional[float] = None
    td_loss_w_stability: float = 0.1
    td_loss_w_ebs: float = 0.1
    td_loss_min_events: int = 5
    td_pred_logvar_min: float = -8.0
    td_pred_logvar_max: float = 4.0
    td_regime_temp: float = 1.0
    td_cp_target_rate: float = 0.03
    td_loss_w_usage: float = 0.1
    td_loss_w_conf: float = 0.05
    td_loss_w_skill: float = 0.5
    td_loss_w_cp: float = 0.1
    td_skill_margin: float = 0.0
    td_skill_gamma: float = 0.9
    td_w_cp: float = 0.4
    td_scale: float = 1.0
    td_norm_mode: str = "none"
    td_norm_lam: float = 0.05
    td_norm_eps: float = 1e-6
    # Router over internal/token/high-level channels
    td_router_on: bool = False
    td_router_hidden: int = 64
    td_router_temperature: float = 1.0
    # Router token-shock guard: suppress token channel when not corroborated
    # by internal/high-level evidence.
    router_token_guard_on: bool = False
    router_token_guard_lam: float = 0.05
    router_token_guard_k: float = 8.0
    router_token_guard_offset: float = 0.25
    router_token_guard_internal_w: float = 0.7
    router_token_guard_cp_w: float = 0.2
    router_token_guard_td_w: float = 0.1
    router_token_guard_eps: float = 1e-6
    # If True, stop CE gradients at delta_e_override (legacy behavior).
    detach_delta_override: bool = False
    # Static weights (used when router is off)
    w_high: float = 0.0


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
    
    This implementation uses O(log T) sequential steps of vectorized operations,
    allowing Inductor to compile efficient kernels without unrolling O(T) times.
    """
    B, T, D = x.shape
    alpha = 1.0 - lam
    
    # Base term: lam * x[t]
    y = lam * x
    
    # Perform parallel scan with doubling
    # t_step = 1, 2, 4, 8, ...
    cur_alpha = alpha
    t_step = 1
    while t_step < T:
        # y[t] += alpha^t_step * y[t-t_step]
        # We use a view to shift right by t_step
        y[:, t_step:, :] = y[:, t_step:, :] + cur_alpha * y[:, :-t_step, :]
        cur_alpha = cur_alpha * cur_alpha
        t_step *= 2
        
    if x0 is not None:
        # Add decay from initial state x0
        # y[t] += alpha^(t+1) * x0
        t_idx = torch.arange(1, T + 1, device=x.device, dtype=x.dtype).view(1, T, 1)
        # Numerical stability note: standard pow() is fine for bfloat16 range
        decay = torch.pow(alpha, t_idx)
        y = y + decay * x0
        
    return y


class _RouterMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int = 3):
        super().__init__()
        if hidden <= 0:
            self.net = nn.Linear(in_dim, out_dim)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, out_dim),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PPTransformerLMHybridGate(nn.Module):
    """
    Hybrid gate: combine internal update error, token-level surprise, and optional high-level TD.
    - Gate G_seq from NLL diff
    - Error energy e(t) from weighted sum of internal e, NLL diff, and TD signal
    """
    def __init__(self, cfg: PPHybridGateConfig):
        super().__init__()
        self.cfg = cfg
        self.base = BasePPTransformerLM(cfg)
        self.base.cfg.use_delta_e = True
        self.td_module: Optional[TrajectoryDoubt] = None
        if cfg.td_enabled:
            td_loss_w_pred = cfg.td_loss_w_pred if cfg.td_loss_w_mhp is None else cfg.td_loss_w_mhp
            td_cfg = TrajectoryDoubtConfig(
                d_model=cfg.d_model,
                d_proj=cfg.td_proj_dim,
                n_events=cfg.td_event_dim,
                variant=cfg.td_variant,
                k_step=cfg.td_k_step,
                tau_s=cfg.td_tau_s,
                tau_td=cfg.td_tau_td,
                baseline_lam=cfg.td_baseline_lam,
                td_a=cfg.td_a,
                td_b=cfg.td_b,
                w1=cfg.td_w1,
                w2=cfg.td_w2,
                w4=cfg.td_w4,
                mlp_hidden=cfg.td_mlp_hidden,
                detach_h=cfg.td_detach_h,
                loss_w_pred=td_loss_w_pred,
                loss_w_stability=cfg.td_loss_w_stability,
                loss_w_ebs=cfg.td_loss_w_ebs,
                loss_min_events=cfg.td_loss_min_events,
                pred_logvar_min=cfg.td_pred_logvar_min,
                pred_logvar_max=cfg.td_pred_logvar_max,
                regime_temp=cfg.td_regime_temp,
                cp_target_rate=cfg.td_cp_target_rate,
                loss_w_usage=cfg.td_loss_w_usage,
                loss_w_conf=cfg.td_loss_w_conf,
                loss_w_skill=cfg.td_loss_w_skill,
                loss_w_cp=cfg.td_loss_w_cp,
                skill_margin=cfg.td_skill_margin,
                skill_gamma=cfg.td_skill_gamma,
                td_w_cp=cfg.td_w_cp,
            )
            self.td_module = TrajectoryDoubt(td_cfg)
        self.router: Optional[_RouterMLP] = None
        if cfg.td_router_on:
            self.router = _RouterMLP(in_dim=5, hidden=cfg.td_router_hidden, out_dim=3)

    def _compute_nll_proxy(
        self,
        logits: torch.Tensor,
        idx: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logp = F.log_softmax(logits, dim=-1)
        tgt = idx[:, 1:]
        logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        nll = -logp_next
        nll_seq = torch.zeros((idx.size(0), idx.size(1), 1), device=idx.device, dtype=logp.dtype)
        nll_seq[:, 1:, 0] = nll

        bar = _causal_ema_scan(nll_seq, self.cfg.nll_lam)
        g = nll_seq - bar
        G_seq = torch.sigmoid(self.cfg.nll_k_g * g).detach()
        nll_delta = (torch.abs(g) * self.cfg.nll_delta_e_scale)
        return G_seq, nll_delta, nll_seq

    def _normalize_channel(
        self,
        x: torch.Tensor,
        mode: Optional[str] = None,
        lam: Optional[float] = None,
        eps: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        mode = self.cfg.hybrid_norm_mode if mode is None else mode
        lam = self.cfg.hybrid_norm_lam if lam is None else lam
        eps = self.cfg.hybrid_norm_eps if eps is None else eps
        if mode == "mean":
            scale = x.mean(dim=1, keepdim=True)
        elif mode == "median":
            scale = x.median(dim=1, keepdim=True).values
        elif mode == "ema":
            scale = _causal_ema_scan(x, lam)
        else:
            return x, None
        return x / (scale + eps), scale

    @staticmethod
    def _combine_internal(attn_e: Optional[torch.Tensor], mlp_e: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if attn_e is None and mlp_e is None:
            return None
        if attn_e is None:
            return mlp_e
        if mlp_e is None:
            return attn_e
        return 0.5 * (attn_e + mlp_e)

    def _extract_internal_layers(self, aux: Dict[str, torch.Tensor]) -> Optional[Any]:
        suffix = "e_int" if self.cfg.use_true_internal_e else "e"
        n_layers = self.base.cfg.n_layers

        if self.cfg.per_sublayer_hybrid_e:
            layers: List[Dict[str, torch.Tensor]] = []
            for li in range(n_layers):
                attn_e = aux.get(f"layer{li}_attn_{suffix}")
                mlp_e = aux.get(f"layer{li}_mlp_{suffix}")
                if attn_e is None and mlp_e is None:
                    return None
                layers.append({"attn": attn_e, "mlp": mlp_e})
            return layers

        if self.cfg.per_layer_internal_e:
            layers = []
            for li in range(n_layers):
                attn_e = aux.get(f"layer{li}_attn_{suffix}")
                mlp_e = aux.get(f"layer{li}_mlp_{suffix}")
                layer_e = self._combine_internal(attn_e, mlp_e)
                if layer_e is None:
                    return None
                layers.append(layer_e)
            return layers

        attn_e = aux.get(f"layer0_attn_{suffix}")
        mlp_e = aux.get(f"layer0_mlp_{suffix}")
        return self._combine_internal(attn_e, mlp_e)

    def _reduce_internal_energy(self, internal_e: Optional[Any]) -> Optional[torch.Tensor]:
        if internal_e is None:
            return None
        if isinstance(internal_e, torch.Tensor):
            return internal_e
        if isinstance(internal_e, dict):
            return self._combine_internal(internal_e.get("attn"), internal_e.get("mlp"))
        if isinstance(internal_e, list):
            reduced: List[torch.Tensor] = []
            for item in internal_e:
                if isinstance(item, dict):
                    val = self._combine_internal(item.get("attn"), item.get("mlp"))
                else:
                    val = item
                if val is not None:
                    reduced.append(val)
            if not reduced:
                return None
            return torch.stack(reduced, dim=0).mean(dim=0)
        return None

    def _compute_router_weights(
        self,
        internal_feat: Optional[torch.Tensor],
        token_feat: Optional[torch.Tensor],
        td_aux: Optional[Dict[str, torch.Tensor]],
    ) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        router_stats: Dict[str, torch.Tensor] = {}
        if self.router is None:
            return None, router_stats
        if internal_feat is None:
            internal_feat = torch.zeros_like(token_feat) if token_feat is not None else None
        if token_feat is None:
            token_feat = torch.zeros_like(internal_feat) if internal_feat is not None else None
        if internal_feat is None or token_feat is None:
            return None, router_stats
        internal_feat = internal_feat.detach()
        token_feat = token_feat.detach()
        td_seq = td_aux.get("td") if td_aux is not None else None
        ebs_seq = td_aux.get("ebs") if td_aux is not None else None
        q_ent = td_aux.get("q_entropy") if td_aux is not None else None
        cp_seq = td_aux.get("cp_prob") if td_aux is not None else None
        if td_seq is None or ebs_seq is None or q_ent is None or cp_seq is None:
            td_seq = torch.zeros_like(internal_feat)
            ebs_seq = torch.zeros_like(internal_feat)
            q_ent = torch.zeros_like(internal_feat)
            cp_seq = torch.zeros_like(internal_feat)
        else:
            td_seq = td_seq.detach()
            ebs_seq = ebs_seq.detach()
            q_ent = q_ent.detach()
            cp_seq = cp_seq.detach()

        token_feat_router = token_feat
        token_guard = torch.ones_like(token_feat)
        if self.cfg.router_token_guard_on:
            eps = max(float(self.cfg.router_token_guard_eps), 1e-12)

            def _seq_norm_abs(x: torch.Tensor) -> torch.Tensor:
                s = x.abs().mean(dim=1, keepdim=True)
                return x / (s + eps)

            token_abs = torch.abs(token_feat)
            token_slow = _causal_ema_scan(token_abs, self.cfg.router_token_guard_lam)
            token_spike = torch.relu(token_abs - token_slow)

            wi = max(float(self.cfg.router_token_guard_internal_w), 0.0)
            wc = max(float(self.cfg.router_token_guard_cp_w), 0.0)
            wt = max(float(self.cfg.router_token_guard_td_w), 0.0)
            wsum = wi + wc + wt
            if wsum <= 0.0:
                wi = 1.0
                wc = 0.0
                wt = 0.0
                wsum = 1.0

            support_internal = _seq_norm_abs(torch.abs(internal_feat))
            support_cp = torch.clamp(cp_seq, min=0.0, max=1.0)
            support_td = _seq_norm_abs(torch.abs(td_seq))
            support = (wi * support_internal + wc * support_cp + wt * support_td) / wsum

            guard_logits = self.cfg.router_token_guard_k * (
                support + self.cfg.router_token_guard_offset - token_spike
            )
            token_guard = torch.sigmoid(guard_logits)
            token_feat_router = token_feat * token_guard
            router_stats["router_token_guard_mean"] = token_guard.mean().detach()
            router_stats["router_token_guard_low_frac"] = (token_guard < 0.5).float().mean().detach()

        feats = torch.cat([internal_feat, td_seq, ebs_seq, q_ent, token_feat_router], dim=-1)
        logits = self.router(feats)
        logits = logits / max(self.cfg.td_router_temperature, 1e-6)
        weights = torch.softmax(logits, dim=-1)
        return weights, router_stats

    def _build_hybrid_delta(
        self,
        internal_e: Optional[Any],
        token_e: Optional[torch.Tensor],
        td_e: Optional[torch.Tensor],
        router_w: Optional[torch.Tensor],
    ) -> Tuple[Optional[Any], Dict[str, torch.Tensor]]:
        scale_stats: Dict[str, torch.Tensor] = {}
        if internal_e is None and token_e is None and td_e is None:
            return None, scale_stats

        token_norm = None
        token_scale = None
        if token_e is not None:
            token_norm_full, token_scale = self._normalize_channel(token_e)
            if not self.cfg.decouple_gate_energy and (self.cfg.w_token != 0.0 or router_w is not None):
                token_norm = token_norm_full
        if token_scale is not None:
            scale_stats["hybrid_token_scale_mean"] = token_scale.mean().detach()

        td_norm = None
        td_scale = None
        if td_e is not None:
            td_scaled = td_e * self.cfg.td_scale
            td_norm_full, td_scale = self._normalize_channel(
                td_scaled,
                mode=self.cfg.td_norm_mode,
                lam=self.cfg.td_norm_lam,
                eps=self.cfg.td_norm_eps,
            )
            td_norm = td_norm_full
        if td_scale is not None:
            scale_stats["hybrid_td_scale_mean"] = td_scale.mean().detach()

        def _infer_device_dtype() -> Tuple[torch.device, torch.dtype]:
            if isinstance(internal_e, torch.Tensor):
                return internal_e.device, internal_e.dtype
            if isinstance(internal_e, dict):
                for v in internal_e.values():
                    if torch.is_tensor(v):
                        return v.device, v.dtype
            if isinstance(internal_e, list):
                for item in internal_e:
                    if torch.is_tensor(item):
                        return item.device, item.dtype
                    if isinstance(item, dict):
                        for v in item.values():
                            if torch.is_tensor(v):
                                return v.device, v.dtype
            if token_e is not None:
                return token_e.device, token_e.dtype
            if td_e is not None:
                return td_e.device, td_e.dtype
            return torch.device("cpu"), torch.float32

        def _weights() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            if router_w is None:
                device, dtype = _infer_device_dtype()
                w_int = torch.tensor(self.cfg.w_internal, device=device, dtype=dtype)
                w_high = torch.tensor(self.cfg.w_high, device=device, dtype=dtype)
                w_tok = torch.tensor(self.cfg.w_token, device=device, dtype=dtype)
                return w_int, w_high, w_tok
            w_int = router_w[..., 0:1]
            w_high = router_w[..., 1:2]
            w_tok = router_w[..., 2:3]
            return w_int, w_high, w_tok

        def _mix_one(x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            x_norm, x_scale = self._normalize_channel(x)
            w_int, w_high, w_tok = _weights()
            mixed = w_int * x_norm
            if token_norm is not None:
                mixed = mixed + w_tok * token_norm
            if td_norm is not None:
                mixed = mixed + w_high * td_norm
            return mixed, x_scale

        internal_scales: List[torch.Tensor] = []
        attn_scales: List[torch.Tensor] = []
        mlp_scales: List[torch.Tensor] = []

        if internal_e is None:
            w_int, w_high, w_tok = _weights()
            if self.cfg.per_sublayer_hybrid_e:
                layers = []
                for _ in range(self.base.cfg.n_layers):
                    mix = None
                    if token_norm is not None:
                        mix = w_tok * token_norm
                    if td_norm is not None:
                        mix = td_norm * w_high if mix is None else mix + w_high * td_norm
                    layers.append({"attn": mix, "mlp": mix})
                return layers, scale_stats
            if self.cfg.per_layer_internal_e:
                mix = None
                if token_norm is not None:
                    mix = w_tok * token_norm
                if td_norm is not None:
                    mix = w_high * td_norm if mix is None else mix + w_high * td_norm
                layers = [mix for _ in range(self.base.cfg.n_layers)]
                return layers, scale_stats
            mix = None
            if token_norm is not None:
                mix = w_tok * token_norm
            if td_norm is not None:
                mix = w_high * td_norm if mix is None else mix + w_high * td_norm
            if mix is None:
                return token_e if token_e is not None else td_e, scale_stats
            return mix, scale_stats

        if isinstance(internal_e, list):
            if internal_e and isinstance(internal_e[0], dict):
                layers = []
                for layer_e in internal_e:
                    attn_mix, attn_scale = _mix_one(layer_e["attn"])
                    mlp_mix, mlp_scale = _mix_one(layer_e["mlp"])
                    layers.append({"attn": attn_mix, "mlp": mlp_mix})
                    if attn_scale is not None:
                        attn_scales.append(attn_scale.mean().detach())
                    if mlp_scale is not None:
                        mlp_scales.append(mlp_scale.mean().detach())
                if attn_scales:
                    scale_stats["hybrid_internal_attn_scale_mean"] = torch.stack(attn_scales).mean().detach()
                if mlp_scales:
                    scale_stats["hybrid_internal_mlp_scale_mean"] = torch.stack(mlp_scales).mean().detach()
                return layers, scale_stats
            layers = []
            for layer_e in internal_e:
                layer_mix, layer_scale = _mix_one(layer_e)
                layers.append(layer_mix)
                if layer_scale is not None:
                    internal_scales.append(layer_scale.mean().detach())
            if internal_scales:
                scale_stats["hybrid_internal_scale_mean"] = torch.stack(internal_scales).mean().detach()
            return layers, scale_stats

        if isinstance(internal_e, dict):
            attn_mix, attn_scale = _mix_one(internal_e["attn"])
            mlp_mix, mlp_scale = _mix_one(internal_e["mlp"])
            if attn_scale is not None:
                scale_stats["hybrid_internal_attn_scale_mean"] = attn_scale.mean().detach()
            if mlp_scale is not None:
                scale_stats["hybrid_internal_mlp_scale_mean"] = mlp_scale.mean().detach()
            return {"attn": attn_mix, "mlp": mlp_mix}, scale_stats

        mixed, scale = _mix_one(internal_e)
        if scale is not None:
            scale_stats["hybrid_internal_scale_mean"] = scale.mean().detach()
        return mixed, scale_stats

    def _detach_delta(self, delta_e: Optional[Any]) -> Optional[Any]:
        if not self.cfg.detach_delta_override:
            return delta_e
        if delta_e is None:
            return None
        if isinstance(delta_e, torch.Tensor):
            return delta_e.detach()
        if isinstance(delta_e, list):
            return [self._detach_delta(v) for v in delta_e]
        if isinstance(delta_e, dict):
            return {k: self._detach_delta(v) for k, v in delta_e.items()}
        return delta_e

    def _configure_one_pass(self) -> None:
        self.base.cfg.hybrid_mix_internal = self.cfg.one_pass_token_proxy
        self.base.cfg.hybrid_w_internal = 1.0 if self.cfg.decouple_gate_energy else self.cfg.w_internal
        self.base.cfg.hybrid_w_token = 0.0 if self.cfg.decouple_gate_energy else self.cfg.w_token
        self.base.cfg.hybrid_norm_mode = self.cfg.hybrid_norm_mode
        self.base.cfg.hybrid_norm_lam = self.cfg.hybrid_norm_lam
        self.base.cfg.hybrid_norm_eps = self.cfg.hybrid_norm_eps
        self.base.cfg.hybrid_decouple_gate_energy = self.cfg.decouple_gate_energy

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        return_td_loss: bool = False,
        **_: Dict
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        can_use_one_pass = (
            self.cfg.one_pass_token_proxy
            and not self.cfg.td_enabled
            and self.router is None
            and self.cfg.w_high == 0.0
        )
        if can_use_one_pass:
            self._configure_one_pass()
            need_states = return_full_states
            logits, aux = self.base(
                idx,
                return_aux=return_aux,
                return_full_states=need_states,
            )
            return logits, aux
        # Two-pass path (required when TD/router/high-level channel are active).
        self.base.cfg.hybrid_mix_internal = False

        # Pass 1: get logits + internal e.
        # No gradients needed — G_seq is detached, and the delta/internal-e
        # flow into Pass 2 as *inputs* (detached via _detach_delta).
        with torch.no_grad():
            logits1, aux1 = self.base(
                idx,
                return_aux=True,
                return_full_states=False,
                return_internal_energy=True,
                return_final_state=self.cfg.td_enabled,
                need_aux_stats=False,
            )
            G_seq, nll_delta, _ = self._compute_nll_proxy(logits1, idx)

            scale_stats: Dict[str, torch.Tensor] = {}
            td_aux: Optional[Dict[str, torch.Tensor]] = None
            td_e: Optional[torch.Tensor] = None
            router_stats: Dict[str, torch.Tensor] = {}
            if self.cfg.two_pass_nll_alignment:
                # Pass 2: align token proxy to controlled logits
                logits2, aux2 = self.base(
                    idx,
                    return_aux=True,
                    return_full_states=False,
                    return_internal_energy=True,
                    return_final_state=self.cfg.td_enabled,
                    need_aux_stats=False,
                    gate_override=G_seq,
                    delta_e_override=None,
                )
                _, nll_delta, _ = self._compute_nll_proxy(logits2, idx)
                internal_e = self._extract_internal_layers(aux2)
                td_source = aux2
            else:
                internal_e = self._extract_internal_layers(aux1)
                td_source = aux1

        if self.cfg.td_enabled and self.td_module is not None:
            td_state = td_source.get("final_state")
            if td_state is not None:
                td_aux = self.td_module(td_state, compute_loss=return_td_loss)
                td_e = td_aux.get("td")

        internal_feat = self._reduce_internal_energy(internal_e)
        router_w, router_stats = self._compute_router_weights(internal_feat, nll_delta, td_aux)
        delta_e_override, scale_stats = self._build_hybrid_delta(internal_e, nll_delta, td_e, router_w)
        delta_e_override = self._detach_delta(delta_e_override)

        # Pass 2 (or 3 if aligned): use hybrid gate + hybrid error
        logits, aux = self.base(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            gate_override=G_seq,
            delta_e_override=delta_e_override,
        )
        if return_aux:
            aux = dict(aux)
            if scale_stats:
                aux.update(scale_stats)
            if td_aux is not None:
                aux["td"] = td_aux["td"].detach()
                aux["td_ebs"] = td_aux["ebs"].detach()
                aux["td_mhp"] = td_aux["mhp"].detach()
                aux["td_pred_nll_h1"] = td_aux["pred_nll_h1"].detach()
                aux["td_pred_nll_h2"] = td_aux["pred_nll_h2"].detach()
                aux["td_pred_nll_h4"] = td_aux["pred_nll_h4"].detach()
                aux["td_q_entropy"] = td_aux["q_entropy"].detach()
                if "cp_prob" in td_aux:
                    aux["td_cp_prob"] = td_aux["cp_prob"].detach()
                if return_td_loss and "td_loss" in td_aux:
                    aux["td_loss"] = td_aux["td_loss"]
                    aux["td_loss_pred"] = td_aux.get("td_loss_pred")
                    aux["td_loss_stability"] = td_aux.get("td_loss_stability")
                    aux["td_loss_ebs"] = td_aux.get("td_loss_ebs")
            if router_w is not None:
                aux["router_w_low"] = router_w[..., 0:1].detach()
                aux["router_w_high"] = router_w[..., 1:2].detach()
                aux["router_w_tok"] = router_w[..., 2:3].detach()
            if router_stats:
                aux.update(router_stats)
        return logits, aux
