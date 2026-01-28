from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List, Any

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
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        mode = self.cfg.hybrid_norm_mode
        if mode == "mean":
            scale = x.mean(dim=1, keepdim=True)
        elif mode == "median":
            scale = x.median(dim=1, keepdim=True).values
        elif mode == "ema":
            scale = _causal_ema_scan(x, self.cfg.hybrid_norm_lam)
        else:
            return x, None
        return x / (scale + self.cfg.hybrid_norm_eps), scale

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

    def _build_hybrid_delta(
        self,
        internal_e: Optional[Any],
        token_e: Optional[torch.Tensor],
    ) -> Tuple[Optional[Any], Dict[str, torch.Tensor]]:
        scale_stats: Dict[str, torch.Tensor] = {}
        if internal_e is None and token_e is None:
            return None, scale_stats

        token_norm = None
        token_scale = None
        if token_e is not None:
            token_norm_full, token_scale = self._normalize_channel(token_e)
            if not self.cfg.decouple_gate_energy and self.cfg.w_token != 0.0:
                token_norm = token_norm_full
        if token_scale is not None:
            scale_stats["hybrid_token_scale_mean"] = token_scale.mean().detach()

        def _mix_one(x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            x_norm, x_scale = self._normalize_channel(x)
            if self.cfg.decouple_gate_energy or token_norm is None:
                mixed = x_norm
            else:
                mixed = (self.cfg.w_internal * x_norm + self.cfg.w_token * token_norm)
            return mixed, x_scale

        internal_scales: List[torch.Tensor] = []
        attn_scales: List[torch.Tensor] = []
        mlp_scales: List[torch.Tensor] = []

        if internal_e is None:
            if self.cfg.per_sublayer_hybrid_e:
                layers = [{"attn": token_e, "mlp": token_e} for _ in range(self.base.cfg.n_layers)]
                return layers, scale_stats
            if self.cfg.per_layer_internal_e:
                layers = [token_e for _ in range(self.base.cfg.n_layers)]
                return layers, scale_stats
            return token_e, scale_stats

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
        **_: Dict
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.cfg.one_pass_token_proxy:
            self.base.cfg.hybrid_mix_internal = False
        if self.cfg.one_pass_token_proxy:
            self._configure_one_pass()
            logits, aux = self.base(
                idx,
                return_aux=return_aux,
                return_full_states=return_full_states,
            )
            return logits, aux

        # Pass 1: get logits + internal e
        logits1, aux1 = self.base(idx, return_aux=True, return_full_states=True)
        G_seq, nll_delta, _ = self._compute_nll_proxy(logits1, idx)

        scale_stats: Dict[str, torch.Tensor] = {}
        if self.cfg.two_pass_nll_alignment:
            # Pass 2: align token proxy to controlled logits
            logits2, aux2 = self.base(
                idx,
                return_aux=True,
                return_full_states=True,
                gate_override=G_seq,
                delta_e_override=None,
            )
            _, nll_delta, _ = self._compute_nll_proxy(logits2, idx)
            internal_e = self._extract_internal_layers(aux2)
        else:
            internal_e = self._extract_internal_layers(aux1)

        delta_e_override, scale_stats = self._build_hybrid_delta(internal_e, nll_delta)
        delta_e_override = self._detach_delta(delta_e_override)

        # Pass 2 (or 3 if aligned): use hybrid gate + hybrid error
        logits, aux = self.base(
            idx,
            return_aux=return_aux,
            return_full_states=return_full_states,
            gate_override=G_seq,
            delta_e_override=delta_e_override,
        )
        if return_aux and scale_stats:
            aux = dict(aux)
            aux.update(scale_stats)
        return logits, aux
