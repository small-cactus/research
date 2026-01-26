# precision_transformer_internal.py
# Simplified predictive-processing Transformer LM focusing on internal surprise/error signals.
# Removed: disentangled embeddings, fast weights, structural surprise, encoder-decoder, RoPE,
# anchored surprise gate, and incremental decoding path.

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Dict, Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PPConfig:
    vocab_size: int
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    d_ff: int = 2048
    dropout: float = 0.1

    # Control state initialization (scalars per sequence)
    R0: float = 1.0          # expected noise baseline
    P0: float = 1.0          # belief uncertainty
    M0: float = 1.0          # persistence trace target baseline for z2
    V0: float = 0.0          # volatility trace
    E0: float = 0.0          # eligibility trace

    # Expected-noise update (log-space)
    eta_R: float = 0.01

    # Eligibility trace EMA
    lam_E: float = 0.05

    # Persistence trace EMA (for z2)
    lam_M: float = 0.05

    # Volatility trace EMA
    lam_V: float = 0.05

    # Change-point detector (unexpected uncertainty)
    alpha: float = 4.0
    beta: float = 1.5
    gamma: float = 2.0
    v0: float = 0.1

    # Process noise
    Q0: float = 0.01
    Q1: float = 0.25

    # Numerical stability
    min_var: float = 1e-6
    max_log_var: float = 8.0

    # Detach control statistics from gradients
    detach_gates: bool = True


@torch.jit.script
def _clamp_log(x: torch.Tensor, min_log: float, max_log: float) -> torch.Tensor:
    x = torch.clamp(x, min=1e-12)
    lx = torch.log(x)
    return torch.clamp(lx, min=min_log, max=max_log)


@torch.jit.script
def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


@torch.jit.script
def _control_scan_jit(
    e_seq: torch.Tensor,
    phi_seq: torch.Tensor,
    G_seq: torch.Tensor,
    init_R: torch.Tensor,
    init_P: torch.Tensor,
    init_M: torch.Tensor,
    init_V: torch.Tensor,
    init_E: torch.Tensor,
    # Config scalars
    lam_E: float,
    lam_M: float,
    lam_V: float,
    eta_R: float,
    alpha: float,
    beta: float,
    gamma: float,
    v0: float,
    Q0: float,
    Q1: float,
    min_var: float,
    max_log_var: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Implements the per-time-step math (lagged R, persistence M, volatility V, eligibility E, change-point c, gain K).
    Returns sequences:
    - K_seq, z2_seq, c_seq, R_minus_seq, R_plus_seq, P_seq, M_seq, V_seq, E_seq
    Each is [B,T,1].
    """
    B, T, _ = e_seq.shape

    # Pre-allocate outputs
    K_seq = torch.empty_like(e_seq)
    z2_seq = torch.empty_like(e_seq)
    c_seq = torch.empty_like(e_seq)
    Rm_seq = torch.empty_like(e_seq)
    Rp_seq = torch.empty_like(e_seq)
    P_seq = torch.empty_like(e_seq)
    M_seq = torch.empty_like(e_seq)
    V_seq = torch.empty_like(e_seq)
    E_seq = torch.empty_like(e_seq)

    logR = _clamp_log(init_R, -max_log_var, max_log_var)
    P = torch.clamp(init_P, min=min_var)
    M = init_M
    V = torch.clamp(init_V, min=0.0)
    E = torch.clamp(init_E, min=0.0)

    for t in range(T):
        # Lagged expected noise baseline
        R_minus = torch.exp(torch.clamp(logR, -max_log_var, max_log_var))
        R_minus = torch.clamp(R_minus, min=min_var)

        e_t = e_seq[:, t:t+1, :]
        phi_t = phi_seq[:, t:t+1, :]
        G_t = G_seq[:, t:t+1, :]

        # Normalized surprise using lagged baseline
        z2 = e_t / R_minus

        # Eligibility update
        E = (1.0 - lam_E) * E + lam_E * phi_t

        # Persistence and volatility updates
        M = (1.0 - lam_M) * M + lam_M * z2
        V = (1.0 - lam_V) * V + lam_V * (z2 - 1.0) * (z2 - 1.0)
        V = torch.clamp(V, min=0.0)

        # Unexpected uncertainty
        c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))

        # Process noise and belief uncertainty - scaled by R
        Q = (Q0 + Q1 * c) * R_minus
        P_prior = torch.clamp(P + Q, min=min_var)

        # Gain from belief uncertainty and expected noise (lagged)
        K = P_prior / torch.clamp(P_prior + R_minus, min=min_var)

        # Expected noise update in log-space, gated by eligibility
        update_term = E * G_t * (z2 - 1.0)
        update_term = torch.clamp(update_term, -5.0, 5.0)
        logR = logR + eta_R * update_term
        logR = torch.clamp(logR, -max_log_var, max_log_var)
        R_plus = torch.exp(logR)
        R_plus = torch.clamp(R_plus, min=min_var)

        # Belief uncertainty posterior
        P = torch.clamp((1.0 - K) * P_prior, min=min_var)

        K_seq[:, t:t+1, :] = K
        z2_seq[:, t:t+1, :] = z2
        c_seq[:, t:t+1, :] = c
        Rm_seq[:, t:t+1, :] = R_minus
        Rp_seq[:, t:t+1, :] = R_plus
        P_seq[:, t:t+1, :] = P
        M_seq[:, t:t+1, :] = M
        V_seq[:, t:t+1, :] = V
        E_seq[:, t:t+1, :] = E

    return K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq


def _control_scan_py(
    e_seq: torch.Tensor,
    phi_seq: torch.Tensor,
    G_seq: torch.Tensor,
    init_R: torch.Tensor,
    init_P: torch.Tensor,
    init_M: torch.Tensor,
    init_V: torch.Tensor,
    init_E: torch.Tensor,
    lam_E: float,
    lam_M: float,
    lam_V: float,
    eta_R: float,
    alpha: float,
    beta: float,
    gamma: float,
    v0: float,
    Q0: float,
    Q1: float,
    min_var: float,
    max_log_var: float
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, _ = e_seq.shape

    K_seq = torch.empty_like(e_seq)
    z2_seq = torch.empty_like(e_seq)
    c_seq = torch.empty_like(e_seq)
    Rm_seq = torch.empty_like(e_seq)
    Rp_seq = torch.empty_like(e_seq)
    P_seq = torch.empty_like(e_seq)
    M_seq = torch.empty_like(e_seq)
    V_seq = torch.empty_like(e_seq)
    E_seq = torch.empty_like(e_seq)

    logR = _clamp_log(init_R, -max_log_var, max_log_var)
    P = torch.clamp(init_P, min=min_var)
    M = init_M
    V = torch.clamp(init_V, min=0.0)
    E = torch.clamp(init_E, min=0.0)

    for t in range(T):
        R_minus = torch.exp(torch.clamp(logR, -max_log_var, max_log_var))
        R_minus = torch.clamp(R_minus, min=min_var, max=1e6)

        e_t = e_seq[:, t:t+1, :]
        phi_t = phi_seq[:, t:t+1, :]
        G_t = G_seq[:, t:t+1, :]

        z2 = torch.clamp(e_t / R_minus, max=1e6)

        E = (1.0 - lam_E) * E + lam_E * phi_t
        M = (1.0 - lam_M) * M + lam_M * z2
        V = (1.0 - lam_V) * V + lam_V * (z2 - 1.0) * (z2 - 1.0)
        V = torch.clamp(V, min=0.0, max=1e6)

        c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        Q = (Q0 + Q1 * c) * R_minus
        P_prior = torch.clamp(P + Q, min=min_var, max=1e6)

        K = P_prior / torch.clamp(P_prior + R_minus, min=min_var)

        update_term = E * G_t * (z2 - 1.0)
        update_term = torch.clamp(update_term, -5.0, 5.0)

        logR = logR + eta_R * update_term
        logR = torch.clamp(logR, -max_log_var, max_log_var)

        R_plus = torch.exp(logR)
        R_plus = torch.clamp(R_plus, min=min_var, max=1e6)

        P = torch.clamp((1.0 - K) * P_prior, min=min_var, max=1e6)

        K_seq[:, t:t+1, :] = K
        z2_seq[:, t:t+1, :] = z2
        c_seq[:, t:t+1, :] = c
        Rm_seq[:, t:t+1, :] = R_minus
        Rp_seq[:, t:t+1, :] = R_plus
        P_seq[:, t:t+1, :] = P
        M_seq[:, t:t+1, :] = M
        V_seq[:, t:t+1, :] = V
        E_seq[:, t:t+1, :] = E

    return K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H = self.cfg.n_heads

        qkv = self.qkv(x)
        q, k, v = qkv.split(D, dim=-1)

        q = q.view(B, T, H, self.d_head).transpose(1, 2)
        k = k.view(B, T, H, self.d_head).transpose(1, 2)
        v = v.view(B, T, H, self.d_head).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.cfg.dropout if self.training else 0.0,
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.resid_drop(self.proj(out))
        return out


class MLP(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PPBlock(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.cfg = cfg
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)

        self.attn = CausalSelfAttention(cfg)
        self.mlp = MLP(cfg)

        # Top-down predictors for sublayer updates
        self.pred_attn = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.pred_mlp = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _gated_fuse(
        self,
        s: torch.Tensor,        # [B,T,D]
        u: torch.Tensor,        # [B,T,D]
        u_hat: torch.Tensor,    # [B,T,D]
        G_seq: torch.Tensor,    # [B,T,1]
        init_states: Dict[str, torch.Tensor],  # keys: R,P,M,V,E each [B,1,1]
        force_r_value: Optional[float] = None,
        use_jit: bool = True
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        eps = u - u_hat
        e = (eps * eps).mean(dim=-1, keepdim=True)            # [B,T,1]
        phi = (u * u).mean(dim=-1, keepdim=True)              # [B,T,1]

        if self.cfg.detach_gates:
            e_g = e.detach()
            phi_g = phi.detach()
            G_g = G_seq.detach()
        else:
            e_g, phi_g, G_g = e, phi, G_seq

        current_init_R = init_states["R"]
        current_eta_R = self.cfg.eta_R

        if force_r_value is not None:
            current_init_R = torch.full_like(current_init_R, float(force_r_value))
            current_eta_R = 0.0

        scan_fn = _control_scan_jit if use_jit else _control_scan_py
        K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq = scan_fn(
            e_seq=e_g,
            phi_seq=phi_g,
            G_seq=G_g,
            init_R=current_init_R,
            init_P=init_states["P"],
            init_M=init_states["M"],
            init_V=init_states["V"],
            init_E=init_states["E"],
            lam_E=self.cfg.lam_E,
            lam_M=self.cfg.lam_M,
            lam_V=self.cfg.lam_V,
            eta_R=current_eta_R,
            alpha=self.cfg.alpha,
            beta=self.cfg.beta,
            gamma=self.cfg.gamma,
            v0=self.cfg.v0,
            Q0=self.cfg.Q0,
            Q1=self.cfg.Q1,
            min_var=self.cfg.min_var,
            max_log_var=self.cfg.max_log_var
        )

        K_apply = K_seq.detach() if self.cfg.detach_gates else K_seq
        u_fused = u_hat + K_apply * (u - u_hat)
        s_new = s + u_fused

        aux = {
            "e_mean": e.mean().detach(),
            "phi_mean": phi.mean().detach(),
            "z2_mean": z2_seq.mean().detach(),
            "K_mean": K_seq.mean().detach(),
            "c_mean": c_seq.mean().detach(),
            "R_minus_mean": Rm_seq.mean().detach(),
            "R_plus_mean": Rp_seq.mean().detach(),
            "P_mean": P_seq.mean().detach(),
            "M_mean": M_seq.mean().detach(),
            "V_mean": V_seq.mean().detach(),
            "E_mean": E_seq.mean().detach(),
        }

        aux_full = {
            "e": e.detach(),
            "phi": phi.detach(),
            "z2": z2_seq.detach(),
            "K": K_seq.detach(),
            "c": c_seq.detach(),
            "R_minus": Rm_seq.detach(),
            "R_plus": Rp_seq.detach(),
            "P": P_seq.detach(),
            "M": M_seq.detach(),
            "V": V_seq.detach(),
            "E": E_seq.detach(),
        }

        state_out = {
            "R": Rp_seq[:, -1:, :].detach(),
            "P": P_seq[:, -1:, :].detach(),
            "M": M_seq[:, -1:, :].detach(),
            "V": V_seq[:, -1:, :].detach(),
            "E": E_seq[:, -1:, :].detach(),
        }

        return s_new, aux, aux_full, state_out

    def forward(
        self,
        s: torch.Tensor,                 # [B,T,D]
        G_seq: torch.Tensor,             # [B,T,1]
        return_full_states: bool = False,
        force_r_value: Optional[float] = None,
        state_in: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        B, T, _ = s.shape
        device = s.device
        dtype = s.dtype

        aux_all: Dict[str, torch.Tensor] = {}

        # Attention sublayer
        x = self.ln1(s)
        u = self.attn(x)
        u_hat = self.pred_attn(x)

        init_attn = {
            "R": torch.full((B, 1, 1), float(self.cfg.R0), device=device, dtype=dtype),
            "P": torch.full((B, 1, 1), float(self.cfg.P0), device=device, dtype=dtype),
            "M": torch.full((B, 1, 1), float(self.cfg.M0), device=device, dtype=dtype),
            "V": torch.full((B, 1, 1), float(self.cfg.V0), device=device, dtype=dtype),
            "E": torch.full((B, 1, 1), float(self.cfg.E0), device=device, dtype=dtype),
        }
        if state_in is not None and "attn" in state_in:
            init_attn = state_in["attn"]

        s, aux, aux_full, attn_state_out = self._gated_fuse(
            s, u, u_hat, G_seq, init_attn, force_r_value=force_r_value, use_jit=True
        )

        aux_all.update({f"attn_{k}": v for k, v in aux.items()})
        if return_full_states:
            for k, v in aux_full.items():
                aux_all[f"attn_{k}"] = v

        # MLP sublayer
        x = self.ln2(s)
        u = self.mlp(x)
        u_hat = self.pred_mlp(x)

        init_mlp = {
            "R": torch.full((B, 1, 1), float(self.cfg.R0), device=device, dtype=dtype),
            "P": torch.full((B, 1, 1), float(self.cfg.P0), device=device, dtype=dtype),
            "M": torch.full((B, 1, 1), float(self.cfg.M0), device=device, dtype=dtype),
            "V": torch.full((B, 1, 1), float(self.cfg.V0), device=device, dtype=dtype),
            "E": torch.full((B, 1, 1), float(self.cfg.E0), device=device, dtype=dtype),
        }
        if state_in is not None and "mlp" in state_in:
            init_mlp = state_in["mlp"]

        s, aux, aux_full, mlp_state_out = self._gated_fuse(
            s, u, u_hat, G_seq, init_mlp, force_r_value=force_r_value, use_jit=True
        )
        aux_all.update({f"mlp_{k}": v for k, v in aux.items()})
        if return_full_states:
            for k, v in aux_full.items():
                aux_all[f"mlp_{k}"] = v

        state_out = {"attn": attn_state_out, "mlp": mlp_state_out}
        return s, aux_all, state_out


class PPTransformerLM(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([PPBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        force_r_value: Optional[float] = None,
        state_in: Optional[Tuple[Dict[str, Dict[str, torch.Tensor]], ...]] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"T={T} > max_seq_len={self.cfg.max_seq_len}")

        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        s = self.tok_emb(idx) + self.pos_emb(pos)
        s = self.drop(s)

        aux_out: Dict[str, torch.Tensor] = {}
        state_out_all = []

        # Constant gate (no anchored surprise gate)
        G_seq = torch.ones((B, T, 1), device=idx.device, dtype=s.dtype)

        for li, blk in enumerate(self.blocks):
            layer_state_in = state_in[li] if state_in is not None else None
            s, aux, layer_state_out = blk(
                s,
                G_seq,
                return_full_states=return_full_states,
                force_r_value=force_r_value,
                state_in=layer_state_in,
            )

            if return_state:
                state_out_all.append(layer_state_out)

            if return_aux:
                aux_out[f"layer{li}_attn_z2_mean"] = aux.get("attn_z2_mean", 0.0)
                aux_out[f"layer{li}_attn_K_mean"] = aux.get("attn_K_mean", 0.0)
                aux_out[f"layer{li}_attn_c_mean"] = aux.get("attn_c_mean", 0.0)
                aux_out[f"layer{li}_mlp_z2_mean"] = aux.get("mlp_z2_mean", 0.0)
                aux_out[f"layer{li}_mlp_K_mean"] = aux.get("mlp_K_mean", 0.0)
                aux_out[f"layer{li}_mlp_c_mean"] = aux.get("mlp_c_mean", 0.0)

            if return_full_states and return_aux:
                for k, v in aux.items():
                    if k.startswith("attn_") or k.startswith("mlp_"):
                        if isinstance(v, torch.Tensor) and v.dim() == 3:
                            aux_out[f"layer{li}_{k}"] = v.detach()

        s = self.ln_f(s)
        logits = self.lm_head(s)

        if return_state:
            return logits, aux_out, tuple(state_out_all)
        return logits, aux_out


def _demo():
    torch.manual_seed(0)
    T_TEST = 256

    cfg = PPConfig(
        vocab_size=32000,
        max_seq_len=T_TEST,
        d_model=256,
        n_heads=8,
        n_layers=4,
        d_ff=1024,
        dropout=0.0,
        detach_gates=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on {device}")

    m = PPTransformerLM(cfg).to(device)
    x = torch.randint(0, cfg.vocab_size, (2, T_TEST), device=device)

    # Warmup
    for _ in range(3):
        _ = m(x)

    import time
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(5):
        _ = m(x)
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.time()

    print(f"Avg time per batch (T={T_TEST}): {(end - start)/5:.4f}s")


if __name__ == "__main__":
    _demo()
