# pp_transformer.py
# Predictive-processing causal Transformer LM with deterministic expected vs unexpected uncertainty.
# No k-sampling, no ensembles.
#
# Changes vs vanilla Transformer:
# - Per-layer, per-sublayer, per-sequence control states that evolve causally over t:
#   - R(t): expected noise baseline (aleatoric proxy), slow, log-space update with lag
#   - P(t): belief uncertainty (epistemic proxy), updated via process noise Q(t)
#   - M(t): persistence trace of normalized surprise z2(t)
#   - V(t): volatility trace of normalized surprise z2(t)
#   - E(t): eligibility trace (involvement) used to gate R updates
# - Each sublayer produces:
#   - evidence update u(t)
#   - predicted update u_hat(t)
#   - prediction error eps(t) = u(t) - u_hat(t)
#   - error energy e(t) = mean(eps(t)^2)
# - Normalized surprise uses lagged R:
#   - z2(t) = e(t) / R(t-1)
# - Unexpected uncertainty uses persistence + volatility:
#   - c(t) = sigmoid(alpha*(M(t)-beta) + gamma*(V(t)-v0))
# - Process noise, gain, and fusion:
#   - Q(t) = Q0 + Q1*c(t)
#   - P_prior(t) = P(t-1) + Q(t)
#   - K(t) = P_prior(t) / (P_prior(t) + R(t-1))
#   - u_fused(t) = u_hat(t) + K(t)*(u(t) - u_hat(t))
# - Anti-optimizer-hacking:
#   - Gate computations use detached statistics when detach_gates=True
#   - Anchored sensory surprise delta(t) is computed from a tied linear head on the current state:
#     delta(t) = -log p_t(x_{t+1})
#   - Plasticity gate G(t) = sigmoid(k_g*(delta(t) - EMA(delta)(t)))

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Dict, Optional, List

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import jit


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

    # Expected-noise update (log-space), with eligibility and plasticity gating
    eta_R: float = 0.01  # Balanced: 0.02 was unstable, 0.005 too slow

    # Eligibility trace EMA
    lam_E: float = 0.05

    # Persistence trace EMA (for z2)
    lam_M: float = 0.05

    # Volatility trace EMA
    lam_V: float = 0.05

    # Anchored surprise EMA and gate scaling
    lam_delta: float = 0.05
    k_g: float = 0.5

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

    # Anti-optimizer-hacking
    detach_gates: bool = True

    # === NEW: Relational Learning System ===
    # Disentangled embeddings (content/position subspaces)
    use_disentangled: bool = False
    
    # Fast weights (Hebbian in-context learning)
    use_fast_weights: bool = False
    eta_fast: float = 0.05          # Fast weight learning rate
    lambda_fast: float = 0.95       # Fast weight decay
    max_fast_norm: float = 1.0      # Fast weight magnitude cap
    
    # Structural surprise
    S0: float = 1.0                 # Structural noise baseline
    eta_S: float = 0.02             # Structural noise update rate
    alpha_struct: float = 0.5       # Weight for structural vs token surprise
    
    # Neuromodulated Gating Parameters (Gaussian Model)
    gate_target_z: float = 1.0      # Target log(z2) for maximum update (Goldilocks zone)
    gate_width: float = 4.0         # Width (variance) of the Gaussian gate (Optimized for Crop)
    gate_k: float = 5.0             # Sensitivity to gain (K) - boost plasticity (Optimized for Crop)
    
    # === ENCODER-DECODER ARCHITECTURE ===
    use_encoder_decoder: bool = False  # Enable encoder-decoder mode
    n_encoder_layers: int = 2          # Number of bidirectional encoder layers
    
    # === ROTARY POSITION EMBEDDINGS (RoPE) ===
    use_rope: bool = False             # Use Rotary Position Embeddings for relative position
    rope_base: float = 10000.0         # Base frequency for RoPE rotations


@torch.jit.script
def _clamp_log(x: torch.Tensor, min_log: float, max_log: float) -> torch.Tensor:
    x = torch.clamp(x, min=1e-12)
    lx = torch.log(x)
    return torch.clamp(lx, min=min_log, max=max_log)


@torch.jit.script
def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


@torch.jit.script
def _causal_ema_scan(x: torch.Tensor, lam: float, x0: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    Causal EMA over sequence dimension.
    x: [B, T, 1]
    lam in [0,1]
    x0: [B, 1, 1] initial state (optional, default zeros)
    returns: [B, T, 1]
    """
    B, T, _ = x.shape
    # Pre-allocate output to avoid concatenation overhead
    y = torch.empty_like(x)

    # Handle optional x0 logic
    if x0 is None:
        prev = torch.zeros((B, 1, 1), device=x.device, dtype=x.dtype)
    else:
        prev = x0

    # The loop runs entirely in C++ backend
    for t in range(T):
        prev = (1.0 - lam) * prev + lam * x[:, t:t+1, :]
        y[:, t:t+1, :] = prev
    return y


# === ROTARY POSITION EMBEDDING (RoPE) HELPERS ===
def _compute_rope_freqs(dim: int, max_seq_len: int, base: float = 10000.0, device=None):
    """Precompute rotation frequencies for RoPE."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device)
    freqs = torch.einsum('i,j->ij', t, inv_freq)  # [T, dim/2]
    # Return cos and sin caches
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, dim]
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply rotary position embeddings to queries or keys.
    x: [B, H, T, d_head]
    cos, sin: [T, d_head] precomputed
    """
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # [1, 1, T, d_head]
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    
    # Split into two halves and rotate
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    
    # Rotation: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
    return torch.cat([
        x1 * cos[..., :x1.shape[-1]] - x2 * sin[..., :x1.shape[-1]],
        x1 * sin[..., :x1.shape[-1]] + x2 * cos[..., :x1.shape[-1]]
    ], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # Resid drop only, attn drop handled by SDPA
        self.resid_drop = nn.Dropout(cfg.dropout)
        
        # === RoPE: Precompute cos/sin caches ===
        if cfg.use_rope:
            cos, sin = _compute_rope_freqs(self.d_head, cfg.max_seq_len, cfg.rope_base)
            self.register_buffer('rope_cos', cos)
            self.register_buffer('rope_sin', sin)

    def forward(
        self, 
        x: torch.Tensor, 
        fast_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Standard forward. Returns output and optionally (k, x_input) for fast weight updates.
        """
        B, T, D = x.shape
        H = self.cfg.n_heads
        
        # Save input for fast weight update
        x_input = x 

        qkv = self.qkv(x)
        q, k, v = qkv.split(D, dim=-1)
        
        # === APPLY FAST WEIGHTS ===
        # fast_weight: [D, D] matrix mapping input -> key
        if fast_weight is not None:
            # k_pred = x @ fast_weight.T
            # fast_weight maps from D -> D
            # We assume fast_weight was updated with outer(k, x). So W ~ k * x^T.
            # Then W * x ~ k * (x^T * x).
            # So k_pred = linear(x, fast_weight)
            k_fast = F.linear(x, fast_weight)  # [B, T, D]
            k = k + k_fast

        # Reshape for Flash Attention: [B, H, T, d_head]
        q = q.view(B, T, H, self.d_head).transpose(1, 2)
        k_out = k  # Save modified k for updates? Or original? 
                   # Based on "Fire together", we likely want the Resulting Key that led to success?
                   # Or the Target Key? standard K is the "correct" key. K_fast is the bias.
                   # For Hebbian update, we usually associate (Input, Target Key).
                   # So we should return the original K (from weights)?
                   # Let's return the k used for attention.
        
        k = k.view(B, T, H, self.d_head).transpose(1, 2)
        v = v.view(B, T, H, self.d_head).transpose(1, 2)
        
        # === APPLY RoPE: Inject relative position into attention ===
        if self.cfg.use_rope:
            q = _apply_rope(q, self.rope_cos, self.rope_sin)
            k = _apply_rope(k, self.rope_cos, self.rope_sin)

        # PyTorch 2.0+ optimized attention
        out = F.scaled_dot_product_attention(
            q, k, v, 
            dropout_p=self.cfg.dropout if self.training else 0.0, 
            is_causal=True
        )

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.resid_drop(self.proj(out))
        
        # Return k (reshaped back to B,T,D) and x for updates
        # Need k in [B,T,D]
        k_ret = k.transpose(1, 2).contiguous().view(B, T, D)
        
        return out, k_ret, x_input

    def forward_step(
        self, 
        x: torch.Tensor, 
        cache: Optional[Dict[str, torch.Tensor]] = None,
        fast_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Incremental attention for a single step.
        x: [B,1,D]
        cache: {"k": [B,H,T,d_head], "v": [B,H,T,d_head]} or None
        returns: y [B,1,D], updated cache, k_curr [B,1,D], x_curr [B,1,D]
        """
        B, T, D = x.shape
        assert T == 1
        H = self.cfg.n_heads
        
        x_input = x

        qkv = self.qkv(x)
        q, k, v = qkv.split(D, dim=-1)
        
        # === APPLY FAST WEIGHTS ===
        if fast_weight is not None:
            k_fast = F.linear(x, fast_weight)
            k = k + k_fast

        # Save current k for return (before reshaping)
        k_current = k.clone()

        q = q.view(B, 1, H, self.d_head).transpose(1, 2)  # [B,H,1,d]
        k = k.view(B, 1, H, self.d_head).transpose(1, 2)
        v = v.view(B, 1, H, self.d_head).transpose(1, 2)
        
        # === APPLY RoPE at current position ===
        if self.cfg.use_rope:
            # Current position = length of existing cache
            pos = 0 if cache is None or "k" not in cache else cache["k"].shape[2]
            # Get cos/sin for just this position
            cos_pos = self.rope_cos[pos:pos+1].unsqueeze(0).unsqueeze(0)  # [1,1,1,d]
            sin_pos = self.rope_sin[pos:pos+1].unsqueeze(0).unsqueeze(0)
            q = _apply_rope(q, self.rope_cos[pos:pos+1], self.rope_sin[pos:pos+1])
            k = _apply_rope(k, self.rope_cos[pos:pos+1], self.rope_sin[pos:pos+1])

        if cache is None or "k" not in cache:
            k_cat = k
            v_cat = v
        else:
            k_cat = torch.cat([cache["k"], k], dim=2)
            v_cat = torch.cat([cache["v"], v], dim=2)

        att = (q @ k_cat.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_head))
        att = F.softmax(att, dim=-1)
        # dropout...
        y = att @ v_cat

        y = y.transpose(1, 2).contiguous().view(B, 1, D)
        y = self.resid_drop(self.proj(y))

        return y, {"k": k_cat, "v": v_cat}, k_current, x_input


class MLP(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.cfg = cfg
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


# ==============================================================================
# ENCODER-DECODER COMPONENTS
# ==============================================================================

class BidirectionalSelfAttention(nn.Module):
    """Self-attention without causal mask - sees all positions."""
    
    def __init__(self, cfg: PPConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads
        
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: [B, T, D]
        mask: Optional [B, T] boolean mask (True = attend, False = ignore)
        returns: [B, T, D]
        """
        B, T, D = x.size()
        H = self.cfg.n_heads
        d_head = self.d_head
        
        qkv = self.qkv(x)
        q, k, v = qkv.split(D, dim=2)
        
        q = q.view(B, T, H, d_head).transpose(1, 2)
        k = k.view(B, T, H, d_head).transpose(1, 2)
        v = v.view(B, T, H, d_head).transpose(1, 2)
        
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(d_head))
        
        # Apply mask if provided (padding mask)
        if mask is not None:
            # mask: [B, T] -> [B, 1, 1, T] for broadcasting
            mask = mask.unsqueeze(1).unsqueeze(2)
            att = att.masked_fill(~mask, float('-inf'))
        
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        y = self.resid_drop(self.proj(y))
        
        return y


class CrossAttention(nn.Module):
    """Cross-attention: decoder queries attend to encoder key/values."""
    
    def __init__(self, cfg: PPConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads
        
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.kv_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
    
    def forward(
        self, 
        x: torch.Tensor,           # decoder hidden: [B, T_dec, D]
        encoder_out: torch.Tensor, # encoder output: [B, T_enc, D]
        encoder_mask: Optional[torch.Tensor] = None  # [B, T_enc]
    ) -> torch.Tensor:
        B, T_dec, D = x.size()
        _, T_enc, _ = encoder_out.size()
        H = self.cfg.n_heads
        d_head = self.d_head
        
        q = self.q_proj(x).view(B, T_dec, H, d_head).transpose(1, 2)
        kv = self.kv_proj(encoder_out)
        k, v = kv.split(D, dim=2)
        k = k.view(B, T_enc, H, d_head).transpose(1, 2)
        v = v.view(B, T_enc, H, d_head).transpose(1, 2)
        
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(d_head))
        
        if encoder_mask is not None:
            mask = encoder_mask.unsqueeze(1).unsqueeze(2)
            att = att.masked_fill(~mask, float('-inf'))
        
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T_dec, D)
        y = self.resid_drop(self.out_proj(y))
        
        return y


class EncoderBlock(nn.Module):
    """Bidirectional encoder block: Self-Attention + FFN (no causal mask)."""
    
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.attn = BidirectionalSelfAttention(cfg)
        self.mlp = MLP(cfg)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x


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
    device = e_seq.device
    dtype = e_seq.dtype

    # Pre-allocate all outputs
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

        # Process noise and belief uncertainty - scaled by R to maintain relative plasticity
        Q = (Q0 + Q1 * c) * R_minus
        P_prior = torch.clamp(P + Q, min=min_var)

        # Gain from belief uncertainty and expected noise (lagged)
        K = P_prior / torch.clamp(P_prior + R_minus, min=min_var)

        # Expected noise update in log-space, gated by eligibility and anchored plasticity gate
        update_term = E * G_t * (z2 - 1.0)
        update_term = torch.clamp(update_term, -5.0, 5.0)  # Tightened from ±10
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
    device = e_seq.device
    dtype = e_seq.dtype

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
        R_minus = torch.clamp(R_minus, min=min_var, max=1e6)  # Clamp max R to prevent accumulation explosion

        e_t = e_seq[:, t:t+1, :]
        phi_t = phi_seq[:, t:t+1, :]
        G_t = G_seq[:, t:t+1, :]

        # Clamp z2 to prevent gate explosion if R is small
        z2 = torch.clamp(e_t / R_minus, max=1e6) 
        
        E = (1.0 - lam_E) * E + lam_E * phi_t
        M = (1.0 - lam_M) * M + lam_M * z2
        V = (1.0 - lam_V) * V + lam_V * (z2 - 1.0) * (z2 - 1.0)
        V = torch.clamp(V, min=0.0, max=1e6) # Clamp V
        
        c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        Q = (Q0 + Q1 * c) * R_minus
        P_prior = torch.clamp(P + Q, min=min_var, max=1e6) # Clamp P
        
        K = P_prior / torch.clamp(P_prior + R_minus, min=min_var)
        
        # Clamp update term to avoid massive jumps
        update_term = E * G_t * (z2 - 1.0)
        update_term = torch.clamp(update_term, -5.0, 5.0)  # Tightened from ±10
        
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
        
        # Optional cross-attention for encoder-decoder mode
        self.cross_attn = None
        self.ln_cross = None
        if cfg.use_encoder_decoder:
            self.cross_attn = CrossAttention(cfg)
            self.ln_cross = nn.LayerNorm(cfg.d_model)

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

        # Handle Manual R Override
        current_init_R = init_states["R"]
        current_eta_R = self.cfg.eta_R
        
        if force_r_value is not None:
             # Override Init R
             current_init_R = torch.full_like(current_init_R, float(force_r_value))
             # Disable R updates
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
        encoder_out: Optional[torch.Tensor] = None,  # [B, T_enc, D] for cross-attention
        encoder_mask: Optional[torch.Tensor] = None,   # [B, T_enc] mask
        fast_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
        B, T, _ = s.shape
        device = s.device
        dtype = s.dtype

        aux_all: Dict[str, torch.Tensor] = {}

        # Attention sublayer
        x = self.ln1(s)
        u, k_ret, x_ret = self.attn(x, fast_weight=fast_weight)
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
        
        # Pass force_r_value
        s, aux, aux_full, attn_state_out = self._gated_fuse(
            s, u, u_hat, G_seq, init_attn, force_r_value=force_r_value, use_jit=True
        )
        
        # Inject fast_weight signals into aux_full if return_full_states is True (or always? for update)
        # We need these for the update step in LM.forward, even if not returning full states to user.
        # But LM.forward uses return_full_states to decide whether to grab everything.
        # Let's ensure we return them if we need them for update.
        # BUT PPTransformerLM logic iterates blocks and calls _update_fast_weights. 
        # It needs k_ret and x_ret.
        # Let's attach them to aux_full unconditionally, but only extract if needed.
        if k_ret is not None:
            aux_full["k_fast"] = k_ret
        if x_ret is not None:
            aux_full["x_fast"] = x_ret

        aux_all.update({f"attn_{k}": v for k, v in aux.items()})
        if return_full_states or fast_weight is not None or self.cfg.use_fast_weights:
            for k, v in aux_full.items():
                aux_all[f"attn_{k}"] = v

        # Cross-attention sublayer (encoder-decoder mode)
        if self.cross_attn is not None and encoder_out is not None:
            s = s + self.cross_attn(self.ln_cross(s), encoder_out, encoder_mask)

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

    def forward_step(
        self,
        s: torch.Tensor,                 # [B,1,D]
        G_seq: torch.Tensor,             # [B,1,1]
        cache: Optional[Dict[str, torch.Tensor]] = None,
        force_r_value: Optional[float] = None,
        state_in: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
        encoder_out: Optional[torch.Tensor] = None,
        encoder_mask: Optional[torch.Tensor] = None,
        fast_weight: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]:
        B, T, _ = s.shape
        assert T == 1
        device = s.device
        dtype = s.dtype

        aux_ret = {}

        # Attention sublayer
        x = self.ln1(s)
        u, cache_out, k_ret, x_ret = self.attn.forward_step(x, cache, fast_weight=fast_weight)
        if k_ret is not None:
             aux_ret["attn_k_fast"] = k_ret
        if x_ret is not None:
             aux_ret["attn_x_fast"] = x_ret
             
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
            s, u, u_hat, G_seq, init_attn, force_r_value=force_r_value, use_jit=False
        )

        # Also return z2 and K for fast weight updates
        if self.cfg.use_fast_weights:
             aux_ret["attn_z2"] = aux_full["z2"]
             aux_ret["attn_K"] = aux_full["K"]
             aux_ret["attn_c"] = aux_full.get("c", None)

        # Cross-attention sublayer (encoder-decoder mode)
        if self.cross_attn is not None and encoder_out is not None:
             s = s + self.cross_attn(self.ln_cross(s), encoder_out, encoder_mask)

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
            s, u, u_hat, G_seq, init_mlp, force_r_value=force_r_value, use_jit=False
        )

        state_out = {"attn": attn_state_out, "mlp": mlp_state_out}
        return s, cache_out, state_out, aux_ret


class PPTransformerLM(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.cfg = cfg
        
        # === Embedding setup ===
        if cfg.use_disentangled:
            # Disentangled: content and position in separate subspaces
            d_content = cfg.d_model // 2
            d_position = cfg.d_model - d_content  # Handle odd d_model
            self.tok_emb = nn.Embedding(cfg.vocab_size, d_content)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, d_position)
            self.d_content = d_content
            self.d_position = d_position
        else:
            # Standard: content + position added together
            self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
            self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
            self.d_content = cfg.d_model
            self.d_position = cfg.d_model
        
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([PPBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        
        # === ENCODER (bidirectional) for encoder-decoder mode ===
        self.encoder_blocks = None
        self.ln_enc = None
        if cfg.use_encoder_decoder:
            self.encoder_blocks = nn.ModuleList([
                EncoderBlock(cfg) for _ in range(cfg.n_encoder_layers)
            ])
            self.ln_enc = nn.LayerNorm(cfg.d_model)

        # lm_head - for disentangled, we only use content subspace for prediction
        if cfg.use_disentangled:
            self.lm_head = nn.Linear(cfg.d_model // 2, cfg.vocab_size, bias=False)
            # Can't tie weights directly when dimensions differ
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.tok_emb.weight

        # gating normalization for anchored surprise head
        self.gate_ln = nn.LayerNorm(cfg.d_model)
        
        # === Fast weights storage (per-layer, initialized on first forward) ===
        if cfg.use_fast_weights:
            self.register_buffer('fast_weights_initialized', torch.tensor(False))
            # Will be initialized lazily with correct shapes
            self._fast_k = None
            self._fast_v = None
            # Structural surprise baseline
            self.register_buffer('S', torch.tensor(cfg.S0))
        
        # Task-type for specialized gating (set externally before generation)
        self._current_task_type = None

        self.apply(self._init_weights)
    
    def set_task_type(self, task_type: str):
        """Set current task type for task-specific update rules."""
        self._current_task_type = task_type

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

    def _anchored_gate_G(self, s: torch.Tensor, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Computes anchored surprise delta(t) from a tied linear head on current state s.
        delta(t) = -log p_t(x_{t+1})
        G(t) = sigmoid(k_g*(delta(t) - EMA(delta)(t)))
        Returns:
        - G_seq: [B,T,1]
        - delta_seq: [B,T,1]
        """
        B, T, _ = s.shape
        s_g = self.gate_ln(s)
        
        # For disentangled mode, use only content subspace for gate logits
        if self.cfg.use_disentangled:
            s_g_content = s_g[:, :, :self.d_content]
            gate_logits = F.linear(s_g_content, self.tok_emb.weight)  # [B,T,V]
        else:
            # tied head without extra params
            gate_logits = F.linear(s_g, self.tok_emb.weight)  # [B,T,V]
        logp = F.log_softmax(gate_logits, dim=-1)          # [B,T,V]

        # delta for positions 0..T-2 uses target idx[:,t+1]
        tgt = idx[:, 1:]                                   # [B,T-1]
        logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # [B,T-1]
        delta = -logp_next.unsqueeze(-1)                   # [B,T-1,1]

        delta_seq = torch.zeros((B, T, 1), device=s.device, dtype=s.dtype)
        # Fix label leakage: shift delta so at step t we see surprise of x_t (computed from t-1)
        # delta was [surprise(x_1), ..., surprise(x_T)]
        # We assign it to [1, ..., T]
        delta_seq[:, 1:, :] = delta

        bar = _causal_ema_scan(delta_seq, self.cfg.lam_delta)
        g = delta_seq - bar
        G_seq = torch.sigmoid(self.cfg.k_g * g)

        if self.cfg.detach_gates:
            return G_seq.detach(), delta_seq.detach()
        return G_seq, delta_seq

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        force_r_value: Optional[float] = None,
        state_in: Optional[Tuple[Dict[str, Dict[str, torch.Tensor]], ...]] = None,
        return_state: bool = False,
        encoder_out: Optional[torch.Tensor] = None,   # [B, T_enc, D] for cross-attention
        encoder_mask: Optional[torch.Tensor] = None    # [B, T_enc] mask
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"T={T} > max_seq_len={self.cfg.max_seq_len}")

        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        
        # === Embedding: disentangled vs standard ===
        if self.cfg.use_disentangled:
            # Concatenate content and position subspaces
            content = self.tok_emb(idx)  # [B, T, d_content]
            position = self.pos_emb(pos).expand(B, -1, -1)  # [B, T, d_position]
            s = torch.cat([content, position], dim=-1)  # [B, T, d_model]
        else:
            # Standard: add content and position
            s = self.tok_emb(idx) + self.pos_emb(pos)
        s = self.drop(s)

        aux_out: Dict[str, torch.Tensor] = {}

        state_out_all = []
        for li, blk in enumerate(self.blocks):
            # Anchored gate computed from current state (multi-timescale, low-latency channel)
            G_seq, delta_seq = self._anchored_gate_G(s, idx)
            layer_state_in = None
            if state_in is not None:
                layer_state_in = state_in[li]
            s, aux, layer_state_out = blk(
                s,
                G_seq,
                return_full_states=return_full_states,
                force_r_value=force_r_value,
                state_in=layer_state_in,
                encoder_out=encoder_out,      # Pass encoder output for cross-attention
                encoder_mask=encoder_mask,
                fast_weight=self.get_fast_weight(li)
            )
            
            # Fast weight update
            if self.cfg.use_fast_weights and "attn_k_fast" in aux and "attn_x_fast" in aux:
                # attn_k_fast in aux_full? forward returns aux_all where keys are prefixed.
                # PPBlock puts "k_fast" into aux_full. PPBlock prefixing logic:
                # "aux_all[f'attn_{k}'] = v"
                # So key is "attn_k_fast".
                k_fast = aux["attn_k_fast"]
                x_fast = aux["attn_x_fast"]
                # z2/K/c are also in aux (prefixed)
                z2 = aux.get("attn_z2", None)
                K_val = aux.get("attn_K", None)
                c_val = aux.get("attn_c", None)
                
                if z2 is not None and K_val is not None:
                     self._update_fast_weights(li, k_fast, x_fast, z2, K_val, c_val=c_val, task_type=self._current_task_type)

            if return_state:
                state_out_all.append(layer_state_out)

            if return_aux:
                aux_out[f"layer{li}_delta_mean"] = delta_seq.mean().detach()
                aux_out[f"layer{li}_attn_z2_mean"] = aux.get("attn_z2_mean", 0.0)
                aux_out[f"layer{li}_attn_K_mean"] = aux.get("attn_K_mean", 0.0)
                aux_out[f"layer{li}_attn_c_mean"] = aux.get("attn_c_mean", 0.0)
                aux_out[f"layer{li}_mlp_z2_mean"] = aux.get("mlp_z2_mean", 0.0)
                aux_out[f"layer{li}_mlp_K_mean"] = aux.get("mlp_K_mean", 0.0)
                aux_out[f"layer{li}_mlp_c_mean"] = aux.get("mlp_c_mean", 0.0)

            if return_full_states and return_aux:
                # store full sequences for downstream metrics (AUC, Spearman, ratios)
                aux_out[f"layer{li}_delta"] = delta_seq.detach()
                for k, v in aux.items():
                    if k.startswith("attn_") or k.startswith("mlp_"):
                        if isinstance(v, torch.Tensor) and v.dim() == 3:
                            aux_out[f"layer{li}_{k}"] = v.detach()

        s = self.ln_f(s)
        
        # === LM Head: use only content subspace for disentangled ===
        if self.cfg.use_disentangled:
            s_content = s[:, :, :self.d_content]  # Extract content subspace
            logits = self.lm_head(s_content)
        else:
            logits = self.lm_head(s)

        if return_state:
            return logits, aux_out, tuple(state_out_all)
        return logits, aux_out

    def reset_fast_weights(self):
        """Reset fast weights to zero. Call this at the start of each new context."""
        if not self.cfg.use_fast_weights:
            return
        if self._fast_k is not None:
            self._fast_k.zero_()
        if self._fast_v is not None:
            self._fast_v.zero_()
        if hasattr(self, 'S'):
            self.S.fill_(self.cfg.S0)

    def encode(
        self, 
        idx: torch.Tensor,               # [B, T_enc] input tokens
        mask: Optional[torch.Tensor] = None  # [B, T_enc] attention mask
    ) -> torch.Tensor:
        """
        Encode input with bidirectional attention (no causal mask).
        Returns encoder output for decoder cross-attention.
        """
        if self.encoder_blocks is None:
            raise RuntimeError("encode() called but use_encoder_decoder=False")
        
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        
        # Embedding (same as decoder)
        if self.cfg.use_disentangled:
            content = self.tok_emb(idx)
            position = self.pos_emb(pos).expand(B, -1, -1)
            h = torch.cat([content, position], dim=-1)
        else:
            h = self.tok_emb(idx) + self.pos_emb(pos)
        h = self.drop(h)
        
        # Bidirectional encoder layers
        for enc_block in self.encoder_blocks:
            h = enc_block(h, mask)
        
        h = self.ln_enc(h)
        return h


    def _init_fast_weights(self, device, dtype):
        """Lazily initialize fast weight tensors with correct shapes."""
        if self._fast_k is None:
            # Fast weights for keys: per-layer, shape matches qkv projection
            d = self.cfg.d_model
            n_layers = self.cfg.n_layers
            self._fast_k = torch.zeros(n_layers, d, d, device=device, dtype=dtype)
            self._fast_v = torch.zeros(n_layers, d, d, device=device, dtype=dtype)

    def _update_fast_weights(
        self, 
        layer_idx: int, 
        k: torch.Tensor, 
        x: torch.Tensor, 
        z2: torch.Tensor,
        K_val: torch.Tensor,
        c_val: torch.Tensor = None,
        task_type: str = None
    ):
        """
        Update fast weights for a layer using Hebbian rule with TASK-SPECIFIC gating.
        
        Based on empirical analysis:
        - CROP: z2 and c are excellent error signals → use z2+c gating
        - TRANSLATE: K is the best error signal → use K gating only  
        - FLIP: No reliable signals → disable updates entirely
        - COMPOSE/RECOLOR: c is the only usable signal → use c gating
        - Default: K-gated + z2 reinforcement
        
        Args:
            layer_idx: Which layer to update
            k: Key activations [B, T, d]
            x: Input activations [B, T, d]  
            z2: Surprise/Correctness signal [B, T, 1]
            K_val: Gain/Error signal [B, T, 1]
            c_val: Change-point signal [B, T, 1] (optional)
            task_type: Task type string for specialized gating
        """
        if not self.cfg.use_fast_weights:
            return
        
        # === CRITICAL: Only update fast weights during inference ===
        # During training, in-place modifications break gradient computation.
        # Fast weights are for in-context learning at inference time.
        if self.training:
            return
        # === FLIP: No reliable signals - disable updates ===
        if task_type == "flip":
            return
        
        # Initialize if needed
        if self._fast_k is None:
            self._init_fast_weights(k.device, k.dtype)
        
        # === Gaussian Neuromodulated Gating (Goldilocks Zone) ===
        # Visual analysis shows Correct tokens cluster around log(z2) ~ 1.0 (Expected Surprise)
        # while Wrong tokens cluster at log(z2) ~ 0 (Confident Hallucinations) or > 3 (Confusion).
        # We target the "Healthy Surprise" zone.
        
        # 1. Compute Log-Contrastive Signal
        log_z2 = torch.log(z2 + 1e-6)
        
        # 2. Compute Gaussian Gate: exp( - (x - mu)^2 / (2*sigma^2) )
        # We use a simplified form: exp( - (log_z2 - target)^2 / width )
        # And we modulate by K (Gain) to allow plasticity when uncertain.
        
        diff = log_z2 - self.cfg.gate_target_z
        gaussian_term = torch.exp( - (diff ** 2) / self.cfg.gate_width )
        
        # Combined Gate: Gaussian * Sigmoid(Gain)
        # If K is high, we are more open to updates.
        # We can use K as a multiplier or a bias.
        # Let's use K to widen the gate? Or just scale it.
        # Simple: Gate = Gaussian * (1 + k*K)
        
        gate = gaussian_term * (1.0 + self.cfg.gate_k * K_val)
        
        # 3. Compute Hebbian Update
        # Weighted sum of outer products: sum( gate * k * x^T )
        
        modulation_weight = gate.squeeze(-1) * self.cfg.eta_fast
        dw = torch.einsum('bt,btd,bte->de', modulation_weight, k, x)
        
        # 4. Update Fast Weights (In-Place with Decay)
        # self._fast_k is shape [n_layers, d, d]
        
        with torch.no_grad():
            # Apply decay
            self._fast_k[layer_idx] *= self.cfg.lambda_fast
            
            # Add update
            self._fast_k[layer_idx] += dw
            
            # Clip norm
            if self.cfg.max_fast_norm > 0:
                norm = torch.norm(self._fast_k[layer_idx])
                if norm > self.cfg.max_fast_norm:
                    self._fast_k[layer_idx] *= (self.cfg.max_fast_norm / (norm + 1e-6))

    def get_fast_weight(self, layer_idx: int) -> Optional[torch.Tensor]:
        """Get fast weight matrix for a layer, or None if not using fast weights."""
        if not self.cfg.use_fast_weights or self._fast_k is None:
            return None
        return self._fast_k[layer_idx]

    def compute_position_mapping(
        self,
        train_inputs: List[torch.Tensor],
        train_outputs: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute position mapping matrix M from train input/output pairs.
        
        M[i,j] = probability that input position i maps to output position j,
        computed by finding where the same values appear in input vs output.
        
        Args:
            train_inputs: List of [n_in] token tensors for each train pair
            train_outputs: List of [n_out] token tensors for each train pair
            
        Returns:
            M: [max_len, max_len] position mapping matrix (normalized)
        """
        max_len = self.cfg.max_seq_len
        M = torch.zeros(max_len, max_len, device=train_inputs[0].device)
        
        for inp, out in zip(train_inputs, train_outputs):
            n_in = len(inp)
            n_out = len(out)
            
            # For each unique value, find where it appears in input and output
            unique_vals = torch.unique(torch.cat([inp, out]))
            
            for v in unique_vals:
                # Skip special tokens (position embeddings shouldn't track these)
                if v >= self.cfg.vocab_size - 10:  # Rough heuristic for special tokens
                    continue
                    
                in_positions = (inp == v).nonzero(as_tuple=True)[0]
                out_positions = (out == v).nonzero(as_tuple=True)[0]
                
                if len(in_positions) == 0 or len(out_positions) == 0:
                    continue
                
                # Credit assignment: each (in_pos, out_pos) pair gets equal weight
                weight = 1.0 / (len(in_positions) * len(out_positions))
                
                for i_pos in in_positions:
                    for o_pos in out_positions:
                        # Convert to relative positions (0 to 1 scale)
                        rel_in = float(i_pos) / max(n_in - 1, 1)
                        rel_out = float(o_pos) / max(n_out - 1, 1)
                        
                        # Discretize to matrix indices
                        i_idx = int(rel_in * (max_len - 1))
                        j_idx = int(rel_out * (max_len - 1))
                        
                        M[i_idx, j_idx] += weight
        
        # Normalize rows to sum to 1 (or keep 0 if no mappings)
        row_sums = M.sum(dim=1, keepdim=True)
        row_sums = torch.clamp(row_sums, min=1e-8)
        M = M / row_sums
        
        return M

    def compute_structural_surprise(
        self,
        predicted_tokens: torch.Tensor,
        test_input: torch.Tensor,
        M: torch.Tensor,
        output_position: int,
    ) -> Tuple[float, int]:
        """
        Compute structural surprise: does the predicted token match what the
        position mapping M suggests?
        
        Args:
            predicted_tokens: [n] tokens predicted so far
            test_input: [n_in] test input tokens
            M: [max_len, max_len] position mapping matrix
            output_position: Current output position (0-indexed)
            
        Returns:
            z2_struct: Structural surprise (0 = matches, 1 = mismatch)
            expected_token: Token that M suggests should appear here
        """
        n_out = len(predicted_tokens) + 1  # +1 for current position
        n_in = len(test_input)
        max_len = M.shape[0]
        
        # Convert output position to relative, then to matrix index
        rel_out = float(output_position) / max(n_out - 1, 1)
        j_idx = int(rel_out * (max_len - 1))
        
        # Find which input position should contribute here (argmax of M[:, j])
        contributing_weights = M[:, j_idx]
        
        if contributing_weights.sum() < 1e-6:
            # No mapping info for this position
            return 0.0, -1
        
        # Weighted average of input positions
        positions = torch.arange(max_len, device=M.device, dtype=torch.float)
        avg_rel_in = (contributing_weights * positions).sum() / contributing_weights.sum() / (max_len - 1)
        
        # Convert back to actual input position
        expected_in_pos = int(avg_rel_in * (n_in - 1) + 0.5)
        expected_in_pos = min(max(expected_in_pos, 0), n_in - 1)
        
        expected_token = int(test_input[expected_in_pos].item())
        
        # If we have a predicted token, compare
        if len(predicted_tokens) > output_position:
            actual_token = int(predicted_tokens[output_position].item())
            z2_struct = 0.0 if actual_token == expected_token else 1.0
        else:
            z2_struct = 0.0  # Can't compute yet
        
        return z2_struct, expected_token

    def get_structurally_guided_logits(
        self,
        logits: torch.Tensor,
        expected_token: int,
        z2_struct: float,
        boost_strength: float = 2.0,
    ) -> torch.Tensor:
        """
        Adjust logits to boost the structurally expected token when z2_struct is high.
        
        Args:
            logits: [vocab_size] raw logits
            expected_token: Token that M suggests
            z2_struct: Structural surprise (0-1)
            boost_strength: How much to boost expected token
            
        Returns:
            Adjusted logits
        """
        if expected_token < 0 or expected_token >= logits.shape[-1]:
            return logits
        
        # Boost proportional to structural surprise
        # When z2_struct=1 (mismatch), strongly boost expected token
        boost = z2_struct * boost_strength
        
        adjusted = logits.clone()
        adjusted[..., expected_token] += boost
        
        return adjusted

    def forward_incremental(
        self,
        idx: torch.Tensor,
        cache: Optional[Tuple[Dict[str, torch.Tensor], ...]] = None,
        state_in: Optional[Tuple[Dict[str, Dict[str, torch.Tensor]], ...]] = None,
        gate_state: Optional[Dict[str, torch.Tensor]] = None,
        force_r_value: Optional[float] = None,
        encoder_out: Optional[torch.Tensor] = None,
        encoder_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Tuple[Dict[str, torch.Tensor], ...], Tuple[Dict[str, Dict[str, torch.Tensor]], ...], Dict[str, torch.Tensor]]:
        """
        Incremental forward that advances internal control states and KV cache.
        idx: [B,T_new]
        cache: per-layer attn KV caches
        state_in: per-layer control state dicts
        gate_state: {"bar": [B,1,1], "prev_logp": [B,V] or None, "t": int}
        """
        B, T_new = idx.shape
        device = idx.device

        if cache is None:
            cache = tuple({} for _ in range(len(self.blocks)))
        if state_in is None:
            state_in = tuple({} for _ in range(len(self.blocks)))
        if gate_state is None:
            gate_state = {
                "bar": torch.zeros((B, 1, 1), device=device),
                "prev_logp": None,
                "t": 0,
            }

        logits_out = []
        cache_out = list(cache)
        state_out_all = list(state_in)

        for t in range(T_new):
            token = idx[:, t:t+1]

            if gate_state["prev_logp"] is None:
                delta = torch.zeros((B, 1, 1), device=device)
            else:
                logp_prev = gate_state["prev_logp"]  # [B,V]
                if torch.any(token < 0) or torch.any(token >= self.cfg.vocab_size):
                    raise ValueError("Token id out of range for vocab_size in forward_incremental")
                delta = -logp_prev.gather(dim=-1, index=token).unsqueeze(-1)

            bar = gate_state["bar"]
            bar = (1.0 - self.cfg.lam_delta) * bar + self.cfg.lam_delta * delta
            g = delta - bar
            G_seq = torch.sigmoid(self.cfg.k_g * g)
            if self.cfg.detach_gates:
                G_seq = G_seq.detach()

            gate_state["bar"] = bar

            t_pos = int(gate_state["t"])
            if t_pos >= self.cfg.max_seq_len:
                t_pos = self.cfg.max_seq_len - 1
            pos_idx = torch.full((B, 1), t_pos, device=device, dtype=torch.long)
            
            # === Embedding: disentangled vs standard ===
            if self.cfg.use_disentangled:
                content = self.tok_emb(token)  # [B, 1, d_content]
                position = self.pos_emb(pos_idx)  # [B, 1, d_position]
                s = torch.cat([content, position], dim=-1)  # [B, 1, d_model]
            else:
                s = self.tok_emb(token) + self.pos_emb(pos_idx)
            s = self.drop(s)

            new_state_out = []
            new_state_out = []
            for li, blk in enumerate(self.blocks):
                s, cache_i, state_i, aux_i = blk.forward_step(
                    s,
                    G_seq,
                    cache=cache_out[li],
                    force_r_value=force_r_value,
                    state_in=state_in[li] if state_in is not None else None,
                    encoder_out=encoder_out,
                    encoder_mask=encoder_mask,
                    fast_weight=self.get_fast_weight(li)
                )
                
                # Fast weight update (Incremental)
                if self.cfg.use_fast_weights and "attn_k_fast" in aux_i:
                    k_fast = aux_i["attn_k_fast"]
                    x_fast = aux_i["attn_x_fast"]
                    z2 = aux_i.get("attn_z2", None)
                    K_val = aux_i.get("attn_K", None)
                    
                    if z2 is not None and K_val is not None:
                         self._update_fast_weights(li, k_fast, x_fast, z2, K_val)
                
                cache_out[li] = cache_i
                new_state_out.append(state_i)

            state_out_all = new_state_out

            s = self.ln_f(s)
            
            # === LM Head: use only content subspace for disentangled ===
            if self.cfg.use_disentangled:
                s_content = s[:, :, :self.d_content]
                logits = self.lm_head(s_content)
            else:
                logits = self.lm_head(s)
            logits_out.append(logits)

            s_g = self.gate_ln(s)
            # Gate logits: use content subspace for disentangled
            if self.cfg.use_disentangled:
                s_g_content = s_g[:, :, :self.d_content]
                gate_logits = F.linear(s_g_content, self.tok_emb.weight)
            else:
                gate_logits = F.linear(s_g, self.tok_emb.weight)
            gate_logp = F.log_softmax(gate_logits, dim=-1)
            gate_state["prev_logp"] = gate_logp.squeeze(1)
            gate_state["t"] = int(gate_state["t"]) + 1

        logits_cat = torch.cat(logits_out, dim=1)
        return logits_cat, tuple(cache_out), tuple(state_out_all), gate_state


def _demo():
    torch.manual_seed(0)
    # INCREASE T TO SEE REAL SPEEDUP
    T_TEST = 1024 
    
    cfg = PPConfig(
        vocab_size=32000,
        max_seq_len=T_TEST,
        d_model=256,
        n_heads=8,
        n_layers=4,
        d_ff=1024,
        dropout=0.0, # disable dropout for benchmarking
        detach_gates=True,
    )
    
    # Check for CUDA availability for accurate timing
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on {device}")
    
    m = PPTransformerLM(cfg).to(device)
    
    # OPTIONAL: Use torch.compile for the final 1.2x-1.5x boost
    # m = torch.compile(m) 

    x = torch.randint(0, cfg.vocab_size, (2, T_TEST), device=device)
    
    # Warmup
    print("Warming up...")
    for _ in range(5):
        _ = m(x)

    # Timing
    import time
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    
    for _ in range(10):
        logits, aux = m(x, return_aux=False)
        
    if device == "cuda":
        torch.cuda.synchronize()
    end = time.time()
    
    print(f"Avg time per batch (T={T_TEST}): {(end - start)/10:.4f}s")


if __name__ == "__main__":
    _demo()
