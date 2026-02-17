# precision_transformer_internal.py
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
from typing import Tuple, Dict, Optional

import math
import os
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

    # Expected-noise update (log-space), with eligibility and plasticity gating
    eta_R: float = 0.02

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
    detach_gates: bool = False
    # Gate control
    gate_mode: str = "anchored"  # anchored | always_on | always_off
    # Optional: use token surprise (delta) as error energy for control
    use_delta_e: bool = False
    # Optional: transform delta into error energy
    delta_e_mode: str = "raw"  # raw | abs_diff | sq_diff | entropy | nll_diff
    delta_e_scale: float = 1.0
    # Optional: apply gate directly to fusion/K for immediate trust modulation
    gate_fuse_mode: str = "none"  # none | k | fusion
    # Energy calibration options (off by default)
    energy_norm: str = "none"  # none | ema_zscore | robust_mad
    energy_norm_lam: float = 0.05
    energy_norm_eps: float = 1e-6
    energy_clip: Optional[float] = None  # <=1 => percentile, >1 => absolute cap
    energy_context_baseline: str = "off"  # off | token_type_bucket | position_bucket | local_entropy_bucket
    energy_persistence_filters: str = "off"  # off | fast_slow
    energy_persistence_lam: float = 0.05
    # Control safety constraints
    ctrl_K_slew_limit: Optional[float] = None
    ctrl_K_min: Optional[float] = None
    ctrl_K_max: Optional[float] = None
    ctrl_warmup_steps: int = 0
    # Chunk size for compiled control scan block.
    # Smaller values lower first-compile latency at the cost of slightly more kernel launches.
    control_scan_block_size: int = 16

def _clamp_log(x: torch.Tensor, min_log: float, max_log: float) -> torch.Tensor:
    x = torch.clamp(x, min=1e-12)
    lx = torch.log(x)
    return torch.clamp(lx, min=min_log, max=max_log)

def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)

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


@_disable_compile
def _k_slew_scan(K: torch.Tensor, delta: float) -> torch.Tensor:
    """Slew-rate limiter: clamp consecutive changes to ±delta."""
    B, T, D = K.shape
    out = torch.zeros_like(K)
    prev = K[:, 0:1, :]
    out[:, 0:1, :] = prev
    for t in range(1, T):
        cur = K[:, t:t+1, :]
        prev = torch.clamp(cur, prev - delta, prev + delta)
        out[:, t:t+1, :] = prev
    return out


# ------------------------------------------------------------------------------
# Chunked Scan Implementation (Balances Compile Time vs Runtime)
# ------------------------------------------------------------------------------

def _control_scan_block(
    e_blk: torch.Tensor,
    phi_blk: torch.Tensor,
    G_blk: torch.Tensor,
    logR: torch.Tensor,
    P: torch.Tensor,
    M: torch.Tensor,
    V: torch.Tensor,
    E: torch.Tensor,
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
    max_log_var: float,
):
    """
    Fixed-size block scan for torch.compile.
    Unrolls a small loop (size S) into a fused kernel.
    """
    B, S, _ = e_blk.shape
    K_blk = torch.empty_like(e_blk)
    z2_blk = torch.empty_like(e_blk)
    c_blk = torch.empty_like(e_blk)
    Rm_blk = torch.empty_like(e_blk)
    Rp_blk = torch.empty_like(e_blk)
    P_blk = torch.empty_like(e_blk)
    M_blk = torch.empty_like(e_blk)
    V_blk = torch.empty_like(e_blk)
    E_blk = torch.empty_like(e_blk)

    for t in range(S):
        R_minus = torch.exp(logR)
        R_minus = torch.clamp(R_minus, min=min_var)

        e_t = e_blk[:, t:t+1, :]
        phi_t = phi_blk[:, t:t+1, :]
        G_t = G_blk[:, t:t+1, :]

        z2 = e_t / R_minus

        E = (1.0 - lam_E) * E + lam_E * phi_t
        M = (1.0 - lam_M) * M + lam_M * z2
        diff = z2 - 1.0
        V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        V = torch.clamp(V, min=0.0)

        c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))

        Q = Q0 + Q1 * c
        P_prior = P + Q
        denom = P_prior + R_minus
        K = P_prior / torch.clamp(denom, min=min_var)

        update = E * G_t * diff
        logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        R_plus = torch.exp(logR)

        P = torch.clamp((1.0 - K) * P_prior, min=min_var)

        K_blk[:, t:t+1, :] = K
        z2_blk[:, t:t+1, :] = z2
        c_blk[:, t:t+1, :] = c
        Rm_blk[:, t:t+1, :] = R_minus
        Rp_blk[:, t:t+1, :] = R_plus
        P_blk[:, t:t+1, :] = P
        M_blk[:, t:t+1, :] = M
        V_blk[:, t:t+1, :] = V
        E_blk[:, t:t+1, :] = E

    return K_blk, z2_blk, c_blk, Rm_blk, Rp_blk, P_blk, M_blk, V_blk, E_blk, logR, P, M, V, E


def _control_scan_block_konly(
    e_blk: torch.Tensor,
    phi_blk: torch.Tensor,
    G_blk: torch.Tensor,
    logR: torch.Tensor,
    P: torch.Tensor,
    M: torch.Tensor,
    V: torch.Tensor,
    E: torch.Tensor,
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
    max_log_var: float,
):
    """
    Fixed-size block scan that only emits K(t).
    This is used on the train fast-path when full control traces are not needed.
    """
    B, S, _ = e_blk.shape
    K_blk = torch.empty_like(e_blk)

    for t in range(S):
        R_minus = torch.exp(logR)
        R_minus = torch.clamp(R_minus, min=min_var)

        e_t = e_blk[:, t:t+1, :]
        phi_t = phi_blk[:, t:t+1, :]
        G_t = G_blk[:, t:t+1, :]

        z2 = e_t / R_minus
        E = (1.0 - lam_E) * E + lam_E * phi_t
        M = (1.0 - lam_M) * M + lam_M * z2
        diff = z2 - 1.0
        V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        V = torch.clamp(V, min=0.0)

        c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        Q = Q0 + Q1 * c
        P_prior = P + Q
        denom = P_prior + R_minus
        K = P_prior / torch.clamp(denom, min=min_var)

        update = E * G_t * diff
        logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        P = torch.clamp((1.0 - K) * P_prior, min=min_var)

        K_blk[:, t:t+1, :] = K

    return K_blk, logR, P, M, V, E


def _control_scan_block_konly_stats(
    e_blk: torch.Tensor,
    phi_blk: torch.Tensor,
    G_blk: torch.Tensor,
    logR: torch.Tensor,
    P: torch.Tensor,
    M: torch.Tensor,
    V: torch.Tensor,
    E: torch.Tensor,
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
    max_log_var: float,
):
    """
    Fixed-size block scan for train/eval fast-path:
    emits K(t) and running sums for scalar diagnostics, without full traces.
    """
    B, S, _ = e_blk.shape
    K_blk = torch.empty_like(e_blk)
    sum_z2 = torch.zeros_like(logR)
    sum_c = torch.zeros_like(logR)
    sum_Rm = torch.zeros_like(logR)
    sum_Rp = torch.zeros_like(logR)
    sum_P = torch.zeros_like(logR)
    sum_M = torch.zeros_like(logR)
    sum_V = torch.zeros_like(logR)
    sum_E = torch.zeros_like(logR)

    for t in range(S):
        R_minus = torch.exp(logR)
        R_minus = torch.clamp(R_minus, min=min_var)

        e_t = e_blk[:, t:t+1, :]
        phi_t = phi_blk[:, t:t+1, :]
        G_t = G_blk[:, t:t+1, :]

        z2 = e_t / R_minus
        E = (1.0 - lam_E) * E + lam_E * phi_t
        M = (1.0 - lam_M) * M + lam_M * z2
        diff = z2 - 1.0
        V = (1.0 - lam_V) * V + lam_V * (diff * diff)
        V = torch.clamp(V, min=0.0)

        c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))
        Q = Q0 + Q1 * c
        P_prior = P + Q
        denom = P_prior + R_minus
        K = P_prior / torch.clamp(denom, min=min_var)

        update = E * G_t * diff
        logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
        R_plus = torch.exp(logR)
        P = torch.clamp((1.0 - K) * P_prior, min=min_var)

        K_blk[:, t:t+1, :] = K
        sum_z2 = sum_z2 + z2
        sum_c = sum_c + c
        sum_Rm = sum_Rm + R_minus
        sum_Rp = sum_Rp + R_plus
        sum_P = sum_P + P
        sum_M = sum_M + M
        sum_V = sum_V + V
        sum_E = sum_E + E

    return K_blk, sum_z2, sum_c, sum_Rm, sum_Rp, sum_P, sum_M, sum_V, sum_E, logR, P, M, V, E


def _try_compile_control_scan(fn, *, fullgraph: bool = True):
    if not hasattr(torch, "compile"):
        return fn
    try:
        return torch.compile(fn, fullgraph=fullgraph)
    except Exception:
        return fn


# Compile scan block kernels once.
# Full-trace kernel is opt-in because its backward graph can become very large.
_compile_trace_scan = os.environ.get("PP_COMPILE_CONTROL_SCAN_TRACES", "0") == "1"
if _compile_trace_scan:
    _compiled_control_scan_block = _try_compile_control_scan(_control_scan_block, fullgraph=True)
else:
    _compiled_control_scan_block = _control_scan_block
_compiled_control_scan_block_konly = _try_compile_control_scan(_control_scan_block_konly, fullgraph=True)
# Keep stats kernel eager by default: compiling it can create very large backward kernels.
_compiled_control_scan_block_konly_stats = _control_scan_block_konly_stats


def _control_scan_chunked(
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
    max_log_var: float,
    S: int = 64,
    return_traces: bool = True,
    return_stats: bool = False,
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[Dict[str, torch.Tensor]],
]:
    """
    Chunked scan wrapper.
    Iterates over T in blocks of size S, calling the compiled block function.
    """
    _, T, _ = e_seq.shape

    # Initialize states
    logR = _clamp_log(init_R, -max_log_var, max_log_var)
    P = torch.clamp(init_P, min=min_var)
    M = init_M
    V = torch.clamp(init_V, min=0.0)
    E = torch.clamp(init_E, min=0.0)

    # Collect chunk outputs and concatenate once to avoid many slice-write ops.
    K_blocks = []
    z2_blocks = [] if return_traces else None
    c_blocks = [] if return_traces else None
    Rm_blocks = [] if return_traces else None
    Rp_blocks = [] if return_traces else None
    P_blocks = [] if return_traces else None
    M_blocks = [] if return_traces else None
    V_blocks = [] if return_traces else None
    E_blocks = [] if return_traces else None
    if return_stats:
        sum_z2 = torch.zeros_like(logR)
        sum_c = torch.zeros_like(logR)
        sum_Rm = torch.zeros_like(logR)
        sum_Rp = torch.zeros_like(logR)
        sum_P = torch.zeros_like(logR)
        sum_M = torch.zeros_like(logR)
        sum_V = torch.zeros_like(logR)
        sum_E = torch.zeros_like(logR)
    else:
        sum_z2 = None
        sum_c = None
        sum_Rm = None
        sum_Rp = None
        sum_P = None
        sum_M = None
        sum_V = None
        sum_E = None

    n_chunks = T // S
    remainder = T % S

    for i in range(n_chunks):
        start = i * S
        end = start + S

        if return_traces:
            (
                K_blk,
                z2_blk,
                c_blk,
                Rm_blk,
                Rp_blk,
                P_blk,
                M_blk,
                V_blk,
                E_blk,
                logR,
                P,
                M,
                V,
                E,
            ) = _compiled_control_scan_block(
                e_seq[:, start:end, :],
                phi_seq[:, start:end, :],
                G_seq[:, start:end, :],
                logR,
                P,
                M,
                V,
                E,
                lam_E,
                lam_M,
                lam_V,
                eta_R,
                alpha,
                beta,
                gamma,
                v0,
                Q0,
                Q1,
                min_var,
                max_log_var,
            )
            K_blocks.append(K_blk)
            z2_blocks.append(z2_blk)
            c_blocks.append(c_blk)
            Rm_blocks.append(Rm_blk)
            Rp_blocks.append(Rp_blk)
            P_blocks.append(P_blk)
            M_blocks.append(M_blk)
            V_blocks.append(V_blk)
            E_blocks.append(E_blk)
        elif return_stats:
            (
                K_blk,
                s_z2,
                s_c,
                s_Rm,
                s_Rp,
                s_P,
                s_M,
                s_V,
                s_E,
                logR,
                P,
                M,
                V,
                E,
            ) = _compiled_control_scan_block_konly_stats(
                e_seq[:, start:end, :],
                phi_seq[:, start:end, :],
                G_seq[:, start:end, :],
                logR,
                P,
                M,
                V,
                E,
                lam_E,
                lam_M,
                lam_V,
                eta_R,
                alpha,
                beta,
                gamma,
                v0,
                Q0,
                Q1,
                min_var,
                max_log_var,
            )
            K_blocks.append(K_blk)
            sum_z2 = sum_z2 + s_z2
            sum_c = sum_c + s_c
            sum_Rm = sum_Rm + s_Rm
            sum_Rp = sum_Rp + s_Rp
            sum_P = sum_P + s_P
            sum_M = sum_M + s_M
            sum_V = sum_V + s_V
            sum_E = sum_E + s_E
        else:
            K_blk, logR, P, M, V, E = _compiled_control_scan_block_konly(
                e_seq[:, start:end, :],
                phi_seq[:, start:end, :],
                G_seq[:, start:end, :],
                logR,
                P,
                M,
                V,
                E,
                lam_E,
                lam_M,
                lam_V,
                eta_R,
                alpha,
                beta,
                gamma,
                v0,
                Q0,
                Q1,
                min_var,
                max_log_var,
            )
            K_blocks.append(K_blk)

    if remainder > 0:
        start = n_chunks * S

        for t in range(remainder):
            R_minus = torch.exp(logR)
            R_minus = torch.clamp(R_minus, min=min_var)

            e_t = e_seq[:, start+t:start+t+1, :]
            phi_t = phi_seq[:, start+t:start+t+1, :]
            G_t = G_seq[:, start+t:start+t+1, :]

            z2 = e_t / R_minus

            E = (1.0 - lam_E) * E + lam_E * phi_t
            M = (1.0 - lam_M) * M + lam_M * z2
            diff = z2 - 1.0
            V = (1.0 - lam_V) * V + lam_V * (diff * diff)
            V = torch.clamp(V, min=0.0)

            c = _sigmoid(alpha * (M - beta) + gamma * (V - v0))

            Q = Q0 + Q1 * c
            P_prior = P + Q
            denom = P_prior + R_minus
            K = P_prior / torch.clamp(denom, min=min_var)

            update = E * G_t * diff
            logR = torch.clamp(logR + eta_R * update, -max_log_var, max_log_var)
            P = torch.clamp((1.0 - K) * P_prior, min=min_var)

            K_blocks.append(K)
            if return_traces:
                R_plus = torch.exp(logR)
                z2_blocks.append(z2)
                c_blocks.append(c)
                Rm_blocks.append(R_minus)
                Rp_blocks.append(R_plus)
                P_blocks.append(P)
                M_blocks.append(M)
                V_blocks.append(V)
                E_blocks.append(E)
            elif return_stats:
                R_plus = torch.exp(logR)
                sum_z2 = sum_z2 + z2
                sum_c = sum_c + c
                sum_Rm = sum_Rm + R_minus
                sum_Rp = sum_Rp + R_plus
                sum_P = sum_P + P
                sum_M = sum_M + M
                sum_V = sum_V + V
                sum_E = sum_E + E

    if not K_blocks:
        K_seq = e_seq[:, :0, :]
    elif len(K_blocks) == 1:
        K_seq = K_blocks[0]
    else:
        K_seq = torch.cat(K_blocks, dim=1)

    if return_traces:
        if len(z2_blocks) == 1:
            z2_seq = z2_blocks[0]
            c_seq = c_blocks[0]
            Rm_seq = Rm_blocks[0]
            Rp_seq = Rp_blocks[0]
            P_seq = P_blocks[0]
            M_seq = M_blocks[0]
            V_seq = V_blocks[0]
            E_seq = E_blocks[0]
        else:
            z2_seq = torch.cat(z2_blocks, dim=1)
            c_seq = torch.cat(c_blocks, dim=1)
            Rm_seq = torch.cat(Rm_blocks, dim=1)
            Rp_seq = torch.cat(Rp_blocks, dim=1)
            P_seq = torch.cat(P_blocks, dim=1)
            M_seq = torch.cat(M_blocks, dim=1)
            V_seq = torch.cat(V_blocks, dim=1)
            E_seq = torch.cat(E_blocks, dim=1)
    else:
        z2_seq = None
        c_seq = None
        Rm_seq = None
        Rp_seq = None
        P_seq = None
        M_seq = None
        V_seq = None
        E_seq = None

    if return_stats:
        denom = float(max(T, 1))
        stats = {
            "z2_mean": sum_z2 / denom,
            "c_mean": sum_c / denom,
            "R_minus_mean": sum_Rm / denom,
            "R_plus_mean": sum_Rp / denom,
            "P_mean": sum_P / denom,
            "M_mean": sum_M / denom,
            "V_mean": sum_V / denom,
            "E_mean": sum_E / denom,
        }
    else:
        stats = None

    return K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq, stats


@_disable_compile
def _control_scan(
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
    max_log_var: float,
    S: int = 16,
    return_traces: bool = True,
    return_stats: bool = False,
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[Dict[str, torch.Tensor]],
]:
    # Use chunked scan with configurable block size.
    return _control_scan_chunked(
        e_seq, phi_seq, G_seq,
        init_R, init_P, init_M, init_V, init_E,
        lam_E, lam_M, lam_V, eta_R, alpha, beta, gamma,
        v0, Q0, Q1, min_var, max_log_var,
        S=max(4, int(S)),
        return_traces=return_traces,
        return_stats=return_stats,
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        # Causal mask no longer needed for SDPA but keep if used elsewhere
        mask = torch.tril(torch.ones(cfg.max_seq_len, cfg.max_seq_len)).view(1, 1, cfg.max_seq_len, cfg.max_seq_len)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H = self.cfg.n_heads

        qkv = self.qkv(x)
        q, k, v = qkv.split(D, dim=-1)

        # Reshape: [B, H, T, d_head]
        q = q.view(B, T, H, self.d_head).transpose(1, 2)
        k = k.view(B, T, H, self.d_head).transpose(1, 2)
        v = v.view(B, T, H, self.d_head).transpose(1, 2)

        # Optimized Scaled Dot Product Attention
        # is_causal=True handles masking automatically and efficiently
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
        self.cfg = cfg
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(self.act(self.fc1(x))))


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

        # "Predictive" heads (small linear probes)
        # Init predictive heads near identity or zero? 
        # Codebase default is likely random, but keeping as is.

    def _gated_fuse(
        self,
        s: torch.Tensor,        # [B,T,D]
        u: torch.Tensor,        # [B,T,D]
        u_hat: torch.Tensor,    # [B,T,D]
        G_seq: torch.Tensor,    # [B,T,1]
        init_states: Dict[str, torch.Tensor],  # keys: R,P,M,V,E each [B,1,1]
        delta_e_seq: Optional[torch.Tensor] = None,  # [B,T,1]
        k_override: Optional[torch.Tensor] = None,  # [B,T,1]
        k_base_override: Optional[torch.Tensor] = None,  # [B,T,1]
        basis_override: Optional[torch.Tensor] = None,  # [D,r] or [D]
        component_only: bool = False,
        return_full_states: bool = False,
        return_internal_energy: bool = False,
        return_innovation: bool = False,
        need_aux_stats: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        eps = u - u_hat
        e_int = (eps * eps).mean(dim=-1, keepdim=True)            # [B,T,1]

        hyb_mix = getattr(self.cfg, "hybrid_mix_internal", False) and delta_e_seq is not None
        if hyb_mix:
            token_e = delta_e_seq
            if getattr(self.cfg, "hybrid_decouple_gate_energy", False):
                token_e = None
            mode = getattr(self.cfg, "hybrid_norm_mode", "none")
            eps_norm = getattr(self.cfg, "hybrid_norm_eps", self.cfg.min_var)
            lam = getattr(self.cfg, "hybrid_norm_lam", self.cfg.lam_delta)

            def _norm_channel(x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
                if mode == "mean":
                    scale = x.mean(dim=1, keepdim=True)
                elif mode == "median":
                    scale = x.median(dim=1, keepdim=True).values
                elif mode == "ema":
                    scale = _causal_ema_scan(x, lam)
                else:
                    return x, None
                return x / (scale + eps_norm), scale

            e_int_norm, e_int_scale = _norm_channel(e_int)
            if token_e is not None:
                token_norm, token_scale = _norm_channel(token_e)
            else:
                token_norm, token_scale = None, None

            w_int = getattr(self.cfg, "hybrid_w_internal", 0.5)
            w_tok = getattr(self.cfg, "hybrid_w_token", 0.5)
            if token_norm is None or w_tok == 0.0:
                e = e_int_norm
            else:
                e = (w_int * e_int_norm + w_tok * token_norm)
            hyb_int_scale_mean = e_int_scale.mean().detach() if e_int_scale is not None else None
            hyb_token_scale_mean = token_scale.mean().detach() if token_scale is not None else None
        elif self.cfg.use_delta_e and delta_e_seq is not None:
            e = delta_e_seq
            hyb_int_scale_mean = None
            hyb_token_scale_mean = None
        else:
            e = e_int
            hyb_int_scale_mean = None
            hyb_token_scale_mean = None
        if self.cfg.energy_context_baseline != "off":
            raise ValueError(f"energy_context_baseline={self.cfg.energy_context_baseline} not implemented")
        if self.cfg.energy_persistence_filters == "fast_slow":
            slow = _causal_ema_scan(e, self.cfg.energy_persistence_lam)
            e = torch.abs(e - slow)
        elif self.cfg.energy_persistence_filters != "off":
            raise ValueError(f"energy_persistence_filters={self.cfg.energy_persistence_filters} not implemented")

        if self.cfg.energy_norm == "ema_zscore":
            mean = _causal_ema_scan(e, self.cfg.energy_norm_lam)
            mean2 = _causal_ema_scan(e * e, self.cfg.energy_norm_lam)
            var = torch.clamp(mean2 - mean * mean, min=self.cfg.energy_norm_eps)
            e = (e - mean) / torch.sqrt(var)
        elif self.cfg.energy_norm == "robust_mad":
            med = e.median(dim=1, keepdim=True).values
            mad = (e - med).abs().median(dim=1, keepdim=True).values
            e = (e - med) / (mad + self.cfg.energy_norm_eps)
        elif self.cfg.energy_norm != "none":
            raise ValueError(f"energy_norm={self.cfg.energy_norm} not implemented")

        if self.cfg.energy_clip is not None:
            clip = float(self.cfg.energy_clip)
            if clip <= 1.0:
                try:
                    q = torch.quantile(e, clip, dim=1, keepdim=True)
                    e = torch.clamp(e, min=0.0, max=q)
                except Exception:
                    e = torch.clamp(e, min=0.0)
            else:
                e = torch.clamp(e, min=0.0, max=clip)

        phi = (u * u).mean(dim=-1, keepdim=True)              # [B,T,1]

        if self.cfg.detach_gates:
            e_g = e.detach()
            phi_g = phi.detach()
            G_g = G_seq.detach()
        else:
            e_g, phi_g, G_g = e, phi, G_seq

        # Use full traces only when explicitly requested; scalar aux stats use scan-side accumulators.
        need_scan_traces = bool(return_full_states)
        need_scan_stats = bool(need_aux_stats and not return_full_states)
        K_seq, z2_seq, c_seq, Rm_seq, Rp_seq, P_seq, M_seq, V_seq, E_seq, scan_stats = _control_scan(
            e_seq=e_g,
            phi_seq=phi_g,
            G_seq=G_g,
            init_R=init_states["R"],
            init_P=init_states["P"],
            init_M=init_states["M"],
            init_V=init_states["V"],
            init_E=init_states["E"],
            lam_E=self.cfg.lam_E,
            lam_M=self.cfg.lam_M,
            lam_V=self.cfg.lam_V,
            eta_R=self.cfg.eta_R,
            alpha=self.cfg.alpha,
            beta=self.cfg.beta,
            gamma=self.cfg.gamma,
            v0=self.cfg.v0,
            Q0=self.cfg.Q0,
            Q1=self.cfg.Q1,
            min_var=self.cfg.min_var,
            max_log_var=self.cfg.max_log_var,
            S=self.cfg.control_scan_block_size,
            return_traces=need_scan_traces,
            return_stats=need_scan_stats,
        )

        K_apply = K_seq.detach() if self.cfg.detach_gates else K_seq
        if k_override is not None:
            K_apply = k_override
        if self.cfg.ctrl_K_slew_limit is not None:
            delta = float(self.cfg.ctrl_K_slew_limit)
            if delta > 0:
                K_apply = _k_slew_scan(K_apply, delta)
        if self.cfg.ctrl_K_min is not None or self.cfg.ctrl_K_max is not None:
            kmin = self.cfg.ctrl_K_min if self.cfg.ctrl_K_min is not None else 0.0
            kmax = self.cfg.ctrl_K_max if self.cfg.ctrl_K_max is not None else 1.0
            K_apply = torch.clamp(K_apply, min=kmin, max=kmax)
        if self.cfg.ctrl_warmup_steps > 0:
            warm = min(int(self.cfg.ctrl_warmup_steps), K_apply.shape[1])
            if warm > 0:
                K_apply = K_apply.clone()
                K_apply[:, :warm, :] = 0.0
        d = u - u_hat
        if component_only and basis_override is not None:
            Bmat = basis_override
            if Bmat.dim() == 1:
                Bmat = Bmat.unsqueeze(-1)
            # geqrf/qr is not implemented for bf16 on CUDA; do QR in fp32 then cast back.
            Bmat = Bmat.to(device=d.device, dtype=torch.float32)
            Bmat, _ = torch.linalg.qr(Bmat, mode="reduced")
            Bmat = Bmat.to(dtype=d.dtype)
            z = torch.matmul(d, Bmat)
            d_sem = torch.matmul(z, Bmat.transpose(0, 1))
            d_rest = d - d_sem

            K_rest = k_base_override
            if K_rest is None:
                K_rest = K_seq.detach() if self.cfg.detach_gates else K_seq

            if self.cfg.gate_fuse_mode != "none":
                G_apply = G_seq.detach() if self.cfg.detach_gates else G_seq
                if self.cfg.gate_fuse_mode == "k":
                    K_sem = K_apply * G_apply
                    u_fused = u_hat + K_sem * d_sem + K_rest * d_rest
                elif self.cfg.gate_fuse_mode == "fusion":
                    u_fused = u_hat + (K_apply * d_sem * G_apply) + K_rest * d_rest
                else:
                    u_fused = u_hat + K_apply * d_sem + K_rest * d_rest
            else:
                u_fused = u_hat + K_apply * d_sem + K_rest * d_rest
        else:
            if self.cfg.gate_fuse_mode != "none":
                G_apply = G_seq.detach() if self.cfg.detach_gates else G_seq
                if self.cfg.gate_fuse_mode == "k":
                    K_apply = K_apply * G_apply
                    u_fused = u_hat + K_apply * d
                elif self.cfg.gate_fuse_mode == "fusion":
                    u_fused = u_hat + K_apply * d * G_apply
                else:
                    u_fused = u_hat + K_apply * d
            else:
                u_fused = u_hat + K_apply * d
        s_new = s + u_fused

        if need_aux_stats:
            if scan_stats is not None:
                aux = {
                    "e_mean": e.mean().detach(),
                    "e_int_mean": e_int.mean().detach(),
                    "phi_mean": phi.mean().detach(),
                    "z2_mean": scan_stats["z2_mean"].mean().detach(),
                    "K_mean": K_seq.mean().detach(),
                    "c_mean": scan_stats["c_mean"].mean().detach(),
                    "R_minus_mean": scan_stats["R_minus_mean"].mean().detach(),
                    "R_plus_mean": scan_stats["R_plus_mean"].mean().detach(),
                    "P_mean": scan_stats["P_mean"].mean().detach(),
                    "M_mean": scan_stats["M_mean"].mean().detach(),
                    "V_mean": scan_stats["V_mean"].mean().detach(),
                    "E_mean": scan_stats["E_mean"].mean().detach(),
                }
            else:
                assert z2_seq is not None
                assert c_seq is not None
                assert Rm_seq is not None
                assert Rp_seq is not None
                assert P_seq is not None
                assert M_seq is not None
                assert V_seq is not None
                assert E_seq is not None
                aux = {
                    "e_mean": e.mean().detach(),
                    "e_int_mean": e_int.mean().detach(),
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
            if hyb_int_scale_mean is not None:
                aux["hybrid_internal_scale_mean"] = hyb_int_scale_mean
            if hyb_token_scale_mean is not None:
                aux["hybrid_token_scale_mean"] = hyb_token_scale_mean
        else:
            aux = {}

        aux_full = {}
        if return_internal_energy or return_full_states or return_innovation:
            if return_internal_energy or return_full_states:
                aux_full = {
                    "e": e.detach(),
                    "e_int": e_int.detach(),
                }
            if return_innovation:
                # Minimal innovation traces needed by semantic controller first-pass.
                aux_full["d"] = d.detach()
                aux_full["K"] = K_seq.detach()
        if return_full_states:
            assert z2_seq is not None
            assert c_seq is not None
            assert Rm_seq is not None
            assert Rp_seq is not None
            assert P_seq is not None
            assert M_seq is not None
            assert V_seq is not None
            assert E_seq is not None
            aux_full.update({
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
            })

        return s_new, aux, aux_full

    def forward(
        self,
        s: torch.Tensor,                 # [B,T,D]
        G_seq: torch.Tensor,             # [B,T,1]
        delta_e_seq: Optional[torch.Tensor] = None,
        delta_e_attn: Optional[torch.Tensor] = None,
        delta_e_mlp: Optional[torch.Tensor] = None,
        k_override: Optional[torch.Tensor] = None,
        k_base_override: Optional[torch.Tensor] = None,
        basis_override: Optional[torch.Tensor] = None,
        component_only: bool = False,
        return_full_states: bool = False,
        return_internal_energy: bool = False,
        return_innovation: bool = False,
        need_aux_stats: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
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

        attn_delta = delta_e_attn if delta_e_attn is not None else delta_e_seq
        attn_k = k_override.get("attn") if isinstance(k_override, dict) else k_override
        attn_k_base = k_base_override.get("attn") if isinstance(k_base_override, dict) else k_base_override
        attn_basis = basis_override.get("attn") if isinstance(basis_override, dict) else basis_override
        s, aux, aux_full = self._gated_fuse(
            s,
            u,
            u_hat,
            G_seq,
            init_attn,
            delta_e_seq=attn_delta,
            k_override=attn_k,
            k_base_override=attn_k_base,
            basis_override=attn_basis,
            component_only=component_only,
            return_full_states=return_full_states,
            return_internal_energy=return_internal_energy,
            return_innovation=return_innovation,
            need_aux_stats=need_aux_stats,
        )
        aux_all.update({f"attn_{k}": v for k, v in aux.items()})
        if return_full_states or return_internal_energy or return_innovation:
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

        mlp_delta = delta_e_mlp if delta_e_mlp is not None else delta_e_seq
        mlp_k = k_override.get("mlp") if isinstance(k_override, dict) else k_override
        mlp_k_base = k_base_override.get("mlp") if isinstance(k_base_override, dict) else k_base_override
        mlp_basis = basis_override.get("mlp") if isinstance(basis_override, dict) else basis_override
        s, aux, aux_full = self._gated_fuse(
            s,
            u,
            u_hat,
            G_seq,
            init_mlp,
            delta_e_seq=mlp_delta,
            k_override=mlp_k,
            k_base_override=mlp_k_base,
            basis_override=mlp_basis,
            component_only=component_only,
            return_full_states=return_full_states,
            return_internal_energy=return_internal_energy,
            return_innovation=return_innovation,
            need_aux_stats=need_aux_stats,
        )
        aux_all.update({f"mlp_{k}": v for k, v in aux.items()})
        if return_full_states or return_internal_energy or return_innovation:
            for k, v in aux_full.items():
                aux_all[f"mlp_{k}"] = v

        return s, aux_all


class PPTransformerLM(nn.Module):
    def __init__(self, cfg: PPConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([PPBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)

        # lm_head tied to tok_emb
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # gating normalization for anchored surprise head (uses tied weights)
        self.gate_ln = nn.LayerNorm(cfg.d_model)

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

    def _anchored_gate_G(self, s: torch.Tensor, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes anchored surprise delta(t) from a tied linear head on current state s.
        delta(t) = -log p_t(x_{t+1})
        G(t) = sigmoid(k_g*(delta(t) - EMA(delta)(t)))
        Returns:
        - G_seq: [B,T,1]
        - delta_seq: [B,T,1]
        """
        B, T, _ = s.shape
        if self.cfg.gate_mode == "always_on":
            G_seq = torch.ones((B, T, 1), device=s.device, dtype=s.dtype)
            delta_seq = torch.zeros((B, T, 1), device=s.device, dtype=s.dtype)
            return G_seq, delta_seq, delta_seq
        if self.cfg.gate_mode == "always_off":
            G_seq = torch.zeros((B, T, 1), device=s.device, dtype=s.dtype)
            delta_seq = torch.zeros((B, T, 1), device=s.device, dtype=s.dtype)
            return G_seq, delta_seq, delta_seq
        s_g = self.gate_ln(s)

        # tied head without extra params
        gate_logits = F.linear(s_g, self.tok_emb.weight)  # [B,T,V]
        logp = F.log_softmax(gate_logits, dim=-1)          # [B,T,V]

        # delta for positions 0..T-2 uses target idx[:,t+1]
        tgt = idx[:, 1:]                                   # [B,T-1]
        logp_next = logp[:, :-1, :].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)  # [B,T-1]
        delta = -logp_next.unsqueeze(-1)                   # [B,T-1,1]

        # Fix label leakage: shift delta so at step t we see surprise of x_t (computed from t-1).
        # Equivalent to zeros(...); delta_seq[:,1:,:] = delta, but avoids in-place slice writes.
        delta_seq = F.pad(delta, (0, 0, 1, 0))

        bar = _causal_ema_scan(delta_seq, self.cfg.lam_delta)
        g = delta_seq - bar
        G_seq = torch.sigmoid(self.cfg.k_g * g)

        # Build delta-based error signal if requested
        if self.cfg.delta_e_mode == "entropy":
            probs = torch.exp(logp)
            ent = -(probs * logp).sum(dim=-1, keepdim=True)
            delta_e_seq = ent
        elif self.cfg.delta_e_mode == "abs_diff":
            delta_e_seq = torch.abs(g)
        elif self.cfg.delta_e_mode == "sq_diff":
            delta_e_seq = g * g
        elif self.cfg.delta_e_mode == "nll_diff":
            delta_e_seq = torch.abs(g)
        else:
            delta_e_seq = delta_seq
        if self.cfg.delta_e_scale != 1.0:
            delta_e_seq = delta_e_seq * self.cfg.delta_e_scale

        if self.cfg.detach_gates:
            return G_seq.detach(), delta_seq.detach(), delta_e_seq.detach()
        return G_seq, delta_seq, delta_e_seq

    def forward(
        self,
        idx: torch.Tensor,
        return_aux: bool = False,
        return_full_states: bool = False,
        return_internal_energy: bool = False,
        return_final_state: bool = False,
        need_aux_stats: Optional[bool] = None,
        gate_override: Optional[torch.Tensor] = None,
        delta_e_override: Optional[torch.Tensor] = None,
        k_override: Optional[torch.Tensor] = None,
        k_base_override: Optional[torch.Tensor] = None,
        basis_override: Optional[torch.Tensor] = None,
        component_only: bool = False,
        return_innovation: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T = idx.shape
        if T > self.cfg.max_seq_len:
            raise ValueError(f"T={T} > max_seq_len={self.cfg.max_seq_len}")
        if isinstance(gate_override, (list, tuple)) and len(gate_override) != len(self.blocks):
            raise ValueError("gate_override length must match number of layers")
        if isinstance(delta_e_override, (list, tuple)) and len(delta_e_override) != len(self.blocks):
            raise ValueError("delta_e_override length must match number of layers")
        if isinstance(k_override, (list, tuple)) and len(k_override) != len(self.blocks):
            raise ValueError("k_override length must match number of layers")
        if isinstance(k_base_override, (list, tuple)) and len(k_base_override) != len(self.blocks):
            raise ValueError("k_base_override length must match number of layers")
        if isinstance(basis_override, (list, tuple)) and len(basis_override) != len(self.blocks):
            raise ValueError("basis_override length must match number of layers")

        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        s = self.tok_emb(idx) + self.pos_emb(pos)
        s = self.drop(s)

        aux_out: Dict[str, torch.Tensor] = {}
        collect_aux_stats = return_aux if need_aux_stats is None else bool(need_aux_stats)

        for li, blk in enumerate(self.blocks):
            # Anchored gate computed from current state (multi-timescale, low-latency channel)
            layer_gate = gate_override[li] if isinstance(gate_override, (list, tuple)) else gate_override
            layer_delta = delta_e_override[li] if isinstance(delta_e_override, (list, tuple)) else delta_e_override
            layer_k = k_override[li] if isinstance(k_override, (list, tuple)) else k_override
            layer_k_base = k_base_override[li] if isinstance(k_base_override, (list, tuple)) else k_base_override
            layer_basis = basis_override[li] if isinstance(basis_override, (list, tuple)) else basis_override
            need_auto = (layer_gate is None) or (layer_delta is None)
            if need_auto:
                G_auto, delta_seq, delta_e_auto = self._anchored_gate_G(s, idx)
            else:
                G_auto, delta_seq, delta_e_auto = None, None, None

            G_seq = G_auto if layer_gate is None else layer_gate
            delta_e_seq = None
            delta_attn = None
            delta_mlp = None
            if layer_delta is None:
                delta_e_seq = delta_e_auto
            elif isinstance(layer_delta, dict):
                delta_attn = layer_delta.get("attn")
                delta_mlp = layer_delta.get("mlp")
            else:
                delta_e_seq = layer_delta

            if delta_seq is None:
                if delta_e_seq is not None:
                    delta_seq = delta_e_seq
                else:
                    delta_seq = torch.zeros((B, T, 1), device=s.device, dtype=s.dtype)
            
            s, aux = blk(
                s,
                G_seq,
                delta_e_seq=delta_e_seq,
                delta_e_attn=delta_attn,
                delta_e_mlp=delta_mlp,
                k_override=layer_k,
                k_base_override=layer_k_base,
                basis_override=layer_basis,
                component_only=component_only,
                return_full_states=return_full_states,
                return_internal_energy=return_internal_energy,
                return_innovation=return_innovation,
                need_aux_stats=collect_aux_stats,
            )

            if return_aux and collect_aux_stats:
                aux_out[f"layer{li}_delta_mean"] = delta_seq.mean().detach()
                aux_out[f"layer{li}_attn_z2_mean"] = aux["attn_z2_mean"]
                aux_out[f"layer{li}_attn_K_mean"] = aux["attn_K_mean"]
                aux_out[f"layer{li}_attn_c_mean"] = aux["attn_c_mean"]
                aux_out[f"layer{li}_mlp_z2_mean"] = aux["mlp_z2_mean"]
                aux_out[f"layer{li}_mlp_K_mean"] = aux["mlp_K_mean"]
                aux_out[f"layer{li}_mlp_c_mean"] = aux["mlp_c_mean"]

            if (return_full_states or return_innovation) and return_aux:
                # store full sequences for downstream metrics (AUC, Spearman, ratios)
                aux_out[f"layer{li}_delta"] = delta_seq.detach()
                aux_out[f"layer{li}_G"] = G_seq.detach()
                if delta_e_seq is not None:
                    aux_out[f"layer{li}_delta_e"] = delta_e_seq.detach()
                if delta_attn is not None:
                    aux_out[f"layer{li}_delta_e_attn"] = delta_attn.detach()
                if delta_mlp is not None:
                    aux_out[f"layer{li}_delta_e_mlp"] = delta_mlp.detach()
                for k, v in aux.items():
                    if k.startswith("attn_") or k.startswith("mlp_"):
                        if isinstance(v, torch.Tensor) and v.dim() == 3:
                            aux_out[f"layer{li}_{k}"] = v.detach()
            elif return_internal_energy and return_aux:
                for k in ("attn_e", "attn_e_int", "mlp_e", "mlp_e_int"):
                    v = aux.get(k)
                    if isinstance(v, torch.Tensor) and v.dim() == 3:
                        aux_out[f"layer{li}_{k}"] = v.detach()

        if return_full_states or return_final_state:
            aux_out["final_state"] = s.detach()

        s = self.ln_f(s)
        logits = self.lm_head(s)

        return logits, aux_out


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
    torch.cuda.synchronize() if device == "cuda" else None
    start = time.time()
    
    for _ in range(10):
        logits, aux = m(x, return_aux=False)
        
    torch.cuda.synchronize() if device == "cuda" else None
    end = time.time()
    
    print(f"Avg time per batch (T={T_TEST}): {(end - start)/10:.4f}s")


if __name__ == "__main__":
    _demo()
