"""
Method-selection benchmark derived from test_theory.md + combined_research_report.md.

Goal:
- Compare multiple semantic direction extractors without retraining.
- Use no-ground-truth significance metrics (MI/KL on next-token distributions).
- Validate intervention faithfulness with finite-difference linearization checks.

Methods:
- random
- pca_update
- rpca_update
- fisher_g_top
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.standard_transformer import StandardConfig, StandardTransformer
from src.utils.checkpoints import normalize_state_dict


@dataclass
class SampleBatch:
    x: torch.Tensor  # [B,T]
    y_next: torch.Tensor  # [B]
    updates_last: torch.Tensor  # [B,D]
    nll_next: torch.Tensor  # [B]


def _load_standard_model(ckpt_path: str, device: str, block_size: int) -> StandardTransformer:
    raw = torch.load(ckpt_path, map_location="cpu")
    state = normalize_state_dict(raw)

    d_model = 256
    n_layers = 4
    n_heads = 8
    vocab_size = 4096
    d_ff = 4 * d_model
    if "transformer.wte.weight" in state:
        vocab_size = int(state["transformer.wte.weight"].shape[0])
        d_model = int(state["transformer.wte.weight"].shape[1])
    if "transformer.h.0.attn.c_attn.weight" in state:
        # shape [3*d_model, d_model]
        d_model = int(state["transformer.h.0.attn.c_attn.weight"].shape[1])
    if "transformer.wpe.weight" in state:
        max_seq = int(state["transformer.wpe.weight"].shape[0])
        block_size = min(block_size, max_seq)
    if "transformer.h.0.mlp.c_fc.weight" in state:
        d_ff = int(state["transformer.h.0.mlp.c_fc.weight"].shape[0])
    # estimate layer/head count from keys
    h_keys = [k for k in state.keys() if k.startswith("transformer.h.") and ".ln1.weight" in k]
    if h_keys:
        n_layers = max(int(k.split(".")[2]) for k in h_keys) + 1
    # infer heads via d_head in c_attn? use default 8 if divisible
    if d_model % 8 != 0:
        for cand in (4, 2, 1, 16):
            if d_model % cand == 0:
                n_heads = cand
                break

    cfg = StandardConfig(
        vocab_size=vocab_size,
        max_seq_len=block_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dropout=0.0,
    )
    model = StandardTransformer(cfg)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    return model


def _quantile_bins(x: np.ndarray, n_bins: int) -> np.ndarray:
    if x.size == 0:
        return np.zeros((0,), dtype=np.int64)
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(x, qs)
    # enforce monotonic unique edges
    edges[0] -= 1e-8
    edges[-1] += 1e-8
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = edges[i - 1] + 1e-8
    b = np.digitize(x, edges[1:-1], right=False)
    return b.astype(np.int64)


def _mi_and_weighted_kl(scores: np.ndarray, y: np.ndarray, n_bins: int = 8) -> Tuple[float, float]:
    b = _quantile_bins(scores, n_bins)
    n = len(y)
    if n == 0:
        return 0.0, 0.0
    uniq_y, y_inv = np.unique(y, return_inverse=True)
    ny = len(uniq_y)
    nb = n_bins

    joint = np.zeros((nb, ny), dtype=np.float64)
    for i in range(n):
        joint[b[i], y_inv[i]] += 1.0
    joint /= max(float(n), 1.0)
    p_b = joint.sum(axis=1, keepdims=True)
    p_y = joint.sum(axis=0, keepdims=True)

    nz = joint > 0
    denom = p_b @ p_y
    mi = float(np.sum(joint[nz] * np.log(joint[nz] / np.maximum(denom[nz], 1e-12))))

    kl_w = 0.0
    p_y_flat = p_y.reshape(-1)
    for bi in range(nb):
        w = float(p_b[bi, 0])
        if w <= 0:
            continue
        p_cond = joint[bi] / max(w, 1e-12)
        nz2 = p_cond > 0
        kl = float(np.sum(p_cond[nz2] * np.log(p_cond[nz2] / np.maximum(p_y_flat[nz2], 1e-12))))
        kl_w += w * kl
    return mi, float(kl_w)


def _perm_pvals(scores: np.ndarray, y: np.ndarray, n_bins: int, n_perm: int, seed: int) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    mi_obs, kl_obs = _mi_and_weighted_kl(scores, y, n_bins=n_bins)
    mi_null = []
    kl_null = []
    y_perm = y.copy()
    for _ in range(n_perm):
        rng.shuffle(y_perm)
        mi, kl = _mi_and_weighted_kl(scores, y_perm, n_bins=n_bins)
        mi_null.append(mi)
        kl_null.append(kl)
    mi_null = np.array(mi_null)
    kl_null = np.array(kl_null)
    mi_p = float((1.0 + np.sum(mi_null >= mi_obs)) / (n_perm + 1.0))
    kl_p = float((1.0 + np.sum(kl_null >= kl_obs)) / (n_perm + 1.0))
    return mi_p, kl_p


def _bootstrap_delta_mi_kl(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y: np.ndarray,
    n_bins: int,
    n_boot: int,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    d_mi = []
    d_kl = []
    idx_all = np.arange(n)
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        mia, kla = _mi_and_weighted_kl(scores_a[idx], y[idx], n_bins=n_bins)
        mib, klb = _mi_and_weighted_kl(scores_b[idx], y[idx], n_bins=n_bins)
        d_mi.append((mia - mib) / math.log(2.0))
        d_kl.append(kla - klb)
    d_mi = np.array(d_mi, dtype=np.float64)
    d_kl = np.array(d_kl, dtype=np.float64)
    return {
        "delta_mi_bits_mean": float(np.mean(d_mi)),
        "delta_mi_bits_ci_lo": float(np.quantile(d_mi, 0.025)),
        "delta_mi_bits_ci_hi": float(np.quantile(d_mi, 0.975)),
        "delta_kl_nats_mean": float(np.mean(d_kl)),
        "delta_kl_nats_ci_lo": float(np.quantile(d_kl, 0.025)),
        "delta_kl_nats_ci_hi": float(np.quantile(d_kl, 0.975)),
    }


def _spearman_abs(scores: np.ndarray, nll: np.ndarray) -> float:
    if len(scores) < 3:
        return float("nan")
    s_rank = np.argsort(np.argsort(np.abs(scores))).astype(np.float64)
    n_rank = np.argsort(np.argsort(nll)).astype(np.float64)
    s_rank -= s_rank.mean()
    n_rank -= n_rank.mean()
    den = math.sqrt(float(np.sum(s_rank * s_rank) * np.sum(n_rank * n_rank)))
    if den <= 1e-12:
        return float("nan")
    return float(np.sum(s_rank * n_rank) / den)


def _nll_enrichment(scores: np.ndarray, nll: np.ndarray, q: float = 0.90) -> float:
    if len(scores) == 0:
        return float("nan")
    thr = float(np.quantile(scores, q))
    top = nll[scores >= thr]
    if top.size == 0:
        return float("nan")
    base = float(np.mean(nll))
    if base <= 1e-12:
        return float("nan")
    return float(np.mean(top) / base)


def _rpca_pcp(M: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> np.ndarray:
    """
    Inexact ALM PCP solver:
    min ||L||_* + lambda ||S||_1  s.t. M = L + S
    Returns low-rank L.
    """
    M = M.astype(np.float64)
    m, n = M.shape
    lam = 1.0 / math.sqrt(max(m, n))
    norm_two = np.linalg.norm(M, 2)
    norm_inf = np.linalg.norm(M.reshape(-1), ord=np.inf) / max(lam, 1e-12)
    dual_norm = max(norm_two, norm_inf, 1e-12)
    Y = M / dual_norm
    mu = 1.25 / max(norm_two, 1e-12)
    mu_bar = mu * 1e7
    rho = 1.5
    d_norm = np.linalg.norm(M, ord="fro")
    if d_norm <= 1e-12:
        return np.zeros_like(M)

    L = np.zeros_like(M)
    S = np.zeros_like(M)
    for _ in range(max_iter):
        U, s, Vt = np.linalg.svd(M - S + (1.0 / mu) * Y, full_matrices=False)
        s_shrink = np.maximum(s - (1.0 / mu), 0.0)
        r = int(np.sum(s_shrink > 0.0))
        if r > 0:
            L = (U[:, :r] * s_shrink[:r]) @ Vt[:r, :]
        else:
            L.fill(0.0)

        T = M - L + (1.0 / mu) * Y
        S = np.sign(T) * np.maximum(np.abs(T) - (lam / mu), 0.0)
        Z = M - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_bar)
        err = np.linalg.norm(Z, ord="fro") / d_norm
        if err < tol:
            break
    return L


def _power_top_eigvec(G: torch.Tensor, iters: int = 64) -> torch.Tensor:
    d = G.shape[0]
    v = torch.randn(d, device=G.device, dtype=G.dtype)
    v = v / torch.clamp(torch.norm(v), min=1e-12)
    for _ in range(iters):
        v = G @ v
        v = v / torch.clamp(torch.norm(v), min=1e-12)
    return v


def _inject_output_last(vector: torch.Tensor, scale: float):
    def _hook(module, inputs, output):
        out = output
        out2 = out.clone()
        out2[:, -1, :] = out2[:, -1, :] + (scale * vector)
        return out2

    return _hook


def _collect_updates(
    model: StandardTransformer,
    data: np.ndarray,
    layer_idx: int,
    n_samples: int,
    batch_size: int,
    block_size: int,
    device: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    starts_max = len(data) - block_size - 1
    starts = rng.integers(0, starts_max, size=n_samples, endpoint=False)

    layer = model.transformer.h[layer_idx]
    updates = []
    next_tokens = []
    nlls = []

    pre = {"x": None}

    def _pre_hook(module, inputs):
        pre["x"] = inputs[0].detach()
        return None

    def _post_hook(module, inputs, output):
        x_in = pre["x"]
        x_out = output.detach()
        u = (x_out - x_in)[:, -1, :]  # residual-stream write at last position
        pre["u_last"] = u
        return None

    h_pre = layer.register_forward_pre_hook(_pre_hook)
    h_post = layer.register_forward_hook(_post_hook)
    try:
        for i in range(0, n_samples, batch_size):
            b_starts = starts[i : i + batch_size]
            x_np = np.stack([data[s : s + block_size].astype(np.int64) for s in b_starts], axis=0)
            y_np = np.array([int(data[s + block_size]) for s in b_starts], dtype=np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)

            with torch.no_grad():
                logits, _ = model(x)
                logp_last = F.log_softmax(logits[:, -1, :], dim=-1)
                nll = -logp_last.gather(dim=-1, index=y.unsqueeze(-1)).squeeze(-1)
                u_last = pre["u_last"]

            updates.append(u_last.detach().cpu().numpy())
            next_tokens.append(y_np)
            nlls.append(nll.detach().cpu().numpy())
    finally:
        h_pre.remove()
        h_post.remove()

    U = np.concatenate(updates, axis=0)
    Y = np.concatenate(next_tokens, axis=0)
    NLL = np.concatenate(nlls, axis=0)
    return U, Y, NLL, starts.astype(np.int64)


def _collect_grads_for_starts(
    model: StandardTransformer,
    data: np.ndarray,
    layer_idx: int,
    starts: np.ndarray,
    batch_size: int,
    block_size: int,
    device: str,
) -> np.ndarray:
    """
    Collect d(loss)/d(h_layer_out_last) for the exact sampled contexts in `starts`.
    """
    layer = model.transformer.h[layer_idx]
    grads = []
    captured = {"h": None}

    def _hook(module, inputs, output):
        h = output
        if not h.requires_grad:
            h = h.requires_grad_(True)
        h.retain_grad()
        captured["h"] = h
        return h

    hndl = layer.register_forward_hook(_hook)
    try:
        for i in range(0, len(starts), batch_size):
            b_starts = starts[i : i + batch_size]
            x_np = np.stack([data[s : s + block_size].astype(np.int64) for s in b_starts], axis=0)
            y_np = np.array([int(data[s + block_size]) for s in b_starts], dtype=np.int64)
            x = torch.from_numpy(x_np).to(device)
            y = torch.from_numpy(y_np).to(device)

            model.zero_grad(set_to_none=True)
            logits, _ = model(x)
            logp_last = F.log_softmax(logits[:, -1, :], dim=-1)
            loss = -logp_last.gather(dim=-1, index=y.unsqueeze(-1)).mean()
            loss.backward()

            g = captured["h"].grad[:, -1, :].detach().clone()
            grads.append(g.cpu().numpy())
    finally:
        hndl.remove()
        model.zero_grad(set_to_none=True)
    return np.concatenate(grads, axis=0)


def _collect_fisher_grads(
    model: StandardTransformer,
    data: np.ndarray,
    layer_idx: int,
    n_samples: int,
    block_size: int,
    device: str,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed + 101)
    starts_max = len(data) - block_size - 1
    starts = rng.integers(0, starts_max, size=n_samples, endpoint=False)
    layer = model.transformer.h[layer_idx]
    grads = []
    captured = {"h": None}

    def _hook(module, inputs, output):
        h = output
        if not h.requires_grad:
            h = h.requires_grad_(True)
        h.retain_grad()
        captured["h"] = h
        return h

    hndl = layer.register_forward_hook(_hook)
    try:
        for s in starts:
            x_np = data[s : s + block_size].astype(np.int64)[None, :]
            y_tok = int(data[s + block_size])
            x = torch.from_numpy(x_np).to(device)
            y = torch.tensor([y_tok], device=device, dtype=torch.long)

            model.zero_grad(set_to_none=True)
            logits, _ = model(x)
            logp_last = F.log_softmax(logits[:, -1, :], dim=-1)
            loss = -logp_last.gather(dim=-1, index=y.unsqueeze(-1)).mean()
            loss.backward()

            g = captured["h"].grad[0, -1, :].detach().clone()
            grads.append(g.cpu().numpy())
    finally:
        hndl.remove()
        model.zero_grad(set_to_none=True)
    return np.stack(grads, axis=0)


def _intervention_fidelity(
    model: StandardTransformer,
    data: np.ndarray,
    layer_idx: int,
    direction: torch.Tensor,
    block_size: int,
    n_contexts: int,
    device: str,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed + 303)
    starts_max = len(data) - block_size - 1
    starts = rng.integers(0, starts_max, size=n_contexts, endpoint=False)
    layer = model.transformer.h[layer_idx]
    eps = 1e-3
    alphas = [0.5, 1.0, 2.0]

    rel_errs = []
    cos_sims = []

    for s in starts:
        x_np = data[s : s + block_size].astype(np.int64)[None, :]
        x = torch.from_numpy(x_np).to(device)
        with torch.no_grad():
            logits0, _ = model(x)
            base = logits0[0, -1, :].detach()

        h_pos = layer.register_forward_hook(_inject_output_last(direction, +eps))
        try:
            with torch.no_grad():
                lp, _ = model(x)
                lp = lp[0, -1, :].detach()
        finally:
            h_pos.remove()

        h_neg = layer.register_forward_hook(_inject_output_last(direction, -eps))
        try:
            with torch.no_grad():
                ln, _ = model(x)
                ln = ln[0, -1, :].detach()
        finally:
            h_neg.remove()

        lin_unit = (lp - ln) / (2.0 * eps)

        for a in alphas:
            h_true = layer.register_forward_hook(_inject_output_last(direction, a))
            try:
                with torch.no_grad():
                    lt, _ = model(x)
                    lt = lt[0, -1, :].detach()
            finally:
                h_true.remove()

            d_true = lt - base
            d_lin = a * lin_unit
            err = torch.norm(d_true - d_lin)
            den = torch.norm(d_true) + 1e-9
            rel = float((err / den).item())
            rel_errs.append(rel)

            nt = float(torch.norm(d_true).item())
            nl = float(torch.norm(d_lin).item())
            if nt > 1e-9 and nl > 1e-9:
                cos = float(torch.dot(d_true, d_lin).item() / (nt * nl))
            else:
                cos = float("nan")
            cos_sims.append(cos)

    rel_arr = np.array(rel_errs, dtype=np.float64)
    cos_arr = np.array(cos_sims, dtype=np.float64)
    return {
        "rel_error_mean": float(np.nanmean(rel_arr)),
        "rel_error_std": float(np.nanstd(rel_arr)),
        "cosine_mean": float(np.nanmean(cos_arr)),
        "cosine_std": float(np.nanstd(cos_arr)),
    }


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        return np.random.randn(*v.shape).astype(np.float64)
    return v / n


def _orthonormalize(B: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(B)
    return q


def _score_from_method(Uc: np.ndarray, basis: Union[np.ndarray, Tuple[np.ndarray, bool]]) -> np.ndarray:
    # basis can be vector [D] or matrix [D,r].
    if isinstance(basis, tuple):
        B, use_norm = basis
        z = Uc @ B
        if use_norm:
            return np.linalg.norm(z, axis=1)
        return z[:, 0]
    if basis.ndim == 1:
        return Uc @ basis
    z = Uc @ basis
    return np.linalg.norm(z, axis=1)


def _project_updates_from_method(Uc: np.ndarray, basis: Union[np.ndarray, Tuple[np.ndarray, bool]]) -> np.ndarray:
    # Orthogonal projection of updates onto method span for signed effect tests.
    if isinstance(basis, tuple):
        B, _ = basis
    else:
        B = basis
    if B.ndim == 1:
        b = _unit(B.astype(np.float64))
        return np.outer(Uc @ b, b)
    B_orth = _orthonormalize(np.asarray(B, dtype=np.float64))
    return (Uc @ B_orth) @ B_orth.T


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    aa = a.astype(np.float64)
    bb = b.astype(np.float64)
    sa = float(np.std(aa))
    sb = float(np.std(bb))
    if sa <= 1e-12 or sb <= 1e-12:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def _ground_truth_metrics(pred: np.ndarray, oracle: np.ndarray, top_q: float = 0.90) -> Dict[str, float]:
    # "Right direction": sign agreement on oracle-high-magnitude events.
    # "Right time": overlap/recall of oracle-high-magnitude events.
    pred = pred.astype(np.float64)
    oracle = oracle.astype(np.float64)

    corr = _safe_corr(pred, oracle)

    abs_or = np.abs(oracle)
    abs_pr = np.abs(pred)
    thr_or = float(np.quantile(abs_or, top_q))
    thr_pr = float(np.quantile(abs_pr, top_q))
    top_or = abs_or >= thr_or
    top_pr = abs_pr >= thr_pr
    n_top_or = int(np.sum(top_or))
    n_top_pr = int(np.sum(top_pr))
    inter = int(np.sum(top_or & top_pr))

    recall = float(inter / max(n_top_or, 1))
    precision = float(inter / max(n_top_pr, 1))

    if n_top_or > 0:
        agree = np.sign(pred[top_or]) == np.sign(oracle[top_or])
        sign_agree = float(np.mean(agree.astype(np.float64)))
    else:
        sign_agree = float("nan")

    mse = float(np.mean((oracle - pred) ** 2))
    var_or = float(np.var(oracle))
    explained = float(1.0 - (mse / max(var_or, 1e-12)))

    return {
        "gt_corr": corr,
        "gt_top_recall_q90": recall,
        "gt_top_precision_q90": precision,
        "gt_sign_agree_top_q90": sign_agree,
        "gt_explained_var": explained,
    }


def _bootstrap_delta_ground_truth(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    oracle: np.ndarray,
    n_boot: int,
    seed: int,
    top_q: float = 0.90,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(oracle)
    idx_all = np.arange(n)

    d_corr = []
    d_recall = []
    d_sign = []
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        ma = _ground_truth_metrics(pred_a[idx], oracle[idx], top_q=top_q)
        mb = _ground_truth_metrics(pred_b[idx], oracle[idx], top_q=top_q)
        d_corr.append(ma["gt_corr"] - mb["gt_corr"])
        d_recall.append(ma["gt_top_recall_q90"] - mb["gt_top_recall_q90"])
        d_sign.append(ma["gt_sign_agree_top_q90"] - mb["gt_sign_agree_top_q90"])

    d_corr = np.array(d_corr, dtype=np.float64)
    d_recall = np.array(d_recall, dtype=np.float64)
    d_sign = np.array(d_sign, dtype=np.float64)

    return {
        "delta_gt_corr_mean": float(np.nanmean(d_corr)),
        "delta_gt_corr_ci_lo": float(np.nanquantile(d_corr, 0.025)),
        "delta_gt_corr_ci_hi": float(np.nanquantile(d_corr, 0.975)),
        "delta_gt_top_recall_q90_mean": float(np.nanmean(d_recall)),
        "delta_gt_top_recall_q90_ci_lo": float(np.nanquantile(d_recall, 0.025)),
        "delta_gt_top_recall_q90_ci_hi": float(np.nanquantile(d_recall, 0.975)),
        "delta_gt_sign_agree_top_q90_mean": float(np.nanmean(d_sign)),
        "delta_gt_sign_agree_top_q90_ci_lo": float(np.nanquantile(d_sign, 0.025)),
        "delta_gt_sign_agree_top_q90_ci_hi": float(np.nanquantile(d_sign, 0.975)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=str(Path(ROOT) / "outputs" / "checkpoints" / "standard_best.pt"))
    p.add_argument("--data_file", type=str, default=str(Path(ROOT) / "data" / "realworld" / "wikitext2_tokens" / "test.bin"))
    p.add_argument("--layer_idx", type=int, default=3)
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--n_samples", type=int, default=768)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_grad_samples", type=int, default=256)
    p.add_argument("--n_contexts_intervene", type=int, default=24)
    p.add_argument("--n_bins", type=int, default=8)
    p.add_argument("--n_perm", type=int, default=64)
    p.add_argument("--n_boot", type=int, default=200)
    p.add_argument("--rank_r", type=int, default=8)
    p.add_argument("--gt_top_q", type=float, default=0.90)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--out_json", type=str, default=str(Path(ROOT) / "outputs" / "semantic_signal_benchmark.json"))
    p.add_argument("--out_basis", type=str, default=str(Path(ROOT) / "outputs" / "semantic_basis_winner.npy"))
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = _load_standard_model(args.checkpoint, device=device, block_size=args.block_size)
    data = np.memmap(args.data_file, dtype=np.uint16, mode="r")
    if len(data) < args.block_size + 2:
        raise RuntimeError("data file too small for requested block size")

    U, Y, NLL, starts = _collect_updates(
        model=model,
        data=data,
        layer_idx=args.layer_idx,
        n_samples=args.n_samples,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=device,
        seed=args.seed,
    )
    Uc = U - U.mean(axis=0, keepdims=True)
    d = U.shape[1]
    G_oracle = _collect_grads_for_starts(
        model=model,
        data=data,
        layer_idx=args.layer_idx,
        starts=starts,
        batch_size=args.batch_size,
        block_size=args.block_size,
        device=device,
    )
    # Oracle target: first-order loss-improving effect of the full update.
    # Positive means the native update moves in a gradient-improving direction.
    oracle_effect = (-np.sum(G_oracle * Uc, axis=1)).astype(np.float64)
    oracle_effect = oracle_effect - float(np.mean(oracle_effect))

    rank_r = max(1, int(args.rank_r))

    # method: random (vector)
    rng = np.random.default_rng(args.seed + 7)
    b_random = _unit(rng.normal(size=(d,)))
    # random low-rank subspace
    B_random_sub = _orthonormalize(rng.normal(size=(d, rank_r)))

    # method: PCA(update)
    U_t = torch.from_numpy(Uc).to(device=device, dtype=torch.float32)
    _, _, V = torch.pca_lowrank(U_t, q=min(8, d), center=False, niter=4)
    b_pca = _unit(V[:, 0].detach().cpu().numpy().astype(np.float64))
    B_pca_sub = _orthonormalize(V[:, : min(rank_r, V.shape[1])].detach().cpu().numpy().astype(np.float64))

    # method: RPCA(update low-rank)
    L = _rpca_pcp(Uc, max_iter=120, tol=1e-5)
    Lt = torch.from_numpy(L.astype(np.float32)).to(device=device)
    _, _, V_r = torch.pca_lowrank(Lt, q=min(8, d), center=False, niter=3)
    b_rpca = _unit(V_r[:, 0].detach().cpu().numpy().astype(np.float64))
    B_rpca_sub = _orthonormalize(V_r[:, : min(rank_r, V_r.shape[1])].detach().cpu().numpy().astype(np.float64))

    # method: Fisher/G-top from gradients
    Gs = _collect_fisher_grads(
        model=model,
        data=data,
        layer_idx=args.layer_idx,
        n_samples=args.n_grad_samples,
        block_size=args.block_size,
        device=device,
        seed=args.seed,
    )
    Gc = Gs - Gs.mean(axis=0, keepdims=True)
    Gm = torch.from_numpy(Gc.astype(np.float32)).to(device)
    Gcov = (Gm.T @ Gm) / max(float(Gm.shape[0]), 1.0)
    evals, evecs = torch.linalg.eigh(Gcov)
    top_idx = torch.argsort(evals, descending=True)[: min(rank_r, Gcov.shape[0])]
    B_fisher_sub = _orthonormalize(evecs[:, top_idx].detach().cpu().numpy().astype(np.float64))
    b_fisher = _unit(B_fisher_sub[:, 0])

    methods = {
        "random": b_random,
        "random_subspace": (B_random_sub, True),
        "pca_update": b_pca,
        "pca_subspace": (B_pca_sub, True),
        "rpca_update": b_rpca,
        "rpca_subspace": (B_rpca_sub, True),
        "fisher_g_top": b_fisher,
        "fisher_subspace": (B_fisher_sub, True),
    }

    results: Dict[str, Dict[str, float]] = {}
    method_scores: Dict[str, np.ndarray] = {}
    method_gt_pred: Dict[str, np.ndarray] = {}
    for name, b in methods.items():
        scores = _score_from_method(Uc, b).astype(np.float64)
        method_scores[name] = scores
        mi, kl = _mi_and_weighted_kl(scores, Y, n_bins=args.n_bins)
        mi_p, kl_p = _perm_pvals(scores, Y, n_bins=args.n_bins, n_perm=args.n_perm, seed=args.seed + 13)
        sp = _spearman_abs(scores, NLL)
        enrich = _nll_enrichment(scores, NLL, q=0.90)
        b_vec = b[0][:, 0] if isinstance(b, tuple) else (b[:, 0] if getattr(b, "ndim", 1) > 1 else b)
        inter = _intervention_fidelity(
            model=model,
            data=data,
            layer_idx=args.layer_idx,
            direction=torch.from_numpy(b_vec.astype(np.float32)).to(device),
            block_size=args.block_size,
            n_contexts=args.n_contexts_intervene,
            device=device,
            seed=args.seed + 41,
        )
        U_proj = _project_updates_from_method(Uc, b)
        pred_effect = (-np.sum(G_oracle * U_proj, axis=1)).astype(np.float64)
        pred_effect = pred_effect - float(np.mean(pred_effect))
        method_gt_pred[name] = pred_effect
        gt = _ground_truth_metrics(pred_effect, oracle_effect, top_q=float(args.gt_top_q))
        results[name] = {
            "score_std": float(np.std(scores)),
            "mi_bits": float(mi / math.log(2.0)),
            "kl_weighted_nats": float(kl),
            "mi_pvalue": float(mi_p),
            "kl_pvalue": float(kl_p),
            "spearman_abs_score_vs_nll": float(sp),
            "nll_enrichment_q90": float(enrich),
            **gt,
            **inter,
        }

    # Compare against random_subspace with bootstrap CIs on MI/KL gains.
    rnd_scores = method_scores["random_subspace"]
    comparisons: Dict[str, Dict[str, float]] = {}
    for name, scores in method_scores.items():
        if name == "random_subspace":
            continue
        comparisons[name] = _bootstrap_delta_mi_kl(
            scores_a=scores,
            scores_b=rnd_scores,
            y=Y,
            n_bins=args.n_bins,
            n_boot=args.n_boot,
            seed=args.seed + 73,
        )
        results[name].update(comparisons[name])

    # Ground-truth-centered comparison against random_subspace.
    rnd_gt = method_gt_pred["random_subspace"]
    gt_comparisons: Dict[str, Dict[str, float]] = {}
    for name, pred in method_gt_pred.items():
        if name == "random_subspace":
            continue
        gt_comparisons[name] = _bootstrap_delta_ground_truth(
            pred_a=pred,
            pred_b=rnd_gt,
            oracle=oracle_effect,
            n_boot=args.n_boot,
            seed=args.seed + 97,
            top_q=float(args.gt_top_q),
        )
        results[name].update(gt_comparisons[name])

    # Select winner: statistically better than random_subspace and intervention-faithful.
    successful = []
    for name, r in results.items():
        if name.startswith("random") or name not in comparisons:
            continue
        is_sig = (r["delta_mi_bits_ci_lo"] > 0.0) and (r["delta_kl_nats_ci_lo"] > 0.0)
        is_faithful = (r["cosine_mean"] >= 0.60) and (r["rel_error_mean"] <= 0.90)
        if is_sig and is_faithful:
            successful.append(name)

    if successful:
        winner_no_gt = max(successful, key=lambda k: results[k]["mi_bits"])
        success_flag_no_gt = True
    else:
        # Fallback: best MI among non-random methods.
        cands = [k for k in methods.keys() if not k.startswith("random")]
        winner_no_gt = max(cands, key=lambda k: results[k]["mi_bits"])
        success_flag_no_gt = False

    # Select winner: ground-truth-centered direction + timing + faithfulness.
    successful_gt = []
    for name, r in results.items():
        if name.startswith("random") or name not in gt_comparisons:
            continue
        is_gt_sig = (r["delta_gt_corr_ci_lo"] > 0.0) and (r["delta_gt_top_recall_q90_ci_lo"] > 0.0)
        is_gt_dir = r["gt_sign_agree_top_q90"] >= 0.50
        is_faithful = (r["cosine_mean"] >= 0.60) and (r["rel_error_mean"] <= 0.90)
        if is_gt_sig and is_gt_dir and is_faithful:
            successful_gt.append(name)

    if successful_gt:
        winner = max(successful_gt, key=lambda k: results[k]["gt_corr"])
        success_flag = True
    else:
        cands = [k for k in methods.keys() if not k.startswith("random")]
        winner = max(cands, key=lambda k: results[k]["gt_corr"])
        success_flag = False

    summary = {
        "checkpoint": args.checkpoint,
        "data_file": args.data_file,
        "layer_idx": args.layer_idx,
        "n_samples": args.n_samples,
        "n_grad_samples": args.n_grad_samples,
        "n_contexts_intervene": args.n_contexts_intervene,
        "gt_top_q": float(args.gt_top_q),
        "metrics": results,
        "winner": winner,
        "successful": success_flag,
        "winner_no_ground_truth": winner_no_gt,
        "successful_no_ground_truth": success_flag_no_gt,
        "oracle_target": {
            "definition": "centered(-<dLoss/dh_layer_last, centered_update>)",
            "mean": float(np.mean(oracle_effect)),
            "std": float(np.std(oracle_effect)),
        },
        "success_criteria_ground_truth": {
            "delta_gt_corr_ci_lo_gt": 0.0,
            "delta_gt_top_recall_q90_ci_lo_gt": 0.0,
            "gt_sign_agree_top_q90_ge": 0.50,
            "cosine_mean_ge": 0.60,
            "rel_error_mean_le": 0.90,
        },
        "success_criteria_no_ground_truth": {
            "delta_mi_bits_ci_lo_gt": 0.0,
            "delta_kl_nats_ci_lo_gt": 0.0,
            "cosine_mean_ge": 0.60,
            "rel_error_mean_le": 0.90,
        },
        "winner_basis_path": args.out_basis,
    }

    # Export winner basis for runtime semantic signal.
    wb = methods[winner]
    if isinstance(wb, tuple):
        wb = wb[0]
    if isinstance(wb, np.ndarray) and wb.ndim == 1:
        wb = wb[:, None]
    wb = np.asarray(wb, dtype=np.float32)
    out_basis = Path(args.out_basis)
    out_basis.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_basis, wb)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
