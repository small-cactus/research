import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.precision_transformer_hybrid_gate import PPHybridGateConfig, PPTransformerLMHybridGate
from src.utils.checkpoints import normalize_state_dict


def _safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import average_precision_score  # type: ignore

        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def _safe_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float((y_true == y_pred).mean())


def _scan_f1_threshold(scores_train: np.ndarray, y_train: np.ndarray) -> float:
    best_thr = float(np.median(scores_train))
    best_f1 = -1.0
    y_train = y_train.astype(np.int64)
    for thr in np.quantile(scores_train, np.linspace(0.02, 0.98, 193)):
        pred = (scores_train >= thr).astype(np.int64)
        tp = int(((pred == 1) & (y_train == 1)).sum())
        fp = int(((pred == 1) & (y_train == 0)).sum())
        fn = int(((pred == 0) & (y_train == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 0.0 if (prec + rec) == 0 else 2.0 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = float(f1)
            best_thr = float(thr)
    return best_thr


def _binary_prf(scores: np.ndarray, y: np.ndarray, thr: float) -> dict:
    pred = (scores >= thr).astype(np.int64)
    y = y.astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 0.0 if (prec + rec) == 0 else 2.0 * prec * rec / (prec + rec)
    return {
        "threshold": float(thr),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "acc": _safe_accuracy(y, pred),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _spark(values: np.ndarray, width: int) -> str:
    chars = " .:-=+*#%@"
    if values.size == 0:
        return ""
    idx = np.linspace(0, values.size - 1, num=width).astype(np.int64)
    v = values[idx]
    lo = float(np.nanmin(v))
    hi = float(np.nanmax(v))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return chars[0] * width
    n = len(chars) - 1
    b = np.clip(((v - lo) / (hi - lo) * n).astype(np.int64), 0, n)
    return "".join(chars[i] for i in b)


def _line01(values: np.ndarray, width: int, on: str = "|", off: str = ".") -> str:
    if values.size == 0:
        return ""
    idx = np.linspace(0, values.size - 1, num=width).astype(np.int64)
    return "".join(on if int(values[i]) == 1 else off for i in idx)


def _robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad + eps
    return (x - med) / scale


def _cusum_positive(evidence: np.ndarray, kappa: float) -> np.ndarray:
    g = np.zeros_like(evidence, dtype=np.float64)
    prev = 0.0
    for i in range(evidence.shape[0]):
        prev = max(0.0, prev + float(evidence[i]) - float(kappa))
        g[i] = prev
    return g


def _logit_entropy_and_js(logits_bt: torch.Tensor, prev_prob: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    logits_np = logits_bt.detach().float().cpu().numpy()
    logits_np = logits_np - logits_np.max(axis=-1, keepdims=True)
    expv = np.exp(logits_np)
    p = expv / np.clip(expv.sum(axis=-1, keepdims=True), 1e-12, None)

    logp = np.log(np.clip(p, 1e-12, None))
    ent = -np.sum(p * logp, axis=-1)

    p_prev = np.empty_like(p)
    if prev_prob is None:
        p_prev[0] = p[0]
    else:
        p_prev[0] = prev_prob
    if p.shape[0] > 1:
        p_prev[1:] = p[:-1]
    m = 0.5 * (p + p_prev)
    logm = np.log(np.clip(m, 1e-12, None))
    js = 0.5 * np.sum(p * (logp - logm), axis=-1) + 0.5 * np.sum(p_prev * (np.log(np.clip(p_prev, 1e-12, None)) - logm), axis=-1)
    return ent.astype(np.float64), js.astype(np.float64), p[-1].astype(np.float64)


def _subspace_drift_signal(
    h: np.ndarray,
    window: int,
    proj_dim: int,
    rank: int,
    stride: int,
    seed: int,
) -> np.ndarray:
    n, d = h.shape
    out = np.zeros((n,), dtype=np.float64)
    if n < (2 * window + 4):
        return out

    rng = np.random.default_rng(seed)
    rmat = rng.standard_normal((d, proj_dim)).astype(np.float64) / max(np.sqrt(float(d)), 1.0)
    hp = h.astype(np.float64) @ rmat  # [n, proj_dim]

    raw = {}
    start = 2 * window - 1
    for t in range(start, n, max(1, stride)):
        a = hp[t - 2 * window + 1 : t - window + 1]
        b = hp[t - window + 1 : t + 1]
        a = a - a.mean(axis=0, keepdims=True)
        b = b - b.mean(axis=0, keepdims=True)
        if (np.linalg.norm(a) < 1e-10) or (np.linalg.norm(b) < 1e-10):
            raw[t] = 0.0
            continue
        try:
            _, _, vta = np.linalg.svd(a, full_matrices=False)
            _, _, vtb = np.linalg.svd(b, full_matrices=False)
            rr = min(rank, vta.shape[0], vtb.shape[0], proj_dim)
            ua = vta[:rr, :].T  # [proj_dim, rr]
            ub = vtb[:rr, :].T  # [proj_dim, rr]
            cs = np.linalg.svd(ua.T @ ub, full_matrices=False, compute_uv=False)
            cs = np.clip(cs, 0.0, 1.0)
            drift = 1.0 - float(cs.mean())
            raw[t] = drift
        except Exception:
            raw[t] = 0.0

    if not raw:
        return out
    idx = np.array(sorted(raw.keys()), dtype=np.int64)
    vals = np.array([raw[i] for i in idx], dtype=np.float64)
    out[:] = np.interp(np.arange(n), idx, vals, left=vals[0], right=vals[-1])
    return out


def _best_lag_auc(y: np.ndarray, score: np.ndarray, max_lag: int = 32) -> dict:
    best_auc = float("nan")
    best_lag = 0
    auc_by_lag = {}
    n = y.shape[0]
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            yy = y[-lag:]
            ss = score[: n + lag]
        elif lag > 0:
            yy = y[: n - lag]
            ss = score[lag:]
        else:
            yy = y
            ss = score
        auc = _safe_roc_auc(yy, ss)
        auc_by_lag[str(lag)] = float(auc)
        if np.isfinite(auc) and (not np.isfinite(best_auc) or auc > best_auc):
            best_auc = float(auc)
            best_lag = int(lag)
    return {
        "best_auc": float(best_auc),
        "best_lag": int(best_lag),
        "auc_by_lag": auc_by_lag,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--data_file", type=str, default="test.bin")
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--vocab_size", type=int, default=256)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--td_variant", type=str, default="regime_v2")
    p.add_argument("--subspace_window", type=int, default=24)
    p.add_argument("--subspace_proj_dim", type=int, default=16)
    p.add_argument("--subspace_rank", type=int, default=4)
    p.add_argument("--subspace_stride", type=int, default=4)
    p.add_argument("--cusum_quantile", type=float, default=0.60)
    p.add_argument("--lag_max", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=180)
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--out_txt", type=str, default=None)
    args = p.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    data_dir = Path(args.data_dir)
    data = np.memmap(data_dir / args.data_file, dtype=np.uint16, mode="r")
    label_path = data_dir / args.data_file.replace(".bin", "_labels.npy")
    regime_path = data_dir / args.data_file.replace(".bin", "_regimes.npy")

    labels = np.load(label_path).astype(np.int64) if label_path.exists() else None
    regimes = np.load(regime_path).astype(np.int64) if regime_path.exists() else None

    state = normalize_state_dict(torch.load(args.checkpoint, map_location=device))
    has_td = any(k.startswith("td_module.") for k in state.keys())
    has_router = any(k.startswith("router.") for k in state.keys())
    td_event_dim = 32
    if "td_module.event_head.bias" in state:
        td_event_dim = int(state["td_module.event_head.bias"].shape[0])
    elif "td_module.transition" in state:
        td_event_dim = int(state["td_module.transition"].shape[0])

    cfg = PPHybridGateConfig(
        vocab_size=args.vocab_size,
        max_seq_len=args.block_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        td_enabled=has_td,
        td_router_on=has_router,
        td_event_dim=td_event_dim,
        td_variant=args.td_variant,
    )
    model = PPTransformerLMHybridGate(cfg).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()

    h_all = []
    c_all = []
    td_all = []
    cp_all = []
    ent_all = []
    js_all = []
    yb_all = []
    yr_all = []

    prev_prob = None
    attn_c_key = f"layer{max(args.n_layers - 1, 0)}_attn_c"
    with torch.no_grad():
        for i in range(args.max_steps):
            start = i * args.block_size
            if start + args.block_size >= len(data):
                break
            x_np = np.asarray(data[start : start + args.block_size], dtype=np.int64)
            x = torch.from_numpy(x_np).unsqueeze(0).to(device)

            logits, aux = model(x, return_aux=True, return_full_states=True)
            h = aux["final_state"][0].detach().cpu().numpy()  # [T, D]
            h_all.append(h)

            c = aux.get(attn_c_key)
            if c is None:
                c = aux.get("layer0_attn_c")
            c_all.append(c[0, :, 0].detach().cpu().numpy() if c is not None else np.zeros(args.block_size, dtype=np.float64))

            td = aux.get("td")
            cp = aux.get("td_cp_prob")
            td_all.append(td[0, :, 0].detach().cpu().numpy() if td is not None else np.zeros(args.block_size, dtype=np.float64))
            cp_all.append(cp[0, :, 0].detach().cpu().numpy() if cp is not None else np.zeros(args.block_size, dtype=np.float64))

            ent, js, prev_prob = _logit_entropy_and_js(logits[0], prev_prob)
            ent_all.append(ent)
            js_all.append(js)

            if labels is not None:
                yb_all.append(labels[start : start + args.block_size])
            if regimes is not None:
                yr_all.append(regimes[start : start + args.block_size])

    hcat = np.concatenate(h_all, axis=0) if h_all else np.zeros((0, args.d_model), dtype=np.float64)
    ccat = np.concatenate(c_all, axis=0) if c_all else np.zeros((0,), dtype=np.float64)
    tdcat = np.concatenate(td_all, axis=0) if td_all else np.zeros((0,), dtype=np.float64)
    cpcat = np.concatenate(cp_all, axis=0) if cp_all else np.zeros((0,), dtype=np.float64)
    entcat = np.concatenate(ent_all, axis=0) if ent_all else np.zeros((0,), dtype=np.float64)
    jscat = np.concatenate(js_all, axis=0) if js_all else np.zeros((0,), dtype=np.float64)
    yb = np.concatenate(yb_all, axis=0).astype(np.int64) if yb_all else None
    yr = np.concatenate(yr_all, axis=0).astype(np.int64) if yr_all else None

    n = hcat.shape[0]
    dh = np.zeros((n,), dtype=np.float64)
    if n > 1:
        dh[1:] = np.linalg.norm(hcat[1:] - hcat[:-1], axis=1)
    curv = np.zeros((n,), dtype=np.float64)
    if n > 2:
        curv[2:] = np.linalg.norm(hcat[2:] - 2.0 * hcat[1:-1] + hcat[:-2], axis=1)

    sub = _subspace_drift_signal(
        h=hcat,
        window=args.subspace_window,
        proj_dim=args.subspace_proj_dim,
        rank=args.subspace_rank,
        stride=args.subspace_stride,
        seed=args.seed,
    )
    dc = np.zeros((n,), dtype=np.float64)
    if n > 1:
        dc[1:] = np.abs(ccat[1:] - ccat[:-1])
    attn_shock = dc + (1.0 - np.clip(ccat, 0.0, 1.0))
    dent = np.zeros((n,), dtype=np.float64)
    if n > 1:
        dent[1:] = np.abs(entcat[1:] - entcat[:-1])
    logit_drift = jscat + 0.5 * dent

    z_e = _robust_z(dh)
    z_k = _robust_z(curv)
    z_sub = _robust_z(sub)
    z_attn = _robust_z(attn_shock)
    z_logit = _robust_z(logit_drift)

    evidence = np.maximum(z_e, 0.0) + np.maximum(z_k, 0.0) + np.maximum(z_sub, 0.0) + np.maximum(z_attn, 0.0) + np.maximum(z_logit, 0.0)
    kappa = float(np.quantile(evidence, np.clip(args.cusum_quantile, 0.0, 1.0)))
    cusum = _cusum_positive(evidence, kappa)

    out = {
        "n_tokens_analyzed": int(n),
        "checkpoint": args.checkpoint,
        "data_file": str(data_dir / args.data_file),
        "has_td_module": bool(has_td),
        "has_router": bool(has_router),
        "cmsrd_config": {
            "subspace_window": int(args.subspace_window),
            "subspace_proj_dim": int(args.subspace_proj_dim),
            "subspace_rank": int(args.subspace_rank),
            "subspace_stride": int(args.subspace_stride),
            "cusum_quantile": float(args.cusum_quantile),
            "kappa": float(kappa),
        },
        "signal_stats": {
            "dh_mean": float(dh.mean()),
            "curv_mean": float(curv.mean()),
            "sub_mean": float(sub.mean()),
            "attn_shock_mean": float(attn_shock.mean()),
            "logit_drift_mean": float(logit_drift.mean()),
            "evidence_mean": float(evidence.mean()),
            "cusum_mean": float(cusum.mean()),
        },
    }

    split = max(4, n // 2)
    if yb is not None:
        out["boundary_rate"] = float(yb.mean())
        out["auc_boundary"] = {
            "c": _safe_roc_auc(yb, ccat),
            "td": _safe_roc_auc(yb, tdcat),
            "td_cp": _safe_roc_auc(yb, cpcat),
            "dh": _safe_roc_auc(yb, dh),
            "cmsrd_evidence": _safe_roc_auc(yb, evidence),
            "cmsrd_cusum": _safe_roc_auc(yb, cusum),
            "cmsrd_logit_drift": _safe_roc_auc(yb, logit_drift),
            "cmsrd_subspace": _safe_roc_auc(yb, sub),
        }
        out["ap_boundary"] = {
            "c": _safe_pr_auc(yb, ccat),
            "td": _safe_pr_auc(yb, tdcat),
            "td_cp": _safe_pr_auc(yb, cpcat),
            "dh": _safe_pr_auc(yb, dh),
            "cmsrd_evidence": _safe_pr_auc(yb, evidence),
            "cmsrd_cusum": _safe_pr_auc(yb, cusum),
        }
        train = slice(0, split)
        test = slice(split, n)
        thr_c = _scan_f1_threshold(ccat[train], yb[train])
        thr_td = _scan_f1_threshold(tdcat[train], yb[train])
        thr_cp = _scan_f1_threshold(cpcat[train], yb[train])
        thr_dh = _scan_f1_threshold(dh[train], yb[train])
        thr_e = _scan_f1_threshold(evidence[train], yb[train])
        thr_g = _scan_f1_threshold(cusum[train], yb[train])
        out["boundary_prf_test"] = {
            "c": _binary_prf(ccat[test], yb[test], thr_c),
            "td": _binary_prf(tdcat[test], yb[test], thr_td),
            "td_cp": _binary_prf(cpcat[test], yb[test], thr_cp),
            "dh": _binary_prf(dh[test], yb[test], thr_dh),
            "cmsrd_evidence": _binary_prf(evidence[test], yb[test], thr_e),
            "cmsrd_cusum": _binary_prf(cusum[test], yb[test], thr_g),
        }
        out["best_lag_auc"] = {
            "c": _best_lag_auc(yb, ccat, max_lag=args.lag_max),
            "td": _best_lag_auc(yb, tdcat, max_lag=args.lag_max),
            "td_cp": _best_lag_auc(yb, cpcat, max_lag=args.lag_max),
            "dh": _best_lag_auc(yb, dh, max_lag=args.lag_max),
            "cmsrd_evidence": _best_lag_auc(yb, evidence, max_lag=args.lag_max),
            "cmsrd_cusum": _best_lag_auc(yb, cusum, max_lag=args.lag_max),
        }
        out["boundary_window_means"] = {
            "cmsrd_e_at_boundary": float(evidence[yb == 1].mean()) if int((yb == 1).sum()) > 0 else float("nan"),
            "cmsrd_e_non_boundary": float(evidence[yb == 0].mean()) if int((yb == 0).sum()) > 0 else float("nan"),
            "cmsrd_g_at_boundary": float(cusum[yb == 1].mean()) if int((yb == 1).sum()) > 0 else float("nan"),
            "cmsrd_g_non_boundary": float(cusum[yb == 0].mean()) if int((yb == 0).sum()) > 0 else float("nan"),
            "td_cp_at_boundary": float(cpcat[yb == 1].mean()) if int((yb == 1).sum()) > 0 else float("nan"),
            "td_cp_non_boundary": float(cpcat[yb == 0].mean()) if int((yb == 0).sum()) > 0 else float("nan"),
        }

    if yr is not None:
        out["regime_rate"] = float(yr.mean())

    width = max(64, int(args.width))
    lines = []
    if yb is not None:
        lines.append(f"boundary     : {_line01(yb, width)}")
    if yr is not None:
        lines.append(f"regime       : {_line01(yr, width, on='1', off='0')}")
    lines.append(f"cmsrd_e      : {_spark(evidence, width)}")
    lines.append(f"cmsrd_cusum  : {_spark(cusum, width)}")
    lines.append(f"cmsrd_sub    : {_spark(sub, width)}")
    lines.append(f"cmsrd_logit  : {_spark(logit_drift, width)}")
    lines.append(f"c            : {_spark(ccat, width)}")
    lines.append(f"td           : {_spark(tdcat, width)}")
    lines.append(f"td_cp        : {_spark(cpcat, width)}")
    lines.append(f"dh           : {_spark(dh, width)}")
    out["ascii"] = lines

    text_lines = [
        f"Tokens analyzed: {out['n_tokens_analyzed']}",
        f"Checkpoint: {out['checkpoint']}",
        f"Data: {out['data_file']}",
    ]
    if "auc_boundary" in out:
        a = out["auc_boundary"]
        text_lines.append(
            "Boundary AUCs | "
            f"c={a['c']:.4f} td={a['td']:.4f} td_cp={a['td_cp']:.4f} dh={a['dh']:.4f} "
            f"cmsrd_e={a['cmsrd_evidence']:.4f} cmsrd_g={a['cmsrd_cusum']:.4f}"
        )
    if "ap_boundary" in out:
        a = out["ap_boundary"]
        text_lines.append(
            "Boundary APs  | "
            f"c={a['c']:.4f} td={a['td']:.4f} td_cp={a['td_cp']:.4f} dh={a['dh']:.4f} "
            f"cmsrd_e={a['cmsrd_evidence']:.4f} cmsrd_g={a['cmsrd_cusum']:.4f}"
        )
    text_lines.extend(out["ascii"])
    text = "\n".join(text_lines)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    if args.out_txt:
        out_txt = Path(args.out_txt)
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

