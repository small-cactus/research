import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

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


def _best_lag_auc(y: np.ndarray, score: np.ndarray, max_lag: int = 32) -> Dict[str, float]:
    best_auc = float("nan")
    best_lag = 0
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
        if np.isfinite(auc) and (not np.isfinite(best_auc) or auc > best_auc):
            best_auc = float(auc)
            best_lag = int(lag)
    return {"best_auc": float(best_auc), "best_lag": int(best_lag)}


def _scan_f1_threshold(scores_train: np.ndarray, y_train: np.ndarray) -> float:
    best_thr = float(np.median(scores_train))
    best_f1 = -1.0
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


def _binary_prf(scores: np.ndarray, y: np.ndarray, thr: float) -> Dict[str, float]:
    pred = (scores >= thr).astype(np.int64)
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


def _moving_mean_causal(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    c = np.concatenate(([0.0], np.cumsum(x.astype(np.float64))))
    for t in range(n):
        s = max(0, t - w + 1)
        out[t] = (c[t + 1] - c[s]) / float(t - s + 1)
    return out


def _moving_std_causal(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    c1 = np.concatenate(([0.0], np.cumsum(x.astype(np.float64))))
    c2 = np.concatenate(([0.0], np.cumsum((x.astype(np.float64) ** 2))))
    for t in range(n):
        s = max(0, t - w + 1)
        m = (c1[t + 1] - c1[s]) / float(t - s + 1)
        q = (c2[t + 1] - c2[s]) / float(t - s + 1)
        out[t] = max(q - m * m, 0.0) ** 0.5
    return out


def _moving_mean_center(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    half = max(1, w // 2)
    c = np.concatenate(([0.0], np.cumsum(x.astype(np.float64))))
    for t in range(n):
        s = max(0, t - half)
        e = min(n - 1, t + half)
        out[t] = (c[e + 1] - c[s]) / float(e - s + 1)
    return out


def _moving_std_center(x: np.ndarray, w: int) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    half = max(1, w // 2)
    c1 = np.concatenate(([0.0], np.cumsum(x.astype(np.float64))))
    c2 = np.concatenate(([0.0], np.cumsum((x.astype(np.float64) ** 2))))
    for t in range(n):
        s = max(0, t - half)
        e = min(n - 1, t + half)
        m = (c1[e + 1] - c1[s]) / float(e - s + 1)
        q = (c2[e + 1] - c2[s]) / float(e - s + 1)
        out[t] = max(q - m * m, 0.0) ** 0.5
    return out


def _build_model(
    state: Dict[str, torch.Tensor],
    block_size: int,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    td_variant: str,
) -> PPTransformerLMHybridGate:
    has_td = any(k.startswith("td_module.") for k in state.keys())
    has_router = any(k.startswith("router.") for k in state.keys())
    td_event_dim = 32
    if "td_module.event_head.bias" in state:
        td_event_dim = int(state["td_module.event_head.bias"].shape[0])
    elif "td_module.transition" in state:
        td_event_dim = int(state["td_module.transition"].shape[0])
    cfg = PPHybridGateConfig(
        vocab_size=vocab_size,
        max_seq_len=block_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        td_enabled=has_td,
        td_router_on=has_router,
        td_event_dim=td_event_dim,
        td_variant=td_variant,
    )
    m = PPTransformerLMHybridGate(cfg)
    m.load_state_dict(state, strict=False)
    return m


def _fit_regime_probe(h_train: np.ndarray, y_train: np.ndarray, h_eval: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression  # type: ignore

    mu = h_train.mean(axis=0, keepdims=True)
    sd = h_train.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    xtr = (h_train - mu) / sd
    xev = (h_eval - mu) / sd
    clf = LogisticRegression(max_iter=2500, class_weight="balanced")
    clf.fit(xtr, y_train)
    return clf.predict_proba(xev)[:, 1]


def _fit_boundary_models(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

    out: Dict[str, Dict[str, float]] = {}

    mu = x_train.mean(axis=0, keepdims=True)
    sd = x_train.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    xtr = (x_train - mu) / sd
    xev = (x_eval - mu) / sd

    lr = LogisticRegression(max_iter=3000, class_weight="balanced")
    lr.fit(xtr, y_train)
    lr_score = lr.predict_proba(xev)[:, 1]
    thr = _scan_f1_threshold(lr.predict_proba(xtr)[:, 1], y_train)
    out["logreg"] = {
        "auc": _safe_roc_auc(y_eval, lr_score),
        "ap": _safe_pr_auc(y_eval, lr_score),
        **_binary_prf(lr_score, y_eval, thr),
    }

    sample_weight = np.where(y_train == 1, float((y_train == 0).sum()) / max((y_train == 1).sum(), 1), 1.0)
    gb = HistGradientBoostingClassifier(max_depth=5, max_iter=250, random_state=0)
    gb.fit(x_train, y_train, sample_weight=sample_weight)
    gb_score = gb.predict_proba(x_eval)[:, 1]
    thr_g = _scan_f1_threshold(gb.predict_proba(x_train)[:, 1], y_train)
    out["hgb"] = {
        "auc": _safe_roc_auc(y_eval, gb_score),
        "ap": _safe_pr_auc(y_eval, gb_score),
        **_binary_prf(gb_score, y_eval, thr_g),
    }

    return out


def _fit_position_baseline(
    n_tokens: int,
    y_train: np.ndarray,
    y_eval: np.ndarray,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
) -> Dict[str, float]:
    from sklearn.linear_model import LogisticRegression  # type: ignore

    t = np.arange(n_tokens, dtype=np.int64)
    parts = [t.astype(np.float64) / max(n_tokens - 1, 1)]
    for m in (8, 16, 32, 64, 128):
        parts.append((t % m).astype(np.float64) / float(max(m - 1, 1)))
    x = np.stack(parts, axis=1)

    mu = x[train_idx].mean(axis=0, keepdims=True)
    sd = x[train_idx].std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    xtr = (x[train_idx] - mu) / sd
    xev = (x[eval_idx] - mu) / sd

    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr.fit(xtr, y_train)
    sc_ev = lr.predict_proba(xev)[:, 1]
    sc_tr = lr.predict_proba(xtr)[:, 1]
    thr = _scan_f1_threshold(sc_tr, y_train)
    return {
        "auc": _safe_roc_auc(y_eval, sc_ev),
        "ap": _safe_pr_auc(y_eval, sc_ev),
        **_binary_prf(sc_ev, y_eval, thr),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--data_file", type=str, default="test.bin")
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=260)
    p.add_argument("--vocab_size", type=int, default=256)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--td_variant", type=str, default="regime_v2")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--causal_window", type=int, default=16)
    p.add_argument("--center_window", type=int, default=16)
    p.add_argument("--top_k", type=int, default=24)
    p.add_argument("--lag_max", type=int, default=32)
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
    labels = np.load(data_dir / args.data_file.replace(".bin", "_labels.npy")).astype(np.int64)
    regimes_path = data_dir / args.data_file.replace(".bin", "_regimes.npy")
    regimes = np.load(regimes_path).astype(np.int64) if regimes_path.exists() else None

    state = normalize_state_dict(torch.load(args.checkpoint, map_location=device))
    model = _build_model(
        state=state,
        block_size=args.block_size,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        td_variant=args.td_variant,
    ).to(device)
    model.eval()

    scalar_buffers: Dict[str, List[np.ndarray]] = {}
    hidden_list: List[np.ndarray] = []
    tok_list: List[np.ndarray] = []
    nll_list: List[np.ndarray] = []
    ent_list: List[np.ndarray] = []
    margin_list: List[np.ndarray] = []

    with torch.no_grad():
        for i in range(args.max_steps):
            s = i * args.block_size
            if s + args.block_size >= len(data):
                break
            x_np = np.asarray(data[s : s + args.block_size], dtype=np.int64)
            x = torch.from_numpy(x_np).unsqueeze(0).to(device)
            logits, aux = model(x, return_aux=True, return_full_states=True)

            if i == 0:
                for k, v in aux.items():
                    if torch.is_tensor(v) and v.dim() == 3 and v.size(0) == 1 and v.size(2) == 1:
                        scalar_buffers[k] = []

            for k in list(scalar_buffers.keys()):
                v = aux.get(k)
                if v is None:
                    scalar_buffers.pop(k, None)
                    continue
                scalar_buffers[k].append(v[0, :, 0].detach().cpu().numpy().astype(np.float64))

            h = aux["final_state"][0].detach().cpu().numpy().astype(np.float64)
            hidden_list.append(h)
            tok_list.append(x_np.astype(np.int64))

            lg = logits[0].detach().float().cpu()
            lp = torch.log_softmax(lg, dim=-1)
            p = torch.softmax(lg, dim=-1)
            ent = -(p * torch.log(torch.clamp(p, min=1e-12))).sum(dim=-1).numpy().astype(np.float64)
            top2 = torch.topk(p, k=2, dim=-1).values
            margin = (top2[:, 0] - top2[:, 1]).numpy().astype(np.float64)
            nll = np.zeros((args.block_size,), dtype=np.float64)
            if args.block_size > 1:
                tgt = torch.from_numpy(x_np[1:]).long()
                nll[:-1] = (-lp[:-1].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)).numpy()
            nll[-1] = nll[-2] if args.block_size >= 2 else 0.0
            nll_list.append(nll)
            ent_list.append(ent)
            margin_list.append(margin)

    n_tokens = sum(len(x) for x in tok_list)
    yb = labels[:n_tokens]
    yr = regimes[:n_tokens] if regimes is not None else None

    H = np.concatenate(hidden_list, axis=0) if hidden_list else np.zeros((0, args.d_model), dtype=np.float64)
    Xtok = np.concatenate(tok_list, axis=0) if tok_list else np.zeros((0,), dtype=np.int64)

    feat: Dict[str, np.ndarray] = {}
    for k, v in scalar_buffers.items():
        feat[k] = np.concatenate(v, axis=0)

    feat["logit_nll"] = np.concatenate(nll_list, axis=0)
    feat["logit_entropy"] = np.concatenate(ent_list, axis=0)
    feat["logit_margin"] = np.concatenate(margin_list, axis=0)
    feat["hidden_norm"] = np.linalg.norm(H, axis=1)
    dh = np.zeros((n_tokens,), dtype=np.float64)
    if n_tokens > 1:
        dh[1:] = np.linalg.norm(H[1:] - H[:-1], axis=1)
    feat["hidden_dh"] = dh
    d2h = np.zeros((n_tokens,), dtype=np.float64)
    if n_tokens > 2:
        d2h[2:] = np.linalg.norm(H[2:] - 2.0 * H[1:-1] + H[:-2], axis=1)
    feat["hidden_curvature"] = d2h

    derived: Dict[str, np.ndarray] = {}
    for k, x in feat.items():
        dx = np.zeros_like(x)
        if x.shape[0] > 1:
            dx[1:] = np.abs(x[1:] - x[:-1])
        derived[k] = x
        derived[f"{k}_d1abs"] = dx

    split = max(4, n_tokens // 2)
    train = slice(0, split)
    test = slice(split, n_tokens)

    univar = []
    for k, x in derived.items():
        auc = _safe_roc_auc(yb[test], x[test])
        best = max(auc, 1.0 - auc) if np.isfinite(auc) else float("nan")
        lag = _best_lag_auc(yb, x, max_lag=args.lag_max)
        univar.append(
            {
                "name": k,
                "auc_test": float(auc),
                "auc_oriented_test": float(best),
                "best_lag_auc": float(lag["best_auc"]),
                "best_lag": int(lag["best_lag"]),
            }
        )
    univar.sort(key=lambda z: (z["auc_oriented_test"] if np.isfinite(z["auc_oriented_test"]) else -1.0), reverse=True)

    # Select top features by TRAIN-only oriented AUC to avoid leakage for model selection.
    train_rank = []
    for k, x in derived.items():
        auc_tr = _safe_roc_auc(yb[train], x[train])
        best_tr = max(auc_tr, 1.0 - auc_tr) if np.isfinite(auc_tr) else float("nan")
        train_rank.append((k, best_tr))
    train_rank.sort(key=lambda z: (z[1] if np.isfinite(z[1]) else -1.0), reverse=True)
    top_names = [k for k, _ in train_rank[: max(4, args.top_k)]]

    # Build causal and non-causal feature matrices.
    x_causal_parts = []
    x_oracle_parts = []
    for name in top_names:
        x = derived[name]
        dx = np.zeros_like(x)
        if x.shape[0] > 1:
            dx[1:] = x[1:] - x[:-1]
        m_c = _moving_mean_causal(x, args.causal_window)
        s_c = _moving_std_causal(x, args.causal_window)
        x_causal_parts.extend([x, dx, m_c, s_c])

        m_o = _moving_mean_center(x, args.center_window)
        s_o = _moving_std_center(x, args.center_window)
        x_oracle_parts.extend([x, dx, m_o, s_o])

    Xc = np.stack(x_causal_parts, axis=1) if x_causal_parts else np.zeros((n_tokens, 0), dtype=np.float64)
    Xo = np.stack(x_oracle_parts, axis=1) if x_oracle_parts else np.zeros((n_tokens, 0), dtype=np.float64)

    causal_models = _fit_boundary_models(Xc[train], yb[train], Xc[test], yb[test])
    oracle_models = _fit_boundary_models(Xo[train], yb[train], Xo[test], yb[test])
    rng = np.random.default_rng(0)
    y_perm = rng.permutation(yb[train])
    shuffled_control = _fit_boundary_models(Xc[train], y_perm, Xc[test], yb[test])

    t_idx = np.arange(n_tokens, dtype=np.int64)
    block_id = t_idx // max(args.block_size, 1)
    ev_train = (block_id % 2) == 0
    ev_test = ~ev_train
    if int(ev_train.sum()) >= 64 and int(ev_test.sum()) >= 64 and np.unique(yb[ev_train]).size >= 2 and np.unique(yb[ev_test]).size >= 2:
        causal_even_odd = _fit_boundary_models(Xc[ev_train], yb[ev_train], Xc[ev_test], yb[ev_test])
        pos_even_odd = _fit_position_baseline(
            n_tokens=n_tokens,
            y_train=yb[ev_train],
            y_eval=yb[ev_test],
            train_idx=t_idx[ev_train],
            eval_idx=t_idx[ev_test],
        )
    else:
        causal_even_odd = {}
        pos_even_odd = {}

    pos_main = _fit_position_baseline(
        n_tokens=n_tokens,
        y_train=yb[train],
        y_eval=yb[test],
        train_idx=t_idx[train],
        eval_idx=t_idx[test],
    )

    # Regime decoder driven signals.
    regime_results = {}
    if yr is not None and np.unique(yr).size >= 2:
        p_reg = np.zeros((n_tokens,), dtype=np.float64)
        p_reg[train] = _fit_regime_probe(H[train], yr[train], H[train])
        p_reg[test] = _fit_regime_probe(H[train], yr[train], H[test])
        dp = np.zeros_like(p_reg)
        if n_tokens > 1:
            dp[1:] = np.abs(p_reg[1:] - p_reg[:-1])
        unc = 1.0 - np.abs(2.0 * p_reg - 1.0)
        flip = p_reg * (1.0 - p_reg)
        for name, sig in [("regime_p", p_reg), ("regime_dp", dp), ("regime_unc", unc), ("regime_flip", flip)]:
            regime_results[name] = {
                "auc_test": _safe_roc_auc(yb[test], sig[test]),
                "ap_test": _safe_pr_auc(yb[test], sig[test]),
                **_best_lag_auc(yb, sig, max_lag=args.lag_max),
            }
        feat["regime_p"] = p_reg
        feat["regime_dp"] = dp
        feat["regime_unc"] = unc
        feat["regime_flip"] = flip

    best_univar = univar[0] if univar else None
    best_causal_auc = max(causal_models["logreg"]["auc"], causal_models["hgb"]["auc"])
    best_oracle_auc = max(oracle_models["logreg"]["auc"], oracle_models["hgb"]["auc"])
    feasibility = "random"
    if best_causal_auc >= 0.70:
        feasibility = "strong_causal_signal"
    elif best_causal_auc >= 0.60:
        feasibility = "weak_causal_signal"
    elif best_oracle_auc >= 0.65:
        feasibility = "signal_exists_but_not_causal_localization"

    out = {
        "checkpoint": args.checkpoint,
        "data_file": str(data_dir / args.data_file),
        "n_tokens_analyzed": int(n_tokens),
        "boundary_rate": float(yb.mean()),
        "feature_count_total": int(len(derived)),
        "feature_count_selected": int(len(top_names)),
        "top_features_by_oriented_auc_test": univar[:20],
        "selected_features_train": top_names,
        "boundary_models": {
            "causal": causal_models,
            "oracle_noncausal": oracle_models,
            "causal_shuffled_label_control": shuffled_control,
            "causal_even_odd_blocks": causal_even_odd,
            "position_baseline_main": pos_main,
            "position_baseline_even_odd": pos_even_odd,
        },
        "regime_decoder_boundary_signals": regime_results,
        "feasibility_call": feasibility,
        "best_univar": best_univar,
        "best_causal_auc": float(best_causal_auc),
        "best_oracle_auc": float(best_oracle_auc),
    }

    width = max(64, int(args.width))
    lines = [
        f"Tokens analyzed: {n_tokens}",
        f"Checkpoint: {args.checkpoint}",
        f"Data: {data_dir / args.data_file}",
        f"Boundary rate: {yb.mean():.6f}",
        f"Feasibility call: {feasibility}",
        f"Best univariate feature: {best_univar['name'] if best_univar is not None else 'none'}",
        f"Best univariate oriented AUC(test): {best_univar['auc_oriented_test'] if best_univar is not None else float('nan'):.4f}",
        "",
        "Boundary models (test):",
        (
            f"  causal logreg auc={causal_models['logreg']['auc']:.4f} ap={causal_models['logreg']['ap']:.4f} "
            f"f1={causal_models['logreg']['f1']:.4f}"
        ),
        (
            f"  causal hgb    auc={causal_models['hgb']['auc']:.4f} ap={causal_models['hgb']['ap']:.4f} "
            f"f1={causal_models['hgb']['f1']:.4f}"
        ),
        (
            f"  oracle logreg auc={oracle_models['logreg']['auc']:.4f} ap={oracle_models['logreg']['ap']:.4f} "
            f"f1={oracle_models['logreg']['f1']:.4f}"
        ),
        (
            f"  oracle hgb    auc={oracle_models['hgb']['auc']:.4f} ap={oracle_models['hgb']['ap']:.4f} "
            f"f1={oracle_models['hgb']['f1']:.4f}"
        ),
        (
            f"  shuffled ctl  auc={shuffled_control['hgb']['auc']:.4f} ap={shuffled_control['hgb']['ap']:.4f} "
            f"f1={shuffled_control['hgb']['f1']:.4f}"
        ),
        (
            f"  pos baseline  auc={pos_main['auc']:.4f} ap={pos_main['ap']:.4f} f1={pos_main['f1']:.4f}"
        ),
    ]
    if causal_even_odd:
        lines.extend(
            [
                (
                    f"  even/odd hgb auc={causal_even_odd['hgb']['auc']:.4f} ap={causal_even_odd['hgb']['ap']:.4f} "
                    f"f1={causal_even_odd['hgb']['f1']:.4f}"
                ),
                (
                    f"  even/odd pos auc={pos_even_odd.get('auc', float('nan')):.4f} "
                    f"ap={pos_even_odd.get('ap', float('nan')):.4f} "
                    f"f1={pos_even_odd.get('f1', float('nan')):.4f}"
                ),
            ]
        )
    lines.extend(
        [
            "",
            f"boundary: {_line01(yb, width)}",
        ]
    )
    if "regime_dp" in feat:
        lines.append(f"regime_dp: {_spark(feat['regime_dp'], width)}")
    if best_univar is not None and best_univar["name"] in derived:
        lines.append(f"best_feat: {_spark(derived[best_univar['name']], width)}")
    lines.append(f"hidden_dh: {_spark(feat['hidden_dh'], width)}")
    lines.append(f"logit_nll: {_spark(feat['logit_nll'], width)}")
    text = "\n".join(lines)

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
