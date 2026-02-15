import argparse
import json
from pathlib import Path
import os
import sys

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


def _safe_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size == 0:
        return float("nan")
    return float((y_true == y_pred).mean())


def _scan_f1_threshold(scores_train: np.ndarray, y_train: np.ndarray) -> float:
    best_thr = float(np.median(scores_train))
    best_f1 = -1.0
    y_train = y_train.astype(np.int64)
    for thr in np.quantile(scores_train, np.linspace(0.05, 0.95, 181)):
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
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _fit_logreg_probe(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
    except Exception:
        return {
            "acc": float("nan"),
            "auc": float("nan"),
            "note": "sklearn LogisticRegression unavailable",
        }
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xtr = (X_train - mu) / sd
    Xte = (X_test - mu) / sd
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, y_train)
    prob = clf.predict_proba(Xte)[:, 1]
    pred = (prob >= 0.5).astype(np.int64)
    return {
        "acc": _safe_accuracy(y_test, pred),
        "auc": _safe_roc_auc(y_test, prob),
    }


def _run_length_from_boundaries(labels: np.ndarray) -> np.ndarray:
    rl = np.zeros_like(labels, dtype=np.float64)
    run = 0
    for i in range(labels.shape[0]):
        if labels[i] == 1:
            run = 0
        rl[i] = run
        run += 1
    return rl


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
    else:
        td_event_dim = 32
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

    H_all = []
    x_all = []
    c_all = []
    td_all = []
    cp_all = []
    yb_all = []
    yr_all = []

    with torch.no_grad():
        for i in range(args.max_steps):
            start = i * args.block_size
            if start + args.block_size >= len(data):
                break
            x_np = np.asarray(data[start : start + args.block_size], dtype=np.int64)
            x = torch.from_numpy(x_np).unsqueeze(0).to(device)
            _, aux = model(x, return_aux=True, return_full_states=True)
            h = aux["final_state"][0].detach().cpu().numpy()  # [T, D]
            H_all.append(h)
            x_all.append(x_np.astype(np.int64))

            c = aux.get("layer0_attn_c")
            c_all.append(c[0, :, 0].detach().cpu().numpy() if c is not None else np.zeros(args.block_size, dtype=np.float32))
            td = aux.get("td")
            td_all.append(td[0, :, 0].detach().cpu().numpy() if td is not None else np.zeros(args.block_size, dtype=np.float32))
            cp = aux.get("td_cp_prob")
            cp_all.append(cp[0, :, 0].detach().cpu().numpy() if cp is not None else np.zeros(args.block_size, dtype=np.float32))

            if labels is not None:
                yb_all.append(labels[start : start + args.block_size])
            if regimes is not None:
                yr_all.append(regimes[start : start + args.block_size])

    H = np.concatenate(H_all, axis=0) if H_all else np.zeros((0, args.d_model), dtype=np.float32)
    Xtok = np.concatenate(x_all, axis=0) if x_all else np.zeros((0,), dtype=np.int64)
    C = np.concatenate(c_all, axis=0) if c_all else np.zeros((0,), dtype=np.float32)
    TD = np.concatenate(td_all, axis=0) if td_all else np.zeros((0,), dtype=np.float32)
    CP = np.concatenate(cp_all, axis=0) if cp_all else np.zeros((0,), dtype=np.float32)
    yb = np.concatenate(yb_all, axis=0).astype(np.int64) if yb_all else None
    yr = np.concatenate(yr_all, axis=0).astype(np.int64) if yr_all else None

    dh = np.zeros(H.shape[0], dtype=np.float64)
    if H.shape[0] > 1:
        dh[1:] = np.linalg.norm(H[1:] - H[:-1], axis=1)

    n = H.shape[0]
    split = max(4, n // 2)
    out = {
        "n_tokens_analyzed": int(n),
        "checkpoint": args.checkpoint,
        "data_file": str(data_dir / args.data_file),
        "has_td_module": bool(has_td),
        "has_router": bool(has_router),
    }

    if yb is not None:
        out["boundary_rate"] = float(yb.mean())
        out["auc_boundary"] = {
            "c": _safe_roc_auc(yb, C),
            "td": _safe_roc_auc(yb, TD),
            "td_cp": _safe_roc_auc(yb, CP),
            "dh": _safe_roc_auc(yb, dh),
        }
        train = slice(0, split)
        test = slice(split, n)
        thr_c = _scan_f1_threshold(C[train], yb[train])
        thr_td = _scan_f1_threshold(TD[train], yb[train])
        thr_cp = _scan_f1_threshold(CP[train], yb[train])
        thr_dh = _scan_f1_threshold(dh[train], yb[train])
        out["boundary_prf_test"] = {
            "c": _binary_prf(C[test], yb[test], thr_c),
            "td": _binary_prf(TD[test], yb[test], thr_td),
            "td_cp": _binary_prf(CP[test], yb[test], thr_cp),
            "dh": _binary_prf(dh[test], yb[test], thr_dh),
        }
        out["boundary_window_means"] = {
            "dh_at_boundary": float(dh[yb == 1].mean()) if int((yb == 1).sum()) > 0 else float("nan"),
            "dh_non_boundary": float(dh[yb == 0].mean()) if int((yb == 0).sum()) > 0 else float("nan"),
            "c_at_boundary": float(C[yb == 1].mean()) if int((yb == 1).sum()) > 0 else float("nan"),
            "c_non_boundary": float(C[yb == 0].mean()) if int((yb == 0).sum()) > 0 else float("nan"),
            "td_cp_at_boundary": float(CP[yb == 1].mean()) if int((yb == 1).sum()) > 0 else float("nan"),
            "td_cp_non_boundary": float(CP[yb == 0].mean()) if int((yb == 0).sum()) > 0 else float("nan"),
        }
        run_len = _run_length_from_boundaries(yb)
        if n > 8:
            Y = np.log1p(run_len[:split])
            Xt = H[:split]
            mu = Xt.mean(axis=0, keepdims=True)
            sd = Xt.std(axis=0, keepdims=True)
            sd = np.where(sd < 1e-6, 1.0, sd)
            Xt = (Xt - mu) / sd
            w, *_ = np.linalg.lstsq(Xt, Y, rcond=None)
            Xte = (H[split:] - mu) / sd
            pred = Xte @ w
            yt = np.log1p(run_len[split:])
            ss_res = float(np.sum((yt - pred) ** 2))
            ss_tot = float(np.sum((yt - yt.mean()) ** 2))
            out["run_length_probe_r2"] = float(1.0 - ss_res / max(ss_tot, 1e-8))

    if yr is not None:
        out["regime_rate"] = float(yr.mean())
        probe_raw = _fit_logreg_probe(H[:split], yr[:split], H[split:], yr[split:])

        # Remove token-identity effects by subtracting per-token hidden mean on train.
        V = int(max(args.vocab_size, int(Xtok.max()) + 1))
        token_sum = np.zeros((V, H.shape[1]), dtype=np.float64)
        token_cnt = np.zeros((V, 1), dtype=np.float64)
        for t in range(split):
            tok = int(Xtok[t])
            token_sum[tok] += H[t]
            token_cnt[tok] += 1.0
        token_mu = token_sum / np.maximum(token_cnt, 1.0)
        H_resid = H - token_mu[Xtok]
        probe_resid = _fit_logreg_probe(H_resid[:split], yr[:split], H_resid[split:], yr[split:])

        # Low-frequency pooled hidden probe.
        k = 8
        H_pool = H.copy()
        for t in range(H.shape[0]):
            s = max(0, t - k + 1)
            H_pool[t] = H[s : t + 1].mean(axis=0)
        probe_pool = _fit_logreg_probe(H_pool[:split], yr[:split], H_pool[split:], yr[split:])

        out["regime_probe"] = {
            "hidden_raw": probe_raw,
            "hidden_residualized_token": probe_resid,
            "hidden_pooled_k8": probe_pool,
        }

        # Unsupervised regime extraction quality.
        try:
            from sklearn.cluster import KMeans  # type: ignore
            from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score  # type: ignore
            from sklearn.decomposition import PCA  # type: ignore

            pca = PCA(n_components=min(16, H.shape[1]), random_state=0)
            Z = pca.fit_transform(H[:split])
            km = KMeans(n_clusters=2, n_init=20, random_state=0)
            km.fit(Z)
            Zte = pca.transform(H[split:])
            cl = km.predict(Zte)
            # Label-swap alignment for plain accuracy.
            acc0 = _safe_accuracy(yr[split:], cl)
            acc1 = _safe_accuracy(yr[split:], 1 - cl)
            out["unsupervised_regime"] = {
                "kmeans_acc_best_swap": float(max(acc0, acc1)),
                "ari": float(adjusted_rand_score(yr[split:], cl)),
                "nmi": float(normalized_mutual_info_score(yr[split:], cl)),
                "pca_var_top5": pca.explained_variance_ratio_[:5].tolist(),
            }
        except Exception as exc:
            out["unsupervised_regime"] = {"error": str(exc)}

    # ASCII traces for quick visual inspection.
    width = max(64, int(args.width))
    lines = []
    if yb is not None:
        lines.append(f"boundary: {_line01(yb, width)}")
    if yr is not None:
        lines.append(f"regime  : {_line01(yr, width, on='1', off='0')}")
    lines.append(f"c       : {_spark(C, width)}")
    lines.append(f"td      : {_spark(TD, width)}")
    lines.append(f"td_cp   : {_spark(CP, width)}")
    lines.append(f"dh      : {_spark(dh, width)}")
    out["ascii"] = lines

    text_lines = [
        f"Tokens analyzed: {out['n_tokens_analyzed']}",
        f"Checkpoint: {out['checkpoint']}",
        f"Data: {out['data_file']}",
    ]
    if "auc_boundary" in out:
        text_lines.append(
            "Boundary AUCs | "
            f"c={out['auc_boundary']['c']:.4f} td={out['auc_boundary']['td']:.4f} "
            f"td_cp={out['auc_boundary']['td_cp']:.4f} dh={out['auc_boundary']['dh']:.4f}"
        )
    if "regime_probe" in out:
        r = out["regime_probe"]
        text_lines.append(
            "Regime probe AUCs | "
            f"raw={r['hidden_raw']['auc']:.4f} resid_token={r['hidden_residualized_token']['auc']:.4f} "
            f"pooled={r['hidden_pooled_k8']['auc']:.4f}"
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
