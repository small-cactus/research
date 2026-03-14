import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    if y.size == 0 or np.unique(y).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore

        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def _orient_scores(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, str, float]:
    a_pos = _safe_auc(y, s)
    a_neg = _safe_auc(y, -s)
    if np.isfinite(a_neg) and (not np.isfinite(a_pos) or a_neg > a_pos):
        return -s, "negated", float(a_neg)
    return s, "as_is", float(a_pos)


def _curve_fpr_precision(y: np.ndarray, s: np.ndarray, n_thr: int = 300) -> Dict[str, np.ndarray]:
    if s.size == 0:
        z = np.zeros((0,), dtype=np.float64)
        return {"threshold": z, "fpr": z, "precision": z, "recall": z, "alarm_rate": z}

    qs = np.linspace(0.0, 1.0, n_thr)
    thrs = np.quantile(s, qs)
    # Sweep from strict to loose threshold.
    thrs = np.unique(thrs[::-1])

    fpr = np.zeros((thrs.shape[0],), dtype=np.float64)
    prec = np.zeros((thrs.shape[0],), dtype=np.float64)
    rec = np.zeros((thrs.shape[0],), dtype=np.float64)
    alarm = np.zeros((thrs.shape[0],), dtype=np.float64)

    y = y.astype(np.int64)
    for i, t in enumerate(thrs):
        pred = (s >= t).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec[i] = tp / max(tp + fp, 1)
        rec[i] = tp / max(tp + fn, 1)
        fpr[i] = fp / max(fp + tn, 1)
        alarm[i] = (tp + fp) / max(tp + fp + fn + tn, 1)

    return {
        "threshold": thrs.astype(np.float64),
        "fpr": fpr,
        "precision": prec,
        "recall": rec,
        "alarm_rate": alarm,
    }


def _interp_at_fpr(curve: Dict[str, np.ndarray], target_fpr: float) -> Dict[str, float]:
    fpr = curve["fpr"]
    if fpr.size == 0:
        return {"target_fpr": float(target_fpr), "precision": float("nan"), "recall": float("nan"), "threshold": float("nan"), "alarm_rate": float("nan")}
    idx = int(np.argmin(np.abs(fpr - target_fpr)))
    return {
        "target_fpr": float(target_fpr),
        "precision": float(curve["precision"][idx]),
        "recall": float(curve["recall"][idx]),
        "threshold": float(curve["threshold"][idx]),
        "alarm_rate": float(curve["alarm_rate"][idx]),
    }


def _d1abs(x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    if x.size > 1:
        y[1:] = np.abs(x[1:] - x[:-1])
    return y


def _load_signals(diag_path: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    d = json.loads(diag_path.read_text(encoding="utf-8"))
    ts = d.get("trace_snippets", {})
    labels = np.asarray(ts.get("labels", []), dtype=np.int64)
    if labels.size == 0:
        raise ValueError(f"No labels in trace_snippets for {diag_path}")

    raw_map = {
        "td": "TD",
        "td_cp": "td_cp_prob",
        "c": "c_or_entropy",
        "nll": "nll",
        "w_low": "router_w_low",
        "w_tok": "router_w_tok",
    }
    sig: Dict[str, np.ndarray] = {}
    for name, key in raw_map.items():
        v = np.asarray(ts.get(key, []), dtype=np.float64)
        if v.size != labels.size:
            continue
        sig[name] = v
        sig[f"{name}_d1abs"] = _d1abs(v)
    return labels, sig


def _plot_model_curves(
    out_png: Path,
    curves: Dict[str, Dict[str, np.ndarray]],
    model_tag: str,
    base_rate: float,
) -> None:
    plt.figure(figsize=(8, 6))
    for name, c in curves.items():
        if c["fpr"].size == 0:
            continue
        order = np.argsort(c["fpr"])
        x = c["fpr"][order]
        y = c["precision"][order]
        plt.plot(x, y, linewidth=1.8, label=name)
    plt.axhline(base_rate, color="gray", linestyle="--", linewidth=1.0, label=f"base precision={base_rate:.4f}")
    plt.xlim(0.0, 0.08)
    plt.ylim(0.0, 1.0)
    plt.xlabel("False Alarm Rate (FPR)")
    plt.ylabel("Precision on True Boundaries")
    plt.title(f"Threshold Sweep: FPR vs Precision ({model_tag})")
    plt.legend(fontsize=8, ncols=2)
    plt.grid(alpha=0.25)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--diag_files", type=str, nargs="+", required=True)
    p.add_argument("--out_dir", type=str, default="outputs/hybrid_td/diagnostics")
    p.add_argument("--n_thr", type=int, default=300)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, object]] = []
    targets = [0.005, 0.01, 0.02, 0.03, 0.05]

    for f in args.diag_files:
        fp = Path(f)
        labels, sig = _load_signals(fp)
        base_rate = float(labels.mean())
        model_tag = fp.stem.replace("diag_", "")

        curves: Dict[str, Dict[str, np.ndarray]] = {}
        orient_meta = {}
        for name, s in sig.items():
            so, orient, auc = _orient_scores(labels, s)
            curve = _curve_fpr_precision(labels, so, n_thr=args.n_thr)
            curves[name] = curve
            orient_meta[name] = {"orientation": orient, "auc_oriented": auc}

            row = {
                "model": model_tag,
                "signal": name,
                "orientation": orient,
                "auc_oriented": float(auc),
                "base_precision": base_rate,
            }
            for t in targets:
                pt = _interp_at_fpr(curve, t)
                row[f"precision_at_fpr_{t:.3f}"] = pt["precision"]
                row[f"recall_at_fpr_{t:.3f}"] = pt["recall"]
                row[f"threshold_at_fpr_{t:.3f}"] = pt["threshold"]
            summary_rows.append(row)

        out_png = out_dir / f"threshold_precision_vs_false_alarm_{model_tag}.png"
        _plot_model_curves(out_png=out_png, curves=curves, model_tag=model_tag, base_rate=base_rate)

        dump = {
            "diag_file": str(fp),
            "model_tag": model_tag,
            "base_boundary_rate": base_rate,
            "signals": {},
        }
        for name, c in curves.items():
            dump["signals"][name] = {
                "orientation": orient_meta[name]["orientation"],
                "auc_oriented": orient_meta[name]["auc_oriented"],
                "curve": {k: v.tolist() for k, v in c.items()},
                "points": [_interp_at_fpr(c, t) for t in targets],
            }
        (out_dir / f"threshold_precision_vs_false_alarm_{model_tag}.json").write_text(
            json.dumps(dump, indent=2), encoding="utf-8"
        )

    # Markdown summary table for key signals.
    key_signals = ["td", "td_cp", "c", "nll_d1abs", "w_low_d1abs", "w_tok_d1abs"]
    lines = [
        "# Threshold Sweep Summary (FPR vs Precision)",
        "",
        "Signals are thresholded without rerunning evals; data source is saved `trace_snippets` in diag JSON files.",
        "",
    ]
    for model in sorted(set(str(r["model"]) for r in summary_rows)):
        lines.append(f"## {model}")
        lines.append("")
        lines.append("| signal | oriented AUC | P@FPR1% | P@FPR2% | P@FPR5% |")
        lines.append("|---|---:|---:|---:|---:|")
        rows = [r for r in summary_rows if str(r["model"]) == model and str(r["signal"]) in key_signals]
        rows.sort(key=lambda z: float(z["auc_oriented"]), reverse=True)
        for r in rows:
            lines.append(
                f"| {r['signal']} | {float(r['auc_oriented']):.4f} | "
                f"{float(r['precision_at_fpr_0.010']):.4f} | "
                f"{float(r['precision_at_fpr_0.020']):.4f} | "
                f"{float(r['precision_at_fpr_0.050']):.4f} |"
            )
        lines.append("")

    (out_dir / "threshold_precision_vs_false_alarm_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote plots + JSON + summary to {out_dir}")


if __name__ == "__main__":
    main()

