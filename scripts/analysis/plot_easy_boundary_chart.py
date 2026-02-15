import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _at_fpr(curve: Dict[str, List[float]], target_fpr: float) -> Dict[str, float]:
    fpr = np.asarray(curve.get("fpr", []), dtype=np.float64)
    precision = np.asarray(curve.get("precision", []), dtype=np.float64)
    recall = np.asarray(curve.get("recall", []), dtype=np.float64)
    threshold = np.asarray(curve.get("threshold", []), dtype=np.float64)
    alarm = np.asarray(curve.get("alarm_rate", []), dtype=np.float64)
    if fpr.size == 0:
        return {
            "fpr": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "threshold": float("nan"),
            "alarm_rate": float("nan"),
        }
    idx = int(np.argmin(np.abs(fpr - target_fpr)))
    return {
        "fpr": float(fpr[idx]),
        "precision": float(precision[idx]),
        "recall": float(recall[idx]),
        "threshold": float(threshold[idx]),
        "alarm_rate": float(alarm[idx]),
    }


def _short_model_name(tag: str) -> str:
    t = tag
    t = t.replace("regime_hsmm_", "")
    t = t.replace("_precision_hybrid_regime_hsmm_test", "")
    return t


def _plot_single_model(
    out_png: Path,
    model_tag: str,
    base_rate: float,
    signal_curves: Dict[str, Dict[str, List[float]]],
    signal_aucs: Dict[str, float],
    signals: List[str],
    budgets: List[float],
) -> Dict[str, Dict[str, float]]:
    # Gather points.
    by_signal: Dict[str, Dict[str, float]] = {}
    for s in signals:
        c = signal_curves.get(s, {})
        info = {"auc": float(signal_aucs.get(s, float("nan")))}
        for b in budgets:
            pt = _at_fpr(c, b)
            info[f"p@{b:.3f}"] = pt["precision"]
            info[f"r@{b:.3f}"] = pt["recall"]
            info[f"lift@{b:.3f}"] = pt["precision"] / max(base_rate, 1e-12) if np.isfinite(pt["precision"]) else float("nan")
        by_signal[s] = info

    # Plot.
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax0, ax1, ax2 = axes

    # 1) Precision vs FPR.
    for s in signals:
        c = signal_curves.get(s, {})
        fpr = np.asarray(c.get("fpr", []), dtype=np.float64)
        p = np.asarray(c.get("precision", []), dtype=np.float64)
        if fpr.size == 0:
            continue
        order = np.argsort(fpr)
        ax0.plot(fpr[order] * 100.0, p[order] * 100.0, linewidth=2.0, label=f"{s} (AUC {signal_aucs.get(s, float('nan')):.3f})")
    ax0.axhline(base_rate * 100.0, color="gray", linestyle="--", linewidth=1.2, label=f"random={base_rate*100.0:.2f}%")
    ax0.set_xlim(0.0, max(budgets) * 100.0)
    ax0.set_ylim(0.0, 100.0)
    ax0.set_xlabel("False Alarm Rate (%)")
    ax0.set_ylabel("Precision on True Boundaries (%)")
    ax0.set_title("1) If you allow more false alarms, precision changes")
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8)

    # 2) Precision at budget points.
    x = np.arange(len(budgets), dtype=np.float64)
    bw = 0.8 / max(len(signals), 1)
    for i, s in enumerate(signals):
        vals = [by_signal[s][f"p@{b:.3f}"] * 100.0 for b in budgets]
        ax1.bar(x + (i - (len(signals) - 1) / 2.0) * bw, vals, width=bw, label=s)
    ax1.axhline(base_rate * 100.0, color="gray", linestyle="--", linewidth=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b*100:.1f}%" for b in budgets])
    ax1.set_xlabel("False Alarm Budget (FPR)")
    ax1.set_ylabel("Precision (%)")
    ax1.set_title("2) Practical operating points")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(fontsize=8)

    # 3) Lift over random at budgets.
    for i, s in enumerate(signals):
        vals = [by_signal[s][f"lift@{b:.3f}"] for b in budgets]
        ax2.bar(x + (i - (len(signals) - 1) / 2.0) * bw, vals, width=bw, label=s)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b*100:.1f}%" for b in budgets])
    ax2.set_xlabel("False Alarm Budget (FPR)")
    ax2.set_ylabel("Lift vs random (x)")
    ax2.set_title("3) How much better than random")
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Easy Boundary Detection Chart: {_short_model_name(model_tag)}", fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    return by_signal


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_json", type=str, nargs="+", required=True)
    p.add_argument("--out_dir", type=str, default="outputs/hybrid_td/diagnostics")
    p.add_argument("--signals", type=str, default="nll_d1abs,td_cp,c,td")
    p.add_argument("--budgets", type=str, default="0.005,0.01,0.02,0.05")
    args = p.parse_args()

    signals = [s.strip() for s in args.signals.split(",") if s.strip()]
    budgets = [float(x.strip()) for x in args.budgets.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for inp in args.input_json:
        d = json.loads(Path(inp).read_text(encoding="utf-8"))
        model_tag = str(d.get("model_tag", Path(inp).stem))
        base_rate = float(d.get("base_boundary_rate", float("nan")))
        sig = d.get("signals", {})

        signal_curves: Dict[str, Dict[str, List[float]]] = {}
        signal_aucs: Dict[str, float] = {}
        for s in signals:
            if s in sig:
                signal_curves[s] = sig[s].get("curve", {})
                signal_aucs[s] = float(sig[s].get("auc_oriented", float("nan")))

        out_png = out_dir / f"easy_chart_{model_tag}.png"
        points = _plot_single_model(
            out_png=out_png,
            model_tag=model_tag,
            base_rate=base_rate,
            signal_curves=signal_curves,
            signal_aucs=signal_aucs,
            signals=[s for s in signals if s in signal_curves],
            budgets=budgets,
        )

        for s, info in points.items():
            row = {
                "model": model_tag,
                "signal": s,
                "auc_oriented": info["auc"],
                "base_rate": base_rate,
            }
            for b in budgets:
                row[f"precision_at_fpr_{b:.3f}"] = info[f"p@{b:.3f}"]
                row[f"recall_at_fpr_{b:.3f}"] = info[f"r@{b:.3f}"]
                row[f"lift_at_fpr_{b:.3f}"] = info[f"lift@{b:.3f}"]
            all_rows.append(row)

    # Write easy markdown table.
    lines = [
        "# Easy Boundary Chart Summary",
        "",
        "Interpretation: choose an FPR budget, then compare precision and lift.",
        "",
    ]
    for model in sorted(set(str(r["model"]) for r in all_rows)):
        lines.append(f"## {_short_model_name(model)}")
        lines.append("")
        lines.append("| signal | AUC | P@1%FPR | Lift@1% | P@2%FPR | Lift@2% |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        rows = [r for r in all_rows if str(r["model"]) == model]
        rows.sort(key=lambda z: float(z["auc_oriented"]), reverse=True)
        for r in rows:
            p1 = float(r.get("precision_at_fpr_0.010", float("nan")))
            l1 = float(r.get("lift_at_fpr_0.010", float("nan")))
            p2 = float(r.get("precision_at_fpr_0.020", float("nan")))
            l2 = float(r.get("lift_at_fpr_0.020", float("nan")))
            lines.append(f"| {r['signal']} | {float(r['auc_oriented']):.4f} | {p1:.4f} | {l1:.2f}x | {p2:.4f} | {l2:.2f}x |")
        lines.append("")

    (out_dir / "easy_chart_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote easy charts + summary to {out_dir}")


if __name__ == "__main__":
    main()

