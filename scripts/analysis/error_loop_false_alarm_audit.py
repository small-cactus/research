import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.models.precision_transformer_hybrid_gate import PPHybridGateConfig, PPTransformerLMHybridGate
from src.utils.checkpoints import normalize_state_dict


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import average_precision_score  # type: ignore

        return float(average_precision_score(y_true, y_score))
    except Exception:
        return float("nan")


def _d1abs(x: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    if x.size > 1:
        y[1:] = np.abs(x[1:] - x[:-1])
    return y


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


def _collect_signals(
    checkpoint: str,
    td_variant: str,
    data_file: Path,
    labels: np.ndarray,
    block_size: int,
    max_steps: int,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    device: str,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    data = np.memmap(data_file, dtype=np.uint16, mode="r")
    state = normalize_state_dict(torch.load(checkpoint, map_location=device))
    model = _build_model(
        state=state,
        block_size=block_size,
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        td_variant=td_variant,
    ).to(device)
    model.eval()

    scalar_buffers: Dict[str, List[np.ndarray]] = {}
    nll_list: List[np.ndarray] = []

    with torch.no_grad():
        for i in range(max_steps):
            s = i * block_size
            if s + block_size >= len(data):
                break
            x_np = np.asarray(data[s : s + block_size], dtype=np.int64)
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

            lg = logits[0].detach().float().cpu()
            lp = torch.log_softmax(lg, dim=-1)
            nll = np.zeros((block_size,), dtype=np.float64)
            if block_size > 1:
                tgt = torch.from_numpy(x_np[1:]).long()
                nll[:-1] = (-lp[:-1].gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)).numpy()
                nll[-1] = nll[-2]
            nll_list.append(nll)

    # Flatten
    n_tokens = sum(a.shape[0] for a in nll_list)
    y = labels[:n_tokens].astype(np.int64)
    sig: Dict[str, np.ndarray] = {}
    for k, v in scalar_buffers.items():
        x = np.concatenate(v, axis=0)
        sig[k] = x
        sig[f"{k}_d1abs"] = _d1abs(x)
    nll = np.concatenate(nll_list, axis=0)
    sig["logit_nll"] = nll
    sig["logit_nll_d1abs"] = _d1abs(nll)
    return y, sig


def _signal_metrics(
    y: np.ndarray,
    x: np.ndarray,
    nll_d1: np.ndarray,
    budgets: List[float],
    split: int,
) -> Dict[str, object]:
    ytr = y[:split]
    yte = y[split:]
    xtr = x[:split]
    xte = x[split:]
    if xtr.size == 0 or np.std(xtr) < 1e-12:
        return {"skip": True}

    auc_pos = _safe_auc(ytr, xtr)
    auc_neg = _safe_auc(ytr, -xtr)
    sign = 1.0
    orient = "as_is"
    auc_oriented_train = auc_pos
    if np.isfinite(auc_neg) and (not np.isfinite(auc_pos) or auc_neg > auc_pos):
        sign = -1.0
        orient = "negated"
        auc_oriented_train = auc_neg

    xtr_o = sign * xtr
    xte_o = sign * xte
    auc_test = _safe_auc(yte, xte_o)
    ap_test = _safe_ap(yte, xte_o)
    base_rate = float(yte.mean())

    # Non-boundary nll spike definition from train set (95th percentile on non-boundary).
    nb_tr = ytr == 0
    if int(nb_tr.sum()) == 0:
        nll_thr = float(np.quantile(nll_d1[:split], 0.95))
    else:
        nll_thr = float(np.quantile(nll_d1[:split][nb_tr], 0.95))
    nll_spike_te = nll_d1[split:] >= nll_thr
    nb_te = yte == 0
    base_spike_nb = float(nll_spike_te[nb_te].mean()) if int(nb_te.sum()) > 0 else float("nan")

    points = []
    for b in budgets:
        # threshold chosen to target train FPR=b over train negatives
        neg_train = xtr_o[ytr == 0]
        if neg_train.size == 0:
            continue
        thr = float(np.quantile(neg_train, 1.0 - b))
        pred = (xte_o >= thr).astype(np.int64)

        tp = int(((pred == 1) & (yte == 1)).sum())
        fp = int(((pred == 1) & (yte == 0)).sum())
        fn = int(((pred == 0) & (yte == 1)).sum())
        tn = int(((pred == 0) & (yte == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        alarm_rate = (tp + fp) / max(tp + fp + fn + tn, 1)
        lift = precision / max(base_rate, 1e-12) if np.isfinite(base_rate) else float("nan")

        fp_mask = (pred == 1) & (yte == 0)
        fp_nll_spike = float(nll_spike_te[fp_mask].mean()) if int(fp_mask.sum()) > 0 else float("nan")
        fp_nll_enrich = fp_nll_spike / max(base_spike_nb, 1e-12) if np.isfinite(base_spike_nb) else float("nan")

        points.append(
            {
                "budget_fpr_target": float(b),
                "threshold": thr,
                "fpr_test": float(fpr),
                "precision_test": float(precision),
                "recall_test": float(recall),
                "alarm_rate_test": float(alarm_rate),
                "lift_over_base_test": float(lift),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "fp_nll_spike_rate": float(fp_nll_spike),
                "nonboundary_nll_spike_rate": float(base_spike_nb),
                "fp_nll_spike_enrichment": float(fp_nll_enrich),
            }
        )

    return {
        "skip": False,
        "orientation": orient,
        "auc_oriented_train": float(auc_oriented_train),
        "auc_oriented_test": float(auc_test),
        "ap_oriented_test": float(ap_test),
        "base_rate_test": float(base_rate),
        "points": points,
    }


def _likely_unrelated_flag(points: List[Dict[str, float]], budget_key: float = 0.02) -> bool:
    if not points:
        return False
    p = min(points, key=lambda z: abs(float(z["budget_fpr_target"]) - budget_key))
    lift = float(p["lift_over_base_test"])
    enrich = float(p["fp_nll_spike_enrichment"])
    return (lift < 1.5) and np.isfinite(enrich) and (enrich > 1.5)


def _plot_scatter(
    out_png: Path,
    signal_rows: List[Dict[str, object]],
    budget: float,
    title: str,
) -> None:
    xs = []
    ys = []
    labels = []
    colors = []
    for r in signal_rows:
        pts = r.get("points", [])
        if not pts:
            continue
        p = min(pts, key=lambda z: abs(float(z["budget_fpr_target"]) - budget))
        x = float(p["lift_over_base_test"])
        y = float(p["fp_nll_spike_enrichment"])
        if not np.isfinite(x) or not np.isfinite(y):
            continue
        xs.append(x)
        ys.append(y)
        labels.append(str(r["name"]))
        colors.append("tab:red" if _likely_unrelated_flag([p], budget_key=budget) else "tab:blue")

    plt.figure(figsize=(8, 6))
    if xs:
        plt.scatter(xs, ys, c=colors, alpha=0.7, s=18)
    plt.axvline(1.0, color="gray", linestyle="--", linewidth=1.0)
    plt.axhline(1.0, color="gray", linestyle="--", linewidth=1.0)
    plt.axvline(1.5, color="orange", linestyle=":", linewidth=1.0)
    plt.axhline(1.5, color="orange", linestyle=":", linewidth=1.0)
    plt.xlabel("Boundary Lift Over Random (at target FPR)")
    plt.ylabel("False-Alarm Enrichment on NLL Spikes")
    plt.title(title)
    plt.grid(alpha=0.25)
    # annotate a few strongest + weakest
    if xs:
        order = np.argsort(np.asarray(xs))
        idxs = list(order[:5]) + list(order[-5:])
        used = set()
        for i in idxs:
            if i in used:
                continue
            used.add(i)
            plt.annotate(labels[i], (xs[i], ys[i]), fontsize=7, alpha=0.9)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=170)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--td_variant", type=str, default="regime_v2")
    p.add_argument("--data_dir", type=str, default="data/synthetic_regime_hsmm_tokens")
    p.add_argument("--data_file", type=str, default="test.bin")
    p.add_argument("--block_size", type=int, default=128)
    p.add_argument("--max_steps", type=int, default=220)
    p.add_argument("--vocab_size", type=int, default=256)
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--budgets", type=str, default="0.005,0.01,0.02,0.05")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--out_md", type=str, required=True)
    p.add_argument("--out_png", type=str, required=True)
    args = p.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    budgets = [float(x.strip()) for x in args.budgets.split(",") if x.strip()]

    data_dir = Path(args.data_dir)
    labels = np.load(data_dir / args.data_file.replace(".bin", "_labels.npy")).astype(np.int64)
    y, sig = _collect_signals(
        checkpoint=args.checkpoint,
        td_variant=args.td_variant,
        data_file=data_dir / args.data_file,
        labels=labels,
        block_size=args.block_size,
        max_steps=args.max_steps,
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        device=device,
    )

    split = max(4, y.shape[0] // 2)
    nll_d1 = sig.get("logit_nll_d1abs", np.zeros_like(y, dtype=np.float64))

    rows = []
    for name, x in sig.items():
        m = _signal_metrics(y=y, x=x, nll_d1=nll_d1, budgets=budgets, split=split)
        if m.get("skip"):
            continue
        rows.append({"name": name, **m})

    # Sort by lift at 2% FPR then oriented AUC.
    def _score(r: Dict[str, object]) -> Tuple[float, float]:
        pts = r.get("points", [])
        if not pts:
            return (-1.0, -1.0)
        p = min(pts, key=lambda z: abs(float(z["budget_fpr_target"]) - 0.02))
        return (float(p["lift_over_base_test"]), float(r.get("auc_oriented_test", float("nan"))))

    rows.sort(key=_score, reverse=True)

    out = {
        "checkpoint": args.checkpoint,
        "td_variant": args.td_variant,
        "data_file": str(data_dir / args.data_file),
        "n_tokens_analyzed": int(y.shape[0]),
        "boundary_rate": float(y.mean()),
        "split_index": int(split),
        "budgets": budgets,
        "signals": rows,
    }

    # Build report
    lines = [
        "# Error Loop False-Alarm Audit",
        "",
        f"- Checkpoint: `{args.checkpoint}`",
        f"- Data: `{data_dir / args.data_file}`",
        f"- Tokens analyzed: `{y.shape[0]}`",
        f"- Boundary rate: `{y.mean():.6f}`",
        "",
        "## Top Signals by Lift @ FPR 2%",
        "",
        "| signal | AUC(test) | Precision@2%FPR | Lift@2% | FP-NLL-Enrich@2% |",
        "|---|---:|---:|---:|---:|",
    ]

    for r in rows[:30]:
        pts = r["points"]
        p2 = min(pts, key=lambda z: abs(float(z["budget_fpr_target"]) - 0.02))
        lines.append(
            f"| `{r['name']}` | {float(r['auc_oriented_test']):.4f} | "
            f"{float(p2['precision_test']):.4f} | {float(p2['lift_over_base_test']):.2f}x | "
            f"{float(p2['fp_nll_spike_enrichment']):.2f}x |"
        )

    unrelated = [r for r in rows if _likely_unrelated_flag(r.get("points", []), budget_key=0.02)]
    unrelated.sort(key=lambda z: float(z.get("auc_oriented_test", float("nan"))), reverse=True)
    lines.extend(
        [
            "",
            "## Likely Unrelated False-Alarm Drivers",
            "",
            "Criteria: lift@2%FPR < 1.5x and FP-NLL-enrichment@2%FPR > 1.5x",
            "",
            "| signal | AUC(test) | Lift@2% | FP-NLL-Enrich@2% |",
            "|---|---:|---:|---:|",
        ]
    )
    for r in unrelated[:40]:
        p2 = min(r["points"], key=lambda z: abs(float(z["budget_fpr_target"]) - 0.02))
        lines.append(
            f"| `{r['name']}` | {float(r['auc_oriented_test']):.4f} | "
            f"{float(p2['lift_over_base_test']):.2f}x | {float(p2['fp_nll_spike_enrichment']):.2f}x |"
        )

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_png = Path(args.out_png)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(lines), encoding="utf-8")

    title = f"Error-Loop Signal Audit ({Path(args.checkpoint).parent.name})"
    _plot_scatter(out_png=out_png, signal_rows=rows, budget=0.02, title=title)

    print(f"Wrote {out_json}")
    print(f"Wrote {out_md}")
    print(f"Wrote {out_png}")


if __name__ == "__main__":
    main()

