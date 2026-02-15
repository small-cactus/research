import argparse
import json
from pathlib import Path

import numpy as np


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    if np.unique(y_true).size < 2:
        return float("nan")
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore

        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return float("nan")


def _phase_auc(labels: np.ndarray, period: int) -> float:
    n = labels.shape[0]
    if n < 4:
        return float("nan")
    cut = n // 2
    pos_train = np.arange(cut) % period
    pos_eval = np.arange(cut, n) % period
    means = np.zeros(period, dtype=np.float64)
    counts = np.zeros(period, dtype=np.float64)
    for p, y in zip(pos_train, labels[:cut]):
        means[p] += float(y)
        counts[p] += 1.0
    means = np.divide(means, np.maximum(counts, 1.0))
    score = means[pos_eval]
    return _safe_auc(labels[cut:], score)


def _pair_boundary_auc(states: np.ndarray, labels: np.ndarray, n_states: int) -> float:
    n = labels.shape[0]
    if n < 8:
        return float("nan")
    cut = n // 2
    table = np.zeros((n_states, n_states), dtype=np.float64)
    count = np.zeros((n_states, n_states), dtype=np.float64)
    for t in range(2, cut):
        a = int(states[t - 1])
        b = int(states[t - 2])
        table[a, b] += float(labels[t])
        count[a, b] += 1.0
    prob = np.divide(table, np.maximum(count, 1.0))
    scores = np.zeros(n - cut, dtype=np.float64)
    ys = labels[cut:]
    for j, t in enumerate(range(cut, n)):
        if t < 2:
            continue
        a = int(states[t - 1])
        b = int(states[t - 2])
        scores[j] = prob[a, b]
    return _safe_auc(ys, scores)


def _tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    p = p.astype(np.float64)
    q = q.astype(np.float64)
    p = p / max(p.sum(), 1.0)
    q = q / max(q.sum(), 1.0)
    return float(0.5 * np.abs(p - q).sum())


def _spark(values: np.ndarray, width: int) -> str:
    chars = " .:-=+*#%@"
    if values.size == 0 or width <= 0:
        return ""
    idx = np.linspace(0, values.size - 1, num=width).astype(np.int64)
    v = values[idx]
    lo = float(np.nanmin(v))
    hi = float(np.nanmax(v))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return chars[0] * width
    n = len(chars) - 1
    bins = np.clip(((v - lo) / (hi - lo) * n).astype(np.int64), 0, n)
    return "".join(chars[b] for b in bins)


def _state_char(x: int) -> str:
    lut = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if x < len(lut):
        return lut[x]
    return "?"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data/synthetic_regime_hsmm_tokens")
    p.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    p.add_argument("--periods", type=str, default="16,32,64,96,128,192,256")
    p.add_argument("--preview", type=int, default=256)
    p.add_argument("--out_json", type=str, default=None)
    p.add_argument("--out_txt", type=str, default=None)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    n_states = int(meta["n_states"])
    tokens_per_state = int(meta["tokens_per_state"])

    tokens = np.memmap(data_dir / f"{args.split}.bin", dtype=np.uint16, mode="r")
    labels = np.load(data_dir / f"{args.split}_labels.npy").astype(np.uint8)
    regimes = np.load(data_dir / f"{args.split}_regimes.npy").astype(np.uint8)
    states = np.load(data_dir / f"{args.split}_states.npy").astype(np.uint16)

    if states.shape[0] != tokens.shape[0]:
        states = (tokens.astype(np.int64) // tokens_per_state).astype(np.uint16)

    # Distribution parity across regimes.
    tok_counts0 = np.bincount(tokens[regimes == 0], minlength=int(meta["vocab_size"]))
    tok_counts1 = np.bincount(tokens[regimes == 1], minlength=int(meta["vocab_size"]))
    state_counts0 = np.bincount(states[regimes == 0], minlength=n_states)
    state_counts1 = np.bincount(states[regimes == 1], minlength=n_states)

    phase_results = {}
    for raw in args.periods.split(","):
        raw = raw.strip()
        if not raw:
            continue
        period = int(raw)
        phase_results[str(period)] = _phase_auc(labels, period)

    pair_auc = _pair_boundary_auc(states.astype(np.int64), labels.astype(np.int64), n_states=n_states)
    best_phase_period = None
    best_phase_auc = float("nan")
    for k, v in phase_results.items():
        if not np.isfinite(v):
            continue
        if best_phase_period is None or v > best_phase_auc:
            best_phase_period = int(k)
            best_phase_auc = float(v)

    preview = int(max(32, args.preview))
    m = min(preview, labels.shape[0])
    reg_line = "".join(str(int(x)) for x in regimes[:m])
    bnd_line = "".join("|" if int(x) == 1 else "." for x in labels[:m])
    state_line = "".join(_state_char(int(x)) for x in states[:m])
    token_spark = _spark(tokens.astype(np.float64), width=min(160, m))

    boundary_idx = np.flatnonzero(labels == 1)
    if boundary_idx.size > 1:
        dwell = np.diff(np.concatenate(([0], boundary_idx, [labels.shape[0]])))
        dwell_stats = {
            "count": int(dwell.shape[0]),
            "mean": float(dwell.mean()),
            "std": float(dwell.std()),
            "min": int(dwell.min()),
            "max": int(dwell.max()),
        }
    else:
        dwell_stats = {"count": int(boundary_idx.size), "mean": None, "std": None, "min": None, "max": None}

    report = {
        "data_dir": str(data_dir),
        "split": args.split,
        "n_tokens": int(tokens.shape[0]),
        "boundary_rate": float(labels.mean()),
        "n_boundaries": int(labels.sum()),
        "dwell_stats": dwell_stats,
        "tv_token_marginals_regime0_vs_regime1": _tv_distance(tok_counts0, tok_counts1),
        "tv_state_marginals_regime0_vs_regime1": _tv_distance(state_counts0, state_counts1),
        "phase_auc_by_period": phase_results,
        "phase_auc_best": best_phase_auc,
        "phase_auc_best_period": best_phase_period,
        "local_pair_boundary_auc": pair_auc,
        "preview": {
            "regime": reg_line,
            "boundary": bnd_line,
            "state": state_line,
            "token_spark_160": token_spark,
        },
    }

    lines = [
        f"Dataset: {data_dir}",
        f"Split: {args.split}  Tokens: {tokens.shape[0]}  Boundaries: {int(labels.sum())}  Rate: {labels.mean():.6f}",
        f"Dwell mean/std/min/max: {dwell_stats['mean']} / {dwell_stats['std']} / {dwell_stats['min']} / {dwell_stats['max']}",
        f"TV(token marginals by regime): {report['tv_token_marginals_regime0_vs_regime1']:.6f}",
        f"TV(state marginals by regime): {report['tv_state_marginals_regime0_vs_regime1']:.6f}",
        f"Best phase baseline AUC: {best_phase_auc:.4f} (period={best_phase_period})",
        f"Local pair baseline AUC: {pair_auc:.4f}",
        "",
        "Preview (first tokens):",
        f"regime : {reg_line}",
        f"bndry  : {bnd_line}",
        f"state  : {state_line}",
        f"spark  : {token_spark}",
    ]
    text = "\n".join(lines)

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_txt:
        out_txt = Path(args.out_txt)
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        out_txt.write_text(text, encoding="utf-8")

    print(text)


if __name__ == "__main__":
    main()
