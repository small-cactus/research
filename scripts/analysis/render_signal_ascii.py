import argparse
import json
from pathlib import Path

import numpy as np


def _spark(values: np.ndarray, width: int) -> str:
    chars = " .:-=+*#%@"
    if values.size == 0 or width <= 0:
        return ""
    if values.size < width:
        x = np.linspace(0, values.size - 1, num=width)
        idx = np.clip(np.round(x).astype(np.int64), 0, values.size - 1)
    else:
        idx = np.linspace(0, values.size - 1, num=width).astype(np.int64)
    v = values[idx]
    lo = float(np.nanmin(v))
    hi = float(np.nanmax(v))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return chars[0] * width
    n = len(chars) - 1
    bins = np.clip(((v - lo) / (hi - lo) * n).astype(np.int64), 0, n)
    return "".join(chars[b] for b in bins)


def _boundary_line(labels: np.ndarray, width: int) -> str:
    if labels.size == 0:
        return ""
    idx = np.linspace(0, labels.size - 1, num=width).astype(np.int64)
    return "".join("|" if int(labels[i]) == 1 else "." for i in idx)


def _load_trace(diag: dict, key: str) -> np.ndarray:
    traces = diag.get("trace_snippets") or {}
    arr = traces.get(key)
    if arr is None:
        return np.array([], dtype=np.float64)
    return np.array(arr, dtype=np.float64)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--diag_json", type=str, required=True)
    p.add_argument("--width", type=int, default=160)
    p.add_argument("--out_txt", type=str, default=None)
    args = p.parse_args()

    diag_path = Path(args.diag_json)
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    metrics = diag.get("metrics", {})

    labels = _load_trace(diag, "labels")
    nll = _load_trace(diag, "nll")
    c = _load_trace(diag, "c_or_entropy")
    td = _load_trace(diag, "TD")
    cp = _load_trace(diag, "td_cp_prob")
    qent = _load_trace(diag, "q_entropy")

    width = int(max(32, args.width))
    lines = [
        f"Diagnostics: {diag_path}",
        f"Dataset alias: {diag.get('dataset_alias')}",
        f"Model: {diag.get('model_type')}",
        f"AUC(c): {metrics.get('auc_c')}  AUC(TD): {metrics.get('auc_td')}  AUC(TD_CP): {metrics.get('auc_td_cp')}",
        "",
        "ASCII traces (downsampled):",
    ]
    if labels.size > 0:
        lines.append(f"boundary : {_boundary_line(labels, width)}")
    if nll.size > 0:
        lines.append(f"nll      : {_spark(nll, width)}")
    if c.size > 0:
        lines.append(f"c        : {_spark(c, width)}")
    if td.size > 0:
        lines.append(f"td       : {_spark(td, width)}")
    if cp.size > 0:
        lines.append(f"td_cp    : {_spark(cp, width)}")
    if qent.size > 0:
        lines.append(f"q_entropy: {_spark(qent, width)}")

    text = "\n".join(lines)
    if args.out_txt:
        out = Path(args.out_txt)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
