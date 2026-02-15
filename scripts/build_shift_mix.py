import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _mix_split(
    wt_path: Path,
    ptb_path: Path,
    out_path: Path,
    block_size: int,
    split_ratio: float,
    label_out_path: Path | None = None,
):
    half = int(block_size * split_ratio)
    half = max(1, min(block_size - 1, half))
    other = block_size - half

    wt = np.memmap(wt_path, dtype=np.uint16, mode="r")
    ptb = np.memmap(ptb_path, dtype=np.uint16, mode="r")

    wt_blocks = len(wt) // half
    ptb_blocks = len(ptb) // other
    n_blocks = min(wt_blocks, ptb_blocks)

    out_len = n_blocks * block_size
    out = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(out_len,))
    labels = None
    if label_out_path is not None:
        labels = np.lib.format.open_memmap(label_out_path, mode="w+", dtype=np.uint8, shape=(out_len,))

    for i in range(n_blocks):
        wt_start = i * half
        ptb_start = i * other
        out_start = i * block_size
        out[out_start : out_start + half] = wt[wt_start : wt_start + half]
        out[out_start + half : out_start + block_size] = ptb[ptb_start : ptb_start + other]
        if labels is not None:
            labels[out_start : out_start + half] = 0
            labels[out_start + half : out_start + block_size] = 1

    out.flush()
    if labels is not None:
        labels.flush()
    return int(out_len)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikitext_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext2_sp_tokens"))
    parser.add_argument("--ptb_dir", type=str, default=str(ROOT / "data" / "realworld" / "ptb_sp_tokens"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "realworld" / "shiftmix_wt2_ptb"))
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--wt_ratio", type=float, default=0.5, help="Fraction of each block from wikitext (0-1).")
    parser.add_argument(
        "--write_labels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write WT/PTB segment-id labels for diagnostics only (not TD supervision targets).",
    )
    args = parser.parse_args()

    wt_dir = Path(args.wikitext_dir)
    ptb_dir = Path(args.ptb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": ("train.bin", "train.bin", out_dir / "train.bin", out_dir / "train_labels.npy"),
        "validation": ("val.bin", "val.bin", out_dir / "val.bin", out_dir / "val_labels.npy"),
        "test": ("test.bin", "test.bin", out_dir / "test.bin", out_dir / "test_labels.npy"),
    }

    counts = {}
    for split, (wt_name, ptb_name, out_path, label_path) in split_map.items():
        wt_path = wt_dir / wt_name
        ptb_path = ptb_dir / ptb_name
        if not wt_path.exists():
            raise FileNotFoundError(f"Missing {wt_path}")
        if not ptb_path.exists():
            raise FileNotFoundError(f"Missing {ptb_path}")
        counts[split] = _mix_split(
            wt_path,
            ptb_path,
            out_path,
            args.block_size,
            args.wt_ratio,
            label_out_path=label_path if args.write_labels else None,
        )

    meta = {
        "dataset": "shiftmix_wt2_ptb",
        "wikitext_dir": str(wt_dir),
        "ptb_dir": str(ptb_dir),
        "out_dir": str(out_dir),
        "block_size": args.block_size,
        "wt_ratio": args.wt_ratio,
        "counts": counts,
        "labels_path": {
            "train": str(out_dir / "train_labels.npy"),
            "validation": str(out_dir / "val_labels.npy"),
            "test": str(out_dir / "test_labels.npy"),
        } if args.write_labels else None,
    }

    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
