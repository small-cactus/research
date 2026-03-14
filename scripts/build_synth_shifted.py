import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load_memmap(path: Path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def _build_shifted(
    normal_data,
    shifted_data,
    out_path: Path,
    labels_path: Path,
    block_size: int,
    min_prefix: int,
    max_prefix: int,
    seed: int,
    target_tokens: int,
):
    rng = np.random.default_rng(seed)
    num_blocks = target_tokens // block_size
    total_tokens = num_blocks * block_size
    if total_tokens == 0:
        raise ValueError("target_tokens too small for block_size")

    if out_path.exists():
        out_path.unlink()
    if labels_path.exists():
        labels_path.unlink()

    tokens_mmap = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total_tokens,))
    labels_mmap = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.uint8, shape=(total_tokens,))

    normal_len = len(normal_data)
    shifted_len = len(shifted_data)

    for b in range(num_blocks):
        prefix_len = int(rng.integers(min_prefix, max_prefix + 1))
        suffix_len = block_size - prefix_len

        n_start = int(rng.integers(0, max(1, normal_len - prefix_len - 1)))
        s_start = int(rng.integers(0, max(1, shifted_len - suffix_len - 1)))

        base = b * block_size
        tokens_mmap[base : base + prefix_len] = normal_data[n_start : n_start + prefix_len]
        tokens_mmap[base + prefix_len : base + block_size] = shifted_data[s_start : s_start + suffix_len]

        labels_mmap[base : base + prefix_len] = 0
        labels_mmap[base + prefix_len : base + block_size] = 1

    tokens_mmap.flush()
    labels_mmap.flush()
    return total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default=str(ROOT / "data"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "synthetic_shifted_tokens"))
    parser.add_argument("--block_size", type=int, default=128)
    parser.add_argument("--min_prefix", type=int, default=32)
    parser.add_argument("--max_prefix", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    normal_val_path = base_dir / "val.bin"
    shifted_test_path = base_dir / "test_shifted.bin"
    if not normal_val_path.exists() or not shifted_test_path.exists():
        raise FileNotFoundError("Missing val.bin or test_shifted.bin in base_dir.")

    normal = _load_memmap(normal_val_path)
    shifted = _load_memmap(shifted_test_path)

    counts = {}
    counts["validation"] = _build_shifted(
        normal,
        shifted,
        out_dir / "val.bin",
        out_dir / "val_labels.npy",
        args.block_size,
        args.min_prefix,
        args.max_prefix,
        args.seed,
        len(normal),
    )
    counts["test"] = _build_shifted(
        normal,
        shifted,
        out_dir / "test.bin",
        out_dir / "test_labels.npy",
        args.block_size,
        args.min_prefix,
        args.max_prefix,
        args.seed + 1,
        len(shifted),
    )

    meta_out = {
        "dataset": "synthetic_shifted",
        "base_dir": str(base_dir),
        "splits": {
            "validation": str(out_dir / "val.bin"),
            "test": str(out_dir / "test.bin"),
        },
        "counts": counts,
        "vocab_size": None,
        "block_size": args.block_size,
        "min_prefix": args.min_prefix,
        "max_prefix": args.max_prefix,
        "labels_path": {
            "validation": str(out_dir / "val_labels.npy"),
            "test": str(out_dir / "test_labels.npy"),
        },
    }

    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    main()
