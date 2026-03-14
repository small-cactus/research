import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Column indices for labels (0-based)
LABEL_COLS = [243, 244, 245, 246, 247, 248, 249]

# Sensor columns (0-based index, name)
SENSOR_COLS = [
    (4, "HIP_accX"),
    (5, "HIP_accY"),
    (6, "HIP_accZ"),
    (7, "LUA_accX"),
    (8, "LUA_accY"),
    (9, "LUA_accZ"),
    (10, "RUA_accX"),
    (11, "RUA_accY"),
    (12, "RUA_accZ"),
    (16, "BACK_accX"),
    (17, "BACK_accY"),
    (18, "BACK_accZ"),
    (31, "LWR_accX"),
    (32, "LWR_accY"),
    (33, "LWR_accZ"),
    (34, "RH_accX"),
    (35, "RH_accY"),
    (36, "RH_accZ"),
]


def _count_lines(paths):
    total = 0
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    total += 1
    return total


def _compute_minmax(paths, sensor_cols):
    mins = [float("inf")] * len(sensor_cols)
    maxs = [float("-inf")] * len(sensor_cols)
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) <= sensor_cols[-1][0]:
                    continue
                for i, (col, _) in enumerate(sensor_cols):
                    val = parts[col]
                    if val.lower() == "nan":
                        continue
                    try:
                        num = float(val)
                    except ValueError:
                        continue
                    if num < mins[i]:
                        mins[i] = num
                    if num > maxs[i]:
                        maxs[i] = num
    # Handle sensors with no observed values
    for i in range(len(sensor_cols)):
        if mins[i] == float("inf"):
            mins[i] = 0.0
        if maxs[i] == float("-inf"):
            maxs[i] = 1.0
        if maxs[i] - mins[i] < 1e-6:
            maxs[i] = mins[i] + 1.0
    return mins, maxs


def _quantize(val, vmin, vmax, bins):
    if val is None:
        return 0
    if vmax <= vmin:
        return 0
    x = (val - vmin) / (vmax - vmin)
    if x < 0.0:
        x = 0.0
    if x > 1.0:
        x = 1.0
    return int(x * (bins - 1) + 1e-6)


def _tokenize_split(paths, sensor_cols, mins, maxs, bins, out_path, labels_path):
    rows = _count_lines(paths)
    tokens_per_step = len(sensor_cols)
    total_tokens = rows * tokens_per_step

    if out_path.exists():
        out_path.unlink()
    if labels_path.exists():
        labels_path.unlink()

    tokens_mmap = np.memmap(out_path, dtype=np.uint16, mode="w+", shape=(total_tokens,))
    labels_mmap = np.lib.format.open_memmap(labels_path, mode="w+", dtype=np.uint8, shape=(total_tokens,))

    idx = 0
    prev_labels = None
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) <= LABEL_COLS[-1]:
                    continue

                curr_labels = []
                for col in LABEL_COLS:
                    val = parts[col]
                    if val.lower() == "nan":
                        curr_labels.append(0)
                    else:
                        try:
                            curr_labels.append(int(float(val)))
                        except ValueError:
                            curr_labels.append(0)
                changed = False
                if prev_labels is not None:
                    for a, b in zip(curr_labels, prev_labels):
                        if a != b:
                            changed = True
                            break
                flag = 1 if changed else 0

                out_tokens = np.empty(tokens_per_step, dtype=np.uint16)
                out_labels = np.full(tokens_per_step, flag, dtype=np.uint8)
                for i, (col, _) in enumerate(sensor_cols):
                    val = parts[col]
                    if val.lower() == "nan":
                        q = 0
                    else:
                        try:
                            num = float(val)
                        except ValueError:
                            num = None
                        q = _quantize(num, mins[i], maxs[i], bins)
                    out_tokens[i] = i * bins + q

                tokens_mmap[idx:idx + tokens_per_step] = out_tokens
                labels_mmap[idx:idx + tokens_per_step] = out_labels
                idx += tokens_per_step
                prev_labels = curr_labels

    tokens_mmap.flush()
    labels_mmap.flush()
    return total_tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "realworld" / "opportunity" / "OpportunityUCIDataset" / "dataset"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "realworld" / "opportunity_tokens"))
    parser.add_argument("--bins", type=int, default=16)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_files = [f"S{s}-ADL{i}.dat" for s in (1, 2, 3) for i in range(1, 6)]
    val_files = [f"S4-ADL{i}.dat" for i in range(1, 6)]
    test_files = [f"S{s}-Drill.dat" for s in (1, 2, 3, 4)]

    train_paths = [data_dir / name for name in train_files]
    val_paths = [data_dir / name for name in val_files]
    test_paths = [data_dir / name for name in test_files]

    for p in train_paths + val_paths + test_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing file: {p}")

    mins, maxs = _compute_minmax(train_paths, SENSOR_COLS)
    bins = int(args.bins)
    vocab_size = len(SENSOR_COLS) * bins

    counts = {}
    counts["train"] = _tokenize_split(
        train_paths,
        SENSOR_COLS,
        mins,
        maxs,
        bins,
        out_dir / "train.bin",
        out_dir / "train_labels.npy",
    )
    counts["validation"] = _tokenize_split(
        val_paths,
        SENSOR_COLS,
        mins,
        maxs,
        bins,
        out_dir / "val.bin",
        out_dir / "val_labels.npy",
    )
    counts["test"] = _tokenize_split(
        test_paths,
        SENSOR_COLS,
        mins,
        maxs,
        bins,
        out_dir / "test.bin",
        out_dir / "test_labels.npy",
    )

    meta = {
        "dataset": "opportunity",
        "data_dir": str(data_dir),
        "splits": {
            "train": str(out_dir / "train.bin"),
            "validation": str(out_dir / "val.bin"),
            "test": str(out_dir / "test.bin"),
        },
        "counts": counts,
        "vocab_size": vocab_size,
        "bins": bins,
        "sensor_columns": [{"index": c, "name": name} for c, name in SENSOR_COLS],
        "label_columns": LABEL_COLS,
        "min": mins,
        "max": maxs,
        "labels_path": {
            "train": str(out_dir / "train_labels.npy"),
            "validation": str(out_dir / "val_labels.npy"),
            "test": str(out_dir / "test_labels.npy"),
        },
    }

    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
