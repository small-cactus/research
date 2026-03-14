import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _iter_tokens(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            for tok in line.strip().split():
                if tok:
                    yield tok


def _write_tokens(out_path: Path, tokens):
    arr = np.asarray(tokens, dtype=np.uint16)
    with out_path.open("ab") as f:
        arr.tofile(f)
    return len(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptb_dir", type=str, default=str(ROOT / "data" / "realworld" / "ptb"))
    parser.add_argument("--vocab_path", type=str, default=str(ROOT / "data" / "realworld" / "wikitext2_tokens" / "vocab.json"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "realworld" / "ptb_shift_tokens"))
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--unk_token", type=str, default="<unk>")
    args = parser.parse_args()

    ptb_dir = Path(args.ptb_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = Path(args.vocab_path)
    if not vocab_path.exists():
        raise FileNotFoundError(f"Missing vocab file: {vocab_path}")

    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = json.load(f)

    if args.unk_token not in vocab:
        raise ValueError(f"UNK token '{args.unk_token}' missing from vocab.")
    unk_id = vocab[args.unk_token]

    split_map = {
        "train": ptb_dir / "ptb.train.txt",
        "validation": ptb_dir / "ptb.valid.txt",
        "test": ptb_dir / "ptb.test.txt",
    }

    counts = {}
    for split, path in split_map.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing PTB split: {path}")
        out_path = out_dir / ("train.bin" if split == "train" else "val.bin" if split == "validation" else "test.bin")
        if out_path.exists():
            out_path.unlink()
        total = 0
        buf = []
        for tok in _iter_tokens(path):
            idx = vocab.get(tok, unk_id)
            if idx >= args.vocab_size:
                idx = unk_id
            buf.append(idx)
            if len(buf) >= 100000:
                total += _write_tokens(out_path, buf)
                buf = []
        if buf:
            total += _write_tokens(out_path, buf)
        counts[split] = total

    meta = {
        "dataset": "ptb_shift",
        "ptb_dir": str(ptb_dir),
        "splits": {
            "train": str(out_dir / "train.bin"),
            "validation": str(out_dir / "val.bin"),
            "test": str(out_dir / "test.bin"),
        },
        "counts": counts,
        "vocab_path": str(vocab_path),
        "vocab_size": args.vocab_size,
        "unk_token": args.unk_token,
    }

    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

