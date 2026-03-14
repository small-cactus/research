import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _iter_tokens(path: Path, eos_token: str | None = None):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            for tok in line.strip().split():
                if tok:
                    yield tok
            # Preserve line boundaries for LM training.
            if eos_token is not None:
                yield eos_token


def _write_tokens(out_path: Path, tokens):
    arr = np.asarray(tokens, dtype=np.uint16)
    with out_path.open("ab") as f:
        arr.tofile(f)
    return len(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext-2" / "wikitext-2"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext2_tokens"))
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--unk_token", type=str, default="<unk>")
    parser.add_argument("--eos_token", type=str, default="<eos>")
    parser.add_argument(
        "--append_eos_per_line",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append <eos> after each input line (default: on).",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_path = data_dir / "wiki.train.tokens"
    valid_path = data_dir / "wiki.valid.tokens"
    test_path = data_dir / "wiki.test.tokens"

    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}")

    # Build vocab from train split
    counter = Counter()
    eos_for_iter = args.eos_token if args.append_eos_per_line else None
    for tok in _iter_tokens(train_path, eos_for_iter):
        counter[tok] += 1

    special = [args.unk_token, args.eos_token]
    vocab = {tok: idx for idx, tok in enumerate(special)}
    max_vocab = max(args.vocab_size - len(special), 0)
    for tok, _ in counter.most_common(max_vocab):
        if tok in vocab:
            continue
        vocab[tok] = len(vocab)

    def encode_file(path: Path, out_name: str):
        out_path = out_dir / out_name
        if out_path.exists():
            out_path.unlink()
        total = 0
        buf = []
        for tok in _iter_tokens(path, eos_for_iter):
            idx = vocab.get(tok, vocab[args.unk_token])
            buf.append(idx)
            if len(buf) >= 100000:
                total += _write_tokens(out_path, buf)
                buf = []
        if buf:
            total += _write_tokens(out_path, buf)
        return total

    counts = {
        "train": encode_file(train_path, "train.bin"),
        "validation": encode_file(valid_path, "val.bin"),
        "test": encode_file(test_path, "test.bin"),
    }

    meta = {
        "dataset": "wikitext-2-v1",
        "data_dir": str(data_dir),
        "splits": {
            "train": str(out_dir / "train.bin"),
            "validation": str(out_dir / "val.bin"),
            "test": str(out_dir / "test.bin"),
        },
        "counts": counts,
        "vocab_size": args.vocab_size,
        "unk_token": args.unk_token,
        "eos_token": args.eos_token,
        "append_eos_per_line": bool(args.append_eos_per_line),
        "vocab_path": str(out_dir / "vocab.json"),
    }

    with (out_dir / "vocab.json").open("w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)
    with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
