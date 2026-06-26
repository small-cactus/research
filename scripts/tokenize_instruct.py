import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]


def _write_tokens(out_path: Path, tokens):
    arr = np.asarray(tokens, dtype=np.uint16)
    with out_path.open("ab") as f:
        arr.tofile(f)
    return int(arr.size)


def _encode_texts(sp, texts, out_path: Path, eos_id: int):
    if out_path.exists():
        out_path.unlink()
    total = 0
    buf = []
    for text in texts:
        ids = sp.encode(text, out_type=int)
        if eos_id >= 0:
            ids.append(eos_id)
        buf.extend(ids)
        if len(buf) >= 100000:
            total += _write_tokens(out_path, buf)
            buf = []
    if buf:
        total += _write_tokens(out_path, buf)
    return total


def _pick_text_column(df, requested):
    if requested in df.columns:
        return requested
    for cand in ("text", "output", "instruction"):
        if cand in df.columns:
            return cand
    raise KeyError(
        f"Could not find text column '{requested}'. Available columns: {list(df.columns)}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet_path",
        type=str,
        default=str(ROOT / "data" / "Instruct" / "52k.parquet"),
    )
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "Instruct"))
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--train_ratio", type=float, default=0.98)
    parser.add_argument("--val_ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--spm_model", type=str, default=None, help="Optional existing .model to reuse.")
    parser.add_argument("--spm_prefix", type=str, default="spm_instruct")
    parser.add_argument("--character_coverage", type=float, default=1.0)
    args = parser.parse_args()

    if not (0.0 < args.train_ratio < 1.0):
        raise ValueError("--train_ratio must be in (0, 1).")
    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("--val_ratio must be in (0, 1).")
    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("--train_ratio + --val_ratio must be < 1.")

    parquet_path = Path(args.parquet_path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing parquet file: {parquet_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(parquet_path)
    text_column = _pick_text_column(df, args.text_column)
    texts = [t for t in df[text_column].fillna("").astype(str).str.strip().tolist() if t]
    if len(texts) < 3:
        raise RuntimeError("Need at least 3 non-empty rows to create train/val/test splits.")

    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(texts))
    rng.shuffle(idx)
    shuffled = [texts[int(i)] for i in idx]

    n = len(shuffled)
    n_train = max(1, int(n * args.train_ratio))
    n_val = max(1, int(n * args.val_ratio))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    n_test = n - n_train - n_val
    if n_test <= 0:
        raise RuntimeError("Split produced empty test set; adjust split ratios.")

    train_texts = shuffled[:n_train]
    val_texts = shuffled[n_train:n_train + n_val]
    test_texts = shuffled[n_train + n_val:]

    spm_model_path = None
    spm_vocab_path = None

    if args.spm_model:
        spm_model_path = Path(args.spm_model)
        if not spm_model_path.exists():
            raise FileNotFoundError(f"Missing --spm_model file: {spm_model_path}")
        sibling_vocab = spm_model_path.with_suffix(".vocab")
        if sibling_vocab.exists():
            spm_vocab_path = sibling_vocab
    else:
        corpus_path = out_dir / "_spm_instruct_train.txt"
        with corpus_path.open("w", encoding="utf-8") as f:
            for line in train_texts:
                f.write(line.replace("\n", " ").strip() + "\n")

        model_prefix = out_dir / args.spm_prefix
        spm.SentencePieceTrainer.train(
            input=str(corpus_path),
            model_prefix=str(model_prefix),
            vocab_size=args.vocab_size,
            model_type="bpe",
            character_coverage=args.character_coverage,
            unk_id=0,
            eos_id=1,
            bos_id=-1,
            pad_id=-1,
        )
        spm_model_path = Path(str(model_prefix) + ".model")
        spm_vocab_path = Path(str(model_prefix) + ".vocab")
        if corpus_path.exists():
            corpus_path.unlink()

    sp = spm.SentencePieceProcessor(model_file=str(spm_model_path))
    eos_id = int(sp.eos_id())
    vocab_size = int(sp.get_piece_size())
    if vocab_size > 65536:
        raise ValueError(f"vocab_size={vocab_size} exceeds uint16 token capacity.")

    counts = {
        "train": _encode_texts(sp, train_texts, out_dir / "train.bin", eos_id),
        "validation": _encode_texts(sp, val_texts, out_dir / "val.bin", eos_id),
        "test": _encode_texts(sp, test_texts, out_dir / "test.bin", eos_id),
    }
    text_series = df[text_column].fillna("").astype(str)
    has_input_header_count = int(text_series.str.contains("### Input:", regex=False).sum())

    meta = {
        "dataset": "instruct_spm_bpe",
        "prompt_template": "alpaca",
        "preamble": "Below is an instruction that describes a task. Write a response that appropriately completes the request.",
        "instruction_tag": "### Instruction:",
        "input_tag": "### Input:",
        "response_tag": "### Response:",
        "source_parquet": str(parquet_path),
        "text_column": text_column,
        "rows": n,
        "rows_with_input_section": has_input_header_count,
        "splits": {
            "train_rows": len(train_texts),
            "validation_rows": len(val_texts),
            "test_rows": len(test_texts),
        },
        "token_counts": counts,
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "spm_model": str(spm_model_path),
        "spm_vocab": str(spm_vocab_path) if spm_vocab_path is not None else "",
        "files": {
            "train": str(out_dir / "train.bin"),
            "validation": str(out_dir / "val.bin"),
            "test": str(out_dir / "test.bin"),
        },
        "seed": args.seed,
    }

    meta_path = out_dir / "dataset_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
