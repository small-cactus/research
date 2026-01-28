import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]


def _iter_lines(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            yield line.rstrip("\n")


def _write_tokens(out_path: Path, tokens):
    arr = np.asarray(tokens, dtype=np.uint16)
    with out_path.open("ab") as f:
        arr.tofile(f)
    return len(arr)


def _encode_file(sp, path: Path, out_path: Path, eos_id: int):
    if out_path.exists():
        out_path.unlink()
    total = 0
    buf = []
    for line in _iter_lines(path):
        ids = sp.encode(line, out_type=int)
        if eos_id >= 0:
            ids.append(eos_id)
        buf.extend(ids)
        if len(buf) >= 100000:
            total += _write_tokens(out_path, buf)
            buf = []
    if buf:
        total += _write_tokens(out_path, buf)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wikitext_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext-2" / "wikitext-2"))
    parser.add_argument("--ptb_dir", type=str, default=str(ROOT / "data" / "realworld" / "ptb"))
    parser.add_argument("--model_dir", type=str, default=str(ROOT / "data" / "realworld" / "spm_wt2_ptb"))
    parser.add_argument("--wt_out_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext2_sp_tokens"))
    parser.add_argument("--ptb_out_dir", type=str, default=str(ROOT / "data" / "realworld" / "ptb_sp_tokens"))
    parser.add_argument("--vocab_size", type=int, default=4096)
    args = parser.parse_args()

    wikitext_dir = Path(args.wikitext_dir)
    ptb_dir = Path(args.ptb_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    wt_out_dir = Path(args.wt_out_dir)
    ptb_out_dir = Path(args.ptb_out_dir)
    wt_out_dir.mkdir(parents=True, exist_ok=True)
    ptb_out_dir.mkdir(parents=True, exist_ok=True)

    wt_train = wikitext_dir / "wiki.train.tokens"
    ptb_train = ptb_dir / "ptb.train.txt"
    if not wt_train.exists():
        raise FileNotFoundError(f"Missing {wt_train}")
    if not ptb_train.exists():
        raise FileNotFoundError(f"Missing {ptb_train}")

    input_path = model_dir / "train.txt"
    with input_path.open("w", encoding="utf-8") as f:
        for line in _iter_lines(wt_train):
            f.write(line + "\n")
        for line in _iter_lines(ptb_train):
            f.write(line + "\n")

    model_prefix = str(model_dir / "spm_wt2_ptb")
    spm.SentencePieceTrainer.train(
        input=str(input_path),
        model_prefix=model_prefix,
        vocab_size=args.vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        unk_id=0,
        eos_id=1,
        bos_id=-1,
        pad_id=-1,
    )

    sp = spm.SentencePieceProcessor(model_file=model_prefix + ".model")
    eos_id = sp.eos_id()

    wt_counts = {
        "train": _encode_file(sp, wt_train, wt_out_dir / "train.bin", eos_id),
        "validation": _encode_file(sp, wikitext_dir / "wiki.valid.tokens", wt_out_dir / "val.bin", eos_id),
        "test": _encode_file(sp, wikitext_dir / "wiki.test.tokens", wt_out_dir / "test.bin", eos_id),
    }

    ptb_counts = {
        "train": _encode_file(sp, ptb_dir / "ptb.train.txt", ptb_out_dir / "train.bin", eos_id),
        "validation": _encode_file(sp, ptb_dir / "ptb.valid.txt", ptb_out_dir / "val.bin", eos_id),
        "test": _encode_file(sp, ptb_dir / "ptb.test.txt", ptb_out_dir / "test.bin", eos_id),
    }

    meta = {
        "dataset": "wikitext2_ptb_spm_bpe",
        "wikitext_dir": str(wikitext_dir),
        "ptb_dir": str(ptb_dir),
        "spm_model": model_prefix + ".model",
        "spm_vocab": model_prefix + ".vocab",
        "vocab_size": args.vocab_size,
        "eos_id": eos_id,
        "wikitext_counts": wt_counts,
        "ptb_counts": ptb_counts,
        "wikitext_out": str(wt_out_dir),
        "ptb_out": str(ptb_out_dir),
    }

    with (model_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

