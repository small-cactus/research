import argparse
import json
import re
from pathlib import Path

import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]


SENT_RE = re.compile(r"[^.!?]+[.!?]?")


def _is_heading(line: str) -> bool:
    s = line.strip()
    return s.startswith("=") and s.endswith("=")


def _split_sentences(text: str):
    parts = [p.strip() for p in SENT_RE.findall(text) if p.strip()]
    return parts if parts else [text.strip()]


def _swap_clauses(sent: str) -> str:
    if "," not in sent:
        return sent
    parts = [p.strip() for p in sent.split(",", 1)]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return sent
    return f"{parts[1]}, {parts[0]}"


def _rotate_words(sent: str, n: int = 2) -> str:
    toks = sent.split()
    if len(toks) <= (2 * n):
        return sent
    n = min(n, len(toks) // 3)
    return " ".join(toks[n:] + toks[:n])


def _rewrite_line(line: str, mode: str, rng: np.random.Generator) -> str:
    if not line.strip() or _is_heading(line):
        return line
    sents = _split_sentences(line)

    if mode == "sent_reverse":
        sents = list(reversed(sents))
    elif mode == "sent_shuffle":
        idx = np.arange(len(sents))
        rng.shuffle(idx)
        sents = [sents[i] for i in idx]
    elif mode == "clause_swap":
        sents = [_swap_clauses(s) for s in sents]
    elif mode == "rotate_words":
        sents = [_rotate_words(s, n=2) for s in sents]
    elif mode == "rewrite_mix":
        out = []
        for s in sents:
            r = float(rng.random())
            if r < 0.33:
                out.append(_swap_clauses(s))
            elif r < 0.66:
                out.append(_rotate_words(s, n=2))
            else:
                out.append(s)
        sents = out
        if len(sents) > 1:
            idx = np.arange(len(sents))
            rng.shuffle(idx)
            sents = [sents[i] for i in idx]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return " ".join(sents)


def _encode_lines(sp, lines, out_bin: Path, eos_id: int):
    if out_bin.exists():
        out_bin.unlink()
    total = 0
    with out_bin.open("ab") as f:
        buf = []
        for line in lines:
            ids = sp.encode(line, out_type=int)
            if eos_id >= 0:
                ids.append(eos_id)
            buf.extend(ids)
            if len(buf) >= 200000:
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f)
                total += int(arr.size)
                buf = []
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            arr.tofile(f)
            total += int(arr.size)
    return total


def _read_lines(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--wikitext_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext-2" / "wikitext-2"))
    p.add_argument("--spm_model", type=str, default=str(ROOT / "data" / "realworld" / "spm_wt2_ptb" / "spm_wt2_ptb.model"))
    p.add_argument(
        "--mode",
        type=str,
        default="rewrite_mix",
        choices=["sent_reverse", "sent_shuffle", "clause_swap", "rotate_words", "rewrite_mix"],
    )
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "realworld" / "wikitext2_sp_ood_format"))
    p.add_argument("--write_text", action="store_true")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    wt_dir = Path(args.wikitext_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = spm.SentencePieceProcessor(model_file=args.spm_model)
    eos_id = int(sp.eos_id())

    splits = {
        "validation": ("wiki.valid.tokens", "val.bin", "val_shifted.txt"),
        "test": ("wiki.test.tokens", "test.bin", "test_shifted.txt"),
    }
    counts = {}
    for split, (in_name, out_name, txt_name) in splits.items():
        in_path = wt_dir / in_name
        lines = _read_lines(in_path)
        shifted = [_rewrite_line(ln, args.mode, rng) for ln in lines]
        if args.write_text:
            (out_dir / txt_name).write_text("\n".join(shifted), encoding="utf-8")
        counts[split] = _encode_lines(sp, shifted, out_dir / out_name, eos_id)

    meta = {
        "dataset": "wikitext2_sp_ood_format",
        "mode": args.mode,
        "seed": args.seed,
        "wikitext_dir": str(wt_dir),
        "spm_model": str(args.spm_model),
        "eos_id": eos_id,
        "counts": counts,
        "out_dir": str(out_dir),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
