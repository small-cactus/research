import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.midi_tokenizer import MidiTokenizerConfig, build_vocab, tokenize_midi_file


def _iter_maestro_rows(csv_path: Path):
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row


def _tokenize_one(midi_path: str, cfg: MidiTokenizerConfig):
    try:
        tokens = tokenize_midi_file(midi_path, cfg)
        return tokens, None
    except Exception as exc:
        return None, str(exc)


def _write_tokens(out_path: Path, tokens):
    arr = np.asarray(tokens, dtype=np.uint16)
    with out_path.open("ab") as f:
        arr.tofile(f)
    return len(arr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--maestro_dir", type=str, default=str(ROOT / "data" / "realworld" / "maestro-v3.0.0-midi"))
    parser.add_argument("--metadata_csv", type=str, default=str(ROOT / "data" / "realworld" / "maestro-v3.0.0.csv"))
    parser.add_argument("--out_dir", type=str, default=str(ROOT / "data" / "realworld" / "maestro_tokens"))
    parser.add_argument("--time_step", type=float, default=0.01)
    parser.add_argument("--max_time_shift", type=float, default=1.0)
    parser.add_argument("--velocity_bins", type=int, default=32)
    parser.add_argument("--vocab_size", type=int, default=4096)
    parser.add_argument("--max_seq_len", type=int, default=128, help="Max tokens per sequence chunk (includes EOS).")
    parser.add_argument("--workers", type=int, default=0, help="Number of worker processes (0 = cpu_count).")
    parser.add_argument("--limit", type=int, default=0, help="Max files per split (0 = no limit)")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    try:
        import pretty_midi  # noqa: F401
    except Exception:
        print("pretty_midi is required. Install with: pip install pretty_midi")
        raise SystemExit(1)

    maestro_dir = Path(args.maestro_dir)
    csv_path = Path(args.metadata_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = MidiTokenizerConfig(
        time_step=args.time_step,
        max_time_shift=args.max_time_shift,
        velocity_bins=args.velocity_bins,
        vocab_size=args.vocab_size,
    )
    vocab = build_vocab(cfg)

    split_paths = {
        "train": out_dir / "train.bin",
        "validation": out_dir / "val.bin",
        "test": out_dir / "test.bin",
    }

    # Truncate existing files to avoid accidental append
    if not args.dry_run:
        for path in split_paths.values():
            if path.exists():
                path.unlink()

    counts = {k: 0 for k in split_paths}
    files_seen = {k: 0 for k in split_paths}
    chunks_written = {k: 0 for k in split_paths}

    tasks = []
    for row in _iter_maestro_rows(csv_path):
        split = row.get("split", "").strip()
        rel_path = row.get("midi_filename", "").strip()
        if split not in split_paths:
            continue
        if not rel_path:
            continue
        if args.limit and files_seen[split] >= args.limit:
            continue

        midi_path = maestro_dir / rel_path
        if not midi_path.exists():
            print(f"[WARN] Missing MIDI file: {midi_path}")
            continue

        tasks.append((split, str(midi_path)))
        files_seen[split] += 1

        if files_seen[split] % 50 == 0:
            print(f"[{split}] files={files_seen[split]} tokens={counts[split]}")

    if args.dry_run:
        print("Dry run complete.")
        return

    workers = args.workers if args.workers and args.workers > 0 else (os.cpu_count() or 1)
    if workers < 1:
        workers = 1

    def _write_chunked(split, tokens):
        if args.max_seq_len and args.max_seq_len > 0:
            eos = vocab.eos_token
            content = tokens[:-1] if tokens and tokens[-1] == eos else list(tokens)
            content_len = max(1, args.max_seq_len - 1)
            for start in range(0, len(content), content_len):
                chunk = content[start:start + content_len]
                chunk.append(eos)
                counts[split] += _write_tokens(split_paths[split], chunk)
                chunks_written[split] += 1
        else:
            counts[split] += _write_tokens(split_paths[split], tokens)
            chunks_written[split] += 1

    if workers == 1:
        for split, midi_path in tasks:
            tokens, err = _tokenize_one(midi_path, cfg)
            if err:
                print(f"[WARN] Failed to tokenize {midi_path}: {err}")
                continue
            _write_chunked(split, tokens)
    else:
        print(f"Using {workers} worker processes for MIDI tokenization.")
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_map = {executor.submit(_tokenize_one, midi_path, cfg): (split, midi_path) for split, midi_path in tasks}
            for fut in as_completed(future_map):
                split, midi_path = future_map[fut]
                tokens, err = fut.result()
                if err:
                    print(f"[WARN] Failed to tokenize {midi_path}: {err}")
                    continue
                _write_chunked(split, tokens)

    meta = {
        "dataset": "maestro-v3.0.0",
        "maestro_dir": str(maestro_dir),
        "metadata_csv": str(csv_path),
        "splits": {k: str(v) for k, v in split_paths.items()},
        "counts": counts,
        "files_seen": files_seen,
        "chunks_written": chunks_written,
        "time_step": cfg.time_step,
        "max_time_shift": cfg.max_time_shift,
        "velocity_bins": cfg.velocity_bins,
        "vocab_size": cfg.vocab_size,
        "max_seq_len": args.max_seq_len,
        "note_on_base": vocab.note_on_base,
        "note_off_base": vocab.note_off_base,
        "velocity_base": vocab.velocity_base,
        "time_shift_base": vocab.time_shift_base,
        "max_time_shift_steps": vocab.max_time_shift_steps,
        "eos_token": vocab.eos_token,
    }

    if not args.dry_run:
        with (out_dir / "dataset_meta.json").open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print("Done.")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
