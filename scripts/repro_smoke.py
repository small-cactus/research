from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "repro_smoke"


def _run(command: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    return completed.stdout


def _parse_eval_json(stdout: str) -> dict[str, object]:
    if "JSON_START" not in stdout or "JSON_END" not in stdout:
        raise RuntimeError("evaluate.py did not emit a JSON payload.")
    payload = stdout.split("JSON_START", 1)[1].split("JSON_END", 1)[0].strip()
    return json.loads(payload)


def _sanitize_json(value: object) -> object:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _sanitize_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--vocab_size", type=int, default=256)
    parser.add_argument("--train_tokens", type=int, default=8192)
    parser.add_argument("--val_tokens", type=int, default=2048)
    parser.add_argument("--max_iters", type=int, default=6)
    parser.add_argument("--eval_interval", type=int, default=3)
    parser.add_argument("--eval_iters", type=int, default=2)
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    data_dir = output_dir / "data"
    checkpoint_dir = output_dir / "checkpoints"
    summary_path = output_dir / "summary.json"

    data_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    python = sys.executable
    common_model_args = [
        "--data_dir",
        str(data_dir),
        "--checkpoint_dir",
        str(checkpoint_dir),
        "--seed",
        str(args.seed),
        "--vocab_size",
        str(args.vocab_size),
        "--block_size",
        str(args.block_size),
        "--batch_size",
        str(args.batch_size),
        "--d_model",
        str(args.d_model),
        "--n_layers",
        str(args.n_layers),
        "--n_heads",
        str(args.n_heads),
    ]

    _run(
        [
            python,
            "scripts/generate_data.py",
            "--out_dir",
            str(data_dir),
            "--train_tokens",
            str(args.train_tokens),
            "--val_tokens",
            str(args.val_tokens),
            "--vocab_size",
            str(args.vocab_size),
            "--complexity",
            "easy",
            "--seed",
            str(args.seed),
        ],
        ROOT,
    )
    _run(
        [
            python,
            "scripts/generate_data.py",
            "--out_dir",
            str(data_dir),
            "--val_tokens",
            str(args.val_tokens),
            "--vocab_size",
            str(args.vocab_size),
            "--complexity",
            "easy",
            "--shift",
            "shifted",
            "--seed",
            str(args.seed + 1),
        ],
        ROOT,
    )

    results: dict[str, dict[str, object]] = {}
    for model_type in ("standard", "precision"):
        _run(
            [
                python,
                "scripts/train.py",
                "--model_type",
                model_type,
                "--max_iters",
                str(args.max_iters),
                "--eval_interval",
                str(args.eval_interval),
                "--eval_iters",
                str(args.eval_iters),
                "--skip_initial_eval",
                *common_model_args,
            ],
            ROOT,
        )

        val_stdout = _run(
            [
                python,
                "scripts/evaluate.py",
                "--model_type",
                model_type,
                "--dataset",
                "val",
                "--data_dir",
                str(data_dir),
                "--checkpoint_dir",
                str(checkpoint_dir),
                "--vocab_size",
                str(args.vocab_size),
                "--block_size",
                str(args.block_size),
                "--d_model",
                str(args.d_model),
                "--n_layers",
                str(args.n_layers),
                "--n_heads",
                str(args.n_heads),
                "--fast_eval",
                "--max_steps",
                "8",
            ],
            ROOT,
        )
        shifted_stdout = _run(
            [
                python,
                "scripts/evaluate.py",
                "--model_type",
                model_type,
                "--dataset",
                "test_shifted",
                "--data_dir",
                str(data_dir),
                "--checkpoint_dir",
                str(checkpoint_dir),
                "--vocab_size",
                str(args.vocab_size),
                "--block_size",
                str(args.block_size),
                "--d_model",
                str(args.d_model),
                "--n_layers",
                str(args.n_layers),
                "--n_heads",
                str(args.n_heads),
                "--fast_eval",
                "--max_steps",
                "8",
            ],
            ROOT,
        )

        results[model_type] = _sanitize_json(
            {
                "val": _parse_eval_json(val_stdout),
                "test_shifted": _parse_eval_json(shifted_stdout),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(
            _sanitize_json(
                {
                    "seed": args.seed,
                    "vocab_size": args.vocab_size,
                    "train_tokens": args.train_tokens,
                    "val_tokens": args.val_tokens,
                    "max_iters": args.max_iters,
                    "results": results,
                }
            ),
            handle,
            indent=2,
            allow_nan=False,
        )

    print(f"\nSmoke run summary written to {summary_path}")


if __name__ == "__main__":
    main()
