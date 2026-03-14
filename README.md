# Predictive-Processing Transformer Research

Deterministic language-model experiments comparing a standard causal Transformer against predictive-processing variants on synthetic distribution shifts, ARC-style sequences, and optional tokenized real-world corpora.

## Quick Start

1. Create a virtual environment.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install the verified base dependencies.

   ```bash
   pip install -r requirements.txt
   ```

3. Run the end-to-end smoke workflow.

   ```bash
   python scripts/repro_smoke.py
   ```

4. Inspect the generated summary.

   ```bash
   cat outputs/repro_smoke/summary.json
   ```

Optional:

- Install `requirements-optional.txt` when you need MAESTRO MIDI tokenization.
- Run `python -m unittest discover -s tests` to verify deterministic dataset generation locally.

## What This Repository Contains

| Path | Purpose |
| --- | --- |
| `src/models/` | Transformer baselines and predictive-processing model variants |
| `src/data/` | Synthetic dataset generators and optional MIDI tokenization support |
| `src/utils/` | Shared path and checkpoint helpers |
| `scripts/train.py` | Main training entrypoint |
| `scripts/evaluate.py` | Structured evaluation entrypoint with JSON output |
| `scripts/repro_smoke.py` | Verified deterministic smoke workflow |
| `scripts/arc2/` | ARC-specific diagnostics and analysis |
| `scripts/analysis/` | Offline metrics, plotting, and experiment inspection tools |
| `configs/` | Dataset aliases and baseline manifest helpers for advanced evaluation flows |
| `docs/` | Architecture, dataset, and reproducibility notes |

## Project Overview

This repository explores whether predictive-processing control signals improve next-token modeling under distribution shift. The baseline condition is a standard autoregressive Transformer. The main experimental condition adds internal surprise and control-state updates that can be inspected during evaluation.

The reproducible public path is intentionally small:

- generate a deterministic synthetic corpus
- train the `standard` and `precision` models on the same token stream
- evaluate both checkpoints on in-distribution and shifted validation splits
- save a machine-readable summary with loss, perplexity, timing, and checkpoint hashes

That workflow lives in `[scripts/repro_smoke.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/scripts/repro_smoke.py)` and is the path used by the local verification step and CI.

## How The System Works

### Model layer

`[src/models/standard_transformer.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/models/standard_transformer.py)` defines the baseline causal language model.

`[src/models/precision_transformer_internal.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/models/precision_transformer_internal.py)` defines the default predictive-processing model used by the public synthetic workflow. Additional variants in `src/models/` extend that core with semantic, token-gating, hybrid-control, and ARC-oriented behavior.

### Data layer

`[src/data/generate_data.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/data/generate_data.py)` produces deterministic synthetic token streams for:

- normal training and validation
- shifted OOD evaluation
- noise-only streams
- recursive bracket structure
- associative recall tasks
- ARC-style serialized tasks

`[src/data/generate_data_exp.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/data/generate_data_exp.py)` builds labeled changepoint, corruption-mask, and stationary evaluation sets for secondary analysis.

### Training and evaluation

`[scripts/train.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/scripts/train.py)` trains a selected model and saves `{model_type}_best.pt` into the chosen checkpoint directory.

`[scripts/evaluate.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/scripts/evaluate.py)` loads a checkpoint, runs an evaluation split, and prints a JSON block with core metrics. The smoke runner parses that JSON directly instead of scraping logs.

### Outputs

Generated artifacts are written under `outputs/` by default:

- `outputs/checkpoints/` for weights
- `outputs/logs/` for experiment logs
- `outputs/metrics/` for per-token metrics
- `outputs/plots/` for generated figures
- `outputs/reports/` for CSV and text summaries

The smoke path uses `outputs/repro_smoke/` so repeated verification runs stay isolated.

## Reproduce A Manual Run

```bash
python scripts/generate_data.py --out_dir outputs/manual_run/data --train_tokens 8192 --val_tokens 2048 --vocab_size 256 --complexity easy --seed 2026
python scripts/generate_data.py --out_dir outputs/manual_run/data --val_tokens 2048 --vocab_size 256 --complexity easy --shift shifted --seed 2027
python scripts/train.py --model_type standard --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --seed 2026 --vocab_size 256 --block_size 64 --batch_size 4 --d_model 64 --n_layers 2 --n_heads 4 --max_iters 6 --eval_interval 3 --eval_iters 2 --skip_initial_eval
python scripts/train.py --model_type precision --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --seed 2026 --vocab_size 256 --block_size 64 --batch_size 4 --d_model 64 --n_layers 2 --n_heads 4 --max_iters 6 --eval_interval 3 --eval_iters 2 --skip_initial_eval
python scripts/evaluate.py --model_type standard --dataset val --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --vocab_size 256 --block_size 64 --d_model 64 --n_layers 2 --n_heads 4 --fast_eval --max_steps 8
python scripts/evaluate.py --model_type precision --dataset test_shifted --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --vocab_size 256 --block_size 64 --d_model 64 --n_layers 2 --n_heads 4 --fast_eval --max_steps 8
```

## Additional Documentation

- `[docs/architecture.md](/Users/anthonyh/Documents/github-cleanup/work/research-run/docs/architecture.md)`
- `[docs/datasets.md](/Users/anthonyh/Documents/github-cleanup/work/research-run/docs/datasets.md)`
- `[docs/reproducibility.md](/Users/anthonyh/Documents/github-cleanup/work/research-run/docs/reproducibility.md)`
