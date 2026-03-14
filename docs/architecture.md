# Architecture

This repository is organized around one core comparison: a standard causal Transformer baseline versus several predictive-processing variants that expose internal control signals during training and evaluation.

## Training Loop

`[scripts/train.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/scripts/train.py)` is the central training entrypoint.

It is responsible for:

- loading a memmapped token dataset from `data/` or a caller-provided directory
- instantiating the selected model family
- running the optimizer and checkpoint loop
- saving the best checkpoint to `outputs/checkpoints/` or a caller-provided checkpoint directory

The core smoke path in this repo uses:

- `standard` from `[src/models/standard_transformer.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/models/standard_transformer.py)`
- `precision` from `[src/models/precision_transformer_internal.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/models/precision_transformer_internal.py)`

## Model Families

| Model | File | Purpose |
| --- | --- | --- |
| Standard Transformer | `src/models/standard_transformer.py` | Baseline causal language model used as the control condition |
| Standard Transformer Plus | `src/models/standard_transformer_plus.py` | Extended baseline with extra architectural options |
| Precision Transformer | `src/models/precision_transformer_internal.py` | Main predictive-processing language model used by the reproducible synthetic workflow |
| Precision Semantic | `src/models/precision_transformer_semantic.py` | Precision model with semantic-control extensions |
| Precision Token Gate | `src/models/precision_transformer_token_gate.py` | Adds token-level gating to the predictive-processing core |
| Precision Hybrid Variants | `src/models/precision_transformer_hybrid_gate*.py` | Hybrid control variants that combine internal and token-level signals |
| Full Precision ARC Model | `src/models/precision_transformer.py` | Larger ARC-oriented implementation used by the ARC diagnostics |

## Data Layer

`[src/data/generate_data.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/data/generate_data.py)` generates the synthetic corpora used by the baseline workflow.

It supports:

- normal synthetic training and validation streams
- shifted out-of-distribution sequences
- noise-only streams
- recursive bracket sequences
- associative key-value recall streams
- ARC-style serialized grid tasks

`[src/data/generate_data_exp.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/data/generate_data_exp.py)` builds changepoint, noise-mask, and stationary evaluation sets for robustness analysis.

`[src/data/midi_tokenizer.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/data/midi_tokenizer.py)` provides the tokenization layer used by the optional MAESTRO tooling.

## Evaluation And Diagnostics

`[scripts/evaluate.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/scripts/evaluate.py)` loads a checkpoint, evaluates it on a dataset split, and emits a structured JSON payload containing loss, perplexity, timing, and control-signal summaries.

`[scripts/repro_smoke.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/scripts/repro_smoke.py)` is the verified end-to-end smoke runner. It generates a small deterministic dataset, trains the standard and precision models, evaluates both, and writes a strict JSON summary to `outputs/repro_smoke/summary.json`.

The remaining scripts are grouped by intent:

- `scripts/arc2/` for ARC-style diagnostics and deeper task analysis
- `scripts/analysis/` for offline metrics, plotting, and diagnostic post-processing
- `scripts/tokenize_*.py` and `scripts/build_*.py` for dataset preparation on non-synthetic corpora

## Paths And Artifacts

`[src/utils/paths.py](/Users/anthonyh/Documents/github-cleanup/work/research-run/src/utils/paths.py)` defines the default project directories:

- `data/` for datasets and tokenized corpora
- `outputs/checkpoints/` for saved model weights
- `outputs/logs/` for experiment logs
- `outputs/metrics/` for per-token metrics
- `outputs/plots/` for generated figures
- `outputs/reports/` for CSV and text summaries

For repeatable runs, the smoke workflow writes into its own isolated subtree under `outputs/repro_smoke/` so it does not collide with larger experiments.
