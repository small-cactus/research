# Research Repo (Predictive-Processing Transformers)

This repo contains a baseline Transformer, a precision (predictive-processing) Transformer, and a simplified internal-surprise variant, along with synthetic data generators, ARC2 task tools, and analysis scripts. The structure is now organized so that models live in `src/`, entrypoint scripts live in `scripts/`, datasets stay in `data/`, and all generated artifacts go to `outputs/`.

## Quick Start

1) Generate data
```
python scripts/generate_data.py --shift normal
python scripts/generate_data.py --shift shifted
python scripts/generate_data_exp.py
```

2) Train
```
python scripts/train.py --model_type standard --d_model 64
python scripts/train.py --model_type precision --d_model 64
```

3) Evaluate
```
python scripts/evaluate.py --model_type precision --dataset val --d_model 64
python scripts/evaluate.py --model_type standard --dataset test_shifted --d_model 64
```

4) Run the full experiment loop
```
python scripts/run_experiment.py --fast --dataset normal --d_model 64
```
Quick eval modes:
- `--fast`: 100 steps, evaluates `val.bin` and `test_shifted.bin` only (plus any `--extra_eval` datasets).
- `--normal`: 1500 steps with the same quick eval set **plus** a random-injected dataset (`test_random_injected.bin`). You can add more via `--extra_eval noise recursive` etc.

## Repository Layout

- `src/`
  - `models/` - model architectures
  - `data/` - dataset generation utilities
  - `utils/` - shared utilities (paths)
- `scripts/`
  - Entry points for training, evaluation, and experiments
  - `arc2/` - ARC2-specific evaluations and diagnostics
  - `analysis/` - analysis/plotting tools
- `data/` - datasets (train/val/test)
- `outputs/` - all generated artifacts (checkpoints, logs, plots, metrics, reports)

## Architectures

### Standard Transformer
- File: `src/models/standard_transformer.py`
- Vanilla causal Transformer baseline.
- Used by: `scripts/train.py`, `scripts/evaluate.py`, `scripts/run_experiment.py`

### Precision Transformer (Predictive-Processing)
- File: `src/models/precision_transformer.py`
- Adds internal control state and surprise-driven fusion (z2, c, R, P, K, M, V, E). Also contains optional advanced modules (fast weights, structural surprise, RoPE, encoder-decoder) that can be toggled in config.
- Used by: `scripts/arc2/arc2_precision_analysis.py`, ARC2 diagnostics

### Precision Transformer (Internal-Surprise Only)
- File: `src/models/precision_transformer_internal.py`
- Simplified version focusing strictly on internal surprise/error control (no fast weights, structural surprise, RoPE, encoder-decoder, or anchored gate).
- **Default for non-ARC workflows**: used by `scripts/train.py`, `scripts/evaluate.py`, `scripts/run_experiment.py`, and non-ARC analysis scripts.
  - ARC tools continue to use the full precision model in `src/models/precision_transformer.py`.

## Data Generation

- `src/data/generate_data.py`
  - Synthetic token sequences and ARC2-style tasks.
  - Used by: `scripts/generate_data.py`, `scripts/run_experiment.py`
- `src/data/generate_data_exp.py`
  - Special evaluation datasets: changepoint, noise, stationary.
  - Used by: `scripts/generate_data_exp.py`, `scripts/run_experiment.py`

## Training & Evaluation

- `scripts/train.py`
  - Trains `standard` or `precision` models.
  - Outputs: `outputs/checkpoints/{standard,precision}_best.pt`

- `scripts/evaluate.py`
  - Evaluates a trained model on datasets (including ARC2).
  - Outputs JSON to stdout for capture by `scripts/run_experiment.py` or other wrappers.

- `scripts/run_experiment.py`
  - End-to-end loop: data generation - train - evaluate - summary table.
  - `--fast` and `--normal` run a quick eval over `val.bin` and `test_shifted.bin` (plus any `--extra_eval` datasets).

## ARC2 Tooling

- `scripts/arc2/arc2_precision_analysis.py`
  - Main ARC2 analysis/benchmark script.
  - Outputs:
    - CSV summary: `outputs/reports/arc2/arc2_precision_analysis.csv`
    - Per-token metrics: `outputs/metrics/token_metrics.jsonl`
    - Debug sequences (optional): `outputs/metrics/debug_metrics.json`

- `scripts/arc2/arc2_diagnostic.py`
  - Simple ARC2 failure mode diagnostics (dimension prediction).

- `scripts/arc2/arc2_deep_diagnostic.py`
  - Deeper diagnostic with per-pass analysis using shared ARC2 generation routines.

- `scripts/arc2/arc2_enhanced_diagnostic.py`
  - Tracks correctness across passes (ever-correct vs final-correct).

- `scripts/arc2/arc2_forcing_test.py`
  - Tests dimension forcing to isolate cell prediction behavior.

## Analysis & Plots

These scripts read from `outputs/metrics/token_metrics.jsonl` and/or `outputs/metrics/debug_metrics.json` and produce plots or reports in `outputs/`:

- `scripts/analysis/analyze_gating.py`
  - Output: `outputs/reports/analysis_results.txt`

- `scripts/analysis/plot_gating_analysis.py`
  - Output: `outputs/plots/gating/gating_analysis.png`

- `scripts/analysis/analyze_stability.py`
  - Output: `outputs/plots/stability/learning_curves.png`

- `scripts/analysis/visualize_benchmark.py`
  - Output: `outputs/plots/benchmark/*.png`

- `scripts/analysis/debug_gating.py`
  - Output: `outputs/plots/arc2/debug_task_*_pass_*.png`

- `scripts/analysis/analyze_metrics.py`, `scripts/analysis/deep_analysis.py`
  - Console summaries (no file output by default).

- `scripts/analysis/parse_experiments.py`
  - Reads logs from `outputs/logs/exp_a.log` and `outputs/logs/exp_b.log` to extract per-task metrics.

## Outputs Directory Reference

- `outputs/checkpoints/`
  - Model checkpoints (`standard_best.pt`, `precision_best.pt`)
- `outputs/logs/`
  - Experiment logs (`exp_a.log`, `exp_b.log`, `debug_log.txt`)
- `outputs/metrics/`
  - `token_metrics.jsonl` - per-token metrics
  - `debug_metrics.json` - debug sequences for gating plots
- `outputs/plots/`
  - `benchmark/` - benchmark scatter/hist plots
  - `stability/` - stability learning curves
  - `gating/` - gating analysis plots
  - `arc2/` - ARC2 debug plots
- `outputs/reports/`
  - `analysis_results.txt` - gating analysis report
  - `arc2/` - ARC2 CSV summaries

## Legacy Notes

- `data/legacy/` contains older or ad-hoc test data moved out of the root.
- Empty legacy folders (`benchmark_plots/`, `stability_plots/`, `checkpoints/`, `data_test/`) can be deleted if desired.

## Why This Structure

- Keeps models and reusable code in `src/`.
- Keeps runnable scripts and diagnostics in `scripts/`.
- Keeps datasets in `data/`.
- Keeps all generated artifacts in `outputs/` for easier cleanup and reproducibility.

If you want additional structure (configs, experiment registry, or CLI wrappers), this layout makes those additions straightforward.
