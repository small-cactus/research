# Baseline Workflow (Pin + Eval + Logs)

This workflow is designed to make baseline runs reproducible, easy to audit, and hard to complete incorrectly.

## 1) Dataset alias pinning
- Paper-aligned synthetic: `test_shifted` (root `data/test_shifted.bin`).
- New synthetic shifted tokens: `synthetic_shifted_test` (in `data/synthetic_shifted_tokens/`).

Dataset aliases are captured in `configs/baseline_manifest.json` and `configs/dataset_aliases.json`.

## 2) Freeze baseline checkpoints
Run once after verifying checkpoints are correct:

```powershell
python scripts\pin_baselines.py --manifest configs\baseline_manifest.json
```

This writes `outputs/baselines/baseline_hashes.json` with SHA256 for each baseline checkpoint.

## 3) Baseline evaluation block
Use `scripts/run_eval_suite.py` to evaluate the 4 baseline configs per dataset:

```powershell
python scripts\run_eval_suite.py --variant v1 --out outputs\evals\baseline_v1.json --baseline_manifest outputs\baselines\baseline_hashes.json --strict
```

- `--variant v1` is only used for the hybrid checkpoint template.
- `--strict` fails fast if any checkpoint is missing.
- Add `--datasets paper_synthetic_shifted,synthetic_shifted_test` to explicitly compare the two synthetic regimes.

## 4) Diagnostics logging
Pass logging flags to `evaluate.py` to capture traces, histograms, and alignment stats.

Example:
```powershell
python scripts\evaluate.py --dataset shiftmix_test --model_type precision_token --checkpoint_dir outputs\checkpoints\wikitext2_sp_token_v1 --baseline_manifest outputs\baselines\baseline_hashes.json --log_dir outputs\diagnostics --log_traces --log_energy_hist --log_alignment
```

This adds:
- `dataset_alias`, `data_path`, and `checkpoint_sha256` to JSON
- `diagnostics_path` that points to a JSON log with histograms, alignment, triggers, and trace snippets

## 5) Document each run
Use `RUN_LOG_TEMPLATE.md` to capture alignment, calibration, and interference notes.
