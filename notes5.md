# notes5.md (Current State + New Direction Index)

This file is the operational index for the new direction: **attribution + calibration first**. It links all baseline infrastructure and clarifies dataset aliases to avoid accidental mismatches.

## 0) One‑page workflow (start here)
- `BASELINE_WORKFLOW.md` — the full baseline workflow in one place.
- `RUN_LOG_TEMPLATE.md` — how to document each run.

## 1) Baseline pinning + dataset aliasing
Single source of truth:
- `configs/baseline_manifest.json` — dataset aliases, checkpoint dirs, hybrid templates.
- `configs/dataset_aliases.json` — explicit “paper synthetic” vs “new synthetic tokens”.
- `outputs/baselines/baseline_hashes.json` — SHA256 hashes from `scripts/pin_baselines.py`.

Scripts:
- `scripts/pin_baselines.py` — pin hashes.
- `scripts/run_eval_suite.py` — baseline block (manifest‑driven).
- `scripts/describe_dataset.py` — print dataset alias mapping.

**Important alias distinction**
- **paper_synthetic_shifted** = `test_shifted` (root `data/test_shifted.bin`).
- **synthetic_shifted_tokens** = `synthetic_shifted_test` (`data/synthetic_shifted_tokens/test.bin`).
Do not compare these interchangeably.

## 2) Environment quick facts
- OS: Windows (PowerShell). Root: `C:\Users\antma\OneDrive\Desktop\research`.
- Python: 3.11 used for training/eval.
- Training timeouts do **not** stop running processes.

### Process cleanup workflow (important)
- Check running `train.py`:
  - `Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'train.py' } | Select-Object ProcessId, Name, CommandLine`
- Kill by PID:
  - `Stop-Process -Id <PID> -Force`

## 3) Project structure essentials
- Data:
  - `data/realworld/maestro_tokens`
  - `data/realworld/wikitext2_sp_tokens`
  - `data/realworld/shiftmix_wt2_ptb`
  - `data/realworld/opportunity_tokens`
  - `data/realworld/opportunity_shifted_tokens`
  - `data/synthetic_shifted_tokens`
  - `data/test_shifted.bin` (paper synthetic)
- Models:
  - `src/models/precision_transformer_internal.py`
  - `src/models/precision_transformer_token_gate.py`
  - `src/models/precision_transformer_hybrid_gate.py`
- Tools:
  - `scripts/evaluate.py` (now logs hashes, dataset alias, diagnostics)
  - `scripts/train.py` (energy + safety flags are off by default)

## 4) Baseline checkpoint dirs (canonical)
- Maestro: `outputs/checkpoints/maestro_v1`, `outputs/checkpoints/maestro_token_v1`
- Wikitext2 SP / Shiftmix: `outputs/checkpoints/wikitext2_sp_v1`, `outputs/checkpoints/wikitext2_sp_token_v1`
- Opportunity: `outputs/checkpoints/opportunity_v1`, `outputs/checkpoints/opportunity_token`
- Synthetic: `outputs/checkpoints/seed_1337`, `outputs/checkpoints/precision_token_synth`

## 5) Eval defaults
- `--dataset` auto‑maps data_dir/data_file/vocab_size.
- Precision models skip CUDA graphs in eval.
- `evaluate.py` auto‑overrides vocab_size from checkpoint weights when needed.

## 6) Known repeated errors
1) Training keeps running after timeout → manually kill process by PID.
2) Checkpoint vocab mismatch during eval → auto‑overridden (warns in stderr).

## 7) Prior notes index
- `note.md`, `notes2.md`, `notes3.md`, `notes4.md`: historical results and context.
- `notes6.md`–`notes13.md`: experiment logs (older hybrid tests).

## 8) Baseline status (fill in as needed)
- Baseline hashes pinned: `outputs/baselines/baseline_hashes.json` (should exist).
- Latest baseline eval block: (fill when run).
