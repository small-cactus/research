# notes5.md (Current State + Hybrid Trajectory Doubt Guide)

This file is the operational index for the Hybrid Trajectory Doubt direction: **internal + token + higher-level predictor**.

## 0) One-page workflow (start here)
- `BASELINE_WORKFLOW.md` — now the Hybrid Trajectory Doubt workflow.
- `RUN_LOG_TEMPLATE.md` — how to document TD runs and interpretations.

## 1) Outputs and separation
Keep all new work under:
- `outputs/hybrid_td/base/`
- `outputs/hybrid_td/td_pretrain/`
- `outputs/hybrid_td/finetune/`
- `outputs/hybrid_td/diagnostics/`

Do not mix with legacy baselines (archived in `LEGACY_RULESET.md`).

## 2) Environment quick facts
- OS: Windows (PowerShell). Root: `C:\Users\antma\OneDrive\Desktop\research`.
- Python: 3.11 used for training/eval.

## 3) Project structure essentials
- Models:
  - `src/models/precision_transformer_internal.py`
  - `src/models/precision_transformer_token_gate.py`
  - `src/models/precision_transformer_hybrid_gate.py` (now includes Trajectory Doubt)
- Tools:
  - `scripts/train.py` (base training + hybrid finetune)
  - `scripts/evaluate.py` (TD metrics + router weights)

## 4) Data locations
- Synthetic / realworld datasets in `data/` (see `README.md` for exact paths).

## 5) Status (update as work progresses)
- Ruleset rewrite: pending/complete
- TD integration: pending/complete
- Base checkpoint: (fill when trained)
- TD pretrain checkpoint: (fill when trained)
- Hybrid finetune checkpoint: (fill when trained)
- Latest eval + report: (fill when run)

Legacy notes are preserved in `LEGACY_RULESET.md` and `notes6.md`–`notes13.md`.
