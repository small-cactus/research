# NEXT_STEPS.md

This file now reflects the NEW_DIRECTION: attribution + calibration first. The default instruction is **baseline evaluation + diagnostics**, not retraining.

Global constraints
- All changes are optional and off-by-default.
- Do not retrain or re-eval unless explicitly listed in the task below.
- Use the manifest-driven workflow and hash checks so results are reproducible.

Single source of truth (read first if unsure)
- `NEW_DIRECTION.md`
- `BASELINE_WORKFLOW.md`
- `configs/baseline_manifest.json`
- `configs/dataset_aliases.json`
- `outputs/baselines/baseline_hashes.json`
- `RUN_LOG_TEMPLATE.md`

Task order (do not skip; continue until complete)

0) **Baseline infrastructure sanity (no training/eval required)**
   - Verify baseline manifest exists and points to correct dataset aliases.
   - Ensure hash file exists at `outputs/baselines/baseline_hashes.json` (created by `scripts/pin_baselines.py`).
   - If missing, run the pin script (this is a “baseline prep” task, not research).
   - Notes file: `notes5.md` (update “Baseline status” section).

1) **Baseline evaluation block (only if requested explicitly)**
   - Use `scripts/run_eval_suite.py` with `--strict` and `--baseline_manifest outputs/baselines/baseline_hashes.json`.
   - Log diagnostics with `--log_dir outputs/diagnostics --log_traces --log_energy_hist --log_alignment`.
   - Write a run summary using `RUN_LOG_TEMPLATE.md`.

2) **Attribution-focused tests (no retraining unless specified)**
   - Use flags that change energy calibration/guardrails only:
     - `--energy_norm`, `--energy_clip`, `--energy_persistence_filters`
     - `--ctrl_K_slew_limit`, `--ctrl_K_bounds`, `--ctrl_warmup_steps`
   - Each change is isolated and compared to baseline in the run log.

3) **Future work (explicitly requires retraining)**
   - Only start if the user says “complete research tasks” AND explicitly allows retraining.
   - Use the archived task list from prior work (notes6–notes13) as a reference.
