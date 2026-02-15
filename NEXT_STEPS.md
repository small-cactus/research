# NEXT_STEPS.md

This task list is for the Hybrid Trajectory Doubt implementation (internal + token + higher-level predictor).
Do not run training or evaluation until the ruleset rewrite is complete.

Task order

0) **Ruleset + code integration (current)**
   - Update `agents.md`, `NEW_DIRECTION.md`, `notes5.md`, `BASELINE_WORKFLOW.md`, `RUN_LOG_TEMPLATE.md`.
   - Integrate Trajectory Doubt into the hybrid model and wire it into train/eval.
   - Verify code compiles (no training/eval).

1) **Base model training (run only when explicitly requested)**
   - Use `scripts/train.py` with `--model_type precision`.
   - Save checkpoints under `outputs/hybrid_td/base/...`.

2) **Trajectory Doubt pretraining (run only when explicitly requested)**
   - Freeze the base model.
   - Train TD components using the stability + predictiveness losses.
   - Save checkpoints under `outputs/hybrid_td/td_pretrain/...`.

3) **Hybrid finetuning (run only when explicitly requested)**
   - Enable the router (internal/token/high-level).
   - Finetune TD + router (base frozen unless otherwise requested).
   - Save checkpoints under `outputs/hybrid_td/finetune/...`.

4) **Evaluation + reporting (run only when explicitly requested)**
   - Use `scripts/evaluate.py` and log TD metrics + router weights.
   - Summarize interpretations using `RUN_LOG_TEMPLATE.md`.

Legacy baseline workflow is archived in `LEGACY_RULESET.md`.
