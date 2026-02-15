Rules (active)

Read `NEW_DIRECTION.md` first. It defines the Hybrid Trajectory Doubt system (internal + token + higher-level predictor) and the training/eval phases.
Follow `NEXT_STEPS.md` for the current task order and status.
`notes5.md` is the operational guide for datasets, paths, and current status.

Scope:
- Work only on the new hybrid implementation (internal + token + higher-level predictor), plus its training, testing, and finetuning.
- Keep outputs and logs separate from legacy baselines.

Run constraints:
- Do not run training or evaluation until the ruleset rewrite is complete.
- After that, run train/eval only when `NEXT_STEPS.md` or the user explicitly requests it.

File safety:
- Do not delete files or directories. If legacy instructions must be preserved, move them to `LEGACY_RULESET.md`.

Legacy instructions (inactive)
- See `LEGACY_RULESET.md` for archived rules.
