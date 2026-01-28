Rules:

Read `NEW_DIRECTION.md` first. It describes the new research direction (attribution + calibration) and the core baseline block.
Follow `NEXT_STEPS.md` for your tasks, stay on track. If you get lost, read `notes5.md` for context.

`notes5.md` is the current state and operational guide (secondary to this file). Other notes files are reference only.

All baseline workflow docs live in one place:
- `BASELINE_WORKFLOW.md` (single-page “how to run baselines”)
- `configs/baseline_manifest.json` (dataset aliases + checkpoint dirs)
- `configs/dataset_aliases.json` (paper synthetic vs new synthetic shifted)
- `outputs/baselines/baseline_hashes.json` (checkpoint hashes from `scripts/pin_baselines.py`)
- `RUN_LOG_TEMPLATE.md` (consistent run documentation)

Prefer the manifest-driven tools:
- `scripts/run_eval_suite.py` for baseline block
- `scripts/pin_baselines.py` to freeze hashes
- `scripts/describe_dataset.py` to print dataset alias mapping

Do not retrain or re-eval unless explicitly required by `NEXT_STEPS.md` or the user asks for it.

Do not modify files unless needed to complete a research task or fix a bug.
Never ask for permission to modify files. Do not delete any files or directories unless explicitly told to, or if you just created them.
You may revert changes if mistakes are made; keep backups if reverting.

Do not stop early. Continue through all tasks in `NEXT_STEPS.md` sequentially. Only end your turn when all tasks are completed and documented.

Do not ask for help; the user is not available to assist.
