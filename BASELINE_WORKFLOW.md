# Hybrid Trajectory Doubt Workflow

This workflow covers training, TD pretraining, hybrid finetuning, and evaluation for the new hybrid system.

## 1) Base model training
Train the base transformer (no TD modules active):

```powershell
python scripts\train.py --model_type precision --dataset <dataset> --checkpoint_dir outputs\hybrid_td\base\<run_name>
```

## 2) Trajectory Doubt pretraining (freeze base)
Train the TD components on frozen base streams:

```powershell
python scripts\train.py --model_type precision_hybrid --dataset <dataset> --checkpoint_dir outputs\hybrid_td\td_pretrain\<run_name> --td_train_only --td_freeze_base
```

## 3) Hybrid finetuning
Enable router + TD and finetune (base frozen unless explicitly requested):

```powershell
python scripts\train.py --model_type precision_hybrid --dataset <dataset> --checkpoint_dir outputs\hybrid_td\finetune\<run_name> --td_router_on --td_freeze_base
```

## 4) Evaluation + diagnostics
Evaluate and log TD metrics and router weights:

```powershell
python scripts\evaluate.py --model_type precision_hybrid --dataset <dataset> --checkpoint_dir outputs\hybrid_td\finetune\<run_name> --log_dir outputs\hybrid_td\diagnostics --log_traces --log_energy_hist --log_alignment --log_mode
```

## 5) Document each run
Use `RUN_LOG_TEMPLATE.md` to record metrics and interpretation.

Legacy baseline workflow is archived in `LEGACY_RULESET.md`.
