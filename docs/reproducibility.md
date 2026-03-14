# Reproducibility

## Verified Smoke Path

The repository includes one verified end-to-end command:

```bash
python scripts/repro_smoke.py
```

That command:

1. generates a deterministic synthetic dataset under `outputs/repro_smoke/data`
2. trains the `standard` and `precision` models with fixed seeds
3. evaluates both models on validation and shifted splits
4. writes a strict JSON summary to `outputs/repro_smoke/summary.json`

## Manual Reproduction

The smoke runner is a wrapper around the same public scripts used for larger experiments:

```bash
python scripts/generate_data.py --out_dir outputs/manual_run/data --train_tokens 8192 --val_tokens 2048 --vocab_size 256 --complexity easy --seed 2026
python scripts/generate_data.py --out_dir outputs/manual_run/data --val_tokens 2048 --vocab_size 256 --complexity easy --shift shifted --seed 2027
python scripts/train.py --model_type standard --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --seed 2026 --vocab_size 256 --block_size 64 --batch_size 4 --d_model 64 --n_layers 2 --n_heads 4 --max_iters 6 --eval_interval 3 --eval_iters 2 --skip_initial_eval
python scripts/train.py --model_type precision --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --seed 2026 --vocab_size 256 --block_size 64 --batch_size 4 --d_model 64 --n_layers 2 --n_heads 4 --max_iters 6 --eval_interval 3 --eval_iters 2 --skip_initial_eval
python scripts/evaluate.py --model_type standard --dataset val --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --vocab_size 256 --block_size 64 --d_model 64 --n_layers 2 --n_heads 4 --fast_eval --max_steps 8
python scripts/evaluate.py --model_type precision --dataset test_shifted --data_dir outputs/manual_run/data --checkpoint_dir outputs/manual_run/checkpoints --vocab_size 256 --block_size 64 --d_model 64 --n_layers 2 --n_heads 4 --fast_eval --max_steps 8
```

## Local Verification

The lightweight regression check in this repo is:

```bash
python -m unittest discover -s tests
```

Those tests currently verify deterministic dataset generation with fixed seeds.

## Optional Dependencies

Install `[requirements-optional.txt](/Users/anthonyh/Documents/github-cleanup/work/research-run/requirements-optional.txt)` when you need MAESTRO MIDI tokenization:

```bash
pip install -r requirements-optional.txt
```
