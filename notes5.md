# notes5.md

This note is a run-down of paths, environment quirks, repeated errors, model checkpoints, dataset mappings, and prior runs so a future iteration on the hybrid architecture can continue without redoing past work.

## Environment quick facts
- OS: Windows (PowerShell). Current project root: `C:\Users\antma\OneDrive\Desktop\research`.
- Python: multiple installs exist (Python 3.11 is used for training/eval here).
- Timing: `train.py` timeouts do NOT stop the training process. When a command times out, you must check and kill the lingering python process.

### Process cleanup workflow (important)
- Check for running `train.py`:
  - `Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'train.py' } | Select-Object ProcessId, Name, CommandLine`
- Kill by PID:
  - `Stop-Process -Id <PID> -Force`

## Project structure essentials
- Root: `C:\Users\antma\OneDrive\Desktop\research`
- Data:
  - `data/realworld/maestro_tokens` (train/val/test.bin + dataset_meta.json)
  - `data/realworld/wikitext2_sp_tokens` (train/val/test.bin + dataset_meta.json)
  - `data/realworld/shiftmix_wt2_ptb` (train/val/test.bin; used for shiftmix tests)
  - `data/realworld/opportunity_tokens` (train/val/test.bin + *_labels.npy + dataset_meta.json)
  - `data/realworld/opportunity_shifted_tokens` (train/val/test.bin + *_labels.npy)
  - `data/synthetic_shifted_tokens` (train/val/test.bin + *_labels.npy)
- Checkpoints:
  - All under `outputs/checkpoints/<run_name>/` with `*_best.pt` files.
- Outputs:
  - Maestro MIDI samples and plots: `outputs/maestro_samples/`
- Scripts:
  - `scripts/train.py` (main training entry)
  - `scripts/evaluate.py` (main eval entry)
  - `scripts/tokenize_opportunity.py` (Opportunity tokenizer)
  - `scripts/build_opportunity_shifted.py` (Opportunity shifted builder)
  - `scripts/build_synth_shifted.py` (synthetic shifted builder)
- Models:
  - `src/models/precision_transformer_internal.py` (base internal precision model)
  - `src/models/precision_transformer_token_gate.py` (token-level NLL gate)
  - `src/models/precision_transformer_hybrid_gate.py` (hybrid gate: internal + token NLL)

## Model variants (names used)
- `standard`
- `precision` (internal PP)
- `precision_token` (token-gated PP)
- `precision_hybrid` (hybrid PP)

## Key checkpoint directories
- Maestro:
  - standard/precision: `outputs/checkpoints/maestro_v1/`
  - precision_token: `outputs/checkpoints/maestro_token_v1/`
  - precision_hybrid: `outputs/checkpoints/maestro_hybrid_v1/`
- Wikitext2 SP (and shiftmix):
  - standard/precision: `outputs/checkpoints/wikitext2_sp_v1/`
  - precision_token: `outputs/checkpoints/wikitext2_sp_token_v1/`
  - precision_hybrid: `outputs/checkpoints/wikitext2_sp_hybrid_v1/`
- Opportunity:
  - precision_token: `outputs/checkpoints/opportunity_token/`
  - precision_hybrid: `outputs/checkpoints/opportunity_hybrid_v1/`
- Synthetic shifted:
  - precision_token: `outputs/checkpoints/precision_token_synth/`

## Dataset shortcuts in evaluate.py
- `maestro_val`, `maestro_test`
- `wikitext_sp_val`, `wikitext_sp_test`
- `shiftmix_val`, `shiftmix_test`
- `opportunity_val`, `opportunity_test`
- `opportunity_shifted_val`, `opportunity_shifted_test`
- `synthetic_shifted_val`, `synthetic_shifted_test`

When `--dataset` is set to any of the above, evaluate.py auto-fills `data_dir`, `data_file`, and `vocab_size` (from `dataset_meta.json` if present) and applies normal defaults (d_model=256, n_layers=4, n_heads=8).

## Important CLI overrides (new)
These were added for token/hybrid gating:
- Eval:
  - `--pp_nll_lam`, `--pp_nll_k_g`, `--pp_nll_delta_e_scale`
  - `--pp_hybrid_w_internal`, `--pp_hybrid_w_token`
- Train:
  - Same flags as eval

## Known repeated errors and fixes
1) **Training keeps running after timeout**
   - Fix: manually kill the python process by PID after any timeout.

2) **Checkpoint vocab mismatch during eval**
   - Evaluate now auto-overrides vocab size from checkpoint weight shape when possible.

3) **MIDI generation seemed stuck**
   - Added progress bar; it can be slow. EOS logging will show if EOS emitted early.

4) **pretty_midi install warning**
   - A warning about mido script install; MIDI writing still works once pretty_midi is installed in the env.

## Hybrid model findings so far (summary)
- Shiftmix: hybrid clearly best so far (loss 4.7934, PPL 120.7).
- Opportunity non-shifted: hybrid slightly better but all models near-ceiling.
- Opportunity shifted: hybrid worse than standard/precision/precision_token.
- Maestro: hybrid much worse than standard/precision/precision_token.

## Notes files (versioned)
- `note.md`: early findings (maestro, tokenization, eval notes)
- `notes2.md`: detailed comparison and hybrid not yet tested
- `notes3.md`: cross-domain results for token-gated model
- `notes4.md`: hybrid follow-up results (shiftmix/opportunity/maestro)
- `notes5.md`: this run-down

## Prior runs and key numbers
- Standard vs Precision vs Token on Maestro:
  - standard: loss 3.0161, PPL 20.41
  - precision: loss 3.0487, PPL 21.09
  - precision_token: loss 3.1977, PPL 24.48
  - precision_hybrid: loss 3.4039, PPL 30.08
- Shiftmix (wikitext2+ptb):
  - standard: loss 5.0219, PPL 151.70
  - precision: loss 5.0347, PPL 153.65
  - precision_token: loss 5.0683, PPL 158.90
  - precision_hybrid: loss 4.7934, PPL 120.71 (best so far)
- Opportunity (non-shifted):
  - standard: loss 0.2852, PPL ~1.33
  - precision: loss 0.2919, PPL ~1.34
  - precision_hybrid: loss 0.2581, PPL 1.29
- Opportunity shifted:
  - standard: loss 0.7893, PPL 2.2
  - precision: loss 0.7775, PPL 2.2
  - precision_token: loss 0.7534, PPL 2.12
  - precision_hybrid: loss 0.8463, PPL 2.33

## What NOT to repeat
- Token-gate sweep on shiftmix had negligible effect; do not spend time on weight sweeps unless a new signal is added.
- Standard vs precision on real-world datasets often converge similarly; hybrid is the only variant that showed a clear win (shiftmix).

## Fast commands reference
- Eval shiftmix:
  - `python scripts\evaluate.py --dataset shiftmix_test --model_type precision_hybrid --checkpoint_dir outputs\checkpoints\wikitext2_sp_hybrid_v1`
- Eval maestro:
  - `python scripts\evaluate.py --dataset maestro_test --model_type precision_hybrid --checkpoint_dir outputs\checkpoints\maestro_hybrid_v1`
- Eval opportunity (shifted):
  - `python scripts\evaluate.py --dataset opportunity_shifted_test --model_type precision_hybrid --checkpoint_dir outputs\checkpoints\opportunity_hybrid_v1`

## Addendum: small but useful details
- `--normal` in `train.py` and `evaluate.py` sets d_model=256, n_layers=4, n_heads=8 (unless explicitly overridden).
- `evaluate.py` auto-overrides vocab_size from checkpoint weights (wte/tok_emb shape) if you forget to pass `--vocab_size`.
- Precision models do **not** use eval CUDA graphs (`_maybe_build_eval_cudagraph` skips precision/precision_token/precision_hybrid).
- Maestro generation uses `pretty_midi`; if MIDI writing fails, install that dependency first.
- Tokenization for Opportunity uses 18 accel channels quantized into 16 bins (vocab 288). Maestro uses vocab 4096.
- For shiftmix/wikitext_sp, the vocab is 4096 (SentencePiece/BPE); block_size defaults to 128.
- If you see unrelated python processes (`.antigravity`), ignore them; only kill the `train.py` PID.
- Checkpoints are named `{model_type}_best.pt`; eval looks for that exact filename.
