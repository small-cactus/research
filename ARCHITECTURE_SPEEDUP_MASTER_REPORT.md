# Architecture Speedup Master Report (Start -> Finish)

Date: 2026-02-17

## Objective
Bring precision-family runtime much closer to standard without changing model math or training targets (lossless optimization first).

## Start State (What Was Slow)
Primary evidence:
- `outputs/hybrid_td/diagnostics/compile_hang_summary_2026-02-16.md`
- `outputs/hybrid_td/diagnostics/bench500_real_report_20260216_155028.md`

Observed:
- Hybrid compile cold-start could stall for ~`559.58s`.
- Steady compute was very slow vs standard:
  - `precision`: `14.39x`
  - `precision_token`: `19.81x`
  - `precision_hybrid`: `26.02x`
  - `precision_hybrid_memory`: `32.52x`

## Root Causes Identified
1. Hybrid full-model compile fragmentation.
- Full `torch.compile(model)` on hybrid TD produced many graph fragments and repeated expensive recompiles.

2. Control-scan compile blowups.
- Recurrent control scan graphs could fuse too aggressively and create huge compile kernels (including `ptxas` memory failures in bad paths).

3. Over-collection in forward/eval paths.
- Paths that only needed scalar stats were still triggering heavy/full-state logic.

4. Eval default path was diagnostic-heavy.
- Precision eval did full aux/full-state analysis by default, so speed and quality diagnostics were coupled.

## Exact Changes (Chronological)

### Phase 1: Stabilize compile path (hybrid)
- `scripts/train.py:1187`
- `scripts/evaluate.py:966`
- `scripts/test_compile.py:60`

What changed:
- For hybrid TD variants, stop compiling full wrapper by default.
- Compile only base core with:
  - `torch.compile(model.base, mode="max-autotune-no-cudagraphs")`
- Keep wrapper/TD path eager to avoid graph-fragment compile stalls.

Windows cache fix:
- `scripts/train.py:1157`
- `scripts/evaluate.py:941`
- `scripts/test_compile.py:21`

What changed:
- Patched Inductor `write_atomic` to `os.replace` semantics on Windows to avoid file-lock collisions during compile cache writes.

### Phase 2: Make control scan compile-safe and cheaper
- `src/models/precision_transformer_internal.py:119`
- `src/models/precision_transformer_internal.py:407`
- `src/models/precision_transformer_internal.py:945`

What changed:
- Added tunable `control_scan_block_size` (default `16`).
- Full-trace scan compile made opt-in only (`PP_COMPILE_CONTROL_SCAN_TRACES=1`).
- K-only path remains compiled.
- Stats-only path added for scalar diagnostics (avoids full trace materialization).
- `_gated_fuse` now requests only needed traces/stats.

### Phase 3: Reduce unnecessary work in hybrid/token wrappers
- `src/models/precision_transformer_hybrid_gate.py:553`
- `src/models/precision_transformer_hybrid_gate.py:574`
- `src/models/precision_transformer_token_gate.py:74`

What changed:
- One-pass route when safe (`one_pass_token_proxy` + no TD/router/high channel).
- Two-pass hybrid pass-1 run under `torch.no_grad()` and requests reduced outputs (`return_internal_energy=True`, no full traces).
- Token-gate wrapper keeps minimal pass-1 outputs.

### Phase 4: Decouple fast eval from heavy diagnostics
- `scripts/evaluate.py:171`
- `scripts/evaluate.py:1057`
- `scripts/evaluate.py:1101`
- `scripts/evaluate.py:1821`

What changed:
- Added `--fast_eval` mode for throughput/loss-first eval.
- Added `--max_steps` and `--eval_batch_size`.
- In fast mode:
  - Precision uses light forward (`return_aux=False`, `return_full_states=False`).
  - Label/mask-derived heavy diagnostics disabled.
  - CUDA graphs allowed for precision fast path.

### Phase 5: Add timing observability in eval output
- `scripts/evaluate.py:1117`
- `scripts/evaluate.py:1300`
- `scripts/evaluate.py:1736`

What changed:
- Per-step latency logging in stderr.
- Final JSON now includes:
  - `eval_step_time_last_sec`
  - `eval_step_time_mean_sec`
  - `eval_loop_time_sec`
  - `eval_total_time_sec`
  - `eval_tokens_processed`
  - `eval_tokens_per_sec`
  - `eval_steps_per_sec`

## Measured Impact

### Compile latency
From:
- `outputs/hybrid_td/diagnostics/speed_summary_vs_previous_2026-02-16.md`

Result:
- Hybrid compile+first-step improved `52.68s -> 34.85s` (`1.51x` faster).

### 500-step steady compute (lossless run)
From:
- `outputs/hybrid_td/diagnostics/bench500_real_report_20260216_155028.md`
- `outputs/hybrid_td/diagnostics/bench500_lossless_report_20260216_172123.md`

Result:
- `precision`: `14.39x -> 9.24x` vs standard
- `precision_token`: `19.81x -> 10.69x`
- `precision_hybrid`: `26.02x -> 18.66x`
- `precision_hybrid_memory`: `32.52x -> 24.23x`
- `precision_hybrid_multistep`: `26.96x -> 18.36x`

### Recent eval-path speed (same checkpoint/config, this session)
Command basis: `outputs/checkpoints/synth_normal`, `--dataset val`, `--max_steps 200`.

Measured wall times:
- `standard` full eval: `5.243s`
- `standard --fast_eval`: `4.585s`
- `precision` full eval: `112.593s`
- `precision --fast_eval`: `15.715s`

Implications:
- Precision eval path improved by ~`7.16x` (`112.593 / 15.715`).
- In fast mode, precision is ~`3.43x` standard (`15.715 / 4.585`), which is much closer than full diagnostic path.

## Why Precision Is Still Slower Than Standard
Even after optimization, precision is not equal-cost:
- Precision does extra recurrent control updates per sublayer/layer.
- Token/hybrid variants may require multi-pass logic.
- Standard is mostly single-pass Transformer forward.

So most remaining gap is algorithmic work, not just kernel launch overhead.

## Recommended “Near-Standard” Runtime Mode
Use for fast, correctness-preserving loss/perplexity eval:

```powershell
python scripts/evaluate.py --model_type precision --checkpoint_dir outputs/checkpoints/synth_normal --dataset val --d_model 256 --n_layers 4 --n_heads 8 --fast_eval --max_steps 200
```

Optional throughput push:

```powershell
python scripts/evaluate.py --model_type precision --checkpoint_dir outputs/checkpoints/synth_normal --dataset val --d_model 256 --n_layers 4 --n_heads 8 --fast_eval --eval_batch_size 8 --max_steps 200
```

## Report Index (Key Artifacts)
- `outputs/hybrid_td/diagnostics/compile_hang_summary_2026-02-16.md`
- `outputs/hybrid_td/diagnostics/compile_fix_report_2026-02-16.md`
- `outputs/hybrid_td/diagnostics/control_scan_compile_efficiency_report_2026-02-16.md`
- `outputs/hybrid_td/diagnostics/compile_perf_update_2026-02-16.md`
- `outputs/hybrid_td/diagnostics/bench500_real_report_20260216_155028.md`
- `outputs/hybrid_td/diagnostics/bench500_lossless_report_20260216_172123.md`
- `outputs/hybrid_td/diagnostics/speed_summary_vs_previous_2026-02-16.md`

