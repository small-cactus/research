# Results For Continuation

## Goal
Speed up `precision_semantic` training/eval, keep semantic control logic available, and fix compile/runtime failures.

## High-Level Outcomes
- Compile crash fixed (`geqrf_cuda` bf16 QR issue).
- Compile graph-break source addressed for semantic basis updates during compiled execution.
- `precision_semantic` compile path changed to compile stable core only (`model.base`) and keep dynamic wrapper eager.
- Major semantic controller instrumentation added (slope/activation/energy/logit-shift diagnostics).
- Runtime knobs added to control semantic probe cost.
- Checkpoint loading compatibility fixed for compiled `_orig_mod` key paths.
- Performance improved from multi-minute/100-step behavior to ~18-30s/100 depending on semantic probe settings.

## Files Changed
- `src/models/precision_transformer_semantic.py`
- `src/models/precision_transformer_internal.py`
- `scripts/train.py`
- `scripts/evaluate.py`
- `src/utils/checkpoints.py`

## Detailed Change Log

### 1) Semantic controller redesign + diagnostics
Implemented objective-aligned slope control and semantic diagnostics:
- Local per-layer basis stack + covariance tracking.
- Finite-difference slope probe (`dL/dK`) for selected layers.
- Trust + leverage gating.
- Optional component-only control (`d_sem` vs `d_rest`).
- Optional constrained `K_rest` control (`semantic_rest_enable`, `semantic_rest_k_alpha`, `semantic_rest_band`).
- Added detailed semantic probe metrics:
  - slope mean/abs/sq
  - finite-difference magnitude
  - trust/active fractions
  - `|K-K0|` for semantic/rest channels
  - semantic energy ratio `||d_sem||/||d||`
  - logit shift stats

### 2) CLI override support for semantic controls
Added semantic control flags to both eval and train:
- `--sem_basis_rank`
- `--sem_k_alpha`
- `--sem_probe_layers`
- `--sem_probe_delta`
- `--sem_probe_leverage_q`
- `--sem_slope_tau`
- `--sem_slope_step_clip`
- `--sem_objective_mode`
- `--sem_probe_kl_lam`
- `--sem_probe_disable`
- `--sem_component_only`
- `--sem_component_all`
- `--sem_rest_enable`
- `--sem_rest_disable`
- `--sem_rest_k_alpha`
- `--sem_rest_band`
- `--sem_probe_interval`

### 3) Compile stability fixes (bf16 + graph breaks)
Fixed compile-time/runtime failures:
- QR now runs in fp32 then casts back (both semantic basis prep and component-only fusion basis path).
- Avoided dynamic basis-update logic inside compiled graph (`_update_local_bases` early return when compiling).
- This removed the observed `Tensor.item()` graph-break path from basis update stepping.

### 4) Compile strategy changes
Changed compile behavior for semantic models:
- `precision_semantic`: compile only `model.base` with `mode='max-autotune-no-cudagraphs'`.
- Keep semantic wrapper eager so dynamic probing/control paths remain active but do not poison graph capture.
- Same strategy applied in both `scripts/train.py` and `scripts/evaluate.py`.

### 5) Runtime speed improvements
Reduced semantic controller overhead:
- First-pass semantic extraction now requests minimal traces (no full-state dump).
- Internal model now exposes innovation/K traces without requiring full-state mode.
- Added `semantic_probe_interval` fast path:
  - for non-probe steps, semantic wrapper returns base forward directly.
- Added explicit fast path when probe is disabled:
  - `precision_semantic` runs as single base pass and returns immediately.

### 6) Checkpoint compatibility fix
Fixed loading of checkpoints saved under compiled wrappers:
- `normalize_state_dict` now strips nested `"_orig_mod."` and `"module."` segments anywhere in key names.
- `scripts/train.py --init_from` now uses `normalize_state_dict` before loading.
- Removed recurring missing/unexpected-key warnings caused by `base._orig_mod.*` keys.

### 7) Process cleanup
- Identified and killed a stale long-running python process that remained after interrupted runs.
- Verified no lingering python processes afterward.

## Key Errors Encountered and Resolved

### Error: bf16 QR compile/runtime failure
- Symptom: `RuntimeError: "geqrf_cuda" not implemented for 'BFloat16'`
- Cause: `torch.linalg.qr` called on bf16 tensors.
- Fix: force QR in fp32, cast back.
- Status: resolved.

### Warning/graph-break: `Tensor.item()` during compile
- Symptom: Dynamo graph-break warning from semantic step/update path.
- Cause: runtime scalar extraction in basis update logic during compile capture.
- Fix: skip dynamic basis update when compiling.
- Status: resolved for compiled path.

### Checkpoint load mismatch after compile
- Symptom: missing `base.*` and unexpected `base._orig_mod.*`.
- Cause: nested compile prefixes not normalized in all contexts.
- Fix: nested key normalization + normalized loading in training.
- Status: resolved.

## Performance Measurements Collected

All below are measured from actual runs in this workspace.

### Before/early measurements (slow state)
- `precision_semantic`, 20 iters, compile path (earlier state): ~40-47s/20 iters.
- Equivalent to ~200s to ~235s per 100 steps.

### After compile strategy + runtime path fixes
- `precision_semantic --compile --sem_probe_interval 8`, 120-iter run:
  - step 100 time: **30.22s**
- `precision_semantic --compile --sem_probe_disable`, 120-iter run:
  - step 100 time: **18.35s**

### Baselines measured
- `precision --compile`, 120-iter run:
  - step 100 time: **18.49s**
- `standard --compile`, 120-iter run:
  - step 100 time: **7.36s**

## Current Throughput Conclusion
- The multi-minute/100-step behavior has been fixed.
- Current best for `precision_semantic` is effectively parity with `precision` when semantic probing is disabled.
- With semantic probing enabled intermittently (`--sem_probe_interval 8`), cost is higher but bounded (~30s/100 in measured run).
- Requested target of **15s/100** was not reached for precision-family models in current architecture/settings; current floor observed is ~18s/100 for precision/semantic(no-probe), while standard reaches ~7s/100.

## Recommended Continuation Starting Point

Use this to continue fast while preserving the semantic model class:

```powershell
python scripts/train.py --model_type precision_semantic --dataset wikitext2 --normal --compile --skip_initial_eval --sem_probe_disable
```

Use this to keep some semantic adaptation with bounded overhead:

```powershell
python scripts/train.py --model_type precision_semantic --dataset wikitext2 --normal --compile --skip_initial_eval --sem_probe_interval 8
```

## Notes For Next Optimization Pass
- Biggest remaining cost is precision internal control path itself; semantic overhead can now be largely bypassed.
- To push below ~18s/100 for precision-family models, optimization likely needs lower-level kernel/scan path changes rather than semantic wrapper changes.
