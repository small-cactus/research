# Research Data Log (Semantic Transformer Program)

Date compiled: 2026-02-17
Repo: C:\Users\antma\OneDrive\Desktop\research

This file is a consolidated context + numbers ledger from completed runs only.
No new experiments are included here.

## Source Files Used
- `results_for_continuation.md`
- `note.md`
- `notes2.md`
- `notes3.md`
- `notes4.md`
- `notes6.md`
- `notes7.md`
- `notes8.md`
- `notes9.md`
- `notes10.md`
- `notes_td_wikitext.md`
- `final_eval.txt`
- `final_eval_2.txt`
- `debug_log.txt`
- `train_debug.txt`
- `debug_log_v2.txt`
- `diagnostic.log`
- `ARCHITECTURE_SPEEDUP_MASTER_REPORT.md`
- `outputs/hybrid_td/diagnostics/*.md`
- `outputs/semantic_signal_benchmark*.json`

## Executive Snapshot
- Synthetic-shift adaptation succeeded strongly in early precision experiments, but real-shift behavior exposed a signal mismatch.
- Token-level gating improved real shifted Opportunity vs original precision, but was not better on ShiftMix or Maestro.
- Hybrid variants had mixed results; repeated sweeps mostly failed to beat token/standard on real-world corpora, with narrow synthetic gains.
- Semantic controller redesign solved compile/runtime blockers and reduced runtime from multi-minute/100-step behavior to ~18-30s/100 for `precision_semantic` depending on probe settings.
- No-ground-truth semantic-direction benchmarking succeeded on main runs (winner by no-GT criteria: RPCA family), but failed on a small-sample gtcheck run.

## Timeline (What Was Tried)
- 2026-01-28: Internal-vs-token signal diagnosis, token-gated tests, hybrid sweeps task1-task5a.
- 2026-02-01 to 2026-02-02: TD-connected hybrid experiments on WikiText/ShiftMix.
- 2026-02-16: Compile-hang investigations and lossless speed optimizations.
- 2026-02-17: Semantic controller continuation report and throughput consolidation.

## Phase 1: Internal Precision Diagnosis (Real vs Synthetic)
Source: `note.md`, `data.md` (legacy summaries).

### Key mechanism finding
- Controller signal used internal mismatch: `e(t) = ||u - u_hat||^2`.
- Real shifts raised NLL without strong internal mismatch spikes.
- Result: `z2/c/K` often flat on real shifts, so adaptation did not engage reliably.

### Focused numeric evidence
- Normal (updates on): precision loss 1.3543 vs standard 3.0963, top1 0.852 vs 0.524, Brier 0.167 vs 0.641.
- Shifted (updates on): precision loss 2.9811 vs standard 9.5971, top1 0.679 vs 0.009, Brier 0.380 vs 1.094.
- Precision updates-off degradation:
  - Normal: 4.2532 (vs 1.3543 with updates on)
  - Shifted: 6.6335 (vs 2.9811 with updates on)

### Ablations (quick eval)
Normal:
- base: loss 1.2964, ppl 3.66, delta 4.6396
- gate_off_k0: loss 1.2966, ppl 3.66, delta 4.6516
- no_R_update: loss 1.3169, ppl 3.73, delta 4.7550
- no_c_effect: loss 2.4845, ppl 12.00, delta 3.6271

Shifted:
- base: loss 2.8644, ppl 17.54, delta 7.9750
- gate_off_k0: loss 2.8760, ppl 17.74, delta 7.9588
- no_R_update: loss 2.8862, ppl 17.92, delta 7.7619
- no_c_effect: loss 5.1557, ppl 173.42, delta 5.3373

## Phase 2: Token-Gated Precision
Source: `notes2.md`, `notes3.md`.

### Synthetic shifted (paper-aligned regime)
- Standard: PPL ~43,870.96 (reported legacy run in notes2)
- Precision (internal): PPL ~17.88
- Precision_token: PPL ~18.65
Interpretation recorded: token gate did not beat original precision on synthetic shifted.

### Real shifted (Opportunity)
- Precision_token: loss ~0.753, AUC(c) ~0.895
  - z2: 0.334 -> 1.924 -> 2.422
  - c: 0.050 -> 0.471 -> 0.899
  - K: 0.147 -> 0.241 -> 0.349
- Precision original: loss ~3.536, AUC(c) ~0.062
Interpretation recorded: token-level surprise matched this shift type better than internal mismatch.

### Wikitext ShiftMix and Maestro tests
ShiftMix test:
- Standard: loss 5.0219, PPL 151.70
- Precision: loss 5.0347, PPL 153.65
- Precision_token: loss 5.0683, PPL 158.90

Maestro test:
- Standard: loss 3.0161, PPL 20.41
- Precision: loss 3.0487, PPL 21.09
- Precision_token: loss 3.1977, PPL 24.48

Result recorded: token gating did not improve these domains.

## Phase 3: Hybrid Architecture Sweeps
Source: `notes4.md`, `notes6.md`, `notes7.md`, `notes8.md`, `notes9.md`, `notes10.md`.

### Early hybrid checkpoint (v1)
ShiftMix:
- Hybrid: loss 4.7934, PPL 120.71, adaptation_delta -0.0327
- Baselines: standard 5.0219 / 151.70, precision 5.0347 / 153.65, token 5.0683 / 158.90

Opportunity (non-shifted):
- Hybrid: loss 0.2581, PPL 1.2945, adaptation_delta +0.2954

Opportunity shifted:
- Hybrid: loss 0.8463, PPL 2.33, adaptation_delta -0.3841
- Baselines: standard 0.7893 / 2.20, precision 0.7775 / 2.18, token 0.7534 / 2.12

Maestro:
- Hybrid: loss 3.4039, PPL 30.08, adaptation_delta +0.1265
- Baselines: standard 3.0161 / 20.41, precision 3.0487 / 21.09, token 3.1977 / 24.48

### Task sweep metrics (t1 to t5a)
All values shown as `loss/ppl`, hybrid vs standard/precision/token references in notes.

Task1 (`--pp_hybrid_true_internal`):
- Maestro: 3.0908 / 21.99
- WikiText2-SP: 3.7276 / 41.58
- ShiftMix: 5.0503 / 156.07
- Opportunity: 0.1806 / 1.20
- Opportunity shifted: 0.7848 / 2.19
- Synthetic shifted: 3.2290 / 25.25

Task2 (`--pp_hybrid_true_internal --pp_hybrid_per_layer_internal`):
- Maestro: 3.0888 / 21.95
- WikiText2-SP: 3.7207 / 41.29
- ShiftMix: 5.0471 / 155.57
- Opportunity: 0.1803 / 1.20
- Opportunity shifted: 0.7861 / 2.19
- Synthetic shifted: 3.2135 / 24.87

Task3 (`--pp_hybrid_decouple_gate_energy --pp_hybrid_true_internal`):
- Maestro: 3.0835 / 21.84
- WikiText2-SP: 3.7482 / 42.45
- ShiftMix: 5.0389 / 154.29
- Opportunity: 0.1816 / 1.20
- Opportunity shifted: 0.7582 / 2.13
- Synthetic shifted: 3.2179 / 24.98

Task4 (`--pp_hybrid_norm_mode ema --pp_hybrid_norm_lam 0.05`):
- Maestro: 3.0703 / 21.55
- WikiText2-SP: 3.7427 / 42.21
- ShiftMix: 5.0319 / 153.22
- Opportunity: 0.1807 / 1.20
- Opportunity shifted: 0.7722 / 2.16
- Synthetic shifted: 3.2338 / 25.38

Task5a (`--pp_hybrid_true_internal --pp_hybrid_per_sublayer`):
- Maestro: 3.0901 / 21.98
- WikiText2-SP: 3.7220 / 41.35
- ShiftMix: 5.0406 / 154.56
- Opportunity: 0.1805 / 1.20
- Opportunity shifted: 0.7698 / 2.16
- Synthetic shifted: 3.2248 / 25.15

Task5b status:
- Started but aborted; no checkpoint/eval produced.

## Phase 4: TD-Connected Hybrid Runs
Source: `notes_td_wikitext.md`.

### Undertrained TD run (initial)
| Dataset | Hybrid loss | Hybrid ppl | Hybrid adapt | Standard loss | Standard ppl | Standard adapt |
|---|---:|---:|---:|---:|---:|---:|
| wikitext_sp_val | 4.0216 | 55.79 | 0.2806 | 3.7002 | 40.46 | 0.3580 |
| wikitext_sp_test | 3.9607 | 52.50 | 0.1358 | 3.6491 | 38.44 | 0.2421 |
| shiftmix_val | 4.7752 | 118.54 | -1.7517 | 4.6289 | 102.40 | -1.9961 |
| shiftmix_test | 5.1154 | 166.57 | -2.1500 | 5.0219 | 151.70 | -2.4286 |
| wikitext_val | 10.0709 | 23643.84 | -0.2301 | 10.8236 | 50191.35 | -0.1367 |
| wikitext_test | 10.0463 | 23071.31 | -0.1450 | 10.8005 | 49046.56 | -0.0040 |

TD metrics (initial):
- TD mean ~0.0035-0.0039
- EBS mean ~0.011-0.012
- MHP mean ~0.010-0.013
- q_entropy mean ~3.459

### Full-normal schedule run
| Dataset | Hybrid loss | Hybrid ppl | Hybrid adapt | Standard loss | Standard ppl | Standard adapt |
|---|---:|---:|---:|---:|---:|---:|
| wikitext_sp_val | 3.7656 | 43.19 | 0.3250 | 3.7002 | 40.46 | 0.3580 |
| wikitext_sp_test | 3.6924 | 40.14 | 0.1646 | 3.6491 | 38.44 | 0.2421 |
| shiftmix_val | 4.6292 | 102.43 | -1.8700 | 4.6289 | 102.40 | -1.9961 |
| shiftmix_test | 5.0099 | 149.89 | -2.3856 | 5.0219 | 151.70 | -2.4286 |
| wikitext_val | 10.9402 | 56398.41 | -0.3757 | 10.8236 | 50191.35 | -0.1367 |
| wikitext_test | 10.8924 | 53765.81 | -0.2280 | 10.8005 | 49046.56 | -0.0040 |

TD metrics (full):
- TD mean ~0.0048-0.0050
- EBS mean ~0.020-0.021
- MHP mean ~0.0022-0.0026
- q_entropy mean ~3.452

### Connected TD/router run (2026-02-02)
| Dataset | Hybrid loss | Standard loss | Delta loss (H-S) | Hybrid ppl | Standard ppl |
|---|---:|---:|---:|---:|---:|
| wikitext_sp_val | 3.4766 | 3.7002 | -0.2236 | 32.35 | 40.46 |
| wikitext_sp_test | 3.4364 | 3.6491 | -0.2126 | 31.08 | 38.44 |
| shiftmix_val | 4.5393 | 4.6289 | -0.0895 | 93.63 | 102.40 |
| shiftmix_test | 4.9428 | 5.0219 | -0.0791 | 140.16 | 151.70 |
| wikitext_val | 11.4908 | 10.8236 | +0.6672 | 97810.51 | 50191.35 |
| wikitext_test | 11.4064 | 10.8005 | +0.6059 | 89893.47 | 49046.56 |

Connected TD behavior:
- TD mean ~0.111-0.129
- TD max ~0.65-0.76
- router_w_high_mean ~0.898-0.913

## Phase 5: Semantic Controller Architecture (precision_semantic)
Source: `results_for_continuation.md`, `src/models/precision_transformer_semantic.py` (design), `final_eval_2.txt` (loading mismatch evidence).

### Why design choices were made
- Objective-aligned slope probe (`dL/dK`) added to align control direction with measured objective change.
- Trust + leverage gating added to suppress noisy/low-signal updates.
- Semantic/rest component split added to isolate `d_sem` control from non-semantic residual channels.
- Constrained rest-band updates added to avoid destabilizing non-semantic channels.
- Probe interval and probe-disable paths added to bound runtime overhead.
- Compile strategy changed to compile stable base only (`model.base`) and keep dynamic wrapper eager due graph-capture instability.

### Key failures encountered and fixes
1. bf16 QR failure:
- Symptom: `RuntimeError: "geqrf_cuda" not implemented for 'BFloat16'`
- Fix: force QR in fp32 then cast back.

2. Graph break in compile path:
- Symptom: `Tensor.item()` graph-break from basis update stepping.
- Fix: skip dynamic basis updates when compiling.

3. Checkpoint key mismatch:
- Symptom: missing `base.*`, unexpected `base._orig_mod.*`.
- Fix: normalize nested `_orig_mod.` and `module.` prefixes before load.

### Semantic throughput numbers
Before fixes:
- `precision_semantic` compile path (20 iters): ~40-47s/20 iters (~200-235s/100 steps)

After fixes:
- `precision_semantic --compile --sem_probe_interval 8` (120-iter run): step100 time 30.22s
- `precision_semantic --compile --sem_probe_disable` (120-iter run): step100 time 18.35s

Baselines from same continuation:
- `precision --compile` step100: 18.49s
- `standard --compile` step100: 7.36s

Conclusion recorded:
- `precision_semantic` reached parity with `precision` when probe disabled.
- 15s/100 target not reached for precision-family models.
- Observed floor for precision family ~18s/100 in this setup.

## Phase 6: Compile/Speed Diagnostics (Broader Precision Family)
Source: `ARCHITECTURE_SPEEDUP_MASTER_REPORT.md`, `outputs/hybrid_td/diagnostics/*.md`.

### Compile hang evidence (2026-02-16)
- First compiled training step observed: 559.58s.
- Hotspot: repeated `_control_scan_block` compiles (~90.5s, ~97.9s, ~74.4s spans).

### Compile fix and validation
- Cold-cache fused benchmark after fixes:
  - step1: 52.86s
  - step2: 0.41s
- `scripts/test_compile.py` after patch: 52.68s PASS (<60s)
- Later optimized compile+first-exec: 34.85s PASS (<60s)

### 500-step benchmarks
Realistic pre-optimization run:
- standard steady 0.0117 s/step (1.00x)
- precision 0.1687 (14.39x)
- precision_token 0.2323 (19.81x)
- precision_hybrid 0.3051 (26.02x)
- precision_hybrid_memory 0.3813 (32.52x)
- precision_hybrid_multistep 0.3161 (26.96x)

Lossless optimized run:
- standard steady 0.011741 s/step (1.00x)
- precision 0.108492 (9.24x)
- precision_token 0.125526 (10.69x)
- precision_hybrid 0.219099 (18.66x)
- precision_hybrid_memory 0.284525 (24.23x)
- precision_hybrid_multistep 0.215573 (18.36x)

### Speed delta summary
- Compile latency: 52.68s -> 34.85s (1.51x faster)
- Precision steady speed: 0.168725 -> 0.108492 s/step (1.56x faster)
- Precision ratio vs standard: 14.39x -> 9.24x

## Phase 7: Semantic Signal Benchmarking
Source: `outputs/semantic_signal_benchmark.json`, `outputs/semantic_signal_benchmark_shiftmix.json`, `outputs/semantic_signal_benchmark_gtcheck.json`, `scripts/analysis/test_theory_semantic_benchmark.py`.

### Main benchmark (WikiText2 tokens)
- n_samples=1024, n_grad_samples=192, n_contexts_intervene=24
- winner (ground-truth criteria): `pca_subspace`
- winner (no-ground-truth criteria): `rpca_subspace`
- successful: true
- successful_no_ground_truth: true

Selected no-ground-truth deltas vs random_subspace:
- `rpca_subspace`:
  - delta_mi_bits_mean: 0.0663
  - delta_mi_bits_ci_lo: 0.0229
  - delta_kl_nats_mean: 0.0460
  - delta_kl_nats_ci_lo: 0.0159

### ShiftMix benchmark
- n_samples=768, n_grad_samples=160, n_contexts_intervene=20
- winner (ground-truth): `pca_subspace`
- winner (no-ground-truth): `rpca_update`
- successful: true
- successful_no_ground_truth: true

Selected no-ground-truth deltas:
- `rpca_update`:
  - delta_mi_bits_mean: 0.1419
  - delta_mi_bits_ci_lo: 0.0848
  - delta_kl_nats_mean: 0.0984
  - delta_kl_nats_ci_lo: 0.0588

### Small-sample gtcheck benchmark
- n_samples=128, n_grad_samples=48, n_contexts_intervene=8
- winner (ground-truth): `pca_subspace`
- winner (no-ground-truth): `pca_update`
- successful: false
- successful_no_ground_truth: false

Interpretation recorded by artifact: low-sample setting did not pass success criteria.

## Failure Log (Explicit)
Source: `debug_log.txt`, `train_debug.txt`, `debug_log_v2.txt`, `final_eval_2.txt`, `results_for_continuation.md`.

- `UnboundLocalError: cannot access local variable 'torch'` during train path (`debug_log.txt`).
- `RuntimeError: Tensor.__contains__ only supports Tensor or scalar, but you passed in <class 'str'>` (`train_debug.txt`).
- Repeated `BackendCompilerFailed` / `FileExistsError [WinError 183]` in Inductor cache writes (`debug_log_v2.txt`).
- `TypeError: _forward_unimplemented() got an unexpected keyword argument 'compute_loss'` (`debug_log_v2.txt`).
- Checkpoint strict-load mismatch with `_orig_mod` prefixes (`final_eval_2.txt`), later addressed by key normalization.
- `geqrf_cuda` bf16 QR runtime failure in semantic path (fixed per continuation report).

## Success / Fail / Pending Ledger

### Succeeded
- Precision internal architecture beats standard strongly on synthetic-shifted style tests in legacy runs.
- Token gating improved shifted Opportunity vs original precision.
- Semantic compile/runtime stabilization for `precision_semantic` completed; best measured ~18.35s/100-step equivalent checkpoint.
- No-ground-truth semantic benchmark criteria passed in main and shiftmix runs.
- Large compile latency reductions delivered in lossless optimization program.

### Failed or Regressed
- Token gate did not improve ShiftMix or Maestro.
- Most hybrid sweeps (t1-t5a) did not beat token/standard across real-world corpora.
- 15s/100-step target for precision-family models not reached.
- Small-sample semantic benchmark (`gtcheck`) failed both GT and no-GT success criteria.

### Pending / Incomplete
- Hybrid task5b run aborted with no completed checkpoint/eval.
- Further precision-family speed reductions likely require lower-level kernel/scan changes beyond current wrapper/controller optimizations.
