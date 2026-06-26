# Debug Report - Semantic Online Adaptation (2026-02-17)

## Executive Summary
Current semantic adaptation is not behaving like the intended method in `report2.md` / `report3.md`.  
It is active frequently, but produces very small correctness change online. The main issue appears to be a control-objective mismatch and underpowered actuation for actual token corrections.

Most probable primary break:
1. `mi_kl` objective is **not actually used at batch size 1** (generation/inference regime). It falls back to pseudo-target objective.
2. Control is implemented as `k_override` gain modulation, not direct solved semantic residual intervention (`h <- h + c_t K* P_sem u`) from reports.
3. Intervention barely changes argmax outputs (flip rate ~0.2%-0.3%), so huge gains are unlikely under current implementation.

---

## Key Findings (Measured)

### 1) NLL is a strong offline correctness proxy, but weak for adaptation delta
From `outputs/nll_vs_correctness_audit_20260217.json`:
- `wikitext_sp_val`: `AUC(-NLL -> correct) = 0.9868`
- `shiftmix_val`: `AUC(-NLL -> correct) = 0.9890`

So lower NLL usually means "more likely correct" for a fixed model.

But adaptation changes mostly confidence, not discrete correctness:
- Token NLL improved on ~38%-40% tokens.
- Token top-1 correctness improved on only ~0.03%-0.05% tokens.

### 2) Online signal vs right answer is weak-to-moderate
From `outputs/online_signal_vs_correctness_20260217.json`:
- Step accuracy improvement rate: ~6.7% (both WikiText-SP/ShiftMix, 30-step sample).
- Mean step accuracy gain: tiny (`+0.0005` to `+0.0008`).
- Signal quality for high-accuracy states:
  - slope/k_delta AUC ~0.60-0.63 (moderate)
  - active_frac near random on WikiText-SP

### 3) Adaptation is mostly layer-3 only
From activation audits:
- `semantic_layer3_k_sem_delta_abs_mean` nonzero.
- layers 0/1/2 `k_sem_delta_abs_mean` effectively zero.
- Matches default config `semantic_probe_layers = "3"`.

### 4) Argmax changes are extremely rare
Measured directly:
- `wikitext_sp_val` argmax flip rate: `0.223%` (17 / 7620 tokens)
- `shiftmix_val` argmax flip rate: `0.315%` (24 / 7620 tokens)

With this flip rate, very large correctness gains are not expected.

---

## Most Likely Broken / Missing Implementations

## P0 - Objective mismatch at inference (B=1 fallback)
In `src/models/precision_transformer_semantic.py`:
- `mi_kl` branch runs only when `p.shape[0] > 1`.
- For batch size 1, code falls back to pseudo objective:
  - `src/models/precision_transformer_semantic.py:259-263`
  - fallback comment at `:263`

Why this matters:
- Generation/runtime is commonly batch size 1.
- So runtime control law differs from intended MI-KL objective.
- This creates regime inconsistency and unstable behavior between eval and online use.

Empirical signal-regime shift observed:
- For same model/data, B=1 has much higher activation/slope than B>=4 in several probes.

---

## P0 - Actuation mismatch vs report method
Reports specify direct semantic write with solved step:
- `u_sem = P_sem u`
- `h <- h + c_t K* u_sem`
- `K*` from belief objective/trust region.

Current code:
- probes and updates `K` via small step:
  - `step = -eta * slope` with threshold/clip
  - `src/models/precision_transformer_semantic.py:379-383`
- applies through fusion gain (`k_override`) in base model:
  - `src/models/precision_transformer_internal.py:980-1022`

This is not equivalent to the direct solved residual semantic update in report3.

---

## P1 - Objective computed on last token, step applied across all positions
`_objective_per_sample` in pseudo/mi_kl mode uses last-token distribution:
- `src/models/precision_transformer_semantic.py:249-252`

But resulting `step_sem` is broadcast over all T positions (`[B,1,1]` added to `[B,T,1]` K tensors).
This can dilute or misalign effect.

---

## P1 - Single-layer bottleneck (layer 3 only by default)
Default probe layers set to only layer 3:
- `src/models/precision_transformer_semantic.py:42`

If layer-specific semantics vary by domain (WikiText-SP vs ShiftMix), this limits reachable gains.

---

## P2 - Online basis update may add instability across domains
Basis is updated during forward path:
- `_update_local_bases(...)` called inside semantic forward.
- This can introduce non-stationary control behavior at inference.

Observed quick check suggests dataset-dependent sign changes in mean gain with/without live basis updates (small sample), so this is plausible but secondary.

---

## Why Huge Results Are Not Showing
Given current implementation:
1. Online objective differs from intended objective (B=1 fallback).
2. Control variable is gain modulation, not direct solved residual write.
3. Intervention magnitude changes confidence more than argmax outputs.
4. Layer coverage is narrow.

These four together explain "signal exists" but "small realized correctness gains."

---

## Recommended Fix Order (High Confidence)
1. Remove B=1 objective mismatch:
   - Use a B=1-safe MI surrogate (or sliding-context mini-batch) so runtime objective is consistent.
2. Replace thresholded gradient step with solved `K*` from `S(K)=DeltaI-beta*DeltaKL` (two-sided probe + Newton + KL clip).
3. Apply solved step as direct semantic residual intervention (`P_sem u`) rather than only K gain modulation.
4. Extend beyond fixed layer 3 (at least {2,3} with per-layer trust gating).
5. Re-run online correctness audit and require:
   - clear increase in argmax flip-to-correct events
   - improvement rate well above baseline noise
   - consistent gains on both WikiText-SP and ShiftMix.

---

## Evidence Files
- `outputs/nll_vs_correctness_audit_20260217.json`
- `outputs/online_signal_vs_correctness_20260217.json`
- `outputs/semantic_signal_activation_audit_wikitext_sp_20260217.json`
- `outputs/semantic_signal_activation_audit_shiftmix_20260217.json`
- `outputs/semantic_signal_higher_order_audit_20260217.json`
- `outputs/semantic_signal_gain_accuracy_audit_20260217.json`
- `continuation3.md`
- `continuation4.md`
