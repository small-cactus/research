# Precision Transformer: Real vs Synthetic Shift Findings

Date: 2026-01-28

## Objective
Find a real-world dataset where the Precision Transformer’s adaptive mechanism outperforms a standard transformer (as it does on synthetic normal→shifted). Diagnose why it fails on real data.

## Key Observations
1. **Precision adapts only to internal update error**, not to NLL directly.
   - The controller uses `e(t) = ||u - u_hat||^2` (per sublayer), then computes `z2`, `c`, `K`, `R`.
   - If `u_hat ≈ u`, then `z2/c/K` stay flat, regardless of NLL spikes.

2. **Real data shifts raise NLL but not internal update error.**
   - Opportunity shifted: NLL jumps at change points, but `z2/c/K` remain flat.
   - This means the shift is mostly visible at the **token mapping/output head**, not in internal layer update dynamics.

3. **Synthetic normal→shifted produces sharp internal regime breaks.**
   - Synthetic data has clean regimes (repeats vs noise), so internal update mismatch spikes.
   - Precision gains there are due to internal dynamics shifts, not because of output-level surprise.

## What We Tried
### Datasets
- **Opportunity sensor tokens** (no step token): real data with within-block shifts.
- **Opportunity shifted**: within-block splices of train→val/test.
- **Synthetic shifted**: within-block splices of normal→shifted synthetic.

### Diagnostics Added
Printed per-change-point stats (window=5 tokens):
- NLL pre/at/post
- Precision: z2/c/K/R pre/at/post
- Standard: entropy pre/at/post
These are also stored in JSON under `change_stats`.

### Gate Signal Experiments (Precision)
We tried multiple internal signals to drive adaptation:
- **always_on gate**: forced G=1 everywhere.
- **delta_e raw** (anchored surprise).
- **abs_diff**: |delta - EMA(delta)|.
- **sq_diff**: (delta - EMA(delta))^2.
- **entropy**: entropy of gate-head distribution.
- **nll_diff**: |NLL - EMA(NLL)| (two-pass eval, gate_override).

## Results Summary
### Opportunity Shifted (real)
- NLL spikes strongly at boundary, but:
  - `z2`, `c`, `K` remain flat or *decrease*.
  - Gate changes (always_on / delta variants / nll_diff) **did not create spikes**.
  - Some variants saturated `c` at ~1.0 (no selectivity).

### Synthetic Shifted
- NLL spikes strongly, and precision beats standard on loss.
- However, even here `z2/c/K` remain mostly flat with the current internal signal, suggesting the *gain* is not responding sharply to the boundary; precision gains may be due to static architectural differences (u_hat fusion) rather than adaptive gating.

## Interpretation
**The adaptive controller is watching the wrong channel for real data.**
Real shifts often change the **token mapping** (output distribution) without changing **internal update dynamics** (`u - u_hat`). As a result:
- NLL spikes at change points,
- but `e(t)` does not spike,
- so `z2/c/K` stay flat and no adaptation occurs.

## Most Likely Root Cause
The controller’s surprise signal is tied to *internal update prediction error*, not *token-level surprise*. Real-world shifts can be largely output-level while internal dynamics remain stable. This decouples NLL spikes from the controller signal.

## Conclusion
Current architecture: **adapts only when internal update mismatch spikes**.  
Real data: **spikes NLL but not internal mismatch**, so adaptation never engages.
