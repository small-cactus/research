# Continuation 3 - Report1/2/3 Deep Pass (No Retrain) - 2026-02-17

## Goal
Identify the single most probable semantic-control change that works under:
- no parameter updates
- no ground-truth at runtime
- minimal extra compute

## Reports synthesis
- `report2.md` and `report3.md` converge on trust-region, belief-only control.
- Core update form:
  - Project semantic component: `u_sem = P_sem u`
  - Apply controlled write: `h <- h + c_t * K* * u_sem`
  - Pick `K*` by maximizing belief objective:
    - `S(K) = DeltaI(K) - beta * DeltaKL(K)`
    - use two-sided probe around 0 and Newton step, then KL clip

## Current code mismatch (important)
- Current semantic controller in `src/models/precision_transformer_semantic.py`:
  - finite-difference slope probe around `K` (`semantic_probe_delta`)
  - threshold deadzone (`semantic_slope_tau`)
  - tiny gradient step (`semantic_k_alpha`)
  - often returns zero effective step
- Actuation path is via `k_override` in fusion (`src/models/precision_transformer_internal.py`), not direct solved `K*` from objective maximization each step.

## Tiny no-retrain probe (existing semantic checkpoint)
Checkpoint:
- `outputs/checkpoints/wikitext2_sp_sem_mikl_full/precision_semantic_best.pt`
Data:
- `data/realworld/wikitext2_sp_tokens/val.bin`

Test:
- Evaluate `S(K)=DeltaI-beta*DeltaKL` over `K in {-0.30,...,+0.30}`
- Compare best grid `K` vs current slope-step `K`

Findings (8 batches, layer 3):
- Best `K` was nonzero in every batch (mostly +0.2 to +0.3; one -0.1, one -0.05)
- Current slope-step gave `K=0.0` in 8/8 batches
- Mean objective gap (`best_S - slope_step_S`) = `0.001470`
- Median gap = `0.001163`

Single-batch detail:
- best grid `K=+0.30`, `S=+1.6407e-03`
- current step `K=0.0`, `S~0`
- If deadzone removed, eta-step still tiny (`K~+0.0026`, `S~3.36e-05`)
- Newton from the same probes gives `K~+0.2575`, `S~1.679e-03` (near grid best)

## Most probable fix
Replace thresholded slope-descent step with direct solve of `K*` from report3:
1. Probe `S(-K0), S(0), S(+K0)` (already compatible with current probing infra)
2. Compute `g,h` and Newton `K*=-g/h` if `h<0`, else `0`
3. Clip `K*` by KL trust-region
4. Apply `h <- h + c_t * K* * P_sem u` (or equivalent semantic-only fusion delta)

Expected effect:
- eliminates systematic under-actuation (current deadzone + tiny eta)
- keeps no-GT, no-train constraint
- keeps runtime low (3 probes, optional interval)
