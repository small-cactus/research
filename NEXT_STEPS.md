# NEXT_STEPS.md

All tests should be implemented with optional, off-by-default flags. Only promote a change to default behavior if it is proven better across all data types and against all other models.
Research goal: improve the hybrid transformer across all datasets relative to standard, precision, and precision_token, without retraining models that are already trained.
Training cadence note: precision-family models reach near-standard training loss around ~20 minutes; full convergence usually finishes in ~25-30 minutes. Running 30 minutes is allowed but not required if loss clearly plateaus by ~20 minutes.

Additional iteration/testing guidance:
- When a change is purely experimental, gate it behind a flag and document the default value and expected effect.
- Avoid re-running full training when a targeted eval or ablation can answer the question.
- Keep new signals comparable by logging their scale (mean/median/EMA) so mixing weights are interpretable.

Research tasks (each is a theoretical test; first step is #1; notes start at #6)
Definition of done for each test:
- If training is required, train until finished or mostly converged (about 20 minutes; up to 30 if needed).
- Run evals for all model types on all datasets.
- Write a detailed notes#.md for that step (notes live only in that file).

Permutation policy (inferred from task descriptions):
- Only test permutations for changes that are directly coupled. Inferred couplings:
  - Tasks 1, 2, and 5 are a chain (true internal energy -> per-layer -> per-sublayer). Test permutations within this chain (1 alone; 1+2; 1+5; 1+2+5).
  - Tasks 6 and 7 are alternatives for token-proxy alignment; do not combine them together.
- For unrelated tasks, test each change alone first. Only combine with task 1 if task 1 is clearly better across all datasets (still off by default unless it wins everywhere).
- Researcher override: if results feel slightly better and the change appears stable, you may keep it on for subsequent tasks, even if it does not strictly win every dataset, as long as this is documented in the corresponding notes#.md.

1) Test: True internal mismatch energy (no proxy-on-proxy)
Theory: Using actual internal mismatch energy e_int = mean((u_t - u_hat_t)^2) per block/sublayer will improve hybrid generalization across all datasets compared to the current proxy-derived internal term.
Change: Implement e_int inside each sublayer; do not use delta-based e when use_delta_e=True for the internal channel.
Retraining: Required (changes core training dynamics).
Notes file: notes6.md

2) Test: Per-layer internal energy instead of layer-0 reuse
Theory: Layer-specific internal energies e_{l,t}_int will improve hybrid performance and stability vs reusing layer0 signals.
Change: Build per-layer energy and feed each layer's scan with its own e_{l,t}_hyb (token proxy can remain shared).
Retraining: Required.
Notes file: notes7.md

3) Test: Separate gate vs energy roles (no double-counting)
Theory: Using token surprise only for G_t (plasticity) while using e_hyb solely for z2/c/Q/P/K reduces scaling conflicts and improves cross-domain performance.
Change: Decouple gate from energy; ensure token proxy is not used as both.
Retraining: Required.
Notes file: notes8.md

4) Test: Normalize internal and token channels before mixing
Theory: Per-sequence normalization of e_int and e_nll (EMA/mean/median) stabilizes mixing weights and improves transfer across datasets.
Change: Add normalization to both channels prior to mixing.
Retraining: Required.
Notes file: notes9.md

5) Test: Per-sublayer hybrid energy (attn vs MLP)
Theory: Separate e_hyb,attn and e_hyb,mlp lets the controller downweight only the misbehaving sublayer and improves robustness.
Change: Compute and apply separate hybrid energies per sublayer.
Retraining: Required.
Notes file: notes10.md

6) Test: One-pass token proxy for hybrid (reduce two-pass mismatch)
Theory: A one-pass token proxy (anchored head) reduces mismatch between gating and controlled forward, improving stability and performance.
Change: Replace default two-pass NLL gate with a one-pass proxy. Two-pass remains an optional evaluation-only check.
Retraining: Required.
Notes file: notes11.md

7) Test: Two-pass NLL alignment (if two-pass retained)
Theory: Aligning token proxy with logits from the controlled pass removes inconsistency and may improve hybrid behavior without architecture changes.
Change: Compute token proxy from logits consistent with the controlled forward (frozen or in-pass recompute).
Retraining: Required.
Notes file: notes12.md

8) Test: Gate fusion directly (immediate trust modulation)
Theory: Applying token surprise directly to K or fusion (e.g., K' = K * G_tilde) lets the model react immediately to surprise and improves adaptation on shifts.
Change: Add optional gating to K or fusion, default off.
Retraining: Required.
Notes file: notes13.md
