# notes_td_wikitext.md

## Run overview
- Date: 2026-02-01
- Goal: train hybrid (internal + token + TD) from scratch and compare to standard on WikiText2 SP, ShiftMix, and WikiText2 (non-SP).
- Hybrid checkpoint: `outputs/hybrid_td/base/wikitext2_sp_td_full_small/precision_hybrid_best.pt`
- Standard checkpoint: `outputs/checkpoints/wikitext2_sp_v1/standard_best.pt`
- Hybrid config: d_model=256, n_layers=4, n_heads=8, w_internal=0.4, w_token=0.4, w_high=0.2, td_enabled, td_loss_weight=0.05.

Note: Hybrid training was started with `--normal` and stopped after a best checkpoint was written to proceed with eval. Results may be undertrained relative to a full 1500-iter run.

## Evaluation summary (loss / ppl / adaptation)

| Dataset | Hybrid loss | Hybrid ppl | Hybrid adapt | Standard loss | Standard ppl | Standard adapt |
|---|---:|---:|---:|---:|---:|---:|
| wikitext_sp_val | 4.0216 | 55.79 | 0.2806 | 3.7002 | 40.46 | 0.3580 |
| wikitext_sp_test | 3.9607 | 52.50 | 0.1358 | 3.6491 | 38.44 | 0.2421 |
| shiftmix_val | 4.7752 | 118.54 | -1.7517 | 4.6289 | 102.40 | -1.9961 |
| shiftmix_test | 5.1154 | 166.57 | -2.1500 | 5.0219 | 151.70 | -2.4286 |
| wikitext_val | 10.0709 | 23643.84 | -0.2301 | 10.8236 | 50191.35 | -0.1367 |
| wikitext_test | 10.0463 | 23071.31 | -0.1450 | 10.8005 | 49046.56 | -0.0040 |

## TD metrics (hybrid)
- TD mean ~0.0035–0.0039 across all evals.
- EBS mean ~0.011–0.012; MHP mean ~0.010–0.013.
- q_entropy mean ~3.459 (consistent across datasets).

## Interpretation
- Hybrid underperforms the standard baseline on WikiText2 SP and ShiftMix (higher loss / ppl), suggesting TD + hybrid mixing is not yet compensating for token/internal gating on in-domain text.
- Hybrid performs better than the standard baseline on WikiText2 (non-SP) by a large margin in perplexity, likely reflecting tokenization/domain mismatch where the hybrid controller provides some robustness.
- TD signal is extremely low and stable (near-zero TD mean), implying the high-level channel is not strongly activating; this may be due to short training or conservative TD weighting.

---

## Trained run (full --normal schedule) summary
- Checkpoint updated: `outputs/hybrid_td/base/wikitext2_sp_td_full_small/precision_hybrid_best.pt`
- Checkpoint sha256: `0aa551893d6e9ba249c75b50c14f7bf748f5699547bd355cc9bc0803e1232abc`

### Evaluation summary (trained hybrid vs standard)

| Dataset | Hybrid loss | Hybrid ppl | Hybrid adapt | Standard loss | Standard ppl | Standard adapt |
|---|---:|---:|---:|---:|---:|---:|
| wikitext_sp_val | 3.7656 | 43.19 | 0.3250 | 3.7002 | 40.46 | 0.3580 |
| wikitext_sp_test | 3.6924 | 40.14 | 0.1646 | 3.6491 | 38.44 | 0.2421 |
| shiftmix_val | 4.6292 | 102.43 | -1.8700 | 4.6289 | 102.40 | -1.9961 |
| shiftmix_test | 5.0099 | 149.89 | -2.3856 | 5.0219 | 151.70 | -2.4286 |
| wikitext_val | 10.9402 | 56398.41 | -0.3757 | 10.8236 | 50191.35 | -0.1367 |
| wikitext_test | 10.8924 | 53765.81 | -0.2280 | 10.8005 | 49046.56 | -0.0040 |

### TD metrics (trained hybrid)
- TD mean ~0.0048–0.0050 across evals.
- EBS mean ~0.020–0.021; MHP mean ~0.0022–0.0026.
- q_entropy mean ~3.452.

### Interpretation (trained run)
- Hybrid remains slightly worse than standard on in-domain WikiText2 SP, but the gap narrowed vs the earlier undertrained run.
- On ShiftMix, hybrid is essentially on par with standard (within noise); test loss is slightly better than standard.
- On non-SP WikiText2, hybrid is worse than standard, indicating the earlier improvement was an artifact of undertraining or checkpoint mismatch.
- TD signal is still small and not strongly discriminative; high-level channel likely needs stronger weighting or a dedicated TD pretraining phase to matter.

## Issues / fixes applied
- Fixed a bug in `scripts/train.py` where precision defaults referenced an undefined `PPConfig` (now uses `PPConfig_Internal`).
- Evaluation for the larger hybrid checkpoint initially failed due to mismatched d_model/n_layers; reran with matched hyperparameters.

## Next actions (if continuing)
- Let hybrid training finish the full `--normal` schedule and re-evaluate to see if the SP gap closes.
- Optionally sweep `td_loss_weight` and `w_high` to see if TD activates more strongly without destabilizing loss.
- If the goal is strict one-pass inference, avoid `pp_hybrid_one_pass_proxy` until TD is integrated into the same pass’s energy mix.

---

## Connected TD/router test run (2026-02-02)
- Checkpoint: `outputs/hybrid_td/base/wt2sp_td_connected/precision_hybrid_best.pt`
- Checkpoint sha256: `94393cb6d599e370fae40b946262b2674e3cb91128c2f58870ce1c9c26e15843`
- Eval tag: `hybrid_td_connected`

### Loss / PPL vs standard (`outputs/checkpoints/wikitext2_sp_v1/standard_best.pt`)

| Dataset | Hybrid loss | Standard loss | Δ loss (H-S) | Hybrid ppl | Standard ppl |
|---|---:|---:|---:|---:|---:|
| wikitext_sp_val | 3.4766 | 3.7002 | -0.2236 | 32.35 | 40.46 |
| wikitext_sp_test | 3.4364 | 3.6491 | -0.2126 | 31.08 | 38.44 |
| shiftmix_val | 4.5393 | 4.6289 | -0.0895 | 93.63 | 102.40 |
| shiftmix_test | 4.9428 | 5.0219 | -0.0791 | 140.16 | 151.70 |
| wikitext_val | 11.4908 | 10.8236 | +0.6672 | 97810.51 | 50191.35 |
| wikitext_test | 11.4064 | 10.8005 | +0.6059 | 89893.47 | 49046.56 |

### TD/router behavior (connected run)
- TD mean is no longer near-zero: ~0.111 to 0.129 across eval sets.
- TD max reaches ~0.65 to 0.76.
- Router strongly prefers high-level channel: `router_w_high_mean` ~0.898 to 0.913.
- Diagnostics files:
  - `outputs/hybrid_td/diagnostics/diag_hybrid_td_connected_precision_hybrid_wikitext_sp_val.json`
  - `outputs/hybrid_td/diagnostics/diag_hybrid_td_connected_precision_hybrid_wikitext_sp_test.json`
  - `outputs/hybrid_td/diagnostics/diag_hybrid_td_connected_precision_hybrid_shiftmix_val.json`
  - `outputs/hybrid_td/diagnostics/diag_hybrid_td_connected_precision_hybrid_shiftmix_test.json`
  - `outputs/hybrid_td/diagnostics/diag_hybrid_td_connected_precision_hybrid_wikitext_val.json`
  - `outputs/hybrid_td/diagnostics/diag_hybrid_td_connected_precision_hybrid_wikitext_test.json`
