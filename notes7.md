# notes7.md

## Pre-task state (2026-01-28 04:57:22)
- Repo: C:\\Users\\antma\\OneDrive\\Desktop\\research
- Branch/status: ## main...origin/main
- Baseline summary: see notes5.md (hybrid wins on shiftmix but loses on maestro/opportunity_shifted).
- Checkpoints: existing outputs/checkpoints/* as in notes5.md.
- Task: Per-layer internal energy instead of layer-0 reuse.


## Post-task results
### Training runs
- Flags: `--pp_hybrid_true_internal --pp_hybrid_per_layer_internal` (1+2 permutation).
- Synthetic (normal): `outputs/checkpoints/synth_hybrid_t2/precision_hybrid_best.pt`
- Maestro: `outputs/checkpoints/maestro_hybrid_t2/precision_hybrid_best.pt`
- WikiText2-SP: `outputs/checkpoints/wikitext2_sp_hybrid_t2/precision_hybrid_best.pt`
- Opportunity: `outputs/checkpoints/opportunity_hybrid_t2/precision_hybrid_best.pt`

### Eval summary (test splits)
- Maestro: standard 3.0161/20.41, precision 3.0487/21.09, token 3.0625/21.38, **hybrid 3.0888/21.95**
- WikiText2-SP: standard 3.6491/38.44, precision 3.7149/41.05, token 3.6921/40.13, **hybrid 3.7207/41.29**
- Shiftmix: standard 5.0219/151.70, precision 5.0347/153.65, token 5.0185/151.18, **hybrid 5.0471/155.57**
- Opportunity (non-shifted): standard 0.1816/1.20, precision 0.1808/1.20, token 0.1798/1.20, **hybrid 0.1803/1.20**
- Opportunity shifted: standard 0.7893/2.20, precision 0.7775/2.18, token 0.7534/2.12, **hybrid 0.7861/2.19**
- Synthetic shifted: standard 6.7200/828.80, precision 8.2150/3696.06, token 3.2563/25.95, **hybrid 3.2135/24.87**

### Notes
- Per-layer internal energy (with true internal) remains worse than token/standard on real-world datasets; synthetic shifted improves slightly vs task1 but not enough to justify combining downstream.
- Results source: `outputs/evals/task2.json`.
