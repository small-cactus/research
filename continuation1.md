# Continuation 1 (2026-02-17 00:42:16)

## Objective and Method (Reports 1/2/3 aligned)
- Implemented no-ground-truth semantic control objective `mi_kl` in `src/models/precision_transformer_semantic.py`.
- Objective used during probe: minimize `L = -KL(p || p_bar) + lambda * KL(p || p0)` on last-token beliefs (no labels at runtime).
- Added probe mini-batching (`semantic_probe_batch_size`) to reduce runtime probe cost.
- Added checkpoint remapping so semantic wrapper can initialize from precision checkpoints (`remap_state_dict_for_model`).
- Added fast semantic eval CUDA-graph path when `--sem_probe_disable` in `scripts/evaluate.py`.

## Main Training Runs (WikiText-SP only)
- Semantic warmup run: `outputs/checkpoints/wikitext2_sp_sem_mikl_r1/precision_semantic_best.pt` (400 iters).
- Semantic full run: `outputs/checkpoints/wikitext2_sp_sem_mikl_full/precision_semantic_best.pt` (1500 iters).
- Standard continuation run: `outputs/checkpoints/wikitext2_sp_std_full_20260217_fromv1/standard_best.pt` (1500 iters).
- Precision continuation run: `outputs/checkpoints/wikitext2_sp_prec_full_20260217/precision_best.pt` (1500 iters).

## Final Eval Snapshot (120 fast-eval steps, compiled)
| Model | WikiText-SP val loss | WikiText-SP test loss | ShiftMix test loss | Avg step time (s) |
|---|---:|---:|---:|---:|
| Standard | 3.3119 | 3.3680 | 5.0096 | 0.0025 |
| Precision | 3.4120 | 3.4270 | 4.9971 | 0.0038 |
| Semantic (mi_kl, no-probe infer) | 3.3960 | 3.4068 | 4.9959 | 0.0019 |

Notes: semantic is now in the same loss band on WikiText-SP and competitive on ShiftMix, while keeping fast inference by disabling probe at eval (weights already adapted during training).

## ShiftMix Dataset Check
- Unique ShiftMix tokens unseen in WikiText-SP train: 45
- Mass of those unseen tokens in ShiftMix test stream: 0.006108
- Unique ShiftMix tokens unseen in both WikiText-SP train and PTB-SP train: 0
- Conclusion: not a true OOV/vocab-corruption problem; main issue is domain/boundary shift.
- NLL probe (standard on ShiftMix): all=4.8542, WT segments=3.8433, PTB segments=5.8651, boundary tokens=10.6977, non-boundary=4.7615

## No-GT Semantic Benchmark Re-run
- WikiText-SP benchmark: winner=`pca_subspace`, no-GT winner=`pca_update`, successful_no_gt=True
- ShiftMix benchmark: winner=`pca_subspace`, no-GT winner=`pca_subspace`, successful_no_gt=True
- Current fullstd reruns favored PCA-subspace by no-GT criteria (previous runs in reports had RPCA variants winning in some settings).

## Files Changed This Continuation
- `src/models/precision_transformer_semantic.py`
- `src/utils/checkpoints.py`
- `scripts/train.py`
- `scripts/evaluate.py`
