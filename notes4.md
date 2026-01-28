# notes4.md

Hybrid model follow-up (precision_hybrid) with no retraining of other models.

## Safety / run control
- Any timed-out training was explicitly terminated after confirming the process was still running.
- Hybrid checkpoints were produced before termination and used for evaluation.

## Checkpoints used
- shiftmix: `outputs/checkpoints/wikitext2_sp_hybrid_v1/precision_hybrid_best.pt`
- opportunity: `outputs/checkpoints/opportunity_hybrid_v1/precision_hybrid_best.pt`
- maestro: `outputs/checkpoints/maestro_hybrid_v1/precision_hybrid_best.pt`

## Hybrid results (default config, no weight sweeps)

### Shiftmix (wikitext2+ptb mixture)
- precision_hybrid: loss **4.7934**, PPL **120.71**
  - JSON: loss_start 4.8650, loss_end 4.8976, adaptation_delta -0.0327
- Baselines from prior runs:
  - standard: loss 5.0219, PPL 151.70
  - precision: loss 5.0347, PPL 153.65
  - precision_token: loss 5.0683, PPL 158.90

**Interpretation:** hybrid is clearly better on shiftmix than all previously tested models, with a large PPL drop. It also shows near-zero adaptation_delta, suggesting the gain is not from fast within-sequence adaptation, but from the learned dynamics of the hybrid gating itself.

### Opportunity (non-shifted)
- precision_hybrid: loss **0.2581**, PPL **1.2945**
  - loss_start 0.5160, loss_end 0.2206, adaptation_delta +0.2954
- Baselines (from earlier runs on Opportunity):
  - standard: loss 0.2852, PPL ~1.33
  - precision: loss 0.2919, PPL ~1.34

**Interpretation:** hybrid is marginally better on Opportunity (non?shifted), but the task remains too easy for strong separation; all models are near-ceiling.

### Opportunity (shifted)
- precision_hybrid: loss **0.8463**, PPL **2.33**
  - loss_start 0.8405, loss_end 1.2246, adaptation_delta -0.3841
- Baselines (shifted Opportunity):
  - standard: loss 0.7893, PPL 2.2
  - precision: loss 0.7775, PPL 2.2
  - precision_token: loss 0.7534, PPL 2.12

**Interpretation:** hybrid is worse than all other models on shifted Opportunity. Even though change-point stats show large NLL spikes, the hybrid gating does not convert that into lower loss here.

### Maestro (music)
- precision_hybrid: loss **3.4039**, PPL **30.08**
  - loss_start 3.5803, loss_end 3.4539, adaptation_delta +0.1265
- Baselines (maestro_test):
  - standard: loss 3.0161, PPL 20.41
  - precision: loss 3.0487, PPL 21.09
  - precision_token: loss 3.1977, PPL 24.48

**Interpretation:** hybrid is substantially worse than all other models on Maestro. The hybrid gating appears to hurt modeling of dense, structured musical token streams.

## Overall findings vs other trained models
- **Clear win:** shiftmix (hybrid best so far, much lower loss/PPL).
- **No win / worse:** Opportunity?shifted and Maestro (hybrid underperforms).
- **Marginal gain:** Opportunity non?shifted (slightly better but still near?ceiling).

## Notes / caveats
- Hybrid training runs were interrupted by timeout; checkpoints are partial. Despite this, shiftmix performance is already better than all prior models.
- The hybrid improvement seems most pronounced on datasets where domain mixture is strong but token distribution remains within the same global vocab (shiftmix). It does not transfer to Maestro or shifted Opportunity.

## Next investigative step candidates (not run)
- Train hybrid longer on shiftmix to verify gains hold or increase.
- Train hybrid on Maestro with longer uninterrupted run to see if loss gap closes.
- Evaluate hybrid on synthetic_shifted to see if it also improves the synthetic benchmark.
