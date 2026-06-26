# Continuation 4 - Signal Accuracy / Activation Audit (No Retrain) - 2026-02-17

## Request addressed
User asked for:
- how accurate the semantic signal is
- when / where / how it activates
- why it behaves this way

## Artifacts created
- `outputs/semantic_signal_activation_audit_wikitext_sp_20260217.json`
- `outputs/semantic_signal_activation_audit_shiftmix_20260217.json`
- `outputs/semantic_signal_higher_order_audit_20260217.json`
- `outputs/semantic_signal_gain_accuracy_audit_20260217.json`

## Core findings

### 1) Where adaptation activates
- Adaptation updates are effectively only at layer 3 in current default config.
- Evidence:
  - `semantic_probe_layers` default is `"3"` in semantic config.
  - `k_sem_delta_abs_mean` is nonzero only for layer 3 in audits.
  - Layers 0/1/2 show `k_sem_delta_abs_mean ~= 0`.

### 2) How it activates
- Activation path:
  1. finite-difference probe around `K` (`+/- semantic_probe_delta`)
  2. compute slope of objective wrt K
  3. trust gate: activate only if `|slope| >= semantic_slope_tau`
  4. step: `step = -eta * slope`, clipped
  5. apply via `k_override` on semantic component in fusion
- In batch-1 runs, leverage gate is always on (`lev_frac ~= 1.0`), so trust gate dominates.

### 3) When it activates (empirical)
- On 40-45 step audits:
  - WikiText-SP val: layer3 active mean ~0.825-0.844
  - ShiftMix val: layer3 active mean ~0.775-0.778
- So the controller is active most of the time, not sparse "only when wrong".

### 4) Signal accuracy vs actual gain (most important)
- Measured directly with same-step baseline vs adapted NLL:
  - `gain = NLL_baseline - NLL_adapted`
  - positive gain means adaptation helped
- Over 25 steps:
  - WikiText-SP val:
    - mean gain `+2.1e-05` (near zero)
    - improve rate `0.56`
    - predictive quality:
      - active AUC ~`0.53` (near random)
      - slope/k_delta AUC ~`0.73` (usable)
  - ShiftMix val:
    - mean gain `+5.0e-05` (near zero)
    - improve rate `0.56`
    - predictive quality:
      - active/slope/k_delta AUC ~`0.48-0.53` (near random)
      - meaning score AUC ~`0.61` (weak)

Interpretation:
- activation *exists*, but average realized gain is tiny;
- signal quality is dataset-dependent and degrades on ShiftMix.

### 5) Critical higher-order issue: batch-size objective regime mismatch
- In `mi_kl` mode:
  - if batch size > 1: true MI-KL objective used
  - if batch size = 1: code falls back to pseudo-target objective
- This means inference-time behavior (`B=1`) is not optimizing the same objective as multi-sample eval/probing.

Empirical check (12-step probe, no retrain):
- WikiText-SP:
  - B=1: active ~0.917, slope_abs ~0.114
  - B=4/8/16: active ~0.042/0.125/0.120, slope_abs ~0.006/0.011/0.010
- ShiftMix:
  - B=1: active ~0.833, slope_abs ~0.137
  - B=4/8/16: active ~0.021/0.156/0.198, slope_abs ~0.005/0.012/0.015

Interpretation:
- Same model, same config, different batch size -> different control regime.
- This strongly explains instability and why "it knows wrongness but pokes wrong".

## What we now know precisely
- The semantic signal is not fundamentally dead.
- The current adaptation policy is mis-specified for robust gains:
  - broad activation, weak gain
  - objective mismatch between B=1 and B>1
  - single-layer control bottleneck (layer 3 only)
  - thresholded slope policy can under/over-actuate depending on batch regime
