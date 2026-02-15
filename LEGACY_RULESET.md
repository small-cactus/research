# Legacy ruleset (archived, inactive)

This file preserves prior instructions that are no longer active. Do not use for current work.

## agents.md (archived)
Rules:

Read `NEW_DIRECTION.md` first. It describes the new research direction (attribution + calibration) and the core baseline block.
Follow `NEXT_STEPS.md` for your tasks, stay on track. If you get lost, read `notes5.md` for context.

`notes5.md` is the current state and operational guide (secondary to this file). Other notes files are reference only.

All baseline workflow docs live in one place:
- `BASELINE_WORKFLOW.md` (single-page “how to run baselines”)
- `configs/baseline_manifest.json` (dataset aliases + checkpoint dirs)
- `configs/dataset_aliases.json` (paper synthetic vs new synthetic shifted)
- `outputs/baselines/baseline_hashes.json` (checkpoint hashes from `scripts/pin_baselines.py`)
- `RUN_LOG_TEMPLATE.md` (consistent run documentation)

Prefer the manifest-driven tools:
- `scripts/run_eval_suite.py` for baseline block
- `scripts/pin_baselines.py` to freeze hashes
- `scripts/describe_dataset.py` to print dataset alias mapping

Do not retrain or re-eval unless explicitly required by `NEXT_STEPS.md` or the user asks for it.

Do not modify files unless needed to complete a research task or fix a bug.
Never ask for permission to modify files. Do not delete any files or directories unless explicitly told to, or if you just created them.
You may revert changes if mistakes are made; keep backups if reverting.

Do not stop early. Continue through all tasks in `NEXT_STEPS.md` sequentially. Only end your turn when all tasks are completed and documented.

Do not ask for help; the user is not available to assist.

## NEW_DIRECTION.md (archived)
## Research pipeline for self diagnosed adaptation in the Hybrid Precision Transformer

### 1) What I researched and what it indicates

I reviewed your overview of experiments and the implemented model families. The architecture uses a predictive processing control loop that computes a per token gain `Kt ∈ [0,1]` to fuse a fresh sublayer update `ut` with a top down predicted update `ût`, driven by an error energy sequence. 

I found 2 stable empirical facts in the results:

* When a shift perturbs internal dynamics so that mismatch energy `εt = ut − ût` rises, internal mismatch driven control can work very well on the paper aligned synthetic benchmark.  
* When a shift is primarily visible at the output mapping, token NLL deviation is aligned and token gated control activates and improves loss on Opportunity shifted, while internal mismatch stays flat.  

I also found a consistent failure pattern:

* Token surprise is not universally reliable and can be structurally high in some domains like Maestro, so driving the controller directly with token surprise can inject volatility and degrade results. 
* Hybrid mixing and multiple “more correct” hybrid refinements did not transfer across real world corpora, implying the missing piece is error attribution and calibration, not just adding channels or granularity.  

This indicates the next phase should treat the work as an attribution plus calibration pipeline: measure which error mode is active, normalize it, then route it into an appropriate control action, rather than linearly mixing signals into 1 energy stream. 

---

### 2) Setup rules before running new tests

1. Pin comparability

* Freeze dataset aliases and explicitly label paper synthetic vs new synthetic shifted tokens, since the overview notes alias changes and checkpoint updates can flip apparent metrics. 

2. Freeze baselines

* Record the exact baseline checkpoint hashes and confirm they are identical across runs. 

3. Standardize logging

* Every run logs the same traces for `z2`, `c`, `K`, plus token NLL and any gate signals used, because this is how you diagnose “right channel vs wrong channel” cases.  

---

### 3) Baseline evaluation block to repeat for every dataset

Run the following 4 configs first on each dataset family (paper synthetic, new synthetic shifted tokens, Opportunity shifted, shiftmix, WikiText2 SP, Maestro). 

1. Standard transformer baseline
2. Internal precision mismatch energy baseline
3. Token gated precision baseline
4. Current best hybrid baseline

For each, log:

* Loss, perplexity or domain metric
* Trace histograms for `z2`, `c`, `K`
* “Trigger rate” style stats: fraction of tokens where `K` is above key thresholds you choose
* Correlation diagnostics: per sequence correlation between each error proxy and NLL, plus time lag correlation (proxy leads or lags NLL spikes)

Stop here and write a short run summary before adding any new feature flags.

---

### 4) Optional off by default flags to implement and test

Below are changes to add as optional flags, default off. You do not have to run them in a specific order. After each test, log results, compare to the baseline block, then decide what to run next.

#### A) Energy channel options (what drives `z2,c,K`)

The overview explicitly motivates that mismatch and token NLL each align with different failure modes, and that additional distinct error levels are a likely open direction. 

Add energy sources as mutually selectable flags:

* `--energy_internal_mismatch`
* `--energy_token_nll_dev`
* `--energy_cross_layer_disagree` (internal disagreement proxy, computed from early vs late readouts)
* `--energy_state_transition_pred` (predict next state from current state, use prediction error)
* `--energy_attention_retrieval_anomaly` (attention entropy, head disagreement, QK stats)

#### B) Calibration and normalization options (make signals comparable and less noisy)

The experiments show that “normalizing channels” alone did not fix transfer, which implies you need richer calibration than scale matching. 

Add calibration flags:

* `--energy_norm=none|ema_zscore|robust_mad`
* `--energy_clip=p` (clip to a percentile or fixed bound)
* `--energy_context_baseline=off|token_type_bucket|position_bucket|local_entropy_bucket`
* `--energy_persistence_filters=off|fast_slow` (separate spike vs drift components before computing control features)

#### C) Mixing and attribution options (avoid blind linear mixing)

Your results show that mixing often dilutes the informative channel and adds variance, and the overview calls out attribution as the core difficulty. 

Add mixer and router flags:

* `--energy_mix=none|linear|gated|router_softmax`
* `--router_inputs=token,internal,cross_layer,transition,attention`
* `--router_temperature=x`
* `--router_hysteresis=off|on` (reduces mode flapping)
* `--router_min_dwell_steps=n` (forces mode persistence for stability)

#### D) Control action routing options (what the controller changes)

The current controller computes `K` from an error energy sequence, and a token derived gate `Gt` influences fusion indirectly through `Rt`.  

Add routing flags that decide where an error signal goes:

* `--ctrl_target=K_only|R_only|K_and_R`
* `--ctrl_policy=single_mode|noise_vs_volatility` (separate interpretations of error)
* `--ctrl_gate_injection=indirect_R_only|direct_K|both` (whether token style signals can move `K` directly or only via `R`)
* `--ctrl_sublayer_select=off|attn_only|mlp_only|per_sublayer` (keep, since it is useful instrumentation even if it was not sufficient by itself) 

#### E) Stability and safety constraints (prevent controller induced volatility)

Token surprise can inject volatility in some domains, so add guardrails to keep evaluation stable when a new proxy is noisy. 

* `--ctrl_K_slew_limit=delta` (max per token change)
* `--ctrl_K_bounds=min,max`
* `--ctrl_update_saturation=off|on`
* `--ctrl_warmup_steps=n` (do not adapt until controller has baseline stats)

#### F) Diagnostics and logging flags (make every run explainable)

* `--log_traces=on` (z2,c,K,R,Gt, chosen energy streams) 
* `--log_energy_hist=on` (per dataset distribution of each proxy)
* `--log_alignment=on` (proxy to NLL correlation, proxy lead lag stats)
* `--log_mode=on` (router selected mode timeline if router enabled)

---

### 5) Per test loop

For each enabled flag set:

1. Run the baseline evaluation block on the same dataset split and checkpoint.
2. Run the modified config with only 1 change group enabled at a time when possible.
3. Log results in the same template.
4. Answer 3 questions in the log before proceeding:

* Alignment: did the proxy activate when the model is wrong on this dataset?
* Calibration: is the activation sparse and meaningful or frequent and noisy?
* Interference: did adding it change `K` behavior in a way that correlates with better loss, or does it mostly add variance?

This loop matches the main convergence described in the overview: the problem is attribution and calibration, and controller designs likely need to treat different error modes differently rather than mixing them linearly. 

## NEXT_STEPS.md (archived)
# NEXT_STEPS.md

This file now reflects the NEW_DIRECTION: attribution + calibration first. The default instruction is **baseline evaluation + diagnostics**, not retraining.

Global constraints
- All changes are optional and off-by-default.
- Do not retrain or re-eval unless explicitly listed in the task below.
- Use the manifest-driven workflow and hash checks so results are reproducible.

Single source of truth (read first if unsure)
- `NEW_DIRECTION.md`
- `BASELINE_WORKFLOW.md`
- `configs/baseline_manifest.json`
- `configs/dataset_aliases.json`
- `outputs/baselines/baseline_hashes.json`
- `RUN_LOG_TEMPLATE.md`

Task order (do not skip; continue until complete)

0) **Baseline infrastructure sanity (no training/eval required)**
   - Verify baseline manifest exists and points to correct dataset aliases.
   - Ensure hash file exists at `outputs/baselines/baseline_hashes.json` (created by `scripts/pin_baselines.py`).
   - If missing, run the pin script (this is a “baseline prep” task, not research).
   - Notes file: `notes5.md` (update “Baseline status” section).

1) **Baseline evaluation block (only if requested explicitly)**
   - Use `scripts/run_eval_suite.py` with `--strict` and `--baseline_manifest outputs/baselines/baseline_hashes.json`.
   - Log diagnostics with `--log_dir outputs/diagnostics --log_traces --log_energy_hist --log_alignment`.
   - Write a run summary using `RUN_LOG_TEMPLATE.md`.

2) **Attribution-focused tests (no retraining unless specified)**
   - Use flags that change energy calibration/guardrails only:
     - `--energy_norm`, `--energy_clip`, `--energy_persistence_filters`
     - `--ctrl_K_slew_limit`, `--ctrl_K_bounds`, `--ctrl_warmup_steps`
   - Each change is isolated and compared to baseline in the run log.

3) **Future work (explicitly requires retraining)**
   - Only start if the user says “complete research tasks” AND explicitly allows retraining.
   - Use the archived task list from prior work (notes6–notes13) as a reference.

## notes5.md (archived)
# notes5.md (Current State + New Direction Index)

This file is the operational index for the new direction: **attribution + calibration first**. It links all baseline infrastructure and clarifies dataset aliases to avoid accidental mismatches.

## 0) One‑page workflow (start here)
- `BASELINE_WORKFLOW.md` — the full baseline workflow in one place.
- `RUN_LOG_TEMPLATE.md` — how to document each run.

## 1) Baseline pinning + dataset aliasing
Single source of truth:
- `configs/baseline_manifest.json` — dataset aliases, checkpoint dirs, hybrid templates.
- `configs/dataset_aliases.json` — explicit “paper synthetic” vs “new synthetic tokens”.
- `outputs/baselines/baseline_hashes.json` — SHA256 hashes from `scripts/pin_baselines.py`.

Scripts:
- `scripts/pin_baselines.py` — pin hashes.
- `scripts/run_eval_suite.py` — baseline block (manifest‑driven).
- `scripts/describe_dataset.py` — print dataset alias mapping.

**Important alias distinction**
- **paper_synthetic_shifted** = `test_shifted` (root `data/test_shifted.bin`).
- **synthetic_shifted_tokens** = `synthetic_shifted_test` (`data/synthetic_shifted_tokens/test.bin`).
Do not compare these interchangeably.

## 2) Environment quick facts
- OS: Windows (PowerShell). Root: `C:\Users\antma\OneDrive\Desktop\research`.
- Python: 3.11 used for training/eval.
- Training timeouts do **not** stop running processes.

### Process cleanup workflow (important)
- Check running `train.py`:
  - `Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python' -and $_.CommandLine -match 'train.py' } | Select-Object ProcessId, Name, CommandLine`
- Kill by PID:
  - `Stop-Process -Id <PID> -Force`

## 3) Project structure essentials
- Data:
  - `data/realworld/maestro_tokens`
  - `data/realworld/wikitext2_sp_tokens`
  - `data/realworld/shiftmix_wt2_ptb`
  - `data/realworld/opportunity_tokens`
  - `data/realworld/opportunity_shifted_tokens`
  - `data/synthetic_shifted_tokens`
  - `data/test_shifted.bin` (paper synthetic)
- Models:
  - `src/models/precision_transformer_internal.py`
  - `src/models/precision_transformer_token_gate.py`
  - `src/models/precision_transformer_hybrid_gate.py`
- Tools:
  - `scripts/evaluate.py` (now logs hashes, dataset alias, diagnostics)
  - `scripts/train.py` (energy + safety flags are off by default)

## 4) Baseline checkpoint dirs (canonical)
- Maestro: `outputs/checkpoints/maestro_v1`, `outputs/checkpoints/maestro_token_v1`
- Wikitext2 SP / Shiftmix: `outputs/checkpoints/wikitext2_sp_v1`, `outputs/checkpoints/wikitext2_sp_token_v1`
- Opportunity: `outputs/checkpoints/opportunity_v1`, `outputs/checkpoints/opportunity_token`
- Synthetic: `outputs/checkpoints/seed_1337`, `outputs/checkpoints/precision_token_synth`

## 5) Eval defaults
- `--dataset` auto‑maps data_dir/data_file/vocab_size.
- Precision models skip CUDA graphs in eval.
- `evaluate.py` auto‑overrides vocab_size from checkpoint weights when needed.

## 6) Known repeated errors
1) Training keeps running after timeout → manually kill process by PID.
2) Checkpoint vocab mismatch during eval → auto‑overridden (warns in stderr).

## 7) Prior notes index
- `note.md`, `notes2.md`, `notes3.md`, `notes4.md`: historical results and context.
- `notes6.md`–`notes13.md`: experiment logs (older hybrid tests).

## 8) Baseline status (fill in as needed)
- Baseline hashes pinned: `outputs/baselines/baseline_hashes.json` (should exist).
- Latest baseline eval block: (fill when run).

## BASELINE_WORKFLOW.md (archived)
# Baseline Workflow (Pin + Eval + Logs)

This workflow is designed to make baseline runs reproducible, easy to audit, and hard to complete incorrectly.

## 1) Dataset alias pinning
- Paper-aligned synthetic: `test_shifted` (root `data/test_shifted.bin`).
- New synthetic shifted tokens: `synthetic_shifted_test` (in `data/synthetic_shifted_tokens/`).

Dataset aliases are captured in `configs/baseline_manifest.json` and `configs/dataset_aliases.json`.

## 2) Freeze baseline checkpoints
Run once after verifying checkpoints are correct:

```powershell
python scripts\pin_baselines.py --manifest configs\baseline_manifest.json
```

This writes `outputs/baselines/baseline_hashes.json` with SHA256 for each baseline checkpoint.

## 3) Baseline evaluation block
Use `scripts/run_eval_suite.py` to evaluate the 4 baseline configs per dataset:

```powershell
python scripts\run_eval_suite.py --variant v1 --out outputs\evals\baseline_v1.json --baseline_manifest outputs\baselines\baseline_hashes.json --strict
```

- `--variant v1` is only used for the hybrid checkpoint template.
- `--strict` fails fast if any checkpoint is missing.
- Add `--datasets paper_synthetic_shifted,synthetic_shifted_test` to explicitly compare the two synthetic regimes.

## 4) Diagnostics logging
Pass logging flags to `evaluate.py` to capture traces, histograms, and alignment stats.

Example:
```powershell
python scripts\evaluate.py --dataset shiftmix_test --model_type precision_token --checkpoint_dir outputs\checkpoints\wikitext2_sp_token_v1 --baseline_manifest outputs\baselines\baseline_hashes.json --log_dir outputs\diagnostics --log_traces --log_energy_hist --log_alignment
```

This adds:
- `dataset_alias`, `data_path`, and `checkpoint_sha256` to JSON
- `diagnostics_path` that points to a JSON log with histograms, alignment, triggers, and trace snippets

## 5) Document each run
Use `RUN_LOG_TEMPLATE.md` to capture alignment, calibration, and interference notes.

## RUN_LOG_TEMPLATE.md (archived)
# Run Log

## Run metadata
- Date/time:
- Dataset alias:
- Dataset arg:
- Data path:
- Model type:
- Checkpoint dir:
- Checkpoint sha256:
- Baseline hash match:
- Flags:

## Metrics
- Loss / PPL:
- Adaptation delta:
- Mean K / Mean R:
- Trigger rates (K > thresholds):

## Alignment
- Proxy vs NLL correlation (spearman):
- Best lead/lag (lag, corr):

## Calibration
- Histograms (z2 / c / K / NLL):
- Trace snippets (z2 / c / K / NLL / G):

## Conclusions
- Alignment (did proxy activate when model was wrong?):
- Calibration (sparse + meaningful vs noisy):
- Interference (did it change K behavior to improve loss or add variance?):

## Next actions
- Next flag to test:
- Rationale:
