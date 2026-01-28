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
