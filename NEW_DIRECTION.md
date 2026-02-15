# NEW_DIRECTION.md

## Goal
Add a high-timescale internal signal that detects when the model's global interpretation of the stream changes unexpectedly, and route that into control without collapsing into token entropy.

This is implemented as a **Hybrid Trajectory Doubt** system with three coordinated channels:
1) Internal update mismatch (fast/local)
2) Token-level surprisal deviation (calibrated)
3) Higher-level predictor (Trajectory Doubt; slow structural)

## Trajectory Doubt (high-level predictor)
Trajectory Doubt combines two slow, event-step signals derived from a late residual stream.

**Component A: Event Belief Surprise (EBS)**
- Build a slow latent `s_t` from a projected residual stream `h_t` using an EMA updated every `k` tokens.
- Map `s_t` to an event belief distribution `q_t`.
- Predict the next belief from `q_{t-1}` using a learned prior `p_t`.
- `EBS_t = KL(q_t || p_t)`.

**Component B: Multi-Horizon Predictability (MHP)**
- Forecast `s_{t+Δ}` from `s_t` for multiple horizons (event steps, not tokens).
- `MHP_t = Σ_Δ w_Δ || s_{t} − g_Δ(s_{t-Δ}) ||²` (causal formulation using delayed prediction error).

**Trajectory Doubt score**
- `TD_raw = a * EBS_t + b * MHP_t`
- `TD = EMA(max(TD_raw − baseline, 0), τ_slow)`
- Also track `H(q_t)` as event-belief uncertainty.

The controller should react to persistent TD rather than single spikes.

## Training / Finetuning phases (no implementation steps here)
1) **Base model training**
   - Train the base transformer as usual.
   - Save the checkpoint and freeze it for the TD stages.

2) **Trajectory Doubt pretraining (freeze base)**
   - Run frozen base on training streams; collect the chosen residual state.
   - Train TD components (Proj, event head, prior, horizon predictors) with:
     - Stability loss: keep `q_t` stable within short windows.
     - Predictiveness loss: improve multi-horizon forecast error for `s`.

3) **Hybrid finetuning**
   - Enable the router so internal/token/high-level signals route to control targets.
   - Optionally finetune TD modules with small LR; keep base frozen unless explicitly required.

## Evaluation and interpretation
Always report:
- Standard loss/PPL and adaptation delta.
- TD metrics: `TD`, `EBS`, `H(q)`, plus multi-horizon error summaries.
- Router weights (`w_low`, `w_high`, `w_tok`) and control stats (`K`, `R`, `z2`, `c`).

Interpretation guide:
- **High TD + stable token surprisal**: structural regime shift.
- **Low TD + high token surprisal**: mapping-level error (token channel should dominate).
- **High internal mismatch + low TD/token**: local dynamics issue (internal channel should dominate).

## Separation from legacy baselines
All legacy baseline instructions are archived in `LEGACY_RULESET.md`. Do not mix old baselines with Hybrid Trajectory Doubt runs.
