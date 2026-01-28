## Findings Summary (Precision vs Standard vs Token-Gate)

### Scope and Context
The Precision Transformer paper explicitly evaluates **synthetic normal → shifted** data only and does not claim real-world performance. All “wins” in the paper are within that synthetic regime.

This project added:
- **Real data shifts** (Opportunity sensor data with within-block splices)
- **Change-point diagnostics** (NLL / z2 / c / K around boundaries)
- **New architecture** that gates on token-level surprise (`precision_token`)
- **Hybrid architecture** (internal + token signal) created but **not tested**

---

### A) What the paper claims (reference)
From `precision_transformer_paper.md`:
- Precision reduces **shifted perplexity** by ~**731×** vs Standard.
- All reported results are **synthetic**, with known shift mechanisms.
- No real-world benchmarks are included.

---

### B) Synthetic shifted results (test_shifted.bin)
**This is the correct dataset to compare to the paper** (synthetic shifted).

Runs:
- **Standard** (old checkpoint):  
  - PPL ≈ **43,870.96**
  - Very high loss: fails to adapt
  
- **Precision (paper architecture)**:  
  - PPL ≈ **17.88**
  - Huge advantage vs Standard
  
- **Precision_token (new)**:  
  - PPL ≈ **18.65**
  - Slightly worse than original precision, but still vastly better than standard

**Interpretation:**  
The original Precision model still matches the paper’s intent and wins on synthetic shifted.  
The token-gated variant does *not* beat the original on synthetic, so it does not improve on the paper’s headline claim, although it remains far above standard.

---

### C) Real shifted results (Opportunity shifted)
Here the **token-gated model succeeds** where the original does not.

Opportunity shifted (precision_token):
- Loss ≈ **0.753**
- Strong change-point activation:  
  - z2: **0.334 → 1.924 → 2.422**
  - c: **0.050 → 0.471 → 0.899**
  - K: **0.147 → 0.241 → 0.349**
- High AUC(c) ≈ **0.895**

Opportunity shifted (precision original):
- Loss ≈ **3.536**
- No change-point activation (z2/c/K flat)
- AUC(c) ≈ **0.062**

**Interpretation:**  
The original precision model adapts only when internal update error spikes, which does not happen on real data.  
The token-gated model activates adaptation because it uses **token-level surprise**, which *does* spike on real shifts.

---

### D) Why this happens
Precision uses **internal update mismatch** (`u − u_hat`) to drive surprise (`z2/c/K`).  
Real shifts often raise **NLL** (token mapping) without changing **internal update dynamics**, so the internal surprise signal stays flat.  
Token-level gating aligns the adaptation mechanism to the actual failure mode in real data.

---

### E) Hybrid model status
A third architecture (`precision_hybrid`) was created that **combines internal error and token-level error**, but it has **not been tested yet**.  
Given how close the token-gated model is to the original precision on synthetic shifted, we are **not testing hybrid for now** unless requested.
