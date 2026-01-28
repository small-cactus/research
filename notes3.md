## Token-Gated Precision: Wikitext-Shifted + Music Results

Date: 2026-01-28

### What was trained
All models used `--normal` defaults (d_model=256, n_layers=4, n_heads=8, block_size=128).

**Wikitext (BPE)**
- Training dataset: `wikitext2_sp`  
- Checkpoints:
  - `outputs/checkpoints/wikitext2_sp_v1/standard_best.pt`
  - `outputs/checkpoints/wikitext2_sp_v1/precision_best.pt` (training timed out but checkpoint saved)
  - `outputs/checkpoints/wikitext2_sp_token_v1/precision_token_best.pt` (training timed out but checkpoint saved)

**Music (Maestro)**
- Training dataset: `maestro`  
- Checkpoints:
  - `outputs/checkpoints/maestro_v1/standard_best.pt`
  - `outputs/checkpoints/maestro_v1/precision_best.pt` (training timed out but checkpoint saved)
  - `outputs/checkpoints/maestro_token_v1/precision_token_best.pt` (training timed out but checkpoint saved)

---

### Eval #1: Wikitext shifted data
Shifted target: `shiftmix_test` (Wikitext+PTB within-block shift)

Results:
- **Standard**: loss **5.0219**, PPL **151.70**
- **Precision**: loss **5.0347**, PPL **153.65**
- **Precision_token**: loss **5.0683**, PPL **158.90**

Interpretation:
- All three are extremely close.
- Token-gated model is slightly **worse** than standard and precision.
- There is **no improvement** from token gating on text domain shift (shiftmix).

---

### Eval #2: Music (Maestro)
Target: `maestro_test`

Results:
- **Standard**: loss **3.0161**, PPL **20.41**
- **Precision**: loss **3.0487**, PPL **21.09**
- **Precision_token**: loss **3.1977**, PPL **24.48**

Interpretation:
- Token-gated model is **worse** than both standard and precision.
- Precision is slightly worse than standard here.
- Token gating does **not** help on music; it likely adds noise to a domain where internal update dynamics already track the signal well.

---

### Overall conclusion
The token-gated Precision architecture **does not improve** on Wikitext shifted or Maestro:
- It is slightly worse on both domains.
- Its only clear success so far remains **Opportunity shifted**, where it aligns with token-level surprise.

This suggests token-level gating helps when the shift manifests mainly at the **token mapping** (real sensor shifts), but not when:
- the model already captures structure well (Maestro), or
- shifts are subtle / mixed (shiftmix text).
