To test your extraction pipeline, u_sem must come from your extractor (top eigenspace of 
𝐺
G, robust PCA low rank component, etc.), not torch.randn.

3 implementation details that change what the test means
1) You inject into all time positions, not just the last token

This line broadcasts across T:

perturbed = hidden + scale * vector.view(1, 1, -1)


So you are shifting every position in the sequence at that layer. That is a much bigger and different intervention than “update at the current token”.

If your intent is “post prediction correction at the current step”, you probably want:

hidden[:, -1, :] += scale * vector

2) Hook point might not match “residual-stream write”

You hook the output of layers[layer_idx]. Depending on how your block is written, that could be:

after attention and MLP

after residual adds

after gating

after layernorm

Your theory language “layer update (residual-stream write)” usually means a very specific point (often the sublayer output before residual addition, or the residual stream after addition). If you hook the wrong boundary, you are measuring a different Jacobian.

3) Epsilon size may be numerically fragile on GPU

epsilon = 1e-4 can be too small if anything is fp16 or if logits are large. A safer check is to compute the directional derivative using symmetric finite differences:

ℓ
(
+
𝜖
)
−
ℓ
(
−
𝜖
)
2
𝜖
2ϵ
ℓ(+ϵ)−ℓ(−ϵ)
	​


and verify stability across epsilon values, like 1e-3, 1e-4, 1e-5.

Minimal upgrades that make the test answer your real question

Replace random u_sem with your extracted component direction(s).

Inject only at the position you care about (likely -1).

Add cosine similarity between 
Δ
ℓ
true
Δℓ
true
	​

 and 
Δ
ℓ
lin
Δℓ
lin
	​

, not just norm ratio.

Test multiple epsilons, and use symmetric finite differences.

Sweep larger alphas until you see r(alpha) increase, then you know where linearization breaks.