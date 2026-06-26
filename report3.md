# Parameter-Free Semantic Update Extraction and Reliable Application in Transformers

## Motivation and constraints grounded in your run ledger

Your run ledger describes a recurring pattern: a precision style controller can achieve large gains in synthetic shift regimes, but its internal mismatch signal sometimes fails to rise when real shifts raise next-token error, so the controller does not reliably engage. You also report that a token-surprise gate can fix a specific real-shift case but does not generalize across other corpora, and that your no-ground-truth semantic-direction benchmark selects an RPCA-family method in the main runs while failing in low-sample checks. These observations collectively point to 2 core requirements for a “semantic update” system that must operate without ground truth:

First, semantic extraction must be robust to high-entropy nuisance variation and bursty outliers, because transformers represent many features in superposition and polysemantic directions can be dominated by rare or syntax-linked artifacts. citeturn4search2turn0search18turn4search0

Second, the control signal that decides when and how to apply updates cannot be defined in terms of ground-truth loss or token surprisal, and instead must be defined entirely in terms of observables available at inference time: residual-stream states and the model’s own predictive distributions. The only “targets” available are the model’s beliefs, so the controller objective must be internally evaluable and must explicitly guard against self-reinforcing drift.

This report provides an end-to-end, zero-learned-parameters framework that meets those requirements. It is split into 2 coupled pieces:

A semantic subspace extractor that turns a stream of residual writes into an orthogonal, low-dimensional “semantic” projector using robust low-rank plus sparse decomposition.

A reliability controller that decides when to apply the projected update, and how large, using only information-theoretic functionals computed from the model’s own predicted distributions, with trust-region constraints that prevent runaway self-confirmation.

The core building blocks are all closed-form linear algebra or fixed convex programs with no trained probes: robust PCA via principal component pursuit, perturbation-stable spectral truncation, and information measures like entropy, KL, and mutual information computed on predicted token distributions. citeturn1search0turn1search4turn1search6turn2search2turn5search0

## What a semantic update is in a transformer residual stream

A transformer’s computation is organized around the residual stream: each block produces an additive write into a shared state that persists through depth. In standard notation, a residual update has the form
\[
h^{(\ell+1)}_t \;=\; h^{(\ell)}_t \;+\; u^{(\ell)}_t,
\]
where \(h^{(\ell)}_t\in\mathbb{R}^{d}\) is the residual stream at layer \(\ell\) and position \(t\), and \(u^{(\ell)}_t\in\mathbb{R}^{d}\) is the layer’s write (from attention, MLP, or a controller wrapper). This additive structure is central to the transformer architecture and to mechanistic decompositions of contributions in residual space. citeturn0search0turn0search8

image_group{"layout":"carousel","aspect_ratio":"16:9","query":["transformer block residual connection diagram","transformer residual stream schematic","transformer attention MLP residual add diagram"],"num_per_query":1}

A “semantic update” must be defined mathematically, or it is not identifiable. The most operational definition, compatible with “no ground truth,” is prediction relevance:

Let \(p(y\mid x)\) be the model’s next-token distribution given context \(x\). A residual direction \(v\in\mathbb{R}^{d}\) is prediction-relevant at \((\ell,t)\) if small movement along \(v\) produces a nontrivial change in predicted distributions downstream. Using logits \(\ell(x)\in\mathbb{R}^{V}\) and the Jacobian \(J_{\ell,t}=\partial \ell / \partial h^{(\ell)}_t\), a first-order definition is:
\[
v \text{ is relevant if } \mathbb{E}\,\|J_{\ell,t}v\|_2^2 > 0,\quad
v \text{ is null if } J_{\ell,t}v \approx 0.
\]
This turns “ignore everything else” into an explicit subspace projection: semantic content is constrained to the row-space of a downstream sensitivity operator (or a pooled version of it). citeturn0search8turn0search12

However, the Jacobian is too large to form explicitly when \(V\) is large. The framework here uses 2 simplifying facts:

Residual-to-logit lenses exist that map residual space to vocabulary space by a fixed linear map at the output, and by a local linearization in the interior. The direct unembedding lens is the simplest, while tuned-lens style approaches learn per-layer affine translators because representations can rotate across layers. citeturn0search2turn0search1turn0search20

Because learned translators are disallowed, we replace “tuned lens” training with a purely mathematical alignment step based on orthogonal Procrustes, which gives a closed-form orthogonal map between layer-\(\ell\) states and a reference space by SVD of cross-covariances. citeturn3search3turn3search11

This matters because your “semantic update” should be measured in a space that keeps “effects on predictions” stable across layers, but without training a probe.

## Semantic subspace extraction with robust low-rank plus sparse decomposition

### Why robust low-rank is the right abstraction for your log evidence

Your no-ground-truth benchmark selecting the RPCA family is consistent with a common high-entropy regime: semantic structure tends to be shared and low-dimensional (relative to \(d\)), while high-entropy artifacts appear as sparse or heavy-tailed events in activation coordinates. Robust PCA explicitly models this as
\[
M \;=\; L \;+\; S,
\]
where \(M\) is a data matrix of observed updates (rows are update samples), \(L\) is low-rank (shared structure), and \(S\) is sparse (outliers and idiosyncratic spikes). Robust PCA via principal component pursuit solves the convex program
\[
\min_{L,S}\ \|L\|_* + \lambda \|S\|_1 \quad \text{s.t.}\quad M=L+S,
\]
and under incoherence plus sparsity conditions it can exactly recover \(L\) and \(S\). citeturn1search0turn1search4turn1search12

This gives a mathematically clean semantic extraction rule with no learned parameters:

Semantic subspace \( \mathcal{S}_{\text{sem}} = \text{colspan}(L)\).

Nuisance channels \( \mathcal{S}_{\text{nuis}} \) are represented by sparse components in \(S\) plus the orthogonal complement of \(\mathcal{S}_{\text{sem}}\).

### What matrix to decompose

Let \(u^{(n)}\in\mathbb{R}^{d}\) be residual writes collected across tokens and contexts (exactly what your ledger suggests you already log). Stack them into a matrix \(M\in\mathbb{R}^{N\times d}\) after centering:
\[
M_{n,:} = (u^{(n)} - \bar{u})^\top.
\]

If you want semantics defined by “effects on vocabulary,” form a lens matrix before RPCA:

Direct unembedding lens: \(v^{(n)} = W_U^\top u^{(n)}\in\mathbb{R}^{V}\), with \(W_U\) the unembedding matrix. citeturn0search0turn0search8turn0search5

Parameter-free Procrustes-aligned lens: compute an orthogonal map \(R_\ell\) that aligns layer-\(\ell\) states to a reference space, then apply unembedding. The orthogonal Procrustes solution is closed-form from SVD: \(R = UV^\top\). citeturn3search3turn3search11

In practice, decomposing in \(\mathbb{R}^{d}\) is often cheaper than in \(\mathbb{R}^{V}\). A common compromise is: do RPCA in residual space to get a semantic projector, then interpret via unembedding after.

### Building the semantic projector \(P_{\text{sem}}\)

After solving RPCA, compute an orthonormal basis \(B\in\mathbb{R}^{d\times r}\) for \(\text{colspan}(L)\) using SVD of \(L\). The semantic projector is:
\[
P_{\text{sem}} = BB^\top.
\]

Rank \(r\) is selected without tuning by spectral thresholding. Two mathematically standard knobs are:

Marchenko–Pastur style bulk separation: in the null model of isotropic noise, sample-covariance eigenvalues follow the Marchenko–Pastur law, so outliers above the bulk are candidates for signal. citeturn2search2turn2search6

Optimal hard singular value thresholding in additive noise: Gavish–Donoho gives an asymptotically MSE-optimal cutoff for singular values without knowing the true rank. citeturn1search6turn1search10

Once \(P_{\text{sem}}\) is fixed, any write decomposes deterministically:
\[
u \;=\; u_{\text{sem}} \;+\; u_{\text{rest}},\quad
u_{\text{sem}} = P_{\text{sem}}u,\quad
u_{\text{rest}} = (I-P_{\text{sem}})u.
\]

### Reliability under finite samples

Your small-sample failure mode aligns with standard subspace instability: when \(N\) is small, the estimated low-rank subspace can rotate significantly. Perturbation theory quantifies this. For symmetric operators (covariances), Davis–Kahan bounds subspace error by noise norm divided by spectral gap. For general SVD subspaces, Wedin-type \(\sin\Theta\) theorems provide analogous bounds. citeturn1search11turn6search9turn6search5

A practical implication that is fully mathematical is: you gate any update that depends on \(P_{\text{sem}}\) by a measurable subspace confidence proxy, like the smallest retained singular value gap relative to the bulk, or stability of \(B\) under bootstrap resampling of rows. The gate does not require labels; it uses resampling statistics of the same update logs.

## A no-ground-truth controller objective using only model beliefs

Your ledger shows that a mismatch-based internal signal can fail to correlate with external error. Under the “no ground truth” restriction, a controller must instead optimize an objective computable from the model’s own predicted distributions, but also must avoid “confidence inflation” that simply sharpens wrong beliefs.

A mathematically natural objective for this is model-implied mutual information between contexts and predicted tokens.

### The key idea in casual terms

If you apply a semantic update and the model becomes more confident in context-specific ways, that often looks like “semantic structure”: different contexts become more distinguishable in the model’s belief, and uncertainty within each context goes down.

If you apply an update and the model just collapses to the same few tokens everywhere, uncertainty goes down too, but semantics gets worse. Mutual information penalizes this collapse automatically, because it rewards diversity across contexts while penalizing uncertainty within contexts.

### The mathematical objective

Let a batch of contexts be \(\{x^{(i)}\}_{i=1}^{N}\). Let \(p^{(i)}\in\Delta^{V-1}\) be the model’s predicted next-token distribution for context \(x^{(i)}\) under the current controller state. Define the marginal predictive distribution
\[
\bar{p} = \frac{1}{N}\sum_{i=1}^{N} p^{(i)}.
\]
Define the model-implied mutual information
\[
I_{\text{model}} = H(\bar{p}) - \frac{1}{N}\sum_{i=1}^{N} H(p^{(i)}),
\]
where \(H(p)=-\sum_y p(y)\log p(y)\) is Shannon entropy. This is the mutual information of a latent-variable model where the model’s own \(p(y\mid x)\) is treated as the conditional distribution. Its computation uses no ground truth labels. citeturn5search0turn5search4

Now introduce your semantic update application as a scalar-controlled intervention. Let \(K\in\mathbb{R}\) be the semantic step size and assume your system produces a candidate write \(u\) at some site; you apply only \(u_{\text{sem}}=P_{\text{sem}}u\) and scale it by \(K\). Let \(p^{(i)}(K)\) denote the predicted distribution after applying the semantic update with scale \(K\).

Define 2 quantities:

Mutual information gain:
\[
\Delta I(K) = I_{\text{model}}(K) - I_{\text{model}}(0).
\]

Trust-region cost via average KL shift:
\[
\Delta \mathrm{KL}(K) = \frac{1}{N}\sum_{i=1}^{N} D_{\mathrm{KL}}\!\left(p^{(i)}(K)\,\|\,p^{(i)}(0)\right).
\]

Then define a Lagrangian style objective:
\[
S(K) = \Delta I(K) - \beta\,\Delta\mathrm{KL}(K),
\]
or equivalently a constrained form “maximize \(\Delta I(K)\) subject to \(\Delta\mathrm{KL}(K)\le \varepsilon\).”

This mirrors the information bottleneck structure: retain relevance while limiting representational deviation. In the classical formulation, the bottleneck trades off compression and relevance in mutual information terms; in the Gaussian case, closed-form solutions reduce to eigenproblems. Here, the same tradeoff is used as a controller regularizer, but evaluated directly from predicted distributions. citeturn5search4turn5search1turn5search9

### Choosing step size and sign without learning

A fully parameter-free way to select \(K\) is to treat \(S(K)\) as locally quadratic near \(K=0\) and use a 2-sided probe:

Pick a fixed probe magnitude \(K_0\) derived from scale normalization, such as \(K_0 = 1/\|u_{\text{sem}}\|_2\) or \(K_0 = 1/\sqrt{\text{trace}(P_{\text{sem}})}\), so the probe is dimensionless.

Evaluate \(S(-K_0)\), \(S(0)\), \(S(K_0)\) on the batch.

Estimate derivatives:
\[
g \approx \frac{S(K_0)-S(-K_0)}{2K_0},\quad
h \approx \frac{S(K_0)-2S(0)+S(-K_0)}{K_0^2}.
\]

Take the Newton maximizer:
\[
K^\star =
\begin{cases}
-\frac{g}{h}, & h<0,\\
0, & h\ge 0,
\end{cases}
\]
then clip \(K^\star\) to satisfy \(\Delta\mathrm{KL}(K^\star)\le \varepsilon\) (trust region). This chooses direction (sign) and magnitude by directly querying the model’s own belief functional.

The only remaining quantity is \(\varepsilon\). A mathematically defensible, data-driven setting is to define \(\varepsilon\) as a quantile of \(\Delta\mathrm{KL}\) under random directions in the same subspace, so “allowed movement” is calibrated to typical small perturbations rather than tuned on accuracy labels.

### When to apply updates without ground truth: sequential change detection

To decide when adaptation should engage, use a sequential detector on a belief-derived scalar that is available without labels, such as entropy \(H(p^{(t)}(0))\), marginal entropy \(H(\bar{p})\), or KL drift from an exponential moving average of beliefs.

CUSUM-style change detection is a classical mathematical tool for detecting persistent shifts in a monitored statistic under noise. It accumulates deviations from a target level and signals when they cross a threshold. citeturn5search3turn5search7

A particularly compatible choice is to run CUSUM on a bounded proxy like per-step entropy or KL-to-EMA. This gives you a label-free “shift probability” that is computed from beliefs. You can then define \(c_t\in[0,1]\) as a deterministic function of the normalized CUSUM score (for example, a clipped linear map), rather than a learned gate.

## Reliable application of semantic updates inside a transformer

### The update rule

Once you have:

a semantic projector \(P_{\text{sem}}\),

a belief-only gate \(c_t\),

and a belief-only scale \(K^\star\),

the reliable update applied at a chosen site is:
\[
h \leftarrow h + c_t\,K^\star\,u_{\text{sem}},\quad u_{\text{sem}}=P_{\text{sem}}u.
\]

Your semantic/rest split idea is directly expressible as orthogonal projection: if you also want to keep a bounded “rest channel,” impose a strict constraint such as
\[
\|u_{\text{rest}}\|_2 \le \rho\,\|u_{\text{sem}}\|_2
\]
by clipping \(u_{\text{rest}}\) or by discarding it. This is purely deterministic linear algebra.

This style of controlled residual intervention is aligned with established mechanistic intervention techniques that treat residual states as the locus where information is stored and manipulated. citeturn0search8turn0search12turn4search19

### Why this should address your reported “signal mismatch”

Your reported failure mode is: internal mismatch stays flat while true error rises, so your controller does not “see” the shift. The framework here replaces “internal mismatch” with “belief-geometric inconsistency” measured at the output distribution:

If the model is actually struggling, that typically manifests as sustained entropy elevation, unstable predictions, or increased divergence from an EMA belief baseline, even when internal reconstruction errors stay flat. Those are directly observable from \(p(y\mid x)\).

If the model is not struggling but internal mismatch spikes (a false positive), the trust-region constraint \(\Delta\mathrm{KL}\le\varepsilon\) plus the requirement that \(\Delta I\) be positive prevents large belief drift that is not accompanied by a structured information gain.

This directly matches the design intention behind your “objective-aligned slope probe,” but replaces any ground-truth loss derivative with a derivative of a belief-only functional \(S(K)\).

### Keeping runtime bounded

Your ledger emphasizes runtime constraints and the need to avoid frequent expensive probing. The framework is compatible with probe intervals:

Compute \(P_{\text{sem}}\) offline (or infrequently) from logged writes.

At inference, the per-token cost is dominated by 2 matrix-vector multiplies \(BB^\top u\), which is \(O(dr)\) if implemented as \(B(B^\top u)\).

Run belief probes for \(S(K)\) only every \(m\) steps or on a small batch of contexts, analogous to probe interval strategies used to bound overhead in interpretability-style evaluations of intermediate predictions. citeturn0search2turn0search20

Because \(S(K)\) uses only forward-pass predicted distributions and does not require backprop, it can often be cheaper than Jacobian-based sensitivity estimation, depending on your implementation.

## How to validate correlations and failure modes using your existing logs

Your ledger already contains exactly the kind of evidence needed to decide whether a proposed no-ground-truth controller is aligned with downstream performance, even if the controller itself never sees ground truth:

Correlation analysis you can do post hoc: compare your ground-truth evaluation metrics (loss, Brier, top1) to belief-only observables (entropy, KL-to-EMA, \(\Delta I\), \(\Delta\mathrm{KL}\), and any internal mismatch) on the same runs. This does not violate the “no ground truth at runtime” constraint, because it is an offline diagnostic about signal alignment.

Stability analysis under sample size: your small-sample benchmark failure is exactly what subspace perturbation theory predicts when spectral gaps are small. Checking whether the estimated semantic subspace basis \(B\) is stable under resampling (or whether the smallest retained singular values separate from the bulk) is a mathematically grounded way to detect when “semantic direction extraction” is underpowered. citeturn1search11turn6search9turn2search2

Causal sanity checks without labels: activation patching and related interchange interventions are designed to separate correlation from causation for internal components. Even without ground truth labels, you can define “behavioral targets” in terms of belief changes (for example, whether a patch increases or decreases \(\Delta I\) or reduces entropy in a context-specific way), and then localize which layers or modules are responsible. Best-practice discussions emphasize that patching methodology choices matter for interpretation, so keeping the intervention definition explicit and consistent is important. citeturn4search19turn4search4

Interpretability of extracted semantic directions without learned probes: map basis vectors \(b_j\) into vocabulary space using unembedding and evaluate coherence statistically using NPMI on top tokens, and dependence tests like HSIC between component scores and token-set indicators. These are nonparametric, label-free tests widely used for topic and dependence evaluation. citeturn2search9turn2search4turn2search8

The key limitation remains fundamental: without ground truth, “semantic” is only identifiable up to the assumptions encoded in the extraction objective and decomposition model. Robust low-rank plus sparse decomposition gives a precise notion of “shared structure vs outliers,” and mutual-information gain gives a precise notion of “context-sensitive predictive structure,” but neither can guarantee correctness with respect to an external labeling function. The framework is therefore designed to be conservative: it applies only those updates that measurably increase structured information in the model’s own beliefs while staying within a mathematically enforced trust region. citeturn1search4turn5search4turn4search2