# Parameter-Free Test-Time Application of Semantic Directions from Transformer Residuals

## Executive summary

This report studies how to *use* an already-extracted semantic signal (a set of residual-stream directions and associated vocabulary-space “lenses”) at test time to improve predictions when no ground-truth labels are available. The setting is a transformer-like model with residual connections, where we can intervene on residual activations or logits using only fixed, parameter-free computations. citeturn6search4turn6search1turn6search2

Because labels are unavailable, “optimal” must be defined relative to *proxy objectives* computed from the model’s own outputs, internal stability, and self-supervised consistency checks. This report formalizes several such objectives, including entropy or energy shaping, margin maximization, agreement under perturbations, and masked self-consistency on the observed context. These families are closely related to test-time adaptation and test-time training literatures, but the present focus is strictly on *activation or logit interventions with no learned auxiliary models and no persistent parameter updates*. citeturn0search0turn0search5turn0search21turn0search8

A core technical contribution is a set of closed-form or small-convex-program rules for choosing coefficients over the extracted basis per context. The most “principled” rules arise from trust-region formulations: maximize a proxy gain subject to a KL-divergence or logit-bounded constraint, yielding natural-gradient-like closed forms in the low-dimensional coefficient space. This mirrors information-geometric motivations used to stabilize optimization under KL constraints, but applied here to ephemeral per-context coefficients rather than model weights. citeturn5search1turn5search9turn5search6

The report emphasizes conservative safeguards because proxy objectives can be misleading. In particular, entropy minimization, while foundational in test-time adaptation, can fail under biased or shifted conditions and may produce collapse or degraded accuracy. The same caution applies when “pseudo-labeling” based on the model’s own argmax token. citeturn0search0turn0search8turn0search21turn0search12

An evaluation plan is provided that quantifies the “oracle vs unlabeled selection gap” on synthetic latent-variable text and on real corpora (WikiText-103, C4, The Pile, OpenWebText). Metrics include perplexity, top-k accuracy, calibration and uncertainty scores, KL divergence to baseline, and coherence or consistency measures. citeturn7search0turn7search19turn7search2turn7search29

## Formal problem statement and assumptions

Let \(M\) be a transformer-like autoregressive model mapping a context \(x_{1:t}\) to next-token logits \(\ell_t \in \mathbb{R}^V\) and distribution \(p_t = \mathrm{softmax}(\ell_t)\). The architecture includes residual connections and layer normalization variants; the exact placement is not assumed. citeturn6search4turn6search2turn6search23

Assume we have already extracted a set of \(k\) semantic directions \(B = [b_1,\dots,b_k] \in \mathbb{R}^{d \times k}\) in residual space at some intervention point (layer \(\lambda\), token position(s) \(\tau\)). Also assume we have corresponding “vocabulary-space lenses” \(V = [v_1,\dots,v_k] \in \mathbb{R}^{V \times k}\) such that a coefficient vector \(\alpha \in \mathbb{R}^k\) approximately induces a logit shift
\[
\delta \ell \approx V \alpha .
\]
Operationally, \(V\) can be (i) a direct unembedding lens \(v_i = W_U^\top b_i\) if a linear unembedding is appropriate, or (ii) a local Jacobian-projected lens \(v_i = J b_i\) where \(J = \partial \ell / \partial h\) at the intervention point. The report does not assume which lens is used, only that \(V\) is available or computable. citeturn6search4turn5search1

A test-time policy chooses a context-dependent coefficient \(\alpha(x_{1:t})\) and applies an intervention to either residuals or logits. Typical intervention families are:

**Residual intervention (white-box):**
\[
h' = h + B\alpha,
\]
at a chosen layer-position injection point. Inference-time activation addition is a documented control mechanism for LLMs and provides empirical precedent that such additive interventions can steer behavior without optimization or labeled data. citeturn1search2turn1search5

**Logit intervention (black-box-compatible):**
\[
\ell' = \ell + V\alpha,
\]
which is equivalent to additive logit biasing in the output layer and is closely related to decoding-time logit transformations used in contrastive decoding methods. citeturn1search11turn1search23

**Update filtering (in-model edit):** if the extracted semantic basis is tied to a residual update \(u\), replace or modify an update by a projection, such as \(u' = P_{\text{sem}} u\) with \(P_{\text{sem}} = B(B^\top B)^{-1}B^\top\) (orthogonal if \(B\) is orthonormal). This assumes we can intercept the update computation in the forward pass. citeturn6search1turn3search0

**No-label test-time constraint.** The true next token \(y_t\) is not available at decision time, so \(\alpha\) must be selected via unlabeled proxies. This aligns with the “test-time adaptation” framing where only test inputs (unlabeled) are available, but differs here because we do not update model weights and do not introduce learned auxiliary modules. citeturn0search0turn0search5turn0search21

## Proxy objectives for unlabeled test-time application

Let \(p_\alpha(y) := \mathrm{softmax}(\ell + V\alpha)_y\). The true objective of interest is a labeled risk such as expected negative log-likelihood under the unknown ground-truth conditional \(q(y\mid x)\):
\[
\mathcal{L}(\alpha;x) = \mathbb{E}_{y\sim q(\cdot\mid x)}[-\log p_\alpha(y)].
\]
Since \(q\) is unknown, we instead optimize proxy objectives \(\widehat{J}(\alpha;x)\) that are computable from \(p_\alpha\), internal stability, and self-consistency checks. The literature motivates several proxies and also warns that some are unreliable in adversarial or biased settings. citeturn0search0turn0search8turn0search21

**Entropy reduction and “confidence shaping.”** Define token entropy \(H(p_\alpha) = -\sum_y p_\alpha(y)\log p_\alpha(y)\). An entropy-minimization proxy chooses \(\alpha\) to reduce \(H(p_\alpha)\), a principle used in fully test-time adaptation methods such as Tent (for classification) as a confidence criterion, but empirical and theoretical analyses identify important failure modes where entropy is misleading. citeturn0search0turn0search8turn0search12

**Margin maximization (top-1 separation).** Let \(y^\* = \arg\max_y \ell_y\) and \(y^{(2)}\) be the runner-up. A local margin proxy seeks to increase
\[
m(\alpha) = (\ell + V\alpha)_{y^\*} - (\ell + V\alpha)_{y^{(2)}}.
\]
This is parameter-free and computable from logits, but it can reinforce incorrect pseudo-labels if \(y^\*\) is wrong, paralleling known pseudo-label and entropy-based pitfalls in test-time adaptation. citeturn0search21turn0search8

**Self-consistency objectives.** Compute the model’s prediction stability across stochastic decoding or across perturbed contexts; then choose \(\alpha\) that increases agreement. Self-consistency decoding (sampling multiple reasoning paths and selecting the most consistent answer) is a documented strategy for improving reasoning accuracy without additional training, illustrating the general value of agreement signals. citeturn2search1  
For free-form generation uncertainty, semantic-entropy approaches explicitly model that meaning-equivalent outputs should be treated as consistent, motivating consistency-based proxy signals beyond raw token entropy. citeturn2search8

**Masked self-consistency on the observed context.** Given a context \(x_{1:t}\), create pseudo-tasks by masking or deleting a subset of tokens in the *already observed* prefix and asking the model (with intervention) to reconstruct them. This is conceptually aligned with test-time training’s use of self-supervised objectives on unlabeled inputs, but here we optimize only ephemeral coefficients in a known basis rather than updating neural weights. citeturn0search5turn0search21

**Conservative trust-region objectives.** Because proxies can be wrong, we can optimize a proxy subject to a “do no harm too much” constraint, typically a KL divergence constraint between \(p_\alpha\) and the baseline \(p_0\):
\[
D_{\mathrm{KL}}(p_\alpha \,\|\, p_0) \le \tau.
\]
Trust-region and KL-constrained optimization are classic stabilization principles in settings where large updates can degrade performance, motivating their use here as a parameter-free safety mechanism for inference-time edits. citeturn5search6turn5search1

## Context-adaptive selection and weighting rules without labels

This section derives coefficient selection rules that are closed-form (or small convex programs) given \(V\), \(\ell\), and chosen proxies. Where possible, “optimality” is with respect to the proxy objective inside a constrained class.

### Linearized proxy optimization and trust-region closed form

Many proxies can be locally linearized at \(\alpha=0\):
\[
\widehat{J}(\alpha;x) \approx \widehat{J}(0;x) + g(x)^\top \alpha,
\quad g(x) := \nabla_\alpha \widehat{J}(0;x).
\]
Impose an ellipsoidal constraint \(\alpha^\top M \alpha \le \rho^2\), where \(M \succ 0\) is a metric in coefficient space. Then the proxy-optimal \(\alpha\) is
\[
\alpha^\* =
\rho \frac{M^{-1}g}{\sqrt{g^\top M^{-1}g}},
\]
provided \(g \ne 0\). This is the analytic solution of maximizing a linear functional over an ellipsoid. citeturn5search6turn5search9

A principled choice of \(M\) is induced by a KL trust region in distribution space. For small logit changes \(\delta\ell = V\alpha\), KL divergences admit a second-order Taylor approximation whose curvature is given by the Fisher metric. In exponential-family models (including softmax), the Fisher metric is the local second-order structure governing relative-entropy curvature. citeturn5search1turn5search11turn5search9  
In logit coordinates, the Fisher in output space is \(F_\ell = \mathrm{Cov}_{y\sim p_0}(e_y)\), and the induced coefficient-space metric is:
\[
M = V^\top F_\ell V.
\]
This yields a “natural” trust-region scaling that penalizes coefficient directions that move probability mass in sensitive regions. citeturn5search1turn5search9

### Gradients for key unlabeled proxies

All rules below compute \(g = \nabla_\alpha \widehat{J}(0;x)\) and plug into the trust-region solution above.

**Entropy reduction proxy.** Let \(\widehat{J} = -H(p_\alpha)\). Using \(\partial H / \partial \ell_j = -p_j(\log p_j - \mathbb{E}_{p}[\log p])\), the coefficient gradient at \(\alpha=0\) is:
\[
g_{\mathrm{ent}} = - V^\top \nabla_\ell H(p_0)
= V^\top \left[p_0 \odot \left(\log p_0 - \mathbb{E}_{p_0}[\log p_0]\mathbf{1}\right)\right].
\]
This objective is motivated by entropy-minimization approaches in test-time adaptation, while known analyses warn entropy alone may be unreliable for sample selection or confidence under certain shifts. citeturn0search0turn0search8

**Pseudo-label log-prob proxy.** Let \(\widehat{J} = \log p_\alpha(y^\*)\) where \(y^\*=\arg\max p_0\). Then
\[
g_{\mathrm{pl}} = V^\top (e_{y^\*} - p_0).
\]
This resembles self-training intuition, but pseudo-labeling related failures are well documented in test-time training and adaptation analyses, motivating conservative constraints. citeturn0search21turn0search8

**Runner-up margin proxy.** Let \(\widehat{J} = (\ell+V\alpha)_{y^\*} - (\ell+V\alpha)_{y^{(2)}}\). Then
\[
g_{\mathrm{marg}} = V^\top(e_{y^\*} - e_{y^{(2)}}).
\]
This is particularly cheap, but is riskier in ambiguous contexts where the top token is unstable. citeturn1search4turn0search8

### Bayesian shrinkage from unlabeled training-time statistics

Assume we have unlabeled training-time or in-domain statistics of coefficient activations, e.g., empirical mean \(\mu_\alpha\approx 0\) and covariance \(\Sigma_\alpha\). Use a Gaussian prior \(\alpha \sim \mathcal{N}(0,\Sigma_\alpha)\) and choose \(\alpha\) as the solution of:
\[
\max_\alpha\ g^\top\alpha - \frac{1}{2}\alpha^\top \Sigma_\alpha^{-1}\alpha
\quad \Rightarrow \quad
\alpha^\* = \Sigma_\alpha g.
\]
This is a closed-form MAP rule under a linearized proxy likelihood and Gaussian prior; it is “parameter-free” once \(\Sigma_\alpha\) is fixed from prior unlabeled data. citeturn5search11turn5search9

A conservative hybrid uses both trust-region and prior:
\[
\max_\alpha\ g^\top\alpha - \frac{1}{2}\alpha^\top \Sigma_\alpha^{-1}\alpha
\ \text{s.t.}\ 
\alpha^\top M \alpha \le \rho^2,
\]
solvable by a 1-dimensional dual search because the optimum is a scaled \((\Sigma_\alpha^{-1}+\lambda M)^{-1}g\). This is a small convex program in \(k\) dimensions, with \(\lambda\ge 0\). citeturn5search6turn5search9

### Unlabeled per-context direction selection heuristics with consistency and stability

The following are selection rules that do not require labels and can be implemented as deterministic tests:

**Perturbation stability.** Sample small perturbations \(\xi\) at the intervention site (e.g., small Gaussian noise, or random masking of a few context tokens), compute the preferred direction \(\alpha^\*(x+\xi)\), and select only components whose sign and magnitude are stable. The motivation is that instability correlates with unreliable confidence estimation, consistent with recent work emphasizing internal stability features for confidence in LLMs. citeturn1search1turn1search4

**Agreement between multiple decompositions.** If multiple extracted bases \(B^{(a)}\) exist (PCA, ICA, NMF-derived), prefer directions that are consistent across methods by subspace angles or by lens-token overlap. This is a purely geometric selection rule that reduces dependence on a single extraction artifact. citeturn3search0turn4search0

**Self-consistency under sampling.** Generate \(S\) samples with baseline decoding and with candidate interventions; choose the intervention that maximizes answer agreement or reduces semantic entropy. This ties to self-consistency improvements in reasoning and to semantic-uncertainty work that explicitly accounts for meaning-equivalent variations. citeturn2search1turn2search8

**Masked-prediction self-check.** Mask a small fraction of tokens in the observed prefix and evaluate reconstruction log-likelihood (a self-supervised score) under each candidate intervention; pick the best under a trust-region. This mirrors the logic of test-time training but without weight updates. citeturn0search5turn0search21turn0search25

## Parameter-free intervention algorithms with pseudocode, complexity, and stability

This section gives implementable algorithms for residual or logit interventions, with complexity stated in terms of vocabulary size \(V\), basis size \(k\), and number of forward passes.

### Algorithm flow diagram

```mermaid
flowchart TD
  A[Context x_{1:t}] --> B[Baseline logits ℓ, probs p0]
  B --> C[Compute proxy gradient g in coefficient space]
  C --> D[Select metric M and trust radius ρ]
  D --> E[Closed-form α* = ρ M^-1 g / sqrt(g^T M^-1 g)]
  E --> F[Safety clamp: KL or logit bound]
  F --> G[Apply intervention: logits ℓ' = ℓ + Vα or residual h' = h + Bα]
  G --> H[Decode / sample next token]
```

### Method comparison table for application mechanisms

| Application method | Formal action | Main assumptions | Cost per step | Interpretability | Risk of harm | Suitability for high-entropy text |
|---|---|---|---|---|---|---|
| Additive residual correction | \(h' = h + B\alpha\) | White-box access; small-intervention linearization helpful | 1 forward pass; plus computing \(\alpha\) | High if \(b_i\) interpretable; connects to activation-addition steering citeturn1search2turn1search5 | Medium to high without constraints; interacts with downstream nonlinearities | Good if used conservatively with trust-region |
| Projection filtering | Replace update \(u\) by \(P_{\text{sem}}u\) | The “semantic” subspace is beneficial; nuisance components harm | 1 forward pass; plus \(O(dk)\) projection | High; explicit separation | Medium; can delete useful non-semantic computation | Good when nuisance is genuinely harmful (domain shift, noise) citeturn0search21 |
| Multiplicative gating | \(u' = u + B\,\mathrm{diag}(g)\,B^\top u\) | Semantic coefficients reflect desirability; requires gating rule | 1 forward pass; plus \(O(dk)\) | Medium; gate values interpretable | Medium; can amplify spurious components | Good if gated by stability/consistency features citeturn1search1turn2search8 |
| Logit-space additive bias | \(\ell'=\ell+V\alpha\) | Lens \(V\) accurately maps direction to logits | 1 forward pass; plus \(O(Vk)\) naive (reducible) | High in vocab space | Medium; can distort distribution sharply | Very good in high-entropy settings if trust-region bounded citeturn1search11turn5search6 |
| Logit-space scaling | \(\ell'=\Gamma(\ell)\ell\) or per-token scaling | Calibration proxy aligns with correctness | 1 forward pass | Medium | Can be low if monotone, but may over/under-sharpen | Useful primarily for uncertainty shaping; calibration literature warns miscalibration is common citeturn0search6turn1search4 |
| Constrained optimization in coefficient space | \(\arg\max_\alpha \widehat{J}(\alpha)\) s.t. constraints | Proxy correlates with true gain; constraints prevent collapse | Multiple forward passes if nonlinear objective | High if objective clear | Lowest if strong constraints; cost increases | Best overall if compute budget allows, inspired by trust-region stabilization ideas citeturn5search6turn0search21 |

### Algorithm A: Closed-form trust-region steering in logit space

**Goal.** Apply a small logit bias in the span of \(V\) that maximizes a linearized proxy gain while constraining movement from the baseline distribution.

**Computation.** Choose proxy gradient \(g\) (entropy, pseudo-label, margin) and metric \(M\) (identity or Fisher-induced \(V^\top F_\ell V\)). Compute \(\alpha^\*\) in closed form and apply a safety clamp.

```pseudo
Input: logits ℓ ∈ R^V, lens V ∈ R^{V×k}, proxy_type, ρ > 0
Output: modified logits ℓ'

p0 ← softmax(ℓ)

g ← coefficient_gradient(proxy_type, ℓ, p0, V)
if ||g||2 == 0: return ℓ

Choose metric M:
  Option 1: M ← I_k
  Option 2: Fℓ ← diag(p0) - p0 p0^T
           M ← V^T Fℓ V

Solve α* ← ρ * M^{-1} g / sqrt(g^T M^{-1} g)

δℓ ← V α*
Clamp: find β ∈ (0,1] so that max_j |β δℓ_j| ≤ ε   (logit bound)
Return ℓ' ← ℓ + β δℓ
```

**Complexity.** Computing \(g\) costs \(O(Vk)\) if done exactly. Computing \(M\) naively costs \(O(Vk^2)\) due to \(V^\top \mathrm{diag}(p_0) V\), with an additional \(O(k^3)\) for inversion. In practice for large \(V\), restrict computations to a candidate token set \(\mathcal{C}\) containing (i) top-\(K\) tokens under \(p_0\) plus (ii) top-\(K\) tokens under each lens column \(v_i\). Then replace \(V\) by \(V_{\mathcal{C}}\) and \(p_0\) by its renormalized mass on \(\mathcal{C}\), reducing cost to \(O(|\mathcal{C}|k^2 + k^3)\). Randomized and sketching ideas for large linear algebra are standard and can be used when forming \(M\) over large supports. citeturn3search2turn3search14

**Numerical stability.** \(M\) can be ill-conditioned if lens vectors are nearly collinear under the Fisher weighting. Stabilize with \(M_\lambda = M + \lambda I\) for small \(\lambda\), equivalently performing ridge regularization in coefficient space. Conditioning-based reasoning and stable inversion are standard numerical concerns in spectral and metric-based methods. citeturn5search9turn3search0

### Algorithm B: Residual-space projection filtering of a computed update

**Goal.** When the model produces a residual update \(u\) at a layer, keep only its “semantic subspace” component.

Let \(B\) be orthonormal (or orthonormalized). Set \(P_{\text{sem}} = BB^\top\) and replace
\[
u' = P_{\text{sem}}u, \quad h' = h + u'.
\]

```pseudo
Input: residual h, update u, basis B (orthonormal, d×k)
Output: modified residual h'

u_sem ← B (B^T u)
Return h' ← h + u_sem
```

**Complexity.** \(O(dk)\) per token position where applied.

**Stability.** If \(B\) is not orthonormal, compute a QR factorization \(B = QR\) and use \(Q\) for the projector to avoid amplifying noise via \((B^\top B)^{-1}\). Perturbation sensitivity of subspaces is governed by spectral-gap style results; practically, orthonormalization is the primary defense. citeturn3search0turn3search5

### Algorithm C: Masked self-consistency coefficient fitting in a fixed basis

**Goal.** Choose \(\alpha(x)\) that improves a self-supervised objective on the observed context, then apply the same \(\alpha\) for the next-token prediction.

Construct a set of masked positions \(S\subset\{1,\dots,t\}\). For each \(i\in S\), mask \(x_i\) in the context (delete, replace with a sentinel token, or replace with a rare token depending on tokenizer constraints). Evaluate the log-probability of the original \(x_i\) under the model with logit intervention \(\ell_i' = \ell_i + V_i \alpha\), where \(V_i\) is the position-specific lens if available (or reuse a shared \(V\) approximation).

Define the concave objective:
\[
\widehat{J}_{\text{mask}}(\alpha) = \sum_{i\in S} \log p_{\alpha,i}(x_i) - \frac{\lambda}{2}\alpha^\top M \alpha,
\]
where the second term is a fixed quadratic prior or trust penalty. Maximizing a sum of log-softmax terms plus a negative quadratic is a small concave optimization in \(\mathbb{R}^k\) and can be solved by Newton or quasi-Newton without learning any auxiliary model. This is conceptually aligned with test-time training’s self-supervision motivation while avoiding weight updates. citeturn0search5turn0search21

**Complexity.** Requires multiple forward passes (for masked variants) unless masking is batched. If \(S\) is small and masking is batched into 1 pass per mask pattern, cost is roughly \(O(P)\) forward passes for \(P\) mask patterns plus \(O(Pk^3)\) for Newton steps on a \(k\)-dimensional problem. citeturn0search5turn0search21

## Theoretical analysis, guarantees, and failure modes

This section gives guarantees in simplified settings and highlights conditions under which unlabeled intervention is likely to harm.

### Conservative guarantees from bounded logit perturbations

Consider logit intervention \(\ell' = \ell + \delta\ell\). If \(\|\delta\ell\|_\infty \le \varepsilon\), then for every token \(y\),
\[
e^{-2\varepsilon} \le \frac{p'(y)}{p(y)} \le e^{2\varepsilon}.
\]
**Proof sketch.** \(p'(y)/p(y) = e^{\delta_y} \cdot Z/Z'\). With \(\delta_y\in[-\varepsilon,\varepsilon]\), \(e^{\delta_y}\in[e^{-\varepsilon},e^{\varepsilon}]\). Also \(Z'=\sum_j e^{\ell_j}e^{\delta_j}\in[e^{-\varepsilon}Z,e^{\varepsilon}Z]\), hence \(Z/Z'\in[e^{-\varepsilon},e^{\varepsilon}]\). Multiply bounds to obtain the ratio.  

Immediate corollary: the per-token log-loss change is bounded:
\[
\left|-\log p'(y) + \log p(y)\right| \le 2\varepsilon.
\]
Thus, if we enforce a strict coordinate-wise logit clamp, we guarantee limited worst-case degradation (or improvement) on any realized next token. This guarantee is label-free and is one reason to prefer explicit logit or KL trust regions when proxy reliability is uncertain. citeturn5search6turn5search1

### Fisher and KL trust-region approximations

For small perturbations in probability distributions, KL divergence admits a second-order approximation with curvature given by the Fisher metric, which is the canonical Riemannian metric on probability manifolds in information geometry. citeturn5search1turn5search9turn5search11  
This justifies using coefficient metrics \(M = V^\top F_\ell V\) and trust regions \(\alpha^\top M\alpha \le \rho^2\) as local approximations of KL constraints and stabilizes interventions by penalizing sensitive directions. citeturn5search1turn5search6

### When unlabeled proxies improve expected accuracy

A minimal recoverability assumption for proxy usefulness is that the proxy is positively correlated with correctness. For example, entropy-based confidence is often informative for selective prediction and uncertainty estimation, but can fail in biased or shifted scenarios, and some works explicitly critique entropy as insufficient or unreliable for filtering. citeturn1search4turn0search8turn2search28

A stylized bound illustrates the risk of pseudo-label reinforcement. Let \(Y\) be the true token. Suppose an intervention increases \(\log p_\alpha(y^\*)\) by \(\Delta>0\) while decreasing \(\log p_\alpha(y)\) for \(y\ne y^\*\) by at most \(c\). If \(\Pr[Y=y^\*]=q\), the expected change in log-prob of the true token is at least \(q\Delta - (1-q)c\). This is positive only if \(q > c/(c+\Delta)\). In high-entropy regimes where \(q\) can be low, pseudo-label maximization is likely to harm unless constrained. This qualitative logic matches failure analyses in test-time training/adaptation where unconstrained updates degrade accuracy. citeturn0search21turn0search8

### Documented failure modes and harm conditions

**Entropy collapse and biased confidence.** Entropy minimization can encourage overconfident predictions on wrong classes/tokens under shift, leading to collapse-like behavior in adaptive methods. Empirical and theoretical critiques emphasize that entropy is not always a reliable confidence metric for deciding which updates are safe. citeturn0search8turn0search12turn0search21

**Distribution shift and proxy mismatch.** If extracted semantic directions encode in-domain regularities but test data are out-of-distribution, applying them can systematically bias predictions. This is consistent with the broader motivation of test-time adaptation and its known instability under mixed or biased shifts. citeturn0search12turn0search21

**Lens mis-specification.** If the vocab lens \(V\) is only a crude approximation to the true downstream effect of residual perturbations, logit interventions computed from \(V\) may misfire. Contrastive decoding methods that exploit internal layer differences highlight that layerwise signals can be predictive of factuality and correctness, but also require careful layer selection and can fail if the contrast is not well matched to the task. citeturn1search11turn1search23

**Over-steering via activation addition.** Inference-time activation addition can reliably steer behavior, but excessive steering can degrade coherence or cause unintended shifts. This motivates norm constraints, trust regions, and per-context gating by stability. citeturn1search2turn1search5

## Evaluation plan with synthetic and real-text protocols

The evaluation must quantify (i) whether interventions help relative to baseline and (ii) how close unlabeled selection gets to an oracle that chooses \(\alpha\) using ground truth.

### Synthetic experiments

**Latent semantic direction ground truth.** Generate synthetic residual-to-logit models where the true optimal intervention is known. Example: a low-dimensional semantic latent \(z\) controls the true token distribution, and extracted directions correspond to \(k\) known logit shifts. Evaluate the gap between:

- **Oracle selection:** \(\alpha^\*_{\text{oracle}} = \arg\min_\alpha -\log p_\alpha(y)\) using the true \(y\).
- **Unlabeled selection:** \(\alpha^\*_{\text{unsup}}\) using entropy, margin, stability, or masked self-consistency.

Report “oracle gap”:
\[
\Delta_{\text{gap}} = \mathbb{E}\left[\mathcal{L}(\alpha^\*_{\text{unsup}}) - \mathcal{L}(\alpha^\*_{\text{oracle}})\right].
\]

**Shift regimes.** Introduce controlled dataset shift (change token frequency, inject spurious correlations) to test known proxy failure patterns similar to those discussed in test-time adaptation analyses. citeturn0search21turn0search8

### Real-text evaluation protocols

**Standard language modeling (offline).** Use real corpora where the “label” is the next token for evaluation only:

- WikiText-103 for long-range article-level structure and standard perplexity reporting. citeturn7search0turn7search7  
- C4 for web-scale noisy text; use documented analysis of C4 to interpret failure modes and biases. citeturn7search19turn7search23  
- The Pile for domain diversity and high-entropy distribution mixtures. citeturn7search2turn7search12  
- OpenWebText as a WebText-style corpus replication. citeturn7search29turn7search3  

**Metrics.** Compute, for each test position:

- Perplexity or average NLL vs baseline. citeturn7search0  
- Top-k accuracy improvements.  
- Calibration proxies and uncertainty measures, using established confidence estimation and calibration frameworks for language models (token entropy, semantic entropy, stability-based features). citeturn1search4turn2search8turn1search1turn2search28  
- KL divergence to baseline \(D_{\mathrm{KL}}(p_\alpha\|p_0)\) to quantify how “aggressive” the method is, mirroring trust-region motivations. citeturn5search6turn5search1  

**Pseudo-label protocols.** For tasks beyond next-token LM (QA, reasoning), use pseudo-label evaluation methods: compare to retrieved evidence, apply human evaluation, and measure agreement across self-consistent samples. Self-consistency is a documented decoding strategy for improving reasoning accuracy without training. citeturn2search1

### Timeline for experiments

```mermaid
gantt
  title Experiment timeline for parameter-free semantic interventions
  dateFormat  YYYY-MM-DD
  axisFormat  %Y-%m-%d

  section Preparation
  Implement logit and residual intervention hooks         :a1, 2026-02-17, 7d
  Build unlabeled proxy library (entropy, margin, mask)   :a2, after a1, 10d

  section Synthetic validation
  Oracle vs unlabeled selection gap benchmarks            :b1, 2026-03-06, 14d
  Shift stress tests (spurious correlations, heavy tails) :b2, after b1, 10d

  section Real-text evaluation
  WikiText-103 and OpenWebText runs                       :c1, 2026-03-30, 14d
  C4 and The Pile subset runs                             :c2, after c1, 14d
  Calibration and stability analyses                      :c3, after c2, 10d

  section Human and task-level checks
  QA / factuality protocol with self-consistency          :d1, 2026-04-27, 14d
  Human-rated coherence and safety checks                 :d2, after d1, 10d
```

## Limitations, safety considerations, and open problems

### Fundamental limitations

**No-label impossibility.** Without labels or a guaranteed correct proxy, there is no general guarantee that any intervention improves accuracy for all contexts; “optimality” can only be with respect to assumed correlations between proxy metrics and correctness. This is consistent with broader findings that test-time self-supervision or entropy-based criteria can fail or require careful constraints. citeturn0search21turn0search8

**Proxy brittleness in language.** Language generation admits many semantically equivalent outputs, weakening token-level entropy as a correctness signal; work on semantic entropy was introduced precisely because token entropy can misrepresent uncertainty for free-form outputs. citeturn2search8turn1search4

**Lens mismatch and nonlinearity.** A fixed vocab lens \(V\) may not capture nonlinear downstream effects of residual edits, especially under layer normalization and deep residual dynamics. Transformer and normalization analyses emphasize that architectural details affect gradient flow and sensitivity, implying that lens accuracy can be context- and depth-dependent. citeturn6search23turn6search31turn6search4

### Safety and responsible deployment considerations

**Overconfidence and hallucination risk.** Heuristics that reduce entropy or increase margin can increase overconfidence and may worsen hallucination behavior if confidence is not well calibrated. This risk is consistent with empirical research that motivates uncertainty estimation and hallucination detection using entropy-based and stability-based estimators. citeturn2search28turn1search1turn1search4

**Conservative defaults.** Practical deployments should default to constrained interventions (KL or logit-bounded trust regions) and require stability checks before acting. Trust-region style constraints are specifically designed to prevent large harmful shifts, even when objectives are imperfect. citeturn5search6turn5search1

### Open problems

**Proxy design with guarantees for LLMs.** Developing unlabeled proxy objectives that correlate reliably with correctness in high-entropy text remains an open problem; recent work continues to propose alternative confidence metrics and critiques of entropy as sufficient. citeturn0search8turn1search1turn0search20

**Layer- and component-selection without supervision.** Methods like DoLa and other contrastive decoding approaches show that layerwise contrasts can improve factuality without training, but selecting the right internal signals per context is still nontrivial and may generalize imperfectly. citeturn1search11turn1search23

**Unlabeled calibration without learned parameters.** Much of calibration research uses fitted temperatures or post-hoc learned mappings, while the present constraint forbids learning. Finding broadly reliable parameter-free calibration rules for language models is an open direction, despite extensive calibration literature. citeturn0search6turn1search4turn1search0