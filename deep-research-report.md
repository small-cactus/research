# Persistent High-Order World Models in Small Transformers: Scale vs Architecture

## Executive summary

Small decoder-only Transformers (for example 4 layers, d_model = 128) often fail to form **predictive, persistent, high-order “world models”** in natural language because the training setup makes **cheap, local solutions** competitive, while the model’s limited representational bandwidth forces **feature interference and unstable semantics**. Empirically, next-token language modeling performance follows smooth scaling laws in parameter count, dataset size, and compute, with relatively weak dependence on “shape” (depth vs width) within broad ranges, which strongly implicates **scale as a major driver** of overall predictive performance. citeturn11view0turn13view0

But the evidence is equally strong that **architecture and learning-signal changes can move the needle even at fixed or modest scale**, especially for *persistence across long horizons*. Segment-level recurrence and explicit memory mechanisms (for example **Transformer-XL** recurrence caches, **Recurrent Memory Transformer** memory tokens, and compression-based long-term memory) materially improve long-context behavior and long-range dependency modeling relative to vanilla Transformers trained in the same general regime. citeturn59view0turn24view0turn27view0turn21view0turn40view0

Crucially, small models are not *incapable* of learning latent state in principle. In controlled domains like Othello move prediction, even very small models can linearly encode board state, and deeper variants more reliably use that state causally for decisions. This shows that “no world model” is not a hard architectural impossibility; it is typically an **optimization and inductive-bias outcome** under next-token training on high-entropy text. citeturn15view0turn17view0

**Bottom line:** Scale helps a lot and tends to make persistent semantics *more available*, but **scale alone is not sufficient** to reliably yield persistent high-order world models in the small-model regime. For models as small as the ones you described, the preponderance of evidence points to the need for **architectural constraints (persistent state, write channels, bottlenecks)** and/or **learning-signal changes (multi-step or multi-token objectives, auxiliary compression/consistency losses, decorrelated or sparse state updates)** to make persistence a locally optimal solution. citeturn24view0turn27view0turn40view0turn42view0turn50view0turn52view0

## What counts as a persistent high-order world model

In the literature that explicitly studies “world representations” inside sequence models, a **world model** is operationalized as internal activations that encode task-relevant latent state (for example, a game board) in a way that is (a) decodable (via probes) and ideally (b) **causally used** by the network’s decisions (validated by intervention). citeturn17view0turn15view0

For your question, the key property is **persistence**: a stable, low-dimensional (relative to context length) latent state that carries semantically meaningful variables across many tokens, rather than a fragile pattern spread thinly across many token positions. Architectures like **Transformer-XL** and memory-token recurrent Transformers also frame the problem this way: vanilla fixed-window training creates “context fragmentation,” and recurrence or memory is introduced to preserve information flow across segments. citeturn59view0turn24view0

A practical research definition that matches your “predictive persistent high-order model” wording is:

- A latent state \( s_t \) that is **predictive** of future observations beyond local n-grams (measurable by multi-step predictive metrics or long-distance evaluation).
- **Persistent** across long horizons, measurable by probes at varying distances, and ideally supported by causal tests (activation patching or state interventions).
- **High-order** in that it captures abstract variables (entities, relations, goals, discourse state) more than purely local lexical features.

The need for explicit evaluation is underscored by recent work showing that even when linear directions correlate with high-level concepts, those directions can **shift dramatically over the course of a conversation**, which can break any assumption of static “semantic axes.” citeturn19view0

## Scale effects and what scaling laws do and do not explain

### Smooth scaling of next-token loss

The classic empirical scaling-law result (from entity["company","OpenAI","ai research company"]) models test loss \(L\) under next-token training as a power law in parameter count \(N\) (in regimes where data is not the bottleneck), with an exponent around \( \alpha_N \approx 0.076 \). citeturn11view0

Using that specific fit \(L(N) = (N_c/N)^{\alpha_N}\) purely as an illustration (not as a claim about your exact setup), the decline in loss with scale is **real but shallow**. With \(N_c \approx 8.8 \times 10^{13}\) and \( \alpha_N \approx 0.076 \), the predicted loss values are:

| Non-embedding parameters \(N\) | Predicted \(L(N)\) from the fit |
|---:|---:|
| \(10^6\) | 4.02 |
| \(10^7\) | 3.37 |
| \(10^8\) | 2.83 |
| \(10^9\) | 2.38 |
| \(10^{10}\) | 1.99 |
| \(10^{11}\) | 1.67 |

These numbers come directly from the published scaling form and exponent and are meant to visualize the reality that, in next-token training, **huge scale increases can correspond to modest loss reductions**. citeturn11view0

This matters for your question because persistent “world modeling” is not directly optimized; it is only indirectly selected when it lowers loss. If a small model can get comparable loss reduction via local heuristics, it may never allocate scarce capacity to a stable latent state.

### Compute-optimal training and the “undertraining” angle

Compute-optimal scaling work from entity["company","Google DeepMind","ai research lab"] shows that for compute-optimal training one should scale model size and training tokens together (approximately doubling tokens when doubling parameters), and that many historical large models were undertrained relative to that principle. citeturn13view0turn12view0

For small models, the analogous implication is: if your experiments train tiny Transformers “to convergence” on limited high-entropy text, you can hit a regime where the model is both capacity-limited and signal-limited for long-range structure. That often yields **superficial pattern matching** rather than stable latent state (because long-range dependencies are sparse in raw token-level supervision).

### Scale alone does not guarantee persistence

Several empirical results weaken the hypothesis “scale alone yields persistent semantics”:

- Multi-token prediction as an auxiliary objective improves reasoning and induction-head development **at scale**, but can be worse than next-token baselines for small model sizes, implying that adding a richer learning signal may be exploitable only once sufficient capacity exists. citeturn42view0
- In an entity-state tracking benchmark, models of roughly comparable overall scale differed sharply depending on training data and regime: models in the GPT-3.5 family (trained with substantial code) exhibited non-trivial entity tracking, while text-focused pretraining did not reliably surface this capacity; smaller models could learn non-trivial tracking via supervised fine-tuning, but capability degraded for harder splits. citeturn44view0
- Representation-dynamics results show that even “linear concept directions” can drift across conversation context, meaning a model can behave as if it has internal “state updates,” but those updates are not necessarily stable, interpretable, or world-model-like in the way you want. citeturn19view0

Taken together, the literature supports a nuanced view: **scale increases the odds** that some persistent abstractions are representable and useful, but **architectural and objective choices strongly shape whether persistence is the path of least resistance**.

## Why small Transformers struggle with persistent semantics

### Residual-stream superposition and polysemanticity pressure

A core representational argument is that small models must pack “too many features into too few dimensions,” leading to **superposition**: many features are represented in overlapping subspaces, which creates interference and makes semantics fragile. Toy models show polysemanticity arising naturally from the drive to encode additional sparse features in limited dimensions, trading compression for interference that must be resolved nonlinearly. citeturn50view0

That toy-model story aligns with mechanistic interpretability observations in Transformers: superposition is a leading candidate explanation for why individual neurons or channels fail to align cleanly with single human concepts. citeturn50view0turn34view0

A related empirical thread is that enforcing structural constraints (for example weight sparsity) can encourage circuits where neurons and residual channels correspond to simpler concepts, and that scaling total parameter count can improve a capability-interpretability frontier even under sparsity constraints. This supports the idea that “more room” (scale) can reduce the need for extreme superposition for a fixed feature set, but also that **architectural constraints can reshape how representations are organized**. citeturn34view0

Work on monosemanticity proxies further suggests that feature decorrelation and sparsity are implicated in disentanglement, and proposes decorrelation regularization as an optimization tool to enhance monosemanticity. While this line is not “world models” per se, it is directly relevant to your diagnosis that high-order semantic structure gets “under-mixed” or “over-mixed” in the residual stream: decorrelation is one concrete way to impose structure on representation mixing. citeturn52view0

**Implication for a 128-d residual stream:** if the model must simultaneously encode (a) local lexical statistics, (b) syntax, (c) discourse entities, and (d) higher-order latent state, the cheapest equilibrium is often a patchwork of partially overlapping features that does not behave like a clean persistent state variable.

### Attention read vs write asymmetry and context fragmentation

Vanilla Transformers are powerful at **reading** from context (self-attention), but they do not have an explicit, persistent **writeable state** that evolves over time the way an RNN hidden state does. Self-attention recomputes representations from scratch each forward pass and, under training with fixed-length segments, can suffer from “context fragmentation” unless recurrence is added. citeturn59view0turn60view0

Transformer-XL addresses this by caching the previous segment’s hidden states and reusing them as extended context for the next segment (segment-level recurrence with stop-gradient across segments during training). citeturn59view0

Recurrent Memory Transformer goes further in a direction that is directly relevant to your “persistent model” requirement: it adds **special memory tokens** and passes them between segments, explicitly reserving capacity for global information and enabling recurrence with gradients flowing through memory across segments (BPTT over segments). citeturn24view0turn22view0

This addresses a key weakness you pointed at: global and local information stored in the same element-wise representations can “blur” global features, making them hard to access; dedicated memory tokens give the model a *place* to put slow-changing state. citeturn22view0

### Predictive bottlenecks and compression pressures

If you want persistent state, you usually need either:
- a **bottleneck** that forces information to be summarized into a compact state, or
- an external or extended memory whose write path is structured.

Both show up in architectures designed for long contexts:

- **Perceiver AR** compresses large inputs into a smaller latent array via cross-attention, then does deep processing in latent space. This is explicitly marketed as a way to capture long-range dependencies by conditioning outputs on very long contexts while keeping a smaller latent workspace. citeturn40view0turn39view0
- **Compressive Transformer** and related memory-extended models compress old activations instead of discarding them, using auxiliary reconstruction losses (auto-encoding or attention-reconstruction) to train the compression module without requiring gigantic backprop-through-time horizons. citeturn27view0
- Continuous long-term memory approaches (for example ∞-former) report perplexity gains on long-range datasets like PG19 and analyze attention to older memories, consistent with the idea that carefully designed memory helps capture book-level dependencies. citeturn21view0

These are architectural confirmations of your “predictive bottleneck” intuition: absent an enforced bottleneck, next-token training will often not pay the cost of maintaining stable, global latents.

## Training objective limitations and why next-token prediction often under-selects world models

### Next-token loss rewards local shortcuts

Next-token language modeling is an autoregressive density estimation objective. The original Transformer formulation emphasizes residual connections and layer normalization around sublayers, but it does not impose any specific constraint that some subspace must represent slow-changing state. citeturn60view0

In high-entropy domains like natural language, loss can often be reduced via:
- short-range lexical and syntactic statistics,
- retrieval-style heuristics from the recent context,
- shallow patterns that approximate deeper state tracking.

Benchmarks targeting recall illustrate how dominant simple retrieval can be: Zooology’s “associative recall” analysis attributes a large fraction of perplexity gap between architectures to the ability to recall prior in-context associations, and finds a 70M attention model outperforming a 1.4B gated-convolution model on associative recall. This reinforces that even “high-level” gains can be mediated by relatively direct retrieval patterns, not necessarily stable latent simulation. citeturn46view0

Long Range Arena results similarly show that simply increasing sequence length can lead to training failures (Path-X), and that long-context success is strongly task-dependent; this is consistent with the idea that next-token training does not robustly teach algorithmic long-horizon behavior unless it is strongly demanded by the task distribution. citeturn48view0

### When the data distribution forces state, small models can learn it

The Othello line of work provides direct evidence that a standard Transformer-style model can learn internal “world representations” when the training distribution forces consistent state tracking:

- An 8-layer GPT-style model trained only to predict legal Othello moves (no explicit rules given) learned internal representations of board state that could be decoded with probes, and interventions suggested causal relevance in some layers. citeturn17view0
- Follow-up work finds that even very small models down to 1 layer and 1 attention head can play Othello and contain linearly decodable board-state information, with probe accuracy increasing with depth; shallow models can encode but may be worse at using the representation causally. citeturn15view0

This strongly suggests that for your small-transformer regime, the main obstacle is not “Transformers cannot form world models,” but rather that in natural language settings the training signal is insufficiently shaped and the optimization landscape offers many cheaper non-world-model solutions.

### Multi-step and multi-token signals are closer to “world modeling” pressure

If you want stable high-order state, training signals that require predicting further into the future tend to increase pressure to model global structure.

Contrastive Predictive Coding argues that predicting further in the future reduces shared local information and forces models to infer more global structure (“slow features”) spanning many time steps. citeturn54view0turn53view0

Multi-token prediction for LLMs is a modern token-level analogue: predicting multiple future tokens from each position improves downstream performance and is reported to favor the development of induction heads and algorithmic reasoning, but notably its benefits are strongest at larger model sizes and can be unfavorable at small scale. citeturn42view0

That “helps at scale” pattern is consistent with your claim that small models may have weak internal models for high-order error prediction: richer objectives create pressure for high-order structure, but the model needs enough capacity and representational organization to exploit that pressure.

### Precision-weighting and online error-correction analogues

In predictive-coding neuroscience, the influence of prediction errors is modulated by “precision” (roughly confidence or reliability). citeturn4search0turn2search3

Standard Transformers do not maintain an explicit precision-weighted error channel; they backpropagate a global loss and update weights offline. However, there are ML mechanisms that act as partial analogues:

- **Dynamic evaluation** adapts a sequence model online via gradient descent on recent history, increasing probability assigned to recurring patterns and improving perplexity, effectively implementing a continual local error-correction loop at inference. citeturn55view0
- **Test-time learning for LLMs** proposes updating model parameters at test time to minimize input perplexity and selecting high-perplexity samples for efficiency, which is explicitly framed as adapting faster under distribution shift. citeturn55view1

These works support a concrete design direction: if you want something like “online error control” and persistent state, you can (a) add persistent memory variables, and (b) add mechanisms that adapt that memory (or a small parameter subset) preferentially based on uncertainty or surprise.

## Evidence table and practical interventions that promote persistence

### Cross-study comparison of persistence mechanisms

The table below focuses on what each study changes (scale vs architecture vs objective), what it measures, and what constitutes “persistent state evidence.”

| Study or line of work | What changes | Typical scale range reported | Tasks and metrics | Evidence of persistence and why it matters |
|---|---|---:|---|---|
| Scaling laws for next-token LMs | Scale (N, D, compute), minimal architecture variation | \(10^3\) to \(10^9\) params in experiments | Cross-entropy loss scaling; sample efficiency | Shows loss depends strongly on scale and weakly on model shape in broad ranges. This supports the claim that small models are genuinely capacity-limited. citeturn11view0 |
| Compute-optimal scaling | Scale allocation (tokens vs parameters) | 70M to 16B in sweeps; large-model comparisons | Eval across many tasks; token/parameter scaling guidance | Suggests many models are undertrained when tokens do not scale with parameters; relevant because insufficient data/compute can suppress emergence of long-horizon structure. citeturn13view0turn12view0 |
| Transformer-XL | Architecture (segment recurrence; relative positions) | 151M and larger in examples | PPL/BPC; effective context length; long text generation | Adds recurrence to address context fragmentation; extends usable context beyond fixed window, a prerequisite for persistent state. citeturn59view0turn58view0 |
| Recurrent Memory Transformer | Architecture (memory tokens + recurrence; BPTT) | Not the central scaling claim; focuses on memory size | Copy/reverse/associative retrieval; LM comparisons vs Transformer-XL | Adds explicit writeable memory tokens passed across segments, reserving capacity for global state and outperforming Transformer-XL on longer sequence tasks. citeturn24view0turn22view0 |
| Compressive Transformer | Architecture + auxiliary compression losses | Long-context LM scales (multi-layer) | Enwik8, WikiText-103, PG-19; PPL/BPC | Compresses old memories instead of discarding; trains compression with attention-reconstruction/auto-encoding objectives to maintain useful long-term info. citeturn27view0turn25view0 |
| Continuous long-term memory (∞-former) | Architecture (continuous LTM; sticky memories) | GPT-2 small fine-tunes and scratch-trained variants | Wikitext-103, PG19; PPL and grounded dialogue metrics | Reports perplexity improvements, larger gains on book data, and analyses attention patterns toward older memory; suggests memory structuring matters even without huge scale changes. citeturn21view0turn20view0 |
| Perceiver AR | Architecture (latent bottleneck + masked cross-attn) | Large contexts with deep latent stack | Context lengths up to 100k on copy task; language/music/audio tasks | Explicit bottleneck and long context conditioning; demonstrates perfect long-context pattern recognition on synthetic tasks and strong generative coherence on long-range domains. citeturn40view0turn39view0 |
| Othello “world representations” | Data/task forces state; probing and interventions | 8-layer, 512-d model in baseline | Legal move prediction; probe accuracy; interventions | Shows internal board state representations emerge and can be causally linked to decisions; supports feasibility of world models in Transformers. citeturn17view0 |
| Othello linear world models follow-up | Analysis across smaller models | Down to 1 layer, 1 head in claims | Linear probe accuracy by layer; intervention success | Shows very small models can encode state linearly; deeper models use it more causally, highlighting depth/capacity and usage gap. citeturn15view0 |
| Superposition toy models | Representation geometry under dimension pressure | Toy networks | Phase changes; interference; polysemanticity | Supports the mechanism that limited dimensions drive feature superposition and interference, plausibly destabilizing high-order semantics in small residual streams. citeturn50view0 |
| Multi-token prediction | Objective (predict k future tokens) | 300M to 13B in reported experiments | MBPP, HumanEval; small algorithmic tasks; induction head development claims | Benefits are stronger at larger sizes; can be worse at small sizes, suggesting objective improvements need capacity to yield persistent algorithmic structure. citeturn42view0 |
| Entity tracking benchmark | Evaluation task for state tracking | Models ranging from 250M to frontier APIs | Accuracy vs operation count | Finds tracking surfaces in code-trained models; fine-tuning can teach smaller models non-trivial tracking, implying it is learnable but not reliably induced by text-only pretraining. citeturn44view0 |

### Minimal architectural changes to encourage persistent semantics

A strong practical pattern across memory and bottleneck papers is: **add explicit, reserved state** and **structure how it is updated**.

One extremely small and testable change, inspired by memory-token and “register token” mechanisms, is to add a small number of persistent tokens that the model learns to use as a workspace. This idea appears in recurrent memory-token Transformers and is also proposed as a general “register token” remedy in Vision Transformers, with the claim that large, sufficiently trained models tend to repurpose redundant tokens as storage anyway. citeturn24view0turn38view0

```mermaid
flowchart TD
  A[Segment t tokens] --> B[Prepend read-state tokens]
  B --> C[Transformer block stack]
  C --> D[Emit next-token logits]
  C --> E[Extract write-state tokens]
  E --> F[State update rule]
  F --> G[Carry state to segment t+1]
  G --> H[Next segment tokens]
  H --> B
```

### Code-level sketch for a small-transformer persistent-state experiment

Below is pseudocode (deliberately generic; it does not assume your exact hyperparameters, tokenizer, or training regime). It combines: (1) recurrent state tokens (RMT-like), (2) a slow gated update (reduces interference), and (3) an optional multi-token auxiliary head (multi-token prediction) to increase long-horizon learning signal.

```python
# Pseudocode: persistent-state decoder-only Transformer training

init model trunk: TransformerDecoder(num_layers=L, d_model=D, ...)
init next_token_head
init multi_token_heads for k in {2..K} (optional, small K like 2 or 4)

# Persistent state tokens (M tokens) live in the same embedding space as normal tokens
state = learnable_parameter(shape=(M, D))  # initial state
tau = 0.05  # slow update rate (tune)
lambda_decor = 1e-3  # optional decorrelation penalty

for batch in dataloader:
    # Split long sequences into segments
    segments = split_into_segments(batch.tokens, seg_len=S)

    # Option: truncated BPTT across segments (unroll U segments)
    state_u = state
    total_loss = 0.0

    for seg in segments[:U]:
        # Build input: [STATE_READ] + segment tokens + [STATE_WRITE] (optional)
        x = concat(state_u, embed(seg))

        # Forward pass
        h = trunk(x)

        # Token logits for next-token LM
        logits_1 = next_token_head(h)

        # Optional multi-token prediction: predict next K tokens from each position
        if use_multi_token:
            logits_k = {k: head_k(h) for k in 2..K}

        # Compute LM losses on segment tokens only (exclude state positions)
        loss_ntp = cross_entropy(logits_1[token_positions], seg.targets)

        loss_mtp = 0.0
        if use_multi_token:
            for k in 2..K:
                loss_mtp += cross_entropy(logits_k[k][token_positions], seg.targets_shifted_by(k))

        # Extract updated state from the last M positions (or a designated slice)
        proposed = h[state_positions_last]

        # Slow gated update to reduce overwriting and encourage persistence
        gate = sigmoid(linear(proposed))  # shape (M, 1) or (M, D)
        delta = gate * (proposed - state_u)
        state_u = state_u + tau * delta

        # Optional: decorrelate state channels to fight superposition in small D
        # Example penalty: mean squared off-diagonal of Gram matrix
        G = (state_u @ state_u.T) / D
        decor_penalty = mean_square(G - diag(diag(G)))

        total_loss += loss_ntp + alpha_mtp * loss_mtp + lambda_decor * decor_penalty

    backprop(total_loss)
    optimizer.step()
```

This sketch directly targets the failure mode you described (high-order semantics failing to stay stable in the residual stream) by giving the model a persistent substrate and by making updates slow and optionally decorrelated. The memory-token recurrence motivation is consistent with the design of recurrent memory Transformers. citeturn24view0turn22view0 The decorrelation angle is supported by work linking monosemanticity and feature decorrelation. citeturn52view0 The multi-token auxiliary head pattern is consistent with multi-token prediction work, with the important caveat that it may not help unless the model and training regime can exploit it. citeturn42view0

### Experimental protocol to validate persistence and predictive usefulness

Because “world model” is easy to assert and hard to measure, protocols should evaluate (a) recall, (b) state tracking, (c) causal usage, and (d) stability.

**Datasets and tasks (mix synthetic + real):**
- **MQAR / associative recall** style tasks to measure long-range key-value recall, including versions designed to match real language statistics. citeturn46view0
- **Copy / associative retrieval / reverse** segmented tasks used in recurrent memory-token studies to stress long-range information passing. citeturn22view0turn24view0
- **Entity state tracking** tasks that require updating entity variables across sequences (accuracy vs number of operations). citeturn44view0
- Long-context language modeling benchmarks (for example PG19) where long-range dependencies are present and memory mechanisms have shown benefits. citeturn27view0turn21view0turn40view0
- Optional: a controlled “world-state” domain like Othello transcripts, where you can probe and intervene on interpretable latent state. citeturn17view0turn15view0

**Metrics for persistence and predictiveness:**
- **Distance-to-probe curve:** train a linear probe (or small MLP probe) to decode latent variables (entity state, board state, key-value bindings) from internal activations as a function of token distance; report accuracy vs distance. This is standard in the Othello and state-tracking approaches. citeturn17view0turn15view0turn44view0
- **Causal use tests:** activation patching or interventions that swap state representations and measure downstream token-logit changes, modeled after Othello intervention methodology. citeturn15view0turn17view0
- **Recall-sensitive perplexity slices:** evaluate perplexity specifically on tokens that are predicted by recalling earlier associations (“AR hits”) rather than overall average. citeturn46view0
- **Representation stability:** measure drift of learned “concept directions” or decoded state across conversation turns; this is motivated by evidence that linear concept representations can change substantially over a conversation. citeturn19view0

**Ablations that answer scale vs architecture directly:**
- Fix total training compute and data, then vary:
  - scale (layers, d_model),
  - architecture (baseline vs state tokens vs compression vs latent bottleneck),
  - objective (next-token only vs next-token + multi-token; next-token + contrastive future embedding). citeturn11view0turn42view0turn54view0turn24view0turn27view0turn40view0
- Evaluate whether small models with persistence mechanisms close the gap to larger baselines on state-tracking and recall-heavy metrics.

**Optional online error-control variant:**
- Compare static inference vs dynamic evaluation on long sequences to test whether online adaptation materially improves persistence of patterns and reduces long-horizon loss. citeturn55view0turn55view1

## Reasoned conclusion

The strongest evidence that “scale is primary” comes from the smooth and robust scaling relations for next-token loss and from the general observation that larger models are more sample-efficient and achieve lower loss under similar training recipes. citeturn11view0 Compute-optimal analyses reinforce that correct scaling of data and compute materially affects outcomes. citeturn13view0

However, the specific failure mode you care about, **predictive persistent high-order world models**, is not equivalent to “lower next-token loss.” It requires that the optimizer choose solutions that allocate capacity to slow-changing latent variables, and small models are structurally and representationally biased against that choice due to superposition/interference pressure and lack of explicit persistent writeable state. citeturn50view0turn59view0

Empirically, adding recurrence, memory tokens, compression objectives, and latent bottlenecks improves long-context behavior and state-like processing, even without scaling parameters by orders of magnitude, which means architectural and learning-signal changes are not optional details. citeturn59view0turn24view0turn27view0turn40view0turn21view0 Meanwhile, controlled domains (Othello) demonstrate that small models can encode world state when the task distribution forces it, implying that the usual failure in language is an emergent property of objective + data + capacity, not a hard impossibility. citeturn15view0turn17view0

**Answer to your central question:** In the small-transformer regime you described, the failure to form predictive persistent high-order world models is best explained by an interaction of **limited scale with architectural and learning-signal limitations**. Scale helps and is often necessary for robust emergence in unconstrained natural language, but for small models, **architectural mechanisms for persistent memory and structured update rules, plus objectives that reward multi-step structure, are typically required** to make persistent semantics a stable solution. citeturn24view0turn42view0turn54view0turn52view0turn46view0turn44view0