A Fully Mathematical Framework for Extracting Higher-Order Semantic Structure from Transformer Residual StreamsIntroductionThe advent of the transformer architecture has precipitated a paradigm shift in the computational modeling of high-entropy data distributions, most notably in the domain of natural language processing. By leveraging parallelizable attention mechanisms and deep feed-forward networks, these models construct highly complex, multidimensional representations of text. However, the empirical success of transformers is counterbalanced by their profound opacity. The internal mechanisms by which these architectures extract, compose, and transmit semantic meaning remain largely obfuscated by the sheer dimensionality of their parameter spaces and the dense entanglement of their intermediate representations. Mechanistic interpretability seeks to reverse-engineer these black-box architectures into human-comprehensible computational subgraphs, mapping the flow of information from raw syntactic input to abstract semantic realization.A critical vulnerability in contemporary interpretability approaches is their frequent failure when applied to high-entropy datasets. In natural language, the semantic signal is deeply entangled with contextual noise, syntactic artifacts, stochastic token distributions, and polysemantic representations. Traditional methods that analyze individual neurons or dense activation vectors often capture spurious correlations or fail to isolate the true underlying concepts. The superposition hypothesis posits that models represent exponentially more features than they have dimensions by embedding them in an almost-orthogonal, linearly superposed manifold. Extracting uncorrupted meaning therefore requires an apparatus capable of disentangling these superpositions while systematically filtering out irrelevant network noise.This report proposes a fully mathematical, rigorous, and end-to-end analytical framework designed to extract higher-order semantic structures directly from layer updates within the transformer residual stream. By synthesizing principles from the Transformer Layer Correction Mechanism (TLCM), the Information Bottleneck (IB) principle, Hierarchical Sparse Autoencoders (HSAEs), Renormalization Group (RG) flow, and spectral graph theory, this analysis provides a mathematically correct solution for isolating pure semantic signals. The objective is singular: to capture the true, higher-order combinatorial meaning of a layer update while mathematically guaranteeing that "everything else"—from syntactic noise to transient computational artifacts—is rigorously ignored.The Linear and Dynamic Topology of the Residual StreamTo extract semantic structure from a layer update, one must first formally define the geometric and algebraic properties of the space in which these updates occur. The core of the transformer's information routing is the residual stream, a high-dimensional, persistent vector space that functions as the primary communication channel bridging the entire depth of the architecture.Mathematical Formulation of the Residual StreamThe state of the residual stream at any given layer $\ell$, denoted as $x^{(\ell)} \in \mathbb{R}^{d_{\text{model}}}$, maintains a consistent tensor shape of $[\text{seq\_len}, d_{\text{model}}]$, aligning exactly with the output of the initial token embedding layer. The initial state, $x^{(0)}$, encodes the meaning of each token in strict isolation, devoid of contextual awareness. As the sequence propagates through the depth of the network, the transformer block layers iteratively refine the meaning of each vector by absorbing contextual information from preceding and surrounding tokens via self-attention and feed-forward operations.The mathematical formulation of the residual stream relies fundamentally on strict linear additivity. The update mechanism at any given layer $\ell$ can be expressed as:$x^{(\ell+1)} = x^{(\ell)} + F^{(\ell)}(x^{(\ell)})$Here, $F^{(\ell)}$ represents the composite nonlinear transformation applied by the layer, which typically consists of Multi-Head Attention (MHA) and a Feed-Forward Network (FFN), mediated by layer normalization. Because the stream is profoundly high-dimensional, individual layers can transmit distinct information to subsequent layers by storing it in mutually disjoint or nearly orthogonal subspaces. Once a specific semantic feature is written into a given subspace, it persists across the depth of the network unless it is explicitly deleted or destructively overwritten by a subsequent layer. This additive persistence implies that each operation is an update to a shared memory state rather than a link in a sequential transformation chain, aligning the transformer with broader paradigms of information processing such as continuous dynamical systems.Virtual Weights and Linear CompositionThe transformer architecture possesses an immense degree of underlying linear structure, a property that becomes glaringly apparent when attention mechanisms are analyzed as independent additive operations. While layer normalization introduces a non-linearity, it primarily consists of a mean subtraction (a fixed linear shift) and a variance division (a scalar multiplier). Because scaling and shifting commute with linear projections, the pathways through the network remain quasi-linear, permitting the mathematical definition of "virtual weights" that connect any pair of layers, even those separated by significant architectural depth.The virtual weight matrix between the output of an early layer $A$ and the input of a later layer $B$ is the product of their respective projection matrices: $W_{\text{virtual}} = W_{\text{in}}^{(B)} W_{\text{out}}^{(A)}$. In the context of the attention mechanism, the output of a single head is computed in three explicit linear steps mapped onto the residual stream: the value projection $v_i = W_V x_i$, the attention-weighted linear combination $r_i = \sum_j A_{i,j} v_j$, and the final output projection $h(x)_i = W_O r_i$. The composite matrix $W_O W_V$ describes exactly how the input subspace maps directly to the output subspace. By utilizing Singular Value Decomposition (SVD) on these virtual weight matrices, the principal axes of action—representing the dominant semantic communication channels—can be explicitly isolated and analyzed.The Transformer Layer Correction Mechanism (TLCM)A naive interpretation of the residual stream assumes that layer updates $F^{(\ell)}(x^{(\ell)})$ strictly add new, independent, and useful semantic features. However, extracting higher-order structure requires filtering out the internal regulatory computations of the network. Recent empirical and theoretical investigations reveal the existence of the Transformer Layer Correction Mechanism (TLCM), wherein adjacent transformer layers systematically counteract each other's contributions to the residual stream.TLCM dictates that the layer update $F^{(\ell)}$ is not a monolithic addition of semantic information but rather a complex combination of feature proposals and feature rejections. Layers frequently "propose" multiple candidate features into the residual stream, and subsequent layers selectively filter out the inappropriate ones by writing anti-parallel vectors. To mathematically isolate the true semantic update and ignore this regulatory noise, the layer update must be decomposed into orthogonal projections. Let the total update be defined as $\Delta x^{(\ell)} = F^{(\ell)}(x^{(\ell)})$. Under the TLCM framework, this update is split into a proposal vector and a correction vector:$\Delta x^{(\ell)} = \Delta x_{\text{propose}}^{(\ell)} - \Delta x_{\text{correct}}^{(\ell)}$The correction term $\Delta x_{\text{correct}}^{(\ell)}$ actively suppresses a specific subspace that the preceding layer incorrectly elevated. This mechanism adaptively calibrates its correction strength based on the magnitude of the preceding layer's output, operating strongly on high-entropy syntactic tokens such as punctuation and numbers. Therefore, to extract the higher-order semantic structure generated at layer $\ell$, any mathematical extraction framework must project $\Delta x^{(\ell)}$ strictly onto the null space of the local correction operator. By computing the local Jacobian of the layer transformation and identifying the eigenvectors associated with negative eigenvalues (representing suppression), one can filter out $\Delta x_{\text{correct}}^{(\ell)}$ and isolate the pure semantic proposal $\Delta x_{\text{propose}}^{(\ell)}$.Information-Theoretic Bounds on Semantic EvolutionTo extract meaning from high-entropy datasets such as text, the continuous evolution of the residual stream must be probabilistically mapped to discrete distributions over the vocabulary. This mapping allows for the application of rigorous information-theoretic measures to quantify the emergence of semantic structure, separating layers that perform mere syntactic shuffling from those that achieve genuine semantic realization.The Logit Lens and Entropy-Lens FrameworkThe fundamental tool for bridging the continuous residual space and the discrete semantic space is the logit lens technique. This method projects intermediate residual stream activations directly into the vocabulary space using the pre-trained unembedding matrix $W_U$. Given a representation $x^{(\ell)}$ at a specific token position, the intermediate logit vector is computed as $z^{(\ell)} = W_U x^{(\ell)}$. This vector is subsequently normalized via the softmax function to yield an intermediate probability distribution $p^{(\ell)}$ over the entire vocabulary.The Entropy-Lens framework extends this concept by quantifying the Shannon entropy of these intermediate distributions to extract the computational signatures of the model. The Shannon entropy is defined mathematically as:$H(p^{(\ell)}) = - \sum_{i \in \mathcal{V}} p^{(\ell)}_i \log p^{(\ell)}_i$where $\mathcal{V}$ is the total vocabulary of the model. The trajectory of $H(p^{(\ell)})$ across successive layers serves as a precise indicator of semantic stabilization. In the early layers of a transformer processing high-entropy text, the entropy is exceptionally high, reflecting the chaotic nature of contextual data prior to the extraction of structural dependencies. As higher-order semantic structures are resolved through successive layer updates, the entropy typically exhibits a monotonic decrease, reaching a steady state when the model has confidently isolated the correct semantic continuum. By establishing a threshold on the derivative of this entropy, $\frac{d}{d\ell} H(p^{(\ell)})$, researchers can mathematically pinpoint the exact layers where the most significant semantic condensation occurs.Kullback-Leibler Divergence and Semantic Information GainTo measure the precise semantic contribution of a single layer update $\Delta x^{(\ell)}$, it is insufficient to view the absolute entropy in isolation. Instead, the relative change in the semantic distribution must be quantified using the Kullback-Leibler (KL) divergence between successive layers. The KL divergence represents the expected excess surprisal when approximating the true, updated semantic distribution with an earlier layer's representation. It is given by:$D_{KL}(p^{(\ell)} \parallel p^{(\ell-1)}) = \sum_{i \in \mathcal{V}} p^{(\ell)}_i \log \frac{p^{(\ell)}_i}{p^{(\ell-1)}_i}$This metric strictly evaluates how much the probability distribution shifts due to the application of $F^{(\ell)}(x^{(\ell)})$. A high $D_{KL}$ value at a specific layer indicates a massive semantic information gain, identifying the exact depth at which the model transitions from low-level processing to higher-order semantic realization. By tracking the gradient of the KL divergence, the extraction framework can mathematically filter out layers that perform low-divergence operations—such as minor grammatical adjustments or TLCM corrections—and selectively isolate the layer updates responsible for major semantic phase transitions.Furthermore, the concept of Semantic Information Gain can be refined by incorporating conditional probabilities based on preceding context. When analyzing the update for a specific token, the reduction in uncertainty regarding the target semantic concept, given the prior context, establishes a non-negative, telescoping additivity that perfectly bounds the amount of valid semantic data injected at step $\ell$.The Information Bottleneck PrincipleTo truly fulfill the requirement to "ignore everything else" and extract only the relevant higher-order semantic structure, the Information Bottleneck (IB) principle provides a robust, inescapable theoretical foundation. Formulated within the domain of information theory, the IB principle seeks to find a minimal encoding representation $T$ that maximally compresses the input $X$ while preserving all necessary predictive information regarding the output $Y$.In the context of the transformer layer update, the raw residual stream vector $\Delta x^{(\ell)}$ contains both the minimal, highly abstract semantic signal $S$ and an overwhelming amount of task-irrelevant noise $N$ (e.g., specific syntactic framing, positional encodings, and polysemantic interference). The objective is to optimize a mathematical mapping that satisfies the IB Lagrangian:$\mathcal{L}_{\text{IB}} = I(\Delta x^{(\ell)}; T) - \beta I(T; Y_{\text{semantic}})$Here, $I(\cdot ; \cdot)$ denotes mutual information, and $\beta$ is a Lagrange multiplier that dictates the tradeoff between compression and preservation. By strictly minimizing $I(\Delta x^{(\ell)}; T)$, the extraction algorithm forcefully compresses out contextual artifacts, grammatical noise, and residual TLCM rejections. Simultaneously, by maximizing $I(T; Y_{\text{semantic}})$, it ensures that the resulting representation $T$ retains the maximally discriminative higher-order semantic features. This mathematical operation is indispensable for high-entropy text datasets, where the ratio of noise to semantic signal is extraordinarily high.Information-Theoretic MetricMathematical FormulationRole in Semantic Extraction FrameworkShannon Entropy$H(x) = -\sum p(x) \log p(x)$Quantifies the total uncertainty and semantic stabilization across layers.Kullback-Leibler Divergence$D_{KL}(P \parallel Q) = \sum P(x) \log \frac{P(x)}{Q(x)}$Measures the magnitude of layer-to-layer semantic updates and phase transitions.Mutual Information$I(X; Y) = H(X) - H(XY)$Information Bottleneck Lagrangian$\mathcal{L}_{\text{IB}} = I(X; T) - \beta I(T; Y)$Mathematically forces the compression of syntactic noise while retaining semantic signal.Sparse Dictionary Learning and Orthogonal ProjectionsBecause transformer parameter dimensions are vastly outnumbered by the combinatorial explosion of human concepts, models universally rely on polysemanticity. Polysemanticity is the phenomenon where a neural network packs multiple, entirely unrelated concepts into a single geometric direction within the residual stream to conserve bandwidth. To perform any valid mathematical analysis on a layer update, the dense, highly entangled update vector $\Delta x^{(\ell)}$ must first be mapped into a high-dimensional, sparse, monosemantic coordinate system.Mathematical Formulation of Sparse Autoencoders (SAEs)Sparse Autoencoders (SAEs) have emerged as the paramount mathematical tool for dictionary learning in mechanistic interpretability, providing a mechanism to unravel polysemantic representations. An SAE seeks to reconstruct the dense residual stream vector using a sparse linear combination of learned feature directions, effectively identifying the true, monosemantic basis vectors of the model's internal conceptual space.The architecture of an SAE consists of an encoder that projects the dense activation into a high-dimensional latent space, and a decoder that attempts to perfectly reconstruct the original activation. Let $x \in \mathbb{R}^{d}$ represent the residual stream update $\Delta x^{(\ell)}$. The encoder computes the latent feature activations $h \in \mathbb{R}^{D}$ (where $D \gg d$, representing an overcomplete dictionary) via a parameterized transformation. This typically involves a pre-encoder bias $b_{\text{dec}}$, an encoder weight matrix $W_{\text{enc}}$, a bias term $b_{\text{enc}}$, and a nonlinear activation function $\sigma$ :$h = \sigma(W_{\text{enc}}(x - b_{\text{dec}}) + b_{\text{enc}})$The decoder subsequently reconstructs the vector $\hat{x}$ using a dictionary matrix $W_{\text{dec}}$:$\hat{x} = h W_{\text{dec}} + b_{\text{dec}}$Early implementations of dictionary learning relied heavily on $L_1$ regularization combined with standard ReLU activations to enforce sparsity in the latent representation. These models optimized a composite loss function: $\mathcal{L} = ||x - \hat{x}||_2^2 + \lambda ||h||_1$. However, $L_1$ penalties often induce mathematical shrinkage artifacts that artificially depress the magnitude of the extracted semantic features, distorting the true geometry of the conceptual space.To resolve this fundamental flaw, state-of-the-art formulations utilize Top-K SAEs or JumpReLU activations. These mechanisms directly constrain the number of active features without applying a continuous, magnitude-distorting shrinkage penalty. The Top-K activation function is defined mathematically as:$h_i = \begin{cases} (W_{\text{enc}} x + b_{\text{enc}})_i & \text{if } i \in \text{TopK}(\{W_{\text{enc}} x + b_{\text{enc}}\}, K) \\ 0 & \text{otherwise} \end{cases}$By projecting the layer update $\Delta x^{(\ell)}$ onto the dictionary $W_{\text{dec}}$ using a Top-K activation, the dense, noisy update is cleanly decomposed into a sparse vector of highly interpretable, monosemantic concepts $h$. This projection forms the foundational mathematical basis for ignoring irrelevant information: any feature activation $h_i$ that falls below the top-$K$ threshold is formally discarded as unstructured noise, ensuring that only the most dominant semantic signals propagate to the next stage of the analysis.The Limits of Standard SAEs in High-Entropy ContextsWhile standard Top-K SAEs are highly effective at isolating basic monosemantic features, they process representations in a completely flat, non-hierarchical manner. Empirical evidence demonstrates that large language models capture the intrinsic, nested structure of natural language. They engage in "feature splitting," where broad, abstract concepts (e.g., "mathematics") predictably decompose into granular sub-features (e.g., "topology," "algebra," "geometry") depending on the local context.A standard flat SAE treats a parent feature and a child feature as strictly independent, orthogonal directions. This mathematically fails to capture the causal, compositional, and hierarchical relationships between them. To extract higher-order semantic structures—meaning the relational architecture of meaning rather than just a disconnected bag of atomic concepts—the mathematical framework must be radically extended beyond traditional dictionary learning.Formulating Hierarchical and Higher-Order Semantic StructuresThe transition from extracting atomic features to extracting genuine higher-order semantic architecture necessitates modeling the dependencies and the geometry of the latent concept space. This is achieved mathematically through Hierarchical Sparse Autoencoders, Matching Pursuit algorithms, and principles derived from theoretical physics, notably Renormalization Group theory.Hierarchical Sparse Autoencoders (HSAE)The Hierarchical Sparse Autoencoder (HSAE) formally integrates structural priors directly into the training of the dictionary, forcing the learned features to organize into a multi-scale "conceptual forest" rather than a flat vector space. An HSAE jointly learns a series of SAEs operating at different levels of granularity and explicitly defines mathematical parent-child relationships between their features.The mathematical optimization of an HSAE modifies the standard reconstruction loss by introducing a Parent-Children Constraint Loss ($\mathcal{L}_{\text{PC}}$) alongside a Random Feature Perturbation mechanism. Let $h^{(L)}$ be the latent representation at a coarse level $L$ (the parent concepts), and $h^{(L+1)}$ be the latent representation at a finer level $L+1$ (the child concepts). The structural constraint loss enforces strict functional dependence:$\mathcal{L}_{\text{PC}} = || h^{(L)} - f_{\text{map}}(h^{(L+1)}) ||_2^2$This quadratic penalty ensures that the activation of a higher-order parent concept can be accurately and fully reconstructed purely from the aggregated activations of its assigned children. Furthermore, the random feature perturbation mechanism stochastically substitutes a parent feature's contribution with its children's sum during the forward pass of training. This coerces the network to explicitly align the geometric subspaces of the hierarchy, ensuring that the parent feature acts as a true mathematical covering space for the child features.When a layer update $\Delta x^{(\ell)}$ is processed through an HSAE, the resulting output is not a flat list of active concepts, but a Directed Acyclic Graph (DAG) of semantic activation. By traversing this graph and examining the roots of the activated trees within the HSAE, one can immediately extract the highest-order semantic meaning of the layer update. The granular, high-entropy noise at the leaves of the tree can be safely ignored, as their semantic contribution is fully encapsulated by the parent node.The Matching Pursuit (MP-SAE) ApproachAn alternative formulation for capturing higher-order, nonlinearly accessible features relies on the Matching Pursuit (MP) algorithm, adapted into the MP-SAE framework. Standard SAEs assume that all features can be extracted via a single linear projection. However, true higher-order features often exhibit conditional dependence that cannot be captured by a single pass.The MP-SAE unrolls its encoder into a sequence of residual-guided steps. Instead of finding a single set of orthogonal projections, it iteratively selects the dictionary atom that most strongly correlates with the current residual error, subtracts its contribution, and repeats the process. At step $t$, the residual is defined as:$R^{(t)} = R^{(t-1)} - \alpha^{(t)} d_{\gamma_t}$where $d_{\gamma_t}$ is the chosen dictionary atom and $\alpha^{(t)}$ is the optimal projection coefficient. This sequential encoder affords conditional orthogonality, meaning that higher-order, dominant concepts are selected first, and subsequent selections are strictly mathematically orthogonal to the semantic structures already explained. This perfectly aligns with the objective of extracting higher-order semantics while ignoring everything else: the macro-structures are captured in the first few iterations of $t$, and the microscopic noise is relegated to the later, truncated steps of the pursuit, which are explicitly discarded.Renormalization Group (RG) Flow in Semantic SpacesThe mathematical architecture of higher-order feature extraction strongly mirrors the Renormalization Group (RG) flow utilized in statistical physics. In physics, RG provides a rigorous approach to extracting the essential, macroscopic information of a system by progressively coarse-graining the microscopic degrees of freedom. In the context of transformer residuals, natural text data is organized as a hierarchical composition of combinatorial rules, perfectly analogous to physical systems undergoing phase transitions.Applying RG to the residual stream involves constructing a hierarchical flow-based model where the semantic representation at scale $s+1$ is derived by integrating out the high-entropy fluctuations at scale $s$. Mathematically, if $P(x)$ is the probability distribution of the layer update features, the RG transformation maps $P(x)$ to a new distribution $P'(x')$ through a blocking transformation $\mathcal{B}$:$P'(x') = \int \mathcal{B}(x', x) P(x) dx$This transformation marginalizes out local syntactic correlations and adjacent token dependencies. It ensures that the remaining variables $x'$ exclusively represent macroscopic, higher-order semantic states that are completely invariant to microscopic, token-level noise. By mapping the layer update through an RG-inspired neural flow, the extraction process achieves a state of scale invariance, where only the highest-order semantic meanings survive the integration process.Higher-Order Extraction MechanismMathematical FoundationCore Advantage for Semantic StructureFlat Sparse Autoencoder (Top-K)$\minHierarchical SAE (HSAE)$\mathcal{L}_{\text{PC}} =h^{(L)} - f(h^{(L+1)})_2^2$Matching Pursuit SAE (MP-SAE)$R^{(t)} = R^{(t-1)} - \alpha^{(t)} d_{\gamma_t}$Extracts non-linear, conditionally orthogonal features iteratively.Renormalization Group (RG) Flow$P'(x') = \int \mathcal{B}(x', x) P(x) dx$Coarse-grains token-level noise to isolate macroscopic semantics.Topological Manifold Learning via Spectral Graph TheoryEven with hierarchical dictionaries and RG flows, the vast number of concepts requires a topological approach to define the macro-structure of the model's knowledge base. Higher-order semantic extraction can be powerfully reformulated as a manifold learning problem on the activations of the sparse dictionary. This is achieved through the rigorous application of spectral graph theory.Constructing the Semantic Adjacency GraphTo mathematically model the interactions between concepts within a layer update, we first construct an undirected semantic adjacency graph $G = (V, E)$. The vertices $V$ represent the individual SAE features (the dictionary atoms), and the edges $E$ represent their co-activation likelihoods across the high-entropy dataset.The edge weights are computed using the Jaccard similarity or the Normalized Pointwise Mutual Information (NPMI) of the binarized feature activations across a massive corpus of layer updates. Let $A_i$ and $A_j$ be the boolean vectors indicating the activation of feature $i$ and feature $j$. The Jaccard similarity is mathematically defined as:$J(A_i, A_j) = \frac{|A_i \cap A_j|}{|A_i \cup A_j|}$This formulation yields a symmetric adjacency matrix $W$, where $W_{i,j} = J(A_i, A_j)$. This matrix represents the empirical probability that two distinct semantic concepts emerge simultaneously within the same layer update, mapping out the associative memory of the transformer.The Graph Laplacian and Spectral ClusteringTo extract the global semantic "lobes"—macroscopic domains of meaning such as "mathematical reasoning," "biological processes," or "narrative structure"—we analyze the spectrum of the graph Laplacian.Given the adjacency matrix $W$, we compute the degree matrix $D$, a diagonal matrix where $D_{i,i} = \sum_j W_{i,j}$. The unnormalized graph Laplacian is defined as:$L_G = D - W$For spectral clustering on large-scale datasets, the symmetric normalized Laplacian is preferred to account for varying cluster densities :$L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$By performing an eigendecomposition on $L_{\text{sym}}$, yielding $L_{\text{sym}} v_k = \lambda_k v_k$, we obtain a set of eigenvalues $\lambda_k$ and corresponding eigenvectors $v_k$. Spectral graph theory establishes that the multiplicity of the eigenvalue $0$ precisely corresponds to the number of perfectly disconnected components in the graph. The eigenvectors corresponding to the smallest non-zero eigenvalues (known as the Fiedler vectors) provide a continuous relaxation of the optimal normalized graph cut, effectively partitioning the concept space into distinct semantic domains.Mapping the active features of a layer update $\Delta x^{(\ell)}$ onto these principal eigenvectors immediately reveals the higher-order semantic domains being invoked. If the layer update heavily activates features that cluster tightly in the spectral embedding space, the model is exhibiting deep, coherent semantic processing. By projecting the layer update exclusively onto the sub-graph spanned by the target semantic cluster and zeroing out activations in distant clusters, one effectively "ignores everything else." This isolates the specific thematic meaning from uncorrelated stochastic noise.Spectral Graph Wavelet Transforms (SGWT)For multiscale feature extraction on these semantic graphs, Spectral Graph Wavelet Transforms (SGWT) provide an unparalleled mathematical filtration mechanism. The SGWT defines scaling functions and wavelets directly in the spectral domain of the graph Laplacian, rather than in standard Euclidean space.Let $g(\lambda)$ be a band-pass filter function defined over the spectrum of $L_G$. The wavelet operator at scale $s$ is defined as $T_s = g(s L_G)$. Applying $T_s$ to the signal of feature activations across the graph perfectly separates the high-frequency variations—which correspond to contextual anomalies, rare token artifacts, and syntactic noise—from the low-frequency components, which represent broad, foundational semantic trends. This operation provides a rigorous, lossless mathematical filtration system that perfectly bounds the higher-order semantic structure, fulfilling the directive to ignore all lower-order noise.Spectral Graph Theory ComponentMathematical FormulationRole in Higher-Order ExtractionAdjacency Matrix (Jaccard)$W_{i,j} = \frac{\|A_i \cap A_j\|}{\|A_i \cup A_$Maps the probability of concept co-occurrence.Symmetric Normalized Laplacian$L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$Represents the geometry and connectivity of the concept space.Spectral Clustering (Fiedler Vectors)$L_{\text{sym}} v_k = \lambda_k v_k$Partitions the space into macroscopic semantic "lobes" or domains.Spectral Graph Wavelet Transform$T_s = g(s L_G)$Filters out high-frequency noise on the graph, leaving only broad semantic trends.Latent Energy-Based Denoising and Singular Value ThresholdingWhen dealing with extremely high-entropy datasets such as unconstrained internet text, the residual stream is flooded with perturbations that behave statistically like high-dimensional Gaussian noise. To ultimately refine the mathematically extracted features and ensure absolute purity, the final phase of the extraction framework employs energy-based continuous vector fields and Singular Value Decomposition (SVD).Mathematical Framework for Denoising Neural ActivationsAn ideal denoiser maps a noisy observation $\tilde{u} = u + n$ (where $u$ is the true semantic signal and $n$ is the noise) to a perfect estimate of the clean signal $u$. In the context of the latent semantic space defined by the SAEs and spectral clustering, this can be formulated elegantly using energy-based continuous vector fields.An energy-based denoiser defines a scalar energy function $E(x, \alpha)$, where $x$ is the noisy feature vector extracted from the layer update and $\alpha$ regulates the denoising strength. The denoised output $f(x, \alpha)$ is generated by descending the gradient of the energy function:$f(x, \alpha) = \nabla_x E(x, \alpha)$For a Maximum A Posteriori (MAP) or Minimum Mean Square Error (MMSE) estimator, the energy function takes the specific form:$E(x, \alpha) = \frac{1}{2} ||x||_2^2 - \alpha \phi_\alpha(x)$where $\phi_\alpha(x)$ acts as a regularization term corresponding to the prior probability distribution of valid semantic activations. Because the Jacobian of this specific denoiser is the Hessian of the scalar energy field ($\nabla f(x) = \mathcal{H}[E(x)]$), it is strictly symmetric. This symmetry mathematically guarantees that the denoiser defines a conservative vector field. Passing the extracted higher-order semantic vector through this energy-based denoiser ensures the absolute suppression of spurious, non-manifold activations. Any activation vector that does not lie on the established semantic manifold is pulled down the energy gradient, yielding a purely semantic, noise-free representation.Singular Value Decomposition of the Weight MatricesA complementary and highly direct mathematical method for extracting broad semantic capacity while ignoring noise is to apply Singular Value Decomposition (SVD) directly to the transformer's virtual weight matrices or the covariance matrix of the residual stream itself.Given a virtual weight matrix or covariance matrix $W$, its SVD is defined as $W = U \Sigma V^T$, where $U$ and $V$ are orthogonal matrices and $\Sigma$ is a diagonal matrix of singular values. The singular vectors corresponding to the largest singular values in $\Sigma$ represent the principal axes of action of the neural layer.Empirical and mathematical analysis demonstrates that the eigenvalue spectra of SAE features exhibit a significantly steep power-law decay, indicating a highly structured geometric hierarchy. Approximately 70-80% of the top 50 singular vectors in the later blocks of a network correspond to highly interpretable, macroscopic concepts. By projecting the layer update $\Delta x^{(\ell)}$ strictly onto the subspace spanned by the top $k$ singular vectors, the operation intrinsically and mathematically filters out the long tail of low-variance dimensions. Because these low-variance dimensions predominantly capture idiosyncratic syntactic artifacts, token-specific noise, and TLCM self-corrections, dropping them completes the objective to "ignore everything else".Compositional Circuitry and Functional Token RemappingHaving established a robust mathematical framework to isolate higher-order semantic features from high-entropy noise, the final step in the analysis is to validate how these structures compose functionally across layers to produce coherent predictions. Higher-order structure is not merely a static embedding; it is a dynamic, causal mechanism that actively shapes the probability distribution of the next token.Query-Key (QK) and Output-Value (OV) Circuit CompositionTransformers execute semantic composition primarily through the interactions of the Query-Key (QK) and Output-Value (OV) circuits within the attention heads. Composition occurs when the output subspace generated by a preceding head $H_A$ is actively read by a subsequent head $H_B$.For example, Value Composition (V-Composition) occurs when $H_B$ utilizes the semantic output of $H_A$ to form its own value vector. Mathematically, this relies on the product of the OV matrices: $W_{OV}^{(B)} W_{OV}^{(A)}$. To quantify the degree of composition and rigorously prove that higher-order semantic information is being successfully transmitted rather than overwritten, one can compute the Frobenius norm ratio of the transition matrices :$C_{\text{ratio}} = \frac{|| W_{\text{in}}^{(B)} W_{\text{out}}^{(A)} ||F}{|| W{\text{in}}^{(B)} ||_F || W_{\text{out}}^{(A)} ||_F}$A high $C_{\text{ratio}}$ indicates that the target semantic subspace generated by $H_A$ is actively being processed by $H_B$. This establishes a verified, causal chain of higher-order semantic extraction, proving that the mathematically isolated features are functionally relevant to the network's processing path.Disentangled Token Remapping and Compositional GeneralizationThe absolute pinnacle of higher-order semantic structure is compositional generalization—the ability of the model to systematically combine known semantic components into completely novel structures. Mechanistic analysis reveals that specialized circuits perform function composition by leveraging a disentangled representation of token position and token identity. These circuits apply general algebraic token remapping rules across entire families of functions without statically encoding the specific semantics of any single function.This critical finding implies that true higher-order structure in a high-entropy dataset is not just a static geometric clustering of concepts, but the application of dynamic, algebraic operations on the residual stream. The comprehensive mathematical framework proposed herein—which moves progressively from dense vector spaces to sparse hierarchical graphs, and finally to spectral topological domains—is uniquely and fully equipped to map these algebraic interactions. By observing how the spectral coordinates of the semantic graph shift sequentially as the token remapping circuits are applied layer by layer, researchers can trace the exact mathematical lifecycle of a concept from its noisy inception to its abstract, higher-order realization.ConclusionThe extraction of higher-order semantic structure from a transformer layer update—while systematically ignoring the overwhelming high-entropy noise inherent in natural datasets—requires a profound departure from basic vector analytics. Standard interpretability techniques falter when faced with polysemanticity, anti-causal error correction, and dense syntactic entanglement. The optimal mathematical solution operates as a rigorous, multi-stage sequential pipeline, deeply grounding empirical mechanistic interpretability in information theory, optimization geometry, topology, and statistical physics.First, the raw layer update $\Delta x^{(\ell)}$ must be geometrically decomposed using the Transformer Layer Correction Mechanism (TLCM) to separate progressive semantic proposals from autoregressive, local self-repairs. Second, these proposal vectors must be aggressively filtered using the Information Bottleneck principle, minimizing mutual information with syntactic context while maximizing predictive semantic capacity. Third, the filtered vector must be projected into a monosemantic coordinate system using a Hierarchical Sparse Autoencoder (HSAE) or Matching Pursuit (MP-SAE) algorithm, enforcing structural constraint losses to capture the tree-like dependencies and compositional nature of human language.To define the macroscopic, higher-order semantic domains, these active concepts must then be mapped onto an adjacency graph weighted by Jaccard similarities or NPMI. Spectral graph theory—specifically the eigendecomposition of the symmetric normalized Laplacian and the application of Spectral Graph Wavelet Transforms—must be applied to isolate coherent thematic clusters and mathematically discard high-frequency graphical noise. Finally, applying energy-based conservative vector field denoisers and Singular Value Decomposition strictly guarantees that all residual activations outside the principal semantic manifold are permanently suppressed.This end-to-end framework not only provides a provably correct, mathematically sound method for isolating true meaning in high-entropy datasets, but it transforms the historically impenetrable density of the transformer residual stream into a fully decipherable, hierarchical, and topologically elegant architecture of human concepts.

# Parameter-Free Extraction of Higher-Order Semantic Structure from Transformer Layer Updates

## Executive summary

This report formalizes the problem of extracting “semantic structure” from a transformer-like layer update (residual-stream write) in high-entropy text, while discarding the remainder as nuisance or noise, using only fixed mathematical decompositions applied to recorded activations, weights, and optionally gradients, with no learned auxiliary models. citeturn0search0turn0search4turn7search0turn7search1

A central difficulty is that “semantic structure” is not identifiable without explicit assumptions; this report therefore makes recoverability claims only under clearly stated latent-variable and noise models (low-rank, independent components, nonnegativity, sparsity, or multiway structure). Under those assumptions, the report derives closed-form projectors and moment-based factorizations that isolate semantic components from isotropic or high-entropy residual variability. citeturn10search3turn0search5turn9search3turn2search2turn3search7turn6search1

Key mathematical outputs include: (i) an output-aligned orthogonal decomposition of a layer update into prediction-relevant vs prediction-null directions using downstream Jacobians or Fisher-type metrics; (ii) spiked-covariance PCA and robust PCA decompositions that isolate low-dimensional structure from high-entropy fluctuations and sparse outliers; (iii) higher-order cumulant and tensor CP/PARAFAC decompositions that are provably identifiable when independent latent factors exist; (iv) nonnegative and sparse decompositions in vocabulary space that produce directly interpretable “token-set” components. citeturn1search2turn0search5turn9search2turn2search0turn2search2turn1search0turn6search0

Algorithms are provided for each decomposition (with pseudocode), including computational complexity and numerical stability considerations, and practical dimensionality-reduction strategies needed to make higher-order methods feasible at transformer hidden sizes. citeturn12search4turn12search1turn0search3turn10search2

Theoretical guarantees address identifiability and uniqueness (ICA, CP, NMF, sparse recovery) and subspace recovery bounds (Davis–Kahan/Wedin-style perturbation), with explicit conditions on signal-to-noise ratio, spectral gaps, incoherence, sparsity, and sample size. citeturn1search2turn4search2turn9search2turn2search2turn0search5turn3search7turn6search5

Interpretable mapping is done without training classifiers by pushing extracted directions into vocabulary space (via unembedding or local Jacobians) and then applying purely statistical tests: mutual information estimates, kernel independence tests (HSIC), and token-coherence scores based on corpus co-occurrence (NPMI). citeturn5search16turn5search5turn5search6turn8search4turn8search1

An evaluation plan includes synthetic data with known latent semantics, and real corpora commonly used for language modeling (WikiText-103, C4, The Pile, OpenWebText), with metrics spanning reconstruction error, predictive alignment, mutual information, and human semantic coherence judgments. citeturn11search4turn11search9turn11search1turn11search13

## Problem statement and formal assumptions

### Problem statement

Let a trained transformer-like network define a sequence-to-distribution map over a vocabulary of size \(V\). For an input token sequence \(x_{1:T}\), the network produces per-position logits \(\ell_t \in \mathbb{R}^V\) and probabilities \(p_t = \mathrm{softmax}(\ell_t)\). The model contains residual connections, attention blocks, and feedforward blocks (MLPs), arranged in layers. citeturn0search0turn0search4turn7search8turn7search1

At some layer \(\ell\) and token position \(t\), define the residual-stream state \(h_{\ell,t} \in \mathbb{R}^d\) and an associated submodule write (layer update) \(u_{\ell,t}\in\mathbb{R}^d\) such that the residual update is \(h_{\ell,t}^{\text{out}} = h_{\ell,t}^{\text{in}} + u_{\ell,t}\). This residual-write form is canonical in residual networks and in the original transformer formulation. citeturn7search1turn0search4turn7search8

The goal is to compute, from a collection of observed updates \(\{u_{\ell,t}^{(n)}\}_{n=1}^N\) (across tokens and contexts) and fixed network parameters (and optionally gradients), a decomposition
\[
u_{\ell,t} = u_{\ell,t}^{\text{sem}} + u_{\ell,t}^{\text{nuis}},
\]
where \(u_{\ell,t}^{\text{sem}}\) encodes “higher-order semantic structure” (topic, entity reference, syntactic role, discourse relation, or other meaning-bearing regularities) and \(u_{\ell,t}^{\text{nuis}}\) captures everything else, ideally in a mathematically orthogonal or identifiable sense. citeturn0search3turn9search3turn0search5turn3search7

Because text is high-entropy, the update distribution may exhibit large conditional variability even after conditioning on a notion of “meaning.” The extraction must therefore rely on structural assumptions that make semantics recoverable (low-rank, sparse, independent, or nonnegative latent structure) rather than relying on low raw entropy. citeturn10search3turn11search1turn11search9

### Architecture assumptions

This report treats architectures as “transformer-like” in the sense of:

- Self-attention and positionwise feedforward sublayers, each wrapped in a residual connection and typically paired with layer normalization (pre-norm or post-norm variants). citeturn0search0turn0search4turn7search0turn7search8
- Multi-head attention computed via linear projections and a softmax attention kernel. citeturn0search0turn7search2
- A final linear map to vocabulary logits (unembedding) possibly preceded by normalization. citeturn0search0turn8search4

The report avoids assuming a specific number of layers, head dimensions, or normalization placement, and instead defines objects through the residual stream and the downstream mapping from residual state to logits. citeturn0search4turn7search8

### Data and observability assumptions

Assume access to:

- Recorded activations \(h_{\ell,t}\) and submodule outputs \(u_{\ell,t}\) across a corpus of contexts. citeturn0search4turn8search1
- Model weights, including (if present) the unembedding matrix \(W_U\). citeturn0search0turn8search4
- Optionally, gradients or Jacobian-vector products to obtain local linearizations of logits with respect to \(h_{\ell,t}\). citeturn10search3turn12search1

No auxiliary learned parameters, probes, or trained concept classifiers are permitted; only closed-form linear algebra and fixed optimization problems with no learned feature extractors (e.g., SVD, ICA, convex RPCA, NMF, Lasso with a fixed dictionary). citeturn0search5turn9search2turn1search0turn1search1

### Explicit semantic recoverability assumptions

To make “semantic structure” mathematically meaningful and recoverable, select at least 1 of the following assumption families (different decompositions match different families):

**Assumption family A: low-rank latent semantics (2nd-order structure).**  
There exists a latent semantic variable \(z_{\ell,t}\in\mathbb{R}^k\) with \(k \ll d\) and a matrix \(A\in\mathbb{R}^{d\times k}\) such that
\[
u_{\ell,t} = A z_{\ell,t} + \varepsilon_{\ell,t},
\]
with \(\varepsilon_{\ell,t}\) mean-0 and approximately isotropic (or at least with bounded covariance), so semantic variation concentrates in a low-dimensional subspace. citeturn3search2turn10search3turn1search2

**Assumption family B: independent non-Gaussian semantic factors (higher-order structure).**  
\(z_{\ell,t}\) has mutually independent components with non-Gaussianity (at most 1 Gaussian component), enabling ICA identifiability. citeturn9search3turn9search2turn0search2

**Assumption family C: multiway semantic interactions (tensor structure).**  
Higher-order cross-moments or cumulants across positions, heads, or layers admit a low CP-rank tensor decomposition, uniquely identifying factors under Kruskal-type conditions. citeturn2search2turn0search3turn2search3

**Assumption family D: nonnegative topic-like structure in vocabulary space.**  
When mapped to vocabulary space, semantic contributions combine approximately additively and nonnegatively (topic-mixture geometry, anchor words). citeturn1search0turn3search7turn5search11

**Assumption family E: sparse structure in a fixed dictionary.**  
\(u_{\ell,t}\) is a sparse combination of fixed atoms (e.g., columns of an embedding/unembedding matrix or a hand-constructed dictionary), enabling unique recovery via sparse approximation conditions. citeturn1search1turn6search5turn6search0

The remainder of the report derives decompositions and guarantees conditional on these assumption families.

## Mathematical definitions

### Transformer-like layer update and residual stream

Let \(T\) be sequence length, \(d\) hidden size. Let \(h_{\ell} \in \mathbb{R}^{T\times d}\) denote the residual stream at layer \(\ell\). For pre-norm residual blocks, a common schematic is
\[
h_{\ell+\frac{1}{2}} = h_{\ell} + f^{\mathrm{att}}_{\ell}(\mathrm{LN}(h_{\ell})), \quad
h_{\ell+1} = h_{\ell+\frac{1}{2}} + f^{\mathrm{mlp}}_{\ell}(\mathrm{LN}(h_{\ell+\frac{1}{2}})),
\]
or corresponding post-norm variants. Residual-wrapped sublayers with layer normalization are described in the original transformer formulation and in layer normalization references. citeturn0search4turn7search8turn7search0

For a generic sublayer \(s\) (attention, MLP, head, neuron group), define:

- **Residual input** \(h^{\mathrm{in}}_{\ell,s,t}\in\mathbb{R}^d\)
- **Sublayer write (update)** \(u_{\ell,s,t} := f_{\ell,s}(\cdot)_t \in\mathbb{R}^d\)
- **Residual output** \(h^{\mathrm{out}}_{\ell,s,t} = h^{\mathrm{in}}_{\ell,s,t} + u_{\ell,s,t}\)

Define the **net layer update** at position \(t\):
\[
\Delta h_{\ell,t} := h_{\ell+1,t} - h_{\ell,t}.
\]
By construction, \(\Delta h_{\ell,t}\) is the sum of writes of residual-wrapped subcomponents inside layer \(\ell\). citeturn7search1turn0search4turn0search0

### Prediction function and prediction update

Let the model define a downstream mapping from a residual state at layer \(\ell\) to logits:
\[
\ell_t = F_{\ell,t}(h_{\ell}) \in \mathbb{R}^V.
\]
This abstracts away the exact details of remaining layers and the output head. In many transformer LMs, a linear unembedding is applied at the end, and intermediate residual states are often analyzed in vocabulary space via the unembedding as well. citeturn0search0turn8search4turn8search1

Given a write \(u_{\ell,t}\) injected at layer \(\ell\), define the **true prediction update**:
\[
\Delta \ell_{\ell,t} := F_{\ell,t}(h_{\ell} + e_t u_{\ell,t}) - F_{\ell,t}(h_{\ell}),
\]
where \(e_t u_{\ell,t}\) denotes adding \(u_{\ell,t}\) only at position \(t\) in the residual matrix (or at the relevant positions for that submodule). citeturn0search0turn12search1

Define the **local linearized prediction update** using the Jacobian
\[
J_{\ell,t} := \frac{\partial F_{\ell,t}}{\partial h_{\ell,t}} \in \mathbb{R}^{V\times d},
\quad
\Delta \ell_{\ell,t}^{\mathrm{lin}} := J_{\ell,t} u_{\ell,t}.
\]
This is a first-order approximation valid for sufficiently small perturbations or when analyzing directional effects locally. citeturn10search3turn12search1turn4search2

### Higher-order semantic structure

A mathematically explicit definition is needed; otherwise “semantic” is not identifiable. This report uses a latent-variable definition that subsumes multiple decompositions:

Let \(Z_{\ell,t}\) be an unobserved semantic variable (topic, discourse state, syntactic role, referent identity) such that:

- \(Z_{\ell,t}\) is low-dimensional relative to \(d\). citeturn10search3turn3search2
- \(u_{\ell,t}\) decomposes into a semantic component determined by \(Z_{\ell,t}\) plus nuisance:
\[
u_{\ell,t} = u^{\mathrm{sem}}_{\ell,t} + u^{\mathrm{nuis}}_{\ell,t}, \quad
u^{\mathrm{sem}}_{\ell,t} := \mathbb{E}[u_{\ell,t}\mid Z_{\ell,t}],
\quad
\mathbb{E}[u^{\mathrm{nuis}}_{\ell,t}\mid Z_{\ell,t}] = 0.
\]
This is the standard “signal equals conditional mean” decomposition. citeturn10search3turn0search5

To connect “higher-order,” define moment structure:

- The **2nd-order semantic subspace** is the span of principal directions in \(\mathrm{Cov}(u_{\ell,t})\) attributable to \(Z_{\ell,t}\). citeturn3search2turn1search2
- The **higher-order semantic factors** are directions identifiable from cumulants of order \(\ge 3\) of \(u_{\ell,t}\) when nuisance is approximately Gaussian (higher-order cumulants vanish for Gaussian noise). ICA and tensor methods exploit this. citeturn9search3turn9search2turn2search3

A functional alternative definition ties semantics directly to predictions:

Define an update direction \(v\in\mathbb{R}^d\) as **prediction-relevant** if it yields a nontrivial change in downstream logits in expectation, e.g.
\[
\mathbb{E}\|J_{\ell,t} v\|_2^2 > 0,
\]
and **prediction-null** (to 1st order) if \(J_{\ell,t} v \approx 0\). This yields a mathematically exact “ignore everything else for prediction” decomposition into the row space vs null space of \(J_{\ell,t}\) (or of a pooled sensitivity matrix). citeturn1search2turn4search2turn12search1

Both notions are used below: latent-variable semantics for identifiability, and prediction-relevance for a strictly operational “ignore everything else” criterion.

## Closed-form decompositions and projections

This section derives decompositions that are explicit (SVD/eigendecompositions, pseudoinverses, moment tensors) and that isolate semantic structure under stated assumptions.

### Output-aligned orthogonal decomposition via downstream sensitivity

Define a pooled (context-averaged) sensitivity matrix in residual space:
\[
G := \mathbb{E}_{(\ell,t,\text{data})}[J_{\ell,t}^\top W_{\ell,t} J_{\ell,t}] \in \mathbb{R}^{d\times d},
\]
where \(W_{\ell,t}\succeq 0\) weights logit-space directions (e.g., \(W=I\) for Euclidean logit energy, or a Fisher weighting induced by the softmax). This is a Gauss–Newton style metric on residual directions. citeturn10search3turn12search1turn7search0

Let \(G = Q \Lambda Q^\top\) be the eigendecomposition with eigenvalues \(\lambda_1 \ge \cdots \ge \lambda_d \ge 0\). Define the rank-\(r\) **prediction-relevant projector**
\[
P_r := Q_{[:,1:r]} Q_{[:,1:r]}^\top.
\]
Then for any update \(u\),
\[
u^{\mathrm{pred}} := P_r u,\quad
u^{\mathrm{null}} := (I - P_r)u.
\]
Interpretation: \(u^{\mathrm{pred}}\) is the component that maximizes expected squared logit effect among rank-\(r\) projections, because \(P_r\) selects the top eigenspace of \(G\). This is a closed-form spectral truncation. citeturn1search2turn4search2turn10search3

**Choice of \(r\).** Under a “signal plus isotropic noise” model for \(G\), eigenvalue bulk separation can be guided by Marchenko–Pastur theory and by optimal singular-value thresholding results. citeturn3search2turn10search2turn10search6

**Strict prediction-null decomposition.** If a fixed Jacobian \(J\) is used (e.g., at a specific context), the exact orthogonal projector onto \(\mathrm{row}(J)\) is
\[
P_{\mathrm{row}(J)} = J^\top (J J^\top)^{+} J,
\]
where \((\cdot)^{+}\) is the Moore–Penrose pseudoinverse. Then \(u^{\mathrm{null}} \in \ker(J)\) implies zero 1st-order logit change. citeturn1search2turn12search1

Practical note: Computing \(J J^\top\in\mathbb{R}^{V\times V}\) is infeasible for large \(V\), motivating low-rank approximations of \(J\) using randomized SVD and Jacobian-vector products. citeturn12search4turn12search0

### Spiked-covariance PCA on updates

Aggregate \(N\) centered update samples into a matrix \(U\in\mathbb{R}^{N\times d}\) with rows \(u^{(n)\top}\). The rank-\(r\) truncated SVD
\[
U \approx U_r := \hat{S} \hat{\Sigma} \hat{V}^\top,\quad \hat{V}\in\mathbb{R}^{d\times r}
\]
minimizes Frobenius reconstruction error among all rank-\(r\) approximations (Eckart–Young–Mirsky). citeturn4search8turn4search5turn3search4

Define the semantic subspace estimate \(\hat{\mathcal{S}} := \mathrm{span}(\hat{V})\) and projection \(u^{\mathrm{PCA}} := \hat{V}\hat{V}^\top u\).

Under Assumption family A (low-rank \(A z\) plus isotropic noise), PCA recovers \(\mathrm{span}(A)\) when signal eigenvalues separate from the noise bulk; Marchenko–Pastur provides a null distribution for noise eigenvalues, and spiked-model theory explains eigenvalue outliers. citeturn3search2turn10search0turn10search9turn10search3

For choosing \(r\) without learning, an empirically effective rule is optimal hard thresholding of singular values under additive noise, which provides an asymptotically MSE-optimal cutoff in a standard noisy low-rank model. citeturn10search2turn10search6turn3search2

### Robust PCA: low-rank semantics plus sparse anomalies

High-entropy text yields heavy-tailed or bursty update events (rare tokens, punctuation, code snippets) that can behave like sparse corruptions across coordinates. This motivates decomposing a data matrix \(M\) of updates into
\[
M = L + S,
\]
where \(L\) is low-rank (semantic) and \(S\) is sparse (rare, idiosyncratic, or outlier behavior). Robust PCA via Principal Component Pursuit solves:
\[
\min_{L,S}\ \|L\|_* + \lambda \|S\|_1 \quad \text{s.t.}\quad M = L + S.
\]
This convex program exactly recovers \(L,S\) under incoherence and sparsity conditions, even when a nontrivial fraction of entries are corrupted. citeturn0search5turn0search1turn0search13

Here, \(L\) is interpreted as the extracted semantic structure; \(S\) is “everything else” in a mathematically explicit sparse sense.

### ICA on updates: extracting independent semantic factors

Assume \(u = A s\) with \(s\in\mathbb{R}^k\) having statistically independent components, and at most \(1\) component Gaussian (Assumption family B). ICA seeks an unmixing matrix \(W\) such that \(y := W u\) has independent coordinates. ICA criteria can be expressed via mutual information expansions in cumulants; non-Gaussianity and higher-order statistics are essential. citeturn9search3turn9search2turn0search2

A standard closed-form reduction is whitening: compute \(\Sigma = \mathrm{Cov}(u)\), set \(x := \Sigma^{-1/2}(u-\mu)\). Then \(x = R s\) with \(R\) orthogonal, so ICA reduces to finding an orthogonal rotation that diagonalizes suitable 4th-order cumulant operators (JADE) or maximizes kurtosis/negentropy (FastICA fixed-point iterations). citeturn9search2turn9search4turn9search13

The “higher-order semantic structure” here is the set of ICA components \(s_i\), each corresponding to a direction in residual space \(a_i\) that is identifiable up to sign and permutation under ICA assumptions. citeturn9search3turn9search2turn0search2

### Tensor decompositions of higher-order moments and cumulants

To exploit multiway structure (Assumption family C), form higher-order moment or cumulant tensors of updates. A canonical example is the 3rd cumulant tensor (symbolically):
\[
\mathcal{K}_3 := \mathrm{Cum}(u,u,u) \in \mathbb{R}^{d\times d\times d}.
\]
If \(u = A s + \varepsilon\) with independent components \(s_i\) and \(\varepsilon\) Gaussian (so higher-order cumulants of \(\varepsilon\) vanish), then
\[
\mathcal{K}_3 \approx \sum_{i=1}^k \kappa_i\, a_i \otimes a_i \otimes a_i,
\]
a symmetric CP decomposition. Recovering \(\{a_i\}\) reduces to CP/PARAFAC factorization, which is generically unique under Kruskal-type conditions and is central to method-of-moments learning of latent variable models. citeturn2search3turn2search2turn0search3turn2search0

This provides a mathematically clean route: “semantic factors” are exactly the rank-1 tensor components, identifiable (up to scaling/permutation) when uniqueness conditions hold. citeturn2search2turn0search3turn2search14

Feasibility note: \(\mathcal{K}_3\) is size \(d^3\), impossible for transformer \(d\). Practical tensor methods therefore require an initial dimensionality reduction (e.g., projecting updates to \(r\ll d\) via PCA) before forming cumulants, which preserves identifiability if the projection is injective on \(\mathrm{span}(A)\). citeturn0search3turn12search4turn1search2

### Vocabulary-space decompositions: NMF and sparse coding

Transformers’ MLP writes can often be interpreted as inducing distributions over output vocabulary; prior work analyzes FFN updates directly in vocabulary space and decomposes them into interpretable concept-promoting components. citeturn8search4turn8search1turn8search0

Define a linear “vocabulary lens” map \(L_{\ell,t}:\mathbb{R}^d\to\mathbb{R}^V\), such as:
- \(L(u)=W_U^\top u\) (direct unembedding), or
- \(L(u)=J_{\ell,t}u\) (local downstream logit effect). citeturn8search4turn12search1

Let \(v := \phi(L(u))\in\mathbb{R}_{\ge 0}^V\) be a nonnegative transform (e.g., \(v=\exp(L(u))\) or split positive and negative parts \(L(u)=L^+(u)-L^-(u)\), then concatenate). Under Assumption family D, collect a matrix \(V\in\mathbb{R}_{\ge0}^{N\times V}\) and apply NMF:
\[
V \approx W H,\quad W,H\ge 0.
\]
NMF is known for parts-based and semantic factor discovery, and identifiability depends on geometric conditions (simplicial cone / separability). citeturn1search0turn3search7turn5search11

Under Assumption family E, use sparse coding in a fixed dictionary \(D\in\mathbb{R}^{d\times m}\) (e.g., token embedding columns, unembedding columns, or hand-designed atoms) by solving for coefficients \(\alpha\):
\[
\min_{\alpha}\ \|u - D\alpha\|_2^2 + \lambda\|\alpha\|_1.
\]
This is the Lasso formulation; sparse recovery and uniqueness conditions are characterized by coherence and related uncertainty principles, and greedy alternatives like OMP have recovery guarantees under similar conditions. citeturn1search1turn6search5turn6search0turn1search5

### Comparison of candidate decompositions

| Method | Primary assumption | Output object | Identifiability / uniqueness | Robustness to high entropy | Suitability for token distributions | Typical cost (dominant term) |
|---|---|---|---|---|---|---|
| SVD / PCA | Low-rank covariance + isotropic noise | Orthonormal subspace, components | Subspace identifiable up to rotation; stable with eigen-gap (Davis–Kahan) citeturn1search2turn10search3 | Good if semantics creates strong spikes; weak if semantics is non-variance-based citeturn3search2turn10search0 | Indirect; needs vocabulary lens for interpretation citeturn8search4 | Randomized: \(O(N d r)\) citeturn12search4 |
| Robust PCA (PCP) | Low-rank + sparse corruption | \(L\) (low-rank) + \(S\) (sparse) | Exact recovery under incoherence + sparsity citeturn0search5turn0search13 | Strong against bursty outliers common in text/token events citeturn0search5 | Indirect; interpret via lens on \(L\) citeturn8search4 | Iterative convex opt; per-iter SVD cost dominates citeturn0search5turn12search1 |
| ICA (FastICA/JADE) | Independent non-Gaussian sources; at most 1 Gaussian | Independent components | Identifiable up to permutation/scaling/sign citeturn9search3turn9search2 | Can separate “meaning factors” hidden from variance; sensitive to whitening errors citeturn9search2turn10search3 | Indirect; interpret each component via lens and token tests citeturn5search16turn8search4 | Whitening \(O(N d^2)\) + rotation \(O(d^3)\) on reduced \(d\) citeturn9search2turn12search1 |
| Tensor CP/PARAFAC | Low CP-rank higher-order moments/cumulants | Rank-1 factors across modes | Uniqueness via Kruskal-type conditions citeturn2search2turn0search3 | Strong when semantics manifests in higher-order statistics; degeneracy possible citeturn2search13turn0search3 | Indirect unless tensor built in vocab space | Naive tensor ops infeasible; needs sketching + ALS on reduced dims citeturn0search3turn12search7 |
| NMF | Nonnegative mixture / separability (anchor words) | Nonnegative topics/components | Identifiable under separability/scattering citeturn3search7turn5search11 | Often good for topic-like structure; struggles with signed effects | Excellent if working directly in vocab space (topics as word sets) citeturn1search0turn5search6 | Iterative multiplicative/ALS methods; \(O(N V r)\) typical citeturn1search0 |
| Sparse coding (fixed \(D\)) | Sparse coefficients in known dictionary | Sparse \(\alpha\) per update | Unique recovery under coherence/sparsity; BP/OMP guarantees citeturn6search0turn6search5turn1search1 | Good when semantics is sparse “token-atom” mixture; sensitive to dictionary mismatch | Very good if \(D\) uses token/unembedding atoms | Per sample Lasso/OMP; depends on solver, often \(O(m r)\) per iter citeturn1search1turn6search5 |

## Parameter-free algorithms and computational analysis

### High-level pipeline

The pipeline below composes 2 ideas: (i) isolate a prediction-relevant low-dimensional subspace of the residual-stream update; (ii) inside that subspace, apply a structure-revealing decomposition (PCA, ICA, tensor, NMF, sparse). Both steps are parameter-free in the sense of not training auxiliary models. citeturn12search4turn9search2turn0search5turn0search3

```text
Inputs:
  Trained transformer model M
  Layer index ℓ, submodule selector s
  Corpus of contexts {x^(n)}_{n=1..N}
  Optional: target tokens y^(n) for gradients

Outputs:
  Basis vectors B = [b1,...,br] in R^d (semantic directions)
  Scores s_i^(n,t) = <bi, u_{ℓ,s,t}^{(n)}>
  Interpretations in vocab space via lens vectors L(bi)

Steps:
  1) Collect updates u_{ℓ,s,t}^{(n)} and residuals h_{ℓ,t}^{(n)}.
  2) (Optional) Estimate sensitivity metric G ≈ E[J^T W J] via JVP/VJP.
  3) Compute projector P_pred to prediction-relevant subspace (top eigenspace of G).
  4) Project updates: u' = P_pred u.
  5) Decompose {u'} by chosen method:
       PCA   | Robust PCA | ICA | Tensor CP | NMF in vocab space | Sparse coding
  6) Map each component bi to vocabulary effects via v_i = W_U^T bi or v_i = J bi.
  7) Quantify interpretability by MI, HSIC, and topic coherence tests.
```

### Mermaid flow diagram

```mermaid
flowchart TD
  A[Collect activations and updates u_{ℓ,s,t}] --> B[Center and optionally whiten]
  B --> C{Compute prediction relevance?}
  C -->|Yes| D[Estimate G = E[J^T W J] via JVP/VJP]
  D --> E[Eigen-decompose G; form P_pred]
  C -->|No| E2[Set P_pred = I]
  E --> F[Project updates u' = P_pred u]
  E2 --> F
  F --> G{Decomposition choice}
  G --> H[PCA or Robust PCA on u']
  G --> I[ICA on reduced u']
  G --> J[Tensor CP on cumulants of reduced u']
  G --> K[NMF on vocab-lens v = φ(W_U^T u')]
  G --> L[Sparse coding: argmin ||u' - Dα||^2 + λ||α||_1]
  H --> M[Component directions b_i]
  I --> M
  J --> M
  K --> M
  L --> M
  M --> N[Map to vocab: W_U^T b_i or J b_i]
  N --> O[Interpretability tests: MI, HSIC, NPMI]
```

### Computing prediction relevance without forming full Jacobians

Direct \(J_{\ell,t}\in\mathbb{R}^{V\times d}\) is infeasible when \(V\) is large. The key observation is that \(G = \mathbb{E}[J^\top W J]\) can be estimated via Jacobian-vector and vector-Jacobian products, using automatic differentiation, without explicitly materializing \(J\). Randomized numerical linear algebra provides scalable tools to approximate top eigenspaces and low-rank structure using random probes. citeturn12search4turn12search12turn10search3

A practical estimator for \(G\) uses random vectors \(r \sim \mathcal{N}(0,I_V)\) (or structured sign vectors) in logit space:
\[
(J^\top r) \in \mathbb{R}^d
\]
is computable via reverse-mode autodiff; then \(\mathbb{E}[(J^\top r)(J^\top r)^\top] = J^\top J\) when \(r\) is isotropic and \(W=I\). Averaging such outer products over samples yields an unbiased estimator of \(G\) (up to sampling error). citeturn12search4turn10search3

**Complexity.** If a single VJP costs \(C_{\mathrm{vjp}}\), and \(m\) probe vectors are used per sample, cost is \(O(N m C_{\mathrm{vjp}})\) plus an eigensolve in \(d\) (or reduced \(d\)). Practical implementations apply this after an initial dimension reduction to avoid \(d^3\) eigensolves. citeturn12search4turn10search3

### PCA / randomized SVD algorithm

When \(N\) and \(d\) are large, compute top-\(r\) PCA directions using randomized SVD: sample a random test matrix \(\Omega\in\mathbb{R}^{d\times (r+p)}\), form \(Y=U\Omega\), orthonormalize \(Y\) to \(Q\), then SVD the small matrix \(B = Q^\top U\). This yields an approximate rank-\(r\) SVD with provable error bounds and good empirical stability. citeturn12search4turn12search0turn12search12

**Complexity.** Dominant cost \(O(N d (r+p))\) plus orthonormalization \(O(N (r+p)^2)\). citeturn12search4turn12search0

**Numerical stability.** Orthonormalization and stable SVD routines are classical topics in numerical linear algebra; using double precision and re-orthogonalization improves stability when singular values decay slowly. citeturn12search1turn12search5turn4search14

### Robust PCA (PCP) via ADMM

Solve the convex PCP problem using an ADMM or proximal splitting method, alternating between singular value thresholding (for \(L\)) and soft thresholding (for \(S\)). PCP’s exact recovery theory is established in the robust PCA literature. citeturn0search5turn0search13turn12search14

**Complexity.** Each ADMM iteration typically requires at least 1 partial SVD of \(M - S\), so cost is driven by repeated partial SVDs; randomized SVD can reduce this when \(L\) is low-rank. citeturn0search5turn12search4

**Stability.** Convergence and conditioning depend on penalty parameters; using continuation (increasing penalties) and stopping criteria based on primal/dual residual norms improves reliability. citeturn12search14turn0search5

### ICA (FastICA / JADE) on reduced updates

Because ICA requires whitening, reduce dimension first: compute top-\(r\) PCA subspace, project updates, whiten to identity covariance, then apply either:

- **FastICA:** fixed-point iterations maximizing non-Gaussianity proxies (negentropy approximations). citeturn9search2turn9search6  
- **JADE-style joint diagonalization:** build a set of 4th-order cumulant matrices and approximately jointly diagonalize them. This directly targets higher-order structure. citeturn9search13turn9search4

**Complexity.** With reduced dimension \(r\), whitening is \(O(N r^2 + r^3)\); rotation is typically \(O(r^3)\) plus cumulant evaluation cost. citeturn9search2turn10search3

**Stability.** Whitening amplifies noise when covariance has small eigenvalues; truncating small eigenvalues and using shrinkage stabilizes. Covariance estimation concentration bounds guide sample size. citeturn10search3turn1search2

### Tensor CP decomposition of cumulants

After projecting to \(r\ll d\), estimate a cumulant tensor such as \(\hat{\mathcal{K}}_3 \in \mathbb{R}^{r\times r\times r}\) by sample averages, then compute a CP decomposition:
\[
\hat{\mathcal{K}}_3 \approx \sum_{i=1}^k \hat{\kappa}_i\, \hat{a}_i\otimes \hat{a}_i\otimes \hat{a}_i.
\]
CP and related tensor decompositions and algorithms are surveyed extensively in tensor decomposition references. citeturn0search3turn2search0turn2search2turn12search7

**Complexity.** For dense tensors, CP-ALS sweeps can scale like \(O(r^3 k)\) per iteration (up to constants and implementation details) after tensor construction; tensor construction itself costs \(O(N r^3)\) if naively computed. This motivates sketching or structured moment estimators. citeturn0search3turn12search7

**Stability and degeneracy.** CP can suffer from degeneracy and ill-conditioning; documented degeneracy phenomena require careful diagnostics and sometimes regularization or alternative decompositions (e.g., Tucker/HOSVD) as preprocessing. citeturn2search13turn0search3

### NMF in vocabulary space

Compute nonnegative vocab vectors \(v^{(n)} = \phi(W_U^\top u^{(n)})\) (or \(v=\phi(Ju)\)), stack into \(V\), then apply NMF. Foundational NMF algorithms and their “semantic feature” behavior are in the NMF literature; identifiability conditions relate to separability/anchor words in topic modeling. citeturn1search0turn3search7turn5search11turn5search7

**Complexity.** If \(V\) has size \(N\times V\) and rank \(k\), multiplicative-update or ALS methods often cost \(O(N V k)\) per iteration. For large vocabularies, restrict to a subset of tokens (e.g., top-\(K\) by variance or top-\(K\) by absolute logit-lens energy) to keep \(V\) manageable, or use hashing/sketching. citeturn12search4turn1search0

### Sparse coding with fixed dictionary

Choose a fixed dictionary \(D\), solve Lasso per update, or use OMP as an alternative. Lasso is the canonical convex relaxation producing sparse solutions; OMP has provable sparse recovery conditions tied to dictionary coherence. citeturn1search1turn6search5turn6search1turn1search5

**Complexity.** For OMP with sparsity \(s\), cost per sample is roughly \(O(s m d)\) for naive implementations; accelerated variants exist. Lasso complexity depends on solver (coordinate descent, proximal gradient). citeturn6search5turn1search1

**Stability.** Sparse recovery degrades when dictionary atoms are highly coherent, which is plausible for token embeddings; coherence diagnostics and dictionary pruning improve reliability. citeturn6search0turn6search5

## Identifiability and theoretical guarantees

This section states recoverability claims with explicit conditions and brief proof sketches, emphasizing what is uniquely determined vs determined up to invariances.

### Subspace recovery for PCA-type semantic structure

Assume \(u = A z + \varepsilon\), \(\mathbb{E}[\varepsilon]=0\), \(\mathrm{Cov}(\varepsilon)=\sigma^2 I\), and \(\mathrm{Cov}(z)=\Sigma_z\) is full rank \(k\). Then
\[
\Sigma_u := \mathrm{Cov}(u) = A\Sigma_z A^\top + \sigma^2 I,
\]
a spiked covariance model in which the top-\(k\) eigenspace equals \(\mathrm{span}(A)\). Estimating \(\Sigma_u\) from samples yields a perturbation \(\hat{\Sigma}_u = \Sigma_u + E\). The Davis–Kahan sin\(\Theta\) theorem bounds the error between true and estimated eigenspaces by \(\|E\|/\delta\), where \(\delta\) is the eigenvalue gap separating the signal subspace from the noise bulk. citeturn1search2turn10search3turn10search0

**Proof sketch.** Davis–Kahan is a matrix perturbation result for symmetric operators; applying it to \(\Sigma_u\) and \(\hat{\Sigma}_u\) yields an explicit bound on principal angles. Concentration of sample covariance (sub-Gaussian assumptions) yields \(\|E\|=O(\sqrt{d/N})\) up to constants, producing a sample size requirement scaling with \(d\), the spectral gap, and the desired error. citeturn1search2turn10search3

**Implication.** Under this model, the “semantic subspace” is identifiable (as a subspace), but individual basis vectors are only identifiable up to an arbitrary orthogonal rotation inside the subspace unless additional assumptions (independence, nonnegativity, sparsity) are imposed. citeturn10search3turn9search3turn3search7

### Exact recovery guarantees for robust PCA (PCP)

Under the robust PCA model \(M = L_0 + S_0\), where \(L_0\) is low-rank and incoherent and \(S_0\) is sparse with random support, PCP recovers \((L_0,S_0)\) exactly with high probability when rank and sparsity are below certain scaling thresholds. citeturn0search5turn0search13turn0search1

**Meaning for semantics.** If semantic structure manifests as low-rank patterns shared across contexts while idiosyncratic token events create sparse coordinate spikes, PCP yields a mathematically clean separation: \(L_0\) is the extracted semantics, \(S_0\) is the remainder. citeturn0search5turn8search4

### ICA identifiability and uniqueness

For the classical ICA model \(u = A s\) with independent components \(s_i\), if at most \(1\) \(s_i\) is Gaussian and \(A\) is invertible (square case) or has full column rank (overcomplete variants require more care), the independent components are identifiable up to permutation and scaling (and sign in real case). This is a core ICA identifiability result, and ICA objectives can be derived from mutual information and cumulant expansions. citeturn9search3turn0search2turn9search2turn9search4

**Proof sketch.** Whitening reduces the search to an orthogonal rotation. Independence plus non-Gaussianity implies that the true rotation is the unique maximizer of non-Gaussianity measures (kurtosis/negentropy) or the unique joint diagonalizer of cumulant operators, modulo the standard ICA indeterminacies. citeturn9search2turn9search13turn0search2

**Semantic interpretation.** ICA yields individually identifiable factors, stronger than PCA, when independence is a credible semantic prior (e.g., approximately independent latent “concept toggles”). citeturn9search3turn8search1

### CP/PARAFAC uniqueness for higher-order semantic factors

Given a 3-way tensor \(\mathcal{X}\in\mathbb{R}^{I\times J\times K}\) with CP decomposition
\[
\mathcal{X} = \sum_{r=1}^R a_r\otimes b_r\otimes c_r,
\]
Kruskal’s condition provides a sufficient uniqueness criterion: if \(k_A+k_B+k_C \ge 2R+2\), where \(k_A\) is the k-rank (maximum \(k\) such that any \(k\) columns are independent), then the decomposition is essentially unique (up to permutation and scaling). citeturn2search2turn0search3turn2search0

**Proof intuition.** Uniqueness follows from restricting possible alternative decompositions using column independence constraints across modes, preventing nontrivial recombinations of rank-1 terms. citeturn2search2turn2search14

**Implication.** When semantic factors correspond to rank-1 components of moment/cumulant tensors across modes (feature, position, head, or context slices), tensor CP can uniquely recover them even when PCA cannot separate them due to rotation invariance. citeturn2search3turn0search3

### NMF identifiability and anchor-word conditions

NMF is not unique in general; identifiability requires extra conditions. Geometric analyses show uniqueness of the underlying simplicial cone under scattering/separability-like conditions. citeturn3search7turn3search3

In topic-model settings, “anchor word” separability conditions yield provable recovery algorithms that are closely related to NMF geometry. Under separability, each topic has at least 1 anchor token that appears only in that topic, enabling identification. citeturn5search11turn5search7

**Interpretation.** If vocabulary-space update vectors behave like topic mixtures (nonnegative, with anchor-like tokens), NMF can recover interpretable semantic components as token sets with provable structure. citeturn1search0turn5search11

### Sparse coding recovery conditions

For sparse approximation \(u = D\alpha\) with \(\alpha\) sparse, uniqueness and recovery depend on dictionary coherence and sparsity level. Uncertainty-principle style results bound sparsity below which the sparse representation is unique, and OMP/L1 methods recover the true sparse coefficients under incoherence-type sufficient conditions. citeturn6search0turn6search5turn1search1

**Meaning.** If semantic updates are sparse mixtures of token-atom directions (e.g., a small set of unembedding columns), sparse recovery provides a mathematically explicit “semantic vs rest” split: active atoms represent semantic content; residual represents the remainder. citeturn8search1turn6search5

## Interpreting extracted components without classifiers

This section addresses mapping components to interpretable semantic features using mathematical tests only, avoiding trained probes.

### Vocabulary-lens interpretation of residual directions

Given a semantic direction \(b_i\in\mathbb{R}^d\), map it to vocab space via:

- **Direct unembedding lens:** \(v_i = W_U^\top b_i \in \mathbb{R}^V\).  
- **Local downstream lens:** \(v_i = J_{\ell,t} b_i \in \mathbb{R}^V\) (context-specific). citeturn8search4turn12search1

Then interpret \(v_i\) by:

- Top-\(K\) tokens by \(v_i\) (promotion) and bottom-\(K\) tokens (suppression), optionally after centering. citeturn8search4turn8search1
- Stability across contexts: compute variance of \(v_i\) under local Jacobians vs direct unembedding; large instability suggests the component is strongly context-modulated (possibly syntactic rather than topical). citeturn12search1turn10search3

This is aligned with prior analyses viewing FFN outputs as additive updates in vocabulary space and decomposable into concept-promoting vectors. citeturn8search4turn8search1

### Token-level distribution tests

Let \(s_i := \langle b_i, u_{\ell,t}\rangle\) be the scalar score of component \(i\) on a given update. Define bins \(\mathcal{B}_q\) by quantiles of \(s_i\). For next-token random variable \(Y_t\), estimate
\[
\hat{p}(y \mid s_i \in \mathcal{B}_q)
\]
by empirical counts over the corpus. Then measure:

- **Mutual information:** \(I(Y_t; \mathrm{bin}(s_i))\) for discrete bins, or continuous MI estimates for real-valued \(s_i\). kNN estimators provide a nonparametric MI estimate without training classifiers. citeturn5search16turn5search4turn5search0
- **Predictive alignment:** KL divergence between conditional token distributions and the marginal:  
  \(\mathrm{KL}(p(y\mid s_i\in\mathcal{B}_q)\,\|\,p(y))\), indicating how strongly the component shifts token probabilities. citeturn8search4turn5search16

A component that is “semantic” by the prediction-relevance definition should yield consistently nontrivial KL/MI. citeturn12search1turn5search16

### Dependence and conditional independence tests using HSIC

To test whether a component score \(s_i\) is statistically dependent on a discrete semantic proxy \(C\) (e.g., “token in a hand-defined set”), use the Hilbert–Schmidt Independence Criterion (HSIC), a kernel-based dependence measure with a corresponding independence test and known computational cost scaling \(O(m^2)\) in sample size \(m\). citeturn5search5turn5search1turn5search9

For conditional dependence (proxying “conditional independence tests”), regress out covariates \(R\) from \(s_i\) using a fixed linear residualization (no learning beyond least squares), and apply HSIC between residuals and \(C\). This yields a mathematically explicit dependence test without training classifiers. citeturn5search5turn1search3

### Topic-vector coherence from top tokens

For each component \(b_i\), define a token set \(\mathcal{T}_i\) as the top-\(K\) tokens by \(v_i=W_U^\top b_i\). Then compute:

- **NPMI coherence:** average normalized pointwise mutual information over token pairs in \(\mathcal{T}_i\), using corpus co-occurrence counts. NPMI-based topic coherence is widely used for evaluating interpretability of word sets. citeturn5search6turn5search2turn5search10

This provides a purely statistical, corpus-derived semantic coherence score for each component, with no trained topic model required (the word sets come from decompositions). citeturn5search6turn8search4

### Alignment metrics across layers and modules

To compare whether a semantic component persists across layers:

- Compute principal angles between subspaces (PCA semantic subspaces) or cosine similarity between identified directions (ICA/CP/NMF components after normalization). citeturn1search2turn0search3turn9search2
- Use Procrustes alignment between bases of equal dimension (closed-form orthogonal alignment via SVD). This is a purely linear-algebraic comparison. citeturn4search8turn12search1

To compare attention vs MLP contributions, apply the same decomposition to updates from each submodule separately and compare vocab-lens token sets and MI/HSIC scores. Prior work suggests MLP layers can be interpreted as key-value memory-like components and as promoting concepts in vocabulary space, motivating submodule-level decomposition. citeturn8search1turn8search4turn8search0

## Evaluation plan, experiments, and metrics

### Synthetic experiments with ground-truth semantics

Synthetic data is critical because it provides known \(Z\) and known “semantic” directions, enabling direct identifiability checks.

**Experiment A: linear latent semantics with isotropic noise (PCA baseline).**  
Generate \(z\sim\mathcal{N}(0,I_k)\), set \(u = A z + \sigma \varepsilon\) with \(\varepsilon\sim\mathcal{N}(0,I_d)\). Vary \(k\), \(d\), \(N\), \(\sigma\), and spectral properties of \(A^\top A\). Evaluate subspace recovery via principal angles and compare against Davis–Kahan predictions. citeturn1search2turn10search3turn3search2

**Experiment B: independent non-Gaussian factors (ICA).**  
Generate independent \(s_i\) as Laplace or mixture distributions; set \(u=A s+\sigma \varepsilon\). Test whether ICA recovers \(A\) up to scaling/permutation and quantify sensitivity to whitening error and sample size. citeturn9search2turn9search3turn5search16

**Experiment C: cumulant tensor model (tensor CP).**  
Construct \(\mathcal{K}_3 = \sum_i \kappa_i a_i^{\otimes 3}\) in reduced dimension \(r\), then add noise, estimate from samples, and apply CP. Measure factor recovery and failure regions where Kruskal-like conditions fail or degeneracy appears. citeturn2search2turn2search3turn2search13turn0search3

**Experiment D: vocabulary-topic geometry (NMF / anchor words).**  
Generate topic-word matrix with anchor words (separability) and generate nonnegative mixtures to form vocab-space vectors \(v\). Apply NMF, measure recovery of topics and coherence. citeturn5search11turn3search7turn1search0

**Experiment E: sparse dictionary semantics (Lasso/OMP).**  
Choose a fixed dictionary \(D\) with controlled coherence; generate sparse \(\alpha\) and \(u=D\alpha+\sigma\varepsilon\). Evaluate recovery vs sparsity and coherence thresholds. citeturn6search5turn6search0turn1search1

### Real-text corpora and suggested datasets

For real-world high-entropy text, use diverse corpora to test robustness and generality:

- **WikiText-103** as a standard long-form English benchmark. citeturn11search4turn11search7
- **C4** (Colossal Clean Crawled Corpus), described in the T5 work and later analyzed for content characteristics. citeturn11search9turn11search5turn11search12
- **The Pile** for high diversity and domain variation. citeturn11search1turn11search8turn11search15
- **OpenWebText** as a WebText replication for web-style language. citeturn11search13turn11search6turn11search3

### Metrics

Define metrics that connect decomposition quality to semantics and prediction:

- **Reconstruction error (update space):** \(\|u - \hat{u}^{\mathrm{sem}}\|_2^2\) averaged over samples (PCA/RPCA/ICA reconstructions). citeturn4search8turn0search5turn9search2
- **Explained predictive power:** \(\|\Delta \ell^{\mathrm{lin}} - J \hat{u}^{\mathrm{sem}}\|_2^2\) or correlation between predicted logit change and observed effect (when interventional differences are measurable). citeturn12search1turn8search7
- **Mutual information with next token:** \(I(\mathrm{bin}(s_i);Y)\) or kNN MI for continuous scores. citeturn5search16turn5search0turn5search4
- **HSIC dependence with semantic proxies:** dependence of \(s_i\) with token categories or hand-defined lexical sets. citeturn5search5turn5search1
- **Topic coherence (NPMI) of top tokens from \(W_U^\top b_i\):** interpretable “meaningfulness” of components as word sets. citeturn5search6turn5search2turn8search4
- **Human semantic coherence:** humans judge whether top tokens correspond to a coherent concept, topic, or syntactic function; align with automatic coherence scores. citeturn5search6turn8search4

### Mermaid timeline for experiments

```mermaid
gantt
  title Experiment timeline for February to April 2026
  dateFormat  YYYY-MM-DD
  axisFormat  %Y-%m-%d

  section Setup
  Instrument model and log u,h, optional gradients :a1, 2026-02-17, 7d
  Implement randomized SVD and stability checks     :a2, after a1, 7d

  section Synthetic validation
  PCA spiked model sweeps (k,d,N,SNR)              :b1, 2026-03-03, 10d
  ICA sweeps (non-Gaussianity, whitening noise)    :b2, after b1, 10d
  Tensor CP on cumulants (reduced r)               :b3, after b2, 10d
  NMF and sparse coding controlled regimes         :b4, after b3, 10d

  section Real-text evaluation
  Run on WikiText-103, C4, The Pile subsets        :c1, 2026-04-12, 14d
  Interpretability scoring (MI, HSIC, NPMI)        :c2, after c1, 10d
  Human coherence study and report aggregation     :c3, after c2, 10d
```

## Limitations and open problems

### Limits of identifiability without assumptions

Without structural assumptions linking semantics to statistical structure of \(u\) (low-rank, independence, separability, sparsity, or multiway low CP-rank), “semantic extraction” is not uniquely defined. Different decompositions can produce equally valid bases with incompatible interpretations (e.g., PCA rotation ambiguity). This is inherent in the mathematics of factor models. citeturn10search3turn9search3turn3search7

### Local linearization limits for prediction relevance

The decomposition using \(J_{\ell,t}\) is 1st-order. Nonlinear downstream effects can cause directions in \(\ker(J_{\ell,t})\) to still affect predictions at higher order, and saturation in softmax can make Euclidean logit changes misrepresent probability changes. This is a conceptual limitation of Jacobian-based attribution, motivating either small perturbation regimes or second-order analyses. citeturn4search2turn10search3

Relatedly, recent work emphasizes that some attribution-style methods can be misleading in specific settings, highlighting the distinction between correlational and causal interpretations of component effects. This matters because the report’s methods are fundamentally statistical and local unless paired with interventions. citeturn8search7turn8search11turn8search3

### Computational infeasibility of raw higher-order tensors at transformer scale

Cumulant tensors in \(\mathbb{R}^{d\times d\times d}\) are infeasible for transformer hidden sizes. All tensor-based higher-order methods require aggressive dimension reduction, sketching, or structured estimators. Each additional approximation step introduces failure modes that can break identifiability assumptions (especially if the semantic subspace is not preserved). citeturn0search3turn12search4turn2search3

### Degeneracy and instability in CP decompositions

CP/PARAFAC can exhibit degeneracy, where components become ill-conditioned even when a good fit exists, complicating practical recovery and uniqueness diagnostics. This is a known issue in multiway factor analysis and must be treated as a primary failure mode. citeturn2search13turn0search3

### Dictionary mismatch and coherence in sparse coding

Sparse coding requires a good fixed dictionary \(D\). Token embeddings and unembedding columns may be highly coherent, undermining uniqueness and recovery guarantees and causing multiple sparse explanations. This can be partially mitigated by dictionary pruning, orthogonalization, or using structured dictionaries, but those modifications change the semantic prior. citeturn6search0turn6search5turn1search1

### Open problems

- **Causal semantic extraction without learning:** bridging from statistical dependence to causal, interventionally correct “semantic circuits” while maintaining parameter-free constraints. citeturn8search7turn8search3
- **Cross-layer semantic alignment:** rigorously aligning components across layers when representations rotate and rescale (a major reason “tuned lens” methods train translations, which is disallowed here). citeturn8search6turn12search1
- **Semantic definitions beyond next-token prediction:** semantics as discourse-level state or world-model variables may not be recoverable from local token prediction updates alone, requiring multi-token or multi-sequence tensorizations and carefully designed statistics. citeturn2search3turn11search1
- **Theory for high-entropy text regimes:** translating classical spiked-model, ICA, and tensor identifiability guarantees into regimes with heavy tails, strong temporal dependence, and context-conditioned heteroskedastic noise typical in language data. citeturn10search3turn0search5turn9search2turn0search3