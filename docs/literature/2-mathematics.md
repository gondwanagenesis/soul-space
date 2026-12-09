# Mathematics of persona space

Working assumption: a persona is a region or direction in a model's activation space, characters behave like valleys (attractors) separated by ridges (saddles), and multi-turn behaviour is a trajectory over that landscape. The sources below supply the formal objects — directions, polytopes, manifolds, basins, graphs, metrics — and, where available, direct evidence about personas.

## Main concepts

- **Linear direction (feature vector).** A concept is encoded as a vector; projecting an activation onto it reads the concept's strength, and adding it steers behaviour. For personas, a trait such as sycophancy or "evil" becomes a readable and writable coordinate.
- **Superposition.** When a model has more sparse features than dimensions it packs them into near-orthogonal directions, accepting interference. This explains how many personas can coexist in one activation space and why unrelated traits leak into each other.
- **Simplex / polytope.** A categorical concept with k alternatives can be represented by k vectors forming the vertices of a polytope, with mixtures lying inside. A family of personas can thus be a convex polytope, and blended characters are convex combinations.
- **Concept cone.** Rather than one direction, a behaviour may occupy a multi-dimensional cone of directions that all produce it. Persona regions may be cones with many equivalent internal routes, not single axes.
- **Manifold (curved feature).** A feature whose value varies continuously may trace a low-dimensional curved surface, such as a circle for cyclic quantities, with distances measured along the surface. Continuous persona variables (mood, confidence, formality) are better modelled as manifolds than as straight lines.
- **Attractor / basin.** An attractor is a state that nearby trajectories converge to; its basin is the set of starting points that fall into it. A character is a persona valley: many prompts and contexts flow to the same behavioural mode.
- **Saddle point / ridge.** A stationary point that is stable in some directions and unstable in others, forming the pass between two valleys. Saddles are the ridges a conversation must cross to switch persona, and their height sets the switching cost.
- **Disconnectivity graph.** A tree built by lowering a threshold on a landscape and recording which basins merge at which barrier height. It summarises the hierarchy and metastability of persona valleys without keeping the full high-dimensional surface.
- **Markov state model (MSM).** Dynamics are coarse-grained into a few metastable states with a transition matrix and implied timescales. Personas can be treated as metastable states, with dwell times and transition probabilities between characters.
- **Boltzmann temperature.** A parameter that softens or sharpens a probability distribution over states, trading exploitation of low-energy states against exploration. Sampling temperature controls how often a model leaves its dominant persona, but does not by itself reshape the landscape.
- **Fisher information metric.** A Riemannian metric on a family of probability distributions, measuring how distinguishable nearby distributions are. Applied to next-token distributions, it gives a principled distance between behaviours and the cheapest local intervention to change one.
- **Hyperbolic space.** A negatively curved space in which volume grows exponentially with radius, so tree-like hierarchies embed with low distortion. Persona taxonomies (genre → character → mood) may fit hyperbolic coordinates better than Euclidean ones.
- **Persistent homology / TDA.** Topological data analysis tracks connected components, holes and higher-dimensional voids as a scale parameter varies. It gives a layer-wise signature of the shape of the activation cloud, including whether persona clusters are separate or bridged.
- **Energy / loss landscape.** A scalar function over parameters or activations whose minima are learned solutions and whose barriers separate them. The same vocabulary (valleys, ridges, metastability) transfers from training landscapes to inference-time persona landscapes.

## [1] The Linear Representation Hypothesis and the Geometry of Large Language Models

Authors: Kiho Park, Yo Joong Choe, Victor Veitch

Year / venue: 2024 / ICML 2024 (arXiv 2023)

URL: https://arxiv.org/abs/2311.03658

Verified: yes

Finding: The paper gives two counterfactual formalizations of "linear representation", one in output word space and one in input sentence space, and proves they connect to linear probing and steering. It identifies a causal inner product, non-Euclidean, under which measurement and intervention agree, and demonstrates linear concept directions in LLaMA-2.

Persona-space relevance: It supplies the formal definition and the correct metric for treating a persona trait as a readable and steerable direction.

## [2] The Geometry of Categorical and Hierarchical Concepts in Large Language Models

Authors: Kiho Park, Yo Joong Choe, Yibo Jiang, Victor Veitch

Year / venue: 2025 / ICLR 2025 (arXiv 2024)

URL: https://arxiv.org/abs/2406.01506

Verified: yes

Finding: Extends the linear representation hypothesis from binary contrasts to features as vectors, which makes categorical concepts polytopes in representation space. It proves a relation between conceptual hierarchy and geometry and validates it on Gemma and LLaMA-3 using over 900 WordNet concepts.

Persona-space relevance: Gives the polytope and simplex account of a persona family, including parent-child trait hierarchies.

## [3] Toy Models of Superposition

Authors: Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, et al.

Year / venue: 2022 / Transformer Circuits Thread (arXiv 2209.10652)

URL: https://arxiv.org/abs/2209.10652

Verified: yes

Finding: A minimal autoencoder shows polysemanticity emerging when sparse features outnumber available dimensions; the model stores extra features in superposition. The paper documents a phase change and a connection to the geometry of uniform polytopes.

Persona-space relevance: Explains why many personas can share one activation space and why neighbouring persona directions interfere.

## [4] Towards Monosemanticity: Decomposing Language Models With Dictionary Learning

Authors: Trenton Bricken, Adly Templeton, Joshua Batson, Brian Chen, et al.

Year / venue: 2023 / Transformer Circuits Thread

URL: https://transformer-circuits.pub/2023/monosemantic-features/index.html

Verified: yes

Finding: Trains sparse autoencoders on a one-layer transformer and recovers a large dictionary of monosemantic features, showing that superposition can be partly unpacked into interpretable, relatively independent units. The result established dictionary learning as a standard tool for feature discovery.

Persona-space relevance: Provides the feature-basis view needed to enumerate persona-related features instead of treating whole neurons as characters.

## [5] Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet

Authors: Adly Templeton, Tom Conerly, Jonathan Marcus, Jack Lindsey, et al.

Year / venue: 2024 / Transformer Circuits Thread

URL: https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html

Verified: yes

Finding: Scales dictionary learning to a production model, extracting a very large feature dictionary that includes abstract, multilingual and safety-relevant features. The authors show that steering individual features changes model behaviour, including behaviour tied to safety.

Persona-space relevance: Demonstrates that high-level character and safety traits are addressable features in a frontier model rather than diffuse properties.

## [6] Not All Language Model Features Are One-Dimensionally Linear

Authors: Joshua Engels, Eric J. Michaud, Isaac Liao, Wes Gurnee, Max Tegmark

Year / venue: 2025 / ICLR 2025 (arXiv 2024)

URL: https://arxiv.org/abs/2405.14860

Verified: yes

Finding: Defines irreducible multi-dimensional features and uses sparse autoencoders to find them in GPT-2 and Mistral 7B, including circular features for days of the week and months of the year. Intervention experiments show these circles are used for modular-arithmetic tasks.

Persona-space relevance: Shows that some persona-relevant variables are curves or manifolds, so a single trait axis is insufficient.

## [7] An Explanation of In-context Learning as Implicit Bayesian Inference

Authors: Sang Michael Xie, Aditi Raghunathan, Percy Liang, Tengyu Ma

Year / venue: 2022 / ICLR 2022 (arXiv 2021)

URL: https://arxiv.org/abs/2111.02080

Verified: yes

Finding: Models pretraining documents as draws from a mixture of HMMs sharing a latent document-level concept, and proves that in-context learning corresponds to approximate posterior inference over that concept despite prompt-pretraining mismatch. Synthetic experiments reproduce scaling, order sensitivity and zero-shot versus few-shot effects.

Persona-space relevance: Formalizes "which character am I being now" as Bayesian inference over a latent persona, linking prompting to posterior updating.

## [8] The Platonic Representation Hypothesis

Authors: Minyoung Huh, Brian Cheung, Tongzhou Wang, Phillip Isola

Year / venue: 2024 / arXiv preprint

URL: https://arxiv.org/abs/2405.07987

Verified: yes

Finding: Surveys and measures convergence of representations across models, scales and modalities: larger vision and language models measure similarity between inputs in increasingly similar ways. The authors hypothesize convergence toward a shared statistical model of reality and discuss pressures and counterexamples.

Persona-space relevance: If persona geometry is partly universal, directions and landscapes found in one model may transfer across model families.

## [9] Poincaré Embeddings for Learning Hierarchical Representations

Authors: Maximilian Nickel, Douwe Kiela

Year / venue: 2017 / NeurIPS 2017 (arXiv 1705.08039)

URL: https://arxiv.org/abs/1705.08039

Verified: yes

Finding: Learns embeddings in an n-dimensional Poincaré ball using Riemannian optimization, so that hierarchy and similarity are captured simultaneously. Poincaré embeddings outperform Euclidean ones on data with latent hierarchies in capacity and generalization.

Persona-space relevance: Supplies the hyperbolic embedding used when a persona taxonomy is tree-like, for example genre, then character, then mood.

## [10] Visualizing the Loss Landscape of Neural Nets

Authors: Hao Li, Zheng Xu, Gavin Taylor, Christoph Studer, Tom Goldstein

Year / venue: 2018 / NeurIPS 2018 (arXiv 1712.09913)

URL: https://arxiv.org/abs/1712.09913

Verified: yes

Finding: Introduces filter-normalized two-dimensional projections of neural loss surfaces and uses them to compare architectures and training choices. Skip connections and optimizer settings visibly change curvature and the sharpness of minimizers.

Persona-space relevance: Establishes the landscape visualization vocabulary later reused for activation-space and persona landscapes.

## [11] Essentially No Barriers in Neural Network Energy Landscape

Authors: Felix Draxler, Kambis Veschgini, Manfred Salmhofer, Fred A. Hamprecht

Year / venue: 2018 / ICML 2018 (arXiv 1803.00885)

URL: https://arxiv.org/abs/1803.00885

Verified: yes

Finding: Constructs continuous paths between independently trained minima and finds them essentially flat in both training and test loss. Each minimum also has at least one additional vanishing Hessian eigenvalue beyond trivial invariances.

Persona-space relevance: Suggests persona valleys may be linked by low ridges rather than isolated, permitting gradual rather than discontinuous character change.

## [12] Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs

Authors: Timur Garipov, Pavel Izmailov, Dmitrii Podoprikhin, Dmitry Vetrov, Andrew Gordon Wilson

Year / venue: 2018 / NeurIPS 2018 (arXiv 1802.10026)

URL: https://arxiv.org/abs/1802.10026

Verified: yes

Finding: Shows that optima of deep networks are connected by simple curves along which accuracy stays nearly constant, and introduces a procedure to discover these paths. The geometry motivates fast geometric ensembling.

Persona-space relevance: Supports mode-connectivity methods for mapping paths between persona-specific fine-tunes or behavioural solutions.

## [13] The Topology of Multidimensional Potential Energy Surfaces: Theory and Application to Peptide Structure and Kinetics

Authors: Oren M. Becker, Martin Karplus

Year / venue: 1997 / Journal of Chemical Physics 106(4)

URL: https://doi.org/10.1063/1.473299

Verified: yes

Finding: Maps a peptide's multidimensional potential energy surface onto its local minima, partitions conformation space into basins and builds a disconnectivity graph of basin connectivity. A master equation over basin-to-basin transitions reveals a funnel shape and kinetic traps.

Persona-space relevance: The canonical recipe for converting a continuous landscape into a discrete graph of valleys and barriers, directly applicable to persona landscapes.

## [14] Exploring Energy Landscapes

Authors: David J. Wales

Year / venue: 2018 / Annual Review of Physical Chemistry 69

URL: https://doi.org/10.1146/annurev-physchem-050317-021219

Verified: yes

Finding: Reviews energy-landscape methodology: basin-hopping global optimization, pathway construction and kinetic transition networks for high-dimensional systems. The review explicitly argues that the approach transfers to cost functions arising in machine learning.

Persona-space relevance: Licenses importing landscape and transition-network machinery into the analysis of model behaviour.

## [15] Persona Vectors: Monitoring and Controlling Character Traits in Language Models

Authors: Runjin Chen, Andy Arditi, Henry Sleight, Owain Evans, Jack Lindsey

Year / venue: 2025 / arXiv preprint

URL: https://arxiv.org/abs/2507.21509

Verified: yes

Finding: Extracts activation directions for traits such as evil, sycophancy and hallucination, then uses them to monitor personality drift at deployment and to predict shifts caused by finetuning. A preventative steering method mitigates unwanted shifts, and the vectors can flag training data that would induce them.

Persona-space relevance: The clearest empirical demonstration that persona traits are directions with measurable, causal dynamics.

## [16] The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models

Authors: Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish, Jack Lindsey

Year / venue: 2026 / arXiv preprint

URL: https://arxiv.org/abs/2601.10387

Verified: yes

Finding: Extracts activation directions for diverse character archetypes and finds that the leading component of persona space is an Assistant Axis. Position along it predicts persona drift, and constraining activations to a fixed region stabilizes behaviour against meta-reflective conversation and persona-based jailbreaks.

Persona-space relevance: Models persona space as a low-dimensional landscape with a default basin and measurable drift away from it.

## [17] The Information Geometry of Large Language Models Is Shared, Learned, and Controllable

Authors: Dario Picozzi

Year / venue: 2026 / arXiv preprint

URL: https://arxiv.org/abs/2609.11063

Verified: yes

Finding: Uses the Fisher-Rao geometry of next-token distributions and shows that output geometry agrees across transformer, state-space and recurrent models more strongly than activation geometry, while being learned during training and tied to corpus statistics. The geometry prescribes minimum-disturbance interventions whose relative cost it predicts, and the control transfers across prompts.

Persona-space relevance: Provides a principled metric for distances between behavioural modes and for the cheapest way to move between them.

## [18] The Geometry of Refusal in Large Language Models: Concept Cones and Representational Independence

Authors: Tom Wollschläger, Jannes Elstner, Simon Geisler, Vincent Cohen-Addad, Stephan Günnemann, Johannes Gasteiger

Year / venue: 2025 / ICML 2025 (arXiv 2502.17420)

URL: https://arxiv.org/abs/2502.17420

Verified: yes

Finding: Uses gradient-based representation engineering to find refusal directions and reports multiple independent directions and multi-dimensional concept cones rather than a single axis. It argues that orthogonality alone does not imply independence under intervention and defines representational independence to capture linear and nonlinear effects.

Persona-space relevance: Shows that a persona-adjacent behaviour can occupy a cone, so persona regions may be convex cones with several internal routes.

## [19] On the Origins of Linear Representations in Large Language Models

Authors: Yibo Jiang, Goutham Rajendran, Pradeep Ravikumar, Bryon Aragam, Victor Veitch

Year / venue: 2024 / ICML 2024 (arXiv 2403.03867)

URL: https://arxiv.org/abs/2403.03867

Verified: yes

Finding: Introduces a latent-variable model of next-token prediction and shows that softmax cross-entropy combined with the implicit bias of gradient descent promotes linear concept representations. Experiments confirm the prediction, and LLaMA-2 evidence is consistent with the theory.

Persona-space relevance: Explains why persona directions should exist at all, as a consequence of the training objective rather than an accident.

## [20] The Origins of Representation Manifolds in Large Language Models

Authors: Alexander Modell, Patrick Rubin-Delanchy, Nick Whiteley

Year / venue: 2025 / arXiv preprint

URL: https://arxiv.org/abs/2505.18235

Verified: yes

Finding: Argues that a feature may be represented as a manifold and that cosine similarity in representation space can encode intrinsic feature geometry through shortest on-manifold paths. Predictions of the theory are checked on text embeddings and token activations.

Persona-space relevance: Provides the theoretical bridge from a persona direction to a persona manifold equipped with a distance.

## [21] Symmetry in Language Statistics Shapes the Geometry of Model Representations

Authors: Dhruva Karkada, Daniel J. Korchinski, Andres Nava, Matthieu Wyart, Yasaman Bahri

Year / venue: 2026 / arXiv preprint (PMLR)

URL: https://arxiv.org/abs/2602.15029

Verified: yes

Finding: Shows that translation symmetry in co-occurrence statistics analytically produces circular and one-dimensional manifold geometry, as seen for months and historical years in embeddings and LLMs. The geometry persists when relevant statistics are perturbed, which the authors explain via a latent variable.

Persona-space relevance: Explains where persona-relevant manifolds, such as cyclical mood or valence, originate in the statistics of language.

## [22] Persistent Topological Features in Large Language Models

Authors: Yuri Gardinazzi, Karthik Viswanathan, Giada Panerai, Alessio Ansuini, Alberto Cazzaniga, Matteo Biagetti

Year / venue: 2025 / ICML 2025 (arXiv 2410.11042)

URL: https://arxiv.org/abs/2410.11042

Verified: yes

Finding: Applies zigzag persistence across layers to track how topological features, especially p-dimensional holes, persist and evolve along the full layer path rather than per layer. The descriptors distinguish models and datasets and support a layer-pruning criterion.

Persona-space relevance: Offers a layer-wise topological signature for whether persona clusters stay separate or become bridged.

## [23] The Geometry of Persona: Disentangling Personality from Reasoning in Large Language Models

Authors: Zhixiang Wang

Year / venue: 2025 / arXiv preprint

URL: https://arxiv.org/abs/2512.07092

Verified: yes

Finding: Proposes that personality traits exist as orthogonal linear subspaces and extracts disentangled personality vectors from a frozen Qwen-2.5 model with a dual-head design. It reports deterministic steering by vector arithmetic without changing backbone weights, and visualizes distinct continuous personality manifolds.

Persona-space relevance: A direct claim that persona traits form orthogonal subspaces, that is, a structured coordinate system for persona space.

## [24] The Chameleon's Limit: Investigating Persona Collapse and Homogenization in Large Language Models

Authors: Yunze Xiao, Vivienne J. Zhang, Chenghao Yang, Weihao Xuan, Jen-tse Huang

Year / venue: 2026 / arXiv preprint

URL: https://arxiv.org/abs/2604.24698

Verified: yes

Finding: Formalizes persona collapse and measures the population structure of persona space with Coverage, Uniformity and Complexity across eight LLMs and three tasks. Collapse is universal but task-dependent, adding more personas does not fix it, and higher per-persona fidelity coincides with more polarized populations.

Persona-space relevance: Treats persona space as a population-level distribution whose occupancy and diversity can be measured directly.

## [25] Exploring Loss Landscapes through the Lens of Spin Glass Theory

Authors: Hao Liao, Wei Zhang, Zhanyi Huang, Zexiao Long, Mingyang Zhou, Xiaoqun Wu, Rui Mao, Chi Ho Yeung

Year / venue: 2024 / arXiv preprint

URL: https://arxiv.org/abs/2407.20724

Verified: yes

Finding: Probes ReLU network loss landscapes with random walks, permutation interpolation and hierarchical clustering, revealing metastable structure reminiscent of replica symmetry breaking in spin glasses. It also links landscape ruggedness to generalization, with flatter minima performing better.

Persona-space relevance: Imports spin-glass metastability and ultrametric hierarchy, a natural model for many persona valleys nested at different barrier heights.

## [26] Latent Trajectory Dynamics in Large Language Models: A Manifold Evolution Framework with Empirical Validation

Authors: Yukun Zhang, Qi Dong, Mengkang Li

Year / venue: 2025 / arXiv preprint

URL: https://arxiv.org/abs/2505.20340

Verified: yes

Finding: Models generation as a controlled dynamical system evolving on a low-dimensional semantic manifold under a semantic potential, and defines continuity, attractor-clustering and topological-persistence metrics. Across several architectures and tasks these metrics predict text quality, and online monitoring drives an adaptive decoding controller.

Persona-space relevance: An explicit dynamical-systems and attractor account of generation, the closest formalization of personas as valleys in a potential.

## [27] The Confidence Manifold: Geometric Structure of Correctness Representations in Language Models

Authors: Seonglae Cho, Zekun Wu, Kleyton Da Costa, Adriano Koshiyama

Year / venue: 2026 / arXiv preprint

URL: https://arxiv.org/abs/2602.08159

Verified: yes

Finding: Characterizes the geometry of correctness signals across eleven models and finds that two class centroids in a low-dimensional subspace match a trained linear probe. Steering shifts hallucination rates, erasure removes detection, and only a few causal dimensions are localized.

Persona-space relevance: A worked example of a behaviour encoded as a compact geometric object rather than a single trait axis.

## [28] Unveiling Attractor Cycles in Large Language Models: A Dynamical Systems View of Successive Paraphrasing

Authors: Zhilin Wang, Yafu Li, Jianhao Yan, Yu Cheng, Yue Zhang

Year / venue: 2025 / ACL 2025 (Long Papers)

URL: https://aclanthology.org/2025.acl-long.624/

Verified: yes

Finding: Treats iterative paraphrasing as a dynamical system and finds that repeated paraphrasing converges to stable periodic states, including two-period attractor cycles, rather than exploring diverse paraphrases. The authors attribute this to self-reinforcement, and the pattern survives increased randomness and alternating prompts or models.

Persona-space relevance: Direct empirical evidence of limit-cycle attractors in text generation, extending the landscape picture beyond fixed points.

## [29] Is Temperature the Creativity Parameter of Large Language Models?

Authors: Max Peeperkorn, Tom Kouwenhoven, Dan Brown, Anna Jordanous

Year / venue: 2024 / arXiv preprint

URL: https://arxiv.org/abs/2405.00492

Verified: yes

Finding: Varies temperature on a fixed narrative task and scores outputs on novelty, typicality, cohesion and coherence. Temperature correlates weakly with novelty and moderately with incoherence, but shows no relationship with cohesion or typicality, so the "creativity parameter" label is overstated.

Persona-space relevance: Calibrates the Boltzmann-temperature analogy: sampling temperature changes spread around a persona, not the landscape that defines it.

## [30] Markov State Models: To Optimize or Not to Optimize

Authors: Robert E. Arbon, Yanchen Zhu, Antonia S. J. S. Mey

Year / venue: 2024 / Journal of Chemical Theory and Computation

URL: https://doi.org/10.1021/acs.jctc.3c01134

Verified: yes

Finding: Reviews Markov state models as a statistical method for conformational dynamics and examines whether pipeline hyperparameters can be selected automatically using variational scores such as VAMP-2 rather than expert judgement. It frames MSM construction as a model-selection problem.

Persona-space relevance: Supplies the coarse-graining and transition-matrix formalism for treating personas as metastable states with dwell times.

## [31] Hyperbolic Large Language Models

Authors: Sarang Patil, Zeyong Zhang, Yiran Huang, Tengfei Ma

Year / venue: 2026 / SIAM Review

URL: https://doi.org/10.1137/25m1795248

Verified: yes

Finding: Reviews hyperbolic, non-Euclidean geometry for language models, motivated by the tree-like hierarchical structure of language and of many real-world networks. It argues that hyperbolic space is a natural fit for semantic entailment and hierarchical relations that are hard to embed in flat space.

Persona-space relevance: Makes the case that persona and trait taxonomies may need negatively curved coordinates rather than flat ones.

## Open questions

- Is persona space globally Euclidean, a union of cones, or a stratified manifold with distinct dimension in different regions? The evidence for orthogonal subspaces and for multi-dimensional cones has not been reconciled.
- Which landscape is the right one: the training loss surface over weights, the inference-time potential over activations, or the Fisher-Rao geometry over output distributions? These are formally different objects and may rank persona distances differently.
- Do attractors and limit cycles in text space correspond to actual basins in activation space, or are they artefacts of decoding and self-reinforcement? A joint measurement across both spaces is missing.
- Are persona barriers and disconnectivity graphs stable across seeds, scales and post-training, or do they reorganize? Only a few models have been mapped so far.
- Can Markov state models or transition networks estimated from multi-turn logs predict persona drift better than single-axis projections such as the Assistant Axis?
- Hyperbolic and polytope models both claim to explain hierarchy; a direct comparison on the same persona taxonomy would show whether the extra curvature is necessary.

