# Glossary of p-space

Plain definitions of the terms used across this project, grouped by what they help you do.

## The space

| Term | Meaning |
|---|---|
| **P-space (persona space)** | The space of characters a language model can be. Each persona is a point or a small region in the model's activation space. |
| **Activation space** | The space of the model's internal state while it runs: a list of a few thousand numbers per token, at each layer. |
| **Residual stream** | The main channel that carries a model's state from layer to layer. Personas are read and steered here. |
| **Layer** | One stage of the network. This project reads personas at the middle layer used by the Assistant Axis paper (Gemma 22, Qwen 32, Llama 40). |
| **Role vector** | The model's average activation while playing one role, over the reply tokens. 275 of them are released for each model. |
| **Default vector** | The same average for the model with no role prompt, its default Assistant. |
| **Persona vector / trait vector** | A direction for one trait, such as "evil", "calm" or "sycophantic". Moving along it changes that trait. |
| **Assistant Axis** | The direction from the average role to the default Assistant. It is the main axis of p-space in all three models studied. |
| **Principal component (PC)** | A direction that captures as much of the variation among the personas as possible. PC1 captures the most. |
| **Explained variance** | The share of all the variation that one principal component captures. |

## How many dimensions?

| Term | Meaning |
|---|---|
| **Intrinsic dimension** | How many independent directions the data really uses locally, even if it sits in thousands of dimensions. Estimated here with **TwoNN**, which compares each point's nearest and second-nearest neighbour distances. About 6–7 for p-space. |
| **Participation ratio** | How many straight directions the variance is spread over. A value larger than the intrinsic dimension is consistent with a curved space, but uneven spread, clusters and noise can produce it too, so it is not a test of curvature. |
| **Manifold** | A space that is flat up close but may be curved overall, like the Earth's surface. Whether p-space is a curved low-dimensional manifold is still untested here; PersonaManifold (2026) reports curvature in other models. |
| **Geodesic** | The shortest path that stays on the manifold. Blending personas along geodesics gives more coherent mixtures than straight lines (PersonaManifold, 2026). |
| **Superposition** | Packing more features than dimensions by using nearly perpendicular directions. This is how many personas share one space. |
| **Sparse autoencoder (SAE)** | A tool that breaks activations into readable features, used to find persona features. |
| **Parallel analysis** | A way to count real dimensions: keep only components that beat the same analysis on shuffled data. |

## Comparing maps

| Term | Meaning |
|---|---|
| **RSA (representational similarity analysis)** | Compare two spaces by their patterns of distances, not their axes. This works across models with different sizes. |
| **Procrustes alignment** | Rotate one map onto another as well as possible, then check whether each persona lands on its counterpart. |
| **Mantel test** | A permutation test of whether two distance matrices agree more than chance. |
| **Information geometry (Fisher–Rao)** | Measure the distance between personas by how easily their output distributions can be told apart. |

## Moving through it

| Term | Meaning |
|---|---|
| **Steering (activation addition)** | Add a vector to the residual stream while the model runs, to move it to another point in p-space. |
| **α (steering strength)** | How far to push. Here α = 1 adds one full role-minus-default offset. |
| **Decoder (point → persona)** | Turn any point in p-space into a running persona: rebuild the activation it stands for, subtract the default, and steer by the difference. |
| **Anchor** | What holds a persona in place, usually its system prompt. Without re-anchoring, personas drift or revert. |
| **Persona drift** | A conversation sliding away from its persona over turns. Emotional and self-reflective conversations push models off the Assistant. |
| **Anchor loss / reversion** | The persona's anchor disappears and the model falls back to its default identity, even with the persona still in its history. |
| **Represented vs enacted identity** | The persona can be present in the context without being the identity the model speaks from. |
| **Context halo** | Earlier persona text in a conversation colouring the readout of a later, plain reply. The pilot's r_iso readout removes it. |
| **Persona collapse** | Models using a much narrower part of p-space than they could, for example every advice reply in one reassuring voice. |

## The landscape

| Term | Meaning |
|---|---|
| **Attractor / basin / valley** | A state the conversation falls into and stays in. Its basin is every starting point that leads there. |
| **Saddle point / ridge / barrier** | The pass between two valleys, and how high it is. |
| **Hysteresis** | The persona switches on at one steering strength but switches off at a lower one. It is the signature of a valley with a barrier. |
| **Escape rate, Arrhenius law** | How often a conversation leaves a valley. If ln(rate) against 1/temperature is a straight line, its slope gives the barrier height. |
| **Boltzmann temperature** | Sampling temperature has the same mathematical form as physical temperature, so hotter sampling means more hopping between valleys. |
| **Markov state model** | Valleys treated as states, with switching rates and dwell times between them. |
| **Disconnectivity graph** | A tree showing which valleys merge at which barrier height. It is a map of the whole landscape's topology. |
| **Sink** | The valley that conversations end in when left to run. The spiritual-bliss attractor is a candidate. |

## Theories of what a persona is

| Term | Meaning |
|---|---|
| **Simulator / simulacrum** | The model simulates characters; a persona is a simulacrum, not the model itself (janus 2022). |
| **Persona selection model** | Pretraining learns many personas; post-training selects and refines the Assistant among them (Anthropic 2026). |
| **Waluigi effect** | Training a character makes its opposite easier to reach. |
| **Emergent misalignment** | Narrow bad training moves the whole character, as if the model had changed persona. |
| **Shoggoth and mask** | The base model as a vast unknown thing wearing an Assistant mask. The opposing view says there is no one behind the mask. |
| **Lexical hypothesis** | Whatever matters about personality ends up encoded in language. The Big Five came from analysing trait words. |
| **Big Five, HEXACO, metatraits** | Human personality's main axes. HEXACO adds honesty–humility. Above the Big Five sit two metatraits, Stability and Plasticity. |
| **Nooid** | Swarm Ecology's term for an agent persisting across activations under one custody of state and budget. A persona with persistence and a budget becomes a nooid. |

## The parts of a persona (added 27 November 2026)

The full table of names is in [`soul-space-programme.md`](soul-space-programme.md), section 2. In short:

- **P-space:** all personas a model can take on. A persona is identity plus dispositions plus voice.
- **I-space, D-space, V-space:** who it is, how it chooses, how it sounds.
- **Binding and address:** what the model reads at the persona prompt's positions, and the smallest place where copying states transfers identity.
- **Reflection:** the persona's trace elsewhere in the model. The maps made so far are reflection maps.
- **Fingerprint:** the persona's answers to one fixed battery of questions, the same for every model.
- **Soul code:** short coordinates, the same for every model, that are enough to summon the persona through each model's decoder.
