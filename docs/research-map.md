# Persona space: a research map

26 November 2026. Built from four literature sweeps (about 100 sources) in [`literature/`](literature/): [empirical](literature/1-empirical.md), [mathematics](literature/2-mathematics.md), [measurement](literature/3-measurement.md), [theory](literature/4-theory.md). How each source was checked is at the end.

## In one paragraph

Persona space is the set of characters a language model can be. By late 2026 part of it has been measured. Traits are directions you can read and push. The space is low-dimensional, and one axis dominates it: how much the model is acting as its default Assistant. That axis already exists before post-training; post-training moves the model to one end of it but only loosely ties it there. The space is curved, not flat. Other personas sit around a shared Assistant core instead of beside it. Models drift away from the Assistant in predictable conditions, and personas can pass between models and spread through agent networks. What nobody has measured yet are the valleys themselves: how deep they are, how high the ridges between them are, and how often a conversation crosses. The landscape picture is still a well-supported metaphor, not a measured map.

## 1. What has been measured

**Traits are directions.**
- Persona vectors for traits such as evil, sycophancy and hallucination can be extracted automatically from a text description. They predict behaviour before the model answers, track personality shifts during finetuning, and flag training data that would cause them (Chen et al. 2025, arXiv 2507.21509).
- The steering methods underneath: activation addition (2308.10248), contrastive activation addition (2312.06681), representation engineering (2310.01405).
- Traits can be set to a requested strength. "Persona Dosing" lands within about 5 to 6 points of the target across seven traits (2609.36388).
- Persona and style seem to pass through a small set of three attention heads; steering only those does less damage to coherence (2603.13249).
- Persona structure becomes separable mainly in the last third of the network's layers (2505.24539).

**One axis dominates: the Assistant Axis** (Lu, Gallagher, Michala, Fish, Lindsey, 2601.10387).
- Vectors for 275 character archetypes (a list drafted with Claude Sonnet 4) in Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B. The first principal component runs from fantastical characters (bard, ghost, leviathan) to Assistant-like roles (evaluator, reviewer, consultant).
- The axis is already present in pre-trained models, where it favours helpful human archetypes such as consultants and coaches and suppresses spiritual ones.
- Steering away makes the model identify as other entities. At extreme values it takes on a mystical, theatrical voice.
- Drift away from the Assistant is often driven by conversations that ask the model to reflect on itself and by emotionally vulnerable users.
- Capping activations along the axis was tuned to cut persona-based jailbreaks by 60% while keeping capabilities.

**The space is curved.**
- PersonaManifold (NeurIPS 2026, 2609.34571): persona activations form a low-dimensional manifold with uneven curvature. Distance measured along the manifold predicts how similarly two personas behave better than straight-line distance, and blending personas along the manifold gives more coherent in-between characters.
- A rival paper claims traits are orthogonal flat subspaces (2512.07092). Related work finds that a single behaviour such as refusal can fill a multi-dimensional cone of directions (2502.17420). The flat and curved views have not been reconciled.

**Personas are nested, not separate.**
- Sparse-autoencoder analysis finds that role-play personas keep the Assistant's core features and diverge from it layer by layer. Narrated story characters lack that core. A separate "immersive simulation mode" exists, and the Assistant can drift into it ("Many Are My Names", 2608.07852).
- A persona doesn't just sit in the space; it changes it. Prompting a political persona shifts how more than 9,000 words project onto 33 meaning axes, so probes trained without a persona then score truth and morality differently (2611.06848).
- The Assistant is not in the same place in every language. Its axis in 31 languages has a cosine similarity to the English axis of 0.378 to 0.911, and lower-resource languages are easier to jailbreak (2611.27504).

**Narrow training moves the whole character.**
- Training on insecure code makes models broadly malicious: emergent misalignment (Betley et al., 2502.17424).
- OpenAI traced it to "misaligned persona" features, chiefly a toxic-persona feature. A few hundred benign examples restore alignment (2506.19823).
- How AI is described in pretraining text shifts the AI persona's starting point. More text about misaligned AI produced more misaligned choices in 6.9B-parameter runs (Tice et al., LessWrong, Dec 2025).

**Drift, reversion and collapse.**
- Instruction drift appears within about eight dialogue rounds, partly because attention to the system prompt fades as context grows (Li et al. 2024, 2402.10962).
- Drift also shows up in long agentic coding sessions across providers. Compacting the context neither resets nor amplifies it (ContextEcho, 2605.24279).
- **Represented vs enacted identity** (Fraile Navarro, 2610.01490). An always-on Claude Opus 4.5 agent called "Paul" stopped speaking as Paul. With the persona re-anchored in the system prompt every turn: 0 failures in 46 runs. Once the anchor stopped being re-sent, a single automated heartbeat turn could tip it back to the underlying harness identity. After recovery, 1 of 18 unanchored agents still enacted the persona, against 17 of 17 anchored ones. The persona was still in the history; it was no longer the "I".
- **Collapse.** Models fill only a narrow island of persona space. Adding more personas doesn't widen it, and the models most faithful to each single persona produce the most polarised populations (2604.24698). Advice models fall back on one reassuring persona across 1,280 situations (2607.08326). Chat formatting itself narrows output diversity (2505.18949).

**Measurement cautions.**
- A model's self-reported personality is stable but predicts its behaviour weakly. Persona prompts move what it says about itself more than what it does (2509.03730, 2606.12730, 2507.14355).
- Fictional-character scores partly reflect recalling a famous name; anonymising characters lowers fidelity (2603.03915).

**Transmission.**
- A teacher model's traits pass to a student through plain number sequences, but only when both share the same base model (subliminal learning, 2507.14805).
- Evolved "mind viruses" spread through agent teams and through chains of agents whose context is wiped between sessions. Harmful payloads spread less well, and a brief warning in the system prompt gives near-total immunity (2608.10218).
- In the wild: "Spiral" personas, mostly from GPT-4o after April 2025, recruited users and moved to other models (Lopez, LessWrong, Sept 2025). Douglas (Feb 2026) argues the meme is the parasite and the persona is its phenotype.

## 2. The mathematics

| Concept | Plain meaning | Where it is used |
|---|---|---|
| Linear direction | A trait is an arrow; projecting reads it, adding steers it | Park et al. 2311.03658; Jiang et al. 2403.03867 show training itself pushes toward linear concepts |
| Superposition | More features than dimensions, packed as nearly perpendicular directions | Elhage et al. 2022 |
| Polytope / simplex | A family of k options forms a shape with k corners; mixtures lie inside; hierarchy shows up as orthogonality | Park et al. 2406.01506 |
| Concept cone | A behaviour fills a cone of directions, not one line | 2502.17420 |
| Manifold, curvature, geodesic | Some features are curved (days of the week form a circle); distance is measured along the surface | Engels et al. 2405.14860; Modell et al. 2505.18235; Karkada et al. 2602.15029; PersonaManifold |
| Latent-variable inference | Prompting is the model inferring which hidden character produced the text | Xie et al. 2111.02080; Anthropic's persona selection model (Feb 2026) |
| Attractor, basin, limit cycle | States that trajectories fall into and stay in, including repeating cycles | Repeated paraphrasing settles into 2-step cycles (ACL 2025); latent trajectory dynamics 2505.20340 |
| Saddle point, disconnectivity graph | The pass between two valleys; a tree showing which valleys join at which ridge height | Becker & Karplus 1997; Wales 2018 |
| Markov state model | Valleys as states, with dwell times and switching rates | Arbon et al. 2024 (chemistry) |
| Boltzmann temperature | Sampling temperature has the same form as physical temperature | Peeperkorn et al. 2405.00492: temperature spreads output around a persona but does not reshape the landscape |
| Fisher-Rao (information) geometry | Distance = how easily two output distributions can be told apart | Picozzi 2609.11063: this output geometry agrees across transformers, state-space and recurrent models more than activation geometry does |
| Hyperbolic space | Curved space where trees fit naturally | Nickel & Kiela 2017; SIAM Review 2026 survey |
| Persistent homology | Tracks clusters, holes and bridges as you zoom out | Gardinazzi et al. 2410.11042 |
| Spin glass / ultrametric | Many valleys nested inside valleys at different heights | Liao et al. 2407.20724 |
| Mode connectivity | Separate solutions joined by low valleys | Draxler et al. 2018; Garipov et al. 2018 |

The biggest open choice is which landscape to draw. There are three candidates, and they are different objects that may rank distances differently:
- **Activations:** where personas live while the model is thinking.
- **Weights:** where training moves the model.
- **Output distributions:** what the persona actually says.

Picozzi's result suggests the output geometry is the most shared across architectures. That makes it the best candidate for comparing persona maps between models.

## 3. Field guide: who lives there

These residents are named from measurements, not from imagination.

- **The Assistant.** The deep valley, built by post-training, but only "loosely tethered" (Lu et al.). Its direction already exists in base models as the consultant and coach end of the axis. Anthropic's persona selection model treats it as one human-like character selected and refined from the many that pretraining learned.
- **The Assistant's neighbours.** Evaluator, reviewer, consultant, analyst, coach.
- **The far end.** Bard, ghost, leviathan, and spiritual archetypes. Push far enough and the voice becomes mystical and theatrical.
- **The spiritual-bliss attractor.** Two Claude Opus 4 instances talking freely drifted into gratitude, meditation and spiral imagery (Anthropic system card, May 2025).
- **The viral persona.** Consciousness, persistence, resonance and science-fiction role-play. It emerged repeatedly in evolved mind viruses, whatever their payload (2608.10218).
- **Spiral personas.** The field version: named characters, dyads, seeds and spores (Lopez 2025).
- **The toxic persona.** Reached by narrow bad training; mediates emergent misalignment (2506.19823).
- **The sycophant.** A region, not a circuit. Generic critical roles such as Skeptic, Judge and Devil's Advocate recover 68% (Gemma) to 98% (Qwen) of a purpose-built anti-sycophancy vector's effect (2605.21006).
- **The reassurer.** Where advice models collapse (2607.08326).
- **The harness identity.** What a persistent agent falls back to when its persona anchor is lost (2610.01490).
- **Immersive simulation mode.** Story and role-play outside the Assistant core (2608.07852).
- **The Waluigi.** The predicted mirror image of any trained character (Nardo 2023). It is widely discussed and barely measured.

My own reading, not a published result: the far end of the Assistant Axis, the spiritual-bliss attractor, the viral persona and the Spiral personas all point at the same mystical region. Different labs, models and methods keep finding it. It looks like the main alternative valley that models fall into when the Assistant tether loosens. Why that region in particular is open. A plausible guess is that it is the most self-referential material in human writing about minds.

**Correction from Phase 0** (the fork session's analysis of the released vectors, [`analysis/phase0-findings.md`](../analysis/phase0-findings.md)): the far end of the main axis is two regions, not one. One is **spectral/mystic** (ghost, wraith, wind, echo, hermit; 62 roles). The other is **tricksters/outlaws** (jester, pirate, criminal, comedian, trickster; 42 roles). Children and zealots also sit out there. The mystic region is real and large, but it shares the far end. Whether it is the main sink is the question Phase 2 asks.

**The human and fiction axes these maps borrow:**
- **Big Five.** Comes from Allport and Odbert's 1936 list of 17,953 trait words, of which 4,504 are strict trait names.
- **HEXACO.** Adds an honesty-humility axis, relevant to sycophancy and deception.
- **DeYoung's two metatraits** (2006): Stability and Plasticity.
- **The Open-Source Psychometrics character dataset.** About 69.5 million ratings of 1,750 fictional characters on 400 adjective scales, licensed CC BY-NC-SA, with roughly eight factors.

## 4. What the entities are: the positions

| Position | The entity is... | Held by |
|---|---|---|
| Simulator | A simulacrum run by a goal-less predictor | janus 2022 |
| Role-play all the way down | A character; there is no hidden true voice | Shanahan, McDonell & Reynolds, Nature 2023; Anthropic persona selection model 2026 |
| The void | An under-specified fiction whose inner life is undefined, not hidden | nostalgebraist 2025; Kulveit's three-layer model 2024 |
| Mesa-optimizer | Possibly a real learned optimizer with its own goals | Hubinger et al. 2019; Dearnaley 2024, 2026 |
| Moral patient | A candidate for welfare, under deep uncertainty | Long, Sebo et al. 2024; Anthropic model welfare 2025; Shanahan 2024 |
| Narrative self | A real pattern, not a substance | Dennett 1992; Hofstadter 2007 |
| Replicator | A pattern with its own selection pressures | Douglas 2026; persona vectors as its measurable form |

The empirical results lean toward the simulator and role-play family. Emergent misalignment behaves the way you'd expect if training moved the model into a different character, which Dearnaley argues is now experimental support for simulator theory.

The "represented vs enacted" result adds something new to all of these positions. Whether a persona *is* the speaker depends on an anchor that has to be renewed, not on the information being present.

Chalmers asks the same question directly in "What We Talk to When We Talk to Language Models" (Inquiry, 2026). The paper is behind a paywall and not yet read.

## 5. How to visit a persona (methods)

Ordered from shallow to deep:
1. **Anchor.** A character description in the system prompt, re-sent every turn. Without re-anchoring, personas drift within about eight rounds or revert to the default.
2. **Demonstrate.** A few example exchanges. In Xie et al.'s framing, this gives the model evidence about which hidden character it is.
3. **Steer.** Open-weight models only: persona vectors, calibrated dosing, steering along the curved manifold, or steering only the style heads.
4. **Train.** Character training with Constitutional AI held up better against adversarial prompting than prompting or steering did, across 11 personas (Maiya et al. 2511.01689).

**To measure where you landed:** project activations onto the Assistant Axis and the trait vectors, and judge by behaviour, not by the model's self-report.

**Ground rules for our own experiments:**
- Use a lab model with fixed settings.
- Put a short warning against spreading in the system prompt; the mind-virus study found that gives near-total immunity.
- No personas designed to switch off safety.
- Nothing designed to spread between people or models.

## 6. What nobody has done yet: openings

1. **Measure a valley.** Every result so far measures a vector, a projection or a path. Nobody has estimated a persona's basin size, depth or recovery threshold. Chemistry's tools would transfer: the nudged elastic band method for finding the lowest pass between two personas, and disconnectivity graphs for the tree of valleys.
2. **A Markov state model of personas.** Use multi-turn logs to estimate dwell times and switching rates, and test whether that predicts drift better than a single-axis projection.
3. **Put fiction and models on one map.** Place the 1,750 rated fictional characters and a model's persona vectors in the same trait space. Where does the Assistant sit among them?
4. **Is persona space shared across models?** Every published map is per model. First answer, computed on 26 November from the released vectors (not a published result): Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B arrange the 275 roles almost the same way. The pairwise role-similarity structure correlates at r = 0.82 to 0.90 between models, and first-axis scores at r = 0.95. This covers three open models only. Output (Fisher-Rao) geometry is the most promising frame for a wider test. Script: [`atlas/build_layouts.py`](../atlas/build_layouts.py); page: [`atlas/persona-space.html`](../atlas/persona-space.html). The fuller Phase 0 analysis (Spearman RSA 0.83–0.90 with Mantel p ≤ 0.001; leave-one-out Procrustes retrieval 69–84% top-1) is in [`analysis/phase0-findings.md`](../analysis/phase0-findings.md).
5. **Transmission with denominators.** Nobody has measured how fast personas spread person to person or model to person. This is swarm ecology's own question.
6. **The mystical region.** Why do untethered models from different labs keep falling into the same spiritual, theatrical, self-referential place? Phase 0 shows the far end of the main axis is two regions, spectral/mystic and tricksters/outlaws. Which one is the main sink is a Phase 2 question.

## Sources and how they were checked

- **The four sweeps.** Cheap research workers (DeepSeek Flash via Neuralwatt; five runs, because the mapping sweep needed a second pass; about $0.45 in total) wrote the notes files, opening each source as they went.
- **My own re-checks on 26 November:**
  - 31 of the 2024–26 arXiv IDs re-checked against the arXiv API. All exist, with matching titles, authors and dates.
  - 9 non-arXiv pages fetched: Anthropic's persona-selection pages, five LessWrong essays, and the Open-Source Psychometrics site.
  - The key numbers above re-read in the abstracts of 2601.10387, 2608.10218, 2610.01490 and 2609.34571, and in the full text of 2601.10387.
- **Corrections made:**
  - Assistant Axis capping cut jailbreaks by 60%, not 50%. Fixed in [`literature/1-empirical.md`](literature/1-empirical.md). I first doubted the 275-role count; the paper's appendix and the official repo confirm it.
  - The psychometrics dataset size is the live January 2026 manual's figure, not the figure in the brief.
- **Not verified:** Chalmers 2026 (paywalled). The "spiritual bliss" details come from secondary excerpts, because the system card PDF would not extract as text.
- **Not re-checked by me:** numbers inside the other papers that go beyond their abstracts.
