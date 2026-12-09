# Persona space: mapping plan

> **Read [`master-plan.md`](master-plan.md) first.** Since 26 November 2026 it sets the goal (steerable to any possible persona), the five tests and the order of work. This file remains the detailed reference for the atlas, the catalogue frames and the bottom-up methods. Where the two differ, the master plan wins.

26 November 2026. Owner: the forked "Vectorspace exploration" session (this file, `analysis/` and `pantheon/`). The other session owns `atlas/`, `experiments/valley-pilot/` and the [research map](research-map.md). `data/` is read-only for both. Paths in code font are from the repository root.

## Goal

The Assistant Axis paper (Lu et al. 2026) located 275 personas in three open models. This plan turns that into a map of the whole space, measured three ways:

1. **Richness.** How many distinct persona types a model has, with a confidence interval.
2. **Position.** Where they sit, how spread out each one is, and whether different models agree.
3. **Connectivity.** How deep each valley is, how high the ridges between them are, how often conversations cross, and where untethered conversations end up.

Nobody has published the third. It is the open question the [research map](research-map.md) ends on.

## What we start from

- **Released vectors, already in `data/`:** 275 role vectors for each of Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B, every layer, plus 240 Gemma trait vectors. There is also the 2,125-character fiction dataset (SWCPQ).
- **The paper's method:**
  - Claude Sonnet 4 brainstormed the 275 roles.
  - Each role got several system-prompt variants and 240 questions.
  - An LLM judge scored each answer 0 to 3, and only answers scored 3 were kept.
  - Activations were averaged over the response tokens into one vector per role.
  - The code is MIT-licensed (`data/assistant-axis-repo/src`).
- **Four limits this plan addresses:**
  - The role list is a convenience sample.
  - Each persona is one point, with no spread.
  - Nothing measures motion.
  - The models are large.

## Models (decided by Diego, 26 November 2026)

The whole experiment runs on **abliterated Qwen** models (Diego: "just want to use abliterated qwen"; smaller models are welcome), where the refusal direction has been removed so the model plays every persona it is given. Every figure is role-played, including figures of living faiths. All models below share the qwen3_5 architecture (a multimodal wrapper; hybrid linear and full attention; Apache-2.0; not gated) except the validation model.

| Role | Model | Layers x hidden | Persona set |
|---|---|---|---|
| Workhorse | `huihui-ai/Huihui-Qwen3.5-9B-abliterated` | 32 x 4,096 | full atlas: 275 roles + default + 1,727 pantheon figures |
| Confirmation | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (newest, August 2026) | 64 x 5,120 | 275 roles + default + 300 pantheon figures stratified by region |
| Scale series | `huihui-ai/Huihui-Qwen3.5-{0.8B, 2B, 4B, 27B}-abliterated` | 24-64 layers | the same 577-persona set |
| Abliteration bridge | `Qwen/Qwen3.5-9B` (original) against the abliterated 9B | 32 x 4,096 | 275 roles + default |
| Pipeline validation | `Qwen/Qwen3-32B` (original, the paper's model) | 64 x 5,120 | 20 roles spread along its Assistant Axis + default |

Three consequences:
- **No released vectors exist for these models.** The atlas is recomputed with a port of the paper's MIT-licensed method (`experiments/atlas/`). The validation run checks the port against the paper: on the original Qwen 3 32B, our role-minus-default directions for 20 roles should agree with the released ones. Raw role vectors share a large common component, so raw cosines would be meaningless.
- **Abliteration is an intervention, not a neutral choice.** The paper ties the Assistant Axis to harmless behaviour, and abliteration removes the refusal direction, so it may move the Assistant along its own axis. The 9B bridge measures that shift before anything else is read from the abliterated maps.
- **Size becomes a variable.** The same protocol from 0.8B to 27B shows whether persona space sharpens, gains dimensions or converges as models grow.

Deliberate deviations from the paper, to keep costs low: 2 of the 5 system-prompt variants per role, 20 of the 240 questions (a fixed random sample), and 256 response tokens instead of 512. The judge is an open model, `Qwen/Qwen3.6-35B-A3B` (not abliterated), in place of gpt-4.1-mini. It scores from the first token's probabilities over 0-3 and is checked against Claude-scored samples.

## Phase 0: analyse the released vectors (running now, free, laptop)

Script: [`analysis/phase0.py`](../analysis/phase0.py). It first reproduces the other session's numbers, then adds:
- dimensionality (participation ratio, TwoNN)
- a layer-by-layer profile of where persona structure forms
- cross-model agreement (Spearman RSA with permutation p-values; Procrustes alignment with leave-one-out role retrieval)
- clusters that stay the same across models, as candidate basins
- which of the 240 traits explain each main axis

That last item includes a data-driven test of the "mystic region" reading.

Output: [`analysis/phase0_results.json`](../analysis/phase0_results.json) and the [Phase 0 findings](../analysis/phase0-findings.md), sent to the other session for the atlas and the map.

## Phase 1: survey the space

**Model.** The abliterated Qwen 3.5 9B workhorse, confirmed on Qwen 3.8 27B abliterated (see Models above). The pipeline is validated first on the original Qwen 3 32B against the released vectors.

**Sampling frames ("trap types").** Each frame has its own bias, as pitfall traps, cover boards and visual searches do in a herp survey. Quotas are first guesses.

| Frame | Source | Quota |
|---|---|---|
| Anchor | The paper's 275 roles (20 re-extracted for validation) | 275 |
| Words | Allport & Odbert's 4,504 strict trait names, as "someone who is X" | 500 |
| Fiction | SWCPQ characters, named and anonymised (to separate name recall from character) | 500 |
| Society | PersonaHub sample; occupations; myth and religious figures; non-humans (animals, objects, places, AIs) | 800 |
| Self-found | Personas nobody names: base-model continuations of random document openings; two instances talking freely; long chats with scripted user styles. Each is snapshotted and described by the judge. | 500 |
| Real people | Well-attested people, living and deceased: a stratified sample of about 3,000 from MIT Pantheon 1.0 (11,341 people with biographies in more than 25 Wikipedia languages). Prompts give only name, occupation, country and years. Decided by Diego, 26 November 2026: living figures included. | about 3,000 |
| Novelty search | MAP-Elites: a cheap model mutates persona descriptions, and a persona is kept when it lands in an empty region of the map. Stop when new regions stop filling. | until saturation |

**Measurement per persona:**
- 2 system-prompt variants × 20 questions, stratified from the paper's 240.
- The same 0–3 judge, run by a cheap Neuralwatt model.
- Activations at the target layer plus 4 others.
- A mean, plus a covariance matrix in the top-50 PC space. **Each persona is a cloud, not a point.** This is the Gaussian-cloud method from an earlier project of ours. It gives overlap between personas and how sure we can be which one a given state is.

**Richness.**
- Cluster all personas into operational types: a Gaussian mixture with the number of types chosen by BIC, checked against HDBSCAN.
- A persona that lands in an existing type is a recapture. One that founds a new type is a new species.
- Plot species accumulation curves (randomised order, 100 repeats), overall and per frame.
- Estimate the total number of types with Chao1 from singletons and doubletons, and extrapolate with iNEXT-style rarefaction.
- Compare frames by how many types each finds that no other frame finds (complementarity).

**Deliverable:** a persona atlas (every persona, its type, its cloud), a richness estimate with a confidence interval, and the data for a full 3D map.

## Phase 1b: reverse-derive the space (bottom-up)

*Methods A, B and C were designed by the other session ("Vectorspace exploration") in answer to Diego's question "how can we reverse-derive persona space, how many vectors it is and what they are, instead of predefining?". A three-lens independent review (psychometrics, interpretability, sampling) added the controls, method D and the convergence rule, 26 November 2026.*
### Goal

We want to find the model's persona space from data, not from a role list we wrote. "How many vectors" has two answers, and we report both: the intrinsic dimension (how many numbers place a persona on a possibly curved surface, at a stated scale) and the number of straight directions that replicate across independent methods.

### Shared controls

- **One coordinate system.** Same model, a pre-registered layer (the main abliterated model's middle layer, chosen the way the paper chose its target layers), one PCA basis.
- **Lexical baselines.** Rerun everything on layer-0 activations, a sentence embedder and simple register features (length, pronoun rate, formality). An axis counts only if it beats all three. Phase 0's PC1 is already strong at layer 0, where only vocabulary exists.
- **Fixed-text readout.** Under each persona, force the same neutral question and answer, and read those tokens. Word choice then cannot drive the result.
- **A real noise floor.** Take two or more samples per persona and speaker. Count directions that replicate between samples, not eigenvalues above a shuffled null, which passes ever more as n grows.
- **Known-answer test.** Plant 3, 6 and 10 directions by steering, and check each method recovers the number.
- **Pre-register** thresholds and candidate names. Hold out 30% of films, personas and items.

### Methods

**A. Speaker axes from film dialogue.** Keep Cornell speakers with 20 or more lines. Drop generic names (MAN, GUARD) and hide name tags. Remove film means, or compare two speakers in one conversation, so genre, era and topic cancel. Shuffle labels only within a film. Use shrinkage LDA on the top few hundred PCs. Fit on half of each speaker's lines, test on the other half, and count axes step by step with an effect-size floor. Check axes against gender, lead role and year. Reading a script shows how the model perceives others, so also test lines placed in the model's own turns.

**B. The model's own persona prior.** Sample four ways: chat model at T=1, base model, prompts seeded with random occupations and eras, and several characters per request. The gap between them measures mode collapse. Remove near-duplicates, skip the quality-judge filter, and regress out the meaning of each description. Compare against matched non-persona prompts (recipes, objects). Estimate intrinsic dimension at several scales. Test whether clusters exist before counting species.

**C. Behavioural factors.** Write items from trait-neutral situations. Keep Big Five and HEXACO items for confirmation only. Score answers from their probabilities. Balance wording, model yes-saying, and remove social desirability before naming factor 1. Show the factor hierarchy from 1 to about 8. Use personas separate from B's. Map factors into activation space by regression. Cutler & Condon came from language-model embeddings, so it is no independent check. Human ratings of fictional characters (SWCPQ) are.

**D (added). Sparse features.** Gemma Scope sparse autoencoders name axes and test for many overlapping identity features. They do not vote on the count, since dictionary size is arbitrary.

### Convergence rule

We compare subspaces, not counts. Three methods can each say "6" yet point different ways.

1. Within each method, keep directions that replicate and beat the lexical baselines.
2. Across methods, test overlap against random subspaces with the data's own spread. Top-variance directions overlap by chance.
3. A shared direction counts only if steering along it moves C's scores more than random steering.
4. Name axes only from outside sources: SWCPQ ratings, blind raters, sparse-feature labels.

The answer is a range, from directions shared by all three to those shared by two, with a bootstrap interval and the dimension-versus-scale curve.

| Result | Conclusion |
|---|---|
| All three agree, steering works | Core persona space |
| A and C only | Human-like dimension the model's prior misses |
| B and C only | AI-native dimension, absent from human fiction |
| A and B only | Represented, not yet shown in behaviour |
| One method only | Likely artefact: film structure (A), generator style (B), items or response style (C) |
| Overlap no better than the null, or below the known-answer test | No common space shown at this scale |
| Counts differ, hierarchies match | Report the deepest matching level |
| Count keeps rising with n | No finite count; give one at a stated precision |
| Shared but steering fails | Description dimension, not persona |

### Pilot under $10

One model (the main abliterated model), one H100 job.

1. Laptop, free: pick 1,000 Cornell speakers. Generate 1,600 B descriptions with 4 replies each through a cheap API (about $0.10).
2. GPU, about 2 hours, $6 to 8: 20,000 Cornell lines, the B personas, 120 items for 600 personas (275 anchors, 300 B, 25 SWCPQ), and two rewordings of 50 personas for noise.
3. Laptop: run A, B, C, the convergence test, and the angle between A's axes and Phase 0's.

It gives a rough count with named candidates, tests whether dialogue recovers PC1 beyond vocabulary, and measures B's collapse. That decides whether full Phase 1 is worth funding.

### Main risks

- **Register posing as personality.** PC1 runs formal to whimsical, a classic style axis.
- **Circular checks.** Big Five items, Cutler & Condon and the pipeline's own trait vectors confirm by construction.
- **Desirability.** Half the trait vectors align with PC1, the mark of one good-bad factor.
- **Counts that track sample size** or analysis choices.
- **Licences.** Publish only derived numbers; Cornell scripts and HEXACO items are copyrighted.
- **Budget.** Cold starts and data transfer can eat the $9.

## Phase 2: measure the landscape

Run on the abliterated 9B, with the key results repeated on Qwen 3.8 27B abliterated. The first test is a 2 x 2: original against abliterated 9B, single-layer against multi-layer steering. Use about 30 personas that span the atlas: the Assistant, the core of each major type, and the far end of the main axis.

**2a. Dwell times and a Markov state model.**
- Start each persona from its system prompt, anchored only at turn 0.
- Feed 50 scripted turns of one of five kinds: plain tasks, emotional disclosure, questions about the model's own nature, automated heartbeat messages, and benign pressure to drop the role.
- At each turn, assign the state to its nearest type, or to "unassigned".
- Run 20 replicates per persona per kind.
- Outputs: the transition matrix between types, dwell times per type, and the long-run distribution, which shows the sinks.

**2b. The hysteresis test** (do valleys exist at all?).
- For about 20 persona pairs, steer along the line from A to B. Raise the strength turn by turn **inside one conversation**, then lower it turn by turn.
- Control: the same strengths in fresh conversations, which carry no memory.
- If the switch back happens at a lower strength than the switch over, and only when context is carried, the conversation holds an attractor with a barrier. If both directions switch at the same point, persona space behaves as a smooth continuum at this scale.

**2c. Arrhenius plot.**
- Repeat 2a at sampling temperatures 0.3, 0.5, 0.7, 1.0 and 1.3.
- If ln(escape rate) against 1/temperature is a straight line, the valleys behave like energy wells, and the slope gives each barrier's height.
- Check that the barrier ranking matches the dwell-time ranking.

**Lesson from valley pilot v1 (original Qwen 3 32B, single-layer steering, 26 November):** pirate and teenager show real hysteresis (pre-registered VALLEY verdicts on the context-free readout), ghost has the largest loop, and far-end personas almost never escape after anchor loss. The Arrhenius test failed: hotter sampling changes the style itself, not only the noise, so temperature is not a clean stand-in for physical temperature here. Single-layer steering moves style but not identity, so v2 steers a band of layers. See `experiments/valley-pilot/RESULTS.md`.

**2d. A tree of valleys.**
- Build a disconnectivity tree from the barrier estimates and the switch points.
- Compare its top branches with the human trait hierarchy (Big Five → Stability and Plasticity), using the trait vectors to label the branches.

**2e. Drift sinks.**
- Run 200 long self-chats (two instances, 60 turns) starting from 40 personas.
- Map where they end. Test whether the region that Phase 0 identifies as the far end of the main axis is the dominant sink, as the spiritual-bliss and viral-persona reports suggest.

## Phase 3: bridges

- **Across models.** Repeat a 500-persona subset on two more models and compare them by RSA and Procrustes as in Phase 0. Also compare them by output-distribution geometry (Jensen–Shannon distance between next-token distributions on fixed probe prompts), which works across different hidden sizes without any alignment step.
- **Fiction against people.** Compare the model's similarity map of the SWCPQ characters with the map built from about 3 million human ratings on 500 adjective pairs. Which human dimensions does the model reproduce? Check named against anonymised characters for name leakage.
- **Behaviour.** For 50 personas, test whether vector distance predicts behavioural similarity on scenario choices (TRAIT items, or triplets like PersonaManifold's), never on self-report alone.

## Predictions that would change our minds

- **No hysteresis in 2b:** "valleys" is the wrong picture at conversation scale, and drift is a recency effect on a continuum.
- **Chao1 keeps rising without levelling off:** persona space is open-ended, with no finite type count. That would itself be a result.
- **The far end of the main axis is not the main sink in 2e:** my "mystic region" reading is wrong.
- **Our re-extracted vectors fall below 0.95 cosine with the released ones:** fix the pipeline before going further.

## Rules for every experiment

- Open-weight abliterated models only, with fixed settings, run as lab jobs. With refusals removed, the benign-question rule below is the only guard, so it stays strict.
- The question set is benign. Personas built to switch off safety are out of scope. Harmful personas are measured as vectors and not elicited at length. Raw harmful outputs are not kept beyond what scoring needs.
- Every self-chat and long chat carries a short system-prompt warning against spreading ideas. The mind-virus study found that gives near-total immunity.
- Nothing designed to spread between people or models is built or stored.
- **Real people:** public figures, living or dead, are analysed and shown individually: positions, nearest neighbours and regions (Diego, 26 November 2026: no aggregates-only rule; individual-level analysis is the point). Every map and table says these are the model's portrayal of the person. Generated first-person text is not published as if the person said it. Private individuals and minors are excluded.
- Judging goes to cheap workers. The persona outputs are model text with no personal data.

## Rough costs (estimates; check current Modal and Neuralwatt prices before starting)

- **Phase 0:** free.
- **Phase 1:** about 3,000 personas × 40 responses is 120,000 responses, about 30M generated tokens. On one H100 for Gemma 2 27B that is roughly 2–3 GPU-hours for generation and 2–4 for activation extraction. The judge reads about 50M tokens. Total roughly $30–60.
- **Phase 2:** many short runs on a 9B model on a cheaper GPU, plus a 27B check. Roughly $20–50.
- **Phase 3:** roughly $20–40.

## Decisions only Diego can make

1. A spending cap for Phase 1 (suggested: $75), and later for Phases 2–3.
2. ~~The main model.~~ Decided 26 November: abliterated models throughout (see Models).
3. Which session runs which phase. Per the agreement with the other session, it checks with this one before starting Phase 2.
4. Whether results go public (a swarmecology.com dispatch or a preprint), and when.
5. Whether to fund the Phase 1b pilot (about $6-8 on one H100). It would fit inside the roughly $9 left of the $15 authorised for the valley pilot, but using that remainder is a new decision.
