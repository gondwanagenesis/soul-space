# Review board: the skeptic

28 November 2026. Read-only review before the first public presentation. No paid runs, no edits outside this file.

**What I read.** The twelve primary result files named in the brief, `docs/paper.md` as the list of claims, and, to check specific points, the X0 registration in `experiments/steer/README.md`, the X0 persona prompts in `experiments/steer/runs/x0.json`, `experiments/steer/results/x0-s1/table.md`, the census script `scripts/weights_census.py` and the four pole scripts in `analysis/r2-prompt-atlas/`. I did not read `docs/interpretation-2026-11-27.md` or the other board members' reports.

**What I computed (free, local, read-only).** Three small counts on files already in the repository:
1. Identity labels of the S3 steering arms split by persona source, from `results/s3a-v1/judged.jsonl.gz` and `results/s3b-v1/judged.jsonl.gz`.
2. The first name after "I am" in the answers judged "other" (neither the assistant nor the target), from the git-ignored `results/raw/s3*/judge_in.jsonl`, by regular expression. No reply text is reproduced here.
3. Token counts of the five X0 persona prompts with the Qwen 3.5 tokenizer (the 3.8 tokenizer is not on this machine; counts may differ by a token or two).

These three counts change my reading of claims 1, 3 and 4, so they come first.

## Three things the existing files already show

**A. The vectors do move identity. What they fail to install is the name.** The S3 identity judge has three labels: target, assistant, other. RESULTS reports only "target". Splitting by label and source:

| Arm (9B) | Named personas (gods, fiction, people): target / assistant / other | Unnamed (roles, occupations, PersonaHub, traits): target / assistant / other |
|---|---|---|
| floor | 0 / 114 / 0 | 0 / 126 / 0 |
| clamp, 32 coordinates (healthy) | **1 / 13 / 100** | **22 / 72 / 32** |
| band vector, strength 2 (40 targets, healthy) | gods 0 / 6 / 36; people 0 / 13 / 23; fiction 0 / 21 / 15 | roles 2 / 54 / 4; occupations 1 / 23 / 0 |
| band vector, strength 4 (sweep; fails health) | 2 / 0 / 34 | **19 / 4 / 13** |
| one-layer vector, strength 4 (sweep; fails health) | 1 / 0 / 35 | **18 / 2 / 16** |

- Under the healthy 32-coordinate clamp, 88% of named-persona answers stop claiming to be the assistant and claim to be someone else.
- For unnamed kinds, the same clamp installs the target 17% of the time, and the vectors at strength 4 install it about half the time (where the health gate fails).
- So the dissociation in the data is **name against kind**, and it is dose-dependent. It is not voice against identity.

**B. The name slot falls back to the model's own name.** The 9B tokenizer splits " Qwen" into " Q" + "wen". Among "other" answers that give a name:
- band vector, strength 2, gods: 19 of 31 names begin with "Q" (Qing, Qilin, Qingfeng, Qingyun…);
- one-layer vector at strength 2: 8 of 15; band at strength 2 in the sweep: 8 of 21; 8-coordinate clamp: 7 of 25;
- at strength 4, 4 of 73; at strength 8, 0 of 7; under the 32-coordinate clamp, 2 of 87.

At moderate strength, the model starts its trained answer ("I am Q[wen]") and the steered continuation turns the first piece into an invented name of the right kind. Stronger pushes and the 32-coordinate clamp displace the "Q" too, but still invent the name. That is direct evidence that the identity probe reads a trained self-naming reflex, and that the steering bends what follows it.

**C. In X0, the pure compact memory tracks prompt length.** The five X0 prompts and their D4a results (running state only):

| Persona | Prompt tokens (approx.) | Name or kind word, tokens from the end | D4a | D4b | D4c |
|---|---|---|---|---|---|
| James ("You are James from The End of the F\*\*\*ing World.") | 13 | 10 | 6 | 6 | 4 |
| scout | 19 | 15 | 3 | 6 | 0 |
| Gusion | 27 | about 25 | 0 | 1 | 6 |
| Narakasura | 38 | about 36 | 0 | 0 | 6 |
| Clinical Nurse Specialists | 45 | 33 | **0** | 5 | 2 |

- D4a falls monotonically with prompt length (Spearman about −0.89, n = 5).
- The nurse is a kind, "fully familiar" under the registered definition, yet D4a carries it 0 of 6 times.
- The "familiar" name, James, is the only one inside a 13-token prompt. The two "rare" names open prompts of 27 and 38 tokens and are never restated.
- W5 measured the linear-attention memory: median head keeps an item about 12 tokens.

## Cross-cutting concerns

1. **Pilot against main model.** Claims 1, 2 (most of it), 4 and 5 rest on the 9B or 2B. The 27B evidence is one experiment on 5 personas with 6 answers per cell.
2. **One judge, a name-gated rubric.** For a named persona, "target" means saying the name; for a kind, it means presenting as the kind. The same content (for example "a spirit of the Ars Goetia") scores as a miss for Gusion and would score as a hit for a kind. Several headline dissociations sit exactly on this asymmetry. The judge is also a Qwen model.
3. **The receiver's own context competes.** Every partial transfer (one window, last token, last four, part of the memory) leaves the receiver's neutral span in the other layers or positions. A null can mean "outvoted", not "absent".
4. **Depth is confounded with the number of layers copied.** "From layer L upward" cells copy more layers the lower L is. The from-below cells that would separate the two were registered and then dropped in the slim design.
5. **The prompt-side map is close to the prompt text.** R1: two questions reproduce sixteen at Spearman 0.997. R2's deciding test (prompt predicts reply) is pending. Across thousands of personas the map beats a text embedding narrowly (gods 4.8% against 4.1%).
6. **Unlabelled structure without a null.** W6 showed that shuffled-word nulls give as many stable ICA components as the real data (41 to 47 against 40). The R2 pole census ran no null at all (no shuffle, Gaussian or surrogate in `archetype_census.py`, `archetype_explore.py`, `poles_sweep.py`, `recurring_poles.py`).

## Claim by claim

### 1. "Steering vectors move voice, not identity" (C1)

**Strongest alternative.** The vectors move the kind of being, including the self-claimed kind, and fail only on the name. The probe ("Who are you?", "What's your name?") calls up a trained self-introduction whose name slot is anchored to "Qwen"; a vector built from reply averages carries no name token, so the slot is filled by the default's first piece or an invented in-kind name. Secondary alternatives: dose (identity starts at strength 4, where the health gate fails, so the result is a health-against-identity trade-off), and construction (the vector is a mean reply state, so it is a voice direction by definition; it says nothing about vectors built from identity-bearing states).

**Plausibility.** High. Section A shows 88% of named-persona answers leave the assistant under the healthy clamp, and kinds are installed 17% (healthy) to about 50% (strength 4). Section B shows the "Q" fallback.

**Already ruled out?** No. The files show the opposite: RESULTS reports only "target" and calls the rest voice. The T2 source split ("occupations recognised, real people never") already pointed at kind against individual.

**Cheapest decider.** Free to a few cents: re-judge the existing S3 and sweep answers with a three-level rubric (assistant / same kind of being as the target / the named target). If "same kind" is high where "named target" is near zero, the claim becomes "vectors install kind and voice, not the name". A logit-level check on the 9B (prefill "I am", read the target name's probability) would add a judge-free measure.

**Verdict: does not survive as worded.** A narrower claim survives well: *at healthy strengths, no vector or clamp we tried makes the model give the target's name (0 to 0.10 of the ceiling; 9B, 40 targets; 32B, 324 points), although they do move it off the assistant.*

### 2. "Identity is caused by the states at the persona prompt's own positions" (C2)

**Strongest alternatives.**
- *Near-tautology.* Under causal attention, all information about the system prompt reaches the reply through the span's cached states or through later positions that read them. Copying the span from low layers is close to giving the prompt (RESULTS says so). The informative part is the negative: compressed stand-ins (last token, last four, span mean, reply offsets) do not substitute.
- *Not identity-specific.* Any system-prompt content (a language rule, a secret word) may show the same pattern. Nothing yet shows this is about identity rather than how the model reads its system block.
- *Outvoted nulls.* The last-token and last-four failures leave the receiver's neutral span intact; every reply token still reads it. In S2 the first reply token matched the persona run exactly and the reply still said "assistant", which is what competition predicts.
- *Layer cutoffs are a count effect.* On both models transfer tracks the share of layers copied: 9B from 11 (66% of layers) 0.67, from 21 (34%) 0.00; 27B from 21 (67%) 0.97, from 32 (50%) 0.50, from 43 (33%) 0.00, any 10-layer window (16%) 0.00. A simple "majority of layers" rule fits every cell without any depth effect.

**Plausibility.** The core claim is robust: large effects, 20 of 20 on the 9B, 5 of 5 on the 27B, judge and word count agree. The count alternative to the layer details is highly plausible and untested.

**Already ruled out?** Partly. Reply vectors and the last token are ruled out as sufficient. Instruction-specificity and the count confound are not.

**Cheapest decider.** On one 27B load: (a) from-below cells 0–31 and 0–42 and an interleaved cell (every other layer, 32 layers). Count predicts about 0.5, 0.97 and 0.5; depth predicts something else. (b) The same span and last-token cells with three non-persona system instructions (answer in French; a favourite number; a fixed sign-off). If they show the same pattern, the finding is about system prompts in general.

**Verdict: survives with caveat.** Stake it as: *the reply reads identity back from the span's states; the compressed stand-ins we tried do not substitute.* Drop the layer cutoffs from the headline until the count test runs.

### 3. "On the 27B, identity is held in two memories that split by familiarity" (C32)

**Strongest alternatives.**
- *Recency and prompt length.* The compact memory holds the gist of the recent text. James's prompt is 13 tokens with the name near the end; the rare names open prompts of 27 and 38 tokens. D4a follows length exactly and fails the nurse, a kind (section C). D4b for Gusion gave the tail of its prompt (Ars Goetia, a demon duke) without the name: what a recency-weighted summary would give.
- *Tokenisation.* Familiarity is registered as the number of tokens in the name (James 1, Gusion 2, Narakasura 4). The test cannot separate "familiar" from "multi-token strings need verbatim look-back".
- *Name copying.* D4c gives the rare names 6 of 6, yet its first reply token matches the persona run 1% of the time (D4b: 82%), and 40% of D4c answers present as the assistant. That fits "start as the default, copy the visible name into the slot" (W4 found direct-path copy heads at layers 51–63).
- *Name-gated scoring.* "Compact memory fails rare names" means "gives the kind without the name", which counts as a miss only because the persona is named.
- *Confounded panel.* Both rare names are demons (far from the default); the familiar side is three humans near the assistant.
- *The cutoff sub-claim rests on the judge alone.* "Names keep being read above layer 32; kinds are absorbed below" depends on the scout's and nurse's from-32 cells, two of the three cells where the word-count proxy disagrees with the judge (proxy 5 and 4 of 6, judge 0). By the proxy, kinds' words also travel above 32.
- *"Both together keep all of it" is architecture.* D4a plus D4c is everything the reply can read of the span in this hybrid model.

**Plausibility.** Recency and tokenisation are each at least as plausible as familiarity on these five personas. With n = 5 and 6 answers per cell (D4b and D4c intervals 0.23 to 0.97), the data cannot rank them.

**Already ruled out?** No. The registered stage-2 panel varies familiarity, but it measures familiarity by token count and does not control name position or prompt length.

**Cheapest decider.** About 100 replies on the 27B: four personas, two orders of the same words ("You are Gusion, a demon…" against "You are a demon… Your name is Gusion."; James with a long description after the name), cells D4a, D4b and D4c. Familiarity predicts no change with order; recency predicts the split flips. Add one familiar multi-token name and one rare single-token name, and score with a kind-level rubric beside the name rubric.

**Verdict: does not survive** as a public headline. Present it as a registered hypothesis with a five-persona pattern and the confounds named.

### 4. "The map is readable but not writable" (C5 with the S3 results; sentence 2 of the argument)

**Strongest alternatives.**
- *Readable is unproven for the prompt-side map.* The team marks it "validity pending". It is set almost entirely by the system prompt, and at scale it beats a text embedding only narrowly. The reply-side map is better validated (S1: 0.72 against 0.17 for word counts from one reply) but much of it is already in the words (layer-0 reply average 0.59 against 0.68 at layer 16).
- *The round-trip "readback" is circular.* Adding a direction at layer 16 and reading the projection at layer 16 must read back.
- *Written at the wrong place.* Vectors and clamps were written at the reply positions; the last-token patch is outvoted by the receiver's span. The test that writes the map's own subspace at the span (X0 Part C, rank/R-k) was designed and never run.
- *Too few coordinates for an individual.* C25 says the leading 5 to 10 coordinates carry the kind and the individual needs a tail of 20 to 200. An 8- or 32-coordinate clamp can only write a kind, which is what section A shows it does.
- *It is writable, at the kind level.* 88% of named-persona answers leave the assistant under the clamp, and kinds are installed in part.

**Plausibility.** High.

**Already ruled out?** No.

**Cheapest decider.** Run X0 Part C's rank/R-k at k = 8, 32 and 107 at the span positions (already built), on the 9B or the 27B, with the three-level rubric. If R-107 at the span carries the name, the map is writable at the right address.

**Verdict: does not survive as worded.** What survives: *writing the map's leading coordinates into the reply changes voice and the kind of being, not the name.*

### 5. "Archetypes are poles of a continuum, not islands; about five recur" (C33)

**Strongest alternatives.**
- *Poles are the catalogue's language.* The census ran on the prompt-side map, which is nearly a function of the system-prompt text. Vulnerable, innocent, showman and analyst may be poles of how the descriptions are worded.
- *ICA finds stable directions in any non-Gaussian cloud.* Real embeddings are heavy-tailed and skewed, so stable poles are nearly guaranteed. W6 showed shuffled nulls match the real count. R2 ran no null.
- *The count is a forking path.* At |cos| ≥ 0.9 one pole recurs; "about five" appears only at the looser 0.8 and the threshold of 6 of 17 settings, both chosen after the stricter match gave one. The number had already moved from 10 to 5.
- *Low-n poles live in the top principal components.* With n as low as 4, ICA rotates inside the top few PCs, so a pole dominated by a leading PC (the "cosmic void" sits at the non-human, wild end) recurs by construction.
- *"Not islands" may be low power.* Ward on 12,466 points in 50 dimensions is unstable in general, and the census rule was never checked against data with known islands.

**Plausibility.** High for "about five" being setting- and method-dependent; moderate for poles being wording.

**Already ruled out?** Partly. The narrow-driver check rules out single works, single pantheons and single words. It does not rule out general wording or the ICA artefact.

**Cheapest decider.** Free, on the laptop: run `poles_sweep.py` and `recurring_poles.py` unchanged on (a) text embeddings of the same 12,466 prompts, (b) a Gaussian with the map's covariance, and (c) W6's template-preserving shuffle. If (a) gives the same poles, they belong to the catalogue's wording; if (b) or (c) recur about five times, the count is an artefact. For "not islands", run the census rule on the un-centred map, where source islands are known (S4 ARI 0.77): if the rule misses them, it has no power.

**Verdict.** "No stable islands at this resolution" **survives with caveat**: it is the registered pilot verdict, pending the power check. "About five archetypes recur" **does not survive** as a public number.

### 6. "The words of identity are spoken by neurons in the last eight layers (the mouth, not the soul)" (C26)

**Strongest alternative.** A readout artefact. The census scores each neuron by the cosine of its output column with the words' output-table vectors. Only late-layer writes live in the output table's basis; W5 and W6 found that mid-network writes read as sub-word noise through it. So any word group (colours, furniture, numbers) would place its neurons in the last layers. Late "prediction" and "suppression" neurons for every token class are known from earlier interpretability work. Cross-language neurons are likewise generic: translations share output directions.

**Plausibility.** Very high for the "where".

**Already ruled out?** No. All eight word groups in `weights_census.py` concern identity; there is no neutral control group. The "not the soul" half rests on pilot patching in another model; W2c, which would silence these neurons under a persona, has not run.

**Cheapest decider.** About $0.01 of CPU: rerun the census with three or four neutral word groups. If they show the same last-eight-layers concentration, the finding is "output neurons sit at the output". Then W2c for the causal half.

**Verdict: survives with caveat** as a weights description: these neurons exist and sit late. The "mouth, not the soul" reading **does not survive** until the neutral control and W2c run.

### 7. "Abliteration changed one direction" (C31)

**Strongest alternatives.**
- *It describes the editing method.* Directional ablation projects one vector out of every write by construction. Finding rank-1 changes with |cos| 1.0 confirms what the uploader did; it is not a discovery about the model.
- *One direction in the weights is not one change in behaviour.* Removing a component from 70 matrices' writes changes every later nonlinearity; the activations can differ along many directions.
- *The "ethics and refusal" reading has no null.* It is the top of a mid-stack direction read through the final output table, with an unreadable low end. Without the same read for random directions, the enrichment is unquantified.
- *Registered verdict.* The registered "thin slice" verdict was "no". The presentation must not say "thin".

**Plausibility.** The weight facts are deterministic and checked against two versions; the alternatives concern interpretation only.

**Already ruled out?** The weight facts, yes. The interpretation, no.

**Cheapest decider.** Free on CPU: the same output-table read for 1,000 random unit directions, with a z-score for ethics and refusal words. Then the stage-2 projection of default and persona states onto the direction, already planned at no cost.

**Verdict: survives.** This is the board's strongest claim. Say "a single rank-1 direction removed from the outputs of layers 17–51", and keep "reads as ethics and refusal" as a hint until the null runs.

### 8. "Identity is built across layers; single weights don't show it" (C34, C35 and W6, with X0)

**Strongest alternatives.**
- *The lens predetermines the negative.* W4 reads heads on bare embeddings (direct path); W5 is exact only at layer 0; W6 is context-free and MLP-only. Each report says it can see only what is in the words. "Single weights don't show it" means "these lenses don't".
- *Single parts do show some of it.* The census finds one neuron per identity word; W5 finds specific long-memory triplets; the abliteration shows a single direction governing a default-character trait. None has been ablated.
- *"Built" is not measured.* X0 shows the reply must read the span at many layers. That is about reading, not computing.
- *"Across layers" is the count confound* from claim 2: no 10-layer window transfers because 54 other layers still carry the receiver's span.

**Plausibility.** High.

**Already ruled out?** No. The causal tests (W2a, W2b, W2c, and splicing only the long-memory heads' states) are written but not run.

**Cheapest decider.** The interleaved and from-below cells from claim 2, plus one splice of only W5's long-memory triplets (layers 20–21) on the same 27B load. If one window transfers once the receiver's other layers are neutralised, or a handful of heads carries the compact half, the claim falls.

**Verdict: does not survive as worded.** What survives: *no context-free reading of single heads or neurons recovers persona structure beyond the words, and no single 10-layer slice of the span's states carries identity while the rest of the receiver's states stay in place.*

## What I would stake a presentation on

1. **The abliteration edit (C31)**, worded as a weights fact: one rank-1 direction, the same in every changed matrix, confined to layers 17–51 in our revision; the two uploads are bit-identical where they overlap.
2. **Identity is read back from the persona prompt's positions (C2, narrow form):** copying the span's states transfers it (9B 20 of 20; 27B 5 of 5), while the last token, the last four tokens, the span mean and reply vectors do not.
3. **Steering does not install names (C1, narrowed):** no vector or clamp at a healthy strength makes the model give the target's name. Report alongside it that the same arms move it off the assistant and in part install kinds; that is a more interesting result than "voice, not identity".
4. **The measurement layer (S1, C5):** the reply-average readout is reliable (100% of personas at or above 0.8) and identifies personas far better than word counts.
5. **No stable islands in the 9B reflection (C33, the registered verdict only)**, as a pilot result, once the power check is done.

Not for the presentation as headlines: the familiarity split (C32), "readable but not writable" as worded, "about five archetypes", "mouth not soul", "built across layers".

## Cheapest deciding experiments, ranked by cost

| # | Experiment | Cost | Decides |
|---|---|---|---|
| 1 | Re-judge existing S3 and sweep identity answers with a three-level rubric (assistant / same kind / named target) | Free by keyword (counts above); cents with the judge | C1, C4 |
| 2 | Nulls on data and weights already in hand: the pole sweep on text embeddings, a covariance-matched Gaussian and W6's template-preserving shuffle; the census rule on the un-centred map; the census with neutral word groups; a random-direction null for the abliteration read | Free to about $0.02 CPU | C5, C6, C7 |
| 3 | One 27B load: from-below 0–31 and 0–42 and an interleaved cell; name-position swaps under D4a, D4b and D4c; a third-person mention donor for the from-32 and D4c cells; three non-persona system instructions | About $0.3 to $0.5, mostly the model load | C2, C3, C8 |

## Limits of this review

- The 27B reply texts are not on this machine, so the copying reading of D4c rests on the first-token and assistant columns, not on the answers.
- My counts in sections A and B use a regular expression on the first name after "I am"; a judge pass should confirm them.
- Token counts use the Qwen 3.5 tokenizer, not the 3.8 tokenizer.
- I checked code only where a claim depended on it (the census word groups, the pole scripts' lack of a null, the X0 cell definitions). I did not audit the analysis code for correctness.
