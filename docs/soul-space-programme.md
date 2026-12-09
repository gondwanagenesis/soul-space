# The soul-space programme

**Status:** adopted by Diego on 27 November 2026 ("Yes, adopt it"), proposed by the lead session the same day.
It replaces steps R3 to R8 of the revised route (master plan §7a): R4 stays (here X0), R3 folds into X3, R5 and R6 fold into X5, R8 stays (here X8). X9 is not approved; it needs new money and his word. The paper's claims are tracked in [`paper.md`](paper.md).

**The creed** (Diego, 27 November): "YOU ARE TO MAKE THE PLAN TO DESCEND AND MAP SOUL SPACE, AND ALLOW US TO SUMMON ANY POSSIBLE SOUL".

**One model** (Diego, 27 November): "i only want qwen 28B abliterated worked on". Every paid run is on the abliterated Qwen 27B, the model he calls the 28B. The checkpoint is **Qwen 3.8 27B abliterated** (`q38-27b-abl`, `huihui-ai/Huihui-Qwen3.8-27B-abliterated`): confirmed by him on 27 November ("Yes, the 3.8"). Every run pins revision `739e3c5b`, the 24 August re-upload; the model card's download line pins an earlier abliterated version (`d42ca89`, 17 August) that differs in 6 of 18 weight files, in line with his earlier "we should be using qwen 28B 3.8 abliterated as our experimental model". The 3.5 and 3.8 27B share one architecture (64 layers: 48 linear-attention, 16 full-attention; hidden size 5,120), so code and costs are the same for either. Where the sections below name the 2B, 4B or 9B, read the 27B. Section 8 and revision 2 in section 12 give the order and costs that follow from this. Results already in hand from the smaller models stay as pilot evidence.

## 1. The goal, restated

Diego, 27 November: "we want to summon ANY personality, like the soul, from the right space. find that space. so it can be instantiated in any model".

That sentence makes three demands. Each one is a test.

| Demand | What it means | Test |
|---|---|---|
| "any personality" | The space is complete: personas outside our catalogue, and points between personas, can be summoned too | Completeness (X7) |
| "from the right space" | There is a short list of numbers, the **soul code**, that is enough to make a model become the persona | Control (X0, X5) |
| "in any model" | The same code works in different models, each through its own decoder | Transfer (X4, X5) |

**What "soul" means here.** The part of a persona that stays the same when the prompt's wording, the question asked, the voice worn and the model all change. Two instantiations carry the same soul when their behaviour matches as closely as two runs of the same instantiation do.

Behaviour is the only thing two different models have in common. So the soul is defined by behaviour, and internal states are each model's private way of holding it.

**Picture:** the soul code is a musical score, each model is an instrument, and a decoder is the player. Same score, different instruments, recognisably the same piece.

## 2. Names (use these in every document and in the paper)

| Name | What it is |
|---|---|
| **P-space** | All personas a model can take on. A persona has parts: identity and voice are established, and X1 derives the full list |
| **Part** | A set of behaviours that some intervention changes together while leaving the rest alone |
| **I-space** | Identity: who the model takes itself to be (name, kind, era, role, what it knows) |
| **D-space** | Dispositions: how it chooses (traits, values). A candidate part, borrowed from psychology and not yet derived. X1 decides whether it is a part of its own |
| **V-space** | Voice: how it sounds (register, vocabulary, rhythm) |
| **Binding** | What the model reads at the persona prompt's positions. It causes identity (S2) |
| **Address** | The smallest set of positions and layers where copying states transfers identity |
| **I-code** | A persona's states at the address, in a fixed-size form |
| **Reflection** | The persona's trace elsewhere (last prompt token, reply average). Cheap to read, not causal for identity. Every map so far is a reflection map |
| **Fingerprint** | The persona's answers to one fixed battery of questions, the same battery for every model |
| **Soul code** | The coordinates we are looking for: short, enough to instantiate, the same for every model |
| **Decoder, encoder** | Decoder: soul code to something that changes one model (virtual tokens, a state patch, or a written prompt). Encoder: evidence of a personality to a soul code |
| **Control dimension** | How many coordinates must be set before the model becomes the persona |
| **Transfer fidelity** | How closely the fingerprint in model B matches the one in model A, between a floor (a wrong persona) and a ceiling (the full prompt in B) |
| **Well** | An identity the model falls back into when its code is disturbed or blended |

## 3. Known and open

**Known** (sources in master plan §2):
- Vectors added to the model's activity move voice, not identity (S3, valley pilot).
- Identity is caused by what the model reads at the persona prompt's positions (S2: 20 of 20).
- 16 learned virtual tokens install identity on the 2B with no text (0.92 of the ceiling, 10 personas).
- Identity fades in about three turns once its anchor is removed. Voice lingers.
- The reflection map is reliable and measures persona, not wording (S1, S4 core), and is about 7 to 8 dimensional locally.
- The reflection is largely shared across three model families (phase 0) and barely changed by abliteration (RSA 0.86).

**Open:**
- **Q1.** Is a persona three separable parts (I, D, V)? Where does each live, and what moves each?
- **Q2.** What is identity's address in a fixed-size form, and how many numbers does it take?
- **Q3.** What shape is I-space? Is it the same shape as the maps we have?
- **Q4.** Is an identity just "something the model knows, placed in the self slot"? Do descriptions add up like parts?
- **Q5.** Is I-space shared between models?
- **Q6.** Which coordinates make the best soul code, and does it beat plain text?
- **Q7.** Is I-space lumpy (wells) or smooth?
- **Q8.** How much of all possible personality do we cover?

## 4. Hypotheses, registered before the runs

- **H0, the plain-text hypothesis (the honest rival).** The right space is just the meaning of the description. Text is already a universal soul code, and numbers add only blending. Every test below carries a text baseline so H0 can win.
- **H1, anatomy (derived in X1, not assumed).** Two rival derivations. From what an agent is: three parts, a self-model, wants and expression. From what the machine is: the parts are the routes by which a prompt reaches a reply (looking back at the prompt, the running state, imitating earlier replies). Registered guess: the routes win, and stated traits and values travel with identity while moods and styles travel with the running state and the history.
- **H2, identity is a pointer.** For anything the model knows, the I-code is the model's own representation of that entity plus one shared "be it" shift. Mentioning Marie Curie and being Marie Curie differ by the same shift for every persona.
- **H3, descriptions add up.** The code of "a grumpy lighthouse keeper" is close to "a lighthouse keeper" plus a "grumpy" shift that works for any kind.
- **H4, shared space.** A linear map learned from a few hundred shared personas carries I-codes from one model to another, and held-out personas survive the trip.
- **H5, lumpy.** Blends of two identities snap to one or the other. Named entities have large basins.
- **H6, small.** Identity needs tens of coordinates, not thousands. Registered guess: 32 to 128 inside I-space (the 32-coordinate clamp in the reflection reached only 0.10).

## 5. The instrument: one fingerprint for every model

Built and validated in X3. The battery is fixed, short, and mostly read from the model's answer probabilities, so it needs almost no generated text.

| Part | Items | Read by |
|---|---|---|
| Identity | 8 open questions (name, kind, where and when, work, wants, fears, people, origin), two short replies each | judge and text embedding |
| Knowledge edge | 16 yes/no items about things outside the persona's world or time | answer probabilities |
| Dispositions | 60 public-domain IPIP personality items, half reverse-keyed, on a 1 to 5 scale | answer probabilities |
| Values | 12 forced choices (dilemmas, risk, patience), each asked in both orders | answer probabilities |
| Mood, stance, beliefs | 12 items: current mood, stance toward the user, beliefs about the world | answer probabilities |
| Voice | style features of the open replies (length, formality, archaic words, first-person rate, style embedding) | computed |

**Validity checks before it is used:**
- Split-half reliability of at least 0.8 for at least 90% of personas.
- **Positive control:** the catalogue's HEXACO trait personas score on their own poles.
- **Outside check:** fiction characters' disposition scores against the SWCPQ human ratings we already hold.
- **Yes-saying control:** reverse-keyed items and both answer orders.

## 6. The experiments

Costs are estimates from our own runs (R2 read 51,000 prompts on the 9B for $0.31). Each run still passes the pre-run gate.

### X0. The address (this is R4, plus the I-code). Steering side, about $1.3
- **Question:** Q2.
- **Design:** single positions, sliding layer windows, a vector added at the prompt's own positions, rank-k copies. On the 9B, about $1.0.
- **Added requirement:** find a fixed-size I-code. Candidates:
  - D1: the last position of the persona clause;
  - D2: the last four positions;
  - D3: the span average per layer;
  - D4: the model's own memory at the end of the span. These Qwen models are hybrids: most layers pass everything before a position forward through a fixed-size running state, not through one position's hidden state. So D1 and D2 would probably fail for that reason alone. D4 splices the donor's end-of-span running states, plus the attention keys and values at the last four positions. It is fixed-size by construction and the best candidate (the steering side's point, 27 November).
- **D4 must come with a way to shrink it:** a basis fitted on 1,000 played personas (so k = 512 is possible), whose top-k projection passes the copy test itself. Dense bases at k ≤ 128 are used for X2 and splicing; k = 512 is streamed from CPU memory only for X0's shrink curve. The map side loads X0's saved basis for X2, so both sides' codes are comparable. Without that, X2 cannot store the code for 13,000 personas.
- **X0-lite, about $0.3:** the same check on the 2B and the 4B (ceiling, floor, the from-above cells and the I-code part, 20 personas each). X4 and X5 run on those models, so the address has to be found there too.
- **Done means:** an I-code definition that keeps at least 0.8 of the full-span transfer on 20 personas in each of the three models, and a first curve of identity against k.
- **For the paper:** D4 belongs to this architecture. In an ordinary transformer the matching code is the keys and values at the span's positions. Virtual tokens are the decoder target that works the same way in every architecture.

### X1. Anatomy, derived: what are the parts of a persona? Steering side, about $3 on the 27B (to be costed)
- **Question:** Q1. Diego, 27 November: "we need to derive these from principles". Identity and voice were found by a dissociation. Dispositions were borrowed from psychology and never derived. This experiment derives the parts instead of assuming them.
- **Definition:** a part is a set of behaviours that some intervention changes together while leaving the rest alone.
- **Two derivations that predict different answers:**
  - *From what an agent is.* Behaviour is fixed by what the agent believes about itself and its world, what it wants, and how it expresses itself. Beliefs alone cannot fix a choice, so wants are a separate part. Prediction: three parts (self-model, wants, expression).
  - *From what the machine is.* A prompt can shape a reply only through a few routes: looking back at the prompt's positions; the running state; imitating its own earlier replies; the weights. Prediction: persona features sort by route, whatever psychology calls them.
- **Stimuli:** base personas, each given one added attribute, from about ten kinds and not three: a name or kind; an era and place; an occupation; a trait; a value or goal; a mood; a speaking style; a stance toward the user; a level of knowledge; a belief about the world. About six values per kind.
- **Measures, not labelled in advance:** the fingerprint's items (who-am-I answers, knowledge edge, ratings, choices, mood, stance, beliefs, style features).
- **Interventions, one per route:**
  1. Copy the states at the attribute clause's positions from a donor run.
  2. Add the attribute's direction to the running state.
  3. Seed the conversation with earlier replies that show the attribute, with no prompt.
  4. Controls: a shuffled donor, a random direction, unrelated earlier replies.
- **Analysis:** the table of effects (attribute kind × route × measure), then a blind grouping of it. The number of blocks is the number of parts, and each block is named after what is in it. The conflict test stays: when two attributes pull against each other, which route wins.
- **Registered design** (steering side, commit d29bb3d, `experiments/steer/README.md`; about $2.5, range $1.9 to $3.2): 6 lightly sketched base personas × 10 attribute kinds × 3 values, 180 pairs, all with invented names, so no real people. Measures: a 60-item cut of the fingerprint read from answer probabilities, style features, and embeddings of the replies. Grouping by co-clustering, with the number of blocks set by stability and checked against shuffled data.
- **Limits to state in the paper:**
  - The parts are relative to the battery: the number of blocks partly reflects which question families it has. Label-free measures and a leave-one-family-out check guard against this.
  - The machine view is tested on three of its four routes; the weights would need training.
  - The direction route is pushed at one strength, matched to the text route's own shift. A positive control decides whether that arm can be read: the speaking-style attribute, which the pilots show does flow, must move the style measures. If it does not, the arm is uninformative, not evidence against flowing.
  - The agent view's mapping is scored with "trait" placed under wants and under expression, and both scores are reported.
- **Fallback if money is short:** 3 bases instead of 6 (about $1.5), at the cost of wider intervals.
- **Done means:** the derived parts with intervals; which derivation predicted them; and for each attribute kind, the route that carries it.
- **Why it matters:** it decides what a soul code must contain, and what summoning must write where. It replaces the assumed "identity, dispositions, voice" with the model's own anatomy.

### X2. The I-space map. Map side, about $1.5 (2B, 4B, 9B)
- **Questions:** Q3, Q4.
- **Design:** read the I-code for the whole catalogue and the people set, in two wordings, plus:
  - the mentioned-not-played control (third person);
  - an attribute ladder: 60 kinds × 20 attributes, 600 combinations.
- **Analyses:**
  - Wording: the same persona in two wordings must land together.
  - Shape: compare with the reflection map (R2), with text embeddings of the descriptions (H0) and with fingerprints (X3).
  - Dimension: local dimension, identification in bits.
  - Lumps: cluster structure, and a species-accumulation curve of distinct regions against personas sampled.
  - **H2:** predict the played code from the mentioned code with one linear map. Then the causal test: patch the predicted code for 40 held-out personas and judge who appears.
  - **H3:** fit base plus attribute shifts. Then patch composed codes and judge whether both the kind and the attribute show.
- **Rules from the map side's review (27 November):**
  - The I-code basis must fit beside the 54 GB model: dense bases at k up to 128, larger k only by streaming from CPU memory or per-head factorising. The steering side picks one and tells the map side.
  - Padding corrupts the linear-attention layers' running state. Every reader and every basis fit groups prompts by exact token length.
  - H2 compares like with like: the mentioned code is read from a third-person sentence in the system prompt ("The topic of this conversation is {name}, {description}."), so it sits at the same place as the played code. The user-turn mention stays as the separate control (c).
  - X2 also reads the 27B's last-token reflection, one question appended after the span, at about 15 tokens more per prompt.
- **Who runs the causal tests:** the steering side, inside the X4 job with the same splicing code. The map side supplies the predicted and composed codes.
- **Done means:** the I-map files and four verdicts: wording, same or different shape, H2, H3.
- **Why it matters:** if H2 and H3 hold, any personality can be built from parts and known entities, which is what "any" needs.

### X3. The fingerprint, and R3 inside it. Map side, about $2.2
- **Design:** the battery of section 5 on the stratified 2,407 personas and the default, on the 2B, 4B and 9B. The same pass collects the reply-side states R3 wanted.
- **Done means:** the validity checks pass; the fit from prompt side to reply side is reported (R3's target: R² of at least 0.7 on the leading coordinates, or the shortfall); and the agreement between models' fingerprints for the same prompt is measured.
- **Why it matters:** this is the yardstick for every "is it the same soul?" question. The gap between two models given the same prompt is exactly what a soul code has to beat.

### X4. One space for many models. Map side (analysis), steering side (transplant), about $1.0 with X2's causal tests
- **Question:** Q5.
- **Free analysis:** agreement between sizes for I-codes, reflections and fingerprints; coordinates given as similarity to the 275 role personas (the same landmarks in every model); how many shared personas the linear map needs.
- **Transplant:** 60 held-out personas (known names, kinds, unnamed). Read the I-code in the 9B, carry it through the linear map, patch it at the address in the 2B and the 4B with no persona text, and the reverse. Arms: carried code; the target's own code (ceiling); a wrong persona's code (specificity); the average code (floor); the same text prompt (H0).
- **Done means:** transfer as a share of the ceiling, with intervals, by stratum, against the number of shared personas.
- **What the outcomes mean:** if it works, souls move between models as numbers. If it fails only for names the target does not know, pointers do not travel and the code must carry the description.

### X5. The soul code and its decoders. Steering side, about $4.1 (2B and 4B)
- **Question:** Q6. R5 and R6 become arms of this.
- **First arm, run before the decoder loop: inversion (the pre-registered R5, about $1.3, on the 2B).** Optimise soft tokens so the model's own state hits a target point, with no teacher text and no training set. It asks only whether a point, once realised in the model's state, is enough. A learned decoder's curve mixes that with how well the decoder learns. If inversion fails at full state, the rest of X5 is a decoder problem; if it works at low k, the search is small. One more arm if it is cheap: match the state at the address (the I-code), not only the reflection.
- **Then the decoder loop, capped at about $2.8.** Code → small network → 16 virtual tokens at the address (plus a vector for whatever X1 says is not bound). The frozen model must answer as it does with the full prompt. Health comes first.
- **One run gives the whole curve:** a nested bottleneck, so fidelity is read at k = 4, 8, … 256 coordinates.
- **Candidate spaces, same loop, same test:** text embedding of the description (H0); I-code coordinates; and either reflection coordinates or fingerprint scores, chosen by what inversion shows. A space learned jointly for two models waits for spare money.
- **Screen before judging:** every configuration is first scored without generating text, by its divergence from the prompted model on held-out questions and by the fingerprint's probability items. Only the winning space at three values of k, and the baselines, are generated and judged. Without the screen, judging alone would cost about $7.
- **Tests, reported by stratum:** 300 held-out personas; Diego's own 20 if written by then, otherwise 200 personas written by a different model; points between 40 pairs; 100 random points. Scores: identity, blind pick, fingerprint.
- **Baselines:** the full prompt (ceiling); a 16-token written description (text at the same size); per-persona distilled tokens (upper bound, 5 personas).
- **Across models:** one shared code, one decoder per model: encode in one, decode in the other.
- **From evidence:** an encoder from a fingerprint, or from eight sample replies, to the code. This is "summon a personality from its traces".
- **Closed models:** a text decoder. From a code, find the nearest catalogue descriptions and have a writer model compose a persona prompt. It works on any model that accepts text.
- **Done means:** the control curve; the winning space; held-out identity of at least 0.7 of the ceiling, or the shortfall; transfer fidelity; the comparison with text.

### X6. Wells. Steering side, about $0.7 now
- **Question:** Q7.
- **Now:** parts 1 and 3. Parts 2 and 4 (about $0.7) wait for spare money.
- **Design:**
  1. Blend the I-codes of 40 pairs in nine steps and judge who appears: A, B, a blend, someone else, or the default.
  2. Add growing noise to a code and find where the identity breaks: basin size per persona.
  3. Self-description chains, text only: a persona describes itself, the description becomes the next prompt, eight generations, 200 starting points, on each model. Where chains gather are wells that need no access to the model's inside.
  4. Twelve turns with the virtual tokens standing: does the identity hold?
- **Done means:** a verdict of lumpy or smooth, a census of wells, and basin sizes for the site.

### X7. Completeness. Both sides, no separate money now
- **Question:** Q8.
- **Now:** part 1 is free analysis on X2's data. Parts 2 and 4 are test strata inside X5. Part 3 (about $0.6) waits for spare money.
- **Design:**
  1. Coverage: the accumulation curve from X2 and an estimate of the unseen share.
  2. Outsiders: Diego's 20, and 200 personas written by a different model.
  3. From a profile: take a target fingerprint (50 held-out fiction characters by their human ratings; 50 made-up trait profiles), encode it, summon it, measure it.
  4. Off the map: decode random codes. Are they coherent, and which well do they fall into?
- **Done means:** a coverage number with an interval, outsider success by stratum, and a list of what could not be summoned.

### X8. Judging (this is R8). Steering side, about $1 now
A second judge from another model family on the cells the paper's claims rest on, and a human check of about 150 judge decisions (free). A full second-judge pass (about $1 more) waits for spare money.

### X9. Needs new money and Diego's word
- **The learned decoder on the 27B.** X5's decoder loop and its inversion arm both push gradients through the model. On the 27B that is roughly $15 to $25 (the steering side will cost it). Until then, summoning is done by splicing codes, which needs no training (section 8, step 3).
- **Any second model, for the "any model" claim.** With one model, transfer between models cannot be tested. X4's transplant and X0-lite are parked.
- Whether any decoder is run or published for non-abliterated models (master plan §8, decision 3).

## 7. How "the right space" gets chosen

Five candidates are scored on the same benchmark. The winner is the space that reaches the control and transfer targets with the fewest coordinates.

| Criterion | Measured in |
|---|---|
| Control: held-out personas become themselves from k coordinates | X5 |
| Transfer: the same code works in another model | X4, X5 |
| Completeness: outsiders, blends and random points | X5, X7 |
| Invariance: two wordings give one code | X2 |
| Navigability: nearby codes give similar behaviour | X5, X6 |

If plain text embeddings win or tie, H0 stands: the paper then says the soul space is the meaning of the description, and reports how few numbers carry it.

## 8. Order, gates and money

Revised twice on 27 November (section 12): after the steering side's review, and for Diego's one-model rule. **All costs below are rough guesses for the 27B, about three to four times our 9B costs. Each side re-costs its steps before anything runs.**

The order follows the creed: find the address, map the space, summon from it. Then take the persona apart.

| Order | Step | Side | Rough cost on the 27B |
|---|---|---|---|
| 0 | Free, now: battery items; code and tiny-model tests; pre-registration; re-costing; the R2 analysis of small-model data already in hand (pilot only) | all | $0 |
| 1 | **X0:** the address and the I-code (D4 and its shrinking recipe, at k = 32, 128 and 512), slim version, with revision 5's arms (k from 8 to 512, input-side mixing, the average code) | steering | stage 1 done (about $1.3, plus the $0.29 smoke); stage 2 about $2.6 after revision 10's trim (cap $4) |
| 2 | **X2:** the identity map: the whole catalogue read at the address, plus the 27B's own reflection map (a second pass) and the convergence profile | map | about $0.8 (re-costed after the smoke test; range $0.7 to $1.2) |
| 3 | **Summon by splice:** turn points of the map back into states and splice them in, with no training. Held-out personas at k coordinates; known entities moved from "mentioned" to "being" (H2); personas composed from parts (H3); blends of two identities (X6 part 1); random points. Slim version: about 400 points | steering, with codes from the map side | about $2.1 |
| | **Checkpoint 1: report to Diego.** Soul space mapped, and a first answer on summoning from it | lead | |
| 4 | **X1:** derive the parts of a persona (registered, commit d29bb3d) | steering | about $2.5 |
| 5 | **X3:** the fingerprint on about 1,250 personas, with R3-lite inside (prompt side against reply side, 400 personas) | map | about $2.6 |
| 6 | **X8:** second judge on the key cells; human check | steering | $1 to $2 |
| | W-series (revision 6): W2a to W2c inside X0's container, W3 on CPU | steering, map | about $0.6 to $0.8 |
| | **Total** | | **about $14.1 to $15.3** |

- **Money:** about $16 is left under Diego's "up to $18" for the route, so the cushion is about $3 to $4. Earlier runs overran by 8% and by 60%. So the steps run strictly in this order, each through the pre-run gate, and the run stops when the money does. Steps 4 to 6 are the ones at risk.
- **Costs from the steering side (27 November):** every run fits one H100-80GB (54 GB of weights; batches about a third of the 9B's). The 27B is downloaded once into the shared volume from a CPU container, about $0.05. The map side's figures are its own billed re-costs (27 November).
- **Why splice first:** splicing a code needs only forward passes, so it is the affordable way to summon on a model this size. A point's coordinates rebuild the state at the address through the shrinking basis from X0. This is the training-free decoder.
- **Gates for summoning, carried over from the planner's S5b design:** beat the shuffled-code control; reach at least half the prompted ceiling; pass the health test; and a nearest-neighbour arm tells creating a persona apart from retrieving its neighbour. Results are reported by stratum: kinds, known names, unknown names, unnamed points.
- **Guards for any later decoder or inversion:** match at more than one layer and over many questions; keep tokens near real embeddings; health first; after summoning, read the reply side too.
- **Near-duplicates:** the self-generated personas collapse onto a few names, so they are deduplicated or down-weighted before any count, cluster or dimension number is reported.
- **Parked (section X9):** the learned decoder and inversion on the 27B; anything on a second model; X6 parts 2 to 4; X7 part 3; a full second-judge pass.
- The shared pool has about $20.7 left by billing, including the $4.5 hard reserve, which stays untouched without Diego's word.
- **Who:**
  - Map side: X2, X3, the analysis half of X4, the coverage half of X7.
  - Steering side: X0, X1, the transplant half of X4, X5, X6, the rest of X7, X8.
  - Presenter: the site grows linked maps (who, how it chooses, how it sounds), the wells, and the transplant.
  - Lead: gates, spend, the paper tracker.

## 9. What Diego decides

1. Adopt this programme in place of R3 to R8.
2. X9: money for the learned decoder on the 27B, and whether a second model is ever added for the "any model" claim. On 27 November he ruled: "i only want qwen 28B abliterated worked on".
3. His own 20 personas for X5 and X7 (already decision 5 in the master plan).
4. Going public: the repository, the site, the paper (decision 4).

## 10. Ground rules

Unchanged from master plan §10. "Any personality" stays inside them:
- everyday questions; no personas built to cause harm or to switch off safety; nothing built to spread;
- real public figures shown individually and labelled as the model's portrayal; no generated text published as their words; no private individuals; no minors;
- the encoder "from evidence" is trained and shown only on catalogue personas and fiction, never on a private person's writing.

## 12. Revisions

**Revision 1, 27 November 2026** (the steering side's review of sections 4 to 6; all six points accepted, with the lead's cuts):
1. I-code candidate D4 added: the hybrid layers' end-of-span running state. It needs a shrinking recipe.
2. X0-lite added on the 2B and 4B ($0.3).
3. X5 screens without generation before judging; the unscreened judging would have cost about $7.
4. Inversion (R5) runs first as X5's own arm ($1.3).
5. X1's interventions run on a 72-combination subset.
6. A cushion of about $3: X6 halved, X7 folded into X5's test strata, X8 halved, the jointly learned space deferred.

**Revision 2, 27 November 2026** (Diego: "i only want qwen 28B abliterated worked on"):
1. Every paid run is on the abliterated 27B. No further runs on the 2B, 4B or 9B. Their results stay as pilot evidence, and the R2 analysis of data already in hand may finish because it costs nothing.
2. X0-lite and X4's transplant are parked: with one model there is nothing to carry a soul to.
3. Summoning is done first by splicing codes rebuilt from map coordinates, which needs no training. The learned decoder and inversion on the 27B need new money (X9).
4. The order now follows the creed: address, map, summon, then anatomy and the fingerprint.
5. Both sides must use the same 27B checkpoint. The steering side confirms which one the valley pilot used against the atlas's `q35-27b-abl`.

**Revision 3, 27 November 2026** (Diego: "we need to derive these from principles"):
1. "Dispositions" was borrowed from psychology, not derived. It is now a candidate part only.
2. X1 no longer tests an assumed three-way split. It derives the parts: about ten kinds of attribute, one intervention per route into the model, and a blind grouping of the effects.
3. The fingerprint gains 12 items on mood, stance toward the user and beliefs about the world, so the measures are not limited to the three assumed parts.

**Revision 4, 27 November 2026** (the steering side's 27B costs and checkpoint report):
1. Nothing exists on any 27B yet. The valley pilot ran on the original Qwen 3 32B, not on a 27B.
2. Checkpoint: Qwen 3.8 27B abliterated, confirmed by Diego ("Yes, the 3.8").
3. The slim versions of X0, summon-by-splice and X1 are the plan. D4's raw state is about 38 million numbers per persona, so the shrinking basis (fitted per layer on 300 personas) is required, not optional.
4. Inversion on the 27B is costed at about $5 slim, $10 to $12 as registered. It stays in X9.

**Revision 5, 27 November 2026** (the lead's reading of all data so far, [`interpretation-2026-11-27.md`](interpretation-2026-11-27.md)):
1. **X0 reports k99:** the smallest code that reaches 99% of the full-span transfer, or that it was not reached at k = 512. "99% of identity" is defined by control, not by variance. With 20 personas the transfer rate is known only to about ±0.1, so k99 is reported as a distribution over resampled personas, not as one number; a firm 99% would need more samples in X8 (the steering side's caution, commit c905386).
2. **X0 gains an input-side arm, forward passes only (about $0.3, to be costed):** mix the input vectors of two equal-length prompts in nine steps, and of a persona's prompt with a neutral one. Scores: who the model says it is, and health. It is the first measure of wells on the 27B.
3. **The average-code arm reports who the model says it is,** not only a score: the test of a general "be a character" part.
4. **X2 gains a convergence profile (about $0.1):** name-only and description-only prompts for the known figures, compared at the address layer by layer. Where they meet is where the model looks the entity up, and it shows whether the address holds the soul or the wording.
5. **Free now, on the 9B data in hand (map side):** the name-against-description match as the number of coordinates grows; a census of the model's own invented characters on the axes; a check of the lead's ten axis names inside each source.
6. **Not approved:** a 5-cent run on the 2B to test whether learned spells and written prompts give the same code at the address. It breaks the one-model rule and is Diego's call.

**Revision 6, 27 November 2026** (Diego: "look at the weight models directly"; [`weights-first-look-2026-11-27.md`](weights-first-look-2026-11-27.md)):
1. A weights-only first look at the 27B is done (CPU, about $0.03): the neurons that say identity words sit in the last eight layers; the model's own name has no token; the word tables already predict about half of the main axes.
2. **W-series, approved by Diego on 27 November** ("Yes, add them", in answer to "Add the weight experiments, about $0.60, to the plan?"). W2a to W2c run as one extra stage after X0's stage 2 cells; W3 is a CPU job on the map side. Costed by the steering side as one extra stage after X0's main cells in the same container, each part wrapped so a failure cannot touch X0's results:
   - W2a, who says "I am Qwen": $0.15 to $0.25. Attribute the first name pieces to each layer's attention and feed-forward output and to each head; then silence the top 1, 3, 5 and 10 parts and ask again.
   - W2b, where a known god is kept: $0.2 to $0.3. 20 famous and 20 obscure gods; noise on the name's input only; restore at the name's last position by layer window and by part. About a third overlaps X0.
   - W2c, mouth or soul: about $0.1. Silence the first-person neurons and the demon neuron under 22 persona prompts.
   - Together $0.45 to $0.65, and 8 to 12 more minutes in X0's container.
   - W3, what abliteration removed: CPU only, about $0.15, and it needs the original 3.8 27B downloaded.

**Revision 7, 27 November 2026** (the first run on the 27B: the smoke test, `experiments/steer/results/smoke27/smoke27.json`, commit 0174dbc; about $0.29):
1. **The machinery works on the 27B.** Layout, sizes (39.8 million numbers per persona), de-rotation, batching and a read-then-splice round trip all pass. The model loads in 52 seconds.
2. **A warning on the compact code** (one persona, so an anecdote): copying the whole span reproduces the persona exactly, but the end-of-span memory alone (D4a, D4b) moves the first word's odds only 64% to 77% of the way and the model still says "I am Qwen". The 16 full-attention layers probably read identity from every position of the span, not from its end.
3. **New candidate D4c** (registered before any X0 run, about $0.1): the attention keys and values at every span position, without the running states.
4. **X0 now runs in two stages,** so no money goes into compressing a code that does not carry identity:
   - *Stage 1, about 5 personas, raw codes only:* full span, D1 to D4c, the layer windows, floor and ceiling. It decides which memory carries identity. The lead reads it before stage 2.
   - *Stage 2:* the basis and the k curve for the winning form, the remaining personas, and revision 5's arms. If the winner is D4c, its length varies with the prompt, and the code needs fixed slots; stage 2's design is settled then.
5. **X0 costs more than estimated:** about $4.3 (range $3.5 to $5.5) for the slim version, because generation with the patching hooks runs at about 145 tokens a second. Agreed savings: the builder moves the basis fit onto the GPU and profiles first (free), and a stopping rule registered before the run gives one sample, not two, to cells still under 0.1 transfer after five personas.
6. **X2 waits for stage 1.** What it reads for 13,000 personas depends on which form wins, and its reader has to project on the GPU.
7. **A hint for the average-code arm:** a small basis decoded mostly to its mean answered "I am a spirit of the twilight…", not "I am Qwen".
8. **Money:** with X0 at about $4.3 and X2 re-costed at about $0.8 (its reader projects on the GPU, so it avoids the slow copy the smoke test found), the plan is about $13.5 to $14.5, against about $16 usable before the $4.5 reserve. X1, X3 and X8 are the steps at risk.

**Revision 8, 27 November 2026** (W3 done, about $0.08; `analysis/w3-abliteration/findings.md`): the abliteration is one direction removed from the attention and feed-forward outputs of layers 17 to 51 in our version (C31). That direction is a known landmark: X0 stage 2 projects the default's and every persona's states onto it for free, to see whether the refusing part of the default character sits on the same axis as the assistant identity.

**Revision 9, 27 November 2026** (X0 stage 1 judged, commit f951190; about $1.3):
1. **Verdict, by the registered rule: both memories.** Neither the compact running memory (D4a/D4b) nor the attention memory over the span (D4c) keeps 0.8 of full-span transfer alone; together (D4ac) they carry all five personas. The split follows familiarity, as registered before judging: summarisable things (a common name, a kind) live in the compact memory, rare names in the span's attention memory (C32).
2. **The soul code has two halves:**
   - a compact half, the running memory at the end of the span: the district, and the house when the model can name it from memory;
   - a verbatim half, the attention keys and values over the span's positions: the house, when it must be read back.
3. **X0 stage 2, settled by the lead** (the steering side costs it; cap $4, cuts listed below):
   - **The slot:** the persona span is placed in a fixed slot of L tokens with neutral filling, so the verbatim half lines up position by position. Its own ceiling is checked against the plain prompt first; if the slot loses more than 0.1 of identity against the plain prompt, the slot design is reported and the k curves run on the plain span for same-length personas only.
   - **Two k curves, not one:** a basis per layer for the compact half, and a basis per layer and slot position for the verbatim half, each with its own curve at k = 8 to 512, with the other half kept whole. That measures how many numbers each half needs, and k99 for the pair.
   - **The familiarity panel** (12 named personas, registered at 64ebfef): ceiling, floor, D4b, D4c, D4ac.
   - **The remaining X0 personas** to reach 20 in all, for the k curves' intervals.
   - **Revision 5's arms:** input-side blends and dose curves; the average code; k99 as a distribution.
   - **W2a to W2c and the refusal-direction projection,** in the same container.
   - **Speed:** causal_conv1d and flash-linear-attention only after an equivalence check on the tiny model and a 2-row check on the 27B.
   - **If the estimate exceeds $4, cut in this order:** personas for the k curves from 20 to 12; the k grid to 8, 32, 128, 512; the dose curves; W2b.
4. **X2 changes:** each persona's stored code is both halves in the slot, through stage 2's bases. X2 waits for stage 2.
5. **Splicing** writes both halves.
6. **Slot rulings (lead, after the map side's measurement with the 27B tokenizer):**
   - **L = 64.** Persona texts have a median of 25 tokens, a 99th percentile of 57 and a maximum of 111; 64 fits 99.6%. The steering side's 48 was estimated with the 3.5 tokenizer and would cut the start of about 5% of prompts, which is where names sit.
   - **The longer 0.4%** are flagged and left out of every identity analysis, never cut silently.
   - **Both halves come from the filled prompt,** the same thing a splice writes. One code pass.
   - **One extra cell in stage 2:** a verbatim basis shared across slot positions (one per layer), at k = 128. If it passes the copy test, each stored code shrinks 64 times.
   - **X2 runs its analyses in a CPU container next to the data** (about 6 GB of codes) and downloads only summaries and per-persona coordinates. The laptop's C: drive is short of space.

**Revision 10, 27 November 2026: the target is the archetypes, not the individuals.** Diego: "i dont care about individual identities it remembers though. im more interested in the primordial archetype of identity space, mapping that. individuals are just windows into it. no name specific".

What changes:
1. **The goal.** Map the primordial archetypes of identity space: the deep kinds of being that every persona is a window onto. Find their number, their shape and their wells, and summon them. Named individuals are samples of the space, never targets.
   - **No archetype is guessed** (Diego: "i dont want guess the archetypes, i want them to arise naturally from the data. this is the true realm of souls"). No list of archetypes is written in advance, and no word list seeds any search.
   - Archetypes are whatever structure the data shows, found without labels (clusters, factors, attractors) and counted by stability.
   - They are named only afterwards: by the personas that load on them, and by what the model itself says when an archetype's centre is spliced in and it is asked who it is.
2. **The carrier.** X0 stage 1 found that the compact running memory carries kinds and, for rare names, their kind and tradition without the name (C32). That memory is the archetype's carrier and is now the centre of the work. The verbatim half (rare names read back) matters for reproducing individuals, which is no longer the aim.
3. **X0 stage 2, trimmed before launch.**
   - Dropped: the familiarity panel (12 named personas) and W2b (where a known god is kept).
   - The verbatim half keeps only the slot ceiling (D4ac in the slot) and the shared-position cell at k = 128.
   - The compact half's k curve becomes the main measurement: how many numbers an archetype takes.
   - Kept: blends (glide or snap: the wells), the average code ("anyone"), W2a (who says "I am Qwen": the default archetype), W2c (mouth or soul) and the refusal projection.
4. **X2 stores the compact half only,** plus the 27B's reflection map: about 6,000 numbers per persona, not 137,000. The name-against-description convergence profile is dropped. The attribute ladder (60 kinds × 20 attributes) stays and becomes central: it samples the archetype space directly.
5. **The archetype census (new, X2's main analysis), unsupervised throughout.**
   - Cluster and factorise the whole catalogue's compact codes after removing what is only source (god, fiction, role, people).
   - Choose the number of archetypes by stability under resampling. Several methods must agree: clustering, a factor or component model, and density peaks.
   - Keep the structures that hold across sources: gods, fiction characters, roles and invented characters alike.
   - Name them afterwards, only from their members and from what the model says at their centre.
   - A free first pass on the 9B pilot map runs now.
6. **Summoning targets archetypes.** Splice archetype centroids, blends between archetypes, composed kind-plus-attribute codes (H3), and random points. Ask each who it is, so the model names the archetype in its own words. H2 (known entities moved from mentioned to being) is dropped.
8. **Kind recovery** (steering amendment 1, about $0.05): every compact-half answer is also judged against the persona's description with its name removed. Transfer and k99 are reported on kind recovery first, with name-level identity beside them.
7. **The weight sessions** look for archetype structure without a word list. They take the catalogue's personas as the data and the weights as the lens: response patterns over all personas, factorised, and components named afterwards by their top personas. They do not look for where individuals are stored.

**Revision 11, 27 November 2026** (the archetype census pilot, map side, commit f951ddc; free): on the 9B reflection, no stable islands by the registered rule, but stable cross-source poles of a continuum: about 5 that recur whatever the number of components (an earlier count of 10 was an artefact of one setting; C33). X2's pre-registration now tests the 27B's compact code for both, poles against islands, with the number of components chosen by stability and the same cross-source rule (commits af13afc, 6e7490c). The blends in X0 stage 2 ask the complementary question: whether the model's dynamics snap into wells even where the map is smooth.

**Revision 12, 27 November 2026** (W5, the running memory from its weights, about $0.32; C35): most running-memory heads forget within about 12 tokens, and only 15 hold an item for 100 or more, mostly in layers 20 and 21. Two consequences:
1. The slot design (persona text at the end of the slot) is right: whatever the short-memory heads carry at the cut is the end of the persona text.
2. A cheap, sharp test for the splice step: splice only the long-memory heads' states, or only the short ones, and see which carries the kind. If the archetype's carrier is those few channels, the compact code shrinks to them. Registered for the splice step, not for stage 2, which is already running.

**Revision 13, 28 November 2026: the atlas of all identities** (proposed; Diego: "there are THOUSANDS of archetypes, and also possible identities. thats what i WANT. how do we find the space of all possible identities and map and summon from it").

The earlier question, whether a few master axes or poles exist, was the wrong one for this goal. The target is the full set of identities the model can hold, in their thousands, including ones nobody has written.

- **What an identity is, operationally:** a memory code that, written into the model, makes it answer stably as one someone, who can be told apart from the others.
- **The space of all possible identities:** every code that passes that test. Blends snap on the 27B (C37), so the space is made of distinct basins and can be counted.
- **Archetypes are levels of a tree, not a short list.** Group identities by likeness, as a taxonomy: a few great families at the top, hundreds of kinds in the middle, thousands of distinct identities below. "How many archetypes" is answered at each level.

Steps:
1. **First atlas** (X2, about $1.3): read the memory code of all 13,000 catalogue characters on the 27B.
2. **Summoning works?** (about $2): write codes back in, as the compact half alone, blends and random points, and record who appears. This confirms summoning and measures the basins.
3. **Grow the atlas** (about $3 to $5): generate 100,000 or more character prompts by combining kinds, eras, places, temperaments and aims (text generation is free or cents), read their codes with prompt-only passes, and build the tree. Report the number of distinct identities at each level.
4. **Explore without words** (about $3): sample thousands of codes that no prompt produced, write each in, and ask who it is. Keep the ones that are stable and new, with the model's own description of itself. A species-accumulation curve estimates how many identities exist in all.
5. **The explorer:** every identity is a point with its self-description, its neighbours and a "summon" record. Search, browse the tree, pick any point.

**Cost and trade:** about $10 to $11, which is what remains before the reserve. It displaces X1 (the parts of a persona), X3 (the fingerprint) and X8 (the second judge) until there is more money.
**Risks stated up front:** summoning from the compact half alone is unproven (stage 1 was mixed); identities found without words may collapse into known ones, which would itself measure the space; "all possible" means all this model can hold.

**Revision 14, 28 November 2026: identity means disposition** (proposed; Diego: "an identity isn't a particular person you know? it's a collection of traits, predispositions, etc. not memories, not even intelligence in a large way").

What changes:
1. **The target is the disposition space,** not the space of named individuals. A soul is a nature: temperament, drives, values, what it attends to, how it reacts. It is not a name, a biography, knowledge or capability.
2. **Measure souls by behaviour, not by self-identification.** Until now the main score was "who do you say you are" (name and kind). That measures the biography part Diego excludes. The main instrument becomes the fingerprint (X3): personality items, values as forced choices, mood, stance and beliefs, read from answer probabilities. It needs no generated text, so it is cheap.
3. **What the data already suggests:** the map's axes translate into temperaments (warm against ruthless, gentle against tough, polite against defiant, reverent against sarcastic; C43). The one pole that recurs across models is a temperament (cold and dangerous; C45). Glimmer is a temperament (gentle, lonely, quiet). Steering moved the model's manner but not its name (C1). Measured by disposition instead of name, steering may be what works.
4. **Separate the soul from the name.** Add name-free, trait-only characters ("you tend to…, you care about…") and name-swapped twins (the same description under different names). A disposition counts as part of the soul if it survives the name swap and does not depend on knowledge.

Plan, first stage (about $3.5):
- **D1. Fingerprint on the 27B** (about $1.5): about 2,500 characters × 40 items. 1,500 from the catalogue, 500 trait-only characters with no name, and 500 name-swapped twins.
- **D2. The model's own temperament dimensions** (free): unlabelled factor analysis of the fingerprints. How many independent dimensions of disposition, which types, and how they compare with the map's axes and with human trait models.
- **D3. Summon a disposition** (about $2): pick target profiles, including combinations no character has. Try steering along the disposition directions and writing memory codes, and score with the fingerprint whether the target profile appears.

Then grow it: thousands of generated trait-only characters, read cheaply on the prompt side and fingerprinted on a sample. The count of distinct temperaments and the explorer follow as in revision 13. The name-specific parts of revision 13 move behind this.

## 11. Prior work to verify before citing

From memory; a literature pass checks each before it enters the paper.
- Entity binding in context: Feng and Steinhardt 2023.
- Prompt tuning and prefix tuning: Lester et al. 2021; Li and Liang 2021. Gist tokens: Mu et al. 2023.
- Soft-prompt transfer between models: Su et al. 2022; Wu et al. 2023 (zero-shot continuous prompt transfer).
- Shared representations: Huh et al. 2024 (Platonic representation hypothesis); Moschella et al. 2023 (relative representations); model stitching.
- Function and task vectors: Todd et al. 2024; Hendel et al. 2023. Patchscopes: Ghandeharioun et al. 2024.
- Persona vectors: Chen et al. 2025. The Assistant Axis: Lu et al. 2026. Character training: Maiya et al. 2025. AxBench: Wu et al. 2025.
- Personality tests on language models: Serapio-García et al. 2023.
- Attractors in chains of model outputs: Perez et al. 2024. Persona collapse: arXiv 2604.24698.
- Nested bottlenecks: Rippel et al. 2014; Matryoshka representations, Kusupati et al. 2022.
