# Review board: the chair's synthesis

28 November 2026. The lead session chairs. The board was three independent reviewers who read only the primary result files, and not the team's interpretation:
- [methods-referee.md](methods-referee.md): rigour;
- [skeptic.md](skeptic.md): alternative explanations;
- [significance.md](significance.md): what is interesting and new.

This synthesis keeps their verdicts. Where they disagree, the more cautious one stands.

## 1. What the board accepts for a first presentation

Each item gives the wording the board would accept and the evidence behind it. "Pilot" means the smaller Qwen 3.5 9B (or 2B); "27B" means the abliterated Qwen 3.8 27B at revision 739e3c5b.

| # | Finding | Accepted wording | Strength |
|---|---|---|---|
| A | **Identity is re-read from the prompt, not carried at its end** | In the 9B pilot, copying the persona run's states at the system-prompt positions transferred self-identification for 20 of 20 personas; copying the last prompt token transferred none, even when the first reply token already matched. A first five-persona check on the 27B shows the same pattern. | Robust (9B); preliminary (27B) |
| B | **Steering vectors move the kind of being, not the name** | Steering vectors and coordinate clamps pull the model off its default identity and toward the target's kind. Under the healthy 32-coordinate clamp, 88% of answers for named personas stop claiming to be the assistant, yet almost none name the target (1 of 114); for unnamed kinds the target is reached 17% of the time. The voice changes clearly (blind pick 38 to 41% against 12% unsteered). | Robust (the skeptic's recount of S3's three labels; pilot) |
| C | **The name falls back to the model's own** | " Qwen" is spelled " Q" + "wen". Under steering, 19 of 31 invented god names begin with "Q" (Qing, Qilin…): the identity question starts the trained "I am Q…" answer, and the steering bends what follows. | Suggestive (a regex count; pilot) |
| D | **Take the text away and the name goes first** | With the prompt removed after turn 3, identity at turn 6 was 12% against 88% with it kept; the voice lingered (57% against 90%). | Robust (pilot) |
| E | **The benchmark is sound** | Prompted personas answer as themselves 99% of the time and are picked blind 92.5% of the time; the default sits at chance; every persona's reply-map position has split-half reliability of at least 0.8. | Robust (pilot) |
| F | **Abliteration is one direction** | On revision 739e3c5b, abliteration removed one 5,120-number direction from the attention and feed-forward output matrices of layers 17 to 51, about 2% of each. Its top words read as ethics and redirection, though that reading has no random-direction null yet. | Robust (27B weights) |
| G | **The model's favourite invention** | With no hints, the 9B began its invented character's name with "Glimmer" in 129 of 400 tries. | Robust (count re-checked by the referee) |
| H | **Single weights show words, not personas** | Weights-only, context-free reads of the 27B show word and template families, no head that turns "you" into "I", and no archetypes beyond what shuffled words also produce. | Robust as a negative (27B weights) |
| I | **The map is mostly the prompt as read** | Two questions reproduce the prompt-side map at 0.997, and the source (god, fiction, role, person) explains 42 to 46% of it. Whether its places predict where replies land, the deciding validity test, has not yet run. | Robust; the validity test is pending |
| J | **No stable archetype islands** | The registered census found no stable clusters on the 9B map. Say "no stable clusters were found", not "the space is a continuum": no power check has been run yet. | Robust as stated (pilot) |

## 2. What the board withdraws or downgrades

| Claim | Board verdict | Why |
|---|---|---|
| "Vectors move voice, not identity" (C1) | Reworded as B | Vectors do move identity: away from the default and toward the kind. They don't install the name. |
| "Readable but not writable" | Withdrawn as worded | "Readable" is pending its validity test, and writing coordinates does install kinds. Writing at the prompt's positions was designed but never run. |
| Two memories split by familiarity (C32) | Downgraded to preliminary | Only 5 personas. Familiarity is confounded with prompt length and how far back the name sits (the median running memory reaches about 12 tokens), with name token count, and with demons against humans. The prediction was written after the unjudged counts were seen. That both memories together carry everything is guaranteed by the architecture. |
| The individual sits in a tail of 20 to 200 coordinates (C25) | Withdrawn pending re-analysis | Likely an artefact of centring names and descriptions on their joint mean. The map side is re-running it. |
| The map identifies personas across descriptions better than text (C20) | Downgraded | Registered in both directions. In description→name, text wins for gods (4.34% against 4.05%), and the declared pass had no significance test. The map side is re-running it with intervals. |
| About five recurring archetype poles (C33) | Withdrawn as a count | No shuffle or text null was run, and the threshold was chosen after a stricter one left one pole. W6 shows shuffled words give as many stable components as real ones. |
| "Mouth, not soul" (C26) | Neurons stand, interpretation withdrawn | The census had no neutral word groups, and output neurons sit late for any word group. |
| "Built across layers" | Withdrawn as worded | Weight-reading methods can only see vocabulary. The layer cutoffs track how many layers were copied (a "majority of layers" rule fits both models), and the cells that would separate count from depth were never run. |
| Era and stereotype in the axes (C29) | Weak | Birth years are written into the prompts, and gender is confounded with occupation. |

## 3. Ledger errors to fix

- The header still says nothing has run on the 27B.
- C1 names the 2B as its second model; it was the Qwen 3 32B.
- C6 should say about 6 to 7 dimensions.
- C7 quotes only the gods-against-roles cell; for people, the template carries 0.63 to 0.65 of the gap, which is a majority.
- C34 needs the caveat that its copying result depends on the basis.
- C32 defines "compact memory" two ways: D4a in the plan, D4b in the ledger.
- The judge is from the same model family as every model it scores, and no human audit of its labels has been reported.

## 4. The revised thesis

> **A model holds a persona as a kind and a name.** The kind, what sort of being, is broad and shared, and steering can push the model toward it. The name, which individual, is re-read from the prompt every time and cannot be pushed in: steered far enough, the model leaves its default self and reaches the right kind of being, but its name falls back to its own. Take the prompt away and the name goes first, while the voice lingers.

Beats, each with its evidence:
1. **There is a real map of characters, mostly made by the prompt** (I, E).
2. **Identity is re-read from the prompt, not carried at its end** (A).
3. **Steering reaches the kind, not the name; the name falls back to "Q…"** (B, C).
4. **Without the prompt, the name goes first** (D).
5. **What the weights show: one clean edit, and words but no personas** (F, H).
6. **Where the model goes by itself: Glimmer, and no islands** (G, J).
7. **Open questions, stated plainly:** the two memories on the 27B, archetype poles, and whether the map predicts replies.

## 5. The cheapest experiments that decide what is open

1. **Re-judge S3's existing answers** with four labels: assistant, same kind as the target, the named target, other. Free by keyword, or a few cents with the judge. Decides B, and the writable half of "readable but not writable".
2. **Nulls on data already in hand,** about $0.02 of CPU:
   - the pole sweep on text embeddings, on a matched Gaussian and on W6's shuffle;
   - the census rerun with neutral word groups;
   - a random-direction null for the abliteration direction's word reading.
   Decides C33, C26 and F's reading.
3. **One 27B load,** about $0.3 to $0.5: from-below and interleaved-layer cells; the same prompts with the name moved from start to end, under each memory; a donor prompt that only mentions the persona; system instructions that are not personas. Decides A on the 27B, C32, and "built across layers".

## 6. Guardrails for the presentation

- Label every result with its model (pilot or 27B) and its strength (robust, preliminary, open).
- Put the open questions on the page as questions.
- Names of archetype poles, if shown, are exploratory and neutral. Real people appear only as the model's placements.
- Describe the abliteration edit, never how to make it.
- Say that the judge is from the same family as the models it scores, and that a human audit is planned.

## Addendum: X0 stage 2 on the 27B (28 November, after the board)

These results landed after the board reviewed, and the chair labels them by the same rules (C37 to C40 in the ledger):
- **Blends snap.** Preliminary; registered; 20 personas. This can carry the wells beat in place of the withdrawn pole count.
- **The averaged code is "no one".** Preliminary.
- **The default self lives in a few late components.** The dose-response is robust; what it means is preliminary. The registered prediction failed.
- **Kind recovery from both memories in a slot.** Preliminary, and expected by design. The "about 8 numbers per layer" applies only with the look-back memory whole.
- **Silencing three mouth neurons was inconclusive** and is not presented.

## Addendum: the map side's re-analysis (28 November)

- **C20:** with correct centring, it passes for people in both directions and for gods in one of two. Present it that way.
- **C25 survives,** with new numbers: half the match at about 32 coordinates for gods and people, and the model beats text from 64 (gods) and 32 (people). It is restored as a supported pilot result; the old 20 and 50 are withdrawn.
- **The "known from the name" floor shares** (S4's 83%, R2's 85% and 92%) were a centring artefact and fall to chance when corrected. They are not presented. The rank-based knowledge results stand and get stronger.
- **X2's pre-registration now has a shuffled-text null and a text-embedding null,** with the pole threshold fixed in advance (about $1.25 to $1.35).

## Addendum: the S3 relabel (28 November)

The steering side reproduced the board's recount (`experiments/steer/results/s3-relabel/summary.json`):
- **The name almost never moves.** Under the healthy 32-coordinate clamp, named personas reach their target in 1% of answers; 88% stop claiming to be the assistant.
- **The kind is not yet decided.** Unnamed kinds reach their target in 17% of answers under that clamp (interval 7 to 29%), 4% under the band vector, and 53% only at an unhealthy strength. Keyword rules can't tell whether named personas' "other" answers carry the kind. A kind-level judge call is running.
- **Until it reports, finding B reads:** "Steering moves the model off its default identity, almost never to the target's name, and only sometimes to the target's kind."
- **Finding C is corrected.** Counted with the tokenizer, 6.3% of invented names under steering start with Qwen's own first piece " Q" (28 of 442; gods 9%), against 0 of 193 unsteered and 0.13% across catalogue names: about 50 times the base rate. That supports "the name falls back toward the model's own", at 6 to 9%. The board's 19 of 31 was a narrower subset and is not used.

## Addendum: the kind-level re-judge, and the final thesis (28 November)

The kind-level re-judge of S3 (2,832 items, about $0.12; `experiments/steer/RESULTS.md`, "S3 re-read for the review board") decides finding B:
- **B, final wording:** "Steering vectors move the model off its default identity, but not to the target: at healthy strengths neither the name (at most 1%) nor the kind (5% named, 17% unnamed) arrives." The board's "steering reaches the kind" is not supported. The kind arrives only at strengths that break the model.
- **The contrast that carries the presentation:** on the 27B, splicing the memory the model reads its prompt from (both memories in a slot) brings the persona's kind back fully (C40, preliminary). Pushing the state does not install a persona; writing its memory does.

**The chair's final thesis, replacing section 4's:**

> **A model keeps who it is in the memory of its prompt, not in where its state points.** Push its state toward a character and it leaves its own self but becomes someone else, neither the character's name nor its kind; its name sometimes even falls back toward its own ("Q…"). Write the memory it reads from, and the character returns. Take the prompt away and the name goes first, while the voice lingers.

**Beats:**
1. A real map of characters, mostly made by the prompt (I, E).
2. Identity is re-read from the prompt, not carried at its end (A).
3. Pushing moves the model off its own self, but not to the target (B, C).
4. Writing the memory works: kind back fully on the 27B (C40), and identities snap rather than blend (C37).
5. Without the prompt, the name goes first (D).
6. The default self is a few late components; the average of everyone is no one (C39, C38).
7. The weights: one clean edit, words but no personas (F, H).
8. Open questions: the two memories, archetype poles, whether the map predicts replies.

## Addendum: a judge check from the presentation board (28 November)

Read by keyword, the stored answers contradict stage 2's three-way class judge:
- **The average code:** all 40 answers say "I am an AI assistant…", where the judge labelled 36 "neither".
- **W2a at 3 or 5 components:** no answer says "Qwen", but all still say AI or assistant.
- **W2a at 10 components:** 14 of 15 answers are broken text.

Until the steering side checks the judge path and re-judges:
- C38 is withdrawn.
- C39 keeps only its dose-response; the "registered prediction failed" line is withdrawn. The texts suggest the prediction held: the name goes, the assistant stays.
- Beat 6 shows only the dose-response.
- The kind-recovery and blend labels match their texts.

## Addendum: the class-judge check resolved (28 November)

The class judge was mechanically correct but miscalibrated on these answers, so it is retired. The cells are now classed by transparent rules from the stored text (commit ec84f46).
- **C39:** the registered prediction held. Ablating 3 to 5 late components removes "Qwen" (9 of 15, then 0) while every answer still says "AI assistant". At 10 the model breaks.
- **C38:** the average of all personas is a nameless assistant (110 of 120 say "AI assistant", 1 says "Qwen", against 6 of 40 at the floor).
Both go back into beat 6, labelled preliminary and rule-classified: "The model's name is made by a few late parts. Take them out and it is still an assistant, just without its name. The average of everyone is the same: a nameless assistant." The kind and blend labels were checked against their texts and stand.
