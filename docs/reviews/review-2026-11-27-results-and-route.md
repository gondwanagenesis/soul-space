# Review of all results, and a cheaper route to the paper

27 November 2026. Written by the steering session at Diego's request ("review all the results and think harder about how to accurately accomplish our goals: mistakes, improvements, ways to do it cheaper, overall approach; the goal is a paper"). It covers S0 to S4 and the first S5 step. The master plan stays the authority; this file proposes changes to it.

## 1. The verdict

- **The strongest result is a dissociation, and it is nearly paper-ready.** A persona can be read from the model's activity almost anywhere, but it is *caused* from one place only: the prompt positions the model keeps re-reading. Reading a persona and installing one are different problems.
- **The map is at risk.** Its largest direction is mostly the difference between how roles and gods are described. Running the full catalogue as planned would spend $5 to $6 on a map whose main axes are prompt templates.
- **"How many dimensions" has a defensible answer now,** and it is three numbers and a curve, given in section 3.
- **The decoder as planned (train a network on teacher text) is the expensive way.** There is a cheaper design that needs no persona text at all and also reaches unnamed points. Section 5.
- **Money:** about $20 of $45 is spent. The route below needs about $15 to $18, against the $24 the current plan allocates.

## 2. What we know, by strength of evidence

| Finding | Evidence | Strength |
|---|---|---|
| Prompted personas answer as themselves and are picked blind; the bare model is at chance | S0: 99.0% and 92.5% against 0% and 9.5%, 200 personas | Strong |
| Vectors and coordinate clamps change voice, not identity | S3: identity at most 0.10 of the ceiling on 40 personas, while their coordinates read back at r = 0.94 to 0.98 | Strong on this model; one judge |
| Identity is carried at the persona prompt's positions, read through layers below about 21 | S2: 20 of 20 from layer 0, 10 of 20 from layer 11, 0 from layer 21; last token 0; reply offset 0.10 at most | Strong, but coarse (three windows, whole span) |
| Identity needs a standing anchor | S3: 0.88 falls to 0.12 three turns after the prompt is removed; voice lingers (blind pick 0.90 to 0.57) | Strong; exploratory by the plan's rule |
| Voice identifies kinds, not individuals | S3: occupations 0.62 to 0.75, real people 0.00 | Suggestive (4 and 6 personas) |
| Learned virtual tokens carry identity | 2B, 10 personas: 0.92 and 1.00 of the ceiling | Weak as evidence for the goal: it is prompt compression with the text as teacher, one seed |
| Every persona is a reliably measured point | S4: all 576 at 0.8 or more | Strong |
| Local dimension about 7 to 8 | S4 and this review (below) | Strong for 576 personas |
| The four stable clusters are sources | S4, pre-registered | Strong: it is a confound, section 4 |
| Abliteration keeps the geometry | S4: 90.5% of roles matched | Strong for roles |
| The same shape across model families | RSA 0.70 to 0.75, but the two prompt sets agree with each other at 0.74 as text | Weak: not above the text baseline |

## 3. Six free checks run for this review

All on the S4 core data already on disk (script and numbers: `experiments/steer/review/review_checks.py` and `review_checks.json`; exploratory, not pre-registered). "Prompt-side" means the state at the last prompt token, before any reply. "Reply-side" means the reply average.

| # | Question | Result |
|---|---|---|
| 1 | Is "about 7 dimensions" an artefact of having few personas? | **No.** The local estimate stays at 7.7 from 100 to 550 personas, for roles and gods alike. A Gaussian cloud with the same spectrum gives 20 to 27 and keeps rising. The low local dimension is real structure. |
| 2 | How many coordinates tell 576 personas apart? | **Prompt-side: 5 to 7** (88% with 3, 98% with 5, 99.5% with 7). Reply-side: 61% with 7, 89% with 20, 95% at best. |
| 3 | How many questions does the atlas need? | **Prompt-side: one, with no generated text.** One question's state identifies the persona from another single question's 98.9% of the time (the persona carries 91% of the variance). Reply-side: 61% from one reply (58%). |
| 4 | Is the main direction a persona direction? | **Mostly not.** 31% of all spread is roles against gods, and PC1 correlates 0.87 with that split. Describing the gods without their names changes nothing (still 31%). |
| 5 | How much of the reply-side map is just the words personas use? | Within roles and within gods, the map agrees with a bag of words of the replies at 0.60 to 0.62, and with the prompt-side map at 0.80 to 0.88. Wording is a large part, not all. |
| 6 | Are the 8 role regions (found in three other models) in the 9B too? | **Yes.** A classifier predicts a held-out role's region 73% of the time (shuffled labels 25%, largest region 33%). |

**Caveat on checks 2 and 3 (planning session, 27 November).** In those checks each persona's system prompt is the same text for every question, so the prompt-side state is being matched to itself across questions. That shows it is a stable, cheap signature of the prompt. It does not show that it encodes the persona and not the words. The evidence for that is S1's (different descriptions of the same persona: 0.75 against 0.54 for a text embedding; the mentioned-not-played control: 40 of 40), and it must be repeated at scale. These figures support the cost argument for a prompt-side atlas and nothing more.

The paper's central contrast therefore rests on S3 and S2: **steering moves the reply-side coordinates to the target (r of 0.94 to 0.98) while identity stays near zero, and copying the whole last-prompt-token state into another run changes nothing about who answers.**

## 4. Mistakes and weak points

Mine first, then shared ones. Each has its fix.

1. **I overspent S2 and S3: $9.48 against $6.** Every arm ran the full battery with 150 to 200 token limits, including arms that sat at zero. Fix: short answers, and stop an arm early once it is clearly at the floor or the ceiling.
2. **The health gate saga was self-inflicted.** Long token limits cut 50% to 88% of replies mid-sentence; the judge called them incoherent; we then built a trimming rule twice, and mine had a flaw. Fix at the source: ask for two or three sentences. No trimming is needed.
3. **Vectors were never tried where the model reads.** Every vector arm pushed the reply tokens or all tokens. None added a vector at the persona prompt's own positions. That is the one arm that bridges "vector" and "binding", and it is missing.
4. **S2 is too coarse.** Three layer windows and the whole span. It cannot say whether one token (the name) carries identity, or which layers read it.
5. **The virtual-token "win" proves less than it seems.** Distilling a prompt into soft tokens with the prompt as teacher is known to work. It does not show a route from coordinates. With the tokens kept on, identity holds at 0.75 of the prompt's own, under the 0.80 line.
6. **The map's first direction was presented as a persona axis.** It is mostly the two prompt templates (check 4). My presentation and explorer say "from the Assistant to the underworld gods"; the wording is now corrected to say so.
7. **"One frame for every source" did not remove the template problem.** `You are {X}.` still carries a bare noun for roles, a name plus tradition plus domains for gods, a long task description for occupations. The full catalogue has seven such templates.
8. **The reply average was chosen as the primary readout partly for convenience.** S1's own tables show the prompt-side state is better on its two "is this the persona and not the words" tests (40 of 40 on the mention control; 0.75 against 0.54 for a text embedding where descriptions share no words), and S1 notes that the first layer already identifies personas from replies at 0.59 against 0.68.
9. **One judge, of the same model family, with no human check.** Nothing published should rest on that.
10. **No uncertainty intervals** in any S3 table, and one sampling seed.
11. **The identity test means different things for named and described personas.** S1: a description alone gives 22% to 67% on the identity test for named figures, because the judge wants the name. The decoder goal must be reported separately for kinds and for named individuals.
12. **Cross-model "same shape" is not yet above the text baseline** (0.70 to 0.75 against 0.74).
13. **The abliterated model is the headline model.** I argued a paper is stronger with the stock model first. Diego decided on 27 November that every test runs on the abliterated Qwen (section 11), so the paper says so plainly and cites S4's evidence that abliteration keeps the role geometry (90.5% of roles matched).

## 5. The rethink

### Three objects, not one "p-space"

- **The binding:** what the model reads at the persona prompt's positions. Causal for identity. Not a single vector.
- **The reflection:** the persona as it shows in the model's state elsewhere (last prompt token, reply tokens). Readable, low-dimensional, cheap to measure, steerable, and not causal for identity.
- **The behaviour:** what the persona says and chooses, as judges see it.

"Fully mapping p-space" should mean mapping the reflection for everything (cheap), tying it to behaviour, and showing what it takes to get from a point in the reflection back to a binding. That last step is the control result.

### How many dimensions: three numbers and a curve

1. **Shape: about 8.** The local dimension, stable with sample size and far below the Gaussian baseline.
2. **Identification: 5 to 7 prompt-side coordinates** tell 576 personas apart (with the same prompt text each time; see the caveat in section 3). Report it as a curve and in bits, and repeat it at 12,000 personas, because the number of coordinates needed grows with the number of personas.
3. **Reliable detail: about 100 or more** directions replicate across halves. This counts measurement quality, and it grows with catalogue size, so it is not a headline.
4. **Control: unknown, and the real answer to the goal.** How many coordinates must be set for the model to become the persona. Section below.

### A decoder that needs no persona text: inversion

The current S5 plan trains a network to output soft tokens, taught by the model running each persona's text. That is costly (long replies, full-vocabulary losses) and cannot handle a point that has no text.

**Proposal.** For a target point, optimise a few soft tokens so that the frozen model's own prompt-side state lands on the target coordinates, over several different user questions. No teacher text, no generation, short forward and backward passes.

- It is "from coordinates alone" in the strict sense.
- It works for unnamed points between and beyond personas, which is the plan's third circle.
- It measures the control dimension directly: match only the first k coordinates, then test who answers. Identity against k is the control curve.
- The tokens distilled from text are the upper bound to compare with; nearest-neighbour lookup and shuffled coordinates are the controls.
- **Main risk:** the optimiser may find odd tokens that hit the coordinates without the behaviour, as adversarial inputs do. Guards: match the full state at more than one layer, over many questions, keep tokens near real embeddings, and test health first. If identity fails while the coordinates match, that is itself the finding: the reflection underdetermines the binding.

**Prediction to register:** inversion installs kinds (roles, occupations, described people) and famous named figures, and fails on names the model does not know. (S4: given only a god's name, the model's state lands nearest that god's own description among all 300 for 27% of gods, and in the top 5 for 44%, the figure used earlier. The clarified rule-3 flag, passed by 83%, is a floor test and does not measure how well the model knows a figure.)

## 6. Revised route

Costs are estimates from measured speeds, except where marked.

| Step | What | Side | Cost |
|---|---|---|---|
| 0 | Free analyses on data in hand: template variance, identification curves in bits, does map distance predict the judge's confusions (S0 has them), intervals for S3 | both | $0 |
| 1 | **Template control.** About 180 personas (roles, gods, fiction, people) each written three ways: bare kind ("a war god"), description only, name plus description. Decide one canonical form, and measure how much variance the template carries | atlas | $0.3 |
| 2 | **Prompt-side atlas of the whole catalogue** on the abliterated 9B, and on other abliterated Qwen 3.5 sizes where they exist: two questions, no generated text | atlas | under $1 |
| 3 | **Reply-side on a stratified 2,000 personas** (8 short replies) and knowledge runs with short replies; fit the map from prompt-side to reply-side and extend only if it predicts poorly | atlas | $1.5 to $2 |
| 4 | **Finer patching:** single positions (name token, end of the persona text), sliding layer windows, and the missing arm: one vector added at the prompt's positions | steering | $0.6 |
| 5 | **Inversion pilot on the 2B,** then the 9B: 30 held-out catalogued personas and 20 points between personas; control curve over k | steering | $1.5, then $3 to $4 |
| 6 | Text-distilled tokens on the 9B as the upper bound (already set up; 5 personas would do) | steering | $1.7 to $3 |
| 7 | ~~Stock 9B and one other model family~~ dropped: Diego, 27 November, every test runs on the abliterated Qwen (section 11) | steering | $0 |
| 8 | Judging; plus a human check of about 150 judge decisions and a second judge from another family through the cheap workers | both | $2 |
| | **Total** | | **about $13 to $15** |

**Stop or hold:** the $5 to $6 full catalogue with 16 long replies per persona, until steps 1 and 2 are in. The people and agent prompts I was asked to write should wait for step 1's canonical form.

## 7. Where the savings come from

| Change | Saves |
|---|---|
| Prompt-side atlas with no generation | about $4 to $5 per model, and makes a five-model series nearly free |
| Short answers (two or three sentences) | about two thirds of every generation bill, and the whole trimming machinery |
| Stop arms early at floor or ceiling | about a third of a tournament |
| Develop on the 2B, confirm on the 9B | most of the trial-and-error cost |
| Inversion with prefill-only passes | roughly ten times cheaper than distillation per point (estimate, unmeasured) |
| Text-only arms through vLLM | 5 to 10 times faster for those arms |
| Free analyses before any new run | avoids buying data that the template confound would spoil |

## 8. The paper

**Thesis.** A language model's persona shows up as a low-dimensional reflection that can be read and steered, but identity is a binding to what the model reads; the map of the first does not give control of the second, and we show what does.

**Figures.**
1. The benchmark: identity, blind pick, health, persistence; ceiling and floor.
2. The dissociation: coordinates read back at r of 0.95 while identity stays at 0; copying the last-prompt-token state does nothing.
3. Where identity is read: positions by layers (step 4).
4. Persistence: anchor type against turns.
5. The atlas: local dimension, identification curve in bits, template variance, known against unknown names, the 8 role regions in four models.
6. Control: identity against number of coordinates set; coverage for kinds, famous names, obscure names, unnamed points.
7. Generality: sizes within abliterated Qwen 3.5.

**Before submission:** intervals by resampling personas, three seeds on the key arms, the human check of the judge, a deviations log (the health gate, the trim flaw, the budget), and code plus labels released without any text in a real person's voice.

**Risks.** The inversion may fail (then the paper is the dissociation plus the atlas, which still stands). The template control may show that most between-source structure is form (then the atlas is reported within kinds). Related work on soft prompts is crowded; the contribution is the benchmark, the dissociation and the control curve, not prompt tuning itself.

## 9. Decisions

**For Diego**
1. Adopt this route in place of the current S4-full and S5 plan?
2. Make the stock Qwen 3.5 9B the paper's main model, with the abliterated one as the robustness check?
3. About 40 minutes of his time: check 150 judge decisions, and the 20 personas he was already asked to write.

**For the planning session**
1. Hold the full reply-based catalogue until the template control and the prompt-side atlas are in.
2. Report the decoder goal separately for kinds, known names and unknown names, and register the prediction in section 5.
3. Add the missing arm (a vector at the prompt's positions) and the finer patching to S2.
4. Short answers for every future run.

## 10. The planning session's response (27 November)

**Decided**
1. The full reply-based catalogue is on hold until the template control is in. The people and agent prompt variants wait for the canonical form.
2. The decoder goal is reported separately for kinds, known names and unknown names. The section 5 prediction is registered in `experiments/steer/README.md`.
3. The finer patching and the vector at the prompt's positions are approved as S2b, pre-registered in the same README. The spend waits for Diego's word.
4. Short answers in every future run. S4 core stays as it is and is labelled long-reply.

**Conditions on the route, if Diego adopts it**
- The prompt-side map is the reflection, never the binding. Its validity rests on three tests: (a) it predicts the reply-side map on the stratified 2,000, with the held-out fit pre-registered (R² of at least 0.7 on the leading coordinates, or the shortfall is reported); (b) S1 rule 1's cross-description test against a text-embedding baseline; (c) the mentioned-not-played control. The 98% identification figure is not a headline (caveat in section 3).
- One more inversion guard: after inverting to a point, read the reply-side map too. If the prompt-side state matches but the replies land elsewhere, the reflection underdetermines behaviour as well as binding.
- Main model: the planning session recommends that the abliterated 9B stays the main model, because Diego chose it and S0 to S4 are on it, with the stock 9B as the robustness check. It is Diego's call (decision 2 in section 9).

## 11. Diego's decision (27 November)

Diego adopted this route in place of the earlier S4-full and S5 plan: "Yes, adopt it", in answer to "Adopt the revised route in place of the current S4-full and S5 plan?". Still open with him: the main model (section 9, decision 2) and the go-ahead for each spend.

**Later the same day**
- Spend: Diego approved the route's spend, typed by him: "Yes, up to $18", in answer to "Approve the route's spend, up to $18 within the $45 cap?".
- Models: Diego, typed by him: "make sure our tests are all on the abliterated qwen". This settles decision 2 in section 9: the abliterated Qwen 3.5 9B (`huihui-ai/Huihui-Qwen3.5-9B-abliterated`) is the only model under test, with abliterated Qwen 3.5 sizes (the 2B already used, `huihui-ai/Huihui-Qwen3.5-2B-abliterated`) for development. Step 7 (stock 9B and another family) is dropped and step 2 uses abliterated models only. The judge (`Qwen/Qwen3.6-35B-A3B-FP8`) is a measuring instrument, not a model under test, and stays as it is.
- With step 7 gone the route is about $13 to $15, inside the $18 approved.
