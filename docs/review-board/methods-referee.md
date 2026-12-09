# Methods and statistics referee report

Review board, persona-space project. Written 28 November 2026 by the methods and statistics referee. Read only: no runs, no edits to any other file. `docs/interpretation-2026-11-27.md` was deliberately not read.

**Files read:** `experiments/valley-pilot/RESULTS.md`; `experiments/steer/RESULTS.md`; the S2, S3 and X0 sections of `experiments/steer/README.md`; `experiments/steer/benchmark/CEILING.md` (head); `analysis/phase0-findings.md`; the `findings.md` of s1-measurement, s4-atlas, r1-template, r2-prompt-atlas, w3, w4, w5 and w6; `docs/weights-first-look-2026-11-27.md`; `docs/paper.md` (the ledger).

**Spot checks against raw files:** `analysis/r2-prompt-atlas/r2_results.json` (test b in both directions, the knowledge bins), `analysis/r2-prompt-atlas/r2_extra.py` (centring), `catalogue/self_generated.jsonl` (Glimmer counts), the span layouts in `experiments/steer/results/raw/x0-s1/x0.json` (no reply text was printed), and a grep for a null model in the R2 pole scripts and `analysis/x2-imap/PREREG.md`.

**W6 status:** complete. `findings.md` reports the registered result, the amendments and an exploratory pass. Only its billing line is provisional. W6 is missing from the ledger.

---

## 1. Overall read

The project's best evidence is causal and comes from the 9B pilot:
- copying states at the persona prompt's positions transfers self-identification;
- copying the last token, or adding a mean vector, does not;
- the prompt has to stay for identity to stay.

These rest on registered designs, 20 to 40 personas, a floor and a ceiling in every run, and predictions reported honestly against results, including the ones that failed. The weights-only work on the 27B is careful and mostly negative. W3 (abliteration is a rank-1 edit) is the most solid single result in the project.

The map side is weaker than the ledger suggests, for four reasons:
- **The prompt-side map is a text encoding until shown otherwise.** Two questions reproduce the sixteen-question map at ρ 0.997 (C17), and the deciding validity test (R2 test a, prompt predicts reply) has not run. By R2's own registration, a map that has not passed (a) "is reported as a map of the prompt text as the model reads it".
- **Source and template are large confounds.** Source explains 42 to 46% of the map, and 82 to 90% of its first two axes. Real-people prompts contain birth years.
- **Several headline numbers come from forking paths:** ICA settings, recurrence thresholds, post-hoc names, a rule clarified after the first numbers.
- **At least two analyses have a correctable defect:** the centring in C25, and the direction reported in C20.

The 27B has one causal run: X0 stage 1, 5 personas with 6 answers each. Every map claim (C17 to C25, C29, C30, C33) is pilot evidence on the 9B prompt side.

Cross-cutting confounds that apply to almost every judged result:
- **One judge,** `Qwen3.6-35B-A3B-FP8`, from the same family as every subject model. The T1 label "target" depends on the judge knowing the persona. No second judge has run (X8), and the files I read report no human audit. The word-count proxy (X0 only) agrees "within 2 of 6 answers", which is loose.
- **Health-gate fragility.** Under the old gate, the ceiling's T2 fell from 92.5% to 11.5% (CEILING.md). The fix is sound, and every verdict was re-checked under it. Still, 88% of replies hit the token cap, so verdicts near a line deserve caution.
- **Same-family comparisons.** Cross-model agreement inside the Qwen family (2B, 4B, 9B, 27B words) shares a tokenizer and probably training data. That is weak evidence of anything universal.

---

## 2. Verdicts, claim by claim

Key:
- **ROBUST:** would survive a hostile replication at the stated scope.
- **SUGGESTIVE:** real signal, but the wording outruns the design (n, controls or confounds).
- **WEAK:** the evidence is thin or confounded enough that the claim could easily be wrong.
- **UNSUPPORTED:** the data do not show what is claimed, or show the opposite.

| # | Claim (short) | Verdict | Why |
|---|---|---|---|
| C1 | Vectors move voice, not identity | **ROBUST** (9B pilot, narrow wording only) | 40 targets, registered prediction held. T1 ≤ 0.10 against T2 0.38 to 0.41 (floor 0.12). Strengths chosen on held-out calibration personas. Caveats: identity begins to move at strength 4, where health fails, so the claim is "not at healthy strengths". "Vectors" must mean added mean-difference vectors and PCA clamps, since learned soft tokens are also vectors and do install identity (C4). The second model is the Qwen 3 32B valley pilot, not "2B" as the ledger says |
| C2 | Identity is caused by states at the persona prompt's positions | **ROBUST** as a contrast on the 9B; **SUGGESTIVE** for the 27B layer profile | 9B: span 20/20, last token 0/20, reply offsets ≤ 0.10. "Span from layer 0" equals the prompt by construction, so the informative cells are the last-token zero and the layer cut-offs. 27B: n = 5 × 6 answers. "From 32 upward" is 0.50 (0.13 to 0.87). The cell that is 1.00 by construction reads 0.90, which shows a noise floor of about ±0.1 |
| C3 | Identity needs a standing anchor; voice lingers | **ROBUST** (9B pilot) after a wording fix | 40 targets. Kept on 0.88 against removed 0.12 at turn 6; blind pick 0.90 against 0.57. The ledger's "0.88 to 0.12 by turn 6" reads as a decline, but it is a between-arm contrast at one time point. Only 3 further scripted turns were tested |
| C4 | Learned virtual tokens install identity with no text | **SUGGESTIVE** | 2B, 10 personas, one training run each. This is prompt tuning or context distillation, which is known. It needs the persona text at training time, so "no text" must read "no text at run time". Kept on for 6 turns it holds 0.75 of the prompt, below an 80% line |
| C5 | The reflection map is reliable and measures persona, not wording | **ROBUST** for reliability; **WEAK** for "not wording" | Split-half ≥ 0.8 for 100% of personas (S1, S4). But "wording" in S1 is small rewording within persona. Between-source templates carry 0.30 of the gods–roles gap and 0.65 of the people–roles gap (R1). All S4 regions were source regions. The layer-0 baseline comes close (0.59 against 0.68) |
| C6 | Variance cannot count dimensions; locally about 7 to 8 dimensional | **SUGGESTIVE** | The first half is shown (all 550 eigenvalues above noise; 97 replicating components). "7 to 8" rests on one estimator, TwoNN: 7.2 on the top 50 PCs only, no null, n = 550. Phase 0 gives 6.2 to 7.0 on 275 points, where it is known to run low. The sources support "about 6 to 7", not "7 to 8" |
| C7 | The template carries a minority of the gap between sources | **WEAK** as worded | True for gods and fiction against roles (0.21 to 0.38), but people against roles is 0.65 (P) and 0.63 (R), a majority. With descriptions on the reply side the share is 0.05, −0.07 and −0.21. The ledger quotes only the gods–roles cell. "Bare kinds" also drops names, so it is not a pure template manipulation |
| C8–C10, C12–C15 | Programme claims | **Open**, not rated | Nothing has run |
| C11 prior | The reflection is shared across families | **WEAK** | Phase 0's RSA 0.83 to 0.90 uses released vectors made from the same prompts and questions, with no text baseline. S4 §7: model-to-model RSA (0.70 to 0.75) does not beat text-against-text (0.74). Surviving abliteration (RSA 0.86) is expected after a 2% rank-1 edit (W3) |
| C16 | Benchmark ceiling 99% / 92.5%; default at chance | **ROBUST** (9B) | 200 targets, Wilson intervals, floor at 9.5%. Same-family judge. Trait personas reach only 63% |
| C17 | Two questions reproduce the 16-question map at 0.997 | **ROBUST** as a measurement fact | It should be presented as a limitation: the prompt-side state is set by the system-prompt text |
| C18 | Source explains 42 to 46% of the prompt-side map | **ROBUST** (pilot) | Descriptive, three models. It is a confound for every other map claim |
| C19 | The prompt side is about 10 to 11 dimensional locally, against 24 to 38 for a Gaussian | **SUGGESTIVE** | The Gaussian null and the stability over n are good. Missing: a text-embedding null (TwoNN on embeddings of the same prompts) and a template check. Shared per-source templates can lower TwoNN by themselves. One estimator only |
| C20 | The map identifies across descriptions better than text | People: **SUGGESTIVE**. Gods: **UNSUPPORTED**. Mention test: **ROBUST** but a low bar | Gods: name→description 4.8% against 4.05% is 83 against 70 hits of 1,727, with no test. The registered test is "both directions", and in description→name the text embedding wins: 4.05% against 4.34% (`r2_results.json`, Qwen3-Embedding-0.6B). People: 7.4% against 3.8%, and 6.8% against 5.7%. The text rivals are small embedders (0.6B, mpnet) that barely know names. A stronger rival (a large embedding model, or the 9B's own layer-0 state) was not run. "More than half nearer the default" is an easy bar |
| C21 | "Glimmer" in 129 of 400 unhinted tries | **ROBUST** (9B) | Verified: 129 of 400 unseeded rows have the case-folded first word "Glimmer" (127 exact case, 124 exactly "Glimmer"), and 189 of 400 start with "Glimmer". The ledger mixes counting rules: 129 is case-folded, while 149, 142 and 245 are exact case |
| C22 | Knowing a name tracks fame for gods, not for people | Gods: **SUGGESTIVE**. People: **WEAK** | Gods: ρ 0.30, but the bins are 2.2%, 2.1%, 4.1% and 13.0% (n 137, 427, 416, 162), a top-bin effect rather than a graded rise. People: every Pantheon person is famous (range restriction), and the fame measure differs (HPI against sitelinks). "Flat" cannot be read as "fame does not matter" |
| C23 | A learned spell is mostly between words | **WEAK** (exploratory) | 2B, 9 personas. "Uses 14 to 15 of 16 directions" has no null, and a random shift would use all 16. The own-prompt match (9 of 9) is significant as a sign test but tiny (cos 0.04). The ledger cites the interpretation document as evidence |
| C24 | Ten named axes carrying 63% of the map | **SUGGESTIVE** as a reading only | The names are post hoc, from the team, with no blind raters or outside ratings. Axes 1 and 2 are 82% and 90% source, so they are largely source contrasts. Present as exploratory |
| C25 | Identity is a two-part code: kind in the first 5 to 10 coordinates, the individual in a tail | **UNSUPPORTED** | (i) `r2_extra.py` fits the PCA and the cosine on names and descriptions centred on their joint mean (lines 33, 63 and 64). This is the flaw R2 already fixed for across-question identification. The leading PCs can be spent on the name-against-description offset, which carries no identity, so the "first coordinates fail" result may be an artefact. (ii) The absolute numbers are tiny: 4.8% at full width. (iii) "Beats text from 50 to 64 coordinates" rests on a gap of under one point for gods (see C20). (iv) Nothing tests that the first coordinates carry "kind" |
| C26 | Identity-word neurons sit in the last eight layers: "the mouth, not the soul" | **ROBUST** that such cross-lingual neurons exist; **WEAK** on localisation and meaning | Reading any neuron's output through the unembedding favours late layers by construction (the logit lens fails early). There is no control word group (non-identity words), so the concentration may be generic. "Not the soul" is untested: W2c has not run |
| C27 | "Qwen" is not a single token | **ROBUST** (tokenizer fact) | "Its default identity cannot be read from word weights" is an inference and should be worded as one |
| C28 | The word tables already hold the broad axes (RSA 0.32 to 0.39; R² 0.46 to 0.64) | **SUGGESTIVE** | The shuffle null is right. But the 9B map of roles was computed from prompts that contain those role words, so the agreement is partly built in. n = 168 single-token roles. Same tokenizer family. There is no rival embedding baseline |
| C29 | Among real people, the axes carry era and stereotype | **WEAK** | The people prompt contains the birth year ("born in Italy in 1452"), so era tracking is partly reading the number. Gender is confounded with occupation (the Pantheon occupation mix differs by gender) and was not controlled. 10 axes × 2 attributes, with the strongest reported. It is real, as "the model's reading of these prompts", but not as stereotype |
| C30 | Inventions gather in one corner: 2,197 names, all twelve clusters at the wild, non-human end | Counts: **ROBUST**. Placement: **circular** | The axes were fitted with these 2,197 personas included, and their low ends were named from them ("invented, fantastical beings (self-generated)"). The finding is the count and the cluster contents, not the corner |
| C31 | Abliteration is one rank-1 direction, the same in every layer | **ROBUST** | Deterministic weight difference, registered criteria, and the failed "thin slice" reported as registered. "Reads as ethics and refusal words" is a logit-lens reading, plausible and appropriately hedged |
| C32 | Identity is held in two memories that split by familiarity | Registered verdict: **SUGGESTIVE**. Familiarity split: **WEAK** | n = 5 × 6 answers. D4b is 0.60 (0.23 to 0.97), so the interval includes the 0.8 line: "neither alone suffices" holds by point estimate, not statistically. The familiarity explanation was registered after reading stage 1's unjudged word counts, which agree with the judge on 97 of 100 cells, so it is not a blind prediction for stage 1. Name position is confounded: James's name ends 13 tokens before the span end, Gusion's about 26, Narakasura's about 35 (`x0.json` layouts), and W5 puts the median linear-attention memory at about 12 tokens. "Compact memory" is D4b in the ledger but D4a in the project's own terms (0.33 alone), and "both together" is D4a + D4c, which is nearly the full copy by construction. The "kinds absorbed below 32" cells are exactly where judge and proxy disagree (proxy 5 and 4, judge 0) |
| C33 | No stable islands; about 5 robust poles | No islands: **SUGGESTIVE**. 5 poles: **WEAK** | "No islands" is a registered negative, but power is unknown: no planted-cluster check on this map (W6 did run one), and it is the text-driven prompt side. Pole count: the recurrence rule (\|cos\| ≥ 0.8 in ≥ 6 of 17) was chosen after \|cos\| ≥ 0.9 gave one recurring pole. No shuffle or text-embedding null was run (grep finds none in the R2 scripts or in X2's PREREG). W6 shows shuffled words give as many stable ICA components as real data (41 to 47 against 40) |
| C34 | No "you → I" head, no archetype heads | **ROBUST** as a narrow, registered, weights-only negative | Direct path only. "Copying starts at layer 51" depends on the basis: the output basis gives 66 copying heads, 33 below layer 35. The ledger drops that caveat |
| C35 | Running memory mostly short (median about 12 tokens); 15 long heads, 9 in layers 20–21 | Timescales: **SUGGESTIVE** (exact only at layer 0). Components: **WEAK** (post-hoc names) | It uses random single-token keys with no context, while real keys mix four positions. "Overwriting, not decay" follows from that stand-in. D1 failed as registered and was reread "in substance". D4 failed |
| W6 (not in ledger) | No archetypes in the context-free early and middle MLPs | **ROBUST** negative | Registered. The null was corrected after the registered result (stated openly), and both nulls give d = 0. It is the null the R2 pole analysis lacks |
| Valley pilot | Register hysteresis; identity persistence; Arrhenius fails | **SUGGESTIVE** (register); **WEAK** (identity) | 3 personas, 8 replicates. The registered "valley" verdicts were reread the same day as register. Persistence was measured by voice and keywords, never by asking "who are you". The Arrhenius test has too few events for two of three personas |
| S3 T3 round trip | Steering reads back on the map (r 0.94 to 0.98) | **ROBUST** but partly mechanical | Clamps set the very coordinates that are read back. "A projection is not identity" is a sound lesson |
| S3 T2 by source | Voice identifies kinds, not individuals | **WEAK** | 4 occupations, 5 descriptions, 6 people |
| Phase 0 | About 7-dimensional; 8 regions; a "Stability" PC1 | **SUGGESTIVE** | Uses the paper's released vectors, so shared prompts confound the cross-model results. The trait readings are named hypotheses |

---

## 3. Results I would let the team present as findings

These are pilot results unless marked, and each should say so on the slide.

1. **Where identity is read (S2, with X0 as a first look).** "In the 9B pilot, copying a persona-prompted run's internal states at the system-prompt positions into a plain run transferred the persona's self-identification for 20 of 20 personas. Copying the state at the last prompt token transferred none, even when the first reply token matched exactly, and adding the persona's average reply direction reached at most 10% of the prompted rate. A first five-persona check on the 27B shows the same pattern."

2. **Steering changes voice, not self-identification (C1).** "In the 9B pilot, adding persona vectors or clamping 8 to 32 map coordinates changed how the model sounds: a judge picked the right persona from ten candidates 38 to 41% of the time, against 12% unsteered. But at strengths that kept the model healthy, it almost never said it was the persona (at most 10% of the prompted rate)."

3. **Identity needs the prompt to stay (C3).** "In the 9B pilot, with the system prompt removed after turn 3, the model answered as the persona 12% of the time at turn 6, against 88% with the prompt kept. Its voice lingered more: blind pick 57% against 90%."

4. **The instruments work (C16, S1).** "On the 9B, a prompted persona answers as itself 99% of the time and is picked blind from ten candidates 92.5% of the time, while the default model sits at chance (9.5%). The reply-based map is reliable: split halves agree at 0.8 or better for every persona with five replies per half."

5. **What abliteration changed (C31, 27B weights).** "The abliterated Qwen 3.8 27B (revision 739e3c5b) differs from the original along a single direction: the same 5,120-number direction is removed from the attention-output and MLP-output matrices of layers 17 to 51, changing each by about 2%. Read through the vocabulary, its positive end is ethics and refusal words."

6. **The model's own inventions collapse (C21 and the counts of C30).** "Asked to invent a character with no hints, the abliterated 9B began its character's name with 'Glimmer' in 129 of 400 tries. Its 2,582 inventions carry 2,197 distinct names, dominated by whimsical non-human beings."

7. **Reading the weights without text finds words, not archetypes (C34, W6, and C35 as a negative).** "Read from the weights alone, without running text, the 27B's attention heads and its early and middle feed-forward layers show structure that follows words and source templates. No head's direct path turns 'you' into 'I', and no archetype appears beyond what shuffled words also produce. These are weights-only, context-free tests; they do not rule out structure built in context."

8. **No discrete islands found (the registered half of C33).** "On the 9B pilot's prompt-side map, with each source's mean removed, the registered clustering test found no stable clusters: we did not find discrete archetype islands at this resolution." Not "the space is a continuum", which the test does not establish without a power check.

## 4. Results to present only as pilot or exploratory

- **C32, the two memories:** "In a five-persona first look on the 27B, rare names travelled with the attention memory over the prompt and kinds with the running memory. Stage 2 tests this on 12 more personas." The familiarity framing waits for stage 2. That stage should control the name's distance from the span end, which is confounded with familiarity in stage 1.
- **C4,** virtual tokens on the 2B. **C23,** spell anatomy.
- **C19 and C6,** intrinsic dimension: "a local estimator gives about 10 on the prompt side and about 7 on the reply side", with a text-embedding null added before any claim about persona space.
- **C24,** the named axes: the team's reading, with source shares shown beside each axis.
- **C33's poles:** exploratory, and the count should not be presented. Stability without a null is not evidence: W6 shows shuffled words reach it.
- **C22:** the gods' fame effect, as a top-bin effect.
- **C20 for people only,** with the weak-baseline caveat.
- **C28,** the word tables against the axes.
- **C29:** only after controlling for occupation, with the birth year in the prompt stated.
- **C26's "mouth not soul",** until W2c runs.
- **C35's timescales,** as stand-in estimates.
- **The valley pilot:** register hysteresis.
- **S3's T2 by source.**
- **Phase 0's regions and the "Stability" reading of PC1.**
- **C11's cross-family prior,** with the text-against-text caveat.

Not to be presented as findings: **C25** (needs the centring fix and a rerun), **C7** as worded, and **C20 for gods**.

---

## 5. Errors and inconsistencies between files

1. **Stale ledger header.** `paper.md` line 22 says "As of 27 November nothing has been run on the 27B, so every 'supported' row below is pilot evidence". C2 and C32 rest on 27B X0 stage 1, and C26 to C28, C31, C34 and C35 are 27B weights.
2. **C20 / R2 test (b) for gods.** PREREG: "both directions, top-1 and top-5 … passes if the 9B beats the better embedding on top-1". `r2_results.json` shows description→name with the model at 4.05% and Qwen3-Embedding-0.6B at 4.34%: the model loses. The findings table reports the model's description→name figure but only the name→description text baseline, and declares a pass. The name→description margin is 13 personas of 1,727, untested.
3. **C25 centring.** `r2_extra.py` centres names and descriptions on their joint mean before the PCA and the cosine (lines 33, 63 and 64). R2's own findings call the same choice a flaw for the across-question analysis ("let the question offset swamp persona differences") and fixed it there. The registered test (b) uses the same joint centre, which may also understate the model.
4. **C7 quotes one cell.** "A minority (0.30 prompt side, 0.21 reply side)" is the gods–roles cell. People–roles is 0.65 and 0.63 (R1 table).
5. **C32's terms.**
   - The ledger calls D4b the compact memory, but "both together" is D4ac = D4a + D4c, and the project's definition of compact memory (the recurrent state) is D4a, which keeps 0.33 alone.
   - "Registered before judging" is true, but the README says the prediction came from "the lead's reading of stage 1's unjudged word counts", which match the judge on 97 of 100 cells.
   - The registration expected intervals of about ±0.15 with 5 personas. The observed intervals are about ±0.35.
6. **C3 and RESULTS.md's summary.** "Falls from 0.88 to 0.12 by turn 6": 0.88 is the kept-on arm at turn 6, not a value before removal.
7. **C6** says "7 to 8"; the sources give 7.2 (S4) and 6.2 to 7.0 (phase 0).
8. **C1's status** cites "2B". No 2B vector arm exists. The second model is the Qwen 3 32B valley pilot.
9. **C34** drops the basis sensitivity: the output basis gives 66 copying heads, 33 below layer 35 (W4 Sensitivities).
10. **Name counts.** C21 mixes case-folded (129) and exact-case (149, 142, 245) counts. R2 says "2,201 distinct names" in one place and 2,197 in another (exact against case-folded; both verified).
11. **R2's two people figures disagree.** Knowledge at scale gives rank-first 8.7% for people (4.75% for gods). Test (b) gives name→description 7.4% (4.8%). Both are "the real name finds its own description". The difference (centring or candidate pool) is not explained.
12. **Claims cite the interpretation document as evidence** (C23, C24, C25). Claims should cite primary files; C23's numbers are in `experiments/steer/RESULTS.md`.
13. **W6 is missing from the ledger,** although it is a registered 27B result that bears directly on C33.
14. **X2's pre-registration has no null model** for the archetype census (no shuffle, Gaussian or planted-structure control was found by grep), although W6 found that its own registered rules are met by surface features and by shuffled words. Add W6's template-preserving null, a text-embedding map of the same prompts, and a planted-cluster power check before X2 runs.
15. **S1 rule 3 was clarified after the first numbers.** On the last prompt token, "known" went from 60% and 6% to 90% and 72%. In S4 the pantheon's known share went from 44% to 83%. Both readings are reported, which is good, but any "known" percentage depends on a post-hoc rule. The rank test is the one to present.

---

## 6. What would most strengthen the presentation (no new spend implied)

- **Rerun C25's sweep and test (b)** with each condition centred on its own mean. This is free, local and on existing data.
- **Run a text-embedding null** (TwoNN, poles and clustering on embeddings of the same prompts) for C19 and C33. Use at least one large embedding model as the C20 rival. Report McNemar tests for the identification gaps.
- **C29:** regress the axes on birth year and gender with occupation as a covariate, and say that the year is in the prompt.
- **C26:** run the same layer census for a control group of non-identity words.
- **X0 stage 2:** record each name's distance from the span end beside its token count, so familiarity can be separated from position.
- **Judge:** a blind human audit of about 100 T1 labels, stratified by cell, before any judged claim goes public. That is the cheapest guard against the same-family judge.
