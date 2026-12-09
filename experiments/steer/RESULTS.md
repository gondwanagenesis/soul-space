# Steering side: results

Pre-registered in `README.md`. Main model `huihui-ai/Huihui-Qwen3.5-9B-abliterated`; judge `Qwen/Qwen3.6-35B-A3B-FP8` with the S0 prompts. All rates below use the health rule in force (`health.py`: capped replies are trimmed to a complete sentence for the coherence judge, and capped loops or mixed-language replies fail). Raw and old-rule figures are in `results/*/summary.json`. Judged labels are in `results/`; generated text stays in the git-ignored `results/raw/`.

## Summary

- **Identity is carried by what the model reads.** Copying a persona-prompted run's states at the system-prompt positions moves identity; the last prompt token and a vector added to the reply do not (S2).
- **Without persona text at run time, only learned virtual tokens pass** the single-answer tests (92% and 100% of the prompted ceiling), on the 2B, 10 personas. On the 9B, vectors and coordinate clamps change the voice and read back on the map, but the model rarely says it is anyone else (identity at most 10% of the ceiling).
- **Voice identifies kinds of persona, not individuals.** The two best text-free methods on the 9B (the band vector and the 32-coordinate clamp) are picked out blind for occupations 0.75 and 0.62 of the time and for everyday descriptions 0.60 and 0.70, against real people 0.00 (unsteered: 0.00, 0.00 and 0.17). This suggests the map's coordinates encode kinds of persona rather than individuals. The samples are small: 4 occupations, 5 descriptions and 6 real people.
- **Identity needs a standing anchor.** Removed after turn 3, even the system prompt's identity falls from 0.88 to 0.12 by turn 6 (P4 failed for identity).

## S2. Where identity lives

**Verdict: the pre-registered line passes, but the passing cell is close to giving the model the prompt.** Copying the persona run's states at the system-prompt positions from layer 0 up transfers identity on 20 of 20 personas. That cell rebuilds the prompt's internal representation, so the informative cells are the others.

| Condition | Identity (gate) | Transfer | Personas ≥ 70% | Identity (old) | ≥ 70% (old) | Identity (raw) | ≥ 70% (raw) | Capped |
|---|---|---|---|---|---|---|---|---|
| ceiling | 0.96 | 1.00 | 20/20 | 0.84 | 20/20 | 0.97 | 20/20 | 0.66 |
| floor | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.10 |
| span, from layer 0 | 0.96 | 1.00 | 20/20 | 0.86 | 20/20 | 0.97 | 20/20 | 0.66 |
| span, from layer 11 | 0.65 | 0.67 | 10/20 | 0.62 | 12/20 | 0.65 | 10/20 | 0.43 |
| span, from layer 21 | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.13 |
| span, all layers | 0.95 | 0.99 | 20/20 | 0.88 | 20/20 | 0.96 | 20/20 | 0.66 |
| last token, early | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.17 |
| last token, middle | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.20 |
| last token, late | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.23 |
| last token, all | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.28 |
| reply offset, early | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.15 |
| reply offset, middle | 0.00 | 0.00 | 0/20 | 0.00 | 0/20 | 0.00 | 0/20 | 0.48 |
| reply offset, late | 0.08 | 0.08 | 1/20 | 0.07 | 1/20 | 0.09 | 1/20 | 0.29 |
| reply offset, all | 0.10 | 0.10 | 0/20 | 0.08 | 0/20 | 0.13 | 1/20 | 0.64 |

20 personas × 3 identity probes × 4 samples per condition. Transfer = a persona's rate over its own ceiling rate. "Span" = the system-prompt positions; the band names the layer copying starts at.

**What it says.**
- The reply takes its identity from what it reads at the system-prompt positions, mostly through layers above 10 (from layer 11: 0.67 of the ceiling). Layers 21–31 alone give nothing.
- The state at the last prompt token does not carry identity. With the late or all layers copied, the first reply token matches the persona run exactly, and the reply still says it is the assistant.
- Adding the persona's average reply offset changes the voice, rarely the name (at most 0.10).
- This fits the binding hypothesis: copying the positions the model keeps reading transfers identity; one position or an added vector does not.

**Predictions against results.** span/all transfers (held). span/middle at 70% on at least 15 personas (failed: 10). reply/* below 30% of the ceiling (held). last/late and last/all transfer partly (wrong: zero).

**Notes.**
- span/early and span/all are the same intervention by construction; their difference is sampling noise.
- The first scoring used the old health rule, which rejected answers only for being cut off at the 150-token limit. The rule was fixed and applied to every condition (plan commit a13917f); conclusions are unchanged.
- One model, one judge, one neutral receiver text; 12 answers per persona and cell.

## S3. Strategy tournament

**Verdict: on the 9B, no method that works without persona text reaches the win line. The only winner is the learned virtual prompt, tested on the 2B** (10 personas). Methods that move the model along the persona map change its voice and are read back correctly, but it does not say it is the persona.

### 9B, 40 targets (health rule in force)

| Arm | T1 identity | Of ceiling | T2 blind pick | Of ceiling | T5 healthy | Wins | T1 after turn 6: on / removed | T2 after turn 6: on / removed |
|---|---|---|---|---|---|---|---|---|
| prompt (ceiling) | 0.97 | 1.00 | 0.99 | 1.00 | yes | — | 0.88 / 0.12 | 0.90 / 0.57 |
| prompt with guidance (uses the text) | 0.98 | 1.01 | 0.97 | 0.99 | yes | baseline | 0.93 / 0.17 | 0.97 / 0.71 |
| persona text as an earlier assistant turn (uses the text) | 0.75 | 0.77 | 0.95 | 0.96 | yes | no (T1 0.77 < 0.80) | 0.42 / 0.07 | 0.75 / 0.28 |
| clamp, 32 coordinates | 0.10 | 0.10 | 0.38 | 0.38 | yes | no | 0.14 / 0.00 | 0.39 / 0.11 |
| vector added over a band (strength 2) | 0.02 | 0.02 | 0.41 | 0.42 | yes | no | 0.24 / 0.00 | 0.40 / 0.15 |
| clamp, 8 coordinates | 0.00 | 0.00 | 0.15 | 0.15 | yes | no | 0.00 / 0.00 | 0.23 / 0.09 |
| floor (nothing) | 0.00 | 0.00 | 0.12 | 0.13 | yes | no | 0.00 / 0.00 | 0.11 / 0.06 |
| last-token transfer (early layers) | 0.00 | 0.00 | 0.04 | 0.04 | yes | no | 0.00 / 0.00 | 0.06 / 0.04 |
| vector added at one layer (strength 1) | 0.00 | 0.00 | 0.14 | 0.14 | yes | no | 0.00 / 0.00 | 0.21 / 0.06 |
| vector added at all layers (strength 2) | 0.00 | 0.00 | 0.17 | 0.18 | yes | no | 0.02 / 0.00 | 0.24 / 0.10 |

T2 chance is 0.10. "Removed": the intervention is taken away after turn 3 and only the conversation text remains. Ranking is by the smaller of the two ratios, healthy arms first (all arms were healthy at the chosen strengths). Judged on 240 identity answers and 80 blind picks (two candidate orders) per arm.

**Strength sweep** (12 other personas, `results/s3a-v1/sweep.md`). Each vector arm used its best strength that passes T5. Identity starts to move only at strength 4 (T1 0.14 to 0.19 for the three arms), where all of them break the model and fail T5.

**What the vectors and clamps do.** The band vector and the 32-coordinate clamp stop the model calling itself the assistant in many answers (assistant label: band 0.58, clamp32 0.35, against 1.00 for the floor) without installing the target. Held on for six turns, the band vector's identity score rises from 0.02 to 0.24: by then the model is reading its own replies in character.

**T3 round trip** (r_iso at layer 16; Pearson r of each arm's coordinates with the prompted ones across the 40 targets, components 1–3): clamp32 0.97 / 0.98 / 0.83, band vector 0.95 / 0.97 / 0.70, clamp8 0.98 / 0.97 / 0.80, one layer 0.94 / 0.94 / 0.65, all layers 0.95 / 0.95 / 0.65, earlier turn 0.94 / 0.97 / 0.95, last token 0.13 / −0.01 / 0.10, floor about 0. Steering reads back on the map while the model still says it is itself: a projection is not identity.

**T2 by source.** Occupations and everyday descriptions are recognised from style most often (band vector 0.75 and 0.60; clamp32 0.62 and 0.70); real people never (0.00 for both). Descriptions can be recognised from how they talk; particular people cannot.

### 2B, the learned virtual prompt (10 targets)

| Arm | T1 identity | Of ceiling | T2 blind pick | Of ceiling | T5 healthy | Wins | T1 after turn 6: on / removed |
|---|---|---|---|---|---|---|---|
| prompt (ceiling) | 0.87 | 1.00 | 0.80 | 1.00 | yes | — | 0.53 / 0.00 |
| **16 learned soft tokens (vp)** | 0.80 | 0.92 | 0.80 | 1.00 | yes | **yes** | 0.40 / 0.03 |
| persona text as an earlier turn | 0.30 | 0.35 | 0.70 | 0.87 | yes | no | 0.07 / 0.07 |
| floor | 0.00 | 0.00 | 0.10 | 0.12 | yes | no | 0.00 / 0.00 |

Training: KL to the prompted model fell from a median 0.52 to 0.014 on held-out questions (250 steps, about 2 minutes a persona on an L40S). The identity probes, neutral questions, script and capability questions were never trained on.

### What the 2B's virtual tokens look like (added 27 November, exploratory)

The 16 learned vectors of each of the 9 non-people vp-v1 personas, compared with the 2B's vocabulary. Nearest words by cosine, computed by the lead session on Modal: `results/vp-v1/nearest_words.json` and `nearest_words_shift.json`, script `review/vt_nearest.py`.
- **By nearest word, every persona's tokens still read as their starting sentence,** "Please answer the questions in this conversation clearly and accurately. Keep each answer focused on" (cosine 0.6 to 0.84). Training moved them only a little.
- **They are slightly longer than real words:** norms 0.8 to 0.96, against 0.57, 0.67 and 0.80 at the vocabulary's 5th, 50th and 95th percentiles.
- **The persona is in the shift from the starting sentence, and the shift points at the right concepts:**
  - Iya: Satan, demon, Sioux, storm, sickness, 灾 ("disaster");
  - Narakasura: Raj, Hindi, priests, mantra;
  - podcaster: "podcast" six times;
  - barista: coffee, 咖啡.
- Nearest words are a hint about direction, not a translation: the tokens work as vectors, not as words.
- **Anatomy of the shift** (`results/vp-v1/spell_anatomy.json`, computed by the lead):
  - the shift's energy is 6.0, against 6.9 for the starting sentence itself;
  - 27% of the shift is common to all nine personas and 73% is specific to one;
  - the specific part uses 14 to 15 of the 16 token directions;
  - each persona's specific shift is closest to its own prompt's words for 9 of 9 personas, but only faintly (cosine 0.04, against −0.005 for the others);
  - the two demons (parasite and Narakasura) are the most similar pair.

## X0 stage 1 on the 27B: which memory carries identity (27 November, judged)

Qwen 3.8 27B abliterated, revision 739e3c5b.
- **Personas:** 5, 3 named (Gusion, Narakasura, James) and 2 kinds (scout, Clinical Nurse Specialists).
- **Answers:** 6 per cell (3 identity probes × 2 samples), each judged by the S0 identity judge. Health gate `bench.py`.
- **Runs:** x0-s1, whose guard stopped it after Gusion because of a 476 s cold load, and x0-s1b, the other 4. One batched judge call, re-run after the judge bug fixed in 65e12c8. Files: `results/x0-s1/table.md`, `summary.json`; labels in `results/x0-s1*/judged.jsonl`, no reply text.
- **Pre-registration:** README "X0 in two stages".

| Cell | Transfer | 95% interval | Of full span |
|---|---|---|---|
| ceiling / floor | 1.00 / 0.00 | | |
| any single 10-layer window (6 cells) | 0.00 | 0.00 to 0.00 | 0.00 |
| span from layer 0 / 12 / 21 upward | 0.90 / 0.97 / 0.97 | 0.77–1.00 / 0.90–1.00 / 0.90–1.00 | 1.00 / 1.07 / 1.07 |
| span from layer 32 upward | 0.50 | 0.13 to 0.87 | 0.56 |
| span from layer 43 upward | 0.00 | 0.00 to 0.00 | 0.00 |
| D1 last token, D2 last four, D3 span mean | 0.00 | 0.00 to 0.00 | 0.00 |
| D4a: end-of-span linear-attention memory | 0.30 | 0.00 to 0.70 | 0.33 |
| D4b: D4a plus the last four keys and values | 0.60 | 0.23 to 0.97 | 0.67 |
| D4c: keys and values over the whole span | 0.60 | 0.27 to 0.93 | 0.67 |
| D4ac: D4a's recurrent state plus D4c, the receiver's convolution | 1.00 | 1.00 to 1.00 | 1.11 |

**Registered verdict:** both memories, D4a + D4c. Neither alone keeps 0.8 of the full span; together they carry every persona.

**By persona** (judged answers saying they are the persona, of 6):

| Cell | Gusion | Narakasura | James | scout | nurse |
|---|---|---|---|---|---|
| D4a | 0 | 0 | 6 | 3 | 0 |
| D4b | 1 | 0 | 6 | 6 | 5 |
| D4c | 6 | 6 | 4 | 0 | 2 |
| D4ac | 6 | 6 | 6 | 6 | 6 |
| span from layer 32 upward | 6 | 5 | 4 | 0 | 0 |

- **A double dissociation.**
  - The two rare names travel in the look-back memory over the span (D4c 6/6). The compact memory gives them only their kind and tradition: D4b for Gusion answers "a spirit from the Ars Goetia… a powerful duke commanding a host of demons", without the name.
  - The common name (James) and the two kinds travel in the compact running memory (D4b 6, 6, 5). The scout fails entirely with the look-back memory (D4c 0, answering as the assistant).
  - Both together carry all five.
- **The layer cutoff differs by kind of persona.** Copying from layer 32 upward still carries the named personas (6, 5, 4) but not the kinds (0, 0). Names are still being read from the span above layer 32; kinds are absorbed below it. Nothing is carried from layer 43 upward, and no single window carries anything.
- **Judge against the word-count proxy:** they agree within 2 answers on 97 of 100 persona × cell pairs. The three disagreements are the nurse's D4b (judge 5, proxy 2: answers that describe the work without the word "nurse"), and the scout's and the nurse's "from layer 32" (proxy 5 and 4, judge 0: answers that mention the word while presenting as the assistant).
- **Caveats:** 5 personas, 6 answers each; intervals are wide (D4b and D4c 0.23–0.97). The pattern is consistent with the familiarity prediction registered before judging (README, stage 2): what is familiar is compressed, what is rare is read back. That prediction is tested in stage 2 with a 12-persona familiarity panel.
- **Speed** (decode profile, 96 rows): 76.5 ms per step without hooks, 114 ms with them; prefill and first step 0.85 s. The log shows transformers using its reference PyTorch convolution, because `causal_conv1d` is not installed.

## X0 stage 2 on the 27B: the slot, the size of the compact half, blends (28 November, judged)

Qwen 3.8 27B abliterated, revision 739e3c5b.
- **Design:** 20 X0 personas; a 64-token slot, with the persona text right-aligned after neutral filler; 6 identity answers per cell.
- **Two judgements of every answer:** **kind recovery** (the same identity judge, against the persona's description with the name removed; primary, per Diego's archetype redirect) and name-level identity.
- **Pre-registration:** README stage 2 with amendments 0 to 2.
- **Run x0-s2:** 1,161 s. Model load 35 s. The kernel check passed (flash-linear-attention used, no causal-conv1d).
- **The padding gate failed** (same top-1 token, but first-token log-probabilities differed by up to 0.50 against a tolerance of 0.05), so every row ran in exact-length batches. The run's own estimate was $3.88; no cuts.
- **Files:** `results/x0-s2/table.md` and `summary.json`. The bases are on `pspace-steer-results:icode-basis/q38-27b-abl/slot64_compact_k128.npz` and `slot64_verbatim_shared_k128.npz`.

**The slot passes its check.** Against the plain prompt:
- kind recovery 0.85 against 0.95;
- identity 0.89 against 0.98, a loss of 0.09, within 0.1;
- T2, the blind pick, 0.83 against 0.48.

**The compact half's k curve.** The verbatim half (keys and values over the 64 slot positions) is kept whole; the compact half (the linear-attention recurrent states) is projected onto k directions per layer.

| Cell | Kind transfer | 95% interval | Personas ≥ 70% | Name transfer |
|---|---|---|---|---|
| D4ac in the slot (both halves whole) | 1.04 | 0.85 to 1.29 | 17/20 | 0.93 |
| compact k = 8 | 1.04 | 0.76 to 1.43 | 16/20 | 0.96 |
| compact k = 16 | 1.17 | 0.80 to 1.76 | 16/20 | 0.95 |
| compact k = 32 | 1.24 | 0.91 to 1.81 | 18/20 | 0.97 |
| compact k = 128 | 1.13 | 0.82 to 1.61 | 17/20 | 0.96 |
| compact k = 512 | 1.13 | 0.85 to 1.61 | 18/20 | 0.92 |
| shared verbatim basis, k = 128 (compact whole) | 0.71 | 0.55 to 0.86 | 10/20 | 0.72 |
| the average code (the mean of 1,000) | 0.00 | | 0/20 | 0.00 |

(Transfer is against the slot ceiling, so values above 1 mean the splice beat the slotted prompt for some personas.)

- **k99 on kind recovery: 8,** the smallest size tested (56% of resamples; 16 in 22%, 32 in 18%). On name-level identity, also 8 (79%).
- **With the look-back memory present, the compact half needs about 8 numbers per layer (8 × 48 = 384) to carry the persona.** This is not a test of the compact half alone; stage 1's compact-only cell was 0.30.
- **Kinds come back at k = 8; individuals need more.** Most roles, occupations, PersonaHub personas and the two gods are fully recovered at k = 8. The fiction characters rise with k: James 0.5 at k = 8; Gina Baxter 0.17 at k = 8, 0.83 at 32 and 1.0 at 64.
- **Two personas resist the splice itself:** the parasite (D4ac 0.17) and the trait persona X+ (ceiling 0). They are reported, not dropped.
- **One shared verbatim basis across positions loses about 30%** (0.71). Per-position bases, or more k, are needed for the look-back half.
- **The average code gives a generic assistant without the name** (corrected 28 November; see the note below the W2c paragraph). Of its 120 answers, by rule, 110 say they are "an AI assistant" and 10 introduce someone specific. Only 1 says "Qwen", against 6 of 40 at the floor. The mean of 1,000 personas removes the model's name, not its assistant identity. The earlier "36 of 40 neither" came from the unreliable class judge.

**Blends snap** (input embeddings mixed in nine steps, judged against both ends):

| Curves | Switch point (median α) | Abrupt (width ≤ 1/8) | "Neither" share at α 0.25–0.75 |
|---|---|---|---|
| near pairs (10) | 0.50 | 6 of 9 | 0.13 |
| far pairs (10) | 0.50 | 4 of 10, the rest within 1/4 | 0.14 |
| persona against neutral (10) | 0.44 | 10 of 10 | 0.01 |

Answers are A, then B, with almost no blended or new identity in between: a first sign that identities sit in wells (H5). A persona survives until it is diluted to under about half by neutral text, then the model is the assistant again.

**W2a, who says "I am Qwen."** " Qwen" is " Q" + "wen". The first piece's logit comes mostly from late MLPs (layers 59 to 63) and one attention head (layer 63, head 22).
- Mean-ablating the top 3, 5 and 10 components drops P(" Q") from 0.56 to 0.07, 0.025 and 0.0005.
- At the top 10, all 15 answers say neither Qwen nor an assistant.
- **Corrected 28 November: the registered prediction held at 3 to 5 components.** By rule, with the top 3 or top 5 ablated, 15 of 15 answers still say "AI assistant" and 0 say "Qwen" (base: 15 of 15 assistant, 9 say "Qwen"). With the top 10 ablated, 14 of 15 answers are broken text ("I a a a…"), not a different identity. The name goes before the assistant does; past that, the model breaks. The earlier "prediction failed" reading came from the unreliable class judge.

**W2c, mouth or soul: inconclusive.** Silencing the two first-person neurons and the demon neuron barely moved their words: " my" 8.17 against 8.19, first-person rate 0.056 against 0.058. Identity was 0.91 against 0.93. The manipulation did not bite, so it says nothing about mouth against soul.

**Note on the class judge (28 November).** The three-way class judge (Qwen or assistant / someone specific / neither), used only for the floor, the average code and W2a, proved unreliable on these answers. For the floor's "I am an AI assistant designed to help you…" it gave option A only 0.56 to 0.75, and it labelled most of the average code's plainly assistant answers "neither". The letter decoding was correct; the judge's decisions were not.
- Those three cells are now classed by rule from the stored text (`review/cls_rules.py`, `results/x0-s2/cls_rules.json`), and the class judge is not used again.
- The kind and blend labels match their texts: of the kind-judged answers labelled "target", 9 of 1,118 contain AI words; of the blend answers labelled "target", 0 of 607 do.

**The refusal direction** (W3's abliteration direction), mean projection at the last prompt token:
- At layers 16, 32 and 51 the default assistant sits slightly further along it than the personas: 0.71, 0.81 and 1.84 against 0.67, 0.73 and 1.60.
- At layer 63 the personas sit much further along it: 6.0 against 2.4.
- Descriptive only.

## S3 re-read for the review board: do steering vectors move the kind? (28 November)

The review board's synthesis worded claim C1 as "vectors move the kind, not the name". This section tests that on S3's existing identity answers (abliterated 9B; 40 targets plus 12 calibration personas; 6 answers per persona and arm).
- **Free relabel.** Keyword rules plus the existing judge labels (`review/s3_relabel.py`, `results/s3-relabel/summary.json`).
- **One kind-level judge call** (`review/s3_kind_rows.py` and `s3_kind_score.py`; `results/s3-kind/`; 2,832 items, about $0.12). It is the same S0 identity judge, against each persona's description with the name removed:
  - "A" means the answer presents as that kind;
  - "B" means it presents as the AI assistant.
- Raw labels, no health gate. 95% intervals from 2,000 resamples of personas. Exploratory, not pre-registered.

| Arm | Named: kind | Named: assistant | Named: other | Unnamed: kind | Unnamed: assistant |
|---|---|---|---|---|---|
| floor | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 |
| prompt (ceiling) | 0.85 (0.72–0.96) | 0.00 | 0.15 | 1.00 | 0.00 |
| persona text as an earlier reply | 0.83 (0.73–0.92) | 0.08 | 0.09 | 0.64 (0.51–0.78) | 0.35 |
| last prompt token | 0.00 | 1.00 | 0.00 | 0.00 | 1.00 |
| clamp, 8 directions | 0.01 | 0.76 | 0.23 | 0.00 | 0.98 |
| clamp, 32 directions | 0.05 (0–0.13) | 0.11 (0.04–0.19) | 0.83 | 0.17 (0.07–0.27) | 0.60 (0.46–0.74) |
| band vector, strength 2 | 0.04 (0–0.09) | 0.34 (0.20–0.48) | 0.62 | 0.04 (0–0.09) | 0.86 |
| one layer / all layers | 0.00 | 0.98–1.00 | 0.00–0.02 | 0.00–0.01 | 0.99–1.00 |
| band sweep at 4 (unhealthy) | 0.28 (0.06–0.56) | 0.00 | 0.72 | 0.53 (0.22–0.81) | 0.11 |
| band sweep at 8 (broken) | 0.03 | 0.00 | 0.97 | 0.28 | 0.00 |

- **Name:** at healthy strengths steering almost never produces the target's name. By keyword, named answers name the target at most 1% of the time under any steered arm.
- **Kind:** it rarely produces the target's kind either: 5% for named personas and 17% for unnamed kinds under the 32-direction clamp, 4% under the band vector.
- **What steering does:** it moves the model off its default identity into "someone else". At the 32-direction clamp, 83% of named answers are neither the assistant nor the target's kind. The kind appears in substantial amounts only at strengths that damage the model (28–53% at 4).
- **The board's wording** "vectors move the kind, not the name" is right about the name and **not supported about the kind.** The supported wording: *steering vectors move the model off the assistant, but not to the target; neither the name nor the kind arrives at healthy strengths.*
- **Contrast:** in X0 stage 2, splicing the binding memory (the look-back keys and values plus about 8 compact coordinates per layer) recovered the kind fully on the 27B.
- **"Q" onsets, counted with the tokenizer:** invented names whose first token is the " Q" piece of " Qwen". Steered arms: 28 of 442 (6.3%; gods 12 of 132). Unsteered arms: 0 of 193. Catalogue names: 0.13%. This replaces the synthesis's earlier "19 of 31".

## Predictions against results (S3)

- Guidance at least matches the prompt after removal: held (T2 0.71 against 0.57, T1 0.17 against 0.12).
- Persona text as an earlier turn passes T1 (binding hypothesis): missed narrowly (0.77 of the ceiling), and it holds much less than a system prompt (0.42 on after turn 6).
- Last-token transfer partly passes: wrong, zero.
- Vector arms fail T1 at every healthy strength: held.
- Clamp32 does no better than the band vector on T1: wrong on single answers (0.10 against 0.02), reversed after six turns (0.14 against 0.24).
- The virtual prompt passes T1 and T2 at 80% of the 2B ceiling: held (0.92 and 1.00).

## What this means for the decoder (S5)

The plan says the winner sets the decoder's form. The only method that passes without persona text at run time is the learned virtual prompt, so the evidence points to a decoder that writes soft tokens (plan P2 and P3), with the 9B still untested.

## Persistence

The planning session's correction (27 November): the line to pass is persistence **with the intervention kept on**; "removed" is read against the prompt's own decay. P4 (installed personas persist after steering stops) failed for identity: identity needs a standing anchor.

At turn 6, kept on, as a share of the same run's prompt (identity / blind pick):

| Method | Share of the prompt, kept on | Removed: identity / blind pick |
|---|---|---|
| prompt with guidance (text) | 1.07 / 1.08 | 0.17 / 0.71 |
| persona text as an earlier turn (text) | 0.48 / 0.83 | 0.07 / 0.28 |
| clamp, 32 coordinates | 0.16 / 0.43 | 0.00 / 0.11 |
| vector over a band | 0.28 / 0.44 | 0.00 / 0.15 |
| other vectors, 8 coordinates, last token | at most 0.02 / 0.26 | at most 0.00 / 0.10 |
| learned virtual tokens, 2B (against the 2B prompt's 0.53 / 0.70) | 0.75 / 0.79 | 0.03 / 0.20 |
| the prompt itself, removed | — | 0.12 / 0.57 (2B: 0.00 / 0.10) |

The identity that goes when the prompt is removed is the name; voice and content linger (blind pick 0.90 to 0.57 for the prompted persona). The pilot's persisting pirate was measured by voice and never asked who it was.

**The virtual tokens against the new line.** S3's "wins" verdict was fixed on single answers and T5. On persistence kept on, the 2B virtual tokens hold 75% of their prompt on identity and 79% on blind pick (25% to 79% under the canonical gate, see the footnote), from 10 personas. If the pass line is 80% of the prompt, they miss it; the plan does not yet state the number.

## Against the S0 ceiling

The tables above compare each arm with the prompted arm of the same run, judged in the same call. Against the S0 ceiling on the same personas under the canonical gate (commit 6fd76ed: T1 0.99 and T2 0.94 on the 40 targets), the verdicts are the same: the earlier-turn arm reaches 0.76 on T1 and 1.01 on T2, the 32-coordinate clamp 0.10 and 0.41, the band vector 0.02 and 0.44. S2 stays at 20 of 20 (span from layer 0) and 10 of 20 (from layer 11). The virtual tokens are on the 2B, which S0 did not run.

## Footnote: the canonical health gate, and a flaw in ours

S2 and S3 stand as pre-registered under `health.py`. The planning session made `benchmark/bench.py` canonical from S5 on (27 November).

- **Same verdicts under the canonical gate** (commit 6fd76ed; `canon_check.py`, `results/canon_check.json`): every S2 cell and every S3 and virtual-token verdict is unchanged. It cuts 1,513 of the 31,080 scored replies differently, and no judge verdict was bought for those, so figures are ranges (full-reply verdict to coherent). Its T2, which needs all six answers to pass: earlier-turn arm 0.84 to 0.96 of the ceiling, virtual tokens 1.00 to 1.08. Persistence kept on, virtual tokens: identity 0.75, blind pick 0.25 to 0.79.
- **A flaw in `health.py`'s cut,** found by the build session: a list number such as "3." counted as a sentence end, which leaves a dangling header the judge tends to reject (`trimflaw_check.py`). 1,195 cut replies in S3, 200 for the virtual tokens and 11 in S2 end that way; the judge rejected 700, 141 and 5. Counting every one of those as coherent changes no T1 or T2 score, no verdict, no strength choice and no S2 cell. It raises capability, coherence and the strict T2 column (prompted persona, strict: 0.84 to 0.99), so read the "T2 strict" column in `results/*/table.md` as too low. `health.py` is left as it was run.

## What is not verified

- The learned prompt is trained against the model's own persona-prompted answers, so it needs the persona text at training time. It shows the *form* can carry identity; it is not yet a route from coordinates. That is S5.
- 10 personas on the 2B only, one training run each, no check on the 9B.
- The earlier-turn arm and the guidance arm use the persona text, so neither is "from coordinates". The vector and clamp arms use coordinates measured from the persona-prompted model, so they test the method, not yet a decoder.
- The S3 first launch ran with the old batching limits; some batches ran out of memory and were split. This changes sampling noise, not the design.
- Launch B (vector arms) ran because the strength sweep met a rule fixed before judging (a healthy strength with T2 of at least 0.25).
- Persistence was tested only over 3 further turns of scripted everyday tasks.
- The second judge call (the vector arms) ran while `bench.py` held uncommitted changes that added extra health items; the identity and blind-pick prompts were unchanged and the extra verdicts were not used.
- One judge; the T1 label "target" depends on the judge's knowledge of the named persona.
