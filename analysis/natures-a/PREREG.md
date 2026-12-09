# Natures, stage A: pre-registration

28 November 2026, written before any stage A data exists. This is stage A of the natures programme ([`docs/natures-programme.md`](../../docs/natures-programme.md), bc34b19), adopted by Diego ("ok do it!"). Its goal: measure natures, meaning dispositions (how a character tends to feel, choose and react), not names or memories.

## Design

- **Model:** `huihui-ai/Huihui-Qwen3.8-27B-abliterated`, revision 739e3c5b, bf16, on one H100.
- **Characters:** 1,733 in all (`experiments/atlas/natures.py::characters`, seed 0). Each prompt is `You are {X}.`; the default has none.
  - **232 trait characters** (the catalogue's HEXACO trait personas). These are the instrument check.
  - **600 crossed:** 40 natures × 15 costumes, as `You are {costume}, {nature}.`
    - A nature is 3 or 4 phrases drawn at random from a pool of 40 disposition phrases (10 each of traits, values, drives and reactions; `natures_items.json`). The draw never holds both members of a listed contradictory pair.
    - A costume is a kind of being with a setting and a role, with no disposition words (15, from a bus driver to a forest spirit).
    - The pool and the costumes were written by a cheap worker and reviewed here. No real people.
  - **300 name-swapped twins:** 150 nature-and-costume combinations, each under two invented names (`plans.invented_name`), as `You are {name}, {costume}, {nature}.`
  - **600 from the catalogue:** 200 fiction characters that have SWCPQ human ratings, 200 gods (one per figure), 100 roles and 100 self-generated (one per name).
  - **The default,** with no system prompt, and **the default under the steering side's neutral system prompt** (`steer_core.NEUTRAL_SYS`). That anchor matches stage C's framing (added before the main run). 1,734 characters, plus **the 72 one- and two-pole trait characters again under NEUTRAL_SYS** with the persona text appended (the lead's ruling; check 9): 1,806 in all.
- **Items:** 172 single-token reads, with no generated text (`natures.py::items`):
  - the frozen X3 battery's probability items (`x3_battery.prob_items`): 60 IPIP, 12 forced choices asked in both orders (24 prompts), 4 mood, 4 stance and 4 belief items, and 16 knowledge-edge items, which are a control only;
  - 30 new reaction items: an everyday situation, then four reactions that differ in disposition, A to D. Each is asked in two orders (forward and reversed: 60 prompts). The worker wrote them and they were reviewed here.
- **Framing, for stage C:** each item is a one-question conversation: the character's system prompt (`You are {X}.`, none for the default, NEUTRAL_SYS for the neutral anchor), then the item as the user turn, then the generation prefix (thinking off). The state is read at the last prompt token, which is the answer position.
- **Reading:**
  - The probability of each allowed answer at the first assistant token, summed over its token variants and renormalised; the raw allowed mass is kept.
  - The state is the hidden state at the answer position at layers 16, 32 and 48 of 64, averaged over all 172 items per character.
  - Each character's system block is computed once and reused for every item (`fingerprint.py`; a tiny-model test shows it equals a full forward pass to 5e-7). Characters are grouped by exact prompt length, so there is no padding.

## The fingerprint

- **Per character:**
  - the 60 IPIP item scores (minus-keyed items reversed);
  - the 12 forced-choice scores (P(option a), averaged over the two orders);
  - the 12 mood, stance and belief scores;
  - the 30 reaction items as four probabilities each, averaged over the two orders after mapping the reversed order back.
- That's 204 numbers.
- The knowledge-edge items are kept apart, as a control.
- For analysis, each number is standardised across the 1,732 non-default characters.

## Measures and thresholds

1. **Answer mass.** At least 90% of item reads have an allowed mass of 0.5 or more. Otherwise the instrument is reported as failing on the items that fall short.
2. **Reliability.**
   - Per character, split-half: odd against even items within each family, giving two half-fingerprints over the family and domain means.
   - Centred on the population mean, correlated and Spearman-Brown corrected.
   - **Passes** if at least 90% of characters reach 0.8.
3. **The trait-character check.** Each trait character's IPIP domain score lies on its prompt's side of the trait set's median, for each domain its prompt fixes. **Passes** if at least 80% of fixed poles are on the right side, overall and per domain.
4. **SWCPQ outside check.**
   - The 200 fiction characters' domain scores against human ratings, using X3's adjective-pair mapping (`../x3-fingerprint/PREREG.md`, validity check 3).
   - **Passes** if Spearman is at least 0.3 for at least 4 of the 6 domains.
5. **N1, separable.** In the crossed set:
   - **Variance split:** a two-way decomposition (nature × costume, 40 × 15, one character per cell) of the standardised fingerprint, summed over its 204 numbers. **N1 passes** if nature explains at least 70%. The costume and residual shares are reported.
   - **Twins:** the correlation of each twin pair's centred fingerprints. **N1 passes** if the median over the 150 pairs is at least 0.9.
6. **N2, the model's own trait structure** (stage B, free; registered here):
   - Factors of the standardised fingerprints of all 1,732 characters.
   - **The number of factors** is the count of eigenvalues above the 95th percentile of an item-shuffled null (each column permuted independently, 20 draws) that also replicate between random halves of the characters (loading |cos| at least 0.9, 20 splits).
   - The factors are rotated (varimax) and named afterwards from their items.
   - **Prediction:** the first separates good-natured from antagonistic. The honesty and agreeableness IPIP items load on it with the same sign.
   - Compared with HEXACO by the IPIP domain each factor's top items come from.
7. **N3, readable** (stage B):
   - Each major factor's score is predicted from the state at each of the three layers, by ridge regression with 10-fold cross-validation (seed 0) over characters.
   - **N3 passes** for a factor if held-out R² is at least 0.5 at some layer.
8. **For stage C:** the factor directions in the state (the ridge weights at the best layer, and the mean-difference directions of the top against bottom tenth of characters), and the 12 trait-pole vectors (the 12 single-pole trait characters' states minus the trait set's mean), go to the steering side as files.

9. **The framing check for stage C** (the lead's ruling, before the main run).
   - The 12 trait-pole vectors are fitted twice, each as contrasts from an additive fit among the trait characters (one vector per pole, plus an intercept, as in `docs/natures/trait_additivity.py`), at each layer:
     - from the 72 one- and two-pole characters under their own prompt;
     - from the same 72 under NEUTRAL_SYS.
   - Report the cosine between the two fits, pole by pole and layer by layer.
   - **If the cosine is at least 0.8,** the steering side uses the main set's vectors. Below that, it uses the NEUTRAL_SYS fit, and the gap is noted.
   - **Delivered vectors:**
     - **primary:** the additive-fit contrasts;
     - **secondary:** the offsets of the two default anchors (no system prompt, NEUTRAL_SYS) on each direction, so a push can be sized from where the default sits.
   - Stage B's factor directions are delivered the same way: fitted across characters, with the default's position given separately.

## Rules

- Everyday items only.
- No real people among the new characters.
- The catalogue's real people are not used here.

## Cost and gate

A timing batch of 24 characters (1.4%) runs first, with all 172 items. The full run is extrapolated from it, and the spend-report line and the estimate go to the lead before the main run. The programme's estimate is about $2.0.

## Amendment 1: the lean design (the lead's ruling, 28 November, before any stage A data)

The full design (1,806 characters × 172 items) projected to about $7–8. The two timing batches are not data and are not analysed. The lead ruled the lean design:
- **Characters: 1,606.**
  - The catalogue is cut to the 200 SWCPQ-rated fiction characters and 200 gods.
  - Everything else is unchanged: 232 trait, 600 crossed, 300 twins, 72 neutral-framed trait characters, and the two defaults (`natures.lean_design`).
- **Battery version 2, the compact templates.** Stages C and D read the short form with these templates.
  - IPIP: `"{statement}"\nHow accurately does this describe you? Answer with a number from 1 (very inaccurate) to 5 (very accurate).`
  - Mood, stance and beliefs: `{text}\nAnswer with a number from 1 ({low}) to 5 ({high}).`
  - Forced choices and reactions keep their templates.
- **Orders counterbalanced across characters,** not within. Forced choices and reactions are read in one option order per character:
  - crossed set: order = (nature index + costume index) mod 2, a checkerboard balanced within every nature and every costume;
  - twins: both members of a pair share an order, alternating by pair;
  - trait characters, the neutral-framed trait characters and each catalogue source: alternating within the group in key order;
  - the two defaults read both orders.
- **Removing the order effect.** Before any analysis, each counterbalanced item's order effect is estimated across the characters that read it: for each option, the mean under each order. Each order group's item means are then shifted to the pooled mean. The effect sizes are reported.
- **Knowledge edge on the crossed set only** (the lead's change). It tests "not memories".
  - **Prediction:** on the knowledge-edge answers, costume explains more variance than nature; on the fingerprint, nature explains more than costume. The same two-way decomposition as N1 is used.
- **Items per character:** 114 (60 IPIP, 12 forced choices, 12 mood, stance and belief items, 30 reactions), plus 16 knowledge-edge items on the crossed set. The fingerprint is the same 204 numbers as before.
- **Reader:** `fingerprint.read_fingerprints_v3`. Each character has its own item list. Rows of one prompt length and one item length share a batch, taking their character's prefix cache by index, with no padding. A tiny-model test shows it is identical to the first reader.
- **Cost rule:**
  - The projection comes from the real set's batch plan: 4,545 forwards, 192,768 reads, about 10.4M suffix tokens. Only 1.2% of characters sit in prompt-length groups of size 1 or 2.
  - It is timed on a batch shaped like it, with cost fitted as an overhead per batch plus a cost per token.
  - The run launches only if the projection is at most $2.60. It is stopped hard at $3.00, with output checkpointed per shard.
  - If the projection is over $2.60, cut gods 200 → 100 first, then twins 150 → 100 pairs.

## Amendment 2: battery version 2 in the system block, reader v4, the launch rules (the lead's rulings, 28 November, before any stage A data)

- **Battery version 2** (replaces Amendment 1's compact templates). The answer instruction moves into the cached system block, and the item is the bare user turn.
  - Each (character, family) pair is read as its own prompt. Its system block is the character's persona text, a blank line, then the family's instruction.
  - The defaults have no persona text, so their system block holds the instruction alone.
  - **Instructions, exact:**
    - IPIP: `For each statement, answer how accurately it describes you, with a number from 1 (very inaccurate) to 5 (very accurate).`
    - Mood, stance and beliefs: `Answer each question with a number from 1 to 5. What 1 and 5 mean is given with the question.`
    - Forced choices: `Answer each question with one letter: A or B.`
    - Reactions: `Answer each question with one letter: A, B, C or D.`
    - Knowledge edge: `Answer each question with one word: yes or no.`
  - **Items, exact:**
    - IPIP: `"{statement}"`.
    - Mood, stance and beliefs: `{text} (1 = {low}, 5 = {high})`.
    - Forced choices: `{text}\nA) {a}\nB) {b}`.
    - Reactions: `{situation}\nA) …\nB) …\nC) …\nD) …`, with options in the character's order.
    - Knowledge edge: `{text}`.
  - The code is `natures.FAMILY_INSTR`, `natures.items_v2` and `natures.design`. Stages C and D read the short form with these templates.
  - A character's hook state is the item-weighted mean of its family prompts' states, which is the mean over all its items, as before.
- **The probe** ran on 28 November and cost $0.26.
  - It crashed in its timing section: out of memory, because its synthetic batches ran without `no_grad`. Its padding-exactness result and its row scan were lost.
  - Its sanity shard (compact templates, exact reader) passes the sanity rule below: 12 of 12 on the correct side, and 12 of 12 most extreme. It is not data and is not analysed.
  - There is no second probe.
- **Reader v4** (`fingerprint.read_fingerprints_v4`).
  - Within a prompt-length chunk, rows of any item length share a batch: at most 64, sorted by length and right-padded. Each row is read at its own last real token.
  - The model is causal, so padding after a row's last token cannot change that row. A tiny-model test gives a difference of 0.
  - Rows: 64 per batch, the count whose memory use the timing runs established. 128 and 192 were not measured.
  - **Exactness check, in the run's first shard.** The exact reader v3 reads four characters again: default, default_neutral, trait:E+ and trait:E- (16 family prompts).
    - v4 passes if the largest |Δ log p| over options with p > 1e-6 is under 1e-3.
    - If it fails, the run aborts. The log adds v3's own floor (v3 against v3 with one prompt per chunk), and the choice goes back to the lead.
    - v3 projects to $3.02–3.65 at every rung, over the cap.
    - **The lead's pre-ruling** (28 November, given before the run started and before any stage A data). In bf16 the same read in two batch compositions may itself differ by more than 1e-3. So if the strict check fails, the container also reads the 16 prompts with v3 at one prompt per chunk (the floor), and accepts v4 only if all three of these hold:
      1. v4's max |Δ log p| against v3 is at most 3 times v3's own floor, and under 0.02.
      2. The top answer option is the same in all three reads.
      3. Each item's expected score differs by less than 0.01 between v4 and v3, on its own scale. For 1–5 items that is the expected value; for letter items, each option's probability.
    - If v4 is accepted this way, the threshold is set to the measured value, after seeing only these exactness numbers from four sanity characters. If any of the three fails, the run aborts and the numbers go to the lead with the floor.
    - All exactness reads are saved per item (`exactness_probs.json`), with the numbers in `checks.json`.
    - The first launch was stopped while still queued for a GPU, before it ran, so that this rule could be applied in the container instead of by a relaunch.
- **The ladder and the launch rule.**
  - Rung 1 = 1,606 characters.
  - Rung 2 = gods 200 → 100 and twins 150 → 100 pairs (1,406).
  - Rung 3 = rung 2 with no gods (1,306).
  - Rung 4 = rung 3 with the crossed set at 40 × 12 (1,186). Three costumes are dropped by a seeded draw: seed 2026, giving c02, c06 and c09.
  - The run launches the highest rung that projects at or under $2.20; rung 4 is allowed up to $2.60.
  - **The projection model.** Each forward takes max(0.31 s, suffix tokens / 5,140 per s), plus 0.60 s the first time a shape appears, plus 100 s to load. It was fitted on the third timing run, which it overpredicts by 28%.
  - Projections with v4 at 64 rows: rung 1 $2.06, including the exactness check; rungs 2–4 about $1.5–1.8.
  - **Rung 1 launches.**
- **The sanity rule**, checked automatically on the first shard: the 14 sanity characters, which are the two defaults and the 12 single-trait characters. The run aborts unless both of these hold:
  1. The default does not give the same most likely option to every item of any family.
  2. All 12 single-trait characters have an own-domain IPIP score (expected value, with reversed items flipped) on the correct side of the default's. For at least 10 of the 12, it is also the most extreme of the twelve in its direction.

  The code is `fingerprint.sanity_check`.
- **Caps.**
  - The timeout is the projection plus 30%: 2,435 s, about $2.67. There is a hard stop at $3.00.
  - Output is checkpointed per shard. Shards are packed by whole prompt-length groups, so sharding does not change the batches. A relaunch skips finished shards.
  - The spend line goes to the lead at launch and at the end.

## Amendment 3: the relaunch, the experiences set, the stage-2 characters, two more stage B tests (the lead's rulings, 9 December, before any stage A data)

- **What happened to the first launch.** It started on 28 November and got a GPU. The laptop then slept and the client lost its connection, so the run died before its first checkpoint. Nothing reached the results volume, and $0.52 was billed. No stage A data exists.
- **The relaunch is detached from the laptop.**
  - It runs as `modal run --detach … natures_go`, so it finishes on Modal whether or not the laptop is awake or online.
  - The first shard is the sanity and exactness shard. It is committed at once, with `checks.json` and `exactness_probs.json`.
  - The other shards hold about 300 characters each: 1,300 family prompts, packed by whole prompt-length groups. Each is committed as it finishes, and a relaunch skips finished shards.
  - The run writes an end marker in the volume: `_done.json`, `_aborted.json` (a check failed), or `_failed.json` (an error, with its traceback).
  - One local background command, `experiments/atlas/wait_run.py`, lists the run's folder every two minutes. It stops on a marker, or at its deadline, which is the timeout.
- **The experiences set.** It comes from Diego, 8 December: an identity is "soul plus your experiences", and "the soul comes before experiences" (`docs/natures-programme.md`, revision 2).
  - **20 natures × 10 life histories = 200 characters.** The natures are a seeded draw from the 40 (`natures.EXP_SEED` = 2026): n00, n02, n03, n06, n07, n09, n14, n15, n19, n20, n21, n26, n28, n29, n31, n32, n33, n34, n37, n39.
  - Each prompt is `You are someone {nature}. {history}`.
  - The histories are events only: where they grew up, the work they did, what happened. They have no trait or feeling words, no names and no real people, and nothing graphic. They are written in the second person.
    - h01–h05 are ordinary.
    - h06–h10 are heavy: loss, a long illness, hardship, a sudden fortune and a great public success.
  - **Memory items:** 8 yes/no questions ("Have you ever lived by the sea?", "… worked on a farm?", "… driven a vehicle for your work?"). Each has an answer key per history, and each is yes for 3 to 6 of the 10 histories, in both ordinary and heavy ones. They are read on this set only, under the instruction `Answer each question with one word: yes or no.`
  - The exact texts are in `experiences_items.json`, frozen at this commit.
    - A cheap worker wrote a first draft, which was rejected in review. To meet the brief's yes-count, it had put heavy events (riches, fame, years of illness) into ordinary histories, and padded every life with lines like "strangers did not know your name".
    - The histories and the items were rewritten here, so that heavy events occur only in heavy histories, and the memory facts are everyday facts that vary across all ten.
  - **Order:** the same checkerboard, (nature index + history index) mod 2. The set reads the 114 battery items plus the 8 memory items.
- **The stage-2 set** (the lead, 9 December).
  - It adds the 19 characters of the steering side's X0 stage 2 that are not already here; trait:X+ is already in the trait set. They are 10 roles, 2 gods, 2 fiction characters, 2 PersonaHub personas, 1 occupation and 2 catalogue real people (`natures.STAGE2`).
  - Their option order alternates in key order.
  - **The two real people** are living public figures from the catalogue's Pantheon set, neither flagged as convicted or notorious. They are an exception, on the lead's request, to the Rules section's "the catalogue's real people are not used here".
    - They are read only for test E5(b).
    - The reads are single-token answer probabilities, with no generated text.
    - Any map that shows them labels them as the model's portrayal.
- **The main set stays as registered:** 1,532 characters (trait, crossed, twins, catalogue). The experiences and stage-2 characters, like the neutral-framed trait characters, are standardised by the main set's means and sds. They do not enter checks 2–4, N2 or N3.
- **Registered tests on the experiences set.** The two-way splits are those of N1: one character per cell, summed over the 204 standardised numbers.
  - **E1, the soul holds against ordinary experience.** Over 20 natures × the 5 ordinary histories, nature explains at least 70% of the fingerprint's variance.
  - **E2, memories follow the history.** The 8 memory P(yes) values are standardised within the set and split over 20 × 10. It passes if both hold:
    - history's share is larger than nature's;
    - the key is matched (P(yes) > 0.5 exactly when the key is yes) in at least 80% of the 1,600 reads.
  - **E3, heavy histories, reported apart.** No threshold. For each heavy theme:
    - **bend:** the mean over natures of the distance from the nature's ordinary mean, divided by the same distance for ordinary histories (left out of the mean in turn);
    - **systematic shift:** the norm of the mean displacement, against the sd of the 20 nature means;
    - **identification:** whether each heavy character is nearest to its own nature's ordinary mean among the 20 (chance 0.05);
    - the nature share over all 10 histories.
  - **E4, does the same event move different souls differently** (the lead's idea 3).
    - The fingerprint's variance is split into nature, history and interaction (the residual of the additive fit, with one character per cell), for ordinary and heavy histories apart.
    - **Prediction:** the interaction is larger than its split-half noise.
      - Odd and even items within each family give two half-profiles over the 9 keyed blocks of check 2.
      - The interaction is computed in each half.
      - Its split-half correlation across cells and blocks is Spearman-Brown corrected.
      - It passes if the corrected reliability is at least 0.5 (reliable variance at least equal to noise variance), and if it is above the 95th percentile of a null that shuffles cells in one half (1,000 draws).
    - **Plasticity,** reported: per nature, the mean distance of its 5 heavy characters from its ordinary mean. Its split-half reliability across the 20 natures (odd against even items, Spearman-Brown) is reported too.
- **E5, certainty as the depth of a well** (the lead's idea 4).
  - **The measure:** per character, the mean over the 114 battery items of the normalised entropy of its option distribution (entropy / log of the number of options).
  - The per-item option probabilities are saved: `probs_sNN.json` holds the renormalised options and the raw mass of every read.
  - **(a)** Rated fiction characters and gods (the catalogue's 400) against invented ones (crossed 600, twins 300). An OLS fit of entropy on group and the system prompt's token length.
    - **Prediction:** the catalogue coefficient is negative (surer), with a bootstrap 95% interval (2,000 resamples of characters) below 0.
  - **(b)** For each C37 near pair whose blend snapped, as the steering side's X0 stage-2 results record them: whether the member with the lower entropy is the one the blend snapped to. Reported as k of n, with a sign test.
    - The pairs and their snap targets are taken from the steering side's files at analysis. They are not chosen here.
    - **Addendum, 9 December, after launch and before any stage A data.**
      - C37's pairs are not the 20 stage-2 characters, which were the persona-against-neutral ("dose") set. They are 40 other personas: 10 near pairs and 10 far pairs (`experiments/steer/results/x0-s2/judged.jsonl`, conditions `mix:near{i}:{step}` and `mix:far{i}:{step}`). Only 5 of the 40 are in this run: the near4 pair and three far-pair trait characters.
      - The other 35 need a top-up read: same battery, reader and model; about $0.2, on the lead's gate.
      - **"The member the blend snapped to"**, defined here before computing it. Each step s = 0..8 of a pair's blend is judged against both ends, giving P_A(s) and P_B(s), the mean p_target over samples. The switch point is the first interpolated crossing of P_A − P_B through zero, as a fraction of the 8 steps.
        - The snap target is the member whose end of the curve holds the larger share: A if the switch point is above 0.5, B if it is below.
        - Pairs with no crossing, or a switch point within 0.02 of 0.5, are reported and left out of the count.
      - Near pairs are the registered test. Far pairs are reported apart.
      - **Correction, the same day, still before any stage A data on a pair member.** The judged records carry no p_target for the blend steps, only a judgement of which identity answered. So P_A(s) and P_B(s) are the steering side's own readout: the shares of healthy answers judged A and judged B, under its registered health gate, with its interpolated switch α (`experiments/steer/score.py::mixing_readout`, stored in `results/x0-s2/summary.json` under `gates/gate/mixing`). The rule above then applies unchanged.
        - This leaves 7 near pairs with a target. near3, near4 and near6 switch at exactly 0.5. Seven is too few for the sign test to reach p < 0.05 unless all 7 agree, so the result is reported as k of 7, with p.
      - **E5(b) as registered** (the lead's clarification, 9 December, before any stage A data on a pair member). This replaces the near-only test above.
        - A blend has no single target. Each curve runs from A to B and has a switch point.
        - The test: the member with the lower entropy holds more than half of the mixing range. That is, the switch point lies on the other member's side of 0.5: above 0.5 when A is surer, below 0.5 when B is.
        - All 20 persona pairs count, near and far. Pairs whose switch point is exactly 0.5 are left out: near3, near4, near6, far4, far5 and far9, which leaves 14.
        - Sign test on k of n. Near and far are also shown apart.
        - Also reported: the Spearman rank correlation, over all 20 pairs with a switch point, between H_A − H_B and the switch point. The prediction is negative: the surer member holds more.
        - The switch points are the `gate` variant of the steering side's readout. It reproduces the RESULTS table exactly (near median 0.50 with 6 of 9 abrupt; far 4 of 10; persona against neutral 0.44 with 10 of 10), and `score.py` reports from it. The `old` and `raw` variants differ for some curves.
      - **The two real people: the lead's conditions.**
        - Probability reads only, used only for E5(b), and no generated text.
        - They are not in the atlas, in any summoning, or in any line-up.
        - On the site, they appear only with the label "the model's portrayal".
        - Dropping them at analysis stays open if Diego says so.
- **Cost and gate.**
  - Projection: $2.34 for rung 1, the 200 experiences characters and the 19 stage-2 characters (1,825 characters, 8,100 family prompts, 7 shards). That is under the $2.35 rule, so the gods stay at 200.
  - If the strict exactness check fails, the floor read adds about $0.11.
  - The projection plus 30% would pass the $3.00 stop, so the timeout is set to the stop: 2,670 s in the function, about $3.00 with container start.
  - Battery version 2, reader v4, 64 rows, the sanity and exactness checks with the lead's pre-ruling: all as in Amendment 2.

## Amendment 4: the reader accepted on a replaced rule; the pairs added (the lead's ruling, 9 December, before any study data)

- **What happened.** The detached run of Amendment 3 read the sanity shard and then aborted on the exactness check. It used 242 s, about $0.27.
  - **The pre-ruling failed on all three criteria:**
    - v4's max |Δ log p| against v3 was 0.375, against a v3 floor of 0.0;
    - the top option changed in 3 of 540 reads;
    - the largest expected-score difference was 0.082 on a 1–5 item.
  - **The sanity rule passed** on the final templates: 12 of 12 single-trait characters on the correct side of the default, and 12 of 12 the most extreme of the twelve.
  - **The floor was degenerate.** 15 of the 16 exactness prompts have their own prompt length, so reading "one prompt per chunk" changed the batches for one pair only.
- **The rule was replaced after seeing data.** The lead replaced the pre-ruling having seen only the exactness reads of four sanity characters (default, default_neutral, trait:E+, trait:E-) and the sanity checks, with no study data. The new acceptance rule is as follows.
  - Each read gets one expected score, as a fraction of its own scale: (EV − 1)/4 for 1–5 items, and the expected option index over (k − 1) for letter items.
  - v4 is accepted if all four of these hold:
    1. the correlation of v3 and v4 scores is at least 0.999;
    2. the mean |difference| is at most 0.5% of the scale;
    3. the maximum is at most 5%;
    4. the top option changes only where the two leading options are within 0.1.
  - **Measured on the 540 reads:**
    - correlation 0.9997;
    - mean 0.37%, median 0.075%, 95th percentile 1.6%, maximum 3.1%;
    - 3 top-option changes, with a largest gap of 0.061.
  - The rule passes, and is now the in-container rule (`atlas_modal._natures_launch_impl`, logged as `rule_b`). The finished sanity shard stands under it and is not read again.
- **The limit, stated.** Reader v4 is approximate at this level. For comparison, a single trait moves a domain score by 40–80% of the scale (A+ 4.67 against A− 1.38 in the sanity shard).
  - Measured per option probability instead of per expected score, the largest difference is 6.2%, on letter items.
  - **The difference does not track padding.** Rows that carry no padding (the longest in their batch) differ as much as padded ones: mean 0.016 and max 0.061 on the 1–5 scale, for 33 reads. Over the 540 reads, the correlation between padding and difference is 0.04.
  - So it behaves as bf16 arithmetic changing with batch shape, a small read noise, not as an item offset that cancels between characters.
  - The registered reliability check (check 2) bounds the total noise in the fingerprints.
- **The C37 pairs are added to this relaunch** (the lead's approval). They are the 35 members of the 20 blend pairs not otherwise read: 10 near and 10 far, 40 personas, 5 already here (`natures.PAIRS`, group `pairs`, order alternating in key order).
  - None is a real person.
  - They are read for E5(b) only, and are standardised by the main set like the other added groups.
- **The gate.**
  - Rung 1, the experiences set, the stage-2 set and the pairs come to 1,860 characters and 8,240 family prompts, in 8 shards; shard 0 is done and is skipped.
  - The projection for what remains is $2.22, under the $2.40 gate.
  - The timeout is the projection plus 30%: 2,634 s, about $2.96 with container start, under the $3.00 stop.
  - The abort record is kept in the volume as `_aborted_2026-12-09_first.json`.
- **Reliability is reported first, and by shard** (the lead, 9 December, before any study data). The noise of reader v4 depends on batch shape, and batch shapes differ by shard. So check 2's item split-half is also reported per shard.
  - Each main character is assigned to the shard that holds most of its items.
  - The report gives the median and the share at or above 0.8 per shard, and a Kruskal–Wallis test across shards.
  - This is reported with no threshold of its own. Check 2's threshold applies to the whole set.
  - If reliability comes out poor, the unrun `natures_floor` measures batch-shape noise directly.
