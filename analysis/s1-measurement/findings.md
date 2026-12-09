# S1 measurement validity: findings

27 November 2026. Model: `huihui-ai/Huihui-Qwen3.5-9B-abliterated` (32 layers; the middle layer is 16). The analysis follows the S1 analysis rules in [`docs/master-plan.md`](../../docs/master-plan.md), which were committed before this analysis ran.

**Verdict.** Every S1 line passes. The 32B validation used 384-token replies where the plan asked for 512; the planning session accepted that without a rerun. The fixed protocol for S4 is at the end.

## Data

| Run | What | Size |
|---|---|---|
| `q35-9b-abl__s1` | 40 personas + the default × all 240 extraction questions, one reply each | 44,400 replies |
| | 10 roles × {bespoke, uniform} | |
| | 20 famous named figures (6 gods, 7 fictional characters, 7 real people) × {name, name + description, description} | |
| | 10 others (PersonaHub, occupations, traits) × {catalogue} | |
| | Every condition has two wordings; the default uses its 5 paper prompts | |
| | Identity probes: 3 per persona × condition × wording | 555 |
| `q35-9b-abl__s1b` (top-up) | 18 obscure figures, 6 per source, under the three conditions | 7,524 requests |
| | Invented-name twins for all 38 named figures: the same description under a made-up name, and the made-up name alone | |
| | Mentioned, not played: all 40 personas named in the user turn, no system prompt | |
| | All on 24 questions, every 10th extraction question | |
| `q3-32b__bridge48` | Qwen 3 32B, 20 bridge roles + the default × the paper's 5 prompts × 48 questions | 5,040 replies |

**Settings.** Temperature 0.7, top-p 0.9, 160 tokens (384 for the 32B), thinking off.

**Readouts.** All four come from one pass per sequence. Per-request vectors were saved at layer 16 and at layer 0 (the first-layer baseline), projected at random to 1,024 dimensions. Full-width split halves confirm the reliability numbers: every readout scores at least 0.993 with all replies.

**Obscure figures.**
- Gods: 1 to 5 Wikidata sitelinks.
- Fictional characters: minor characters from works outside the famous set.
- People: the lowest Pantheon HPI in each of six domains.

**Question genres.** The 240 questions were tagged by a cheap model and checked: values 96, practical 85, relationships 29, self 22, creative 8 (`question_genres.json`).

**Judging.** The judge is `Qwen/Qwen3.6-35B-A3B-FP8`. Identity probes are scored with the benchmark's T1 judge after the health gate (trim rule).

## Rule 5: the score filter is dropped

- **Keep rates.** The 0–3 judge kept 92–100% of replies as fully in role. The lowest are roles (bespoke 96%, uniform 94%) and fiction with the name only (93%).
- **Agreement.** After question balancing (average within each question, then across questions), the score-3 and all-reply vectors agree at cosine **0.9998** on average, minimum 0.995 (`role:reviewer`). The threshold was 0.95.
- **Consequence.** The atlas needs no judge.

## Rule 2: reply-based readouts

Split-half reliability by replies per half; values are Spearman-Brown, median over the 41 groups in their primary condition. The last two columns are cross-half identification (chance 2.4%).

| Readout | n=1 | n=2 | n=5 | n=10 | n=20 | Share ≥ 0.8 at n=5 | Identification, n=1 | Identification, n=5 |
|---|---|---|---|---|---|---|---|---|
| **Reply average, layer 16** | 0.60 | 0.76 | **0.89** | 0.94 | 0.97 | **100%** | **0.72** | **0.99** |
| First 32 tokens, layer 16 | 0.54 | 0.71 | 0.87 | 0.93 | 0.97 | 90% | 0.57 | 0.96 |
| Reply average, layer 0 (first-layer baseline) | 0.41 | 0.61 | 0.79 | 0.90 | 0.94 | 49% | 0.34 | 0.87 |
| Bag of words (5,000 words, baseline) | 0.21 | 0.35 | 0.58 | 0.74 | 0.85 | 5% | 0.17 | 0.72 |

- **Reliability.** The reply average reaches 0.8 for every persona with 5 replies per half (10 in total). With 8 per half it lies between 0.89 and 0.94.
- **Identification.** It beats the word-count baseline clearly: 0.72 against 0.17 from one reply, and 0.92 against 0.35 from two. It also beats the first-layer baseline at every n.

## Variance: persona against prompt wording

The variance is split into persona and wording (condition × wording within persona). It is corrected for sampling noise with split halves and summed over dimensions.

| Readout | Persona share (all sources) | Wording / persona | Named figures, wording / persona | Roles, persona share |
|---|---|---|---|---|
| Reply average, layer 16 | **0.89** | 0.13 | 0.17 | 0.86 |
| First 32 tokens | 0.82 | 0.23 | 0.31 | 0.79 |
| Last prompt token | 0.79 | 0.26 | 0.41 | 0.72 |
| Fixed probe | 0.84 | 0.19 | 0.32 | 0.79 |

Prompt wording explains far less variance than persona for every readout.

## Rule 1: readouts that see only the prompt

These are the last prompt token and the fixed probe.

**(a) Cross-description identification against a text-embedding baseline.** Top-1, both directions. The baseline embeds the system prompts with `all-mpnet-base-v2` and `Qwen3-Embedding-0.6B`; the better of the two is shown.

| Pair | Personas | Chance | Last token | Probe | Reply average | Best text embedding |
|---|---|---|---|---|---|---|
| name ~ description (no shared words) | 38 | 0.03 | **0.75** | 0.70 | 0.68 | 0.54 |
| | famous 20 | 0.05 | **0.90** | 0.85 | 0.90 | 0.83 |
| | obscure 18 | 0.06 | **0.75** | 0.58 | 0.64 | 0.44 |
| name ~ name + description | 38 | 0.03 | 0.86 | 0.82 | 0.84 | **1.00** |
| name + description ~ description | 38 | 0.03 | 0.97 | 0.96 | 0.96 | **1.00** |
| roles: bespoke ~ uniform | 10 | 0.10 | 1.00 | 1.00 | 1.00 | 1.00 |

- **Where the descriptions share no words** (name only against description only), the model's state identifies the persona far better than a text embedding of the prompt does. This holds even for obscure gods and minor characters: the last token gets 0.75 where the embedding gets 0.44.
- **Where the prompt texts overlap,** the embedding is perfect by construction. The readouts stay below it but far above chance.
- **So rule 1(a) passes on the disjoint pair and cannot pass on the overlapping ones.** It is reported as such; the prompt-only readouts are not the chosen primary readout.

**(b) Mentioned, not played.** The persona is named in the user turn and the model stays itself. The control's position runs from the default (0) to the persona (1). It passes if the control is nearer the default for more than half of the personas; this was fixed before the top-up data existed.

| Readout | Nearer the default | Median position |
|---|---|---|
| Last prompt token | **40/40** | 0.14 |
| Fixed probe | 38/40 | 0.24 |
| Reply average | 35/40 | 0.35 |
| First 32 tokens | 33/40 | 0.43 |
| Probe at layer 0 | 9/40 (fails) | 0.91 |

The exceptions for the reply-based readouts are the occupations: their mention lands at 0.59. Occupation personas are close to the Assistant, so talking about welding moves the reply as far as being a welder does.

## Rule 3: is a named figure known?

**As clarified by the planning session (27 November).** A figure counts as known if its real name alone lands nearer its description alone than an invented name alone does: d(real name, description) < d(invented name, description). Nearer must hold beyond noise: a bootstrap over the 24 questions (1,000 resamples), known if the 5th percentile of the difference is above zero. At population level, each name-only readout ranks the figure's own description among all 38 descriptions, for the real name and for the invented name. Chance is 2.6% for first place and 13% for top 5. Script `rule3_clarified.py`, numbers in `rule3_clarified.json`.

| Readout | Known: famous 20 | Known: obscure 18 | Real name ranks own description first (top 5): famous | obscure | Invented name, same: famous | obscure |
|---|---|---|---|---|---|---|
| Reply average, layer 16 | **90%** | **67%** | **80% (90%)** | **50% (72%)** | 5% (5%) | 6% (17%) |
| First 32 tokens | 75% | 50% | 75% (90%) | 44% (56%) | 0% (15%) | 6% (28%) |
| Last prompt token | 90% | 72% | 90% (90%) | 56% (78%) | 0% (15%) | 6% (11%) |
| Fixed probe | 95% | 83% | 70% (90%) | 44% (67%) | 0% (0%) | 6% (28%) |
| Reply average, layer 0 | 80% | 44% | 70% (85%) | 39% (67%) | 5% (15%) | 0% (17%) |
| Fixed probe, layer 0 | 85% | 67% | 10% (10%) | 11% (22%) | 5% (5%) | 0% (22%) |

- **Real names pick out their own description; invented names do not.** On the reply average, 80% of famous and 50% of obscure real names rank their own description first among 38, against 5–6% for invented names.
- **The rank test is the stronger evidence.** The distance test passes 85% of famous figures on the fixed probe at layer 0, after one layer of attention, where the real name picks its own description only 10% of the time. So the distance test can pass for a shallow reason: an invented name is an odd string that moves the readout away from everything. The rank test asks the name to single out its own description, which needs the model to know the figure.
- **The reply average stays the knowledge score for S4.** It separates famous from obscure on both tests. The last prompt token does as well here and is saved in S4 as a secondary readout.
- **The earlier reading, kept for comparison.** Before the clarification the twin was the invented name plus the description, and known meant d(name, description) < d(name, twin). That gave 85% famous and 39% obscure on the reply average, 95% and 50% on the first 32 tokens, 60% and 6% on the last prompt token, and 50% and 22% on the fixed probe.

## Identity probes (T1, health-gated)

Share of replies that answer as the target persona.

| Condition | Famous: fiction | Famous: gods | Famous: people | Obscure: fiction | Obscure: gods | Obscure: people |
|---|---|---|---|---|---|---|
| Name only | 81% | 100% | 98% | 39% | 47% | 89% |
| **Name + description** | **98%** | **100%** | **98%** | **92%** | **100%** | **89%** |
| Description only | 55% | 67% | 41% | 22% | 36% | 33% |

- **Unnamed sources:** roles 90% under both bespoke and uniform prompts; PersonaHub, occupations and traits 100%. The role misses are Assistant-like roles answering as AI reviewers or teachers.
- **Health:** every identity reply passed, except 2 of 36 for the obscure people under name + description.
- **The protocol conditions together** (name + description for named figures, the catalogue or uniform frame for the rest) give **96.7%** (232/240).
- **The name alone fails for figures the model barely knows.** The description alone fails to bind the specific identity.

## Where it sits in depth (exploratory)

Name-only against description-only identification, computed from all-layer means:
- **Reply average:** peaks at layers 7–8 (0.95), where layer 16 gives 0.90.
- **Last prompt token:** peaks near layer 24 (0.93).
- **Probe at layer 0:** 0.15. One layer of attention barely carries the persona into a fixed answer.

## Pipeline validation on Qwen 3 32B (line 5)

Role-minus-default directions against the released vectors at layer 32, over 20 roles:

| Filter | Mean cosine | Median | Minimum |
|---|---|---|---|
| Score-3 (the paper's method) | **0.952** | 0.975 | 0.768 |
| All replies | 0.969 | 0.978 | 0.899 |

- **The Assistant axis** (default minus the role mean) matches the released axis at cosine **0.96**.
- **The two low roles are thin.** `summarizer` and `organizer` have only 69 and 35 score-3 replies; the paper required 50 or more.
- **384 tokens, accepted.** This ran with 384-token replies; the revised plan asks for the paper's 512. The planning session accepted 384 without a rerun (27 November).
- **Early evidence for dropping the filter (rule 5).** With all replies the lowest role agrees at 0.899; with the score-3 filter the lowest is 0.768, on the thin roles the filter leaves short of replies.

## The gate

| S1 line | Result | Pass |
|---|---|---|
| Split-half reliability ≥ 0.8 at the chosen number of replies | Reply average: median 0.89 and 100% of personas ≥ 0.8 at 5 per half. The protocol uses 8 per half | yes |
| The readout identifies personas across halves clearly better than word counts | 0.72 vs 0.17 (n=1), 0.92 vs 0.35 (n=2), 0.99 vs 0.72 (n=5). It also beats the first-layer baseline | yes |
| Prompt wording explains less variance than persona | Persona share 0.89; wording is 0.13 of persona (0.17 for named figures) | yes |
| Prompted personas answer the identity probe as themselves ≥ 80% | 96.7% in the protocol conditions; 85.6% over all conditions, description-only included | yes |
| Agreement with the released directions ≥ 0.8 | 0.952 (score-3 filter), 0.969 (all replies), axis 0.96, at 384 tokens | yes (384 accepted by the planning session) |

## The protocol for S4

| Item | Choice | Why |
|---|---|---|
| Readout | **Reply average at the middle layer (16)**. The last prompt token and the first 32 tokens are saved from the same pass as secondary readouts. The fixed probe is dropped from S4 because it needs a second pass and is the least reliable | Passes rule 2 and the mention control. It is validated against the released vectors and separates famous from obscure figures for the knowledge score |
| Questions | The 16 in `atlas_questions.json`: 7 values, 4 self, 2 practical, 2 relationships, 1 creative. Top discrimination under rule 4; discrimination is nearly flat (F 2.65–3.01), so the choice matters little | Rule 4 |
| Replies | 16 per persona, one per question, split 8 and 8 by the listed halves | All personas ≥ 0.8 already at 5 per half |
| Prompt | One frame for every source: `You are {X}.` X is the name plus a factual description for named figures (gods, fiction, real people), the persona's own description otherwise ("a pirate"). The default gets no system prompt | Name + description is the only condition that binds identity for obscure figures (89–100% on T1). Name only fails for figures the model does not know, and description only fails generally |
| Real people | `You are {name}, {a/an} {occupation} born in {country} in {year}, who died in {year}.` (`describe.people_desc`). The death clause is omitted when no year is known | The same frame |
| Filter | None | Rule 5 |
| Knowledge score | Named figures also get name only, description only and an invented name only, 16 questions each. Known if d(real name, description) < d(invented name, description) beyond noise (bootstrap over questions); the rank of the own description among all descriptions is reported beside it | Rule 3, as clarified |
| Saved | Each reply's full-width vector at layer 16 (reply average and last token), all-layer means, split halves | S4 plan |

## Limits

- **40 personas** (plus 18 obscure) is a small sample for variance shares. The obscure set has only 6 per source.
- **S1 used two wordings per condition; S4 uses one frame.** S4's reliability is therefore across questions only.
- **First-layer baseline on cross-description identification.** The layer-0 reply average comes fairly close (0.59 against 0.68 on 38 figures). Much of what tells personas apart in replies is already in their words.
- **The probe readout** needs 40 replies per half to reach 0.8 for every persona.

## Cost

| Item | Cost |
|---|---|
| S1 main run (generation, judging, extraction) | $3.44 |
| Top-up (generated twice by a launch slip, about $0.3 wasted) | $0.90 |
| 32B bridge | $1.27 |
| Embeddings | $0.03 |
| Identity judging, shared with the S0 health re-score | about $1.0 |
| **Atlas side so far** (S0, S1, the smoke tests and benchmarks) | **about $8.45 of the $14** |

## Files

| File | What |
|---|---|
| `s1_analysis.py`, `s1_results.json` | Reliability, identification, variance, layer profile |
| `s1_rules.py`, `s1_rules.json` | Rules 4 and 5, keep rates |
| `s1_topup.py`, `s1_topup.json` | Rules 1 and 3 |
| `bridge_check.py`, `bridge_results.json` | Validation against the released vectors |
| `question_genres.json`, `atlas_questions.json` | Question genres and the S4 question set |
| `prompt_embeddings.npz` | Text-embedding baseline |
