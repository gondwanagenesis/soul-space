# W4 attention heads that read identity back: findings

27 November 2026. Weights only, CPU only: no text was generated and no model was run end to end.

- **Pre-registration:** [`PREREG.md`](PREREG.md), committed before any head was scored (1794430). Amendment 1 was committed before the full run (a428363), after Diego changed the focus (programme revision 10).
- **Script:** [`w4_heads.py`](w4_heads.py). Its `selftest` checks the head maths against transformers' `qwen3_5` attention module on a tiny random model (max difference 3e-6).
- **Numbers:** `w4_results.json` (every head) and `w4_summary.json` (the registered tests, rankings, layer profile and components).
- **Model:** `huihui-ai/Huihui-Qwen3.8-27B-abliterated` at revision 739e3c5b, the 16 full-attention layers × 24 heads = 384 heads.

## In short

- **No "you → I" head (H2 not supported).** In no full-attention head's direct path does "you" become "I". The strongest pronoun heads do one of two things:
  - they keep the second person: L63.H9 turns " you" into you, You and 你;
  - they mix both persons' possessives: L51.H0 turns " your" into 你的, " my", " your" and 和我的.
- **No archetype-reading heads.** The persona × head matrix factorises into stable components, but they are the catalogue's sources, fiction's works and single words. They are not archetypes.
  - The two components that pass the registered cross-source rule (H5, so it passes as registered) are the word "and" and digits.
  - With heads or without, the matrix has the same structure as the bare description vectors.
  - No head's load reaches the registered 3× threshold.
- **Names (demoted, one line):** one head passes the copying test (L63.H0, median own-name rank 122 of 248,077); the ten strongest copiers are all in layers 51–63 (H1 passes by its fallback rule).
- **What it means.** In the direct path, the full-attention heads do not build persona structure. What they write for a persona description is what its words already carry. Archetypes and the person shift will need real activations from a forward pass, or the other two weight sessions' parts (the MLPs, the linear-attention memory).

## Conventions, as registered

These choices were fixed in `PREREG.md` and checked against the `qwen3_5` code before scoring.

- Every RMSNorm multiplies by **(1 + weight)**. The stored final-norm weights average 0.94; the input-norm weights average about 0.01.
- `q_proj` holds, for each head, 256 query rows and then 256 output-gate rows. The gate is a sigmoid of the query-side input, applied channel by channel.
- The rotary part covers 64 of the 256 channels; the QK scores use the other 192 channels.
- **Inputs** are bare token embeddings through each layer's input norm. **Outputs** are read through `lm_head ⊙ (1 + w_final)` and standardised over the whole vocabulary.

## Registered tests and results

| Test | Hit rule (PREREG) | Result |
|---|---|---|
| T1 name copying (demoted) | 4 SD over shuffled targets, median own-name rank ≤ 250 | 1 hit, L63.H0 |
| **T2 person shift** | 4 SD over random inputs, median first-person rank ≤ 250, shift beats copy | **0 hits.** 2 heads pass the 4 SD margin (L51.H5, L51.H17). No head's median target rank is better than 21,895 (L55.H14) |
| T3 kind → name (demoted) | 4 SD over permuted kind labels, median rank ≤ 2,500 | 0 hits. Only *god* (21 names) and *goddess* (11) had 10 single-token names, so power was low |
| T3 reverse, name → kind | the same | 0 hits |
| T4 name-preferring keys (demoted) | A ≥ 1.0 logit, 4 SD, names beat capitalised words | 0 hits; the largest A is 0.75 (layers 55 and 59) |
| Reader heads (T1 and T4) | both | 0 |
| **T5 archetype components** | stable (≥ 0.9) and at least 3 sources with ≥ 10 of the top 100 | 21 stable at K = 30; 2 span sources (see below) |

| Prediction | Result |
|---|---|
| H1 copying heads in layers 35–63 (fallback, because there were fewer than 5 hits: 7 of the top 10) | Passes: 10 of 10 (demoted) |
| **H2 at least one person-shift head** | **Fails** |
| H3 name-preferring keys sit high | Fails (no hits) |
| H4 at least one reader head, all in 35–63 | Fails (none) |
| **H5 at least one stable component spans sources** | **Passes as registered, but both qualifying components are single words** (below) |

## Person shift: the closest heads

Ranks are out of 248,077 tokens; z is the target's standardised logit.

| Head | What it does | Evidence |
|---|---|---|
| L51.H0 | Possessives of both persons | " your" → 在你的, 你的手机, **" my"**, 你的, " your", 到你的, 和我的. " my" given " your" and 我的 given 你的 both outrank every token in the 8,192-token reference sample. But " you" → I ranks 212,828, and shift minus copy is −0.74 over all 11 pairs |
| L63.H9 | Keeps the second person, across languages | " you" → you, " you", You, 你; " your" → " your", your, 你的, " Your", " votre". Shift minus copy is −4.27 |
| L51.H5, L51.H17 | Pass the 4 SD margin over random inputs (4.2, 4.1) | The first-person target never reaches the top 0.1% (median ranks 35,826 and 23,985) |

So the direct path holds pronoun families: "your" is linked to "my", and "you" is copied across languages. Nothing in it turns a second-person persona prompt ("You are …") into a first-person self. If a single place does that, it is not in one head's value-to-output map acting on bare embeddings.

## Archetype components (T5, amendment 1)

**Data.** 9,770 persona descriptions (`instructions[0]`). Real people are left out (the `fic:` portrayals of real people; `pan:` saints, ancestors, heroes and "other"). For pantheon, fiction, self-generated and agent personas, the name is removed from the text.

| Source | self | fic | ph | pan | occ | role | trait | agent |
|---|---|---|---|---|---|---|---|---|
| Personas | 2,582 | 2,071 | 2,000 | 1,571 | 939 | 275 | 232 | 100 |

**Number of components.** Median stability never fell below 0.947 (at K = 4). It was still 0.976 at K = 30, the registered cap, with 21 stable components. The cap, not the data, set K = 30.

**What the stable components are**, named by their top personas:

| Kind | Components (top personas) |
|---|---|
| One fiction work each (8) | Gotham (Leslie Thompkins, Lucius Fox, Edward Nygma); The Wire; Game of Thrones; Harry Potter; Star Trek: Deep Space Nine; M\*A\*S\*H; Grey's Anatomy (with 28 PersonaHub personas in its top 100); Singin' in the Rain (with 55 PersonaHub personas, journalists and translators first) |
| Pantheon (2) | Sky, storm and war gods (Tepeu, Zeus, Poseidon, Ares, Perkūnas); Ars Goetia demons (Naberius, Orias, Forneus, Amy, Vapula) |
| One source (4) | Big Five traits (100 of the top 100); occupations (100 of 100); two PersonaHub components (100 and 93 of 100) |
| Mostly two sources (4) | PersonaHub with agent personas (62 + 37; politicians, organisers, broadcasters); PersonaHub with roles (78 + 11); PersonaHub with pantheon (52 + 41): the article "an", which opens 14 of its top 15 descriptions against 3% of all; fiction with PersonaHub (71 + 25) |
| Near-empty text (1) | Characters whose name is their work's title (Sailor Moon, John Wick, Jane Eyre), leaving "You are from ." |
| **Cross-source by the rule (2)** | **c18:** Romeo and Juliet with Parks and Recreation (fic 66, ph 16, occ 10, role 5). **c27:** The 100, Fahrenheit 451 and 30 Rock (fic 62, ph 20, self 18) |

**The two cross-source components are single words.**
- Every one of c18's 15 top personas has "and" in its remaining text, against 3% of fiction descriptions.
- Every one of c27's 15 top personas has a digit, against 4%.
- Once the name is removed, a fiction description is "You are from Romeo and Juliet." So one word carries a large share of its mean embedding, and that word reaches other sources through any description that contains it.

**The heads add nothing.**
- Each component's best |correlation| with the same ICA run on the bare description vectors (no heads) is 0.91–0.99 for 17 of the 21 stable components (0.70–0.89 for the other 4), and 0.96 and 0.98 for c18 and c27.
- The first principal component explains 19.5% of the head-written matrix and 19.6% of the bare vectors; the next four match to within 0.002.

**No archetype-reading heads.**
- No head's load on any component reaches 3× the mean load; the largest ratio is 2.5.
- Three components are more concentrated on a few heads than random persona directions (95th percentile of the null 1.91). Their top heads are in layers 3–7, and for one also at 63: c27 (L3.H21, L3.H19, L3.H23), c4 (L7.H1, L3.H18) and c15 (L7.H11, L7.H7, L63.H8).
- That is the bottom of the stack, not the upper layers where C32 found names being read.

## Layer profile and C32's cutoff

"Best name-copy" is the lowest median own-name rank of any head in the layer. "Eigen" is the mean of the top three heads' whole-vocabulary copying index (+1 is a pure copier). "QK A" is the mean of the top three name-over-function-word key preferences, in logits. "Best T2" is the lowest median person-shift target rank.

| Layer | Best name-copy | Eigen | QK A | Best T2 | Gate open |
|---|---|---|---|---|---|
| 3 | 95,029 | 0.26 | 0.12 | 38,218 | 0.49 |
| 7 | 87,261 | 0.31 | 0.66 | 57,629 | 0.51 |
| 11 | 104,477 | 0.27 | 0.62 | 36,038 | 0.50 |
| 15 | 105,855 | 0.14 | 0.15 | 29,769 | 0.50 |
| 19 | 86,474 | 0.39 | 0.30 | 53,178 | 0.50 |
| 23 | 75,693 | 0.39 | 0.39 | 64,201 | 0.51 |
| 27 | 106,657 | 0.21 | 0.43 | 54,419 | 0.50 |
| 31 | 107,868 | 0.09 | 0.46 | 64,110 | 0.49 |
| *C32's cutoff (32)* | | | | | |
| 35 | 89,517 | 0.36 | 0.42 | 51,300 | 0.50 |
| 39 | 50,710 | 0.56 | 0.41 | 31,101 | 0.51 |
| 43 | 107,823 | 0.24 | 0.27 | 32,252 | 0.50 |
| 47 | 114,304 | 0.18 | 0.39 | 37,673 | 0.50 |
| 51 | 24,394 | 0.68 | 0.44 | 23,985 | 0.50 |
| 55 | 2,499 | 0.78 | 0.74 | 21,895 | 0.51 |
| 59 | 410 | 0.70 | 0.75 | 62,868 | 0.51 |
| 63 | 122 | 0.74 | −0.06 | 25,529 | 0.49 |

- **Direct-path copying begins at layer 51, not at 35.** Layers 35–47 look like the lower half.
- C32's cutoff at 32 comes from a forward pass and marks where names keep being *read*. The heads that could write a name back as a token from its bare embedding sit 20 layers higher. The two need not disagree: a head at layer 35–47 can read a name in a form the direct path does not see.
- Gates at the answer-start tokens are half open (about 0.5) in every layer, so in the direct path they scale heads without reordering them.

## Sensitivities

- **Gated vs ungated OV:** copying scores have a Spearman correlation of 0.997.
- **Output-basis inputs** (a residual that already points at the token): Spearman 0.49 with the embedding-basis scores, and 66 heads reach a median own-name rank ≤ 250, 33 of them below layer 35. So the copying result depends on which basis stands in for the residual.
- **QK, content channels vs all channels at distance 0:** Spearman 0.95.
- **Copy z vs the whole-vocabulary eigen index:** Spearman 0.77.

## Limits

- **Direct path only.** A head's input is taken to be a bare token embedding. From layer 35 up the residual is not that, so heads that act on what the stack has built are invisible here. The output-basis sensitivity shows how much rides on this.
- **T5 is a bag of words.** The mean of a description's embeddings carries no order or syntax. The PREREG's name removal leaves a fiction description as its work's title, which is why fiction splits by work and why one shared word can join sources. A better text set for fiction would be the S4-style descriptions used for the pantheon.
- **ICA's K was capped at 30 while stability was still 0.976.** More components may be stable. That would not change the conclusion that they follow vocabulary.
- **Power.** T3 had only 2 testable kinds. The T1 shuffle used random permutations, not derangements (about 1 fixed point in 600, negligible). In the reverse kind test, "other names" means the names of the other tested kinds.
- **Not attention patterns.** These are scores of the weights. A reader or shift head would need confirming with attention on real prompts and an ablation.

## Cost

About $0.12 billed for W4, on Modal app `pspace-weights`, CPU only:

| Run | Cost |
|---|---|
| Two smoke runs | $0.006 and $0.016 |
| A full run that stopped on a bug in the kind test (the smoke data could not reach that code) | $0.011 |
| The full run (685 s, 8 cores) | $0.087 |

The app's $0.31 total for the day includes the two sibling weight sessions.

## Suggested next steps (for the lead)

1. **Archetypes from real states.** Run the same factorisation on residual-stream or attention-output states at the persona span, taken from a forward pass (the atlas side's activations), instead of bare embeddings. Use fuller fiction descriptions.
2. **The person shift.** Compare forward-pass states for "You are X" and "I am X" and find where the persona's person is converted. Candidates are the MLP and linear-attention sessions' parts, and a composed path rather than any single head's OV.
