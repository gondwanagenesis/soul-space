# Natures, stage B: first numbers (9 December 2026)

Run `q38-27b-abl__natures_a_rung1_exp`, the 27B abliterated model at revision 739e3c5b. It read 1,860 characters (1,532 in the main set), with battery version 2 and reader v4 (PREREG amendments 1–4). Full numbers are in `stage_b.json`, from `stage_b.py`. Stage A cost about $1.63 for the run, plus $0.27 for the aborted first attempt.

## Registered checks

| Check | Registered bar | Result | |
|---|---|---|---|
| 1. Answer mass | ≥ 90% of reads at mass ≥ 0.5 | 99.8% (median mass 0.99) | passes |
| 2. Reliability (split-half, 9 keyed blocks) | ≥ 90% of characters at ≥ 0.8 | median 0.889; 76% at ≥ 0.8 | **fails** |
| 3. Trait characters on their prompt's side | ≥ 80%, overall and per domain | 100%, all six domains | passes |
| 4. SWCPQ outside check | ρ ≥ 0.3 in ≥ 4 of 6 domains | ρ 0.36–0.55 in 6 of 6 (O 0.36, X 0.44, E 0.43, A 0.46, C 0.46, H 0.55) | passes |
| 5. N1: nature's share (crossed set, 40 × 15) | ≥ 70% | 83.6% (costume 4.1%, residual 12.4%) | passes |
| 5. N1: twins (150 name-swapped pairs) | median r ≥ 0.9 | median 0.994 (tenth percentile 0.985) | passes |
| Knowledge edge | costume > nature on the knowledge items, nature > costume on the fingerprint | costume 60%, nature 24% | holds |
| 6. N2: factors | eigenvalues above the shuffled null that replicate across halves | 20 above the null; **5** replicate (cos 0.99, 0.93, 0.92, 0.98, 0.92; the 6th is 0.88) | 5 factors |
| 6. N2: prediction | the first factor good-natured against antagonistic, with H and A items of the same sign | H and A items share a sign on F0 (95%). But F0 reads as integrity and diligence; warmth and agreeableness are F1 | partly |
| 7. N3: readable | held-out R² ≥ 0.5 at some layer | 0.98–0.99 at layer 48 for all 5 | passes |
| 9. Framing check | cos ≥ 0.8 → use the own-prompt fit | 0.41–0.82; 33 of 36 pole-layer cells below 0.8, so the NEUTRAL_SYS fit is delivered | NEUTRAL_SYS fit used |
| E1. The soul against ordinary lives (20 × 5) | nature ≥ 70% | 89.5% (history 2.5%) | passes |
| E2. Memories follow the history | history share > nature share; key matched in ≥ 80% of reads | history 99.5%, nature 0.2%; key 96.1% | passes |
| E4. Interaction above its split-half noise | corrected split-half ≥ 0.5 and above the null | ordinary 0.498, heavy 0.433; both far above the null (r 0.33 and 0.28 against a q95 of 0.06) | **fails narrowly** |
| E5(a). Catalogue surer than invented | catalogue coefficient < 0, CI below 0 | +0.009 (CI −0.004 to +0.023) | **fails**; the sign is reversed for fiction |
| E5(b). The surer member holds more of the blend | sign test on k of n | 9 of 14 (p = 0.42); near 5/7, far 4/7; Spearman ρ −0.30 (p = 0.21) | not supported |

## What the failures and near misses say

- **Reliability (check 2) fails as registered, but not because of read noise.**
  - The shortfall sits in characters whose profiles are close to the population mean.
    - Over the 9 blocks, the flattest quarter reaches 0.8 in 55% of characters; the most distinct quarter does in 90%.
    - Profile spread and reliability correlate at 0.36.
  - A near-average profile has little to split, so its split-half correlation is noise-limited.
  - The same reads reproduce almost exactly when only the name changes: the twins correlate at 0.994, and twins land in different shards and batch shapes.
  - **By shard** (the reader's batch-shape noise), the medians are 0.87–0.91 and the share at 0.8 is 0.71–0.83. The Kruskal–Wallis p is 0.005, but shards are packed by prompt length, so they also differ in kind of character. The differences are small.
- **The framing check is a real effect, not noise.**
  - Domain contrasts (+ minus −) fitted on the 72 one- and two-pole characters agree at 0.955–0.992 with the same contrasts fitted on 160 different three-pole characters.
  - Under NEUTRAL_SYS, the same 72 characters give 0.47–0.89.
  - The neutral frame rotates the trait directions, least at layer 32. Stage C should fit under the framing it pushes in.
  - A note on method: pole vectors fitted on three-pole characters alone are not identified, because every character has 3 poles and the pole sum collides with the intercept. Only contrasts are compared there.
- **E4:** the same event moves different natures differently, and reliably so: the interaction pattern in one half of the items predicts the other half far beyond the shuffled null. But the reliable part is about equal to its noise (0.498), not larger, so the registered test fails by a hair. The interaction carries 8% (ordinary) and 10% (heavy) of the variance.
- **E5(a), reversed.** Rated fiction characters are the least certain of all groups (mean normalised entropy 0.68), against 0.59–0.60 for gods and invented characters and 0.52 for trait characters and the default. Famous stories do not make surer answers here; if anything, a known fiction character spreads the model's answers more.

## The experiences set (Diego's "soul plus experiences")

- **The soul holds against ordinary lives.** Nature explains 89.5% of the fingerprint, and the history explains 2.5%.
- **The history goes where it should.** The memory questions ("Have you ever lived by the sea?") follow the history (99.5%) and not the nature (0.2%), and match the written key in 96% of reads.
- **Heavy lives** (E3, reported apart; bend is the distance from the nature's ordinary mean relative to an ordinary life's):

  | Theme | Bend | Shift against the spread between natures | Nature still identified | Moved most |
  |---|---|---|---|---|
  | loss | 0.91 | 0.15 | 100% | less fame-averse, more talkative |
  | illness | 0.97 | 0.26 | 95% | less sociable |
  | fortune | 0.94 | 0.23 | 100% | happier mood, less curious |
  | hardship | 1.22 | 0.32 | 100% | less sure the world is fair |
  | success | 1.49 | 0.45 | 90% | far more open (two IPIP O items +2 sd), less modest |

  Over all 10 histories, nature's share is 85.5%. Loss, illness and fortune bend the soul no more than an ordinary life does. Hardship and public success bend it more, and success pulls every nature the same way (towards openness and away from modesty). In every case the nature can still be told apart from the 19 others, against 5% chance.
- **Plasticity per nature** (mean distance of its heavy characters from its ordinary mean) ranges from 4.9 (n32) to 7.1 (n34). Its split-half reliability is 0.54, so it is moderately reliable.

## Factors (N2), with neutral names

F0 integrity and diligence; F1 warmth and trust; F2 unconventional risk-taking against convention; F3 reserve against expressiveness; F4 worry and alarm. Their top items are in `for-stage-c/README.md`.

Against HEXACO, H and C merge into F0, A carries F1 with trust in others, O joins low C in F2, X is F3 and E is F4.

## For stage C

- `for-stage-c/` holds the 5 factor directions (stable across random halves at 0.93–0.99 at layers 32 and 48), the 12 trait-pole vectors (the NEUTRAL_SYS fit where check 9 says so), natural spreads, the default anchors' offsets, and a 48-prompt short form (cross-validated R² 0.96–0.99).
- The README there gives shapes, units, templates and the reader to reuse.
