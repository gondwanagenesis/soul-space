# The first count of souls (9 December 2026)

Pre-registered in `soul-count-PREREG.md` (577c9a9), then computed by `soul_count.py`. The numbers are in `soul_count.json`. The data is stage A, `q38-27b-abl__natures_a_rung1_exp`, on the 27B. This needs no new run.

## In three numbers

1. **About 10 bits.** On the five replicable dimensions of the fingerprint, natures differ from each other about 2^10 times more finely than a costume blurs them: 10.4 bits, with a bootstrap interval of 9.6 to 11.6.
2. **About 1,400 souls.** That is how many natures those bits could tell apart (interval roughly 780 to 3,100).
3. **The bounds.**
   - **Floor:** all 40 natures we built are told apart, 99.7% of the time from one costume's answers. That is at least 5.3 bits, the most that 40 natures can show.
   - **Ceiling:** counting all 20 dimensions that rise above shuffled noise gives 33 bits (interval 29 to 35), on the order of 10¹⁰ souls.
   - **What the ceiling holds for.** It holds only for souls described in words and read by questionnaire, under Gaussian assumptions. It is limited by the 40-phrase pool the natures were built from. And 15 of those 20 dimensions do not replicate across halves of the characters.

## 1. Identification (the floor)

| Set | Natures | Accuracy | Fano bits (plug-in) | Ceiling |
|---|---|---|---|---|
| Crossed, leave one costume out | 40 × 15 | 99.7% | 5.27 (5.31) | 5.32 |
| Experiences, leave one history out | 20 × 10 | 98.5% | 4.15 (4.25) | 4.32 |
| Heavy histories against ordinary-only centroids | 20 × 5 | 97.0% | 4.00 | 4.32 |

Identification is at its ceiling. The fingerprint tells apart every nature we gave it. To find where it stops, it needs more natures than 40.

## 2. Channel capacity (the estimate and the ceiling)

Signal is the variance between natures. Noise is the variance within a nature across the 15 costumes. Both are measured in the crossed set.

| Dimensions | Per-dimension sum | Joint (log det) | Souls (2^bits) |
|---|---|---|---|
| 5 replicated factors | 10.44 bits (9.64–11.63) | 10.41 (9.59–11.57) | about 1,400 |
| 20 components above the null | 32.9 bits (30.9–36.3) | 33.3 (29.1–34.9) | about 10¹⁰ |

- **Per factor:** 2.5, 2.4, 2.1, 2.0 and 1.5 bits (integrity and diligence, warmth and trust, unconventional risk, reserve, worry).
- **The 20 components carry 1.1 to 2.5 bits each.** The natures' signal is spread over many dimensions, which is what natures built from 3 or 4 of 40 phrases would give: each phrase adds a direction of its own.
- **Only the first five dimensions replicate** across random halves of the characters. The rest may be specific to the phrase pool. So 10 bits is the count we stand behind, and 33 is a ceiling.

## 3. What the count costs in items

| Items (of 114) | Identification among 40 | Fano bits | Joint capacity, top ≤ 20 components |
|---|---|---|---|
| 12, random (20 draws) | 94.3% (91.3–97.7) | 4.71 | 19.1 bits |
| 24, random | 98.4% (97.3–98.8) | 5.12 | 23.8 bits |
| 48, random | 99.2% (98.3–99.7) | 5.22 | 28.4 bits |
| 48, the short form | 99.5% | 5.25 | 28.6 bits |
| all 114 | 99.7% | 5.27 | 33.3 bits |

- **12 items already pick the right nature out of 40 in 94% of cases.** The short form keeps nearly all of the identification and about 29 of 33 bits of capacity.
- **Capacity still grows with items** at 114, so a longer battery would resolve finer differences between souls.
