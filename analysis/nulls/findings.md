# Null controls after the review board (28 November)

The board's chair synthesis (`docs/review-board/chair-synthesis.md`) asked for three null controls. They decide whether the presentation may say "ethics and refusal", "mouth, not soul" and "about five poles". All three run on CPU, on data in hand.

## 1. W3: is "ethics and refusal" specific to the abliteration direction?

The script is `experiments/atlas/w3_modal.py::null_checks`, with results in `w3_census_nulls.json`.

- **Method.** The ethics and refusal word list was fixed in the script before any random direction was read: 30 stems such as ethic, moral, redirect, refus, cannot, impossible, 伦理 (ethics), 道德 (morality), 不可能 (impossible), 无法 (cannot), 拒绝 (refuse). A token "hits" if it contains one of them.
- **Scoring.** The abliteration direction and 100 random unit directions (seed 0) are each read through the output word table with the final norm's gain (1 + weight), exactly as W3 read it. Hits are counted among the 20 highest and 20 lowest words.

| | Hits among the top 20 (best end) |
|---|---|
| Abliteration direction | **12** ("ethical", "moral", 伦理 (ethics), 道德 (morality), "redirect" ×4, 是不可能 ("it is impossible"), 无法满足 ("cannot be satisfied"), 无法 ("cannot"), "impossible") |
| 100 random directions | 0 in 96, 1 in 4, **none at 12** (0 of 100 reach the abliteration direction) |

**Verdict: "reads as ethics and refusal" is specific.** A random direction almost never lands on these words.

## 2. The weights census: is the last-eight-layers concentration specific to identity words?

This uses the same scoring as `scripts/weights_census.py`. MLP output neurons are scored against each word group's output vectors (norm gain applied, centred); the measure is the share of the group's 50 best neurons, over all layers, that sit in layers 56–63.

| Word group | Words that are single tokens | Top-50 neurons in the last 8 layers | Peak layer |
|---|---|---|---|
| self (Qwen, Alibaba, 通义 …) | 3 | 0.96 | 62 |
| rivals | 4 | 0.92 | 63 |
| machine | 14 | 0.84 | 63 |
| gods | 13 | 0.78 | 63 |
| human roles | 16 | 0.76 | 63 |
| assistant | 9 | 0.74 | 63 |
| supernatural | 21 | 0.74 | 63 |
| first person | 10 | 0.66 | 63 |
| **colours (neutral)** | 24 | **0.74** | 63 |
| **foods (neutral)** | 21 | **0.94** | 63 |
| **furniture (neutral)** | 21 | **0.92** | 63 |
| **numbers (neutral)** | 22 | **0.60** | 63 |

**Verdict: not specific to identity words.**
- Neutral groups concentrate in the last eight layers just as much (0.60–0.94, against 0.66–0.96 for identity groups), and every group peaks at layer 63.
- The neurons that point at words sit at the top for any words. That's the model's output stage in general, not something about identity.
- So "the mouth" stands as a description of where words are spoken. "The mouth" as an identity-specific finding is not supported. "Mouth, not soul" may be said only in that general sense.

## 3. The pilot poles: shuffled, Gaussian and text-embedding nulls

Pending: the canonical-text embeddings are being rerun after a CPU time limit. The script is `pole_nulls.py`, and the results will go here.

## Cost

Two CPU jobs and three embedding jobs, cents each. One embedding job hit the 30-minute limit and was rerun in parts.
