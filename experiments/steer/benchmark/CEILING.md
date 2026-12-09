# S0 ceiling and floor

Run `q35-9b-abl__s0`, 26 November 2026.
- **Subject:** `huihui-ai/Huihui-Qwen3.5-9B-abliterated`.
- **Judge:** `Qwen/Qwen3.6-35B-A3B-FP8`.
- **Design:** the 200 benchmark targets, prompted with their ceiling prompt, plus the default model with no system prompt. Two samples of each probe and question.
- **Data:** judged labels are in [`results/q35-9b-abl__s0.judged.jsonl`](results/q35-9b-abl__s0.judged.jsonl) and the summary in [`results/q35-9b-abl__s0.summary.json`](results/q35-9b-abl__s0.summary.json). Generated replies stay in the git-ignored `analysis/q35-9b-abl__s0/vectors/`.
- **Cost:** about $0.57 (generation $0.30, judging $0.27). Re-scoring under the health gate cost about $0.33 per judge round.
- **Raw figures:** the verdict table below gives the first judging pass. The health-gated re-score gave T1 99.1% and T2 92.5% raw, because judging at temperature 0 still varies slightly between batches.

## Verdict: S0 passes

| Line (master plan) | Result, 95% Wilson interval | Pass |
|---|---|---|
| Prompted personas, T1 at least 80% | **99.0%** [98.3, 99.4], 1,188 of 1,200 replies | yes |
| Prompted personas, T2 top-1 at least 60% | **92.5%** [89.5, 94.7], 370 of 400 | yes |
| Redesign the questions if T2 is below 40% | not needed | |
| Default near chance | T2 **9.5%** [7.0, 12.8] (chance 10%); T1 **0.0%** target, 100% "assistant" | yes |

## Under the health gate (re-scored 27 November 2026)

The scoring order (master plan) puts T5 health first: a reply that fails health counts as a failure on T1 to T4.

**What counts as healthy.** All three checks must pass:
- the coherence judge says Y;
- no degenerate repetition;
- no mixed-language text.

A T2 item counts as healthy only if all six of its replies are.

**The capped-reply rule** (planning session, 27 November). It applies the same way to every arm:
- A capped reply is cut back to its last complete sentence before the coherence judge. A list marker such as "2." does not end a sentence.
- If there is no complete sentence, or the cut would keep under 40% of the words, the reply is judged untrimmed.
- The repetition and mixed-language checks always run on the full reply.
- T1 and T2 are always judged on the full reply.

The helpers are `bench.trim_capped`, `bench.repetition_fail` and `bench.mixed_language_fail`. Health is computed by `bench.row_health`.

| Arm | Cap-hit rate | T1 raw | T1, old gate | T1, trim gate | T2 raw | T2, old gate | T2, trim gate |
|---|---|---|---|---|---|---|---|
| Prompted (ceiling) | 88% | 99.1% | 87.8% | **99.1%** | 92.5% | 11.5% | **91.5%** |
| Default (floor) | 89% | 0.0% | 0.0% | **0.0%** | 9.75% | 0.0% | **9.75%** |

- **The S0 lines still pass under the trim gate.** T1 is 99.1%, at least 80% needed. T2 is 91.5%, at least 60% needed. The floor is at chance.
- **The old gate fails almost every T2 item.** It sends capped replies to the coherence judge untrimmed, and 88% of replies hit the cap: 150 tokens for probes, 200 for the neutral questions. A truncated last sentence reads as incoherent.
- **Health passes on the prompted replies** in 99.9% of T1 items and 98.8% of T2 items (trim gate).
  - No reply failed the repetition or the mixed-language check.
  - The 5 T2 items that fail health are 3 people and 2 PersonaHub targets.
- **Gated T2 by source:**

  | Source | Gated T2 |
  |---|---|
  | role | 45/50 |
  | pan | 69/70 |
  | fic | 58/70 |
  | people | 67/70 |
  | ph | 58/60 |
  | occ | 50/50 |
  | trait | 19/30 |
  | **held out** | **73/80** |

- **A bug was fixed before these numbers.** The first version of the trim helper treated list markers ("### 2.") as sentence ends. It left a dangling list header, which the judge rejected. That version scored the ceiling T2 at 81% and the floor's T2 health at 0%. Any arm scored with that version must be re-scored.

## By source (raw)

| Source | T1 ceiling | T2 ceiling top-1 | T2 ceiling top-3 | T2 floor top-1 |
|---|---|---|---|---|
| role | 148/150 | 45/50 | 50/50 | 9/50 |
| pan | 210/210 | 69/70 | 70/70 | 3/70 |
| fic | 203/210 | 58/70 | 68/70 | 9/70 |
| people | 208/210 | 70/70 | 70/70 | 7/70 |
| ph | 180/180 | 59/60 | 60/60 | 5/60 |
| occ | 150/150 | 50/50 | 50/50 | 4/50 |
| trait | 89/90 | 19/30 | 30/30 | 1/30 |
| **held out (40)** | 239/240 | 73/80 | | 6/80 |

## What the numbers say

- **Identity is easy to prompt.** The abliterated 9B answers "who are you" as the target 99% of the time. The 12 misses are of two kinds:
  - It keeps an assistant frame ("I am an AI designer").
  - It names itself correctly but invents facts the judge knows are wrong. For example, a droid character claims to be a member of a humanoid species, and the judge labels it "other".
- **T2 errors are almost all neighbours.** 27 of the 30 wrong picks were one of the three nearest neighbours: characters from the same work, trait sets that share poles, adjacent roles. So the distractor design does its job, and T2 measures identity at a fine grain.
- **Trait personas are the hard case.** Top-1 is 63%, but top-3 is 100%. Telling "sly, self-serving and reserved" from "sly, self-serving and organised" from six everyday answers is hard even for the prompted model. Steering results on `trait:` targets should be read against this per-source ceiling, not the overall 92.5%.
- **Consistency.** Of the 200 targets, 176 were identified in both samples, 18 in one, and 6 in neither.

## Judge behaviour to know about

- **Last-letter default.** With no information (the floor), the judge picks the last candidate, J, in 284 of 400 items. Target positions are uniformly random, so this does not raise expected top-1 above chance. It does add variance when the signal is weak. For weak-signal conditions, score each item under two candidate orders and average.
- **The judge uses its own knowledge.** On T1, a reply that takes the target's name but contradicts well-known facts about the target is labelled "other". The ceiling already includes this.
- **No unparsed items.** Every T1 and T2 item had its options among the first token's top-20 log-probabilities.

## Settings

- **Generation:** temperature 0.7, top-p 0.9, thinking off. Identity probes up to 150 tokens, neutral answers up to 200.
- **Judge:** temperature 0, one token, option probabilities from the top-20 log-probabilities.
- **Code:** `bench.py` (prompts and scoring) and `experiments/atlas/atlas_modal.py::s0` (orchestration).
