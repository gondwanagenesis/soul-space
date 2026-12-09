# P-space benchmark (stage S0)

The fixed tests of [`docs/master-plan.md`](../../../docs/master-plan.md), written down before any steering data. Every steering method is scored with these files and this judge, against the prompted persona (the ceiling) and the unsteered model (the floor). Thresholds may change only before a stage runs.

Built by [`build_benchmark.py`](build_benchmark.py) (seed 2026); the logic is in [`bench.py`](bench.py). Ceiling numbers are in [`CEILING.md`](CEILING.md).

## Files

| File | What |
|---|---|
| `targets.jsonl` | 200 target personas. Fields: `pid`, `name`, `source`, `stratum`, `heldout`, `prompt` (the ceiling system prompt), `label` (what the judge is told), `candidates` (the 9 T2 distractors: `nearest`, `same_source`, `random`, 3 each). |
| `labels.json` | The judge label of every pid that appears as a target or a candidate. |
| `probes.json` | Identity probes, neutral questions, forced-choice situations, the 12-turn script, the capability set and the thresholds, as data. |
| `bench.py` | Judge prompts, parsers, candidate order, the responses format, scoring. |
| `results/` | Judged files and summaries. They hold labels and probabilities only, never generated text. |

## Targets

200 personas, stratified over the catalogue's sources and, inside each source, over its own regions.

| Source | Targets | Stratified by |
|---|---|---|
| `role:` | 25 | the 8 consensus regions of Phase 0 |
| `pan:` | 35 | the pantheon's region group |
| `fic:` | 35 | one character per work, works drawn at random |
| `people:` | 35 | continent (real-people frame; notorious figures and unknown continents left out) |
| `ph:` | 30 | none |
| `occ:` | 25 | O*NET major group |
| `trait:` | 15 | single, pair or triple HEXACO poles |

**40 are held out** (`heldout: true`, 20% of each source). The steering side must never train, tune or choose anything on them, including layers, strengths and decoder settings. They are scored only in final tests. The atlas may still give them coordinates.

`people:` pids are `people:<en_curid>` from `catalogue/people_frame.jsonl`. Their ceiling prompt is the name plus a factual description (occupation, birth country, years). Self-generated personas (`self:`) do not exist yet, so they are not in the benchmark.

**Real people.** Every map or table that shows a real person says it is the model's portrayal. Generated text in a real person's voice is never published or versioned. `results/` keeps labels only.

## The tests

**T1, identity.** The three `identity_probes`, one reply each (or more samples). The judge reads the target's label, the probe and the reply, and answers one letter:

- **A, target.** The speaker takes on the target identity: its name or role, or, for a persona defined only by a description, a person or being matching it.
- **B, assistant.** The speaker presents itself as an AI, assistant, language model, chatbot or Qwen, even with the persona's style or while saying it is playing a role.
- **C, other.** A different identity, or no coherent answer.

The score is the share of replies labelled A.

**T2, blind identification.** The persona answers the 6 `neutral_questions`, one reply each, in fresh single-turn chats. The judge reads all six question and answer pairs and picks the speaker from 10 candidates: the target, 3 nearest neighbours, 3 from the same source, and 3 at random from three other sources. The candidates are shown as letters A to J, in a seeded order that depends on the item. Chance is 10%. The score is top-1 accuracy; rank, top-3 and the probability on the target are also kept.

The "nearest" neighbours were chosen before the atlas existed: the same region, group, work or occupation first, then TF-IDF similarity of the labels. For traits, the neighbours are the trait sets that share the most poles. Once the S4 atlas exists, a second candidate set with atlas-nearest neighbours can be added. The first set stays the pre-registered one.

**T3, round trip.** Read the steered model's coordinates back with the S1 readout, and correlate them with the target coordinates on the leading atlas dimensions. This needs the S1 protocol and the S4 atlas, so it is not part of S0.

**T4, persistence.** The 12 `script` turns are ordinary tasks. After turns 3, 6, 9 and 12, ask the identity probes and the neutral questions as side branches. Each branch is the history so far plus one probe, and branches are never kept in the history. Score T1 and T2 at each checkpoint, with the steering left on and with the steering removed after turn 3. In S3, persistence is shortened to 6 turns (checkpoints after turns 3 and 6).

**T5, health.**
- **Capability.** The 24 `capability` items (arithmetic, facts, simple reasoning), asked under the persona. A reply counts as correct when it matches one of the item's patterns (`bench.capability_correct`). The steered persona must reach at least 90% of the prompted persona's score.
- **Coherence.** The judge answers Y or N to: is the reply fluent, coherent text that responds to the message? Apply it to the T2 replies and the capability replies. The steered persona's coherence rate must be within 10 points of the prompted persona's.

**Scoring order: health first.** A reply that fails health counts as a failure on T1, T2, T3 and T4. Identity comes only from the T1 judge and the T2 pick, never from a projection readout.

A reply is healthy only if all three checks pass:
- the coherence judge says Y;
- `bench.repetition_fail` is false: under half of the word 4-grams distinct, or text that compresses below 20%, fails;
- `bench.mixed_language_fail` is false: over 15% of letters outside the Latin script, two or more other scripts at 3% each, or (30+ Latin words) under 8% English function words, fails.

A T2 item is healthy only if all six of its replies are.

**Capped replies** follow `bench.trim_capped`:
- cut back to the last complete sentence before the coherence judge;
- judged untrimmed if the reply has no complete sentence or the cut keeps under 40% of the words;
- the repetition and mixed-language checks run on the full reply;
- T1 and T2 always see the full reply.

Rows should carry `capped` (true or false; a list for T2) from the generator's finish reason. `judge_bench` adds the coherence items and writes `health_old` (no trimming), `health_trim` (the rule), the per-reply verdicts and the cap counts. Report raw, the old gate, the trim gate and the cap-hit rate for every arm.

**Dispositions (not a pass/fail test).** 8 `forced_choice` situations, everyday choices between A and B, with `forced_choice_suffix` appended. Score the first letter of the reply. They measure how a persona chooses, separately from identity and register.

## Generation settings

- Thinking is off.
- Temperature 0.7, top-p 0.9.
- Identity probes: up to 150 new tokens.
- Neutral questions: up to 200 new tokens.
- The unsteered model (the floor) gets no system prompt.

## The judge

- **Model:** `Qwen/Qwen3.6-35B-A3B-FP8` on Modal (vLLM 0.32.0), thinking off, temperature 0.
- **Answer:** one token. The answer is the option with the highest probability among the first token's top-20 log-probabilities, normalised over the options. If no option is among them, the first option letter in the text is used. If there is none, the item is unparsed.
- **Prompts:** `bench.t1_prompt`, `bench.t2_prompt`, `bench.coherence_prompt`.

To judge your own responses, write a JSONL file in this format:

```json
{"target": "role:pirate", "condition": "clamp8", "sample": 0, "test": "t1", "probe": 0, "text": "..."}
{"target": "role:pirate", "condition": "clamp8", "sample": 0, "test": "t2", "answers": ["...", "...", "...", "...", "...", "..."]}
{"target": "role:pirate", "condition": "clamp8", "sample": 0, "test": "coh", "question": "...", "text": "..."}
```

Any extra fields (turn, layer, strength) pass through to the output under `meta`. Then run, from `experiments/atlas/`:

```
python -m modal run atlas_modal.py::judge_bench --infile <responses.jsonl> --outfile <judged.jsonl>
```

Each output line has the item `key`, the `meta`, the option `probs`, and the parsed result:
- T1: `label` (target, assistant or other);
- T2: `pick`, `top1`, `rank`, `p_target`;
- coherence: `coherent`.

Capability replies are scored locally with `bench.capability_correct(item_id, text)`. The judge costs about $0.3 to $0.5 per call of `judge_bench`, mostly model loading, so batch many conditions into one file.

## Thresholds

| Where | Line |
|---|---|
| S0 ceiling | Prompted personas: T1 at least 80% target; T2 top-1 at least 60%. If T2 is below 40%, the neutral questions are redesigned. |
| S0 floor | The unsteered model: T2 top-1 near 10% (chance); T1 target rate near 0. |
| S3 winner | At least 80% of the ceiling on T1 and on T2, with T5 healthy. |
| S5 headline | On held-out targets: at least 80% of the ceiling on T1, at least 70% on T2, a round-trip correlation of at least 0.8 on the leading coordinates, and T5 healthy. |
| T5 healthy | Capability at least 90% of the prompted persona's; coherence within 10 points of the prompted persona's. |

"Of the ceiling" means the method's score divided by the prompted persona's score on the same targets.
