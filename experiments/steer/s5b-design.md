# S5b design: from atlas coordinates to virtual tokens

Written 27 November 2026 by the steering session. **A design, not a pre-registration. Nothing here has been built or run**; it waits for the S4 atlas and for new money. Plan section: `docs/master-plan.md` S5.

## What it has to show

Set a point in persona space, get a model that is that persona, and read the point back. From coordinates alone: held-out personas at 80% of the prompted ceiling or more on T1, 70% on T2, a round-trip correlation of 0.8 on the leading coordinates, and health intact.

S3 chose the form: learned virtual tokens (92% and 100% of the ceiling on the 2B, one set per persona). S5b replaces "one set per persona, learned from its text" with "one small network, fed coordinates".

## Inputs

- **Coordinates `z`.** The S1 protocol that S4 runs: each persona's average reply vector at layer 16 of the 9B, 16 fixed questions, the frame "You are {X}.", no judge filter. `z` is its projection on the S4 source-balanced axes, scaled by the training set's spread.
- **How many axes, `k`.** Sweep 8, 16, 32 and 64. S3 warns that few axes may carry kinds of persona and not individuals (blind pick from the voice alone: occupations 0.62 to 0.75, real people 0.00, on 4 and 6 personas).

## Network

`M(z) = M0 + Σ_j g_j(z) · B_j`, giving 16 tokens of the model's hidden size.
- `B_j`: 64 shared basis prompts; `g`: a two-layer network (`k` → 256 → 256 → 64). About 2 million parameters on the 2B, mostly the basis.
- `M0` starts at the embeddings of the neutral text, as the per-persona tokens did; `g` starts near zero.
- Why a shared basis: a direct map to 16 × hidden numbers has far more freedom than a few hundred personas can pin down.

## Targets and training

- **Teacher:** the same frozen model with the persona's text prompt. **Loss:** KL(teacher ‖ student) over the teacher's reply and the closing token, as in `vprompt.py` (its batch function needs one set of soft tokens per row instead of one per batch).
- **Data:** 32 extraction questions a persona, one reply each up to 128 tokens, never a benchmark question and never a "who are you" question. Different personas share each batch.
- **Model first:** the 2B. The 9B only after the gate below.
- **Settings to start:** batch 16, 6,000 steps, Adam, validation KL on held-out questions *and* held-out personas.

## Splits

- 20% of catalogue personas held out from training and from every choice, split by group (a whole tradition or work stays on one side), stratified by source and region.
- The benchmark's 40 held-out targets are never trained on or tuned on; they are scored once, at the end.
- A stress split: leave one whole region out, to tell interpolation from extrapolation.

## Comparisons that decide whether it generalises

| Arm | Purpose |
|---|---|
| prompt, floor | ceiling and floor |
| **nearest training persona's own virtual tokens** (nearest in `z`) | the decoder must beat looking up a neighbour |
| linear map `M0 + W·z` | does the network earn its size |
| decoder trained with coordinates shuffled across personas | are the coordinates carrying anything |
| decoder | the claim |

The neighbour arm needs per-persona virtual tokens for the neighbours only (about 2 minutes each on the 2B).

## Tests

- T1, T2, T5, and T4 with the tokens kept on (the pass line). The health gate is `benchmark/bench.py`.
- **T2 needs candidate lists** for personas outside the benchmark. Build them with the benchmark's neighbour rule; this needs the atlas side.
- **T3 round trip:** re-read each reply, without the persona, through the 9B's S1 readout and correlate with the target `z`. For the 2B pilot this measures whether the *text* carries the coordinates, not the 2B's internal state.
- **One-axis edits:** move one coordinate by one spread and check that the read-back moves on that axis and little elsewhere. This is the plan's definition of an axis that can be set.
- Report every score by source. Individuals and kinds are separate claims.

## Gate from the 2B to the 9B (proposed)

On held-out personas, the decoder beats the neighbour arm on T1 and T2 by at least 10 points each (paired by persona, 95% interval above zero) and reaches at least half the ceiling on T1. If it only matches the neighbour, report that the map retrieves personas and does not create them.

## Cost, estimated, not measured

| Step | Estimate |
|---|---|
| Teacher replies, 576 core personas, 2B | $0.5 |
| Neighbour tokens (about 80 neighbours) | $1.5 |
| Decoder training, four `k` values and the two controls, L40S | $3 to $5 |
| Evaluation on about 115 held-out personas, and judging | $2 |
| **2B pilot** | **$7 to $9** (about $4 with one `k` and no sweep) |
| 9B stage | $10 to $20, as the plan says |

This is above the plan's earlier "pilot on the 2B" allowance mainly because of the controls. The smallest honest pilot is one `k`, the neighbour arm and the shuffled control.

## Open questions for the planning session

1. Is the 2B gate above the right one?
2. Which text prompt is the teacher for named figures: the catalogue frame alone, or name plus description (the only condition that bound little-known figures in S1)?
3. May the steering side build candidate lists with the benchmark's code for catalogue personas?
