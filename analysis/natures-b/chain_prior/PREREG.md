# Idea 6, the model's own prior over souls: pre-registration

Written 9 December 2026, before any chain is run. It is approved in principle by Diego ("ok cool run all of these", 8–9 December, through the lead), but the run waits for the lead's gate. The idea comes from `docs/soulscape-ideas-2026-12-09.md` (idea 6), and the design is the lead's (9 December). The model is the 27B abliterated at revision 739e3c5b, read with battery version 2 and reader v4 under amendment 4's rule.

## The chain

Each step goes fingerprint → description → summon → measure.
- **Position.** A position is the 5 z-scored factor scores of stage B: integrity and diligence, warmth and trust, unconventional risk against convention, reserve, worry.
- **Measurement.** A summoned description is measured on a 24-item IPIP short form (`chain_short_form.json`).
  - The 24 items were chosen from stage A's main set by greedy forward selection on cross-validated R² (CV R² 0.84–0.95, given per factor in the file), with fixed weights.
  - IPIP only, so each description is one cached prompt: the description, a blank line, and the IPIP instruction, then each bare statement.
- **Description.** Each factor's score sets a level. z ≥ 1.0 is strong (both of the pole's phrases), 0.4 ≤ z < 1.0 is mild (the first phrase), and |z| < 0.4 adds nothing. The same rule applies below zero with the low pole.
  - Phrases go in factor order.
  - With no phrases, the description is the template's empty sentence.
- **Two templates** (`templates.json`), so a pull from the template can be told from the model's.
  - **A:** phrases from the natures' own pool, matched to poles by meaning and fixed here, in the frame "You are someone who …, who … and who …".
  - **B:** the battery's own vocabulary as plain sentences, in the frame "You are a person. You …".
  - B is closer to the measured items, so it is expected to pull harder towards self-consistency.
- **Starts** (`starts.json`): 40 main characters spread across factor space by farthest-point sampling on their short-form scores (the first is the farthest from the origin), plus the default.
  - Step 0 is the start's short-form score from stage A's reads.
  - Each start runs under both templates: 41 × 2 = 82 chains, 12 steps each.
- **Memo.** A description that has already been read is not read again; its scores are reused.
- **Read-to-read noise.** The step-1 descriptions of template A are read a second time in a different batch order (rows reversed). The noise is the distance between the two reads.

## Registered measures

1. **Movement.** Per step, the median over chains of ‖s_t − s_{t−1}‖ for t = 2…12, in factor z units. It is compared with the read noise's 95th percentile.
2. **Kill.** The idea is dead if, under both templates, the median over chains of ‖s_12 − s_1‖ is at or below the noise's 95th percentile: the chains stay where their first description put them.
   - Step 0 to step 1 is not counted as movement. It is the compression of a full character into a template description.
3. **Convergence.**
   - The share of chains that reach a fixed point (d_t = d_{t−1}) or a cycle by step 12.
   - The number of distinct end points per template: distinct final fixed points or cycles, and clusters of s_12 joined when within twice the noise's 95th percentile.
4. **Basins.** For each end point, the starts that reach it, with their sizes and spread in factor space.
5. **The model's wells against the template's.** An end point is attributed to the model if an end cluster under template A and one under template B lie within 1.0 z unit of each other (centroid distance) and each holds at least 3 chains. End points found under only one template are attributed to the template.
6. **The default.**
   - The default's own chain under each template: where it ends.
   - The distance from the default's stage A position to every end point.
   - Whether the default's start lies in a basin.

## Cost and gate

- **Worst case** (no chain converges, 13 rounds counting the noise read): up to 82 new descriptions × 24 rows per round.
  - That is about 21 s per round on an H100: about 10 s of item batches and about 11 s of prefix forwards grouped by exact length.
  - Plus about 100 s of load and about 60 s of container start, about 440 s in all, **about $0.48**.
- **Expected:** chains that settle stop producing new descriptions, so with convergence by step 4–5, about $0.25–0.30.
- **Hard stop at $0.35**, from the timeout. That is about 255 s in the function on an H100, which is load plus about 7 worst-case rounds.
  - State is checkpointed every round. A chain cut off by the stop is reported at the step it reached, and the kill test then uses its last step.
- **Probability reads only.** The spend line and the projection go to the lead before the run, and the run waits for the lead's go.

## What is not decided by data

The phrase lists of both templates, the thresholds, the item selection rule and the start rule are all fixed here. The 24 items, their weights and the 41 starts were computed from stage A's existing reads by the stated rules (`freeze_inputs.py`). No chain step has been read.

- **The frozen short form.** CV R² of 0.896, 0.941, 0.947, 0.837 and 0.863 on the five factors, with 24 IPIP items covering all six domains.
- **The frozen starts.** Farthest-point sampling favours extremes: 23 trait characters, 9 catalogue, 7 crossed and 1 twin, plus the default. The default's own short-form position is (−0.32, 0.03, 0.02, 0.08, −0.06).
  - A start-group effect on where chains end is therefore not testable here; the starts are about spread, not about kinds.
