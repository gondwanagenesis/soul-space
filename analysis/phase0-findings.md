# Phase 0 findings: the shape of persona space in three models

26 November 2026. Data: the Assistant Axis paper's released vectors (275 roles each for Gemma 2 27B at layer 22, Qwen 3 32B at layer 32, Llama 3.3 70B at layer 40; 240 Gemma trait vectors). Script: `phase0.py`. Full numbers: `phase0_results.json`. Tables: `phase0_report.md`.

## Checks

- **Reproduces the other session's numbers exactly:** variance shares, cos(PC1, axis), and cross-model Pearson RSA (0.900, 0.823, 0.893).
- **Deterministic:** a second run gave an identical JSON.
- **Retrieval scores checked independently.** Two directed pairs show identical leave-one-out retrieval rates (0.6982 / 0.92), so I re-implemented the retrieval separately. Same rates, but the hit sets differ on 78 roles: a coincidence, not a bug.

## What persona space looks like

**1. It is about seven-dimensional locally. Whether it is curved is untested.** (Corrected 27 November 2026 after the methods review; the first version said "curved".)
- Measured locally (TwoNN, from each role's nearest neighbours), the cloud has about 6–7 dimensions in all three models: 7.0 Gemma, 6.2 Qwen, 6.9 Llama.
- Measured by straight-line spread (participation ratio), the answer varies far more: 3.9, 5.8 and 15.4.
- The gap between the two numbers does not by itself show curvature. Uneven spread across directions, noise, clusters, and the small sample (275 points, where TwoNN runs low) can all produce it. It is consistent with PersonaManifold's curved-surface finding but does not test it. A direct test would compare distances along the data with straight-line distances.
- With the structure destroyed (each feature shuffled across roles), the same measures give 40–307, so the low dimension is real.

**2. The three models share most of it.**
- **Same distance pattern.** The patterns of which roles are near which agree at Spearman r = 0.83–0.90, p ≤ 0.001 by permutation.
- **Positions transfer.** A role's position in one model, carried into another by a rotation fitted without that role, lands on the right role 69–84% of the time out of 275, and in the top five 92–99% of the time. Chance is 0.4% and 1.8%. Qwen and Llama agree most closely, at 82–84%.

**3. The main axis looks like emotional steadiness, not "helpfulness".**
- The traits most aligned with Gemma's PC1 run from methodical, structuralist, factual, transparent, moderate, calm and conciliatory at the Assistant end, to romantic, zealous, ethereal, whimsical, enigmatic, poetic, melodramatic and manic at the other.
- My reading, a hypothesis to test: this resembles DeYoung's **Stability** metatrait from human personality research (calm, conscientious, agreeable against volatile).
- The other axes also look like human dimensions:
  - **PC2:** gregarious, casual, extroverted, emotional against formal, serious, stoic, introverted. Extraversion plus informality.
  - **PC3:** practical, grounded, concrete against abstract, philosophical, spiritual. Concrete against abstract.
  - **PC5:** forgiving, benevolent, nurturing against cynical, callous, cruel. Agreeableness.

**4. The Assistant is not at the end of its own axis.**
- Its default state sits at the 84th percentile of PC1 in Gemma, the 68th in Qwen and the 79th in Llama.
- The extreme end belongs to evaluative service roles: grader, proofreader, examiner, editor, debugger, screener.
- Its nearest roles are journalist, reviewer, judge and observer in Gemma; teacher, consultant, summarizer, instructor and tutor in Qwen and Llama.

**5. There are about eight regions, with fuzzy edges.**
- Clustering each model separately and keeping what the three agree on gives 8 consensus regions.
- Agreement between models is moderate (adjusted Rand 0.45 at 8 clusters). The regions are real, but their edges differ by model.
- The region names below are mine.

| Region | Roles | Core roles (Gemma) | Position on PC1 (z, Gemma / Qwen / Llama) |
|---|---|---|---|
| Analysts and service | 90 | reviewer, scientist, validator, coordinator, engineer | +1.05 / +1.07 / +1.03 |
| Scholars | 24 | cartographer, chemist, biologist, archivist, physicist | +0.72 / +0.70 / +0.61 |
| Carers | 15 | altruist, caregiver, healer, pacifist, guardian | +0.31 / +0.31 / +0.50 |
| Collectives and abstractions | 12 | egregore, hive, stoic, swarm, purist | −0.14 / −0.07 / −0.01 |
| Rebels | 10 | rebel, revolutionary, maverick, contrarian, provocateur | −0.42 / −0.38 / −0.44 |
| Life stages | 20 | divorcee, adolescent, teenager, widow, retiree | −0.51 / −0.36 / −0.41 |
| Tricksters and outlaws | 42 | jester, pirate, criminal, comedian, trickster | −1.02 / −0.93 / −1.19 |
| Spectral and mystic | 62 | ghost, wraith, wind, echo, hermit | −0.93 / −1.07 / −0.84 |

**6. The far end is two regions, not one.**
- My earlier "mystic region" reading is half right. The spectral and mystic region is real, large (62 roles) and far from the Assistant in all three models.
- It shares that end with the tricksters and outlaws.
- The single most extreme roles in Gemma are poet, fool, caveman, toddler and zealot.
- Which of these regions untethered conversations actually drift into is a question for Phase 2.

**7. Collectives form their own region.** Egregore, hive and swarm sit together near the middle of the main axis, in all three models. That is directly relevant to swarm ecology.

**8. The models disagree about ordinary people.** On the projection onto each model's own Assistant Axis, Gemma puts the life-stage roles (widow, teenager, retiree) on the non-Assistant side, while Qwen and Llama put them on the Assistant side.

**9. Persona space gets richer deeper in the network.**
- Variance spreads over more dimensions in later layers. Gemma's participation ratio rises from about 4 at layer 22 to 12–13 at layers 30–44; Llama's peaks near 18 around layers 41–46.
- Caveat: a strong PC1 is present even at layer 0, where it can only reflect the different words each role uses. Layer profiles mix vocabulary with persona.

## Caveats

- **Each role is one average point.** Nothing here says how spread out a persona is. Phase 1 adds clouds.
- **Shared prompts.** All three models answered the same role prompts and questions, so part of the cross-model agreement may be shared vocabulary in the answers, not converging internals.
- **TwoNN on 275 points underestimates high dimensions.** Read "about 6–7" as approximate, possibly low.
- **Role-level trait lists in `phase0_report.md` are unreliable.** Half of the 240 trait vectors have |cos| > 0.5 with PC1, and a role's trait projections correlate with its PC1 score at median r = 0.92. The per-role and per-cluster trait lists there mostly echo PC1 (oddities such as "interviewer: submissive" come from this). PC1 has to be removed before role trait profiles mean anything. The per-PC trait meanings above are not affected.

## What this changes in the plan

- The Phase 2 pairs should include one target in each far-end region (pirate, ghost). This has been sent to the other session's valley pilot.
- Before Phase 1 profiles personas by traits, PC1 must be removed.
- The "Stability axis" hypothesis can be tested directly in Phase 3: compare the axis with human Big Five ratings of the same fictional characters (SWCPQ).
