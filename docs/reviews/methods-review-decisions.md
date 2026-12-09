# Methods review: decisions

27 November 2026. Diego asked, before any big run: "let's really review our methods to see if they give us what we actually want for our goals."

**How it was reviewed.**
- Six independent reviewers read the plan, code and results against the seven goals. Their lenses: what the measurement captures, sampling and prompts, statistics, dynamics, generality, and goal fit.
- Every finding then faced three skeptics. A finding survives only if at least two upheld it.
- Three redesigns were drafted from the survivors, and a final critic looked for what all of them missed.

**Totals:** 59 findings confirmed (19 critical, 40 major), 15 refuted, 14 minor notes. The full findings, the three redesigns and the critic's report are in [`methods-review.md`](methods-review.md).

Many findings are the same problem seen from several angles, so they group into ten themes. Each theme has a decision, written into [`docs/master-plan.md`](../master-plan.md).

| # | Theme (findings) | Decision |
|---|---|---|
| 1 | **The vector may be wording, not persona** (G1, G2; 9 critical) | Already S1's purpose. **Added:** the readouts that see only the prompt (last prompt token, fixed probe) have no sampling noise, so they pass a reliability gate automatically. They are gated instead on cross-description identification and against a prompt-text baseline. |
| 2 | **Named figures may be placed by their description** (G3; 6 critical) | **Added to S1:** obscure figures alongside famous ones, plus invented-name controls (the same description under a made-up name). A named persona counts as known only if its name alone lands nearer its own description than invented twins do. |
| 3 | **Each source has its own template, so regions would be sources** (G3) | **Decided:** one prompt frame for every source, chosen in S1. Per-source templates are dropped before the catalogue run. |
| 4 | **The judge checks "not speaking as an AI", not fidelity** (G3) | **Decided:** keep the score filter only if S1 shows it changes the vectors. Report keep rates by source. Average within each question before averaging across questions. Fidelity claims rest on T2 blind identification and on external ratings (SWCPQ fiction), never on the judge. |
| 5 | **The questions are one genre** (G1, G7) | **Decided:** atlas questions are chosen from S1's 240 for discrimination and for coverage of five genres: self, relationships, values and choices, creative, practical. At least two are about the speaker. |
| 6 | **Dimension counts follow catalogue size and noise** (G2) | **Decided:** count by replication (cross-validated, split-half) on a source-balanced sample, and report a range. "98% of variation" is reported only beside the noise ceiling. The analysis is pre-registered before the atlas data is opened. |
| 7 | **"Valleys" are not shown, and wells need a restoring force** (G4) | **Added to S6:** a restoring-force test (perturb a settled persona, measure the return), a competing-anchor escape, and the readout's zero set from the default model's own spread. Hysteresis alone no longer counts as a well. |
| 8 | **Generality is inflated by shared text** (G5) | **Added:** cross-model agreement is compared with the agreement a text embedding of the same prompts gives. The paper's released vectors for Gemma and Llama are compared free of charge. Claims stay "abliterated Qwen" unless the bridge says otherwise. Other families stay out of scope by Diego's decision. |
| 9 | **Nothing speaks to agents in the wild** (G7) | **Added:** about 100 deployed-agent personas in the catalogue (coding agents, customer-service bots, autonomous agents, companion bots, from public system-prompt patterns), and an agent-drift run in S6. |
| 10 | **Two old claims overreach** (G1, G6) | **Corrected:** "curved" does not follow from TwoNN 7 against participation ratio 4-15; it becomes "not flat by these tests, curvature untested". "The deepest valley is the model's own identity" was a null result. The atlas page drops the terrain plate built from static means, colours points by source, and fades unreliable points. |

**Refuted (examples):** steering along the curved surface, a Gaussian mixture with BIC as the count of types, and some cost claims. All refuted findings are listed in the full file.

**Order.** Nothing here changes stage order. S1's analysis rules are committed before its data is analysed: see the master plan's S1 section, "Analysis rules, committed before analysis".
