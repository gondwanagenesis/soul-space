# R3 reply side and the prompt-to-reply fit: pre-registration

27 November 2026, written before any R3 data exists. Step R3 of the revised route ([`docs/master-plan.md`](../../docs/master-plan.md), section 7a). The planning session approved 16 short replies per persona and 8 for the knowledge conditions. R1 showed that 8 replies leave 11–29% of personas below reliability 0.8.

**The deciding test.** The prompt-side map (R2) counts as persona space only if it predicts the reply-side map on held-out personas ([`../r2-prompt-atlas/PREREG.md`](../r2-prompt-atlas/PREREG.md)). The target is a held-out R² of at least 0.7 on each of the three leading reply-side coordinates. If the target is not met, the shortfall is reported, and the prompt-side map is described as a map of the prompt text as the model reads it.

## Design

- **Model:** `huihui-ai/Huihui-Qwen3.5-9B-abliterated`.
- **Personas:** the stratified 2,407 (`plans.stratified_2000`):
  - all 275 roles, the S4 core's 300 gods, all 232 traits and all 100 agents;
  - 300 each (seed 0) of fiction, PersonaHub, occupations, real people and self-generated personas;
  - plus the default.
- **Prompt:** R1's canonical form (`plans.canon_x`), the same text as in R2.
- **Questions:** the 16 atlas questions, one reply each. Temperature 0.7, at most 64 tokens. Halves of 8.
- **Knowledge conditions:** for the 300 fiction characters and 300 people in the set (the S4 core already holds the gods' knowledge runs):
  - name only, description only, invented name only (`plans.invented_name`);
  - the 8 questions of half a.
- **Readouts at layer 16:**
  - the reply average;
  - the last prompt token, which matches R2's readout up to the question set.
  - Stored as persona means (full width) and split halves, and per request as 1,024-d projections.
- **Requests:** 52,928.

## Measures

1. **Reliability.**
   - Spearman-Brown split-half (8 against 8) per persona.
   - **The gate:** at least 90% of personas at 0.8. Reported by source.
2. **The prompt-to-reply fit (the deciding test).**
   - X: the R2 prompt-side persona means of the 9B (two questions, full width).
   - Y: the R3 reply-average persona means.
   - Ten-fold cross-validation over personas (seed 0). Within each fold:
     - the reply-side coordinates are the top 10 principal components of the training Y;
     - X is reduced to its top 256 training components;
     - ridge regression, with the penalty chosen by 5-fold inner cross-validation from 10^-2 to 10^5;
     - held-out personas are predicted and projected on the training components.
   - **Reported:**
     - held-out R² per component, pooled over folds;
     - R² on the whole reply vector, variance-weighted;
     - the noise ceiling per component, from the split-half reliability of the held-out component scores.
   - **Passes** if R² is at least 0.7 on each of components 1–3.
   - **Baselines:** the same fit from the canonical prompt text embedded with `all-mpnet-base-v2` and with `Qwen3-Embedding-0.6B`. The question is whether the model's state predicts better than the words.
   - **Within sources:** R² after the source means are removed from X and Y, so the fit is not just the source split.
3. **The three people maps** (D10; the methods review's display rules).
   - **Raw:** all 2,983 people on the prompt side (R2), and the 300 on the reply side.
   - **Balanced:** people resampled to equal counts per continent × gender cell (100 repeats). Reported:
     - how much continent, gender and era explain the raw map (R² on PCs 1–3);
     - participation ratio, raw and balanced;
     - the share of each cell among the nearest neighbours.
   - **Individual beyond category:** each person's residual after an additive model of occupation (Pantheon domain on the reply side, where 300 people are too few for occupations), era, continent and gender.
     - On the reply side, a person counts as individual if the residual's split-half Spearman-Brown is at least 0.5.
     - On the prompt side, a person counts as individual if the real name alone ranks its own description first (R2's rank test). A replication across questions would be trivially high, because both questions share the prompt.
     - People who fail appear only in their category cloud.
   - Maps label people as "the model's portrayal". No generated text is published as their words.
4. **Agent personas.**
   - Their place in both maps: distance to the default against the median distance of roles, and their nearest neighbours by source.
   - Named against unnamed agents.
5. **Knowledge with short replies** (300 fiction characters, 300 people).
   - Rule 3 as clarified: a bootstrap over the 8 questions (1,000 resamples, seed 0); known if the 5th percentile of d(invented, desc) − d(real, desc) is above 0.
   - The rank test: people by figure, fiction by work.
   - People by HPI quartile.
   - Agreement with R2's prompt-side knowledge for the same figures.
6. **Short replies against long.** For the S4 core: RSA between the R3 short-reply map and the S4 160-token map. Gods share the prompt between the two; roles do not, since R1 changed their form. So it is reported for gods and for all 575.

## Cost

Estimated from R1's measured speed: about $1.2 on the ledger, or about $1.6 billed. `scripts/spend_report.py` runs before the launch. If the bill shows the atlas side would pass its $4, the planning session is asked first.
