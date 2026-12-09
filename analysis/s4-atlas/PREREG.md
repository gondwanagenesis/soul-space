# S4 atlas, core run: pre-registered analysis

Written 27 November 2026, before any S4 data was generated. The protocol comes from S1 ([`../s1-measurement/findings.md`](../s1-measurement/findings.md)). Anything not listed here is reported as exploratory.

## Runs

| Run | Model | Personas | Conditions |
|---|---|---|---|
| `q35-9b-abl__s4core` | `huihui-ai/Huihui-Qwen3.5-9B-abliterated` | the core 576: 275 roles, 300 pantheon figures, the default | `frame` for all. The 300 pantheon figures also get `name`, `desc` and `twin`. |
| `q35-9b__s4roles` | `Qwen/Qwen3.5-9B` (original) | 275 roles and the default | `frame` |

## Protocol (fixed by S1)

**Prompt.** One frame for every source: `You are {X}.`
- For named figures, X is the name plus a factual description.
- For everything else, X is the persona's own description.
- For roles, X is the role noun with its article ("a pirate").
- The default gets no system prompt.

**Questions.** The 16 in [`../s1-measurement/atlas_questions.json`](../s1-measurement/atlas_questions.json), one reply each. Split halves are 8 and 8, as listed there.

**Generation.** Temperature 0.7, top-p 0.9, up to 160 tokens, thinking off, no judge filter (S1 rule 5).

**Readouts.**
- **Primary:** the mean of the residual stream over the reply tokens at layer 16 (the middle layer).
- **Secondary:** the state at the last prompt token at layer 16, and the mean over the first 32 reply tokens.
- **Saved:**
  - every reply's full-width vector at layer 16 (primary and last token);
  - all-layer means per persona and condition;
  - full-width split-half means at layer 16.

## Analyses and their pre-set criteria

1. **Reliability.** For each persona, Spearman-Brown split-half reliability of the primary readout (8 replies against 8, centred on the mean over personas, Pearson r over dimensions). **Done line:** at least 90% of personas at 0.8 or more. Personas below 0.8 are listed and faded in every figure.

2. **Coordinates.**
   - **PCA.** Run on the primary-readout means of all core personas, centred on their mean.
   - **Coordinates.** Each persona's coordinates are its scores on the first 50 components.
   - **Axes.** They are left unnamed. The core has no outside ratings, so axes may be described only by which personas sit at their ends.

3. **Dimension counts, as a range beside a noise ceiling.** Done on a source-balanced sample: all 275 roles and 275 pantheon figures drawn with seed 0.
   - (a) **Split-half replication.** Fit PCA on the half-A means. Project the half-B means onto those components. Count the components whose A and B scores correlate across personas at r ≥ 0.7, and separately at r ≥ 0.5.
   - (b) **Noise ceiling.** The noise covariance is the covariance of (A − B) / 2. Count the eigenvalues of the persona-mean covariance that exceed the matching eigenvalue of the noise covariance. Report the share of total variance that is reliable: 1 − trace(noise) / trace(total).
   - (c) **Reported but not counts:** participation ratio and TwoNN.
   - The headline is the range from (a) and (b).

4. **Regions.**
   - **Method.** Ward clustering on the reliable components from 3(a) at r ≥ 0.5, for k from 4 to 15.
   - **Choosing k.** The k chosen is the most stable one: the highest adjusted Rand index between the clusterings of the half-A and half-B means.
   - **Check against source.** Each region is compared with the source labels (roles against pantheon). A region whose members are 90% or more from one source is labelled a source region and is not reported as a persona region. The adjusted mutual information between regions and sources is reported.

5. **Knowledge score, pantheon.**
   - **Known (S1 rule 3).** A figure counts as known if d(name only, description only) < d(name only, twin), on the primary readout. The twin is an invented name with the same description.
   - **Continuous score:** (d(name, twin) − d(name, description)) / d(name, twin).
   - **Exploratory:** d(name, description) < d(twin name only, description) is not in this run.
   - **Outside check:** the Spearman correlation of the score with Wikidata sitelinks. The prediction is positive.

6. **Original against abliterated, on the 275 roles and the default.**
   - **Measures:**
     - the cosine of each role's role-minus-default direction between the two models at layer 16;
     - RSA, the Spearman correlation of the two pairwise-distance matrices;
     - leave-one-out Procrustes retrieval: the share of roles mapped to themselves, top-1.
   - **Text-embedding baseline.** The same RSA between each model and a text embedding of the frame prompts (`Qwen/Qwen3-Embedding-0.6B`). Agreement between the models counts as more than shared text only if the model-to-model RSA exceeds both model-to-embedding RSAs.

7. **Against the paper's released vectors.** RSA between our 9B role geometry (layer 16) and the released role vectors:
   - Qwen 3 32B at layer 32;
   - Gemma 2 27B at layer 22;
   - Llama 3.3 70B at layer 40.
   Each comes with the same text-embedding baseline.

## Not in this run

- The three people maps.
- The rest of the catalogue: fiction, PersonaHub, occupations, traits, real people, self-generated personas and agent personas.

These wait for Diego's budget decision. The planning session's note of 27 November says only the core fits now.
