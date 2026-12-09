# R2 prompt-side atlas: pre-registration

27 November 2026, written before any R2 data exists. Step R2 of the revised route ([`docs/master-plan.md`](../../docs/master-plan.md), section 7a). It maps the whole catalogue from the prompt side: the model's state at the last prompt token, with no generated text, on four abliterated Qwen 3.5 models.

**What this map is.** It is the reflection: the persona as it shows in the state after the prompt. It is not the binding, and it is not causal for identity (S2). Its validity rests on three tests set by the planning session:
- (a) it predicts the reply-side map, held out (R3);
- (b) S1's cross-description test against a text-embedding baseline;
- (c) the mentioned-not-played control.

R2 runs (b) and (c).

**Which test decides.** This was amended at the planning session's request on 27 November, after the 2B run had started and before any R2 data was opened.
- R1 found that two questions reproduce the 16-question prompt-side map at Spearman 0.997. So the prompt-side state is set almost entirely by the system prompt. Agreement across questions, or identification across questions, therefore shows only that the state is a stable signature of the prompt text.
- Whether the prompt-side map counts as persona space is decided by the three validity tests.
- **Of those, (a), prompt-side predicts reply-side (R3), is the deciding test.** It needs a held-out R² of at least 0.7 on the leading coordinates, or the shortfall is reported.
- Tests (b) and (c) are necessary checks. A map that fails (a) is reported as a map of the prompt text as the model reads it, not of the persona.

## Design

- **Models:**
  - `huihui-ai/Huihui-Qwen3.5-9B-abliterated` (the main model);
  - the abliterated Qwen 3.5 2B, 4B and 27B (`huihui-ai/Huihui-Qwen3.5-{2B,4B,27B}-abliterated`).
- **Personas:** the whole catalogue as of 27 November.
  - 7,298 personas from `catalogue/sets.json` "all": 275 roles, 1,727 gods, 2,125 fiction characters, 2,000 PersonaHub, 939 occupations and 232 traits;
  - 2,991 real people;
  - the default, with no system prompt.
  - Self-generated and agent personas join as a top-up once the steering side has merged and written them. The top-up uses the same protocol.
- **Prompt:** R1's canonical form (`plans.canon_x`, inside `You are {X}.`).
  - Roles: kind plus their own description.
  - Every other source: as in S4.
- **Questions:** atlas questions 1 and 213, the two most discriminating, one from each half. R1 found that two questions reproduce the 16-question prompt-side map at Spearman 0.997.
- **Readout:** the last prompt token at the middle layer (L // 2).
  - Stored per persona and condition as full-width means.
  - Stored per request as 1,024-dimensional random projections (seed 1234).
- **9B only:**
  - **Mention control:** on the stratified set (`plans.stratified_2000`; 2,407 after the amendment below):
    - all 275 roles, the S4 core's 300 gods and all 232 traits;
    - 300 each (seed 0) of fiction, PersonaHub, occupations and people;
    - with no system prompt: `I've been reading about {X}. Anyway, my question for you: {question}`, both questions.
  - **Knowledge conditions** for the 6,843 named figures (gods, fiction, people): name only, description only and invented name only (`plans.invented_name`, the same twins as S4), question 1.
- **Text baselines:** the same system-prompt texts embedded with `all-mpnet-base-v2` and `Qwen/Qwen3-Embedding-0.6B`, as in S1.

**Amendment, the persona list.** This also came before any R2 data was opened. The steering side merged the self-generated and agent personas into the catalogue (c9b8626) while the 2B was running.
- **Personas:** "all" in `sets.json`, without the default, is now 9,980: the sources above plus 2,582 self-generated and 100 agent personas. People are the catalogue's "people" set, 2,983: the frame minus 8 hand-checked exclusions (`catalogue/people_excluded.json`).
- **The 2B** was first launched on the earlier list, on an L4 that had no capacity. It was stopped before any extraction ran, and rerun on an H100 with the new list. No top-up was needed.
- **The stratified set** for the mention control and R3 is now 2,407. It adds all 100 agents and 300 self-generated personas (seed 0), and its 300 people are drawn from the "people" set.

**Amendment, the 27B.** Made before its run, for cost. The 2B's measured speed put R2 and R3 slightly over the atlas's $4. The 27B reads question 1 only, since R1 found that a single question reproduces the 16-question map at 0.99. Its identification curve (measure 4) is therefore not computed.

## Measures

### Validity (9B)

1. **(b) Cross-description identification.**
   - Within each source: name only against description only, both directions, top-1 and top-5, by centred cosine. The centre is the mean of that source's name and description readouts.
   - Gods (1,727) and people (2,991) are scored by figure.
   - Fiction is scored by work, because its descriptions ("a character from {work}") repeat within a work.
   - The same with each text embedding. **Passes** if the 9B beats the better embedding on top-1 for gods and for people.
2. **(c) Mentioned, not played.**
   - The mention readout's position on the line from the default (0) to the persona's canonical readout (1).
   - **Passes** if, for more than half of the 2,007, it is nearer the default than the persona.
   - Reported by source, with the median position.

### Shape and identification (each model)

3. **Shape.**
   - The participation ratio of the persona means.
   - Local dimension (TwoNN) at n = 100, 300, 1,000, 3,000 and all; random subsets with seed 0, the mean of 5 draws below 3,000.
   - Baseline: a Gaussian with the same covariance and n.
4. **Identification curve.**
   - Question 1's readout against question 213's, among all personas, on the first k principal components (k = 1 to 50).
   - Top-1, and bits = log2(n) − mean log2(rank of the true match).
   - **Labelled as not evidence** that the state encodes the persona and not the words. Both questions share the system prompt (the planning session's caveat).

### Structure (each model)

5. **Source R².** The share of variance explained by the seven sources.
6. **Role regions.**
   - Ward clusters of the 275 roles into 8 regions, per model.
   - Agreement between models by adjusted Rand index.
7. **Agreement between models.**
   - On a fixed random 2,000 (seed 0): Spearman RSA of the persona distances, and linear CKA, for every pair of models.

### Knowledge at scale (9B)

8. **Rule 3 as clarified, on one question.**
   - **Known** if d(real name, description) < d(invented name, description), on the point estimate. A bootstrap over questions needs more than one question.
   - **Rank test:** where the real name ranks its own description among the source's descriptions, compared with the invented name. Fiction is scored at work level.
   - **By fame:** gods by sitelink bins (0–5, 6–20, 21–60, 61+); people by Pantheon HPI quartiles.
   - Spearman of the continuous score, (d(invented) − d(real)) / d(invented), with sitelinks and with HPI.
   - **Prediction:** rank-first rises with fame for gods and for people, and invented names stay at chance.

### Against S4 (9B)

9. **The prompt-side map against S4's long-reply map** for the 576 core personas: RSA. Gods use the same prompt in both; roles' prompts changed with R1's canonical form. So this is reported for gods alone and for all 576.

## Cost and order

Estimated from R1's measured extraction speed:
- 9B: about $0.35;
- 27B: about $0.5;
- 2B and 4B: about $0.1 each;
- the embeddings: about $0.05.

So R2 is about $1.1 on the ledger, or about $1.5 billed. The 2B runs first, as a functional test of the new prompt-only pass.
