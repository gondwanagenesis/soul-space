# W6 archetype neurons: pre-registration

27 November 2026, written before any job for this design. One of three weight-reading sessions (attention heads, the linear-attention memory, and this one, the MLPs). It follows programme revision 10 ([`docs/soul-space-programme.md`](../../docs/soul-space-programme.md)).

Diego's words set the target:
- "i dont care about individual identities it remembers though. im more interested in the primordial archetype of identity space, mapping that. individuals are just windows into it. no name specific";
- "i dont want guess the archetypes, i want them to arise naturally from the data. this is the true realm of souls".

**Design.** The catalogue's personas are the data, and the 27B's MLP weights are the lens. Components are found without labels or word lists, kept only if they are stable, found by two methods, and span sources. They are named afterwards.

**Superseded draft.** An earlier draft of W6 looked for the memory of named individuals (famous against obscure gods and characters). Revision 10 dropped it before any analysis. One job of it had already started and was let run (about $0.05). Its outputs are not analysed and not kept in the repo.

## Model and rules

- **Model:** `huihui-ai/Huihui-Qwen3.8-27B-abliterated`, revision `739e3c5b89849f6c238ce1e5b70008612ae42cdd`. It has 64 layers, a width of 5,120, and 17,408 SwiGLU neurons per MLP.
- **Reading:** tensors are read by byte range, as in [`scripts/weights_census.py`](../../scripts/weights_census.py).
- **Norms:** every RMSNorm scales by (1 + stored weight). The superseded job checked this: the stored layer norms sit near −0.2 to 0, and the final norm near 0.94.
- **Compute:** CPU only, weights only. No text is generated and the model is never run end to end.

## Data

All catalogue personas except real people: 9,926 in all.
- Fiction characters based on real people are left out.
- The empty default persona is left out.

| Source | Personas |
|---|---|
| self (invented by the model) | 2,582 |
| fic | 2,071 |
| ph (PersonaHub) | 2,000 |
| pan (gods, demons, spirits) | 1,727 |
| occ | 939 |
| role | 275 |
| trait | 232 |
| agent | 100 |

The text of each persona is its description, `instructions[0]`. For example: "You are Dievas, the supreme being from Baltic, associated with sky, creation and fate."

## The lens

Each description token is processed alone, as in the chain of the superseded draft. h₀ is the token's input-table row. Then h₍L+1₎ = h_L + MLP_L(norm(h_L)) for layers 0–31 ("early to middle"), with attention skipped. At each layer every neuron's activation (SwiGLU: silu(gate·x) · (up·x)) is recorded: 32 × 17,408 = 557,056 neurons.

A persona's response is the mean, over its description's tokens, of those activations.

**Limits, stated in advance.**
- The lens is context-free. A persona's response is a fixed neuron profile per token, averaged over the description's tokens.
  - It sees which neurons a description's words drive, not what the model builds from them in context.
  - Word order, negation and composition are invisible.
- Attention and position are absent, so deep layers see states the real model never has.
- A component found here is structure in the catalogue's descriptions as the MLPs read them, word by word. Whether the model uses it in a real prompt is for the steering and atlas sides to test.
- Because of this, the two text baselines below are part of the test: they say what the weights add beyond the words.

## Measures computed on Modal ([`w6_modal.py`](w6_modal.py))

1. **Standardising.** Each neuron is z-scored over the 9,926 personas. A neuron whose sd is below 1/1,000 of its layer's median sd is left out (z = 0). Every neuron then weighs the same.
2. **Sketch of all 557,056 neurons.** For each layer, a Gaussian random projection to 1,024 numbers (seed = layer). It is summed over layers 0–15 and 16–31 separately.
   - This is done per unique token. A persona's sketch is the mean of its tokens' sketches, exact by linearity.
   - The sketch keeps inner products between personas to within a few percent, so PCA, ICA and clustering on it stand for the same on the full neuron matrix.
3. **Neuron panel** (for NMF and for naming).
   - Per layer, the 128 neurons whose persona responses are best explained by that layer's own top 64 persona components (randomised SVD): 4,096 neurons.
   - For each panel neuron:
     - its z-responses over personas;
     - the 15 tokens its down_proj column most promotes, and the 15 it most demotes, read through the output table (scaled by 1 + final-norm weight, centred over the vocabulary).
4. **Baselines without the MLPs.**
   - (a) Bag of tokens: TF-IDF over each description's token ids, computed locally.
   - (b) Mean input embedding: z-scored and sketched to 256 numbers.
5. **Name-removed variant (secondary).** For gods, fiction, self-invented and agent personas, the persona's name tokens are removed from its description. Fiction then keeps only its work's title.

## Analysis ([`w6_analysis.py`](w6_analysis.py), local)

1. **Remove source.** Subtract each source's mean sketch (within-source centring). This is the primary analysis, so that no component can be a source separator. The same steps without removal are reported as a check.
2. **The null: shuffled personas.** Within each source, pool all tokens of its descriptions and deal them back into pseudo-descriptions of the same lengths, for five draws (seeds 0–4).
   - Kept: the lens, each source's vocabulary and template, and every length.
   - Destroyed: which words go together in one description.
   - A component the null also produces comes from the lens and the vocabulary, not from the personas.
3. **Dimension d.** The number of leading PCA eigenvalues of the real data that exceed the 95th percentile of the same-rank eigenvalue across the five null draws (capped at 60).
4. **ICA.**
   - Method: FastICA (logcosh, unit-variance whitening) on the top-K principal component scores, for K in {5, 10, 15, 20, 25, 30, 40, 50, 60} up to d.
   - Resampling: 20 subsamples of 80% of the personas, each refitted (PCA then ICA). Each subsample's components are matched to the full-data components by the Hungarian method on |correlation| of persona scores over the shared personas.
   - A component's stability is the median matched |correlation|. It is stable at ≥ 0.9.
   - K = the value with the most stable components (ties go to the smaller K).
   - Each component's sign is set so its heavier tail is positive.
5. **Clustering.**
   - Method: k-means (10 starts) on the whitened top-K component scores, for k in {5, 10, …, 60}.
   - Stability: the mean adjusted Rand index between pairs of 80% subsample fits, on their shared personas (10 pairs).
   - k = the most stable value. The clustering counts only if that ARI ≥ 0.6.
6. **Agreement of two methods.** ICA component c agrees with the clustering if some cluster g, with n_g members, holds at least half of the top n_g personas by c's score. Clusters under 20 members or over a quarter of all personas do not count.
7. **Cross-source.** The tail of c is its top 200 personas. Component c is cross-source if:
   - at least 3 sources have 10 or more personas in the tail;
   - and no source has more than 80% of it.
8. **Archetype** = stable, agrees with the clustering, and cross-source.
9. **Against the null.** Steps 4–8 are run, with the same K and k, on each of the five null draws.
   - Real structure: the number of archetypes in the real data exceeds the largest null count.
   - If it does not, the finding is "no archetype beyond the lens's own word structure".
   - The same comparison is made for the number of stable ICA components.
10. **NMF (third method, reported, not required).**
    - Data: the panel's within-source-centred z-responses, split into positive and negative parts (9,926 × 8,192).
    - Fit: NMF with K components.
    - Report: each ICA archetype's best NMF partner by |correlation| of persona scores.
11. **What the weights add.**
    - The same pipeline runs on baseline (a) TF-IDF, cut to 1,024 dimensions by truncated SVD, and on baseline (b) the embedding sketch.
    - Each archetype is matched to the baseline components by |correlation| of persona scores.
    - An archetype with no baseline partner at ≥ 0.5 counts as the MLPs' own.
    - Otherwise it is "already in the words" (a) or "already in the input table" (b).

## Naming, only after steps 1–9 are fixed

For each archetype:
- the 20 top-loading personas, with their source;
- the 20 tokens whose sketch rows point most along it, among tokens used by at least 5 personas;
- the panel neurons most correlated with its score, and what they write. A neuron that falls as the score rises contributes its demoted tokens, so the sign is respected;
- depth: the share of the score that comes from layers 0–15 against 16–31.

No archetype is named, listed or predicted before this step. The registration fixes the criteria, not the content.

## Outputs and budget

- **Files:**
  - `w6_results.json`: tests, counts and names.
  - `findings.md`: the criteria beside the results, the archetypes with their windows and writes, the null, the baselines, and the limits.
  - `w6_raw.npz`: the sketches and the panel (kept out of git).
- **Budget:** Modal app `pspace-weights`, one CPU job, about $0.15 by the superseded job's measured speed. The whole task stays under $0.30 including the superseded job.
- **Changes:** any change after the job is listed under "Amendments" with its reason.

## Amendments

**1. Concentration test.** Made on 27 November after a synthetic check of the analysis code, while the real job was still running and before any real result existed.

- **What the check showed.**
  - The pipeline was run on a fake catalogue with six planted cross-source archetypes, each a group of tokens that point the same way in the token table and that co-occur in descriptions. It found them.
  - The step-9 null found them too. It keeps the token table, and a direction carried by a group of similar tokens appears whatever the descriptions are. So step 9's count test cannot fail for such directions.
- **What is added.** For each component, the variance of its score over the real personas is compared with the variance along the same direction in 20 shuffled draws (seeds 0–19; the first five are step 9's draws).
  - *Concentrated* = real variance above all 20 draws (p < 1/21). It means the descriptions gather the component's words more than random redealing of the same words does.
  - On the synthetic data, the planted archetypes gave ratios near 3. A negative control, with the same tokens scattered at random, gave ratios near 1 and d = 0.
- **What is reported.** Archetypes as registered (step 8), and archetypes that are also concentrated. The second is the main count. Step 9's comparison is reported as registered.
- **Also fixed.** If d < 2, no component counts.
- **Implementation details fixed at the same time:**
  - the k-means stability fits run in parallel threads;
  - the baselines (step 11) use the lens's K rather than choosing their own, so that like is compared with like.

**2. Template-preserving null (after the registered result).** Made on 27 November after the first real run, and so after the registered result was seen.

- **What was seen.**
  - The registered null gave d = 0: no real eigenvalue exceeded the null's 95th percentile. The null's leading eigenvalues were 4–5 times the real ones.
  - Diagnosis: the null's first component is carried by template and function tokens ('.', ' are', ' from', ',', 'You'). Every real description has "You" exactly once (variance 0 across personas). Redealt descriptions have it 0–2 times (variance about 1).
  - So the registered null adds variance that real descriptions cannot have, and step 3 compared the real data with a noisier world. This contradicts the registration's own claim that the null keeps "each source's template".
- **What changes.** In each source, a token found in at least half of the source's descriptions is template. Each description keeps its own template tokens, and only the remaining tokens are pooled and redealt, at each description's own count. Steps 3, 9 and amendment 1 use this null.
- **What stays on the record.** The registered null's result (d = 0) is reported beside the amended one in `w6_results.json` ("dimension_registered_null") and in the findings.

**3. Exploratory pass (not registered).** Even the amended null left the real eigenvalues level with the null's (ratio about 0.9–1.0 at ranks 10–40). That is d < 2, so no component can count under the registration.

To see what lies under that floor, one pass lifts the d gate and scans the whole K grid. Every other rule is kept: stability, k-means agreement, cross-source, concentration. Its output is `w6_results_explore.json`, and findings label everything from it as exploratory.
