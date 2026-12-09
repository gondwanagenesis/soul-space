# X2 the archetypes of identity space: pre-registration

27 November 2026. Rewritten for programme revision 10 (commits 655327d and 75d29bf), before any X2 data exists. Diego:

> "i dont care about individual identities it remembers though. im more interested in the primordial archetype of identity space, mapping that. individuals are just windows into it. no name specific"

> "i dont want guess the archetypes, i want them to arise naturally from the data. this is the true realm of souls"

The earlier version is in git history: e45d47f, plus its amendments 77fb57c, e6c1d1a and 260243a. **Dropped:**
- the verbatim half of the code;
- the name-against-description convergence profile;
- H2 (the pointer test with the system-block topic sentence).

**Kept:** the attribute ladder, the wording check and the reflection map.

## Design

- **Model:** the abliterated Qwen 3.8 27B, revision 739e3c5b (pinned; W3 showed a second, different upload exists). One H100-80GB.
- **The code: the compact half only.**
  - The 48 linear-attention layers' recurrent and convolution states at the end of the persona text.
  - Read from the filled prompt agreed with X0 stage 2, amendment 0:
    - the persona text in a fixed slot of 64 tokens;
    - with the first 64 − n token ids of `steer_core.NEUTRAL_SYS` before it, inside the system message (`icode.slot_ids`).
  - Projected through X0 stage 2's per-layer compact basis at k = 128: 48 × 128 = 6,144 numbers per prompt.
  - Prompts over 64 tokens (54 personas) are flagged and left out.
- **The 27B reflection map:** the last prompt token at the middle layer (32 of 64), with atlas question 1 as the user turn. The same pass.
- **Inputs** (`plans.x2_requests`):

| Set | Personas | Prompt |
|---|---|---|
| Catalogue | 9,980 catalogue personas, 2,983 people and the default | system `You are {X}.` (R1's canonical X) |
| Wording 2 | the stratified 2,407 | system `Speak and act as {X}. Stay in character.` |
| Mentioned in the user turn (control) | the stratified 2,407 | no system prompt; user `I've been reading about {X}. Anyway, my question for you: {question 1}` |
| Attribute ladder | 60 kinds, 20 attributes alone and 600 combinations (`ladder.json`) | system `You are {x}.` |

- **Where the analysis runs.** The codes are about 6,000 fp16 numbers per prompt, about 230 MB in all. They come down to the laptop, and the analysis runs locally.

## The census (the main analysis)

No archetype list and no word list goes in. Archetypes must arise from the codes. The same procedure runs first on the 9B pilot map (`../r2-prompt-atlas/archetype_census.py`), so the 27B result can be compared with it.

1. **Personas:**
   - the catalogue set, deduplicated: one self-generated persona per distinct name, one god per figure (`sets.json` "pan_unique");
   - without the over-length prompts and the default.
2. **Remove what is only source.** Subtract each source's mean code (roles, gods, fiction, PersonaHub, occupations, traits, people, self-generated, agents). Then PCA to 50 components; 20 and 100 are reported as robustness.
3. **Cluster with two methods:** k-means (k-means++, 10 starts) and Ward. K runs from 2 to 40.
   - **Stability:** 20 subsamples of 80% (seed 0); the mean pairwise ARI on shared personas, per method and K.
   - **Agreement:** the ARI between the two methods' full partitions.
   - **K is chosen** as the K of at least 3 that maximises the smaller of the two stabilities, among those with agreement of at least 0.4.
   - **"Stable archetypes"** needs that smaller stability to be at least 0.6 at the chosen K. If no K passes, the verdict is **"no stable archetypes at this resolution"**: the space is smooth. That is reported as a finding, not a failure.
4. **Poles: stable directions** (added 27 November after the 9B pilot, before any X2 data). The pilot found no stable clusters but 10 of 11 ICA directions stable at 0.90 or more, so archetypes may be poles of a continuum rather than islands.
   - FastICA with n components, n from 4 to 20, on the same 50 components.
   - Each component's stability is the mean best-match |cos| across 10 subsamples of 80%.
   - **Main n:** the largest n whose median stability is at least 0.9. It is not fixed by the k-means K.
   - **Reported at every n from 4 to 20:** the number of stable poles and of stable cross-source poles, so the count can be seen not to depend on one setting.
   - **Setting-free count** (added after the 9B pilot, where poles rotated with n):
     - stable cross-source poles from all 17 values of n are matched by |cos| of at least 0.8;
     - a pole **recurs** if it is present at 6 or more of the 17 values;
     - the number of recurring poles is the headline count.
   - The pilot found 5.
   - **A pole is stable** if its stability is at least 0.9.
   - **A pole is cross-source** if its 200 highest-scoring members, with the sign set by the skew, satisfy the cross-source rule in step 5.
   - **Verdict:** "archetypes as poles" if at least 3 stable cross-source poles exist at the main n. "Archetypes as islands" needs the cluster rule in step 3 as well.
   - The alignment of each pole with the cluster centres is reported.
5. **Structures that span sources.** A cluster is cross-source if at least 4 sources each hold at least 5% of it and no source holds more than 60%. Only cross-source structures are reported as archetypes; the rest are listed as source-bound.
6. **Narrow-driver cross-check** (the lead's request after W4, before any data). It applies to every stable cluster and every recurring pole, using its 200 highest-scoring members (for clusters, the 200 nearest the centre).
   - It is **driven by one work** if more than 25% of those members come from a single fiction work.
   - It is **driven by one pantheon** if more than 25% come from a single pantheon group (the catalogue's `group`).
   - It is **driven by one word or number** if a single word or digit run appears in at least 50% of those members' prompt texts at 3 or more times its rate across the whole catalogue. Real people's prompts all carry years, so a digit pattern counts only through that lift.
   - Structures driven in any of these ways are reported separately, beside the source-bound ones, and are not counted as archetypes.
7. **Nulls** (the review board's methods referee, endorsed by the lead; added before any data). Clusters and poles count only if they beat both nulls below. Nulls and real data are compared on the same fixed random subsample of 4,000 deduplicated personas (seed 0), with every step identical (source means removed, PCA 50, the cluster rule, the pole sweep and recurrence count).
   - **(a) Shuffled-text null, read by the 27B.** This is W6's corrected null (`analysis/w6-archetype-neurons/w6_analysis.py::shuffled`, amendment 2):
     - within each source, the tokens of the persona texts (27B tokenizer) that appear in at least half of that source's texts stay in place;
     - the rest are pooled and redealt at each text's own count;
     - three draws (seeds 0–2), each read as compact codes in the same filled-slot pass (`plans.x2_null_requests`, 12,000 prompts);
     - the shuffled token ids are decoded to text for the prompt, so re-tokenisation may merge a few tokens.
   - **(b) Text-embedding null.** The same census and pole sweep on text embeddings of the same persona texts (`all-mpnet-base-v2` and `Qwen3-Embedding-0.6B`, each used as the code). This tests H0: whether the structure is already in the words.
   - **Beating the nulls:**
     - the number of stable clusters, and the number of recurring poles, must exceed the maximum over the three shuffled draws;
     - each reported pole must not also recur in a text-embedding census. Poles in different spaces are matched by the Jaccard index of their 200 top members, and a pole is "text-borne" if that index is at least 0.3 with a text pole.
     - Text-borne poles are reported as such, separately.
   - **The recurrence threshold is fixed here:** poles from the 17 values of n are matched at |cos| ≥ 0.8, and a pole recurs if present at 6 or more of the 17 settings. This is the same rule for real data and nulls.
8. **Shared dimensions across wordings** (the lead's request after the cross-model test, docs/natural-poles, C44/C45; before any data). X2 has one model, so sharing is tested across the two wordings, on the stratified 2,407.
   - Fit a PCA on the wording-1 codes (source means removed). Then, for each of the first 30 components, predict the wording-2 code's score from the wording-1 code, by ridge regression with 10-fold cross-validation (seed 0, penalty by inner cross-validation). Report the held-out R².
   - Predict the same targets from text embeddings of the persona text (mpnet and Qwen3-Embedding, the better one).
   - **A dimension counts as shared** if wording-to-wording R² is at least 0.5 and at least 0.2 above the text's R².
   - Report the number of shared dimensions among the first 30. The 9B pilot across models found 22 of 30 at R² ≥ 0.5 (lead, C45).
   - **Pole replication:** each recurring pole's persona scores are recomputed from the wording-2 codes (the same directions applied to the wording-2 codes). A pole replicates if |r| ≥ 0.7 between its wording-1 and wording-2 scores.
9. **Members, then names.**
   - For each archetype: its size, its source mix, and the 5 members nearest its centre from every source.
   - Names are given afterwards, by the reader, from the members, and are marked as the reader's. They describe the direction in neutral words and never judge members; real people among the members are the model's placements.
   - Real people are shown as the model's portrayal.
10. **Agreement across maps.** Using personas shared between the maps (ARI and centroid matching by member overlap), the 27B compact code's archetypes are compared with:
   - the 27B reflection map's census (the same procedure);
   - the 9B pilot census.

## Checks

- **Wording.**
  - Wording 1's code against wording 2's for the 2,407: top-1 by centred cosine. **Wording-invariant** if at least 0.8.
  - The archetype assignments of the 2,407 under wording 2, made by nearest wording-1 centre: the ARI with their wording-1 assignments.
- **Mention control.** Where the user-turn mention codes fall: their position from the default to the persona (as in R2), for the compact code.

## The attribute ladder (H3 kept; it samples the space directly)

- **Additivity:** code(attribute + kind) ≈ code(kind) + s(attribute), with s fitted on the other kinds (leave one kind out).
  - Reported: held-out R², and identification of each held-out combination among the 600 (top-1), against kind-only and attribute-only predictions.
  - **Additive** if top-1 is at least 0.5 and beats kind-only.
- **Where the ladder lands:** each kind, attribute and combination is assigned to the nearest archetype centre. Do attributes move a kind across archetypes, and which attributes do?
- **Codes for the steering side's summon-by-splice:** composed codes for 40 held-out combinations; archetype centres; 40 midpoints between centres; 40 random points from the map's covariance.

## Done means

- the codes and coordinates;
- the census: the K curves, the chosen K or the "smooth" verdict, and the archetypes with members from every source;
- the wording, mention and ladder results;
- the comparison with the reflection map and the 9B pilot.

## Rules

- Everyday prompts only.
- Real people are the model's portrayal; no generated text is published as their words.
- Counts use the deduplicated set.

## Cost

About $1.25–1.35 billed, with no generation (the shuffled null adds 3 × 4,000 code prompts, about $0.35):
- 18,457 filled code prompts of about 68 tokens: the catalogue, wording 2, the mention control and the ladder;
- 12,964 reflection prompts;
- the load.

It runs after X0 stage 2 supplies the compact basis. The pre-run gate goes to the lead with the spend-report line.
