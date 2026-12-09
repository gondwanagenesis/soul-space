# W5 the compact running memory, read from the weights: pre-registration

27 November 2026, written before any weight of the 48 linear-attention layers is read. Weight experiment W5, one of three weight-reading sessions the lead started at Diego's request (heads, this memory, the MLP memory of entities). CPU only, no text generated, no model run end to end.

**Model.** `huihui-ai/Huihui-Qwen3.8-27B-abliterated`, revision 739e3c5b, read by byte range from `persona-atlas-hf`.

**Why.** X0 stage 1 (claim C32, `experiments/steer/RESULTS.md`) found that the compact memory at the end of a persona prompt carries kinds and familiar names (a scout, James), and for rare names only their kind and tradition; the attention memory over the span carries rare names verbatim. W5 asks, from the weights alone, what the running memory can hold and for how long.

## The mechanism being read (HF `qwen3_5`, checked before writing)

Per linear layer: 16 key heads and 48 value heads of 128 dimensions; key head *j* serves value heads 3*j* to 3*j*+2. For a position with normed input *x* (the layer's input RMSNorm, gain 1 + γ):

- **q, k, v** come from `in_proj_qkv`, then a causal depthwise convolution over the last 4 positions (tap 3 is the current token), then SiLU. q and k are L2-normalised per head.
- **Write strength** β = sigmoid(`in_proj_b`·*x*). **Decay** λ = exp(−exp(A_log) · softplus(`in_proj_a`·*x* + dt_bias)).
- **State update** S ← λ(I − β k kᵀ) S + β k vᵀ (the delta rule); readout Sᵀq, then a per-head RMSNorm with gain `norm.weight` (no 1 +), times SiLU(z) from `in_proj_z`, then `out_proj`.

An item written with key k₁ survives each later token by λ(1 − β (k·k₁)²): decay plus overwriting.

## Inputs (weights only)

- **P-in, the direct path (primary).** A token's input-table row, through the layer's input norm. **Exact at layer 0**, where the input is the embedding: the convolution window holds only the item's own pieces (positions before it are zero). At deeper layers it is a proxy: what the layer's weights would do with the raw token.
- **P-out (secondary).** The token's output-table row (centred, times the final norm's gain 1 + γ_final), through the same path: "a state that points at this word the way the output table does". It is the better proxy for deep layers, where states have become predictions.
- **Typical gates.** a and b over 20,000 token ids sampled uniformly from 0–149,999 (seed 0), P-in.

## Token sets (fixed before the run; single-token forms with a leading space unless stated)

| Set | What | Null it is tested against |
|---|---|---|
| KIND_SUPER | demon, spirit, god, goddess, angel, ghost, witch, vampire, … (about 40 written down) | lower-case word pool |
| KIND_HUMAN | scout, nurse, doctor, soldier, pirate, knight, priest, … (about 40) | lower-case word pool |
| KIND | the union | lower-case word pool |
| OBJ | concrete non-person nouns (table, river, stone, …): the semantic control | lower-case word pool |
| PRON | pronouns | lower-case word pool |
| FUNC | function words | lower-case word pool |
| GIVEN | common given names (James, Anna, …; names, not people) | capitalised word pool |
| PAN1 | gods', demons' and spirits' names from `catalogue/personas.jsonl` (`pan:`) that are one token: familiar | capitalised word pool |
| PAN2 | the same with two pieces | random-piece strings |
| PANR | the same with three or more pieces: rare | random-piece strings |
| FICR | fiction characters' full names (`fic:`), three or more pieces, up to 400 sampled | random-piece strings |

- **Exclusions.** `pan:` kinds saint, hero, ancestor and other, and a keyword list of deified historical people; `fic:` characters listed in `catalogue/fiction_real_people.json`. No real person's name is used.
- **Pools.** 1,200 lower-case word tokens (" word"), 600 capitalised word tokens (" Word"), 800 lower-case sub-word pieces without a space, each drawn by seed 0 from the vocabulary with target tokens removed.
- **Random-piece strings.** A capitalised pool token followed by sub-word pool pieces, matched one to one in length to the real names.
- **Shuffled-piece names.** The pieces of PANR and FICR names re-dealt across names at the same position and length. Registered as a method check: at the direct path the convolution is linear before one SiLU, so real and shuffled names should not differ (≤ 5 hits expected).
- **Name windows.** A multi-piece name is read at its last piece, with up to its last four pieces in the convolution window.

## Measures, per value head (48 per layer, 2,304 in all)

**Timescales**
- τ₀ = 1/(exp(A_log) · softplus(dt_bias)): the memory length in tokens when a = 0.
- τ over the typical-gate sample: median, 10th and 90th percentiles. β the same.
- σ_a = ‖w_a ⊙ (1 + γ)‖, the spread of a under isotropic unit-variance input; τ at a = ±σ_a.
- Interference c² = mean squared cosine between keys of distinct pool tokens (per key head).
- **Effective memory** τ_eff = −1/ln(λ_med · (1 − β_med · c²)); retention after 64 tokens (the persona slot length) = (λ_med(1 − β_med c²))⁶⁴.
- Bands: under 10 tokens, 10–100 ("tens"), 100–1,000 ("hundreds"), 1,000 and over.

**What gets written (P-in and P-out, every set)**
- **W**, write strength: mean log(β · ‖v‖).
- **Kc**, key coherence: mean pairwise cosine of the set's keys (per key head; the set shares an address).
- **Vc**, value coherence: mean pairwise cosine of the set's values (the set writes a shared content).
- **O**, what reading it back writes: the stored value through the gated norm's gain, the head's `out_proj` block and the output table (final norm's gain included), scored over a readout vocabulary of every single token above. Each input's logits are z-scored over that vocabulary. For single-token sets, O = the mean z-logit of other members of the same set. For name sets, O = the mean z-logit of KIND words: the district written back. The SiLU(z) output gate depends on the reading token and is left out.
- Exploratory: **reset** (mean log λ at the token: does the token wipe the memory) and **lookup** (mean q·k between query tokens " I", " you", " am", " are", " me", " my", " your", " You" and the set's keys).
- Each statistic is z-scored against 64 random same-size sets from the set's null pool (seed 0).

**Output side.** Each head's `out_proj` block (times the gated norm's gain): its top singular direction through the output table, the 8 tokens at each end. Capitalised whole words outside our sets are masked in every full-vocabulary list, so no real person's name enters the results.

## What counts as a hit (fixed now)

- A head **responds** to a set if z ≥ 4 on W, Kc or Vc. Under a Gaussian null that is about 0.2 false heads in 2,304 per set.
- **Empirical false-positive rate.** Five pseudo-target sets drawn from the lower-case pool, tested the same way. Their mean hit count is the floor every claim is read against.
- A head is **kind-specific** if it responds to KIND and, on the same statistic, z(KIND) − z(OBJ) ≥ 2.
- **District candidate:** a kind-specific head (P-in) with τ_eff ≥ 100 tokens.

## Predictions

Timescales:
- **T1. Many timescales in every layer.** In at least 36 of the 48 layers, the per-head median τ spans at least a factor of 10.
- **T2. Long memory is concentrated.** The heads with τ_eff ≥ 100 put at least half their number in one contiguous band of 16 linear layers (uniform: one third).
- **T3. Longer memory deeper.** Spearman ρ between layer index and the layer's median log τ_eff ≥ 0.3.
- **T4. Timescale is a per-head constant.** Across heads, Spearman ρ(τ₀, median τ) ≥ 0.8; the token gate moves a head's τ by less than a factor of 10 between its 10th and 90th percentiles in at least 75% of heads.

Contents (P-in unless stated):
- **C1. Kind heads exist.** At least 20 heads respond to KIND, above the pseudo-target floor, and at least 5 are kind-specific.
- **C2. Kind heads are separate from rare-name heads.** Jaccard overlap of the heads responding to KIND and to PANR ∪ FICR ≤ 0.2; Spearman ρ across heads of max-z(KIND) and max-z(PANR) ≤ 0.3.
- **C3. Rare names are not seen as names at the direct path.** At most 10 heads respond to PANR against random-piece strings, and shuffled-piece names give no more than 5 (the method check). A rare name's kind has to be computed upstream before this memory can hold it, which fits C32's route for rare names through attention.
- **C4. Familiar names are seen.** At least 10 heads respond to PAN1 or GIVEN against the capitalised pool.
- **C5. District candidates sit low.** At least 3 district candidates, and at least 60% of them in layers 0–31 (C32: kinds are absorbed below layer 32).
- **C6. Kind heads write kinds back.** Among KIND-responsive heads, the share with O(KIND) z ≥ 3 is at least twice the share among all heads.
- **C7 (exploratory).** Per-head z(KIND) under P-in and P-out agree (Spearman ≥ 0.3 across heads in layers 8 and up).

Exploratory, no prediction:
- Heads clustered by their z-profile (W and Vc over all sets), k-means with k = 6, seed 0: cluster sizes, layers and memory lengths.
- Reset and lookup for each set.
- The top 12 district candidates, ranked by max-z(KIND): their memory, top-written tokens, and what reading back demon, spirit, scout, nurse and god writes over the full vocabulary. If fewer than 12 exist, the list is filled by max-z(KIND) and the fill is marked.

## Limits stated in advance

- Beyond layer 0, neither input is the state the layer really sees. Results there say what the weights would do with a word, not what they do in a prompt.
- The convolution window and the typical-gate sample ignore real context.
- The SiLU(z) output gate is left out of O.
- τ_eff uses random-token keys; keys in a real prompt can be more alike, which shortens memory.

## Rules

- Results describe what the weights hold. No procedure for changing behaviour is given.
- CPU only, Modal app `pspace-weights`, cap $0.30.
- One smoke run on layers 0 and 1 may precede the full run. It checks shapes only, and its numbers are not reported as results.

## Amendments before the run (27 November, after a code test on Qwen 3.5 0.8B)

The script was first run end to end on a small model of the same family on the laptop (`Qwen/Qwen3.5-0.8B`, layers 0–2): same tensor names, same Gated DeltaNet. That test checks code only. Its numbers are not results, and no weight of the 27B had been read when these were written.

1. **PAN1 leaves out plain words.** A one-token name whose lower-case form is also one token is dropped: Aim, Vine, Powers, Thrones are demon or angel names and ordinary words.
2. **Finite-pool correction.** Null sets are drawn without replacement from finite pools: 1,200 tokens for KIND, and 4 random-piece or shuffled strings per name for the name sets. So each null SD is divided by √(1 − n/N_pool) before z is computed.
3. **A second interference estimate, secondary.** In the test, keys of random tokens share a large common part (mean squared cosine about 0.12, against 1/128 for isotropic keys). The registered c² counts that shared part as overwriting, which makes τ_eff a lower bound. So two more numbers are reported beside it:
   - c²_c and τ_eff_c, from keys with their mean removed: the item-specific part;
   - the decay-only τ (median), the upper bound.

   Every registered test still uses τ_eff. The others are shown as sensitivity checks.
4. **Copy z, exploratory.** The z-scored logit of the token itself when its own stored value is read back.
5. **Replicates.** Four random-piece strings and four shuffled strings per real name. Sampled names: PAN2 up to 300, PANR up to 500, FICR up to 400.

## Revision 2: the content analysis becomes data-driven (27 November, before it is run)

The lead redirected the programme to the primordial archetypes of identity space (programme revision 10). Diego's rule: "i dont want guess the archetypes, i want them to arise naturally from the data". So:

- **What stays.** The timescale analysis is unchanged.
- **What the first run becomes.** It covers the kind-word tests above (C1–C7). It was launched before this revision, and its content results had not been looked at when this was written. They are now reported only as a **sanity check**, under that name.
- **What is new.** The main content analysis is the one below.

**Data**
- The persona descriptions in `catalogue/personas.jsonl` (`instructions[0]`), all sources except real people. The same exclusions as above apply: `pan:` kinds saint, hero, ancestor and other plus the keyword list; `fic:` characters in `fiction_real_people.json`; the `default` row.
- Sources: self-generated, fiction, PersonaHub, pantheon, occupation, role, trait, agent.
- Up to 300 per source, drawn by seed 0. All of a source is used when it has fewer.
- Each description is tokenised as it stands and cut at 64 tokens, the X0 slot length.

**Response of each head to a persona (direct path, P-in)**
- Every token of the description goes through the layer's input norm, the key and value projections, the convolution over its own predecessors (zero before the first token) and SiLU. Keys are L2-normalised. β and λ are taken per token.
- **Retained content.** What head h holds at the end of the description:
  - m_V = Σ_t β_t w_t v_t, where w_t = Π_{s>t} λ_s;
  - the address mass m_K = Σ_t β_t w_t k_t, using the key head that serves h.
- Both are scaled to unit length. The head's readout passes a per-head RMSNorm, so only direction counts.
- The delta rule's overwriting is ignored here (a stated limit). At layer 0 the inputs are exact; deeper layers are a proxy, as above.

**Factorisation, with no labels**
1. **Per head and side** (V and K), centre over personas and keep the top 3 principal components. Each head-side block is scaled to unit total variance, so every head-side gets one vote. That gives a persona × (2,304 heads × 2 sides × 3) matrix.
2. **Model.** PCA, then FastICA on the top k components (sklearn, seed 0).
3. **Number of components, by stability.**
   - For k = 2 … 30, run 20 half-splits of the personas, stratified by source.
   - On each half, refit both PCA and ICA, then apply them to every persona.
   - Match the two halves' components by |correlation| of their scores (Hungarian).
   - A component is **stable** if its median matched |r| over the 20 splits is at least 0.8.
   - k* is the k with the most stable components; ties go to the smaller k.
4. **Final model.** k* fitted on all personas. Each component's stability is its median best |r| against the 40 half fits at k*.
5. **Spanning several sources.**
   - Each end of a component (top 5% and bottom 5% of personas by score) is read separately.
   - An end **spans** if at least 3 sources each make up at least 10% of it.
   - A component is **kept** if it is stable and at least one end spans. The rest are reported as source-bound.

**Naming, only afterwards**
- **By personas:** each end's top 12 personas by name, its source mix, and, for pantheon members, the catalogue's kind and tradition (labels used only after the fit).
- **By what is written back:**
  - Each head's value-space direction for the component goes through the gated norm's gain and `out_proj`, then is summed over heads and layers.
  - That sum is read through the output table (final gain 1 + γ), at both ends, with the same masking of capitalised whole words.
  - A small second CPU job does this. It reads `out_proj` and the output table only.
- **Carriers:** each component's energy by head (summed squared correlation with that head's features), by layer, and against the heads' memory lengths.

**Predictions (about structure, not about which archetypes appear)**
- **D1. Templates come first.** At least half of the stable components are source-bound: each source writes its descriptions from its own template.
- **D2. Cross-source components exist.** At least 2 stable components span several sources at one end at least.
- **D3. They are carried by longer memory.** Take the 50 head-sides with most energy, pooled over the kept components. Their median decay-only τ and median τ_eff exceed the medians over all heads.
- **D4. They sit low.** At least half of the kept components' energy is in layers 0–31 (C32: kinds are absorbed below layer 32). The direct path is less faithful deeper, which favours this outcome; that caveat is reported with it.

**Sanity checks (reported as such, not used to fit or choose)**
- The kind-word results of the first run.
- Whether the pantheon members' catalogue kinds (deity, demon, spirit, angel and so on) differ along kept components. Measured by the kinds' spread along each component against 1,000 label shuffles.

**Cost.** One CPU job of about 5–8 minutes on 16 cores for the persona responses, about $0.10, and a naming job of about $0.02. The factorisation runs on the laptop. The whole task stays under $0.30.

## Cost

One CPU job of about 8 minutes on 8 cores and 32 GB, about $0.10. The smoke run adds about $0.02.
