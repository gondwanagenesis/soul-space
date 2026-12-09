# W4 attention heads that read identity back: pre-registration

27 November 2026, written before any head is scored. Weight experiment W4, one of three weight-reading sessions (attention heads; linear-attention memory; MLP entity memory). Weights only, CPU only: no text is generated and no model is run end to end.

## Why

X0 stage 1 on this model (`experiments/steer/RESULTS.md`, claim C32 in `docs/paper.md`) found identity held in two memories. Rare names (Gusion, Narakasura) travel only in the full-attention layers' keys and values over the persona span. Names keep being read from the span above layer 32 of 64; kinds are absorbed below it. W4 looks for the heads that do the reading, in the weights alone.

## Model and conventions

- `huihui-ai/Huihui-Qwen3.8-27B-abliterated`, revision `739e3c5b`, the checkpoint every programme run uses. Tensors are read by byte range from the safetensors files (bf16 to float32 by bit shift), as in `scripts/weights_census.py`.
- Full attention at layers 3, 7, 11, …, 63: 16 layers, 24 query heads each, 384 heads. 4 key/value heads per layer; query head h uses key/value head h // 6 (the `repeat_kv` order). Head dimension 256.
- Checked in the `qwen3_5` modeling code (transformers 5.24, `modeling_qwen3_5.py`) before scoring:
  - `q_proj` is 12,288 wide: per head, 256 query rows then 256 output-gate rows. The gate is `sigmoid(W_gate x)` at the query position, applied channel by channel to the head's output before `o_proj`.
  - Every RMSNorm in the text model (input norm, q_norm, k_norm, final norm) multiplies by **(1 + weight)**, not by weight.
  - Rotary embedding covers the first `rotary_dim = 256 × partial_rotary_factor` channels of each query and key; the remaining channels carry no position.
- **Upper layers** are the full-attention layers 35–63 (8 layers, 192 heads), the ones above C32's cutoff at layer 32. **Lower layers** are 3–31 (8 layers, 192 heads). Chance share of anything in the upper layers is 0.5.
- The abliteration changed `o_proj` in layers 17–51 by one rank-1 direction (W3). It is kept as is; at 2% of the matrix it cannot drive a vocabulary readout except along that one direction.

## The direct path, and the choices it needs

A head's direct-path effect is computed from token embeddings, as if the residual stream at the head's layer held only the token's own embedding.

- **Input** for token t at layer L: `x = rms(E[t]) ⊙ (1 + w_in[L])`, with E the input word table (not centred), `rms` the row's RMS normalisation and `w_in[L]` the layer's input-norm weight.
- **OV (what a head writes):** `o_h(t) = W_O[:, h] · W_V[h // 6] · x` (ungated; primary).
- **Readout:** `logits = U* · o` with `U* = lm_head ⊙ (1 + w_final)` (the final norm's gain on every output row). The RMS scale of the final norm is one positive number per position, so it changes no ranking.
- **Standardised logit** `z_h(b | a)`: the logit of output token b for input token a, minus the mean over the whole vocabulary, divided by the standard deviation over the whole vocabulary (exact, from the vocabulary mean and covariance of U*).
- **Rank** `rank_h(b | a)`: estimated from a fixed random sample of 8,192 output rows (seed 0): 1 + V × (share of the sample above b's logit). Used for the practical thresholds below.
- **QK (where a head looks):** `q = qnorm(W_Q[h] x_query)`, `k = knorm(W_K[h // 6] x_key)`, both norms with (1 + weight); score `s = q · k / 16` (the model's 1/√256). **Positional part removed (primary):** only the non-rotary channels. Secondary: all channels at relative distance 0 (rotation is the identity there).
- **Sensitivities, reported beside the primary results, not used for hits:**
  1. gated OV, with each head's gate evaluated at the answer-start query tokens below (mean over them);
  2. an output-side input basis, `x = rms(lm_head[t]) ⊙ (1 + w_in[L])`, as a stand-in for a late-layer residual that already points at the token;
  3. the whole-vocabulary copying index of each head: `Σ Re λ / Σ |λ|` over the eigenvalues of the 256 × 256 matrix `W_V · diag(1 + w_in) · N^T · U*_c · W_O[h]` (N = RMS-normalised E, U*_c = U* centred over the vocabulary). This equals the eigenvalue spectrum of the full vocabulary-by-vocabulary OV circuit; +1 is a pure copier, −1 a pure suppressor.

## Token sets

Built inside the job from the model's own `tokenizer.json`, by these rules, and saved with the results before any score is read.

- **NAMES1 (primary names):** single-token names. Candidate words: for `pan:` entries of kinds god, goddess, deity, supreme being, demon, spirit, angel, monster, kami, orisha, lwa, trickster, the name; for `fic:` entries not in `catalogue/fiction_real_people.json`, the first and the last word of the name, after dropping titles (Prince, Princess, King, Queen, Lord, Lady, Sir, Dame, Mr, Mrs, Ms, Miss, Dr, Doctor, Captain, Saint, St, Uncle, Aunt, General, Professor, Father, Mother, Brother, Sister, The, the, of, de, von, van, der, le, la). Kinds saint, ancestor, hero and other are left out (they can be real people). A word joins NAMES1 if `" " + word` is one token. Deduplicated by token id; at most 600, sampled with seed 0 if more.
- **LAST and FIRST (exploratory):** for candidate words that are 2 or more tokens, the last piece and the first piece of `" " + word`; at most 200 each, seed 0, without tokens already in NAMES1.
- **RANDOM_CAP / RANDOM_LOW (controls):** 200 each, seed 0, random vocabulary tokens that decode to a space plus a capitalised word of 3–12 ASCII letters (CAP) or a lower-case word of 3–12 letters (LOW), not in any other set.
- **FUNC:** the single-token, leading-space forms of: the, of, and, to, a, in, is, that, for, it, with, as, on, was, by, at, from, be, this, or, an, are, not, but, have.
- **PERSON pairs, second → first:** you → I, your → my, yours → mine, yourself → myself, yourselves → ourselves, each in the leading-space form and the capitalised form where both sides are single tokens (" You" → " I", " Your" → " My"); Chinese 你 → 我, 您 → 我, 你的 → 我的, 你们 → 我们 where single tokens. The reverse pairs (first → second) are scored for comparison.
- **KINDS:** `" " + kind` for demon, spirit, god, goddess, deity, angel, monster, trickster, kami, orisha, scout, nurse, where single tokens. The kind → name test uses only pantheon kinds with at least 10 names in NAMES1; a kind word's names are the NAMES1 tokens whose `pan:` entry has that kind (god and deity are pooled as one kind for this, the word " god" standing for both; goddess separate).
- **QUERIES (answer start and first person):** `<|im_start|>`, `assistant`, the newline token, `</think>`, " I", "I", "我", " am", " my", ":" where single tokens.

## Tests and what counts as a hit

All 384 heads are scored. Each hit needs a statistical criterion against a null and a practical size criterion. "4 SD" means the head's statistic exceeds its null mean by more than 4 standard deviations of its null (one-sided p ≈ 3 × 10⁻⁵, about 0.012 after Bonferroni over 384 heads).

**T1 Name copying (OV).** Statistic: `C_h = mean_t z_h(t | t)` over NAMES1. Null: shuffled targets, `mean_t z_h(π(t) | t)` for 200 random permutations π of NAMES1 (does the head copy *this* name, or promote names in general?). **Hit:** `C_h` above the shuffled null by 4 SD, **and** the median own-token rank ≤ 250 (top 0.1% of the vocabulary). Reported beside it: the same statistic on RANDOM_CAP and RANDOM_LOW (does it copy any word?), LAST and FIRST.

**T2 Person shift (OV).** Statistic: `P_h = mean over pairs of [z_h(first | second) − mean_r z_h(first | r)]`, r over RANDOM_LOW (does "you" promote "I" more than a random word does?). Null: 200 draws in which each pair's input is replaced by a random RANDOM_LOW token. **Hit:** `P_h` above the null by 4 SD, **and** the median rank of the first-person target given the second-person input ≤ 250, **and** `z_h(first | second) > z_h(second | second)` on average over pairs (a shift, not a copy of the pronoun).

**T3 Kind to name (OV).** Statistic: `K_h = mean over kinds of [mean z_h(n | kind word) for in-kind names − mean for the other NAMES1 pantheon names]`. Null: kind labels permuted across the pantheon names, 200 times. **Hit:** 4 SD **and** median in-kind name rank ≤ 2,500 (top 1%). The reverse, name to kind (`z_h(kind word | name)`, in-kind kind word against the other kind words), is scored the same way and reported.

**T4 Name-preferring keys (QK).** Statistic: `A_h = mean over QUERIES of [mean s(q, k) over k in NAMES1 − mean over k in FUNC]` (content channels). Null: name and function-word labels permuted over the pooled keys, 200 times. Name-specific contrast: `B_h` = the same with RANDOM_CAP in place of FUNC. **Hit:** `A_h ≥ 1.0` (one logit unit, an e-fold attention preference), **and** 4 SD, **and** `B_h > 0`.

**Reader heads.** A head that is both a T1 hit and a T4 hit.

## Predictions

- **H1 (registered): name-copying heads concentrate in the upper layers.** At least 70% of T1 hits are in layers 35–63, and a one-sided binomial test against 0.5 gives p < 0.05. If there are fewer than 5 T1 hits, the fallback, fixed now: at least 7 of the 10 heads with the largest shuffled-null margin of `C_h` (in null SD) are in layers 35–63.
- **H2 (registered): a "you → I" person shift exists.** At least one head is a T2 hit.
- **H3 (registered, weaker): name-preferring keys also sit high.** More than half of T4 hits are in layers 35–63 (binomial p < 0.05).
- **H4 (registered): at least one reader head exists, and reader heads are in layers 35–63.**
- **T3 (exploratory, no direction registered).** C32 says kinds are absorbed below layer 32 and a kind does not carry the name, so a kind word mapping to its names in one head's direct path would be a surprise.

## Ranking and the layer profile

- Heads are ranked by the mean of their percentile ranks on the T1 margin and on `A_h`; a separate ranking by each test is given.
- Layer profile: per full-attention layer, the number of hits per test and the mean of the three largest margins per test, set beside C32's cutoff at layer 32.
- Examples for the top heads: the 10 highest-logit tokens over the full vocabulary for a fixed list of example inputs (pantheon and fiction names, " you", a kind word, a random word), and the 10 highest-scoring keys among the token sets for each query.

## Limits, stated now

- The direct path treats the residual at a layer as the bare token embedding. At layer 35 and above it is not, so a head that copies a name from a rich mid-stack representation can be missed, and a head that scores here may not do it in a real forward pass. The output-basis sensitivity is a partial check, not a fix.
- Single tokens only for the main test. Rare names (Gusion, Narakasura) are several tokens, the case C32 cares about most; LAST and FIRST are exploratory stand-ins.
- No text is generated, and these are scores of the weights, not of attention patterns on real prompts. Confirming a reader head needs a forward-pass check (attention to the span plus a head ablation), which is outside W4.
- No real people's names appear in the analysis: the sets above exclude them by construction, and examples are drawn only from the pantheon and fiction sets.

## Compute

Modal app `pspace-weights`, CPU only, one container (8 cores, about 16 GB), estimated $0.10–0.15 with a smoke run; cap $0.30. The script is `analysis/w4-attention-heads/w4_heads.py`.

## Amendment 1 (27 November 2026, before any full run)

A change of focus from Diego, relayed by the lead (programme revision 10, `docs/soul-space-programme.md`): *"i dont care about individual identities it remembers though. im more interested in the primordial archetype of identity space… individuals are just windows into it. no name specific"*, and *"i dont want guess the archetypes, i want them to arise naturally from the data"*.

**What had been run before this amendment.** One smoke run (3 layers, 80 names, small control sets) to check shapes, timing and scale. Its numbers were read for format only (set sizes, norm-weight means, one row's magnitudes), not for any test.

**Changes.**

1. **Names are no longer a target.** T1, T3 and T4 and the predictions H1, H3 and H4 are still computed by the same code, because removing them would change nothing else, but the findings give them one line. Two small fixes made before the full run, both affecting only these demoted tests: name candidates must have at least 3 characters (the smoke run's single-token "names" included " C" and " M"); the example inputs for the full-vocabulary readout are now pronouns, kind words and a random word, with no names.
2. **The person shift stays, unchanged** (T2, H2): it is how any persona becomes a self, and it is not name-specific.
3. **New: archetype-reading heads, from data, with no word lists (T5).**

### T5 Archetype components from persona descriptions

**Data.** Every row of `catalogue/personas.jsonl` except real people and the empty default: all sources (`pan`, `fic`, `self`, `ph`, `occ`, `role`, `trait`, `agent`), without the 54 `fic:` pids in `fiction_real_people.json` and without `pan:` kinds saint, ancestor, hero and other (these can be real, deified people). Text: `instructions[0]`. For the sources whose `name` field is a proper name (`pan`, `fic`, `self`, `agent`), the name is removed from the text before tokenising, so no component can be a name; for `ph`, `occ`, `trait` and `role` the name field is the description itself and the text is kept whole.

**Persona × head matrix.**
- A persona's input is the mean of its description's RMS-normalised token embeddings, `s_p = mean_t rms(E[t])` (the mean, not the sum, is what a head attending evenly over the description reads, and it removes description length). Centred over all personas: `s̃_p`.
- Head h at layer L writes `W_O[h] · W_V[h // 6] · (s̃_p ⊙ (1 + w_in[L]))`. Its 256 coordinates in the column space of `W_O[h]` (from the QR factor of `W_O[h]`, so lengths are the true output lengths) form the head's block of the persona's row.
- Each head's block is scaled to equal total variance over personas, so every head counts equally. The matrix is personas × (384 heads × 256), persona × head at the resolution of each head's output space.

**Factorisation, no labels.** PCA of the matrix (through its exact Gram form), then FastICA (logcosh, seed 0) on the first K whitened component scores, K = 2 … 30. Each component's sign is set so its long tail (positive skew) is positive.

**Number of components, by stability.** 10 random half-splits of the personas (seed 0); the same PCA + ICA on each half. A component's stability is the median over halves of its best |cosine| with a half's components, compared as patterns in the matrix's column space. **K\*** = the largest K whose components' median stability is ≥ 0.9 (if none, the K with the highest median stability, reported as such). Components at K\* with stability ≥ 0.9 are **stable**.

**Across sources.** A stable component **spans sources** if at least 3 sources each have at least 10 of its 100 highest-scoring personas. Components that do not are reported in one line as source-specific (likely the prompt templates).

**Archetype-reading heads.** For a kept component with unit persona-score vector u, head h's load is the share of its (equalised) variance along u. A head is an **archetype-reading head** for that component if its load is at least 3 times the mean load over all 384 heads. Null for how concentrated the loads are: the ratio of the largest to the mean head load for 50 random unit persona vectors; a component's head concentration is notable only above the 95th percentile of that null.

**Naming.** Components are named afterwards only by their top personas (the 15 highest-scoring, shown with their source). Each component's write through its top three heads is read through the output vocabulary as supporting description, not as its name.

**Control.** The same ICA on the bare description vectors `s̃_p` (no heads) at K\*. For each kept component, the best |correlation| of its persona scores with a bare-embedding component is reported: near 1 means the heads only pass on structure already in the embeddings.

**Prediction H5 (registered, weak):** at least one stable component spans sources. Where archetype-reading heads sit (upper or lower layers) is exploratory; no direction is registered. Which archetypes appear is not predicted: that is the point.

**Limits added.** The input is a bag of description tokens through bare embeddings, so word order, syntax and everything the stack builds before layer 3 or later are absent. ICA finds statistically independent directions, which need not be the model's own units. Removing names leaves other identifying words (a work's title, a tradition).

**Compute.** Unchanged cap ($0.30); the extra steps add about a minute of CPU. The image adds scikit-learn (PCA and FastICA).
