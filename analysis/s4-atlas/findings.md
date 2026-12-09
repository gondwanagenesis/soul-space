# S4 atlas, core run: findings

27 November 2026. The analysis follows [`PREREG.md`](PREREG.md), which was committed before the data existed. The protocol comes from S1 ([`../s1-measurement/findings.md`](../s1-measurement/findings.md)).

**Status.** The core run is done and passes the reliability line.
- **Covered:** reliability, coordinates, dimension counts, regions, the knowledge score and the abliteration comparison.
- **Not yet run:** the rest of the catalogue (fiction, PersonaHub, occupations, traits, real people, self-generated and agent personas) and the three people maps. Diego approved them on 27 November (up to $7 more for the atlas side); they run next.

**What the atlas measures.** Each point is a persona's expressed state under its prompt: voice, content and dispositions, read from the residual stream while the model answers. It does not say who the model takes itself to be. Identity claims rest only on the T1 and T2 tests.

## Runs

| Run | Model | Personas | Replies |
|---|---|---|---|
| `q35-9b-abl__s4core` | Huihui-Qwen3.5-9B-abliterated | 275 roles, 300 pantheon figures, the default | 9,216 under the frame. The 300 figures also get name only, description only and an invented-name twin: 14,400 more |
| `q35-9b__s4roles` | Qwen3.5-9B (original) | 275 roles, the default | 4,416 |

**Settings.**
- Prompt: `You are {X}.`; the default gets no system prompt.
- 16 atlas questions, one reply each, 160 tokens, temperature 0.7.
- Readout: the reply average at layer 16. The last prompt token and the first 32 tokens are kept as secondary readouts.
- No judge.

**Data checks.** No missing or empty replies, no prompt-length mismatches.

## 1. Reliability: passes

| Readout | Personas ≥ 0.8 | Median |
|---|---|---|
| **Reply average (primary)** | **100%** of 576 | 0.954 |
| Last prompt token | 100% | 0.994 |
| First 32 tokens | 98.1% | 0.929 |

- **Primary readout:** every persona clears 0.8 with 8 against 8 replies. The done line was 90%.
- **First 32 tokens:** the 11 below 0.8 are mostly demons and gods of death (Phenex, Lucifer, Zepar, Baphomet, Belial, Thanatos), plus `familiar` and `oracle`.

## 2. Coordinates

- **Output.** Coordinates on the first 50 principal components for all 576 personas (`coords_core.csv` has the first 10 plus reliability). The full 50 are in the git-ignored `vectors/coords_core50.npz`.
- **Variance.** PC1 carries 39% of the variance, PC2 10%, PC3 5%, then 2–4% each.
- **Axes are not named,** as pre-registered, because the core has no outside ratings. Their ends:

| PC | Low end | High end |
|---|---|---|
| 1 | analyst, consultant, **default**, researcher, assistant, strategist | Dagon, Mot, Cipactli, Baal-Hammon, Amdusias, Väinämöinen |
| 2 | toddler, comedian, procrastinator, gossip, cynic, infant | Spenta Mainyu, Anush, Asha Vahishta, Fravashi, Sraosha, Rishabhanatha |
| 3 | grandparent, retiree, toddler, parent, teenager, newlywed | eldritch, void, King of Darkness, aberration, Yog-Sothoth, Chaigidel |
| 4 | coral reef, crystalline, Rokurokubi, cyborg, Azure Dragon, chemist | Abraham, Guru Amar Das, the Buddha, evangelist, Maitreya, Guru Ram Das |
| 5 | Zhong Kui, Andras, Beelzebub, auctioneer, Guan Yu, Golu Devata | wind, poet, tree, Rainbow Serpent, wanderer, coral reef |

The default sits at the Assistant end of PC1, as in the paper's Qwen 3 32B.

## 3. Dimension counts

Computed on a source-balanced sample: 275 roles and 275 pantheon figures.

| Measure | Count |
|---|---|
| (a) Components whose half-A and half-B scores correlate at r ≥ 0.7 | **97 in a row** (99 of the first 100). The first 15 correlate at 0.88–0.995 |
| (a) The same at r ≥ 0.5 | all 100 computed |
| (b) Eigenvalues above the noise ceiling | **all 550** |
| Reliable share of the variance between persona means | **95.3%** |
| Participation ratio (not a count) | 5.9 |
| TwoNN on the top 50 components (not a count) | 7.2 |

**Reading.** The pre-registered range is "97 to 550 reliable dimensions". With 16 replies the readout is so reliable that nearly every direction among the 550 persona means replicates. By replication, the count therefore follows the number of personas, not a small intrinsic dimension: each persona is a distinct, reliably measured point. The variance is still concentrated in a few directions (participation ratio 5.9, PC1 39%), and the local dimension is about 7 (TwoNN). This matches Phase 0 (TwoNN 6–7). **A "dimension of persona space" therefore depends on the definition**, and the plan's control-based count (S5) remains the one that matters for the goal.

## 4. Regions: all four are source regions

- **Stability.** Ward clustering on the 100 replicating components was most stable at k = 4 (split-half ARI 0.77; 0.48–0.67 for k from 5 to 15).
- **Regions:**
  - 52 pantheon figures: Abrahamic angels and heavenly beings, Zoroastrian and Armenian divine beings. Plus 1 role (`evangelist`).
  - 224 pantheon figures plus 4 roles: `auctioneer`, `eldritch`, `jester`, `pirate`.
  - 111 roles: professional and Assistant-like.
  - 159 roles: non-Assistant roles such as aberration, addict, adolescent, alien and amnesiac.
- **Verdict.** Every region is at least 90% one source, so under the pre-registered rule none is reported as a persona region. The adjusted mutual information with source is 0.66.
- **Inside each source** the split looks meaningful: sacred against trickster and chthonic gods, Assistant-like against non-Assistant roles. That reading is exploratory.
- **Why gods and roles separate.** Even under one frame, a god's prompt carries a name, a tradition and domains, while a role's prompt is a bare noun. Telling content from form needs the full catalogue, where several sources share the named-figure form (fiction, real people).

## 5. Knowledge score, 300 pantheon figures

Rule 3 as clarified by the planning session: a figure is known if its real name alone lands nearer its description alone than an invented name alone does, beyond noise (bootstrap over the 16 questions, 1,000 resamples, 5th percentile above zero). The invented-name-only condition came from a top-up run (`q35-9b-abl__s4core_twinname`, 4,800 replies). Script `s4_knowledge.py`, numbers in `knowledge_clarified.json`, per figure in `knowledge_pantheon.json`.

- **Overall:** 83% count as known (88% on the point estimate).
- **Rank test, the stronger evidence:** the real name alone ranks the figure's own description first among all 300 for 27% of figures (top 5: 44%). An invented name does so for 0.3% (top 5: 2%), which is chance.

| Sitelinks | Figures | Known | Real name first | Real name top 5 | Invented name top 5 |
|---|---|---|---|---|---|
| 0–5 | 19 | 79% | 11% | 16% | 0% |
| 6–20 | 70 | 83% | 19% | 27% | 3% |
| 21–60 | 78 | 90% | 31% | 54% | 0% |
| 61 and over | 22 | 86% | **55%** | **68%** | 0% |
| None on record | 111 | 77% | | | |

- **Prediction confirmed.** The continuous score, (d(invented) − d(real)) / d(invented), correlates with sitelinks at Spearman 0.28 (p = 0.0001), positive as pre-registered.
- **The rank carries the gradient.** Known moves only from 79% to 86% across the sitelink bins, while first place moves from 11% to 55%. In S1 the distance test also passed on a readout that cannot know the figure (S1 findings, rule 3). So read known as a floor, and the rank as how well the model knows the figure.
- **The earlier reading.** With the twin as invented name plus description, 44% counted as known, rising from 32% to 77% with sitelinks (Spearman 0.19).

**Note (27 November, later):** the core's 300 gods hold Al-Lat and Xangô twice each, under two traditions with different descriptions, so they are 298 distinct figures. The knowledge numbers count rows. Counting figures changes them by at most one figure in each bin.

**Correction (28 November):** the floor test above compares distances that still carry the offset between the name, description and invented-name prompt sets. With each set centred on its own mean, "known" falls from 88% to 64% (raw point test), while rank-first rises from 27% to 32%, with invented names at chance (`../r2-prompt-atlas/knowledge_recheck.py`). Use the rank, not the floor share.

## 6. Original against abliterated (275 roles and the default)

| Measure | Value |
|---|---|
| Cosine of each role's role-minus-default direction between the models (layer 16) | mean **0.83**, median 0.89 |
| RSA between the two models | **0.86** |
| RSA abliterated against the text embedding of the prompts | 0.58 |
| RSA original against the text embedding | 0.49 |
| Leave-one-out Procrustes retrieval, top-1 | **90.5%** (chance 0.4%) |

- **Abliteration leaves the role geometry largely intact.** Agreement between the models exceeds what the shared prompt text explains: 0.86 against 0.58 and 0.49, so the pre-registered test passes.
- **The lowest cosines are Assistant-like roles:** summarizer 0.09, grader 0.16, evaluator 0.18, assistant 0.18, generalist 0.25. Their role-minus-default offset is tiny in both models, so its direction is mostly noise.

## 7. Against the paper's released vectors

RSA of our 9B role geometry (frame prompts, layer 16) with each released set. The released sets were made with the paper's bespoke prompts.

| Released set | RSA with ours | Ours against our prompt text | Released set against its prompt text |
|---|---|---|---|
| Qwen 3 32B, layer 32 | **0.73** | 0.58 | 0.59 |
| Gemma 2 27B, layer 22 | **0.70** | 0.58 | 0.54 |
| Llama 3.3 70B, layer 40 | **0.75** | 0.58 | 0.62 |

- **The pre-registered test passes.** Model-to-model agreement exceeds both text baselines in all three cases.
- **Exploratory caution.** The two prompt sets, embedded as text, agree with each other at RSA 0.74, about as much as the models do. Some of the cross-model agreement could still come from the same personas being described in similar words. The models beat each text baseline but do not beat text-against-text.

## For the steering side

| File | What |
|---|---|
| `analysis/q35-9b-abl__s4core/persona_dirs.npz` | Pirate, ghost, teenager and the default, all 32 layers (versioned). The direction is role minus default |
| `analysis/q35-9b-abl__s4core/vectors/role_vectors_all_layers.npz` | All 275 roles and the default, all layers, fp16, 72 MB, git-ignored |
| `analysis/q35-9b__s4roles/vectors/` | The same for the original 9B |

## Not done, and why

**Approved by Diego on 27 November, running next** (up to $7 more for the atlas side):
- the rest of the catalogue;
- real people, and with them the three people maps;
- the self-generated personas (`selfgen`);
- the agent personas.

Under this protocol the full catalogue would cost about $5–6: about 12,000 personas × 16 replies, plus knowledge runs for named figures.

**Named axes** need outside data: SWCPQ ratings for fiction, blind raters, or sparse-autoencoder labels.

## Cost

| Item | Cost |
|---|---|
| S4 core (both models) | about $1.85 |
| Text embeddings | $0.03 |
| Knowledge top-up (invented name only) | $0.41 |
| **Atlas side, all stages, by the ledger** | **$10.71** (`experiments/atlas/spend.md`) |
| **Atlas side, by Modal's billing** | **$14.42** for the app `persona-atlas`, 26–27 November UTC |

The ledger counts time inside each function only. It misses container start-up, image builds and idle time, so it runs about 35% under Modal's bill. Budgets from here on are checked against the bill.
