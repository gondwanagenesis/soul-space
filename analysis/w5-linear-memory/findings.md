# W5 the compact running memory, read from the weights: findings

27–28 November 2026.
- **Pre-registration:** [`PREREG.md`](PREREG.md), committed before any linear-attention weight was read (64fbfc1), with amendments before the 27B run (e3bd32f) and Revision 2, the data-driven persona analysis, committed before that part ran (ecddce2).
- **Scripts:**
  - [`w5_modal.py`](w5_modal.py): the CPU jobs. `run` is timescales and the kind-word check, `personas` the persona × head responses, `name` the write-back.
  - [`w5_analysis.py`](w5_analysis.py): the T and C verdicts.
  - [`w5_factor.py`](w5_factor.py): the unlabelled factorisation and the D verdicts.
- **Numbers:** [`w5_summary.json`](w5_summary.json), [`w5_factor.json`](w5_factor.json), [`w5_results_slim.json`](w5_results_slim.json).

Weights only, CPU only. No text was generated and no model was run end to end. Model: `huihui-ai/Huihui-Qwen3.8-27B-abliterated` at revision 739e3c5b.

## In short

- **Most of the running memory is short.**
  - Counting decay and overwriting, the median head keeps an item for about 12 tokens.
  - Only 15 of 2,304 heads keep one for 100 tokens or more.
  - Only 1% of heads keep half of an item across a 64-token persona slot.
- **Decay alone would allow far more.** 922 heads (40%) decay slowly enough for 100+ tokens. What shortens memory is overwriting: random tokens' keys are not spread out enough.
- **The long-memory heads have something in common.**
  - They combine slow decay with unusually spread-out keys.
  - They come in triplets that share one key head.
  - Nine of the 15 sit in layers 20–21.
- **A head's timescale is fixed, its gate is not.** Heads keep their rank order of memory length (ρ = 0.998), but the token gate moves a head's memory more than tenfold between ordinary tokens in 73% of heads. Forgetting is selective.
- **Persona descriptions, through every head, factorise without labels into 21 stable components.** Most are contrasts of one source's wording against the rest. A few cut across sources, and only afterwards, from their top personas, can they be named:
  - everyday modern human against spirits, gods and abstract beings;
  - named individual against functional role;
  - striving public figure against agreeable personality;
  - within the pantheon, angels, supreme beings and orishas against everyone else.
- **The heads carrying these components remember about 4.5 times longer** by decay than the median head (D3).
- **They are not concentrated low in the model** (D4 fails), and they do not include the 15 longest-memory heads.
- **Reading the components back through `out_proj` and the output table gives no readable words.** So the components are named from their personas only.
- **The kind-word tests are reported as a sanity check.** Their main lesson: almost every head separates any coherent word class from random words.

## What was read

- **The layers.** The 48 linear-attention layers: every layer except 3, 7, …, 63. Each has 16 key heads and 48 value heads of 128 numbers, and each key head serves three value heads.
- **The tensors.** Per layer:
  - A_log, dt_bias, `in_proj_a`, `in_proj_b`, `in_proj_qkv`, `conv1d`;
  - the gated norm's gain, `out_proj`, and the layer's input norm.

  Plus the two word tables and the final norm. The model's RMSNorms scale by 1 + w (final norm stored mean 0.94, so a gain of about 1.94). The per-head gated norm scales by w itself. Both are used that way throughout.
- **How a head remembers.** This follows the HF `qwen3_5` code.
  - Each token decays the head's state by λ = exp(−e^A_log · softplus(a + dt_bias)).
  - It then writes its value v under its key k with strength β = sigmoid(b), overwriting what was stored along k (the delta rule).
  - An earlier item keeps λ(1 − β (k·k_item)²) of itself at every later token.
- **Inputs.** The direct path. A token's input-table row (P-in) goes through the layer's input norm, the projections, the 4-wide convolution and SiLU.
  - This is exact at layer 0 and a stand-in deeper.
  - For the kind-word check, the token's output-table row (P-out) was used as a second stand-in.

## 1. Timescales: how long the memory lasts

| Memory length | under 10 tokens | 10–100 | 100–1,000 | 1,000+ |
|---|---|---|---|---|
| τ_eff, decay and overwriting (registered) | 961 | 1,328 | 15 | 0 |
| τ_eff_c, overwriting by the item-specific part of keys only | 938 | 1,341 | 25 | 0 |
| decay only (median token) | 674 | 708 | 558 | 364 |
| decay only, gate at zero (τ₀) | 684 | 710 | 569 | 341 |

**Typical values**
- β (write strength) is close to 0.5 everywhere: the 10th to 90th percentile of head medians is 0.46–0.53.
- Keys of random tokens share a lot: their mean squared cosine is c² = 0.053, against 1/128 = 0.008 for spread-out keys. Removing their mean barely changes it (0.052).
- So overwriting alone caps memory at 1/(β c²), median 38 tokens.
- After the 64 tokens of a persona slot:
  - 1.1% of heads keep at least half of an item;
  - 22% keep at least a tenth.
- The median τ_eff is about 12 tokens in each third of the model (12.3, 12.1, 13.5).
- The decay-only median is 32, 46 and 32 tokens by third.
- Layer 0 is unusual: its median head decays over 402 tokens, the longest of any layer.

**The token gate.**
- Within a head, the 90th-percentile token keeps memory 18.7 times longer than the 10th-percentile token (median over heads; 10th to 90th percentile of heads 5.4–70).
- So which tokens pass decides how long a head remembers: some tokens wipe it, others let it run.

**The long-memory heads (τ_eff ≥ 100)**

| Layer | Value heads (key head) | τ_eff | Decay only | Their keys' c² (layer median) |
|---|---|---|---|---|
| 4 | 18 (6) | 109 | 2,033 | 0.023 (0.048) |
| 20 | 6, 7, 8 (2) | 105, 101, 109 | 2,900–4,450 | 0.020 (0.055) |
| 20 | 39, 40, 41 (13) | 117, 109, 109 | 1,400–2,430 | 0.017 (0.055) |
| 21 | 24, 25, 26 (8) | 113, 117, 128 | 1,180–1,700 | 0.017 (0.027) |
| 49, 50, 52, 53 | 24 (8), 10 (3), 39 and 40 (13), 13 (4) | 100–103 | 830–4,100 | 0.017–0.020 (0.036–0.059) |

- **Long memory is a property of a key head.** The three value heads that share one key head share its long memory.
- **It needs two things:** slow decay, and keys that spread tokens over more distinct addresses than the layer's other heads do.
- **What the output side shows.** The output side of single heads, read through the output table, is mostly sub-word noise. One exception: layer 52, head 39 (long memory) pushes second-person words (" your", 你们 "you").

**Registered timescale tests**

| Test | Prediction | Result | Verdict |
|---|---|---|---|
| T1 | ≥ 36 of 48 layers span a factor of 10 in median τ | 48 of 48 | **pass** |
| T2 | ≥ half of the τ_eff ≥ 100 heads in one band of 16 linear layers | 15 heads; 10 (67%) in layers 1–21 | **pass** |
| T3 | Spearman ρ(layer, median log τ_eff) ≥ 0.3 | 0.25 (decay only 0.09) | **fail**: no depth trend |
| T4 | ρ(τ₀, median τ) ≥ 0.8 and gate moves τ < 10× in ≥ 75% of heads | ρ = 0.998; only 27% under 10× | **fail**: rank fixed, length gated |

## 2. The data-driven analysis: what persona descriptions write into each head

**Method (Revision 2, registered before the run).**
- **Data.** 2,107 persona descriptions: up to 300 per source, from every source except real people.
  - PersonaHub (ph), self-generated creatures (self), fiction (fic), pantheon (pan), occupations (occ), roles, HEXACO trait profiles (trait), AI agents (agent).
  - Each is cut at 64 tokens.
- **Response.** Each description passes through every head's direct path. Each head's content at the end is the decay- and β-weighted sum of what was written:
  - m_V for values;
  - m_K, the address mass, for keys.

  Both are scaled to unit length. The delta rule's overwriting is ignored here (a stated limit).
- **Reduction.** Per head and side, the top 3 principal components over personas, each head-side given one vote: 13,824 features.
- **Factorisation.** PCA, then FastICA. The number of components is chosen by split-half stability over 20 stratified splits. Labels were not used until the fit was done.

**Stability chose 21 components.**
- The median number of components that both halves recover (|r| ≥ 0.8) rises to 14 at k = 21 and stays at 13–14 up to k = 30. Ties go to the smaller k.
- All 21 final components are stable: median |r| against the 40 half fits is 0.87–0.99.

**The 21 components.**
- An end is the top or bottom 5% of personas (105). Its source shares are shown where they are at least 10%.
- "Mixed" means both ends span sources and neither has one source above 50% (a stricter reading, post hoc).
- η² is the share of the pantheon members' score variance explained by their catalogue kind.

| # | Stability | + end (% by source) | − end | Kept (registered) | Ends spanning | Pantheon kind η² | r with length |
|---|---|---|---|---|---|---|---|
| 0 | 0.93 | ph 54, role 21, occ 11 | occ 32, pan 19, self 19, role 13, ph 10 | yes | both | 0.08 | −0.25 |
| 1 | 0.98 | occ 100 | self 38, role 18, pan 14, fic 12 | yes | one | 0.13 | +0.35 |
| 2 | 0.99 | pan 100 | self 49, ph 24, occ 12, role 11 | yes | one | 0.14 | −0.17 |
| 3 | 0.88 | fic 39, ph 22, pan 14 | role 29, ph 27, self 19 | yes | both (mixed) | 0.19 | −0.05 |
| 4 | 0.99 | self 25, role 24, occ 18, ph 11, trait 10 | trait 66, ph 15 | yes | one | 0.10 | −0.09 |
| 5 | 0.98 | fic 100 | self 42, ph 30, pan 17 | yes | one | 0.12 | −0.48 |
| 6 | 0.91 | pan 32, occ 22, self 15 | occ 34, role 18, pan 14, ph 10, trait 10 | yes | both (mixed) | 0.10 | −0.02 |
| 7 | 0.94 | trait 36, ph 16, role 16, self 12, agent 11 | ph 33, self 31, role 13, occ 10 | yes | both (mixed) | 0.08 | +0.07 |
| 8 | 0.99 | ph 35, role 23, pan 11, trait 11 | trait 53, occ 13, ph 12 | yes | both | 0.07 | −0.16 |
| 9 | 0.95 | fic 60, ph 18 | ph 30, self 27, role 24 | yes | one | 0.11 | −0.13 |
| 10 | 0.99 | self 23, fic 17, occ 17, ph 16, pan 15, role 10 | trait 53 | yes | one | 0.10 | −0.08 |
| 11 | 0.98 | fic 61, ph 21 | role 29, self 29, ph 17 | yes | one | 0.08 | −0.23 |
| 12 | 0.99 | self 19, fic 18, ph 18, occ 15, role 12 | trait 52, occ 12 | yes | one | 0.08 | −0.11 |
| 13 | 0.98 | agent 81, ph 12 | role 30, ph 30, self 25 | yes | one | 0.28 | +0.07 |
| 14 | 0.95 | ph 30, role 24, occ 14, fic 13, self 13 | self 50, role 26 | yes | one | 0.02 | −0.07 |
| 15 | 0.87 | role 60, ph 24, self 10 | fic 30, ph 30, self 26 | yes | both | 0.07 | −0.04 |
| 16 | 0.88 | ph 44, role 22, fic 11 | trait 51, occ 24, role 10 | yes | both | 0.10 | −0.17 |
| 17 | 0.98 | occ 100 | self 32, ph 24, role 20, occ 11 | yes | one | 0.15 | +0.12 |
| 18 | 0.91 | ph 62, role 34 | self 50, role 18, occ 11 | yes | one | 0.41 | −0.36 |
| 19 | 0.92 | self 64, ph 21 | role 37, ph 35, pan 11 | yes | one | 0.58 | +0.18 |
| 20 | 0.95 | role 79, ph 20 | self 74, ph 12 | no | none | 0.11 | −0.26 |

**How to read it.**
- **Templates dominate.** Components 1, 2, 5, 13 and 17 each have one end made almost entirely of one source: occupation, pantheon, fiction, agents. These are "this source's wording against everyone else".
- **Why the registered rule keeps them anyway.** The other end of such a component is a mix, so the rule ("at least one end spans") keeps them. In practice the rule kept almost everything (20 of 21).
- **The stricter reading.** 7 components span sources at both ends. 3 of them are mixed at both ends.

**Registered tests of the data-driven part**

| Test | Prediction | Result | Verdict |
|---|---|---|---|
| D1 | ≥ half of the stable components source-bound | 1 of 21 (component 20) | **fail** as registered: the spanning rule proved lenient. In substance, 18 of 21 have an end where one source makes up half or more |
| D2 | ≥ 2 kept components | 20 kept (7 spanning at both ends, 3 mixed at both ends) | **pass** |
| D3 | The 50 top-energy head-sides have longer memory than the median head | decay only 174 vs 38.5 tokens; τ_eff 18.9 vs 12.5. Without layer 0: 174 vs 37.8 and 22.5 vs 12.8 | **pass** |
| D4 | ≥ half of the kept components' energy in layers 0–31 | 48% (layers 0–31 are 50% of the linear layers); each component 44–54% | **fail**: no depth concentration |

### The cross-source components, named afterwards

Named only from their top personas and the pantheon labels, after the fit. "Carriers" are the head-sides with the most energy. τ is given as τ_eff / decay only.

**Component 0: everyday modern human ↔ spirits, gods and abstractions** (stability 0.93; both ends span)
- **+ end:** PersonaHub people with a job or a course of study (a student, a youth football coach, a genealogist, a nursing student, a legal consultant, a history professor, a journalist), and the role "proofreader".
- **− end:**
  - pantheon spirits, deities and gods (Apkallu and others; spirit 7, deity 4, god 4, goddess 3);
  - self-generated creatures ("Glimmervox the Echo-Eater");
  - formal occupation descriptions;
  - trait profiles low in honesty and emotionality.
- **Carriers:** key heads in layers 41 (heads 30–32: τ 28 / 1,400–2,700) and 49 (heads 12–14).
- **What it resembles:** the "humanness" axis of the 9B identity map.

**Component 3: named individual ↔ functional role** (0.88; mixed at both ends)
- **+ end:** fiction characters with personal names (Anastasia Dualla, Sam Obisanya, Ophelia, Roy Kent, Shinji Ikari, Jack Shephard), the Mesopotamian goddess Bau, literary and animation fans.
- **− end:** roles defined by what they do (engineer, strategist, examiner, avatar, devil's advocate, fool), an AI agent, a finance minister.
- **Within the pantheon:** lwa, deities, demons, kami and orishas (individual figures with cult names) score high; angels and monsters low (η² 0.19, p < 0.001).
- **Carriers:** layer-0 key heads 21 and 2 (exact inputs), and key heads 39–40 of layer 56 (τ 30–38 / 160–1,300).

**Component 6: demon and named god ↔ outgoing trait and trade** (0.91; mixed at both ends)
- **+ end:** pantheon demons and gods (Astaroth, Purson, Asag, Edimmu, Dumuzid, Yig; demon 12 of the pantheon members there).
- **− end:** extraverted trait profiles and occupations.
- **Carriers:** layer-0 key heads with very short memory (τ_eff about 0.5). So this component reads the last words of a description, not a memory of the persona.

**Component 7: disagreeable ↔ pleasant everyday** (0.94; mixed at both ends)
- **+ end:** trait profiles low in agreeableness (A−).
- **− end:** PersonaHub hobbyists and professionals, gentle self-generated creatures.
- **Carriers:** short-memory heads (τ 2–6) in layers 21, 40 and 61. Also an end-of-description effect.

**Component 16: striving public figure ↔ agreeable** (0.88; both ends span)
- **+ end:** an environmental activist, a producer, a recovering athlete, a marketing strategist, a rising pop singer, a fintech chief executive, the role "strategist".
- **− end:** agreeable (A+) trait profiles and occupations.
- **Carriers:** key heads in layers 49–50 and 57, and layer 4, head 23 (τ 45 / 106).

**Component 19: celestial order ↔ the rest of the pantheon** (0.92; one end spans; strongest kind effect, η² 0.58)
- **Within the pantheon:** angels (mean score −1.46), supreme beings (−1.59) and orishas (−1.51) sit far from every other kind (demons +0.31, spirits +0.17, gods +0.07).
- **The − end also holds:** roles of station and dependence (auctioneer, advocate, infant, adolescent, orphan) and the agent "romantic companion".
- **Carriers:** value heads layer 52, head 32 (τ 43 / 1,990) and layer 25, head 40 (17 / 2,580).
- **Component 18 is a weaker version** (η² 0.41): the same ordering of kinds, carried by key heads 39–41 of layer 25.

Components 8 and 15 cross sources too, but have no clear reading. Component 8 is mostly trait profiles low in extraversion against high in openness. Component 15 is roles like stoic, elder and jester against specialised professionals.

**What was written back.**
- Each component's value-space direction was summed through the gated norm's gain and `out_proj` over all heads and layers, then read through the output table. This was the registered naming route; the job took 34 s.
- The result is sub-word fragments in mixed scripts for every component, at both ends and in every third of the model. Nothing names a component.
- So the mid-network writes of the linear-attention heads are not in the output table's space, and these components cannot be named that way. The raw lists are kept off the repository: their CJK fragments were not vetted for names.

**Sanity check: pantheon kinds.**
- Kinds differ along 20 of the 21 components (η² against 1,000 label shuffles, p < 0.05), so on its own the check says little.
- The strongest kind axes are components 19, 18, 13 and 3.

**Carriers and memory.**
- The kept components' energy is spread evenly over depth (D4).
- Their top carriers remember longer by decay (D3).
- The 15 heads with τ_eff ≥ 100 are not among the top carriers: their energy ranks run 337–1,962 of 2,304. The heads that best tell personas apart are not the heads that keep things longest.

## 3. Sanity check: the kind-word tests (registered before the redirect, reported as a check)

**The main lesson: responding to a word class against random words is not selective.**
- Almost every head's keys and values keep the similarity of the embeddings.
- So any coherent class stands out against random word tokens, in almost every head: kinds, objects, pronouns, function words, given names, rare names.
- The pseudo-target floor (random sets tested the same way) is 14 heads. The method check passes: shuffled-piece names give 0 hits.
- The informative contrasts are relative ones: kind against object nouns, and heads ranked against each other.

| Test | Prediction | Result | Verdict |
|---|---|---|---|
| C1 | ≥ 20 KIND heads above the floor, ≥ 5 kind-specific | 1,315 heads (floor 14); 548 beat object nouns by 2 SD | pass, but not selective |
| C2 | Kind heads separate from rare-name heads (Jaccard ≤ 0.2, ρ ≤ 0.3) | Jaccard 0.57 (rare names: 2,300 of 2,304 heads); ρ 0.16 | fail on overlap; the strengths are unrelated |
| C3 | ≤ 10 heads for PANR against random-piece strings; shuffled ≤ 5 | 2,299 heads; shuffled 0 | fail (name pieces are not random pieces); method check passes |
| C4 | ≥ 10 heads for familiar names | 1,879 | pass |
| C5 | ≥ 3 district candidates, ≥ 60% below layer 32 | 5: layer 20 heads 39–41 (one key head), layer 50 head 10, layer 52 head 40; 60% | pass, at the threshold |
| C6 | Kind heads write kinds back twice as often | 12.6% against 11.5% of all heads | fail |
| C7 | z(KIND) under P-in and P-out agree (ρ ≥ 0.3, layers ≥ 8) | 0.302 | pass, at the threshold |

**Two specific results.**
- The kind-specific heads are spread evenly over depth: 195, 188 and 165 by third.
- The district candidates are the long-memory triplet of layer 20 (key head 13) and two value heads in layers 50 and 52. So the one long-memory key group in layer 20 also files kind words under shared addresses.

## 4. For C32 and the archetype programme

**C32 says** the compact memory at the end of a persona span carries kinds and familiar names, and the attention memory carries rare names. The weights add three things:
- **Most of this memory cannot hold a persona across a 64-token slot by itself.**
  - Only about 1% of heads keep half of an item that long. The median head forgets in about a dozen tokens.
  - What carries a persona to the end of the span is either the few long-memory key groups (layers 20–21, 4 and 49–53), or content that is rewritten near the end.
  - This fits X0's finding that the last positions matter (D4b: the state plus the last four positions).
- **Unlabelled persona axes exist in what the heads store, but at the direct path most of them follow how each source words its descriptions.**
  - The axes that cross sources read like broad identity axes: humanness, individual against role, ambition against agreeableness, the celestial order against other beings.
  - Their carriers remember longer than typical heads.
  - None of this separates archetypes from wording. That needs states from a real forward pass, which the X-series reads.
- **Nothing in the timescales favours layers below 32.** Long memory and persona-carrying heads are spread through depth. The X0 split at layer 32 must come from what reaches these heads, not from how long they remember.

**Candidate carriers to test causally:**
- the layer-20 key-head-13 triplet (value heads 39–41: long memory, and kind words filed together);
- the layer-21 triplet (24–26);
- layer 52, head 32 and layer 25, head 40 (the celestial-order axis);
- the layer-41 triplet 30–32 (the humanness axis).

## Limits

- **Direct path.** Beyond layer 0, no input is the state the layer really sees. Every content result says what the weights would do with the raw words. That is why wording and template effects are so strong here.
- **The retained-content summary ignores the delta rule's overwriting.**
- **Memory lengths use keys of random single tokens with no context.** Real keys mix four positions through the convolution.
- **The persona data are short descriptions from eight sources with eight templates.** The trait profiles in particular differ only in their adjectives, which makes them pull components.
- **The spanning rule (≥ 3 sources at ≥ 10% at one end) was too lenient** to separate template components from cross-source ones. The stricter reading is post hoc and labelled so.
- **The output table cannot read mid-network writes** of single layers or of all linear layers summed.

## Cost and timing

| Job | Time | Cost (Modal rates) |
|---|---|---|
| Smoke run, layers 0–1 | 39 s, 16 cores | about $0.01 |
| Timescales and kind-word check, 48 layers | 217 s, 16 cores | about $0.06 |
| Persona × head responses | 865 s, 16 cores | about $0.24 |
| Write-back naming | 34 s, 8 cores | about $0.01 |
| **Total** | | **about $0.32**: above the $0.30 cap. The lead cleared the last $0.02 |

**Why the persona job ran long.** It took 865 s against an estimate of 5–8 minutes.
- The estimate assumed the job would run at matrix-multiply speed.
- Most of the time went to two memory-bound steps that numpy runs on one core:
  - the convolution's four gathers per chunk (arrays of 192 × 64 × 8,192 numbers);
  - the weighted sums over arrays of 192 × 64 × 48 × 128 numbers.
- A rerun should project and sum per head with matrix products, or use fewer, larger chunks.

The factorisation ran on the laptop at no cost: 20 split-halves for each k from 2 to 30, about 29 minutes.
