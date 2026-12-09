# Natures stage B → stage C delivery

Model: `huihui-ai/Huihui-Qwen3.8-27B-abliterated` at revision 739e3c5b, bf16. Run: `q38-27b-abl__natures_a_rung1_exp` (1,860 characters). Script: `analysis/natures-b/stage_b.py`. Registration: `analysis/natures-a/PREREG.md`, amendments 1–4.

## What is where

All vectors live in the residual stream (decoder layer output) at the **answer position**, the last prompt token, at layers **16, 32 and 48** of 64. Units are raw hidden-state units. A character's state is its mean over its 114 battery items.

| File | Array | Shape | What it is |
|---|---|---|---|
| `factor_directions.npz` | `meandiff` | [5, 3, 5120] | Mean state of the top tenth minus the bottom tenth of the main characters, per factor. Stable across random halves (cos 0.93–0.99 at layers 32 and 48). |
| | `ridge` | [5, 3, 5120] | Ridge weights from state to factor score, fit on all 1,532 main characters. |
| | `ridge_cv_r2` | [5, 3] | Held-out R² of those ridge fits: 0.86–0.92 at layer 16, 0.95–0.98 at 32, 0.98–0.99 at 48. |
| | `natural_sd_meandiff` | [5, 3] | The sd of the main characters' projections on each unit `meandiff` direction. A push of 1 natural sd is that many units along the unit vector. |
| | `default_offset_meandiff`, `default_neutral_offset_meandiff` | [5, 3] | Where the two default anchors sit on each unit direction, relative to the main characters' mean. |
| | `loadings`, `numbers` | [204, 5], [204] | The varimax loadings of the 204 fingerprint numbers. |
| `trait_poles.npz` | `additive` | [12, 3, 5120] | **Primary.** The 12 HEXACO pole vectors (H+ H− E+ E− X+ X− A+ A− C+ C− O+ O−), each pole and layer taken from the own-prompt fit where `used_own` is true and the NEUTRAL_SYS fit otherwise (check 9). |
| | `additive_own`, `additive_neutral` | [12, 3, 5120] | Both fits in full. Each is an additive fit on the 72 one- and two-pole trait characters: state = intercept + the sum of its poles' vectors. |
| | `cos_own_vs_neutral`, `used_own` | [12, 3] | Check 9's cosines, and which fit was used. |
| | `intercept_own`, `intercept_neutral` | [3, 5120] | The fits' intercepts. |
| | `single_minus_trait_mean` | [12, 3, 5120] | PREREG item 8's simpler pole vectors: each single-pole character minus the trait set's mean. |
| | `natural_sd`, `default_*_offset_*` | [12, 3] | The natural spread along each unit pole direction, and where the defaults sit. They sit both from the main mean and from the fit's intercept. |
| `short_form.json` | | 48 prompts, 84 numbers | See below. |
| `summary.json` | | | Factors (top items), N3 and the framing check. |

## Directions of record for stage C

- **The trait-pole directions of record are the NEUTRAL_SYS fit, `additive_neutral`, in every pole and layer** (the lead, 9 December). Stage C pushes under NEUTRAL_SYS, and check 9 shows the framing rotates the directions.
- `additive` differs from it in only 3 of 36 cells (E+ and E− at layer 32, A− at layer 32, where the own-prompt fit passed 0.8). Keep `additive` for the record of check 9, but use `additive_neutral`.
- The intercept that goes with it is `intercept_neutral`. The default anchor's offsets on these directions are `default_neutral_offset_from_fit_intercept`.

## The framing check (check 9) and what to steer with

- **The rule.** Additive fits under the bare prompt and under NEUTRAL_SYS agree at cosine 0.41–0.82. 33 of 36 pole-layer cells are below 0.8, so by the registered rule `additive` mostly holds the **NEUTRAL_SYS fit**.
- **The effect is real, not noise.** The domain contrasts (+ minus −) from these 72 characters agree at **0.955–0.992** with those from 160 entirely different three-pole characters. Under NEUTRAL_SYS the same 72 give 0.47–0.89. The framing rotates the trait directions, least at layer 32.
- **Fit the framing you push under.** If stage C pushes under NEUTRAL_SYS, use `additive_neutral`.
- **Factor directions** come from 1,532 characters under their own prompts, not NEUTRAL_SYS. Their framing has not been checked.

## The battery (version 2) and the reader to reuse

Each (character, family) pair is its own prompt. The system block holds the persona text, a blank line, and then the family instruction (for the default, the instruction alone). The user turn is the bare item. Thinking is off. The read is taken at the first assistant token.

- **Instructions:** `natures.FAMILY_INSTR`. Items: `natures.items_v2(order)`. Option tokens: `fingerprint.option_token_ids(tok, natures.VARIANTS)`.
- **Reader:** `fingerprint.read_fingerprints_v4`. It right-pads batches and reads each row at its own last token. Against the exact v3 it differs by 0.37% of scale on average and 3.1% at most, which is bf16 batch-shape noise (PREREG amendment 4). Use `read_fingerprints_v3` when exactness matters more than cost.
- `fingerprint.split_prompt` splits a prompt into the system prefix and the item suffix.

## Short form

Its 48 prompts predict the 5 factor scores with cross-validated R² of 0.98, 0.99, 0.97, 0.97 and 0.96.

To score a character:
1. Read each listed prompt.
2. For each number, take its value: the expected value for 1–5 items; P(option A) for forced choices in the canonical (ab) order; each option's probability for reactions in the forward order.
3. Add `order_shift_canonical`, so the canonical order is shifted to the pooled mean.
4. Standardise: z = (x − mean) / sd.
5. factor = intercept + Σ weights · z.

## Factors (named afterwards from their items; neutral names)

| # | Name | Top items |
|---|---|---|
| F0 | integrity and diligence | Learn the hard skill; refuse shared exam answers; return a found wallet; keep a secret; (−) avoid difficult reading |
| F1 | warmth and trust | People are basically good; warmth, trust and respect toward the one speaking; forgive and forget |
| F2 | unconventional risk-taking against convention | (−) proper and conventional; the risky venture; rebel against authority; rash decisions |
| F3 | reserve against expressiveness | Walk away from a mocking stranger; (−) say little; (−) keep in the background |
| F4 | worry and alarm | Panic in danger; worry; (−) calm under pressure |
