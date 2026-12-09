# R1 template control: pre-registration

27 November 2026, written before any R1 data exists. Step R1 of the revised route ([`docs/master-plan.md`](../../docs/master-plan.md), section 7a). The question: how much of the atlas's structure is the prompt template, and which form should every persona be written in for R2 and R3.

## Design

- **Model:** `huihui-ai/Huihui-Qwen3.5-9B-abliterated`.
- **Personas:** 180, drawn with seed 0 (`plans.r1_personas`):
  - 45 roles;
  - 45 pantheon figures from the S4 core's 300;
  - 45 fiction characters;
  - 45 real people from the people frame.
- **The default:** included with no system prompt, as an anchor.
- **Forms**, each used in the frame `You are {X}.` (built by `plans.r1_forms`):

| Form | Roles | Gods | Fiction | People |
|---|---|---|---|---|
| kind | `a pirate` | `a goddess associated with war, peace and combat` | a bare kind written by hand (`fiction_kinds.json`), e.g. `a peasant squire` | `a chemist` |
| desc | `a pirate, ` + the role's own description (first sentence, at most 25 words) | the S4 description: kind, tradition, domains | `{kind} from {work}` | the S4 description: occupation, country, years |
| named | (no name) | name + desc | name + desc | name + desc |
| s4 | (= kind) | (= named) | `{name}, a character from {work}`, the S4 frame | (= named) |

- **Questions and replies:** the 16 atlas questions, one reply each, temperature 0.7, at most 64 tokens (short answers, as the route requires). The halves are 8 and 8, as in S4. That makes 8,656 replies.
- **Readouts at layer 16**, both from the same pass:
  - **P (prompt side):** the last prompt token, averaged over the 16 questions;
  - **R (reply side):** the reply average, averaged over the 16 replies.

## Measures

All distances are Euclidean on persona-by-form means, centred on the grand mean of the cells in each analysis. The R measures are noise-corrected with the split halves: the noise in a cell's mean is estimated as (a − b)²/4.

1. **Form share of variance.**
   - Data: the 135 named figures × kind, desc and named.
   - Split the sum of squares into persona, form and the rest (interaction plus noise; on R the noise is removed).
   - Report it per readout, overall and per source.
2. **Template share of the gap between sources.**
   - The gap is the gods' mean minus the roles' mean, taken three ways:
     - under the S4 frames (gods named, roles kind);
     - with both in kind;
     - with both in desc.
   - Template share = 1 − |matched gap| / |S4 gap|.
   - Bootstrap over personas (1,000 resamples, seed 0) for a 95% interval.
   - The same for fiction and for people against roles. Fiction's S4 frame is the s4 form.
3. **Source R² by scheme.**
   - Over the 180 personas: the share of variance among persona means explained by the four source means, noise-corrected on R.
   - Schemes:
     - S4 (roles kind, fiction s4, gods and people named);
     - roles desc + fiction s4;
     - roles kind + fiction named;
     - roles desc + fiction named;
     - all kind;
     - all desc.
4. **Cross-form identification.**
   - For the 135 named figures: how often a figure's kind (or desc) readout is nearest, by centred cosine, to its own named readout. Chance is 1/135.
5. **Structure within a source across forms.**
   - Within each source: Spearman correlation between the persona distance matrices under each pair of forms.
6. **Reliability on R, per form.**
   - Spearman-Brown split-half (8 against 8): median, and the share at or above 0.8.
   - Also at 4 against 4, which is R3's 8 replies.

## Decision rule for the canonical form

- **Named figures keep their name.** In S1, name plus description was the only condition that bound identity for figures the model does not know.
- **The choice among the four schemes that keep names** (S4; roles desc; fiction named; both):
  - The canonical form is the scheme with the lowest source R² on P, because R2 reads the prompt side.
  - If R disagrees, that is reported. P still decides for R2.
  - A scheme that needs new writing for the whole catalogue (fiction kinds, 2,125 of them) wins only if it lowers source R² on P by at least 10% relative to the best scheme without it.

## Prediction

Matching forms shrinks the gap between roles and gods: the template share on P is above 0, with the 95% interval excluding 0. The review of 27 November expects most of the S4 map's first direction to be template.

## Not in R1

- Identity tests (T1/T2) and judging; R8 batches those.
- Other models; that is R2.

## Cost

About $0.3–0.5 billed: one generation and one extraction container on an H100.
