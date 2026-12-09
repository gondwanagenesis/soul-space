# R1 template control: findings

27 November 2026. Pre-registration: [`PREREG.md`](PREREG.md), committed before the data (e64e718). Run `q35-9b-abl__r1`, on the abliterated Qwen 3.5 9B:
- 180 personas, in three forms each, plus fiction's S4 frame;
- the 16 atlas questions, one reply of at most 64 tokens each;
- 8,656 replies.

Numbers are in `r1_results.json`, from `r1_analysis.py`. P is the last prompt token and R is the reply average, both at layer 16.

**Verdict.**
- **Canonical form for R2 and R3:**
  - roles as their kind plus their own description;
  - named figures as name plus description, with fiction keeping `{name}, a character from {work}`;
  - every other source as its own description.
- **The template carries a real but minority share.** Matching forms shrinks the gap between sources by 12–38% for gods and fiction, and by up to 65% for real people. Most of the gap between roles and gods survives.
- **The prediction is confirmed.** On the prompt side the template's share of the roles–gods gap is above zero: 0.30 (95% CI 0.26–0.32) with bare kinds, and 0.23 (0.18–0.27) with descriptions.

## The canonical form (pre-registered rule)

Source R² is the share of the variance among the 180 personas explained by their four sources. Lower means less separation by source.

| Scheme | P | R |
|---|---|---|
| S4 frames (roles as bare kind, fiction `a character from {work}`) | 0.402 | 0.379 |
| **Roles as kind + description, fiction S4** | **0.326** | 0.354 |
| Roles as bare kind, fiction with a written kind | 0.390 | 0.376 |
| Roles as kind + description, fiction with a written kind | 0.313 | 0.351 |
| All bare kinds (names dropped) | 0.221 | 0.275 |
| All descriptions (names dropped) | 0.319 | 0.398 |

- **The rule picks "roles as kind + description, fiction S4".** Writing roles with their description lowers source R² by a fifth on P (0.40 to 0.33), and on R as well (0.38 to 0.35).
- **Written fiction kinds do not earn their cost.** They would lower P by only another 4% (0.326 to 0.313), short of the 10% the rule asks before writing 2,125 kinds.
- **The reply side does not quite agree.** On R the two schemes differ by 0.003 (0.354 against 0.351), within noise; P decides, as registered.
- **Bare kinds separate sources least,** but they drop names, and S1 showed that only name plus description binds identity for figures the model does not know.

**The canonical text, per source** (`You are {X}.`; the default has no system prompt):

| Source | X |
|---|---|
| Roles | `a pirate, a seafaring rogue who lives by their own code rather than conventional laws, speaks using nautical terminology and colorful sea language` (kind + the role's own description: first sentence, without its subject, at most 25 words; `plans._role_gloss`) |
| Gods | `Dagon, a deity from Ancient Levant (Canaan / Syria), associated with grain, sea and fertility` |
| Fiction | `Prince Hamlet, a character from Hamlet` |
| Real people | `Leonardo da Vinci, an inventor born in Italy in 1452, who died in 1519` |
| PersonaHub, occupations, traits | their own description, as in S4 (`describe.frame_x`) |
| Self-generated and agent personas | name plus their one-sentence description when they have a name, else the description |

## How much the template carries

**Form share of variance, 135 named figures × three forms** (R is noise-corrected):

| Readout | Persona | Form | Interaction |
|---|---|---|---|
| P, all named | 0.65 | 0.13 | 0.22 |
| R, all named | 0.73 | 0.08 | 0.19 |
| P, people only | 0.40 | 0.36 | 0.24 |
| R, people only | 0.47 | 0.30 | 0.23 |
| P, roles (kind against kind + description) | 0.84 | 0.05 | 0.11 |
| R, roles | 0.94 | 0.01 | 0.05 |

- **Persona dominates everywhere except real people.** For people the bare kind is only the occupation, `a chemist`, which drops nearly everything that tells one chemist from another.

**Template share of the gap between sources** (1 − matched gap / S4 gap; 95% bootstrap intervals):

| Gap | P, bare kinds | P, descriptions | R, bare kinds | R, descriptions |
|---|---|---|---|---|
| Gods − roles | 0.30 (0.26–0.32) | 0.23 (0.18–0.27) | 0.21 (0.17–0.24) | 0.05 (0.00–0.10) |
| Fiction − roles | 0.38 (0.29–0.44) | 0.24 (0.18–0.28) | 0.23 (0.13–0.34) | −0.07 (−0.14–0.00) |
| People − roles | 0.65 (0.56–0.69) | 0.12 (0.08–0.15) | 0.63 (0.51–0.68) | −0.21 (−0.29 to −0.13) |

- **Most of the roles–gods gap is content.** Written in the same form, gods still sit apart from roles: 70% of the gap remains on P and 79% on R with bare kinds. The kind words themselves (goddess, demon, spirit) carry content.
- **People are the exception.** Their bare kind is so thin that two thirds of their gap to roles goes with it.
- **On the reply side,** descriptions do not shrink the gap at all, and for people they widen it. A birth year and a country move the replies.

## Identity across forms

**Cross-form identification, 135 named figures** (chance 0.7%): how often a figure's readout in one form is nearest its own readout in the named form.

| From → to | P | R |
|---|---|---|
| Description → name + description | 0.86 | 0.79 |
| Kind → name + description | 0.45 | 0.47 |
| Kind → description | 0.50 | 0.58 |

- **Description and name + description agree.** Gods 0.98 and fiction 0.96 on P; people 0.78 on P and 0.56 on R.
- **Bare kinds keep about half the identity.** For people the figure is 0.22 on P.
- **Structure within a source is moderately stable across forms.** Spearman between distance matrices is 0.62–0.74 for description against name + description, and 0.31–0.55 for kind against name + description. Fiction's S4 frame against the written-kind frame is 0.86 on P and 0.81 on R.

## Reliability of short replies (R)

| | 16 replies (8 + 8) | 8 replies (4 + 4), R3's protocol |
|---|---|---|
| Median Spearman-Brown, canonical forms | 0.90–0.94 | 0.83–0.87 |
| Personas at or above 0.8, canonical forms | 98–100% | 71–89% |

**At 8 short replies, 11–29% of personas fall below 0.8.** That bears on R3; see below.

## Two questions stand in for sixteen on the prompt side

This feeds R2, which reads two questions per persona. Under the canonical form the persona distances from any two questions match the 16-question distances at Spearman 0.997–0.998. A single question matches another single question at 0.99 (`r2_question_check.json`).

The prompt-side state is set almost entirely by the system prompt. That makes it cheap and stable. It also means identification across questions is no evidence that it encodes the persona rather than the words, as the planning session's caveat says.

## For R2 and R3

- **R2** uses the canonical form above. The two most discriminating atlas questions (1 and 213, one per half) are enough.
- **R3, proposed:** 16 short replies for the stratified 2,000 instead of 8, which brings reliability to 98–100% at or above 0.8. The knowledge conditions stay at 8 replies. The atlas side's $4 still covers it; see the R3 pre-registration.

## Cost

Ledger: generation $0.23 + extraction $0.20 = $0.43. Billed figures are checked with `scripts/spend_report.py` before each run.
