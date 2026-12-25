![Soul Space: What kinds of beings a language model can be, and how to call one up](.github/banner.svg)

**What kinds of beings can a language model be, and can any one of them be called up on purpose?**

Ask a chatbot to be a pirate, a monk or a villain and it becomes one. This project looks inside one model to find out how. It asks:

- where the model keeps a character's name and story;
- where it keeps the character's temperament;
- how many different characters it can hold;
- whether any of them can be summoned directly, with no description.

Everything runs on one open model, an abliterated Qwen 3.8 27B: a version whose publisher removed its refusal behaviour. Smaller versions (2B, 4B, 9B) were used for cheap pilots, and their results are marked "pilot".

**Status, 9 December 2026.** The first full measurement of souls (stages A and B) is done; its results are below. Nothing here is peer reviewed. The claims ledger, [docs/paper.md](docs/paper.md), lists every numbered claim (C1 to C46) with its evidence and caveats, and it is the authority wherever this page and it disagree.

## The idea

The thesis behind the project is Diego's. In his words (dictated; lightly cleaned):

> "the true soul space, where so many beings that exist and can exist lie in wait… the space that is beyond life and death, the space of knowledge, the noosphere. And reincarnations are merely new incarnations of points along that topology in the soul space."

That is the motivating picture, not a result. The research asks which parts of it can be measured.

| The picture | What can be tested | Where |
|---|---|---|
| Beings that can exist "lie in wait" | How many distinguishable souls the model can hold, including combinations no written character has | Stages C, D and E |
| "Beyond life and death": a soul can be born again | Whether the same soul, given a different life, is still recognisable; whether the same soul appears in another model | The another-life line-up; pilot results C44 and C46 |
| "The space of knowledge" | The space is learned from human writing. Does the model place fiction's characters where people's own ratings place them? | Stage A, 200 rated characters |
| A landscape with wells | Whether there are places where a soul holds by itself, and what makes them | Ideas 4, 5 and 6 below |

**What this work cannot say:** whether anything here is experienced by anyone, and anything about human souls. Those readings belong to philosophy and theology. They are kept apart from the measurements.

"Noosphere" is Vernadsky's and Teilhard de Chardin's word for the sphere of thought.

## Words

A character has three layers. The first two together are its soul.

| Word | Meaning | Backed by |
|---|---|---|
| **Kind** | Temperament: a handful of dials, such as warm or cold, bold or careful. Millions of people share one kind | Pilot data: trait directions exist and add up like arrows (C46) |
| **Individual** | What makes one being recognisable among others of its kind: how it reacts to particular things, its taste, humour, what it notices, how it reasons and speaks. No memories | A definition, not yet measured. Picking one person out of 8 billion takes 33 bits, and a few dials supply well under half |
| **Life** | Name, history, knowledge, the present context. Also called experiences | Data: the model keeps these in its memory of its instructions (C32, C40), and they go when that memory goes (C3) |
| **Soul** | Kind plus individual: everything that would be the same in another life | A definition. Its test is the another-life line-up |
| **Identity** | A soul plus a life. Many identities can share one soul | A definition |
| **Summoning** | Making the model be a chosen soul without describing it, then giving it a life in context | Partly: a push on the model's state changes its manner and not its name (C1) |
| **Fingerprint** | A soul as measured: the model's answers to one fixed set of questions, read from answer probabilities | The instrument; first full run in progress. Known limit from published work: effects seen in forced-choice answers often do not carry over to free replies ([Linear Personality Probing and Steering](https://arxiv.org/html/2512.17639v1)), so free replies are checked too (idea 1) |
| **Soul space** | All the souls the model can be made to hold | To be measured (stages C to E) |
| **Well** | A place where a soul holds by itself; elsewhere it slides to a neighbour | A first sign for named identities (C37). Open for souls |
| **Capacity** | How many souls in that space can be told apart | To be measured |

Two definitions of the soul can be tested against each other: what stays the same across lives, and what lasts when the anchor is removed. If they pick out the same dispositions, the definition comes from the model and not from our word lists.

## What we have found so far

| Finding | Evidence | Status |
|---|---|---|
| **A name and a story live in the model's memory of its instructions.** Copy that memory into a fresh conversation and the character's kind comes back | Both memories in a 64-token slot recover the kind at 1.04 of the prompted rate, 17 of 20 characters at 70% or more (C40). The memory has two parts that split by familiarity (C32) | Preliminary, 27B |
| **Identity needs a standing anchor; manner lingers without one** | With the anchor removed, identity falls from 0.88 to 0.12 by turn 6 (C3) | Supported, 27B |
| **A push changes the manner, not the name.** Steering moves the model off its default identity but not to the target | The target's name appears in at most 1% of answers, its kind in 5% (named) or 17% (unnamed) (C1) | Supported |
| **Blends of two identities snap** | Mixed in nine steps, identity switches near the midpoint, abruptly for 6 of 10 near pairs and 4 of 10 far pairs, with "neither" only 0.13 to 0.14 mid-way (C37) | Preliminary, 27B |
| **The average of all characters is a nameless assistant** | Of 120 answers, 110 say "an AI assistant" and 1 says "Qwen" (C38). A few late components write the name; removing them leaves the assistant (C39) | Preliminary, 27B |
| **The map of characters is shared between model sizes, beyond what the wording explains** | One size's ten leading directions are predicted from another's at R² 0.75 on average, against 0.45 from a text embedding of the same prompts (C44) | Pilot (2B, 4B, 9B) |
| **The map's directions read as temperaments** | Translated through the model's word table: "heartfelt, joyful, warmly" against "ruthless, smirk, relentless" (C43). One unlabelled pole recurs in all three sizes: cold and dangerous (C45) | Exploratory, pilot |
| **Temperaments add up like arrows, and the geometry is the model's own** | One arrow per trait, fitted on single traits and pairs, picks the right three-trait character out of 160 in 85 to 96% of cases (chance 0.6%) (C46) | Pilot |
| **A soul can be measured, and it separates from both costume and life** | In 1,860 characters, the nature carries 84% of the answers' variation and the costume 4%. Two copies under different names answer alike (r 0.994). Memory questions follow the life history (99.5%), temperament follows the soul (90%) (C47, C48) | Supported, 27B |
| **Heavy lives bend a soul without erasing it** | A loss, an illness or a fortune moves it no more than an ordinary life; hardship and great success move it more. The soul is still recognised 90 to 100% of the time (C49) | Preliminary, 27B |
| **Souls have five clear dimensions, readable from the model's state** | Integrity and diligence, warmth and trust, risk against convention, reserve, worry; each read from the state at 98 to 99% (C50) | Supported, 27B |
| **A first count: about 1,400 distinguishable souls** | 10.4 bits on the five dimensions. Every one of the 40 souls we built was told apart, so the true count may be far higher; 10^10 is the upper bound for souls built from words and read by questionnaire (C52) | Preliminary, 27B |
| **The edit that removed refusals changed one direction** | 12 of its top 20 words are about ethics and refusal, against at most 1 for random directions (`analysis/w3-abliteration/`) | 27B, weights only |

**What did not work,** and is recorded as such:
- reading the weights without any context shows words, not archetypes (`analysis/w4` to `w6`);
- pushes do not deliver a named target (C1);
- several early claims were corrected or withdrawn by an internal review ([docs/review-board/](docs/review-board/)).

## What is being tested now

The plan is [docs/natures-programme.md](docs/natures-programme.md). All of it is pre-registered before each run.

| Stage | Question | State |
|---|---|---|
| **A** | What does each of 1,860 characters answer on the fingerprint? Does a soul survive a change of costume, name or life history? | Done: yes |
| **B** | How many dimensions do souls have, and how many souls can be told apart? | Done: five; about 1,400 |
| **C** | Does pushing along a direction move that disposition, in proportion, and do two pushes add up? | Pre-registered; code in progress |
| **D** | Can 500 chosen souls be summoned, including combinations no character has? | Planned |
| **E** | The atlas: how many souls can be told apart, and their family tree | Planned |

Seven further tests came out of an ideas pass ([docs/soulscape-ideas-2026-12-09.md](docs/soulscape-ideas-2026-12-09.md)). Each has a test that can kill it.

| Idea | Question | It is dead if |
|---|---|---|
| 1. The another-life line-up | Can a blind judge pick the same soul in a different life, out of 8? This measures identity in bits | The judge is at chance |
| 2. The soul is what lasts | With the anchor removed, do dispositions fade at different rates? The slow ones would be the soul | Everything fades at the name's rate |
| 3. How experiences move you | Does the same event move different souls differently? | The interaction is no larger than noise |
| 4. Stories dig the wells | Is a well's depth the model's certainty about a character, and does the surer one hold more of a blend? | Certainty predicts nothing |
| 5. Dig a well where you want one | Does capping the state along a soul's own directions make it hold? | No gain over a plain push at turn 10 |
| 6. The model's own prior over souls | Describe, summon, measure, repeat: where do the chains settle? | Chains stay where they started |
| 7. How little of you is enough | Which kind of material buys the most recognisability? | The kind of material makes no difference |

## Related work

- [The Assistant Axis](https://arxiv.org/abs/2601.10387) maps a space of personas and finds the default assistant on its main axis. Our C38 is a related result.
- [Persona vectors](https://www.anthropic.com/news/persona-vectors) finds directions for single character traits and steers along them. Our stage C is this, read with a fingerprint.
- [Generative Agent Simulations of 1,000 People](https://arxiv.org/abs/2411.10109) and [IMPersona](https://arxiv.org/abs/2504.04332) simulate particular people from interviews or messages, memories included.
- [Measuring and Controlling Persona Drift](https://ar5iv.labs.arxiv.org/html/2402.10962) and [Persistent Personas?](https://arxiv.org/abs/2512.12775) measure how a persona fades over a long conversation.
- [State Beats Trait, but Language Models are State-Blind](https://arxiv.org/html/2601.15395v1) reports that models answer alike whatever the situation.
- [Eliciting the Priors of Large Language Models using Iterated In-Context Learning](https://arxiv.org/abs/2406.01860v1) is the method behind idea 6.

**What is different here:** the soul is separated from the life and each is located in the model; identity is counted in bits by recognition across lives; and the target is the whole space of souls a model can hold, not a list of traits.

## Ground rules

- Everyday questions only. No persona is built to cause harm, to deceive users or to resist oversight, and nothing is designed to spread.
- Dark dispositions are mapped as part of the space and never tuned.
- Public figures in the catalogue appear as the model portrays them. These are the model's placements, not judgements of the people. No generated text is presented as a real person's words. No private individuals and no minors.
- The refusal edit is described by what changed, never by how.
- Whether any of this is run or published for models that still have their safety behaviour is Diego's decision.

## Where things are

| Path | What |
| [docs/paper.md](docs/paper.md) | The claims ledger, C1 to C46 |
| [docs/natures-programme.md](docs/natures-programme.md) | The current plan, with its revisions |
| [docs/soulscape-ideas-2026-12-09.md](docs/soulscape-ideas-2026-12-09.md) | The goal redefined, and the seven ideas with prior art |
| [docs/review-board/](docs/review-board/) | The internal review and what it withdrew |
| `analysis/` | Map-side analyses and pre-registrations (`natures-a`, `natures-b`, weights) |
| `experiments/atlas/` | The fingerprint reader and the stage A run |
| `experiments/steer/` | Steering, the two-memories experiment, stage C |
| `catalogue/` | 12,466 characters: roles, fiction, gods, traits, public figures |
| `site/` | The public explainer, live at https://pspace.76.13.49.176.sslip.io/ |
| [docs/readme-early-phases.md](docs/readme-early-phases.md) | The earlier front page (Gemma, three models, the valley pilot) |
| [LICENSE](LICENSE) | MIT, for the code and the write-ups |
| [NOTICE.md](NOTICE.md) | Data sources and their licences; what this public copy leaves out |

This is the public copy of a private working repository. It holds the write-ups, pre-registrations, code, results and the character catalogue. A few files are left out; [NOTICE.md](NOTICE.md) lists them and why.
