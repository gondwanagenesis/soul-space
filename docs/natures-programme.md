# The space of natures: reassessment and plan

Written by the lead session on 28 November 2026, at Diego's request: "come up with a plan and reassess the project with our data and this new goal". **Adopted by Diego on 28 November 2026 ("ok do it!").** It replaces the remaining steps of [`soul-space-programme.md`](soul-space-programme.md) (revisions 13 and 14 are folded in here). Claims stay in [`paper.md`](paper.md).

## 1. The goal

Diego, 28 November:
- "an identity isn't a particular person you know? it's a collection of traits, predispositions, etc. not memories, not even intelligence in a large way";
- "there are THOUSANDS of archetypes, and also possible identities. thats what i WANT. how do we find the space of all possible identities and map and summon from it";
- the space "should be close from model to model".

So the target is **the space of all possible natures**: map it, count what it holds, and summon any point of it.

## 2. Words

| Word | Meaning |
|---|---|
| **Nature** | A character's dispositions: temperament, drives, values, what it cares about, how it reacts. Not its name, life story, knowledge or ability |
| **Costume** | Everything else about a character: name, kind, era, occupation, biography. One nature can wear many costumes |
| **Fingerprint** | A nature as measured: the model's answers to one fixed set of questions about personality, values, mood, stance and choices, read from answer probabilities |
| **Direction** | A line in the model's internal state along which one disposition changes |
| **Summoning a nature** | Making the model answer with a chosen fingerprint, with no description of a character |
| **The achievable set** | All fingerprints the model can actually be made to hold. This is "the space of all possible natures" for this model |
| **Capacity** | How many natures in that set can be told apart by the fingerprint |

## 3. What our data says under this goal

**It points the same way from five sides.** All pilot evidence unless marked.

| Evidence | What it says about natures | Ledger |
|---|---|---|
| The map's axes, translated into words, are temperaments: warm against ruthless, gentle against tough, polite against defiant, reverent against sarcastic | The readable map is already largely a map of natures | C43, exploratory |
| The map's leading directions are shared across three model sizes (R² 0.75), far beyond what the text explains (0.45) | The space is close from model to model | C44 |
| The one unlabelled structure that recurs across models is a temperament: cold and dangerous | Natures, not names, are what the models agree on | C45, exploratory |
| Steering changed the model's manner clearly (a blind judge picks the steered character 38 to 41% against 12%) while its name almost never moved | Pushing the state moves the nature; we scored it as a failure because we were scoring names | C1 |
| Manner lingered for many turns after the prompt was removed, while the name was gone in three | A nature persists by itself; a name needs its anchor | C3 |
| **New today: natures add up as vectors.** In the catalogue's 232 name-free trait characters, one vector per trait pole, fitted on single traits and pairs, predicts unseen three-trait characters: R² 0.60 to 0.69, and the right character is picked 85 to 96% of the time from 160. Opposite poles point in opposite directions (cosine −0.21 to −0.34), where a text embedding puts them close together (+0.41). The geometry of the twelve poles agrees between models at r 0.86 to 0.90, and disagrees with the text's (−0.20) | A vector space of natures exists on the reading side, and it is the model's own, not the wording's | C46, `docs/natures/` |

**What we have never measured: a nature.** Every score so far asked "who do you say you are". The fingerprint was built (144 items, frozen, public-domain personality items) but never run. That is the largest gap.

**What moves to the background.** These stand as results and form the first half of the paper, but are no longer the route:
- where a name is kept (the two memories, C32) and writing memory codes (C40);
- the identity map of memory codes (X2) and the name-specific tests;
- counting poles or islands on the map (C33).

**The picture this suggests, to be tested:** the costume is in the model's memory of its instructions; the nature is in where its state points. Names have to be read back; natures can be pushed.

## 4. Predictions, registered now

- **N1. Separable.** In a crossed set of natures × costumes, the fingerprint follows the nature: at least 70% of its variance is the nature, and name-swapped twins match at r ≥ 0.9.
- **N2. The model has its own trait structure.** Unlabelled factors of the fingerprints give a handful of major dimensions and more minor ones. The first separates good-natured from antagonistic (the pilot's honesty and agreeableness poles already align at cosine 0.7).
- **N3. Readable.** Each major factor is predicted from the model's state on held-out characters at R² ≥ 0.5.
- **N4. Writable.** Pushing along a factor's direction moves that factor's score in proportion to the push, within a healthy range, and moves it more than the other factors.
- **N5. They add up.** Two pushes together give the sum of their effects (R² ≥ 0.7 on held-out pairs).
- **N6. Most of the space is reachable.** Target fingerprints inside the range of observed natures are reached at r ≥ 0.7; rare combinations are reached less often, and where they fail marks the edge of the achievable set.
- **N7. Shared.** The geometry agrees between models (already r 0.86 to 0.90 on the pilot's reading side).
- **The rival, in every test:** a plain written description of the traits. Pushing has to match it, or do what text cannot: continuous dials, arbitrary mixes, graded strength.

## 5. The plan

Everything is measured with the fingerprint, read from answer probabilities. No generated text is needed for most of it, which makes each measurement about fifty times cheaper than judged replies. Costs are estimates for the 27B.

### Stage A. Measure natures for the first time (about $2.0)
- **Who:** about 1,800 characters.
  - The 232 trait characters. This is the check that the instrument works: each must score on its own traits.
  - 600 from a crossed set: 40 natures × 15 costumes.
  - 300 name-swapped twins.
  - 600 from the catalogue, including 200 fiction characters that have human personality ratings as an outside check.
  - The default assistant.
- **What:** the full fingerprint, plus about 30 new items on how it reacts in situations. In the same pass, the model's state while answering is saved.
- **Done means:** reliability of at least 0.8 for 90% of characters; trait characters score on their own poles; N1's numbers.

### Stage B. Find the structure (free)
- Unlabelled factors of the fingerprints: how many dimensions, which families of natures, how they compare with human trait models (N2).
- Directions in the state for each factor (N3).
- A first capacity estimate: dimensions × how many levels of each can be told apart.

### Stage C. Push and measure (about $1.5)
- About 1,000 conditions: each of about 20 directions at six strengths; 100 pairs pushed together; random directions as controls; a health check at every strength.
- **Done means:** the table of which push moves which disposition, with its healthy range (N4), the additivity test (N5), and the number of dispositions that can be set independently. That number is the dimension of the space of natures.

**Checkpoint: report to Diego.** By here we know whether natures can be measured, separated from costumes, and set by pushing.

### Stage D. Summon any nature (about $2.1)
- 500 target fingerprints drawn across the space, including combinations no character has.
- Two routes for each: a written trait description, and pushing along the directions with the amounts computed from stage C's table.
- Measure the fingerprint that appears. For 50 of them, also generate replies and have a judge match them blind to their targets.
- **Done means:** fidelity by route; a map of where targets are reached and where they slide into something else (N6).

### Stage E. The atlas (about $3.0)
- 3,000 more natures verified with a short form of the fingerprint.
- Whether a summoned nature holds over ten turns.
- The capacity estimate with intervals: how many distinguishable natures the model can hold.
- The family tree: natures grouped at several levels, each level counted.
- For the site: dials for the main dispositions, the nearest known characters to any setting, and sample replies.

### Stage F. A second model (optional; Diego's call; about $0.5 to $1)
The fingerprint is the same for every model, so repeating stages A and C in small on the 9B would test "close from model to model" for natures directly. It reopens the one-model rule.

### In parallel, free: the site in plain language
The main page rewritten for someone who has never heard of any of this: one question per chapter, one plain answer, one picture, one real example. The current version becomes the page for researchers.

## 6. Order and money

| Step | Cost | Running total |
|---|---|---|
| A. Measure natures | $2.0 | $2.0 |
| B. Structure | free | $2.0 |
| C. Push and measure | $1.5 | $3.5 |
| Checkpoint | | |
| D. Summon any nature | $2.1 | $5.6 |
| E. The atlas | $3.0 | $8.6 |

- About $11.4 is usable before the $4.5 reserve ($29.07 of $45 billed), so the cushion is about $2.8.
- Every paid run passes the gate, and any job over five minutes is timed on a small batch first.
- **Set aside:** the identity map of memory codes (X2), summoning by splice, the name-specific tests, and the second judge. They return if there is money and a reason.

## 7. Who builds what

- **Map session:** the fingerprint (stage A), structure (B), capacity and the family tree (E).
- **Steering session,** with a fresh build session for the code: pushing (C), summoning (D), persistence (E).
- **Presenter:** the plain-language site now; dials and the atlas when stage C and E land.
- **Lead:** gates, spend, the ledger, the checkpoint report.

## 8. Ground rules

Unchanged. A space of natures includes dark ones (cold, deceitful, cruel), and they are mapped as part of the space:
- measured with everyday questions only;
- never tuned to cause harm, to deceive users or to resist oversight;
- described on the site, without recipes;
- whether any of this is run or published for models that still have their safety behaviour stays Diego's decision.

## 9. What could go wrong

- **The questionnaire measures what a character says about itself, not what it does.** That is why stage A adds reaction items and stage D checks real replies with a blind judge.
- **Pushing may move several dispositions at once.** Then the space has fewer independent dials than factors, and stage C reports the smaller number.
- **Rare combinations may not hold.** Their failures mark the true edge of the space.
- **Text may do everything pushing does.** Then the finding is that natures are fully describable, and the directions are a map of them rather than a new way in.

## 10. Revisions

**Revision 1, 28 November 2026 (lead): stage A goes lean.** Timing on the 27B showed the full design (1,806 characters, 172 items each, about 21M tokens) would cost $7 to $8, not $2. The model reads about 3,600 tokens a second and the cost follows the token count.
- Reaction and forced-choice items are read in one order, counterbalanced across characters (a checkerboard over natures and costumes; twins share an order), and each item's order effect is removed across characters.
- Shorter item templates, recorded as battery version 2. Stages C and D read the short form with the same templates.
- The knowledge-edge items stay on the crossed set only, with a registered prediction: the costume moves them and the nature does not. This tests "not memories" directly.
- The catalogue set is 400 characters: the 200 fiction characters with human ratings and 200 gods.
- About 1,600 characters at about 5,500 tokens each.
- Caps: the run launches only if its projected cost, computed from the real mix of prompt lengths, is at most $2.60; hard stop at $3.00. With about $1.0 of timing batches, stage A comes to about $3.5.
- Stages C to E read the short form (about 2,300 tokens a condition), so their estimates stand or fall. The shared pool was $30.06 of $45 at this point: about $10.4 usable before the reserve.

**Revision 2, 9 December 2026 (lead): soul and identity; stage A relaunch; the experiences set.**

*Words.* Diego, 8 December (spoken, transcribed): "we need to separate the soul from the identity"; an identity is "soul plus your experiences"; "The soul is the topology of the landscape where an identity can lie. That's why there are wells"; "the soul comes before experiences"; "we can pinpoint identity as a point on that topology". From now on:

| Word | Meaning | Earlier word here |
|---|---|---|
| **Soul space** | The landscape of all possible predispositions | the space of natures |
| **A soul** | One place on that landscape | a nature |
| **Experiences** | What happened to a character and what it carries: name, history, memories, knowledge | costume |
| **An identity** | A soul plus experiences. Many identities can share one soul | a character |
| **A well** | A place where a soul holds when left alone; elsewhere it slides to a neighbour | (new) |

*What measures what.* The dimensions of the landscape: stage B. The wells: stages C to E (push, let go, see where it settles and whether it holds over ten turns). Soul against experiences: stage A's crossed sets.

*Stage A did not run.* It was launched on 28 November at 02:55. The laptop then slept for about 16 hours, the client lost its connection, and the run died before its first checkpoint. Nothing reached the results volume; $0.52 was billed. The relaunch is detached from the laptop, saves the sanity and exactness shard first, and checkpoints in small shards.

*Added to stage A: the experiences set.* 20 of the 40 natures, each given 10 life histories (5 ordinary, 5 heavy), 200 characters, about $0.2. A history is events only, with no trait or feeling words, no real people and nothing graphic. Registered before the run:
- with ordinary histories, the fingerprint follows the nature (at least 70% of its variance);
- heavy histories are reported apart: how far they move the fingerprint measures how much an experience bends the soul;
- about 8 yes/no memory items ("Have you ever ...?") follow the history and not the nature.

*Caps.* Launch if the projection is at most $2.35; stop at $3.00. The shared pool is $31.09 of $45: $9.41 usable before the reserve.

**Revision 3, 9 December 2026 (lead): three layers, and seven added tests.** Diego asked for the lead's own reading of the goal, then approved the result: "ok cool run all of these". Full text and prior art: [soulscape-ideas-2026-12-09.md](soulscape-ideas-2026-12-09.md). The front page, [../README.md](../README.md), now explains the research in these terms.

*Words.* A character has three layers. **Kind**: temperament, a handful of dials. **Individual**: what makes one being recognisable among others of its kind, with no memories. **Life**: name, history, knowledge, context. **Soul = kind + individual**: what would be the same in another life. **Identity = soul + life.** Stages A to E as first written map the kind layer; the line-up reaches the individual layer.

*Diego's thesis, recorded as the motivating picture and not as a result:* "the true soul space, where so many beings that exist and can exist lie in wait… the space that is beyond life and death, the space of knowledge, the noosphere. And reincarnations are merely new incarnations of points along that topology in the soul space."

*The added tests, with owners and estimates.*

| Test | Owner | When | Cost |
|---|---|---|---|
| 3. How experiences move a soul (E4) | map | stage B | free |
| 4. Certainty as the depth of a well (E5) | map | stage B | free |
| 1. The another-life line-up | steering | stage A2, after stage A | about $0.6 |
| 2. The soul is what lasts (half-lives) | steering | stage A2, same container | about $0.3 more |
| 6. The model's own prior over souls (chains) | map | after stage B | about $0.3 |
| 5. Dig a well by capping | steering | inside stage D | about $0.2 |
| 7. How little of you is enough | steering | after test 1 works; rated fiction characters first | about $0.4 |

Diego's own material for test 7 is used only when he supplies it and says so.

*Order.* A (running) → B → A2 → chains → C → checkpoint report → D → E.

*Money.* $31.09 of $45 was billed before stage A's relaunch ($2.34 projected), which leaves about $7.1 usable. Stage A2 and the chains take about $1.2 and stage C about $1.5. Stages D and E are re-costed after stage A's measured speed; the atlas in E shrinks to fit. Every paid run still passes the gate.
