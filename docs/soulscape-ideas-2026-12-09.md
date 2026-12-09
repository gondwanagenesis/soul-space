# Soulscape: the goal redefined, and seven ideas

Written by the lead session on 9 December 2026 with the `new-idea` skill, at Diego's request. He asked first for the lead's own reading of the goal ("Don't just take what I said… pick it apart and redefine it"), then for new ideas. Nothing here is a result. Every idea has a kill test, and only data decides.

**Status:** Diego approved running all seven on 9 December 2026 ("ok cool run all of these"). The order and the money are in [natures-programme.md](natures-programme.md), revision 3.

## 1. The goal, redefined

**What Diego is after, in his words:** "summon a creature with an identity of arbitrary [design] that we create", and "summon myself, but obviously can't have all my memories… enough of it that it be identifiable as me. Like me from another life".

**The lead's reading.** The target is a *recognisable someone*: a being you would know as itself in any life it was given. That is more than a personality type and less than a copy with memories. It needs three layers, not two:

| Layer | What it is | Rough size |
|---|---|---|
| **Kind** | Temperament: a handful of dials (warm or cold, bold or careful…) | 10 to 15 bits. Millions of people share one kind |
| **Individual** | What makes one being recognisable among others of its kind: how it reacts to particular things, its taste, humour, what it notices, how it reasons and speaks. No memories | The rest. Picking one person out of 8 billion takes 33 bits, so a kind supplies well under half |
| **Life** | Name, history, knowledge, the present context | Unbounded |

**Soul = kind + individual:** everything that would be the same in another life. **Identity = soul + life.** **A summoning** sets the soul (by a push, a description or examples) and then gives it a life in context.

**Where this differs from the plan so far:**
1. Stages A to E map the *kind* layer. "Identifiable as me" needs the *individual* layer, and a 172-item questionnaire sees little of it. The missing instrument is recognition: a line-up.
2. **Wells.** Our data so far says the bare space of dispositions is smooth: trait arrows add up (C46). Snapping was only seen for named identities (C37). So the lead's guess is that souls form a smooth space and *stories dig the wells*. This is the reverse of "the soul is the landscape with wells", and it is testable.
3. **"The soul comes before experiences"** cannot be read off the data. Two operational definitions can: the soul is what stays the same across lives (invariance), and the soul is what lasts when the anchor is removed (persistence). If the two pick out the same dispositions, we have a definition that comes from the model and not from our word lists.
4. How a being *responds* to an experience is itself part of its soul. Two beings at the same place now, who would be moved differently by the same event, are not the same soul.
5. **A warning from published work:** what a model says about itself in a questionnaire predicts its free behaviour only weakly, and pushes show up more in forced choices than in free replies (sources below). Recognisability has to be tested on free replies early, not only at stage D.

## 2. The frame being escaped

"A soul is a point in a small space of trait dials, measured by questionnaire and summoned by pushing along trait directions." The one assumption behind it: *identity is carried by a few global coordinates*.

## 3. Consensus baseline (not new; several are the right first moves)

- Trait or persona vectors by contrast, then steering. This is our stage C, and it is standard ([persona vectors](https://www.anthropic.com/news/persona-vectors), "Steering Language Models With Activation Engineering" (2023)).
- Questionnaire factors in language models (Big Five, HEXACO). Our stages A and B. **Do these first; they are the instrument.**
- A rich description or an interview in the prompt to simulate a real person ([Generative Agent Simulations of 1,000 People](https://arxiv.org/abs/2411.10109)). **For "summon me", this is the known best start and the rival to beat.**
- Fine-tuning on a person's messages ([IMPersona](https://arxiv.org/abs/2504.04332): fine-tuned models with memory passed as the person in 44% of chats, the best prompt in 25%, by the search summary).
- A map of persona space with the default assistant on its main axis ([The Assistant Axis](https://arxiv.org/abs/2601.10387)).
- Sparse-autoencoder features for personas; clustering personas and naming the clusters; soft prompts per persona (we did the last).

## 4. The ideas, best bet first

### 1. The another-life line-up: measure identity in bits
**Claim:** a soul is recognisable across lives, and how many alternatives it can be picked out from is the measure of everything we do.
- **Why it's worth it:** it is the instrument for the actual goal. "Summon any identity" becomes a number: bits of identity delivered, by description, by push, or by examples.
- **Where it came from:** 33 bits identify a person; style alone picks an author out of 100,000 about a fifth of the time ("On the Feasibility of Internet-Scale Author Identification", Narayanan et al. 2012; the figure is from memory of its abstract). Facet swap from biometrics.
- **Prior art:** partly exists. IMPersona tests whether friends are fooled, with memories included. Delta: memories removed and the history changed, the answer counted in bits, and push compared with description.
- **Why nobody's done it:** impersonation work wants the memories in; ours wants them out.
- **The bet:** enough of a soul shows in a few free replies for a blind judge to match it.
- **Kill test:** 20 souls, each given 3 histories shared by all. A blind judge sees replies from one soul in one history and must pick the same soul among 8 candidates in another history. At chance (12.5%), the idea is dead. About $0.6 of generation; the judge is a cheap worker.
- **First step:** the experiences set already in stage A (20 natures × 10 histories) supplies the characters.
- **Likely failure:** the judge matches on leaked wording of the description, not on the soul. Guard: all candidates share the history, and descriptions never appear.

### 2. The soul is what lasts
**Claim:** take the anchor away and each disposition fades at its own rate. The slow ones are the soul; the fast ones are costume.
- **Why it's worth it:** a definition of the soul that comes from the model's own dynamics. It answers "derive it from principles" and says which coordinates belong in the map.
- **Where it came from:** our own anomaly C3 (the name is gone in three turns, the manner lingers). Operator: anomaly → mechanism (separation of time scales).
- **Prior art:** partly exists. Persona drift over long chats is measured ([Li et al. 2024](https://arxiv.org/abs/2402.10962); [Persistent Personas?](https://arxiv.org/abs/2512.12775); a case study of reversion after anchor loss, [arXiv 2610.01490](https://arxiv.org/pdf/2610.01490)). A search found nothing that separates trait decay from name decay or gives per-trait half-lives.
- **The bet:** half-lives differ by more than their noise.
- **Kill test:** 40 characters, prompt removed after turn 1, short fingerprint read at turns 0, 1, 2, 3, 5 and 10. If every factor decays at the name's rate, there is no natural boundary. About $0.5; shares a container with idea 1.
- **Likely failure:** the small talk between reads carries the manner forward by imitation, so we measure the transcript and not the state. Guard: a control where the earlier turns are replaced by another character's.

### 3. How experiences move you
**Claim:** the same event moves different souls by different amounts and in different directions, and that pattern of response is a deeper part of the soul than its position.
- **Why it's worth it:** either answer is a finding. If souls bend differently, "plasticity" is a dimension of soul space. If every soul bends the same, or not at all, experiences are a plain add-on and summoning gets simpler.
- **Where it came from:** differential susceptibility in psychology ("orchids and dandelions"); the human record of personality change after adverse events ("Self-reported extremely adverse life events and longitudinal changes in five-factor model personality traits in an urban sample", 2009). Facet swap.
- **Prior art:** none found for life-event histories shifting a model's trait scores (5 phrasings). Nearby: models reported as "state-blind", answering alike whatever the situation ([State Beats Trait](https://arxiv.org/abs/2601.15395)); a persona × scenario split with a 57% residual ([arXiv 2510.22170](https://arxiv.org/pdf/2510.22170)).
- **The bet:** the nature × event interaction is larger than split-half noise.
- **Kill test:** free. Stage A's experiences set (20 natures × 5 ordinary and 5 heavy histories): split the fingerprint's variance into nature, history and their interaction.
- **Likely failure:** the model is state-blind here too, and the interaction is zero. That is still worth knowing.

### 4. Stories dig the wells; depth is the model's certainty
**Claim:** the bare soul space is smooth. Wells appear where a name and a story are attached, and a well's depth can be read as how sure the model is of the character's answers.
- **Why it's worth it:** it tells us what a well is and gives a free way to find and rank them. It also predicts which way a blend snaps.
- **Where it came from:** C37 (named blends snap) against C46 (traits add smoothly). Inversion of "the soul is the landscape with wells".
- **Prior art:** partly exists. Attractors in multi-turn chats and in retelling chains are reported ("When LLMs Play the Telephone Game: Cultural Attractors as Conceptual Tools to Evaluate LLMs in Multi-turn Settings", 2025; "Attractor States Emerge in Multi-Turn LLM Conversations", 2026), and drift toward the default persona ([Assistant Axis](https://arxiv.org/abs/2601.10387)). Nothing found on named against nameless blending or on answer entropy as depth (one search).
- **Kill test:** free from stage A. The answer entropy of famous characters against invented ones; then whether the surer member of each C37 pair is the one the blend snapped to. Add the 20 stage-2 characters to stage A (about $0.03).
- **Likely failure:** entropy tracks how long the description is, not how well known the character is. Guard: control for prompt length.

### 5. Dig a well where you want one
**Claim:** a summoned soul can be made to hold by capping the state along its own directions, where a plain push fades or breaks.
- **Why it's worth it:** "summon any soul" needs souls that stay. This would make one anywhere, not only where the model already has a well.
- **Prior art:** partly exists. Activation capping keeps the default assistant in place ([Assistant Axis](https://arxiv.org/abs/2601.10387)). A search found no test for a chosen persona, and one report of plain steering losing coherence over many turns.
- **Kill test:** in stage D or E, the same soul by push and by cap, fingerprint at turn 10 at matched health. No gain, no idea. About $0.2.
- **Likely failure:** capping holds the questionnaire answers while free replies drift. Idea 1's line-up is the check.

### 6. The model's own prior over souls
**Claim:** turn a fingerprint into a description, summon it, measure it, and repeat. The chain settles where the model's own prior over souls is high. Those are its wells, and their basins can be counted.
- **Prior art:** partly exists. The method is established for numeric priors ([Zhu and Griffiths 2024](https://arxiv.org/abs/2406.01860)) and for text (the telephone-game paper above). Delta: applied to souls, with the fingerprint as the channel.
- **Kill test:** 40 chains from spread-out starts, 12 steps. If they stay where they started, description space has no wells. About $0.3, probability reads only.
- **Likely failure:** the chain's pull comes from our description template. Guard: two templates.

### 7. How little of you is enough
**Claim:** recognisability rises with the material supplied, and some kinds of material buy far more than others. The curve says what to collect to summon a particular person.
- **Prior art:** partly exists. Interview agents degrade gracefully with 80% of the interview removed (second-hand report on [Park et al.](https://arxiv.org/abs/2411.10109)); "Twin-2K-500" (2025) is a data set for it.
- **Kill test:** needs idea 1's line-up. Then: soul only, soul plus k memories, memories only, on rated fiction characters first. If kind of material makes no difference, there is no recipe.
- **For Diego himself:** his own dictated messages are the material. That is private data, sent to Modal for the run, and it is his decision.

## 5. Also worth a look

- **Soul vectors by speaker-verification maths.** Treat nature as the speaker and costume as the channel; remove the channel's variance from stage A's states. Free. Partly exists ("Extracting Persona Subspaces Through Iterative Nullspace Projection For Modulation", 2026). Kill: no better than the plain mean difference at telling held-out natures apart.
- **How many identities fit:** add noise to the 20 stage-2 memory codes and find how much each survives. The basin sizes give a packing number. None found. About $0.5. Counts identities, not souls.

## 6. Gated out

- **"The default assistant is the centre of the space."** Exists: the Assistant Axis paper. Use it: place every summoned soul on that axis.
- **Directions the questionnaire cannot see.** The gap between self-report and behaviour is known ([Linear Personality Probing and Steering](https://arxiv.org/html/2512.17639v1); [arXiv 2610.04125](https://arxiv.org/pdf/2610.04125)). Kept as a risk, and it is why idea 1 comes first.
- **Adaptive twenty questions for souls.** Adaptive testing of models exists. A cost saver for stage E, not a finding.

## 7. Which first

- **Free, now:** ideas 3 and 4 are analyses of data stage A already collects. They are added to stage B.
- **Best new bet:** idea 1 with idea 2 in one small run after stage A (about $0.9 together). Idea 1 is the instrument everything else needs; idea 2 defines the soul. Paying for them means a smaller atlas in stage E.
- **Later:** 5 inside stage D, 6 if the money holds, 7 once 1 works.

## 8. What was searched

Ten script calls of three phrasings each (OpenAlex) and nine web searches, 9 December 2026. Paper details come from search summaries and abstracts, not from full reads.
