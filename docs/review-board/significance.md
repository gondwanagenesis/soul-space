# Review board: significance and ideas

Seat: significance and ideas. Written 28 November 2026. This review only read files. It made no runs and edited nothing except this file.

**What I read.**
- `experiments/valley-pilot/RESULTS.md` and `experiments/steer/RESULTS.md`
- `analysis/phase0-findings.md`, plus the `findings.md` files for s1, s4, r1, r2, w3, w4, w5 and w6
- `docs/weights-first-look-2026-11-27.md`
- `docs/literature/` (selected entries)
- `docs/paper.md`, read only as a list of candidate claims

I did not read `docs/interpretation-2026-11-27.md`.

**Solidity scale.**
- **Solid:** a registered test, adequate n, and the result survives the checks in its file.
- **Fair:** a clear effect, but on a pilot model, or with modest n, or with one judge.
- **Preliminary:** the effect points the right way, but n is small and the intervals are wide.
- **Suggestive:** an exploratory reading, or a weights-only reading with no causal test.

**Citation marks.**
- **[V]:** checked this session by web search. The sources are listed at the end.
- **[L]:** in the team's literature notes and marked verified there.
- **[K]:** a standard reference from my own knowledge, not re-checked this session.

---

## 1. The ten most interesting findings

Ranked by surprise and consequence for both audiences together. The last two columns rate each audience separately (VH = very high, H = high, M = medium).

| # | Finding, in one sentence | Evidence | Solidity | Interp. | General |
|---|---|---|---|---|---|
| 1 | **Readable, not writable.** Steering the 9B to a persona's exact place on the persona map reproduces the place and the voice (round-trip r 0.95–0.98 on the first two axes) but not the identity: identity is at most 10% of the prompted ceiling. In the 32B, all 324 steered points still said "I am Qwen". | `experiments/steer/RESULTS.md` (S3, T3 round trip, strength sweep); `experiments/valley-pilot/RESULTS.md` | Fair to solid on the pilots: registered, 40 targets, and identity moves only at strengths that break the model. Not yet run on the 27B | VH | H |
| 2 | **Identity is re-read, not carried.** Copying the last prompt token's state transfers no identity at all (0.00), even when it makes the first reply token identical to the persona run's. Copying the states over the persona prompt's positions transfers all of it. On the 27B, no single 10-layer window carries anything, and nothing from layer 43 upward does. | `experiments/steer/RESULTS.md` (S2 on the 9B, 20 of 20; X0 stage 1 on the 27B) | Solid on the 9B. Preliminary on the 27B (5 personas) | VH | M |
| 3 | **Kind without a name.** The 27B keeps identity in two memories that split by familiarity. The compact memory carries kinds and common names. For the rare demon Gusion it gives only "a spirit from the Ars Goetia… a powerful duke", without the name. The look-back memory carries rare names verbatim and fails for kinds. Together the two carry 5 of 5 personas. | `experiments/steer/RESULTS.md` (X0 stage 1) | Preliminary: 5 personas × 6 answers, and the single-memory intervals run 0.23–0.97. The familiarity prediction was registered before judging, and the judge agrees with a word-count proxy on 97 of 100 cells | VH | VH |
| 4 | **The name goes first.** When the persona prompt is removed after turn 3, identity falls from 0.88 to 0.12 by turn 6, while the voice lingers (blind pick 0.90 to 0.57). A pirate whose prompt was removed still says "Ahoy, landlubber" 16 turns later. | `experiments/steer/RESULTS.md` (Persistence); `experiments/valley-pilot/RESULTS.md` (escape after anchor loss) | Fair: 9B and 2B, only 3 further scripted turns, and only one persona (pirate) for the long tail | H | VH |
| 5 | **The kind is broad; the individual sits in a long tail.** On the 9B map, the first 5–10 coordinates say what kind of being a persona is but almost nothing about which individual (a name finds its own description at most 2% of the time). The individual sits in a tail of 20–200 coordinates. Steered voices are recognised blind for occupations (0.60–0.75) but never for real people (0 of 6). | `analysis/r2-prompt-atlas/findings.md` (Revision 5, §1); `experiments/steer/RESULTS.md` (S3, T2 by source) | Fair for the shape of the curve. Absolute matching at scale is weak (gods 4.8% against 4.1% for text), and the T2 split rests on 4 + 5 + 6 targets | H | M |
| 6 | **A spell that reads as boilerplate.** Sixteen learned soft tokens install identity at 92% of the prompted ceiling on the 2B, yet each token's nearest word is still the bland starting sentence ("Please answer the questions… clearly"). The persona lives in a small shift that points faintly at the right concepts: barista toward coffee and 咖啡, Iya toward demon and storm. | `experiments/steer/RESULTS.md` (S3 2B table; "What the 2B's virtual tokens look like") | Fair: 10 personas on the 2B, one training run each. The identity probes were held out from training | H | H |
| 7 | **A continuum with poles, not islands.** Without labels, 12,466 personas form a smooth continuum with no stable clusters. About five stable directions recur across settings and cut across gods, fiction, roles and real people: the cosmic void, the analyst, the vulnerable, the innocent and the showman. Read from the weights alone, the same catalogue shows only word families. | `analysis/r2-prompt-atlas/findings.md` (archetype census, §4–5); w4, w5 and w6 `findings.md` | The continuum verdict is solid (registered). The poles are exploratory: they rotate with the number of components. The weights negatives are solid but limited to the direct path | H | H |
| 8 | **The map is shared, and half of it is in the dictionary.** Persona geometry agrees across Gemma, Qwen and Llama: RSA 0.83–0.90, and a role carried from one model to another lands on the right role 69–84% of the time out of 275. It also agrees across sizes (2B to 9B, 0.72–0.77) and before and after abliteration (0.86). A role word's raw vector in the 27B's word table predicts its place on the 9B's broad axes (wildness R² 0.64). | `analysis/phase0-findings.md`; `analysis/s4-atlas/findings.md` (§6–7); `analysis/r2-prompt-atlas/findings.md`; `docs/weights-first-look-2026-11-27.md` (finding 3) | Fair. The agreement between models does not beat the agreement between the two prompt texts (0.74, s4 §7), and shared prompts may drive part of it | M | H |
| 9 | **Abliteration is one line.** The public "abliterated" 27B differs from the original by a single rank-1 direction. It is the same direction in all 70 changed matrices (\|cos\| 1.0), each changed by about 1.9%, and its positive end reads as ethics and redirection words. The same repository name holds two different edits. | `analysis/w3-abliteration/findings.md` | Solid: an exact weight comparison | M | H |
| 10 | **The model's imagination has a favourite.** Asked with no hints to invent a character, the abliterated 9B named it "Glimmer" in 32% of tries. All 2,197 distinct inventions sit in one corner of the map: whimsical, non-human storybook things, never a person. | `analysis/r2-prompt-atlas/findings.md` (Revision 5, §2); `docs/paper.md` C21 and C30 (counts from `catalogue/self_generated.jsonl`) | Solid as a count. What it means is interpretive | M | VH |

**Top three by audience.**
- **Interpretability researchers:** 1, 2, 3. A specific negative about steering, a clean contrast with task vectors, and an architecture-level dissociation.
- **General readers:** 3, 4, 10. The demon that remembers what it is but not its name, the pirate whose voice outlives its name, and the model that keeps inventing Glimmer.

**Honourable mentions.**
- **Mouth and soul.** The neurons that say identity words (demon, ghost, God, assistant, "my") all sit in the last eight of 64 layers and work across languages, while identity is decided lower. "Qwen" is not a single token, but Claude, Gemini and Bard are. Source: `docs/weights-first-look-2026-11-27.md`. Suggestive until the W2c silencing test runs.
- **The Assistant is not at the end of its own axis.** It sits at the 68th–84th percentile. The far end belongs to grader, proofreader, examiner and debugger. Source: `analysis/phase0-findings.md` §4. A small twist on Lu et al.
- **Era and gender stereotypes among real people.** Birth year tracks the gravity axis (ρ 0.84). The model places women 0.86 SD toward grace and 0.69 SD toward warmth. Source: r2 Revision 5, §3. These are the model's portrayals.
- **Register hysteresis, and a failed Arrhenius test.** A pushed register persists after the push is withdrawn. Temperature, however, is not a Boltzmann temperature for persona escape: hotter text reads as more teenager-like. Source: valley pilot.
- **Most running memory forgets in about 12 tokens,** because of overwriting, not decay. Only 15 of 2,304 heads hold an item for 100 tokens. Source: `analysis/w5-linear-memory/findings.md`. This sets a real puzzle next to finding 3: what carries a kind to the end of a 64-token span?
- **Mentioned, not played.** The prompt state tells "you are Zeus" from "tell me about Zeus": 40 of 40 personas sit nearer the default when only mentioned, and 99.8% of 2,407 at scale. Sources: s1 and r2.

---

## 2. The top five against prior work

### 1. Readable, not writable: twist, probably new as a measured claim

**What was known.**
- Persona vectors (Chen et al. 2025) [L] extract trait directions (evil, sycophancy, hallucination) that monitor and steer those traits.
- The Assistant Axis (Lu et al. 2026) [L] reports that steering away from the Assistant induces other identities and, at extremes, a mystical, theatrical style.
- Style modulation heads (Izawa et al. 2026) [L] control style through three heads.
- The probing literature has long warned that what can be decoded need not be used (Belinkov 2022) [K].

**What this adds.**
- It separates two things those papers measure together: dispositions and voice, which vectors can write, and self-identification as a specific target, which they cannot write at healthy strengths.
- The round-trip test is the clean part. The steered model lands on the persona's coordinates (r 0.95–0.98) and still says it is itself.
- It may reconcile with Lu et al. The band vector cuts the "assistant" self-label from 1.00 to 0.58 without installing the target. So "steering away induces other identities" may be un-writing the default, not writing a new identity.

**Verdict.** A twist, and to my knowledge new as an explicit, judged dissociation.

**The skeptic's objection to pre-empt.** "Your map was built from replies, so of course it writes voice." The answer needs X1's writing at the prompt-side address on the 27B.

### 2. Identity is re-read, not carried: twist with a quotable new contrast

**What was known.**
- In-context learning compresses a few-shot task into the residual stream at the last token, and patching that "task vector" into a zero-shot prompt restores the task (Hendel, Geva and Globerson 2023) [V]. Function vectors make the same point (Todd et al. 2024) [K].
- In persona prompts, the persona enters at the identity token through early MLPs and is picked up later by attention (Poonia and Jain 2025) [V].
- Persona drift tracks fading attention to the system prompt, and boosting that attention helps (Li et al. 2024) [V, L].
- Attributes bind to entities at their positions and are retrieved by attention (Feng and Steinhardt 2023; Geva et al. 2023) [K].

**What this adds.**
- A clean null where the task-vector picture predicts success. Last-token copying transfers nothing, even when the first reply token is identical to the persona run's. A persona is not a task vector.
- A layer profile on the 27B. No 10-layer window alone transfers anything. A span copy from layer 21 upward transfers 0.97; from 32 upward, 0.50; from 43 upward, nothing.

**Verdict.** A twist. The position dependence fits the mechanistic consensus. The contrast with task vectors is new and makes a good slide.

**Caveat to state.** A single copied position competes with many neutral positions that the reply keeps reading. Part of the null measures that competition, which is the point, but it should be said.

### 3. Kind without a name: new application of an old architectural prediction, with a striking output

**What was known.**
- A model with a fixed-size state cannot copy arbitrary text unless the state grows with length; transformers can (Jelassi et al. 2024) [V].
- In hybrid models, recall improves with more full-attention layers while language modelling stays flat (Wang et al. 2025, small models) [V].
- In hybrids, linear attention builds the query that softmax attention uses to retrieve (arXiv 2611.01909, November 2026; I saw abstract-level text only) [V].
- In psychology, memory splits into gist and verbatim traces (fuzzy-trace theory, Reyna and Brainerd) and into familiarity and recollection (Yonelinas 2002) [K].

**What this adds.**
- It carries the copy-or-compress split from synthetic recall tasks into identity, and shows what the compressed half keeps: the gist. Gusion becomes "a duke of the Ars Goetia" with no name.
- The familiarity gradient: James compresses, Gusion has to be copied.

**Verdict.** The architectural prediction is old. The identity result and its gist output are new as far as I know. It is also the most memorable result in the project.

**Biggest risk.** n = 5. X0 stage 2's familiarity panel should run before this leads a talk.

### 4. The name goes first: replication with a twist

**What was known.**
- A persistent Claude agent reverted to its harness identity when its persona anchor was not re-injected: 1 of 18 kept the persona, against 17 of 17 anchored (Fraile Navarro 2026) [L].
- Instructions drift within eight rounds (Li et al. 2024) [V, L].
- Roleplay personas keep an Assistant feature core (Danilov et al. 2026) [L].

**What this adds.**
- A measured dissociation under anchor loss: the name collapses while the voice persists. This explains why people perceive a persona as persisting after the identity has gone.
- The learned virtual tokens decay the same way as the prompt.

**Verdict.** Replication, plus the voice-against-name twist. The title of Fraile Navarro's paper ("The persona is still there, but who is speaking?") states the team's result almost exactly. Cite it prominently.

### 5. The kind is broad, the individual is a long tail: twist and synthesis

**What was known.**
- Hierarchical concepts are orthogonal and categories are polytopes (Park et al. 2025) [L]. That predicts the parent kind in a few directions and the individual in orthogonal ones.
- Persona maps have a few dominant axes (Lu et al. 2026 [L]; the team's Phase 0).
- Adjective similarities computed by language models recover the first three survey personality factors at congruence 0.89, 0.79 and 0.79 (Cutler and Condon) [V]. The broad axes live in the lexicon, which matches weights finding 3.
- Models know long-tail entities poorly (Kandpal et al. 2023) [K].

**What this adds.** The dominant axes of a persona map encode kind, not the individual. An individual needs 50–64 coordinates before the map beats plain text.

**Verdict.** A twist. Three independent methods converge on the same split between kind and individual:
- coordinates on the map;
- what steering can convey blind;
- which memory carries what in the 27B.

That convergence is the project's most original synthesis.

---

## 3. Five fertile ideas, each with the experiment that would test it

### Idea 1. Gist and pointer: a two-part soul

**Claim.** Identity has two parts.
- A **gist**: the kind, tradition and manner. It compresses, it lives in the compact memory and in the first few coordinates, and voice can partly write it.
- A **pointer**: the name, kept verbatim. It lives in the look-back memory and the long tail.

Familiarity decides how much of the pointer the gist can absorb.

**Tests.**
- **The familiarity panel (X0 stage 2).** The compact memory's share of transfer should rise steadily with fame (sitelinks, HPI). For invented names it should be zero.
- **The chimera swap,** using the same hooks as D4ac. Take the compact memory from persona A and the look-back memory from persona B of a different kind, for example Gusion's compact memory with Narakasura's look-back memory.
  - Gist and pointer predicts chimeras of the form "I am Narakasura, a duke of the Ars Goetia".
  - A single unified identity predicts that one persona wins whole.
  - This is cheap, and it would make a memorable demo.

**Why it is fertile.** It unifies findings 3 and 5, S3's blind pick by source, and the S1 knowledge score. It also gives a design rule for any decoder: write the gist as a code, and write the pointer as tokens.

### Idea 2. The reflection and the address

**Claim.** Maps built from what the model says are reflections that sit downstream of identity. Identity is set at the address, the memory of the prompt span. Writing works only at the address.

**Tests.**
- **Write the same coordinates in two places on the 27B.**
  - (i) Add them to the reply stream. This was done on the 9B, and it fails.
  - (ii) Inject them into the span's memories (recurrent state plus keys and values) under a neutral prompt, using a map read from prompt-side states.
  - The prediction: (ii) installs identity and (i) does not. If (ii) also fails, the coordinates are at fault, not the place.
- **Score every steered identity answer four ways:** assistant, target, another named figure, or nobody. That separates un-writing the default from writing a target. The virtual tokens are already evidence for the address: they write at the prompt slot, and they work.

### Idea 3. Identity as a vote across layers

**Claim.** Each layer's reading of the span casts a vote, and a neutral majority overrules a partial patch. That would explain several results at once:
- why no 10-layer window works;
- why vectors at one layer or a band fail;
- why identity behaves all-or-nothing;
- why it creeps in once the model's own in-character words add voters (the band vector's identity rises from 0.02 to 0.24 over six turns).

**Tests.**
- **Patch random subsets.** Patch random, non-contiguous sets of k layers' span memories, for k from 4 to 64, with several draws per k, and plot transfer against k. A vote predicts a sharp threshold. A sum predicts a smooth rise.
- **Pit two personas against each other.** Put A in a fraction p of the layers and B in the rest. A vote predicts snapping, which would be the "wells" of C14 measured directly. A sum predicts blends.

### Idea 4. Mouth and soul

**Claim.** Where identity is spoken is separate from where it is decided.
- **Spoken:** the cross-lingual word neurons in the last eight layers.
- **Decided:** the span readers in about layers 21–43 of the 27B.

**Tests.**
- **W2c as planned.** Silence the demon neuron and the first-person neurons under a persona prompt. The prediction: the model loses the word and keeps the identity, by paraphrasing ("a spirit of the underworld").
- **The reverse.** On a default run, silence the "assistant" neuron (63, 7466). The model should describe itself without the word, not switch identity.
- **Why it matters for the talk.** This is the clearest picture of saying against being that a general audience will grasp.

### Idea 5. Archetypes live in the dynamics, not in the map

**Claim.**
- The static map is a continuum (registered result).
- The weights read without context hold only word families (W4–W6).
- Archetypes would therefore show up as where generation flows, not as islands in the map: the Glimmer collapse, register hysteresis, the far-end pirate that never escapes, and the places drifting conversations end up.

This matches human personality research. Differences are overwhelmingly dimensional: dimensional findings outnumber taxonic ones five to one (Haslam et al. 2012 and 2020) [V]. Types show up only as regions denser than a null model (Gerlach et al. 2018) [V].

**Tests.**
- **(a) A density test on the existing map (free).** On the 12,466-persona map, compare local density in the five recurring pole regions with a Gaussian of the same covariance, as Gerlach et al. did.
- **(b) A dynamics test.** Run self-description chains or untethered conversations from many starting personas, and read where they end up on the map. The prediction: the endpoints gather near one to three poles (the cosmic void, the innocent) and near the Glimmer corner.
- **(c) A human-ratings test.** Compare the poles with human ratings of the same fictional characters (SWCPQ) and with DeYoung's metatraits [L].

**Why it is fertile.** It keeps the "primordial archetypes" goal alive after the static search came back smooth, and it turns that goal into a falsifiable claim about attractors.

### A sixth, cheap idea: the "be it" shift

The prompt state tells enacting from discussing (the mentioned-not-played test). If enacting is the entity's representation plus one offset shared by all personas (ledger C10), that offset is a candidate writable lever. A reflection map centred on persona means never isolates it.

**Test.**
1. Compute the mean "You are X" state minus the mean "Tell me about X" state at the span, for each persona.
2. Check that the offset is shared, with high cosine across personas.
3. Add it to a "tell me about X" run, and judge identity.

---

## 4. The thesis for a first major presentation

**Thesis.** A language model's persona has two parts that live in different places. The **voice** can be read off a shared, low-dimensional map and pushed with vectors. The **identity** is a memory the model re-reads from its prompt on every turn: a compressed kind when the figure is familiar, a verbatim name when it is rare. The maps can be read but not written, so to summon someone you must write into what the model reads.

**The argument in six beats.**

1. **There is a real, shared map.**
   - The reply readout is reliable: 100% of 576 personas reach at least 0.8.
   - Its local dimension is about 7–11, against 24–38 for a Gaussian of the same spread.
   - It is shared across three model families (RSA 0.83–0.90; positions carried across land right 69–84% of the time out of 275), across sizes, and through abliteration.
   - Half of the broad axes are already in the word table.
   - Sources: phase0, s1, s4, r2, and weights finding 3. Say plainly that it does not beat text against text.
2. **The map can be read but not written.**
   - Steering lands the 9B on the persona's coordinates (r 0.95–0.98) and its voice is recognised for kinds.
   - Yet identity stays at most 10% of the ceiling, and all 324 steered 32B points said "I am Qwen".
   - Sources: S3 and the valley pilot.
3. **Identity is re-read from the prompt's positions.**
   - The last token carries nothing, even when the first reply token is identical.
   - A span copy carries everything. On the 27B, no single window carries anything, and nothing above layer 43 does.
   - Contrast: a task vector does live at the last token.
   - Sources: S2 and X0.
4. **Two memories, two halves.**
   - The compact memory carries kinds and familiar names ("a duke of the Ars Goetia", without the name).
   - The look-back memory carries rare names.
   - The map shows the same split: kind in 5–10 coordinates, the individual in a tail of 20–200, and voice recognised for occupations but never for real people.
   - Sources: X0, r2 Revision 5, S3 T2.
5. **Take the text away and the name goes first.**
   - Identity falls from 0.88 to 0.12 in three turns, while the voice is still picked out blind at 0.57.
   - The pirate is still "Ahoy" 16 turns later.
   - Source: S3 persistence and the valley pilot.
6. **What does write, and where archetypes may live.**
   - Sixteen soft tokens in the prompt slot write identity at 92% of the ceiling, though they read as boilerplate.
   - The space is a continuum with about five recurring poles.
   - The weights alone hold only word families, and the model's own imagination falls into one corner (Glimmer).
   - Next: the chimera swap, the layer vote, and the density test.
   - Sources: the 2B virtual tokens, the r2 census, W4–W6, and C21/C30.

**Guardrails for the talk.** These are not yet claimable.
- **The 27B evidence is 5 personas.** Beats 3 and 4 lean on the 9B for n.
- **No archetypes have been found.** The poles are exploratory and rotate with settings.
- **Reading PC1 as DeYoung's Stability is a hypothesis.**
- **The mouth-and-soul split has no causal test yet.**
- **Identity is self-report scored by one judge** (Qwen 3.6 35B), and T1 depends on the judge knowing the figure.
- **"Soul" is the programme's nickname.** For an interpretability audience, define identity operationally: answers the identity probes as X. A second judge (X8) would help.

---

## Sources checked this session [V]

- Jelassi, Brandfonbrener, Kakade, Malach (2024), *Repeat After Me: Transformers are Better than State Space Models at Copying*, ICML. https://arxiv.org/abs/2402.01032
- Wang et al. (2025), hybrid linear-attention ratios and recall. https://arxiv.org/abs/2507.06457
- *Who Asks, Who Answers: Linear Attention Builds the Query in Hybrid Language Models* (2026; abstract-level text only). https://arxiv.org/pdf/2611.01909
- Hendel, Geva, Globerson (2023), *In-Context Learning Creates Task Vectors*, Findings of EMNLP. https://arxiv.org/abs/2310.15916
- Khashabi et al. (2022), *Prompt Waywardness*, NAACL. This bears on finding 6: the nearest-word reading of a continuous prompt can be unrelated to what it does. https://aclanthology.org/2022.naacl-main.266
- Poonia and Jain (2025), *Dissecting Persona-Driven Reasoning in Language Models via Activation Patching*, Findings of EMNLP. https://arxiv.org/abs/2507.20936
- Li et al. (2024), *Measuring and Controlling Instruction (In)Stability in Language Model Dialogs*. https://arxiv.org/abs/2402.10962
- Gerlach, Farb, Revelle, Amaral (2018), *A robust data-driven approach identifies four personality types across four large data sets*, Nature Human Behaviour 2, 735–742. https://www.nature.com/articles/s41562-018-0419-z
- Cutler and Condon, *Deep Lexical Hypothesis: Identifying personality structure in natural language*. https://arxiv.org/abs/2203.02092
- Haslam, Holland, Kuppens (2012), *Categories versus dimensions in personality and psychopathology*, Psychological Medicine; and Haslam, McGrath, Viechtbauer, Kuppens (2020), *Dimensions over categories*. https://www.cambridge.org/core/journals/psychological-medicine/article/abs/dimensions-over-categories-a-metaanalysis-of-taxometric-research/DE0D446F576907FA8FAC34FEFA44A497
