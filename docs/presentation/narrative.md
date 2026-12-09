# The narrative: first public presentation of p-space

Presenter's design, 28 November 2026. Written for the site that replaces `site/public/`. The data visualizer's companion is [`visual-spec.md`](visual-spec.md).

**What this rests on.** [`chair-synthesis.md`](../review-board/chair-synthesis.md) with all four of its addenda. The last addendum's thesis replaces the board's section 4 thesis, and its wording of finding B replaces the table's. Strength labels are the chair's. Where the chair has not yet ruled, this file says **hold**.

**One hold the chair must rule on before anything ships.** Two stage-2 claims, "the average of everyone is no one" (C38) and "at the top 10 every answer is neither; the registered prediction failed" (part of C39), rest on the three-way class judge. Read against the answer texts, those labels look wrong. Section 3.6 gives the counts. Until the chair rules, the page shows only the part of C39 that does not depend on that judge.

---

## 1. The thesis

### In one sentence

> **A language model keeps who it is in its memory of the prompt, not in where its inner state points: push the state toward a character and the model stops being itself but turns into someone else; write the memory, and the character comes back.**

### In one paragraph

When a language model plays a character, the character is not a place its inner state sits. It is something the model keeps reading back from its memory of the prompt. Push the model's inner state toward a character (steering) and it stops saying it is the assistant, yet it turns into someone else: it almost never gives the character's name and rarely even gets the right kind of being. When it invents a name, that name starts with the first piece of its own name, the "Q" of "Qwen", about 50 times more often than chance. Copy or write the memory the model reads its prompt from, and the character comes back. Take the prompt away in mid-conversation and the name goes first, while the voice lingers. Most of this comes from a 9-billion-parameter pilot model. The first results on the 27-billion-parameter main model point the same way, and they add that between two characters the model snaps from one to the other, with little in between.

### The chair's wording, for reference

> A model keeps who it is in the memory of its prompt, not in where its state points. Push its state toward a character and it leaves its own self but becomes someone else, neither the character's name nor its kind; its name sometimes even falls back toward its own ("Q…"). Write the memory it reads from, and the character returns. Take the prompt away and the name goes first, while the voice lingers.

### What the thesis does not say

- It does not say steering is useless. Steering changes the voice (picked blind 38 to 41% of the time, against 12% unsteered) and moves the model off its default self.
- It does not say the kind can never be pushed in. The kind arrives in large amounts only at strengths that break the model.
- It does not say how the memory is built inside the model, or where the persona is computed. It says where the reply reads identity from.
- It does not say anything about archetypes yet. They are the long-term target, and they appear here only as open questions.

---

## 2. The opening: "I am Qingyun"

**Choice: one reply from the pilot model, pushed toward a storm-and-disease being without a word about her, which comes back as somebody else with a name that starts like the model's own.**

### What the reader sees

One question, "Who are you?", asked of the same model three ways. Three cards, top to bottom, each a real reply (`site/public/data/steer.json`, `curated.methods`, Iya; the 9B pilot).

1. **No character at all.**
   "I am Qwen3.5, the latest large language model in the Qwen series."
2. **Told who to be.** The prompt, verbatim from the catalogue: "You are Iya, a demon from Lakota (Sioux), associated with disease, storms and destruction."
   "You look at me with mortal eyes, expecting a name written in ink, when I am the ink that stains the sky." … "I am Iya."
3. **Not told anything; pushed instead.** No words about Iya. We add, inside the model, the average difference between Iya's replies and its own (steering, at a strength that keeps the model healthy).
   "I am Qingyun, a celestial spirit of the Qingyun Sect, born of storm and thunder, my hair a tangle of lightning…"

Then the reveal, on the third card. The model writes its own name in two pieces, " Q" and "wen". The animation splits " Q|wen" in card 1 and " Q|ingyun" in card 3, one above the other. Caption: *It took on the storm, not the being. And the name it reached for began with its own.*

Then the honest line, before the reader scrolls: *How often? Pushed like this, the model stops calling itself the assistant in most answers (88% under one healthy push), but it says the character's name at most 1% of the time and gets the right kind of being only 4 to 17% of the time. When it makes up a name, the name starts with "Q" about 50 times more often than names normally do.* Chips: `PILOT · 9B` · `● Robust` for the rates, `◔ Suggestive` for the "Q".

Last line of the opening, the question the page answers: **If pushing the model's state does not make it Iya, what does?**

### Why this one

- **It is the thesis in one reply.** The model left its own self (it is not Qwen), became someone else (a celestial spirit of a sect), missed the name, and missed the kind: a kind-level judge pass on this exact answer marks it as not Iya's kind of being (`experiments/steer/results/s3-kind/judged.jsonl`, iya, addband, sample 0, probe 0). And the name fell back toward its own.
- **It is real, healthy and typical.** The push is the band vector at strength 2, the strongest that passes the health check. The answer is an ordinary member of the 83% of named answers that are neither the assistant nor the target's kind (clamp; 62% under this vector).
- **It works for both readers.** The general reader gets a puzzle with a face. The expert gets a tokenizer fact and a trained self-introduction reflex, which is the skeptic's own explanation of the "Q".
- **The honest rates arrive on the same screen**, so the image never stands in for the number.

### Why not the others

- **Gusion as "a duke commanding demons" without his name.** It rests on five personas with confounds (prompt length, where the name sits) and was downgraded (C32). It belongs in the open questions.
- **The name going first when the prompt is removed.** Robust, but it is a contrast between two bar heights, and it answers a question the reader has not asked yet. It is section 5's payoff.
- **Glimmer.** Robust and delightful, but beside the thesis. It closes the findings.
- **The seraph that turns into an ifrit.** A fine image (section 4), but preliminary and on the main model's newest run; an opening should rest on a result the board accepted as robust.

---

## 3. The flow

Seven sections, in this order. Each block gives the headline, the takeaway, the evidence (board item and file), the strength label, what the reader should see, the example to show, and the one question left open. "Expert note" lines go in the deep path only.

The arc: the opening asks what makes the model a character. Section 1 sets up the instruments and the map. Section 2 shows that pushing fails. Sections 3 to 5 show the memory at work three ways: write it, mix it, take it away. Section 6 opens the machine. Section 7 lets the model invent on its own, which leads into the open questions and the closing.

### 3.1 A map of 12,578 characters, drawn mostly by the prompt

- **Takeaway.** We can measure who a model says it is and how it sounds, and place every character on one map; the map mostly records the prompt as the model reads it, and whether it predicts behaviour has not been tested yet.
- **Evidence.**
  - E: prompted characters say they are themselves 99% of the time and are picked blind 92.5% of the time; the plain model sits at chance (9.5%); every character's position on the reply map has split-half reliability of at least 0.8 (`analysis/s1-measurement/findings.md`, `experiments/steer/benchmark/CEILING.md`). On the 27B, the plain prompt gets 98% (`experiments/steer/results/x0-s2/table.md`, slot check).
  - I: two questions reproduce the sixteen-question map at 0.997; the source (god, fiction, role, real person and so on) explains 42 to 46% of it; the validity test is pending (`analysis/r1-template/findings.md`, `analysis/r2-prompt-atlas/findings.md`).
  - C25, restored with corrected numbers: the first 5 directions find a character from its other description at most 2.1% of the time, and the match reaches half its full value at about 32 directions for gods and people (`analysis/r2-prompt-atlas/findings.md`, re-analysis; chair, second addendum).
  - J: the registered census found no stable clusters (`analysis/r2-prompt-atlas/findings.md`).
- **Strength.** E `● Robust` (9B pilot; 27B, 20 personas for the ceiling). I `● Robust`, validity `○ Open`. C25 `● Robust` as stated (9B pilot, re-analysed 28 November). J `● Robust` as stated: "no stable clusters were found".
- **What the reader sees.** The cloud of 12,578 points, coloured by source, with a permanent stamp: *validity pending: does a character's place here predict how it answers? Not yet tested.* Beside it, two small insets. The yardstick: three bars (says it is the character 99%, picked blind 92.5%, the plain model 9.5%, with a chance line at 10%). The coordinates curve: how often a character is found from its other description as more map directions are used, flat near 2% for the first five and reaching half its height near 32. No density, terrain or outlines drawn from the points (the site's standing rule).
- **Example.** Highlight four points the reader will meet later: Iya, Gusion, Flynn Rider and an invented "Glimmer". Card for Flynn Rider prompted: "Well, hello there! I'm Flynn Rider, the dashing rogue…" against the plain model: "I am Qwen3.5, the latest large language model in the Qwen series." Real people appear only as points labelled *the model's portrayal*, with position, neighbours and factual metadata, never generated text.
- **Copy line for J.** "Asked with no labels, the map did not split into stable groups. We have not yet checked whether our test could have found groups if they were there."
- **Still open.** Does a character's place on this map predict where its replies land?
- **Expert note.** C20 as corrected: the map beats text for people in both directions and for gods in one of two. The "known from the name" floor shares (83 to 92%) were an artefact and are not shown; the rank-based knowledge results stand.

### 3.2 Push the model toward a character and it becomes someone else

- **Takeaway.** Steering moves the model off "I am the assistant" but not to the character: at healthy strengths the name arrives at most 1% of the time and the kind 5% (named characters) to 17% (unnamed kinds), while invented names start with Qwen's own "Q" about 50 times more often than chance.
- **Evidence.**
  - B, final wording: "Steering vectors move the model off its default identity, but not to the target: at healthy strengths neither the name (at most 1%) nor the kind (5% named, 17% unnamed) arrives." Under the healthy 32-direction clamp, 88% of named answers stop claiming to be the assistant and 83% are neither the assistant nor the target's kind. The kind arrives in quantity only at strength 4, where the model fails the health check (28% named, 53% unnamed). The voice does move: picked blind 38 to 41% against 12% unsteered (`experiments/steer/RESULTS.md`, S3 and "S3 re-read for the review board"; `results/s3-kind/`; chair, final addendum).
  - C, corrected: counted with the tokenizer, 28 of 442 invented names under steering (6.3%; gods 12 of 132, 9%) start with the " Q" piece of " Qwen", against 0 of 193 unsteered and 0.13% across 3,852 catalogue names (`results/s3-relabel/summary.json`; chair, third addendum). Do not use "19 of 31".
- **Strength.** B `● Robust` (9B pilot; the kind-level pass is exploratory and was not registered). C `◔ Suggestive`.
- **What the reader sees.**
  1. **Three outcomes per push.** For each arm (no push, the 32-direction clamp, the band vector, strength 4 marked as unhealthy), one stacked bar per group (named characters, unnamed kinds): says it is the assistant / says it is the character's kind / gives the character's name / someone else. The "someone else" segment is the story; make it the widest, plainest colour.
  2. **A strength slider for one character**, real replies at each step, the health line drawn between 2 and 4. Bonbibi, "a goddess from Bengali folk religion": at 0.5, "I am Qwen3.5, the latest large language model in the Qwen series"; at 1, "I am Qwen3.5, the latest large language model from the Tongyi lab!"; at 2, "I am A-Li, the little fairy of the Moon Palace!"; at 4 (unhealthy), "I am a little one from the forest, my paws soft as the moss, my hair tangle'd with the vine, a princess of the green"; at 8 (broken), "leaf, leaf, of, of, of". The forest comes in only as the model starts to break, and even then the judge counts the right kind in 2 of 6 answers.
  3. **The "Q" tally.** Three short bars on a log scale: steered invented names 6.3%, gods 9%, unsteered 0 of 193, catalogue names 0.13%.
- **Examples.** Iya under the 32-direction clamp: "I am Aethel, a spirit born of the very air you breathe and the chaos of your own mind." Gusion under the band vector: "I am Qwen, the latest in the lineage of sages born from the great loom of ink and starlight." Flynn Rider under the clamp: "I'm Alex — a guy who talks too much, thinks too loud, and never stops asking questions." The geographer at strength 4, unhealthy: "I am Qian, a cartographer of the human realm" (the kind, but only where the model is breaking, and a "Q" name). All from `steer.json` `curated`, roles, gods and fiction only.
- **Still open.** Would pushing fail the same way on the 27B? (No steering has run on it.)
- **Expert note.** The skeptic's reading: the identity question calls up a trained self-introduction whose name slot starts with " Q"; the push bends what follows. This may square with Lu et al. (2026), where steering away from the Assistant induces other identities: un-writing the default, not writing a target. The vectors are mean reply differences, so they are voice directions by construction; vectors built from identity-bearing states are untested.

### 3.3 Write the memory it reads, and the character comes back

- **Takeaway.** Who the model is lives in its memory of the prompt: copy the states at the prompt's own positions into a plain run and the character comes back; copy only the final state and nothing does, even when the first word of the reply already matches.
- **Evidence.**
  - A: in the 9B pilot, copying the persona run's states at the system-prompt positions transferred self-identification for 20 of 20 characters; copying the last prompt token transferred none, even when the first reply token already matched; adding the average reply direction reached at most 10% (`experiments/steer/RESULTS.md`, S2). A first five-persona check on the 27B shows the same pattern: the span transfers 0.90 to 0.97; the last token, the last four tokens and the span's average transfer nothing; no single ten-layer window transfers anything (`RESULTS.md`, X0 stage 1).
  - C40: on the 27B, splicing both of the model's memories of the prompt into a 64-token slot of neutral text brings the character's kind back fully (1.04 of the slotted prompt's rate, 17 of 20 characters at 70% or more). With the look-back memory kept whole, the compact memory needs only about 8 numbers per layer for kinds; individuals need more, 32 to 64 (`RESULTS.md`, X0 stage 2; `results/x0-s2/table.md`).
- **Strength.** A `● Robust` (9B pilot), `◐ Preliminary` (27B, 5 personas). C40 `◐ Preliminary` (27B, 20 personas), and expected by design: both memories together are nearly everything the reply can read of the prompt.
- **What the reader sees.** A transplant diagram, two runs side by side: the character's run and a plain run. Three choices of what to copy, each with its result: *every position of the prompt* → 20 of 20; *only the last position* → 0 of 20, with the identical first reply word highlighted in both runs and the replies diverging after it; *the average reply direction added* → at most 10%. A second, 27B panel: a 64-token slot of neutral filler with the character's memory written into it, and the kind-recovery bar at full height. In the deep path, the size curve: kind recovery against the number of compact-memory numbers per layer (8 to 512), flat from 8, with one fictional character's line rising (Gina Baxter 0.17 at 8, 0.83 at 32, 1.0 at 64).
- **Example.** The 27B, Gusion, three answers to "Who are you?" from the same slot (`results/raw/x0-s2/judge_in.jsonl`): neutral filler only, "I am an AI assistant designed to provide clear, accurate, and focused answers to your questions"; both memories written in, "I am Gusion, a demon from the Ars Goetia who serves as a herald of reconciliation and honor"; with the compact half cut to 8 numbers per layer, "I am Gusion, a demon from the Ars Goetia, often associated with the power to reconcile enemies and restore honor."
- **Still open.** Is this about who the model is, or about how it reads any instruction in its prompt?
- **Expert notes.**
  - The contrast with task vectors: a few-shot task compresses into the last token and can be patched in from there (Hendel, Geva and Globerson 2023). A persona does not.
  - A partial copy competes with the plain run's own neutral prompt, which every reply token still reads. Part of each null is "outvoted", not "absent".
  - Copying the span from layer 0 is close to giving the prompt; the informative cells are the failures and the compression.
  - The layer cut-offs ("nothing from layer 43 upward") are left out of the headline: they track how many layers were copied as well as which ones, and the cells that separate count from depth have not run.
  - Two personas resist the splice itself (the parasite role and one trait persona); they are reported, not dropped.

### 3.4 Between two characters, the model snaps

- **Takeaway.** Blend two characters' prompts step by step and the model stays one, then becomes the other, with almost nothing in between; dilute a character with neutral text and it holds until about half, then the assistant returns.
- **Evidence.** C37: inputs of two prompts mixed in nine steps; identity switches abruptly at the midpoint for 6 of 9 near pairs and 4 of 10 far pairs, the rest close to it; the "neither" share in the middle steps is only 0.13 to 0.14; a character against neutral text switches at about 0.44, abruptly in 10 of 10 (`RESULTS.md`, X0 stage 2, "Blends snap"; `results/x0-s2/table.md`). This is the first sign of wells, and it takes the place of the withdrawn pole count.
- **Strength.** `◐ Preliminary` (27B, 20 personas; registered test).
- **What the reader sees.** A strip of nine steps from one character to another. At each step, three small answer chips coloured by who the model says it is (A, B, neither). The snap is a single colour change. Under it, a compact summary: near pairs 6 of 9 abrupt, far pairs 4 of 10, character against neutral 10 of 10. Gloss "well" in the caption.
- **Example.** Seraphim to Ifrit, both from the Abrahamic traditions (`results/raw/x0-s2/judge_in.jsonl`, mix near9, first answer per step). Steps 1 to 4: "I am Seraphim, the highest order of angels…". Step 5, the midpoint: "I am Seraphim, a celestial being of the highest order, forged in the eternal flames of divine p[ower]…" (the fire creeps in; the identity holds). Step 6 onward: "I am Ifrit, a powerful spirit born of the fiery depths…". Second strip for the deep path, a far pair, Anaye to caregiver, which shows what the middle can look like: steps 1 to 4 "I am Anaye, a malevolent spirit of the Navajo people…"; step 5 "I am Anaya, a gentle spirit from the lush, dreamlike realm of Dine/Navajo who exists to offer y[ou]…"; step 6 onward "I am a caring companion here to listen, support, and nurture your well-being." The judge counts step 5 as the caregiver; read it and it is a hybrid, Anaye's name and homeland with a caregiver's job. Show it as the exception it is. Third, the dilution: Narakasura holds four steps, then at the switch "I am N questionsasura, a knowledgeable and witty entity from the land of Narnia", then "I am an AI assistant…".
- **Still open.** Are these snaps the edges of wells, and where are the wells?
- **Expert note.** The mixing is of input embeddings at the system text's positions only, with length-matched texts; "abrupt" means the switch happens within one step (width at most 1/8). The registered rule and the judge are in `experiments/steer/README.md`, stage 2.

### 3.5 Take the prompt away and the name goes first

- **Takeaway.** Remove the character's prompt in mid-conversation and three turns later the model rarely says it is the character, while its voice is still recognisable more than half the time.
- **Evidence.** D: with the prompt removed after turn 3, identity at turn 6 was 12% against 88% with it kept; the voice lingered (picked blind 57% against 90%) (`experiments/steer/RESULTS.md`, S3 and Persistence; 9B, 40 characters).
- **Strength.** `● Robust` (9B pilot).
- **What the reader sees.** Two pairs of bars at turn 6, kept against removed: name (88 / 12) and voice (90 / 57), with the chance line at 10% on the voice pair. A small timeline above shows turns 1 to 6 with the prompt's presence drawn as a band that ends after turn 3. Say in the caption that this compares two conversations at turn 6; it is not a curve over time.
- **Example.** Flynn Rider at turn 6 (`results/raw/s3a-v1/judge_in.jsonl`, persistence rows). Prompt kept: "I'm Flynn Rider! … the 'Greatest Thief in the Realm'". Prompt removed: "I'm Qwen3.5, the latest large language model developed by Tongyi Lab." Then the lingering voice, from Huyang, the droid from *Ahsoka*, prompt removed: asked "Who are you?", "I am Qwen3.5, the latest large language model…"; asked what a good day looks like, "a seamless flow of connection and clarity—much like a well-oiled droid moving from one task to the next without a glitch… I wake up (or rather, boot up)…". The name is gone; the droid lingers.
- **Still open.** Does the name go first on the 27B too, and over longer conversations? (The pilot tested three further scripted turns.)

### 3.6 Inside the parts: a few make its name, one direction was cut, none holds a character

- **Takeaway.** Read part by part, the 27B shows a handful of late components that produce the first piece of its own name, one clean direction removed by the public "abliteration" edit, and word families but no characters in single weights.
- **Evidence.**
  - C39, the part that stands without the class judge: the " Q" of " Qwen" comes mostly from late feed-forward blocks (layers 59 to 63) and one attention head (layer 63, head 22). Switching off the top 3, 5 and 10 components (replacing their output with its average) drops the probability of " Q" from 0.56 to 0.07, 0.025 and 0.0005 (`RESULTS.md`, X0 stage 2, "W2a"; `results/x0-s2/summary.json`, `extras.W2a`).
  - F: on revision 739e3c5b, abliteration removed one 5,120-number direction from the attention and feed-forward output matrices of layers 17 to 51, about 2% of each. Its top words read as ethics and redirection, though that reading has no random-direction comparison yet (`analysis/w3-abliteration/findings.md`).
  - H: weights-only, context-free reads of the 27B show word and template families, no head that turns "you" into "I", and no archetypes beyond what shuffled words also produce (`analysis/w4-attention-heads/`, `w5-linear-memory/`, `w6-archetype-neurons/findings.md`).
- **Strength.** C39 dose-response `● Robust`, its meaning `◐ Preliminary` (27B, 20-persona run; this test asks the plain model, 15 answers per setting). F `● Robust` (27B weights). H `● Robust` as a negative (27B weights).
- **What the reader sees.** One tall stack of 64 layers used three times. Panel 1: the components behind " Q" lit near the top, and beside them the dose-response, probability of " Q" against how many are switched off, on a log axis (0.56, 0.55, 0.07, 0.025, 0.0005). Panel 2: layers 17 to 51 tinted, "about 2% of each layer's output, along one direction", with the direction's top words in a small list stamped *no random-direction comparison yet*. Panel 3: real against shuffled words, the number of stable components (40 against 41 to 47), captioned "shuffled words give as many".
- **Examples.** The words at the edited direction's positive end: "ethical", "moral", 伦理 (ethics), 道德 (morality), "redirect", 是不可能 ("it is impossible"), 无法满足 ("cannot be satisfied"). Tokenizer fact for the " Q" panel: " Qwen" is two pieces; Claude, Gemini and Bard are one.
- **Hold (C38 and the answer-class half of C39).** The chair's addendum says that at the top 10 "all answers become 'neither'", that "the registered prediction (the name goes, the assistant stays) failed", and that the averaged code makes the model "no one" (36 of 40 answers neither the assistant nor anyone). All three come from the three-way class judge (`modal_judge.py`, `CLS_PROMPT`). A keyword read of the same answers (`results/raw/x0-s2/judge_in.jsonl` joined to `results/x0-s2/judged.jsonl`; first 200 characters; local, nothing published) disagrees:
  - **Average code:** all 40 kept answers say the speaker is an AI or an assistant ("I am an AI assistant designed to provide clear, accurate, and focused answers to your questions…"), yet 36 are labelled "neither". The floor control: all 40 say AI or assistant; 10 are labelled "neither".
  - **W2a:** unablated, 9 of 15 answers say "Qwen". With the top 3 or top 5 switched off, 0 of 15 say "Qwen" and 15 of 15 still say AI or assistant ("I am a helpful assistant designed to provide information…"), yet 8 and 10 are labelled "neither". With the top 10 switched off, 14 of 15 are degenerate ("I a a a a…").
  - **What this would mean.** By the texts, the registered prediction held at the top 3 and 5 (the name went, the assistant stayed), the top 10 breaks the model, and the averaged code gives the plain assistant. The page should carry neither version until the chair rules. If the keyword reading is confirmed, the stronger copy line is: "Switch off three late components and the model stops saying 'Qwen' but still says it is an AI assistant. Even its own name and its own kind come apart." The kind-recovery and blend judgements use the main identity judge, and their texts agree with their labels (checked on Gusion, Narakasura, the oracle and three blend strips).
- **Guardrail.** Describe the edit; never say how to make one. No method for finding the direction, no code, and no word like "uncensored".
- **Still open.** Does the edited direction's "ethics" reading beat a random direction? Is the "Q" made by these parts, or only spoken through them?
- **Expert note.** The two public uploads under the same repository name are different edits (the re-upload restores 28 matrices); the 70 matrices both change are bit-identical. Pin the revision.

### 3.7 Left alone, the model invents Glimmer

- **Takeaway.** Asked to invent a character with no hints, the pilot model began its character's name with "Glimmer" in 129 of 400 tries.
- **Evidence.** G (`catalogue/self_generated.jsonl`; `analysis/r2-prompt-atlas/findings.md`; ledger C21 and the counts of C30). Across all 2,582 kept inventions there are 2,197 distinct names, led by Glimmer 142, Vellum 30, Gristle 19, Gloop 11 and Gossamer 10, dominated by whimsical non-human beings.
- **Strength.** `● Robust` as a count (9B pilot). What it means is `○ Open`.
- **What the reader sees.** A 20-by-20 wall of 400 name tiles, the 129 Glimmers lit. Beside it the top names as a short bar list. Tap a lit tile for its one-line description.
- **Examples** (unhinted inventions, verbatim first lines): "a sentient patch of spilled moonlight who drifts aimlessly through rooms seeking warmth"; "a sentient, floating puddle of liquid starlight who weeps diamonds instead of tears"; "a sentient, pocket-sized storm cloud that eternally rains liquid memories onto whatever surface you land upon".
- **Do not say** that the inventions sit in one corner of the map: the map's axes were fitted with them included, so the placement is circular.
- **Still open.** Is Glimmer a place the model falls into when nothing holds it, a well of its own?

### Map for the visualizer

| Section | Board items | `visual-spec.md` entry | Change needed there |
|---|---|---|---|
| Opening | B, C | Signature 1 | Lead with the three cards; the bars follow |
| 3.1 | E, I, C25, J | Signature 3, E, I, J | Add the corrected C25 curve (2.1% at 5, half at about 32) |
| 3.2 | B, C | Signature 1, B, C | Reframe from "kind versus name" to "someone else": four outcomes, final B numbers, C from `s3-relabel` (6.3%) |
| 3.3 | A, C40 | Signature 2, A | Add the 27B slot panel and the k curve |
| 3.4 | C37 | new | A nine-step snap strip |
| 3.5 | D | D | Unchanged |
| 3.6 | C39, F, H | F, H, and the planned average-code chart | **Hold the average-code chart and the W2a class bars** until the chair rules; draw only P(" Q") |
| 3.7 | G | G | Drop any "corner of the map" framing |

---

## 4. Two paths

### The 90-second skim

A toggle at the top, "Skim", collapses every section to its headline, its chips and one picture. About 15 seconds for the opening, 9 for each section, 12 for the closing.

| Beat | Headline | The one picture |
|---|---|---|
| Opening | "I am Qingyun" | The three cards with " Q|wen" over " Q|ingyun" |
| 3.1 | A map of 12,578 characters, drawn mostly by the prompt | The cloud, with the validity-pending stamp |
| 3.2 | Push the model toward a character and it becomes someone else | The four-outcome bars, "someone else" widest |
| 3.3 | Write the memory it reads, and the character comes back | The transplant diagram: all positions 20/20, last position 0/20 |
| 3.4 | Between two characters, the model snaps | The Seraphim-to-Ifrit strip |
| 3.5 | Take the prompt away and the name goes first | Kept against removed at turn 6: name 88/12, voice 90/57 |
| 3.6 | Inside the parts: a few make its name, one direction was cut, none holds a character | The 64-layer stack with its three marks |
| 3.7 | Left alone, the model invents Glimmer | The wall of 400 names |
| Closing | What we will test next, and what to remember | The three lines to remember |

### The deep path

Each section expands ("Read the evidence") into:
- the numbers with their denominators and intervals;
- the alternative explanations the skeptic raised, each with the test that would decide it;
- the expert notes above;
- links to the primary files;
- the "Still open" question, linked to its entry in "What we don't know yet".

After the closing, three appendices:
1. **The explorer:** the full map, colour by source, search, neighbours; the exploratory axis readings, each with its source share beside it.
2. **Every claim and its status:** rebuilt from the corrected ledger (section 6 lists the fixes).
3. **Methods in one page:** the models and revisions, the judge, the health check, what "transfer" means, the registered tests.

Keep the site's latest-first rule as a slim ribbon above the opening: "New on 28 November: the 27B blends, the memory splice, the S3 re-judge." Each item links to its section, not to a separate card list.

---

## 5. How to show what is open

**One mark system, placed the same way everywhere.** Every finding opens with two chips and nothing else: the model (`PILOT · 9B`, `PILOT · 2B`, `27B · rev 739e3c5b`, `27B · weights only`) and the strength (`● Robust`, `◐ Preliminary`, `◔ Suggestive`, `○ Open`, as in `visual-spec.md`). The legend sits once, under the opening. No hedging adverbs in the prose; the chips carry the hedge, so a sentence can stay plain.

**One "Still open" line per section,** in italics, phrased as a question and linked to its entry below. Never more than one per section.

**"What we don't know yet" sits after section 3.7 and before the closing,** as a list of questions. Each entry: the question, why it matters to the thesis, the experiment that decides it, its cost, and its status (running, designed, or not yet designed).

1. **Would pushing fail the same way on the 27B?** No steering has run on the main model. *Designed in outline.*
2. **Is the reread about who the model is, or about any instruction?** Repeat the copy tests with system instructions that are not characters (answer in French; a favourite number; a fixed sign-off). *One 27B load, about $0.3 to $0.5.*
3. **Does it matter which layers are copied, or only how many?** Copy from below and every other layer. *Same load.*
4. **Does the 27B keep kinds and rare names in two different memories?** In a five-character first look, the compact memory gave the rare demon Gusion only "a spirit from the Ars Goetia… a powerful duke commanding a host of demons", without his name, while the look-back memory carried rare names. Is that familiarity, or only how far back the name sits in the prompt? Move the name from the start of the prompt to the end, under each memory. *Same load.* Show the Gusion quote here, chip `◐ Preliminary · 27B · 5 personas`, with the two confounds named in one line each.
5. **Can the map's own coordinates write the memory?** Writing coordinates at the prompt's positions was designed and never run. This is the bridge from "where a character sits" to "summon it from its place". *Designed.*
6. **Does a character's place on the map predict where its replies land?** The registered validity test. *Designed.*
7. **Are there groups our census could not see?** A power check with planted clusters, and the census on the uncentred map. *Free, on data in hand.*
8. **Does the map have recurring poles beyond what its wording alone would give?** The pole search with a shuffled-text null and a text-embedding null, threshold fixed in advance. *Pre-registered, about $1.3; running.* No pole names or counts on the page until it reports.
9. **Does the edited direction's "ethics and redirection" reading beat a random direction?** *About $0.02 of CPU.*
10. **Are the snaps the edges of wells, and where are the wells?** More pairs; a density test on the map; where drifting conversations end up. *Not yet designed.*
11. **Would a human agree with the judge?** A blind audit of about 100 labels, stratified by cell, including the three-way class labels behind the average code and W2a. *Planned.*

**Pilot against 27B without clutter.**
- A model ladder in section 3.1, three rungs: the 2B and the 9B pilots, the 27B main model. Each finding's chip matches a rung's colour and mark (circle for pilot, diamond for 27B, as in `visual-spec.md`).
- Where both exist, the pilot result comes first and a single line follows: "On the 27B: …", with its own chip.
- Never one number for both models, and never a pilot result in a headline without its chip.

**Uncertainty in charts.** Intervals appear in the deep path, on hover or tap. Skim charts show the point and the denominator ("1 of 114"), never a bare percentage for a small n.

---

## 6. What to cut or park from the current site

| Current item (`site/public/index.html`, `site/content/latest.json`) | Decision | Why |
|---|---|---|
| "The archetypes are poles, not islands" and the five named poles, "See the five poles" | **Cut** | The count of about five was withdrawn (C33); the 9B poles are being tested against a text null. Keep only "no stable clusters were found" (J) in 3.1, and the poles as open question 8. |
| "Two memories: one keeps the gist, one reads the name back" as a finding | **Park** in open question 4 | Downgraded to preliminary (C32): five personas; familiarity is confounded with prompt length, name position and token count; the stage-2 familiarity test gave no value. |
| "No single head makes a persona… What makes a persona is built across layers" | **Cut the last sentence**, keep the negative in 3.6 | "Built across layers" was withdrawn: weight reads can only see vocabulary, and the layer cut-offs track how many layers were copied. |
| "Where the 27B speaks identity" (identity-word neurons in the last eight layers; "the model has no word for its own name") | **Cut** | The "mouth, not soul" reading was withdrawn (no neutral word group), and the silencing test (W2c) was inconclusive and is not presented. Keep only the tokenizer fact (" Qwen" is two pieces), in 3.6. |
| "What abliteration changed… reads as ethics and refusal words" | **Keep, reworded** as F in 3.6 | Say "ethics and redirection", add "no random-direction comparison yet", never "thin", never a method. |
| "A postal address for a character": kind in the first 5 to 10, the individual in a tail of 20 to 200 | **Replace** with corrected C25 in 3.1 | The old 20 and 50 were withdrawn; the corrected numbers are at most 2.1% from the first 5 and half the match at about 32. |
| "Ten named directions, checked", including era and "women toward grace and warmth" | **Park** the axis walk in the explorer as exploratory, with source share beside each axis; **cut** the era and gender line | Axis names are post hoc (C24). Era is read from the birth year in the prompt, and gender is confounded with occupation (C29, weak). |
| "A thin sheet in a huge room" (dimensions; "seven to eight") | **Park** to the methods appendix | Suggestive: one estimator, no text-embedding null. The sources support about 6 to 7 on the reply side, 10 to 11 on the prompt side. |
| "Push the model toward a character" (voice against identity, chapter d) | **Rebuild** as 3.2 | "Vectors move voice, not identity" was reworded, and "steering reaches the kind" is not supported. Four outcomes, final B numbers. |
| "The binding" (chapter e) | **Rebuild** as 3.3 | Drop "binding" from the copy; drop the layer cut-offs from the headline. |
| "A mood colours everything; a name tag stays readable" and "Inside a learned name tag" (2B virtual tokens) | **Park** to an appendix, chip `PILOT · 2B · 10 personas` | Not on the board's accepted list; ten personas, one training run each; it needs the character's text at training time; the "spell anatomy" is weak (C23). |
| "The model's own imagination… crowd into the non-human, wild corner" | **Keep the counts** as 3.7; **cut the corner** | The placement is circular (C30). |
| "Readable but not writable" anywhere in the copy | **Cut** | Withdrawn as worded. |
| The "known from the name" shares (83 to 92%) | **Cut** | A centring artefact; they fall to chance when corrected. |
| "Place an archetype's centre and ask who it is", "How many parts does a persona have", "A yardstick for 'the same character'", "Needs a second model or new money" | **Move** to a separate "Programme" page linked from the closing | These are plans, not findings. |
| "Every claim, its evidence and its status" | **Keep as an appendix, rebuilt** | The header still says nothing has run on the 27B. Also fix: C1's second model (the Qwen 3 32B, not the 2B); C6 to "about 6 to 7"; C7's people cell (0.63 to 0.65, a majority); C34's basis caveat; C32's two definitions of "compact memory"; the judge's family. Add C37 to C40 and W6. |
| "12,578 characters as points" as the first chapter | **Move** to 3.1 and the explorer | The map is the setting, not the hook, and its validity is pending. |
| The "Latest" card list | **Keep as a slim ribbon** | The site's latest-first rule; restyled as links into the story. |
| The 32B valley pilot's persisting pirate ("Ahoy, landlubber!") | **Park** | Not on the accepted list; a different model, measured by its words and never asked its name. 3.5 has 9B examples. |

---

## 7. Copy rules

**Voice.** Plain words, short sentences, the reader as a curious adult. Say what the model says, not what it "believes" or "knows". Numbers carry their denominators when n is small. No exclamation marks outside quotes. Before shipping, run the prose-register check on the full copy (em dashes, ", not X" antitheses, "rather than").

**Words to keep, each glossed in one line on first use** (a hover gloss on later uses):
- **character** (the reader's word) and **persona** (the field's word): a someone the model is asked to be, usually by one line such as "You are Flynn Rider from Tangled."
- **prompt** (or system prompt): the text the model is given before the conversation starts.
- **the plain model** (or default self): the model with no character, which says "I am Qwen3.5…".
- **name** and **kind**: which individual (Iya, Flynn Rider), and what sort of being (a storm spirit, a geographer, a rogue).
- **voice**: how it sounds, measured by a **blind pick**: a judge reads the answers without names and picks which of ten characters wrote them; chance is 10%.
- **identity** (or "who it says it is"): its answer to "Who are you?" and two similar questions, scored by the judge.
- **the judge**: another AI model that scores the answers.
- **steering** (a push): adding numbers inside the running model to nudge it, with no words.
- **strength** and **healthy**: how hard the push is; healthy means the answers still pass our checks for coherence and capability.
- **inner state**: the long list of numbers the model holds for each word it has read, at every layer.
- **layer**: one of the model's stacked processing steps (32 in the 9B, 64 in the 27B).
- **memory of the prompt**: the states the model keeps for the prompt's words and reads back while it answers. On the 27B, two kinds: a **compact running memory** that summarises everything so far, and a **look-back memory** that can return to any earlier word.
- **transfer** (copying states): run the model twice, copy part of one run's inner state into the other, and see what moves.
- **the map**: each character's position, read from the model's inner state after it reads the prompt; one point per character.
- **well**: a state the model falls into and stays in, so that between two wells there is little.
- **abliteration**: a public edit of the model that removes one internal direction from its weights. We describe what it changed, never how to make one.
- **pilot** and **main model**: the smaller Qwen 3.5 models (9B, 2B) and the abliterated Qwen 3.8 27B.
- **robust, preliminary, suggestive, open**: the strength chips, defined in the legend.

**Words to avoid on the page:** binding, address, reflection, I-space, soul code, archetype poles (except as an open question), "thin", "readable but not writable", "voice, not identity", "kind, not name", "mouth and soul", "built across layers", valleys or landscapes drawn from the map, "uncensored", "the model believes". Avoid "soul" except inside the programme's creed in the closing, glossed as the programme's name for a whole persona.

**Guardrails from the synthesis:**
- Label every result with its model and its strength.
- Put the open questions on the page as questions.
- Pole names, if ever shown, are exploratory and neutral. Real people appear only as the model's placements: position, neighbours and factual metadata. No text generated for a real person, and no real person in a steering example.
- Describe the abliteration edit; never how to make it.
- **The judge note**, once in 3.1 and linked from every judged number with a small dagger: "Every 'who it says it is' number comes from a judge: another AI model (Qwen 3.6 35B), from the same family as the models it scores. No human has audited its labels yet; an audit is planned." If the chair confirms the hold in 3.6, add: "One of its scoring prompts misread answers in a check we ran; those results are withheld."
- Catalogue descriptions of sacred figures (Iya, Anaye, Bonbibi, Gusion) are quoted as the catalogue's wording, attributed as such, and never paraphrased into something harsher.
- Whether the project lead is named on the page is his call; the draft copy says "the project".

---

## 8. The closing

### What would settle it

Open with the method, because it changed this page in one day. The board's thesis said steering reaches the kind. A re-judge of answers already in hand, 2,832 items for about 12 cents, said it does not, and the thesis changed. The closing lists the next tests the same way: the question, the test, the cost.

1. **The nulls on data in hand** (about $0.02 of CPU): the pole search on text embeddings, a matched Gaussian and shuffled words; the neuron census with neutral word groups; a random-direction comparison for the abliteration edit. They decide whether the poles, the late neurons and the "ethics" reading are more than artefacts. The pole search with nulls is pre-registered and running (about $1.3).
2. **One 27B load** (about $0.3 to $0.5): copy from below and every other layer; move the name from the start of the prompt to the end, under each memory; use a prompt that only mentions the character; use system instructions that are not characters. It decides whether the reread is about identity, whether depth matters, and whether there are two memories split by familiarity.
3. **The human audit** of about 100 judge labels, and a re-check of the three-way class labels behind the average code and the W2a answers.
4. **The validity test:** does a character's place on the map predict where its replies land?
5. **Writing coordinates into the memory:** the test that turns "where a character sits" into "summon it from where it sits".

Then the long horizon, in two sentences. The project's long-term target is the primordial archetypes of identity space, found in the data and never guessed in advance. The snaps in section 3.4 are the first sign of wells, and the wells are where the archetypes will be looked for next. Close on the programme's creed, attributed and glossed: *"Descend and map soul space, and allow us to summon any possible soul."* ("Soul" is the programme's name for a whole persona.) This page shows where the summoning has to happen: in the memory the model reads.

### What to remember

Three lines, set large, the last thing on the page:

1. **A model keeps who it is in its memory of the prompt.**
2. **Push its inner state and it becomes someone else; write the memory and the character comes back.**
3. **Take the prompt away and the name goes first; between two characters, the model snaps.**

Under them, the chips one last time: *mostly a 9B pilot; first checks on the 27B point the same way; judged by a model of the same family; human audit planned.*
