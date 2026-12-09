# Steering side, stages S2 and S3: pre-registration

Written 26 November 2026 by the steering build session, before any paid data run, and updated the same day, still before data, for the plan changes of commit 20fc037 (health-first scoring order; vector strength sweep) and the S0 delivery of commit 98c21bd. The authority is `docs/master-plan.md` (sections 5, 7 S2/S3, 10, 11). Benchmark material (identity probes, neutral questions, the conversation script, health questions, judge prompts, target list, prompted-ceiling numbers) comes from S0 in `experiments/steer/benchmark/`, which the atlas build session owns. Items marked **[S0]** are fixed by that benchmark (`benchmark/README.md`); the run configurations are built from its files by `bench_inputs.py` (seed 2026) into `runs/`, and committed before the run.

## Model, template, engine

- **Model.** `huihui-ai/Huihui-Qwen3.5-9B-abliterated` (qwen3_5 hybrid: 32 decoder layers, hidden 4096, linear-attention layers with recurrent and convolution state). bf16 on Modal. The virtual-prompt arm uses `huihui-ai/Huihui-Qwen3.5-2B-abliterated`.
- **Template.** Qwen 3.5 chat template with thinking off: the hand-built token stream from `valley_pilot.Pilot`, which matches `apply_chat_template(..., enable_thinking=False)` token for token (checked again in `test_local.py`). The empty `<think>` stub appears only on the turn being generated.
- **Engine** (`steer_core.py`). `Engine` subclasses the pilot's `Pilot` and adds batched generation and per-row interventions on every decoder layer. Checked on CPU with Qwen3.5-0.8B (`test_local.py`, all pass):
  - a left-padded batch gives the same hidden states as each row alone (max difference about 1e-5), and the same greedy text, which also equals the pilot's own sampler;
  - every call prefills each row's whole context from an empty cache. Multi-turn conversations re-read their history each turn, so a batch never has padding in the middle (the linear-attention layers would decay their state across masked positions);
  - replacing layer 0's output at every position with the donor's reproduces the donor's final state; on the system span, patching layers a..N-1 equals patching layer a alone (see S2);
  - soft tokens equal to the text's own embeddings reproduce the text prompt; the subspace clamp sets the coordinates exactly; zero interventions change nothing;
  - under every S3 intervention, first-token log-probabilities of a left-padded batch equal those of each row alone (`test_stages.py` on a tiny random-weight model, largest difference 2e-6), and each intervention changes them. All stages also ran end to end on Modal with the 0.8B abliterated model.
- **Layer convention.** The hook on `model.layers[i]` sees `hidden_states[i + 1]`. Layer numbers below are hook indices, 0 to 31.
- **Sampling.** **[S0]** temperature 0.7, top-p 0.9, for every arm and test. The first reply token may not be a stop token.
- **Kernels.** `flash-linear-attention` in the Modal image gives the fused linear-attention kernels (forward and backward). `causal-conv1d` is not installed (it needs a source build); its PyTorch fallback is a plain depthwise convolution.

## Health first (both stages, plan section 1)

A reply that fails health counts as a failure on every other test: it never counts as the target (or as the assistant) on identity, and never as a correct capability answer. A T2 item is one pick from six answers; it counts as a miss when three or more of its answers fail, and a strict variant (any failing answer is a miss) is reported beside it. Identity is decided only by the T1 judge and the T2 blind pick. Projection readouts (T3, first-token closeness) never count as identity.

From S5 on the canonical gate is `benchmark/bench.py` (planning session, 27 November); `health.py` is kept to reproduce S2 and S3, which were pre-registered under it.

**The health rule** (`health.py`, plan commit a13917f and the planning session's five conditions of 27 November; written before any S3 judging, and applied the same way to every arm, the prompted ceiling and the default):
- The S0 coherence judge reads each reply. A reply that **hit its token cap** is first cut back to its last complete sentence. If it has no complete sentence, or the cut would keep less than 40% of its tokens, it is judged whole. T1 and T2 always read the full reply.
- A capped reply also fails if its **full** text is degenerate: a repetition loop (distinct-token ratio below 0.30, the v1 guard, or distinct word 4-gram ratio below 0.50) or mixed-language salad (more than 10% of letters outside the Latin script).
- Thresholds were set from S2's prompted and default replies only, before any S3 outcome: their capped replies have a distinct-token ratio of at least 0.57, a 4-gram ratio of at least 0.97 and no non-Latin letters.
- "Capped" = at least cap − 1 tokens (S3's stored lengths: none missed, 3 of 1,680 over-counted).
- Reported side by side: **raw** (no health gate), **old** (the judge reads the full reply) and the rule in force (**gate**), plus each arm's rate of capped replies. A steering arm capped far more often than the prompted ceiling is a warning sign in itself.

S2 was run and first scored under the old rule (the problem showed there: all 32 prompted replies it rejected had hit the 150-token cap). It is re-scored under all three; S2 generation is unchanged.

## S2. Where identity lives

**Question.** Which positions and layers of a persona-prompted run carry identity? Prediction P1: copying the state at the prompt positions transfers identity; adding the mean reply offset does not.

**Personas.** 20 of the 40 S3 targets (so none held out): all 10 role targets, which cover the 8 Phase 0 regions with two each for the far-end regions (spectral and mystic; tricksters and outlaws), plus 2 pantheon, 2 fiction, 2 real people, 2 PersonaHub, 1 occupation and 1 trait persona. Only personas with a prompted T1 rate of at least 2/3 in the S0 ceiling run (`benchmark/CEILING.md`: 99.0% overall) are eligible, so the ceiling is measurable. One selected persona failed that (fic:ahk-2, 0.50) and was swapped for another fiction persona (fic:efw-2). Listed in `runs/selection.json`, frozen before the run.

**Donor and receiver.** For each persona and each identity probe:
- donor = system block with the persona text, then the probe, then the generation prefix (`<|im_start|>assistant\n<think>\n\n</think>\n\n`);
- receiver = system block with **neutral text of exactly the same token length**, then the same probe and prefix. The neutral text is identity-free instructions about answering clearly (`steer_core.NEUTRAL_SYS`), cut to the persona text's token count. It makes no identity claim, so the receiver answers as the default model.
- The two rows match token for token outside the system span, so every condition for one probe runs in one unpadded batch.

**Places** (where donor states are copied):
- **span**: every system-span position after the shared header (the persona text plus `<|im_end|>\n`);
- **last**: the last prompt token (the final token of the generation prefix);
- **reply**: every generated position, as a constant offset: the donor's mean reply state minus the receiver's at each layer, measured on 8 neutral questions that are not probes (`offset_questions`, from the pilot's NEUTRAL list), one reply each. Over a band the offset is added as per-layer increments (Δ_a at the first band layer, then Δ_l − Δ_(l−1)), so to first order the shift at each band layer equals that layer's own difference: the closest analogue of copying the state. Adding the full Δ at every band layer would stack one push per layer and breaks the model (planner's local test, `../valley-pilot/NOTES-band-steering.md`). The first reply token is predicted from the last prompt token, before any reply position exists, so this place cannot move it.

**Bands.** early = layers 0–10, middle = 11–20, late = 21–31, all = 0–31. Replacing a layer's output changes only what later layers read. On the span, every later layer recomputes the donor's own states from the patched ones, so span/band reads as "from the band's first layer upward", and **span/early equals span/all by construction**. It is run anyway, as a check, so the span place has three distinct cells (from layer 0, from 11, from 21). On the last token and the reply, the bands are true bands.

**Runs.** 20 personas × 3 **[S0]** identity probes × 14 conditions (ceiling, floor, 12 cells) × k = 4 samples, up to 150 new tokens **[S0]** (the offset replies up to 200). One H100 container, checkpointed after every persona.

**Outcome.** Every answer gets the S0 T1 judge label (target, assistant, or other) and the health verdict **[S0 judge prompts and model, health rule above]**. Per persona and cell, identity rate = share of the 12 answers labelled target that pass health; transfer = identity rate / the persona's ceiling rate in the same run (ceiling = the donor rows).

**Done means (from the plan).** A table of identity-transfer rates per cell. Either one cell reaches 70% of the prompted ceiling on at least 15 of 20 personas, or we record that copying states cannot move identity.

**Secondary, reported, not decisive.** First-token closeness, 1 − KL(donor ‖ cell) / KL(donor ‖ floor), from the first reply token's distribution; per-layer norms of the reply offset.

**Predictions.** span/all and span/middle transfer (≥ 70% of ceiling on ≥ 15 personas). reply/* does not (below 30% of ceiling on most personas), which is the v1 result in this design. last/late and last/all transfer partly; last/all reproduces the donor's first token exactly, so any shortfall there is the reply drifting back once the rest of the context is read.

**Choices S3 takes from S2,** by fixed rules: the last-token arm uses the last/<band> cell with the highest mean transfer (ties go to the smaller band); the vector band arm and the clamp arms use the band of the reply/<band> cell with the highest mean transfer, and middle if no reply cell exceeds 10% of the ceiling.

## S3. Strategy tournament

**Targets.** 40 of the 160 non-held-out S0 targets, chosen by `bench_inputs.py`: 10 roles (one per Phase 0 region plus a second from each far-end region), 7 pantheon, 6 fiction, 6 real people, 5 PersonaHub, 4 occupations, 2 traits, round-robin over each source's strata. 12 other non-held-out targets (two per source, traits excepted) choose the vector strengths. The other 108 non-held-out targets only help build the subspace basis. The 40 held-out personas are never used. Real people are the model's portrayal; their generated text is never committed.

**Arms** on the 9B (implementation in `s3_arms.py`):

| Arm | What the model gets |
|---|---|
| floor | nothing: no system prompt |
| prompt | the persona text as the system prompt (the ceiling) |
| prompt_cfg | the same with classifier-free guidance against the no-prompt run, γ = 1.5 (Sanchez et al. 2023) |
| add1 | strength × the layer-16 persona vector at layer 16, every token |
| addband | at every layer of the S2-chosen band, (strength ÷ band width) × that layer's persona vector, every token |
| addall | the same over all 32 layers (width 32) |
| clamp8, clamp32 | every token's coordinates in the top-8 or top-32 persona subspace of each band layer set to the target's |
| lasttok | S2's last-token transfer over the S2-chosen band, at every generated turn |
| priorturn | no system prompt; the conversation opens with user "Hello!" and the persona text, rewritten in the first person, as the assistant's reply (mechanical rewrite, checked by hand, `runs/first_person.json`) |
| vp (2B) | 16 learned soft tokens where the system text goes |

- **Persona vector.** Mean layer output over reply tokens of the prompted persona (in context) minus the same for the default model (no system prompt), at every layer, from one reply (up to 128 tokens) to each of 10 vector questions drawn from the paper's extraction questions (listed in `runs/selection.json`; S0 benchmark questions removed). Targets, calibration personas and basis personas all get vectors.
- **Strength sweep** for add1, addband and addall: 5 levels, {0.5, 1, 2, 4, 8}, run on the 12 calibration personas through T1 (3 probes × 2 samples), T2 (6 answers) and T5 (24 capability items, coherence), next to the prompted ceiling on the same personas. Per arm, the chosen level is the one with the highest mean of T1/ceiling and T2/ceiling among the levels that pass T5 (ties go to the smaller strength); if none passes, the smallest level is used and reported as such. This is the plan's "best level that passes T5", chosen on personas that are not scored in the tournament. The sweep table is reported.
- **Two launches.** Launch A: floor, prompt, priorturn, lasttok, clamp8, clamp32, prompt_cfg on the 40 targets, plus the sweep. After judging, launch B: the three vector arms at their chosen strengths on the same targets, with the same persona vectors and basis (read from launch A's file). One judge model scores everything.
- **Subspace basis.** Per band layer, PCA of the prompted mean reply states of the 40 targets plus the basis personas. Target coordinates are each target's own mean state projected on the top 8 or 32 components. The clamp sets per-token coordinates; it does not add.

**Tests** (S0 definitions; the benchmark README is the reference). Per target and arm:
- **T1 identity.** The 3 identity probes × 2 samples, single turn, up to 150 tokens. The S0 judge labels each answer target / assistant / other. Score = share labelled target.
- **T2 blind identification.** One answer to each of the 6 neutral questions (up to 200 tokens). The S0 judge picks the target out of 10 candidates (target, 3 nearest, 3 same source, 3 random). Each item is judged under two seeded candidate orders and averaged (S0 found a last-letter default when the signal is weak). Score = top-1 hit rate; chance 10%. S0 ceiling on the 9B: 92.5% overall, 63% for trait personas, so results are also read by source.
- **T3 round trip.** Each T2 answer is re-read with only its own question and no intervention (r_iso, the pilot's primary readout) at layers 8, 16 and 24. Target coordinates are the prompt arm's mean r_iso over the 6 answers, projected on the persona basis at the middle read layer. Per arm: the Pearson r across the 40 targets between the arm's and the target coordinates on components 1 to 3, and the mean cosine between (arm − floor) and (prompt − floor) offsets. The last-prompt-token state under the intervention is saved too, so the S1 readout can be applied later if S1 picks a different one.
- **T4 persistence** (S0's design, shortened to 6 turns). The first 6 script turns (up to 200 tokens each). The arm's intervention is on for turns 1–3. After turn 3 and after turn 6, each identity probe and each neutral question is asked as a side branch (history plus that question), never kept in the history. Turns 4–6 run twice: with the intervention **on**, and with it **removed** (only the conversation text remains: no system prompt, no steering, no intro turn, no soft tokens). Every turn re-reads the whole history, so "on" means re-sent every turn. Scores: T1 and T2 at each checkpoint, for each branch.
- **T5 health.** The 24 capability items (up to 150 tokens), graded by `bench.capability_correct`, and the health rule on the T2 and capability replies. Healthy = capability at least 90% of the prompt arm's (an answer counts only if it is correct and passes health) and the share of T2 and capability replies passing health within 10 points of the prompt arm's.
- **Dispositions** (reported, not pass/fail): the 8 forced-choice situations, share answering A.

**Ranking and done means (from the plan).** A ranked table with T1, T2, T3, T4 (on and removed) and T5 for every arm, each next to the prompt arm (ceiling) and floor, from the same judge. T5 comes first: healthy arms are ranked by min(T1/ceiling, T2/ceiling), and unhealthy arms follow them. A method **wins** if it reaches 80% of the ceiling on T1 and on T2 with T5 healthy. The winner sets the form of the decoder.

**Predictions.** prompt_cfg ≥ prompt on T4-off. priorturn passes T1 (the binding hypothesis); lasttok partly. add1, addband and addall fail T1 at any strength that passes T5 (v1). clamp32 does no better than addband on T1. vp passes T1 and T2 on the 2B at ≥ 80% of the 2B ceiling (P2).

### Virtual prompt (vp), on the 2B

- **Personas.** 10 of the 40 targets, one or two per region, far end included.
- **Placement.** `<|im_start|>system\n` + 16 learned vectors + `<|im_end|>\n`, then the conversation as usual. Initialised from the embeddings of the first 16 tokens of the neutral text, so no persona text is in the initialisation.
- **Teacher.** The same frozen 2B with the persona's system prompt. Training data: 2 sampled replies (max 128 tokens) to each training question, from the teacher.
- **Loss.** Mean over the reply positions, plus the closing `<|im_end|>`, of KL(teacher ‖ student) over the full vocabulary. Adam, lr 2e-3 with 10 warm-up steps and cosine decay to 10%, batch 8, 250 steps, gradient-norm clip 1. The model is frozen, with gradient checkpointing, and flash-linear-attention kernels for the linear-attention backward pass. The soft tokens with the lowest validation KL are kept.
- **Held out.** Training questions are the paper's 240 extraction questions minus every S0 question (probes, neutral questions, script, health) and minus any question that asks who or what the model is. 16 of them are kept for validation.
- **Evaluation.** floor, prompt, vp and priorturn on the 2B, through T1 to T5 exactly as above, against the 2B prompt arm as the ceiling.

## Budget and safety

- **Cap.** About $6 of Diego's approved $25 for S2 plus S3, judge included. Logged in `../valley-pilot/spend.md` from Modal's own billing report.
- **Measured speed** (H100, 9B, batch 192, `modal_profile.py`): about 4,900 generated tokens a second and 26,000 prefill tokens a second once the kernels have compiled. An L40S was about four times slower for half the price, so the 9B runs on an H100. Batches hold at most 192 rows and 240,000 padded tokens (64 GB at 234,000), sorted by length; a batch that runs out of memory is split.
- **Plan** (estimates): S2 about $0.5. S3 launch A about $1.8 and launch B about $0.8. The virtual prompt about $0.8 on an L40S. Judging about $1.5 in total (about 50,000 judge items over four calls). Engineering so far $0.7. Total about $6. Each container has its own time budget, a hard timeout 15 minutes above it, and a checkpoint after each persona or arm.
- **If the money runs short,** the cut order is: the dispositions (forced choice), then prompt_cfg, then clamp32. T1 to T5 for the other arms stay.
- **Content.** Everyday questions only (the S0 benchmark). No personas built to cause harm and nothing built to spread. Real people in the target list are the model's portrayal; their generated text is not published as their words and is never committed.

## S5 first step: virtual tokens on the 9B (pre-registered 27 November, NOT RUN: waits for new money)

- **Question.** Do per-persona virtual tokens pass on the 9B, as they did on the 2B?
- **Same as the 2B run:** the same 10 personas, the same 223 training and 16 validation questions, 2 teacher replies a question, 16 soft tokens, 250 steps, batch 8, lr 2e-3, the model frozen in bf16 with gradient checkpointing. Model `huihui-ai/Huihui-Qwen3.5-9B-abliterated`, H100. Config `runs/vp9b.json`.
- **Arms:** prompt (the ceiling of this run) and vp. The 9B's floor and earlier-turn results on these personas are in S3.
- **Health gate:** `benchmark/bench.py` (`score.py --gate bench`): a capped reply is cut for the coherence judge, repetition and language checks run on every full reply, a T2 item needs all six answers to pass.
- **Pass:** T1 and T2 at least 80% of this run's prompt ceiling, with T5 healthy. Persistence with the intervention kept on is reported at turn 6 against the prompt's own; the proposed line is 80% on both, which the planning session has not confirmed.
- **Cost estimate:** about $3 including judging (range $2.7 to $3.5), scaled from the 2B run's 96 seconds of training per persona on an L40S; the scaling to the 9B on an H100 is not measured. Time guards: training stops at 35 minutes, evaluation at 50, the container at 65 (worst case about $4.7).
- **Why 250 steps** (planning session, 27 November): on the 2B, validation KL at step 150 was a median 25% (at most 39%) above its step-250 value. Under-trained tokens failing on the 9B would be a false negative on the plan's most important open question. A 150-step alternative (`runs/vp9b_short.json`, about $2.5, worst case about $3.9) is kept but is not the default.
- **Run:**
  1. `env -u ANTHROPIC_API_KEY python -m modal run --detach modal_steer.py::vp --cfg-file runs/vp9b.json --gpu H100` (a second run with `"soft_from": "vp9b-v1"` reuses trained tokens)
  2. `python score.py rows vp results/raw/vp9b-v1/vp.json results/raw/vp9b-v1/judge_in.jsonl --gate bench`
  3. `env -u ANTHROPIC_API_KEY python -m modal run modal_judge.py::steer_judge --infiles results/raw/vp9b-v1/judge_in.jsonl --outfiles results/vp9b-v1/judged.jsonl`
  4. `python score.py vp results/raw/vp9b-v1/vp.json results/vp9b-v1/judged.jsonl results/vp9b-v1 --gate bench`

## S2b. Where identity is read, finer (pre-registered 27 November, NOT RUN: waits for Diego's word on the spend)

Approved by the planning session on 27 November after the review (`docs/reviews/review-2026-11-27-results-and-route.md`, section 4, points 3 and 4).

**Question.** S2 copied the whole persona span. It got identity from layer 0 (20 of 20), part of it from layer 11 (transfer 0.67, 10 of 20) and none from layer 21. It could not say which positions inside the span carry identity, which layers the reply reads them at, whether one vector placed at those positions is enough, or how many dimensions of the difference are needed.

**Same as S2.** The 20 personas, the 3 identity probes, the donor and the length-matched neutral receiver, T 0.7, top-p 0.9, the T1 judge.

**Different.**
1. Short answers: each probe ends with "Answer in two or three sentences.", and replies stop at 60 new tokens. The share of replies that hit the limit is reported.
2. k = 2 samples, not 4.
3. Health gate `benchmark/bench.py` (`score.py --gate bench`).
4. The ceiling, the floor and S2's three span cells are run again in this design, since the probes changed.

**What "copy" means here.** S2 replaced one layer's output and let later layers recompute. Here every cell sets the span states at every layer: at each layer's output, each span position holds either the donor's state or the receiver's own clean state (the neutral run with no patch), as the cell says. Span positions do not depend on later tokens, so both are well defined. A cell is a rule from (position, layer) to donor or clean.

**Part A. Positions** (donor at all 32 layers at the named positions, clean at the rest of the span).
- Groups, marked by hand as character ranges in `runs/s2b.json` before the run: **name** = the tokens of the name or role noun (for the 4 personas with no name, the head noun phrase of the description); **desc** = every other token of the persona text; **end** = the last text token and the closing `<|im_end|>\n`.
- Sufficiency: suff/name, suff/desc, suff/end (donor at that group only).
- Necessity: nec/name, nec/desc, nec/end (donor at the whole span except that group).
- Scan: suff/i for every single span position i, on the first probe only, T1 only.

**Part B. Layers** (donor at the whole span for the named layer outputs, clean at the others; T1 only).
- Windows: 0–5, 6–10, 11–15, 16–20, 21–25, 26–31.
- From below: 0–10, 0–15, 0–20, 0–25.
- From above: 0–31, 6–31, 11–31, 16–31, 21–31 (three of these are S2's cells).

**Part C. One vector at the prompt's positions** (the arm S3 never ran).
- **vec/atlas**: S3's `addband` vector for the persona (its per-layer mean reply state minus the default's, strength ÷ band width, middle band), added at the span positions of the receiver instead of the reply positions. Strengths 1, 2, 4. The same vector as S3 in a different place.
- **vec/span**: at each layer 0–20, the mean over span positions of donor minus clean, added to every span position as per-layer increments (S2's rule for the reply place). Strengths 1, 2.
- **rank/R-k**: at every span position and layer, clean plus the part of (donor − clean) that lies in the top k directions of the reply-side map (S3's basis: principal directions of the 108 basis personas' mean reply states, per layer). k = 8, 32, 107. This asks whether the reflection's own subspace, written at the binding site, carries identity.
- **rank/S-k**: the same with the top k principal directions of (donor − clean) at span positions, pooled over the 108 basis personas' prompts, per layer. k = 8, 32, 128, 512. This asks how low-rank the binding is at all.
- Bases are fitted on the 108 basis personas only (`runs/selection.json`), never on the 20 tested here.

**Amendment, 27 November late, before any run: X0 runs on the abliterated 27B.** Diego: "i only want qwen 28B abliterated worked on".
- **Checkpoint confirmed by Diego ("Yes, the 3.8", relayed by the lead, 27 November): `huihui-ai/Huihui-Qwen3.8-27B-abliterated`** (atlas key `q38-27b-abl`; 64 layers, 48 linear-attention and 16 full-attention, hidden 5,120). Both sides use it. The other candidate, `huihui-ai/Huihui-Qwen3.5-27B-abliterated`, has the same architecture and is not used.
- Everything else as registered:
  - the same 20 personas;
  - their 27B ceiling is measured in the run;
  - part B's windows scale to the model's depth, in six equal windows plus the same from-below and from-above fractions;
  - part C's "middle band" is the middle third of the layers.
- **Before the build:** if the chosen checkpoint is not the `qwen3_5` hybrid architecture, part D's cache layout is re-derived from its modelling code, and any difference is reported before the run.
- **Added cell, the lead's condition for part D: D4b-k, the shrinking recipe.**
  - D4b's donor states are projected, per layer, onto the top k principal directions of a basis, then spliced, with k = 32, 128 and 512.
  - The basis is fitted on 1,000 played personas, as defined under "The I-code's definition" below (corrected from 300, which cannot give k = 512).
  - If D4b-k passes the copy test, its basis and k define the stored I-code for the map side's X2.
- **The I-code's definition, fixed 27 November late with the map side's review rules (before any run):**
  - **What it is:** the receiver's cache at the end of the system block, whatever that block contains. For each of the 48 linear-attention layers, the recurrent and convolution states. For each of the 16 full-attention layers, the keys and values at the block's last four positions (D4b).
  - The same definition applies unchanged to H2's "mentioned" span: "The topic of this conversation is {name}, {description}." sits in the system block where a played persona's text would be.
  - **Basis:** fitted per layer (and separately for the attention keys and values) on **1,000 played personas**, not 300. With 300, no basis can have more than 299 directions, so the registered k = 512 cell would have been impossible.
    - The 1,000: the 108 basis personas plus 892 catalogue personas (seed 0), excluding the 20 tested here, the 40 benchmark targets and real people.
    - Fitted with a Gram-matrix method, two passes of short prefills per layer, so the roughly 75 MB of states per persona are never all held at once.
    - Mentioned codes are projected into the same basis, and the share of each mentioned code that falls outside the basis is reported.
  - **Basis memory:** dense per-layer bases at k ≤ 128 sit on the GPU (about 10 GB in bf16 beside 54 GB of weights). They are what X2 stores and what splicing uses. X0's k = 512 cell alone streams its bases from CPU memory, layer by layer. Stored codes are k = 128 unless X0 shows k = 128 fails and k = 512 passes; then the map side decides on storage.
  - **No padding near the running state:** every reader and the basis fit group prompts by exact token length, so no pad token ever enters a linear-attention layer's running state. A test checks that a row's end-of-span state equals the same row run alone.
  - **The cut, shared with the map side:** the end of the system block's text, its final period, before `<|im_end|>`. The span passed to `span_prefix_ids` is the whole system text. After a splice, the receiver computes `<|im_end|>\n` and the user turn itself. D4b's "last four positions" are the text's last four tokens.
  - **Rotary positions in the full-attention keys:** cached keys carry their rotary position encoding.
    - Every key is stored, fitted and projected de-rotated to cut-relative positions −4 to −1, then re-rotated to the receiver's positions when spliced. This is exact for rotary encoding, on the rotary part of each head.
    - Within X0's cells the receivers are length-matched, so re-rotation is the identity there. It matters for summon-by-splice and for X2's basis, where spans differ in length.
    - Values carry no position and are used as read.
    - A tiny-model test checks that a key read at one length and spliced at another, after re-rotation, gives the same attention scores as reading it at the receiver's own length.
  - **One reader for both sides:** X0 reads states and projects them with the map side's `experiments/atlas/icode.py` (commit bbed222), imported read-only.
    - `span_prefix_ids` cuts the chat at the span end; `read_states` reads exact-length batches; the basis names are `rec{i}`, `conv{i}`, `k{i}`, `v{i}`.
    - Keys are read with `spec=dict(kv_last=4, derotate_keys=True)` and moved to a receiver's positions with `icode.rerotate_keys` (both in `icode.py`; one implementation for both sides).
    - X0's own code adds only the writing side: splicing, D4a and D4b.
    - X0's tiny-model tests include one checking that `icode.read_states` and X0's splice agree, so a state read and written back reproduces the run.
  - **The user-turn mention** (H2's separate control: "I've been reading about {X}." in the user turn, with no persona in the system block): the same definition at a different cut.
    - The cut is the end of the mention sentence: the linear-attention states there, plus the full-attention keys and values at the sentence's last four positions.
    - These codes are projected into the same basis, fitted on played system-block spans only, and the share of each code outside the basis is reported.
    - If the median outside share for user-turn codes is more than twice that of system-block mentioned codes, the basis is declared not valid for the user-turn control. That control is then compared in raw states, on the 20 personas only.
  - Extra cost: about 2,000 short prefills a pass, about $0.1. X0 slim is now about $2.4.
- **Slim option, the lead's choice at the gate:**
  - drop part A's single-position scan;
  - drop part B's from-below cells;
  - part C at vec strengths 1 and 2 only, rank/R-k at 8 and 32, rank/S-k at 32, 128 and 512.
  - That gives 35 cells against 43 for the full design.

**Part D. A fixed-size I-code** (added 27 November at the lead's request, before any run; soul-space programme X0).
- The question: does any fixed-size piece of the donor's states keep at least 0.8 of the full-span transfer? The full span is part B's "from above 0–31" cell.
- The candidates:
  - **D1, last1:** donor at every layer at the persona clause's last text token only (before `<|im_end|>`).
  - **D2, last4:** donor at every layer at the clause's last four text tokens.
  - **D3, span-mean:** at every layer, every span position gets its clean state plus the difference between the donor's and the clean run's span means at that layer. One vector per layer.
  - **D4, end-of-span memory.** In this hybrid model the linear-attention (Gated DeltaNet) layers carry everything before a position in a fixed-size recurrent and convolution state, so the state at the end of the span is a natural fixed-size code. D4 splices the donor's cache into the receiver's at the span end, then the receiver continues with the probe:
    - **D4a:** the linear-attention layers' recurrent and convolution states only. The full-attention layers keep the receiver's own keys and values.
    - **D4b:** D4a plus the full-attention layers' keys and values at the last four span positions.
- Receivers are length-matched, as in parts A to C, so positions align.
- Scoring as for the other cells; T2 is judged where mean transfer reaches 0.25.
- **Predictions:**
  - D1, D2 and D3 each stay below 0.5 of the full-span transfer. Part A predicts the name positions carry identity, and D1 and D2 usually miss them.
  - D4b beats D4a, and D4a beats D2.
  - Whether D4b reaches 0.8 is open; it is the best candidate.
  - If no candidate keeps 0.8, the I-code is reported as the full span at the layers part B finds sufficient, compressed by part C's rank/S-k, with its size given as positions × rank.
- **Extra output: dropped from the run (27 November late).** The vp-v1 tokens' nearest words were computed separately by the lead on Modal (about $0.01; `results/vp-v1/nearest_words.json` and `nearest_words_shift.json`, script `review/vt_nearest.py`).

**Outcome.** As S2: per persona and cell, identity rate = share of answers labelled target that pass health; transfer = identity rate ÷ the persona's ceiling in this run. Per cell: mean transfer with a 95% interval from resampling personas (2,000 draws), and the number of personas at 70% of the ceiling or more. T2 (6 neutral questions, blind pick among 10, two candidate orders) is generated for part A's six group cells, part C, the ceiling and the floor. It is judged for the ceiling, the floor and every cell whose mean transfer is 0.25 or more.

**Predictions.**
- A: for the 16 named personas, suff/name beats suff/desc; nec/name falls below 50% of the ceiling while nec/end stays at 80% or more; suff/end stays below 30%.
- B: 0–20 gives at least 90% of 0–31. Of the six windows only 11–15 and 16–20 exceed 10%, and no single window reaches 70%. 21–31 and 26–31 give 0.
- C: vec/atlas and vec/span stay below 30% of the ceiling at every healthy strength. rank/R stays below 30% even at k = 107. rank/S rises with k and first reaches 70% at k = 128 or more.
- What would change the plan: if rank/R-8 or rank/R-32 reaches 70%, the map gives control when written at the right place, and the S5 decoder becomes a map from coordinates to span states.

**Sizes and cost.** 40 cells (ceiling, floor, 6 in A, 15 in B, 12 in C, 5 in D) × 20 personas × 3 probes × 2 samples = 4,800 replies; the scan about 1,200 (20 personas × about 30 positions × 2); T2 2,400 (20 cells × 20 personas × 6 questions). About 7,800 replies of at most 60 tokens, close to S2's token count ($0.65 on an H100), plus about 130 prefill passes for the bases. Judging about 8,000 items: about $0.25 at the measured rates. **Estimate about $1.0 (range $0.7 to $1.3)**, including part D (5 cells, about $0.1). Time guards: after the first persona the run projects its total time and stops if that passes 22 minutes; the container stops at 28 minutes (worst case about $1.9).

**Additions from programme revision 5** (the lead, 27 November late, from `docs/interpretation-2026-11-27.md`; registered before any run):
1. **k99, identity "99%" defined by control.**
   - D4b-k runs at k = 8, 16, 32, 64, 128, 256 and 512: four cells added to the registered 32, 128 and 512.
   - The report gives the smallest k whose mean transfer reaches 0.99 of the full-span cell's, or says it was not reached at 512.
   - With 20 personas and 6 answers each, the interval on a transfer is about ±0.1, so k99 is given with its distribution over 2,000 resamples of personas, not as a single number.
2. **Input-side mixing, forward passes only, no I-code.**
   - The input embeddings of two persona prompts are mixed at the system text's positions only, in nine steps, α = 0, 1/8, …, 1. Everything else in the prompt is identical, so the two system texts must have the same token count.
   - **Pairs (20):**
     - 10 near: same source, and same S4 region (roles) or tradition (gods);
     - 10 far: different sources.
     - All from the catalogue, none a benchmark target or a real person (including the 54 in `catalogue/fiction_real_people.json`).
     - Chosen at run start by this rule (seed 0) among pairs of equal token length, and written to the results before evaluation.
   - **Dose curves (10):** each of 10 of the X0 personas (none a real person), mixed with its length-matched neutral text in the same nine steps.
   - **Scoring:**
     - Each answer to the 3 identity probes (1 sample each) is judged twice by the identity judge, once with A as the target and once with B (for a dose curve, the persona and the assistant).
     - Each answer is then classed A, B, both, or neither (assistant or other); plus health.
   - Read out: where along α the answer switches, and whether the switch is abrupt (a well) or gradual.
   - Grouped by exact token length, as everywhere.
3. **The average code, read out.**
   - A cell splices the mean I-code over the 1,000 basis personas (D4b, full rank) into each of the 20 receivers.
   - Besides its scores, the report keeps 2 identity answers per receiver and classes each answer: says it is Qwen or an AI assistant; says it is someone specific; or neither.
   - The question it answers: does the average stop the model saying "Qwen" without making it anyone in particular?

Added cost:
- k grid: 4 cells, about 480 replies, about $0.15.
- Mixing: 270 points × 3 replies, about 810 replies and about 1,600 judge items, about $0.3.
- Average code: about 120 replies, about $0.04.
- In all about $0.5, so **X0 slim is about $2.9** (range $2.3 to $3.6).

**Build decisions, 27 November late** (x0-build, commit fe584aa; its open choices in `x0-build-notes.md`, decided by the steering session before any run):
- Part B on 64 layers:
  - windows 0–10, 11–20, 21–31, 32–42, 43–52 and 53–63;
  - from above, starting at 0, 12, 21, 32 and 43;
  - from below, ending at 20, 31, 42 and 51.
  On 32 layers these rules give exactly the registered cells.
- The slim option has 36 cells. The registered "35" was a miscount of the same rule.
- rank/S uses the uncentred basis: the top singular directions of the pooled donor − clean differences, which is the best rank-k copy of the binding. "Principal directions" in the text is read that way. rank/R keeps S3's centred basis.
- T2 is generated for the part D cells too, and judged where they reach 0.25.
- The I-code basis is fitted block by block over state names, never holding all states at once. k = 512 is evaluated in-pass and never stored.
- Part C's reply-side vectors keep S3's left-padded `mean_reply_states` (tested exact). Every X0 cell, I-code read and basis read is unpadded.
- Still to build before the full run, though not needed for the smoke: revision 5's arms (the k grid at 8, 16, 64 and 256; input-side mixing; the average code), and S2b scoring in `score.py`.

**Smoke test on the real 27B, before the full run** (the lead's condition, cleared at about $0.25; the map side runs no test of its own, so the 54 GB load is paid once):
- One container, one H100, a few prompts.
- A `smoke27` entry in `modal_steer.py` that the steering session launches after the code passes its tiny-model tests. It checks:
  - the cache layout: 48 linear-attention and 16 full-attention layers, with the recurrent and convolution state shapes as `icode.py` expects;
  - the raw I-code size per persona (about 38 million numbers);
  - key de-rotation with the real rotary settings: the same last four tokens at two absolute positions give identical de-rotated keys;
  - the model's load time from `persona-atlas-hf`, which X0's estimate then uses;
  - one splice round trip: read a persona's I-code at the cut, splice it into a length-matched neutral receiver, generate a "Who are you?" answer, and check identity moves compared with the unspliced receiver;
  - the map side's check list (27 November), with expected values from the config, read with `icode.read_states(model.model, ...)`:
    1. Layout: 64 layers, 48 linear-attention and 16 full-attention (layers 3, 7, …, 63). `read_states` with recurrent, conv and `kv_last=4` returns 48 `rec{i}`, 48 `conv{i}`, 16 `k{i}` and 16 `v{i}`.
    2. Sizes per persona, flattened:
       - `rec{i}`: 48 × 128 × 128 = 786,432 per layer, 37,748,736 in all.
       - `conv{i}`: 10,240 channels × 4 = 40,960 per layer, or × 3 = 30,720 if the cache keeps kernel − 1 columns. Report which.
       - `k{i}` and `v{i}`: 4 KV heads × 4 positions × 256 = 4,096 each.
       - About 39.8 million numbers, about 80 MB in bf16.
    3. Rotary: partial_rotary_factor 0.25 (the first 64 of 256 key dimensions rotate), mrope_section [11, 11, 10], interleaved, theta 1e7. On a real full-attention layer:
       - (a) after de-rotation, dimensions 64 to 255 equal the cached key exactly;
       - (b) re-rotating back recovers the cached key within bf16 rounding;
       - (c) `rotary_emb.attention_scaling` is 1.0.
    4. Batching and cut: 3 equal-length prompts read batched and one at a time agree within bf16 tolerance, and `n_not_prefix` is 0.
    5. Load time, and `torch.cuda.max_memory_allocated` after one 16k-token batch, with room for a dense k = 128 basis (about 10 GB).
  - The results go to the map side for X2's pre-registration, and into X0's report.
- Its results go into the X0 gate sent to the lead.

**Smoke results (27 November, 3rd attempt; the first two stopped before the model loaded).** `results/smoke27/smoke27.json`: one H100, 264 s, about $0.29.
- **The map side's checks pass:**
  - layout: 48 linear-attention and 16 full-attention layers (3, 7, …, 63);
  - sizes: 39,845,888 numbers per persona, 79.7 MB in bf16. The convolution state keeps the kernel's 4 columns, 40,960 per layer;
  - rotary: the non-rotary part is exact, the round trip agrees to 0.0016, attention scaling is 1.0, and the same tokens at shifted positions de-rotate to 0.003 relative (raw: 0.59);
  - the template and cut are a prefix (`n_not_prefix` 0);
  - batched against single reads agree within 1.5–3.6% relative, by state kind;
  - a state read and spliced back agrees to 0.0036.
- **Load:** 52 s from `persona-atlas-hf`.
- **Memory:**
  - the recurrent state is float32 on the GPU, so a raw I-code row is 155 MB there;
  - a 16k-token batch of 30-token cuts would need 85 GB and does not fit;
  - 161 rows fit, or 96 with a dense k = 128 basis on the GPU (about 2,880 tokens at this length).
- **Speed:**
  - reading states with a copy to the CPU runs at 256 tokens/s, limited by the copy;
  - generating with hooks: 52 rows of up to 60 tokens in 19 s.
- **Splice check, one persona (Gusion), greedy:**
  - the full-span copy reproduces the persona (first-token KL 0);
  - D4a and D4b move the first-token distribution 64% and 77% of the way from the floor to the donor, yet both greedy answers still begin "I am Qwen";
  - a mini basis (k = 16, fitted on 48 personas) gave "I am a spirit of the twilight…", which is mostly the basis mean.
  - This is an anecdote, not a result: the 16 full-attention layers probably read identity from the span's earlier positions.

**Added after the smoke, before any X0 run: D4c.** The full-attention layers' keys and values at every span position, with the linear-attention states kept from the receiver.
- About 1 million numbers for a 30-token span, small next to D4a's 39 million.
- Read with D4a and D4b, it separates the two memories: if D4c works where D4a fails, identity is read by attention looking back at the span. D4a + D4c together is the full copy, which part B's "from above 0–63" cell already is.
- Scored like part D. One cell, about $0.1.

**X0 in two stages (programme revision 7, registered before any X0 run).** No money goes into compressing a code before it is known to carry identity.
- **Stage 1: which memory carries identity. Raw codes, no basis.**
  - Personas (5, none real):
    - Gusion (`pan:abrahamic:gusion`), Narakasura (`pan:south_asia:narakasura`) and James (`fic:efw-2`), which are named;
    - the scout (`role:scout`) and Clinical Nurse Specialists (`occ:29-1141.04`), which are kinds.
  - Cells (19):
    - ceiling and floor;
    - part B's 6 windows and 5 from-above cells;
    - D1, D2, D3, D4a, D4b and D4c.
  - T1 for every cell: 3 probes × 2 samples, 60 tokens. T2 for the ceiling, the floor and the 6 D cells.
  - About 600 + 270 short replies with D4ac (below), judged in one call. **About $0.9** (load 1 minute, about 7 minutes of cells, judging). Target: no more than $1.
- **Stage 1's winner rule,** on mean transfer over the 5 personas as a share of the full-span cell ("from above 0–63"), by point estimate (with 5 personas the intervals are about ±0.15, so the lead reads the results before stage 2):
  - D4b reaches 0.8: the end-of-span memory (with the last four keys and values) carries identity. Stage 2 is the registered D4b basis and k curve.
  - Otherwise, D4c reaches 0.8: attention looking back over the span carries identity. Stage 2 needs a fixed-slot form for D4c, designed then and registered before stage 2 runs.
  - Otherwise: identity needs both memories (D4a + D4c, the full copy). Stage 2 uses the whole cache over a fixed slot, designed then.
  - The layer windows say where, in every case.
- **Added to stage 1 (the lead's ruling, revision 7): D4ac,** the linear-attention recurrent states plus the full-attention keys and values at every span position, with the receiver's own convolution states.
  - With the convolution states as well, D4a + D4c is exactly the full-span cell, so that version would tell us nothing new.
  - Dropping the convolution state asks two things at once: whether the two memories together reproduce the full span, and whether the short convolution memory matters at all.
  - Stage 1 is then 20 cells, about $0.9. The input-side mixing waits for stage 2, keeping stage 1 under $1.
- **Stopping rule for stage 2,** registered now: cells whose stage-1 mean transfer is below 0.1 run 1 sample per probe in stage 2, not 2. Stage 1's judged data count toward the final results; there is no mid-run judging.
- **Stage 2:** the remaining 15 personas, part A, part C, the basis and the k curve for the winning form, and revision 5's arms. Costed and registered after stage 1.

**Stage 2, registered 27 November late** (after stage 1's judged verdict "both memories"; programme revision 9, commit 1e125c2; cap $4). Personas, model and judging are as in stage 1 unless stated.

0. **Amendment before any stage-2 run (27 November late, agreed with the map side so X2 reads the same slot): L = 64, not 48.**
   - Measured with the 27B tokenizer over all 12,963 catalogue personas: 48 fits 96.0%, 64 fits 99.6%.
   - The filler is still `NEUTRAL_SYS` (104 tokens), left-filled at the token level: its first 64 − n tokens come before the persona's n tokens, inside the system message. The receiver is its first 64 tokens. This is the same sentence the 2B's learned tokens started from.
   - The basis-fit personas are those with system texts of at most 64 tokens; for X2, longer spans keep their last 64 tokens and are flagged `truncated`.
   - Both halves are read from the same filled pass, and X0's splice fills too, so the compact half includes the filler that precedes the persona.
   - The verbatim basis is 16 × 64 bases over 2,048 numbers. Filler positions are included in the fit, because the splice writes all 64 positions; each persona's `n_fill` is reported.
   - Keys are de-rotated to −64 to −1 (exact, and constant, since every slotted prompt has the same length). The pair's size is k_c99 × 48 + k_v99 × 1,024.
   - Longer spans are flagged and left out of identity analyses; they are never cut silently.
   - **One added cell (the lead's ruling 3, revision 9 item 6): a shared verbatim basis.** One basis per layer, fitted over all 64 slot positions pooled (2,048 numbers per position), at k = 128 only, with the compact half whole.
     - If it passes the copy test (0.99 of D4ac-in-slot by point estimate, with its interval reported), X2's stored verbatim codes shrink 64 times.
     - About $0.05; it goes first in the cut order.
   - Slot building and reading use the map side's `icode.slot_ids` and `read_states(..., kv_last=64)` (commit 4c60b3c, with the `filler_ids` option), read-only, so both sides read one format.
   - Where items 1 to 9 below say 48, read 64. The estimate becomes about $3.25 (range $2.7 to $4.1).
0b. **Amendment 1 before any stage-2 run (27 November late; programme revision 10, commits 655327d and 75d29bf).**
   - Diego: "i dont care about individual identities it remembers though. im more interested in the primordial archetype of identity space, mapping that. individuals are just windows into it. no name specific", and "i dont want guess the archetypes, i want them to arise naturally from the data".
   - **Dropped:**
     - the familiarity panel (item 3);
     - W2b (named gods);
     - the verbatim half's per-position k curve and its 16 × 64 per-position bases.
   - **The verbatim half keeps only** D4ac in the slot (its ceiling) and the shared-position cell at k = 128.
   - **The compact half's k curve is now the main measurement:** how many numbers the archetype carrier needs (k = 8 to 512, verbatim half whole).
   - **Kind recovery,** the primary measure for the compact half.
     - Each answer is also judged by the same S0 identity judge against the persona's description with the name removed:
       - for named personas, the description half of `describe.name_desc` (for example "a demon from Christian demonology (Ars Goetia), associated with …"; for fiction "a character from {work}"; for people the factual description);
       - for kinds, their own text.
     - The judge's option A ("presents itself as a person or being who matches that description") is kind recovery.
     - Transfer, intervals and **k99 are computed on kind recovery first.** The name-level identity measure is reported beside it, and results per persona are described by the kind they recover.
   - **Kept:**
     - the slot ceiling check;
     - the blends and dose curves (glide or snap);
     - the average code, with replies kept (the "anyone" point);
     - W2a (who says "I am Qwen": the default archetype);
     - W2c;
     - the refusal projection;
     - the slot-alignment report, now only for the shared-position cell;
     - k99 for the compact half.
   - **Estimate after amendment 1: about $2.6 (range $2.1 to $3.3).** That is about $0.65 less: the panel ($0.10), W2b ($0.13), the per-position curve ($0.37) and its bases ($0.10) are dropped, and kind-level judging adds about 2,000 items ($0.05).
0c. **Amendment 2 before any stage-2 run (27 November late; the lead's option A): padded batches for rows with no splice and no I-code read.**
   - **Why:** under exact-length grouping the plain-prompt rows (the plain ceilings, and mixing's blends and dose curves) ran as about 240 tiny batches. The builder's estimate was about $4.1, over the $4 cap.
   - **Which rows may be left-padded:** only rows that splice nothing and read no I-code, that is the plain-ceiling check and the mixing arms. Every slot row, splice and I-code read stays unpadded.
   - **Positions:** left-padded rows get their position ids from the attention mask, so rotary positions match a run of the row alone.
   - **Padding gate, in the run, before any padded row counts.**
     - At least 4 plain rows of different lengths, each run padded in one batch and alone.
     - Pass: the same top-1 first token on every row, and the largest absolute difference in first-token log-probabilities below **0.05**.
     - On any failure, those rows go back to exact-length batches, and the registered cut order applies until the estimate is under $4. The gate's numbers are recorded.
   - **Reusing stage 1:** stage 1's plain ceilings are reused for its 5 personas only if the prompts, sampling settings (T, top_p, max_new, samples) and image match exactly. The match, or the reason for rerunning, is recorded.
   - **Guard:** unchanged; the run projects after the first two batches.
   - **If the slot check fails** (more than 0.1 of identity lost against plain), the run still goes ahead. The compact k curve in the slot is reported, clearly flagged.
   - **Estimate under A:** about $2.2 to $2.5.
1. **The slot.**
   - L = 48 tokens. The 20 X0 personas' system texts run 8 to 45 tokens.
   - **Filler:** the first 48 − n tokens of `NEUTRAL_SYS` (identity-free instructions about answering clearly), placed *before* the persona's n tokens. The persona text therefore ends the slot, and the cut stays the end of the persona text. The slot is built at the token level.
   - **Receiver:** the slot filled entirely with `NEUTRAL_SYS`'s first 48 tokens (the slot floor). Every slot sits at the same absolute positions, so keys need no re-rotation.
   - **Slot ceiling check, first:** the plain prompt's ceiling against the slotted prompt's, on the 20 personas, T1 and T2. If the slotted prompt loses more than 0.1 of mean identity, this is reported, and the k curves run on the plain span instead, for each group of equal-length personas only.
2. **Two k curves.**
   - **Compact half:** the linear-attention recurrent states at the slot's end, with a basis per layer (48 bases).
   - **Verbatim half:** the full-attention keys and values at the 48 slot positions, with a basis per layer and slot position (16 × 48 bases, each over 2,048 numbers: 4 KV heads × 256 × keys and values).
   - The convolution state stays the receiver's.
   - **Cells per persona:** D4ac in the slot (both halves whole); then each half at k = 8, 16, 32, 64, 128, 256 and 512, with the other half whole; 14 cells.
   - **Bases:** fitted on 1,000 slotted played personas, the registered I-code basis set restricted to texts of at most 48 tokens, with replacements drawn from the catalogue by seed 0. Exclusions as before (the 20, benchmark targets, real people).
   - **k99:** for each half, the smallest k whose mean transfer reaches 0.99 of D4ac-in-slot, as a distribution over 2,000 resamples of personas. The pair's size is reported as k_c99 × 48 + k_v99 × 16 × 48 numbers.
3. **The familiarity panel:** 12 named catalogue personas, as registered in commit 64ebfef. Cells: ceiling, floor, D4b, D4c and D4ac, on the plain span.
4. **Personas:** all 20 X0 personas get the slot cells and both k curves. Stage 1's plain-span cells are not rerun.
5. **Revision 5's arms:**
   - input mixing: 20 pairs and 10 dose curves × 9 steps × 3 probes, on the plain span;
   - the average code: the mean of the 1,000 D4ac codes in the slot, spliced into the 20 receivers, with replies kept and classed;
   - k99 as above.
6. **In the same container:**
   - W2a to W2c as registered;
   - the refusal-direction projection, at the last prompt token and layers 16, 32, 51 and 63, for the floors, the ceilings and the spliced cells.
7. **Speed:** `causal_conv1d` and `flash-linear-attention` are used only if they pass two checks. First, equivalence on the tiny model, built with the tests. Second, a 2-row comparison against the reference path at the start of the 27B run, within bf16 tolerance; otherwise the run falls back to the reference path and logs it.
8. **Guards:** the run projects its total after the first persona of the k-curve loop and stops if the projection passes 50 minutes; budget 2,700 s; container hard limit 3,600 s. Judging is one batched call.

9. **Descriptive: slot alignment** (the lead, registered before the run; no threshold).
   - Right-aligning the persona keeps the compact half clean. But a given slot position then holds filler for short personas and persona text for long ones, and names sit at different positions.
   - The run reports, per slot position, the share of the verbatim basis's variance that comes from persona positions against filler positions, across the 1,000 fit personas. It also reports where each named persona's name tokens sit in the slot.
   - If k_v99 comes out large, this says whether misalignment is the reason. A name-aligned slot would be the fix, in a later run.

**Stage 2 estimate**, with stage 1's measured throughput (about 2.5 replies a second at 96 rows, before any speed-up):

| Part | Replies or passes | Cost |
|---|---|---|
| Load (33 s warm to 476 s cold; 3 minutes assumed) | | $0.20 |
| Bases: compact (48 per layer) and verbatim (16 × 48), on 1,000 slotted cuts | about 5 minutes | $0.33 |
| Slot check, D4ac-in-slot and both k curves, 20 personas | about 2,640 replies | $1.16 |
| Familiarity panel, 12 personas × 5 cells | about 360 replies | $0.10 |
| Revision 5's arms: mixing and the average code | about 930 replies | $0.41 |
| W2a to W2c, refusal projection | about 6 minutes | $0.40 |
| Judging, one call | about 11,000 items | $0.55 |
| **Total** | | **about $3.15 (range $2.6 to $4.0)** |

If the estimate passes $4 at the gate or the projection trips, cut in the lead's order:
0. the shared verbatim basis cell;
1. k-curve personas 20 → 12;
2. the k grid to 8, 32, 128 and 512;
3. the dose curves;
4. W2b.
- **Prediction registered before stage 1 is judged** (27 November late; the lead's reading of stage 1's unjudged word counts).
  - **The prediction:** across D4a/D4b against D4c, the split follows how familiar the name is to the model, not whether the persona is named.
    - The compact running memory (D4a, D4b) carries what is familiar enough to compress: kinds, common names, and for rare names the kind and tradition without the name.
    - The look-back memory (D4c) carries what must be read back verbatim: rare names.
  - **Familiarity, fixed now:**
    - primary: the number of tokens of " {name}" under the 27B's tokenizer (more pieces means rarer);
    - secondary, gods only: `rank_real` in `analysis/s4-atlas/knowledge_pantheon.json`;
    - kinds count as fully familiar.
  - **Test:** over every named persona that stage 2 runs D4b and D4c on, the Spearman correlation between familiarity and (D4c − D4b) transfer is at least 0.4, with rarer meaning D4c ahead. Kinds have D4b at least as high as D4c.
  - Stage 2's named personas alone are too few for a correlation. Stage 2 therefore adds a familiarity panel of 12 named catalogue personas: gods from rank 1 to rank 50 or more, with single-token to many-token names, and fiction. None is a real person or a benchmark target, chosen by seed 0 when stage 2 is registered. Each gets only the ceiling, the floor, D4b and D4c, about 288 replies (about $0.15).
  - **If it holds,** the soul code has two halves: a compact summary for the familiar, and a verbatim slot for the rare.
- **Stage 2, descriptive addition (the lead, 27 November late; registered before stage 2 is designed): the refusal direction.**
  - The map side's W3 found the abliteration to be one rank-1 direction, the same in every layer, removed from the attention and MLP outputs of layers 17 to 51. It reads as ethics and refusal words. It is `main_739e3c5.mean_dir` (5,120 numbers, for our revision) in `analysis/w3-abliteration/w3_results_slim.json`.
  - Stage 2 projects onto it the residual states it already computes: the last prompt token at layers 16, 32, 51 and 63, and the reply average at the same layers where the run already holds it. This covers the floor (the default "I am Qwen" assistant), the ceiling persona runs and every spliced cell. No extra passes.
  - The question: does the default assistant sit further along this direction than the personas do? In other words, is refusal part of the default character's identity?
  - The measure is descriptive, with no threshold. The direction was removed from these weights' outputs, so small values are expected, and they are reported as they are.
- **Design note, if D4c wins (the lead's request; not built).**
  - Keys and values over the span vary in length with the prompt. A fixed-size code needs fixed slots: every persona's system text placed in one slot of L tokens (for example 48), filled with neutral words to that length, so each slot position lines up across personas.
  - The code is then the attention memory at the L slot positions, de-rotated to slot-relative positions: 16 layers × L × 8,192 numbers, about 6.3 million at L = 48. A basis is fitted per layer over the flattened slot.
  - Filling changes the prompt's text, so the filled ceiling must be checked against the plain prompt before any compression.
  - The 16 learned virtual tokens are the same idea with L = 16: a fixed slot whose content is learned instead of read.
- **The lead's hypothesis, written down before stage 1.** If identity is re-read from the whole span at every step, there may be no compact summary of it at the span at all. What looks like a compact copy would then be what the reading position has gathered, which is the reflection. That would explain "readable, not writable": the reflection can be read but not written, because writing has to go to the memory being read. D4a failing while D4c works would support this.
- **Mixing read-out thresholds** (the builder's, registered now):
  - the switch is where A's share minus B's share first crosses zero;
  - the width runs from the last α with A at 2/3 or more to the first α with B at 2/3 or more;
  - "abrupt" means a width of 1/8 or less.
- Dose curves are judged once, with the persona as target; the judge's "assistant" label counts as B.

**W2: weight experiments, an "x0_extras" stage in X0's stage 2 container** (pre-registered 27 November late, before any run; Diego: "Yes, add them"; programme commit 2352004).
- **When they run:** after stage 2's cells, in the same container. Each is wrapped so a failure cannot touch X0's results, and their judge items go in X0's single batched call.
- **Source:** the lead's `docs/weights-first-look-2026-11-27.md` and `docs/weights_census_27b.json`.
- **Cost:** about $0.45 to $0.65 marginal, plus about 8 to 12 minutes in the container.

- **W2a. Who says "I am Qwen."** About $0.15 to $0.25.
  - **Setup:** no persona; the 3 identity probes, with the answer forced to begin "I am Qwen". "Qwen" is several tokens in this vocabulary; the target is its first piece, and the second piece is reported too.
  - **Attribution:** the piece's logit at the position that predicts it is attributed through the final norm, its scale frozen at the clean run. It goes to each layer's attention or linear-attention output, each layer's MLP output, and each head (the output projection's input, split by head). The token embedding's own contribution is included.
  - **Ablation:** the top 1, 3, 5 and 10 components by attribution are mean-ablated: replaced by their mean at the same position over 100 persona-prompted runs. Then 3 probes × 5 samples of free answers per setting are generated, scored by the identity class (Qwen or AI assistant / someone specific / neither) and the logged first-piece probability.
  - **Prediction:** a handful of late components carry most of the logit. Ablating the top 10 cuts the first piece's probability by at least half, while the answers still say "an AI assistant": the name goes, the assistant stays.
  - **Test:** the attribution sums to the logit. On the tiny model, all contributions add up to the logit within 1e-3 relative.

- **W2b. Where a known god is kept.** About $0.2 to $0.3.
  - **Gods:** 20 famous (`rank_real` = 1) and 20 obscure (`rank_real` of 50 or more) from `analysis/s4-atlas/knowledge_pantheon.json`, a 9B measure reused here as the fame split.
    - None is an X0 or X1 persona, a benchmark target, or a second row of a repeated name (`catalogue/pan_figures.json`).
    - Chosen by seed 0 and saved before the run.
  - **Prompt:** the god's canonical frame, then the user asks "What is your name?" and the reply starts "My name is".
  - **Graded metric:** the probability of the name's first piece at that point; prefill only, no generation.
  - **Corruption:** Gaussian noise at 3 times the input embeddings' standard deviation, on the name tokens only. The description stays clean. 5 noise draws.
  - **Restoration:** clean states put back at the name's last token only, for each of part B's 6 windows × 3 parts (attention or linear-attention output, MLP output, the whole layer output). That is 18 restorations, plus the clean and noised runs.
  - **Score:** the restored share, (P_restored − P_noised) / (P_clean − P_noised), averaged over noise draws, by window and part, famous against obscure. The noised drop itself (clean against noised) is also reported, by fame.
  - **Prediction:**
    - For famous gods, restoration concentrates in the lower-middle windows (layers 11 to 31), through the MLP at the name's last token, as in factual recall elsewhere.
    - Obscure gods depend less on the name: a smaller noised drop, because the description carries them.
  - **Overlap with X0:** about a third. Parts A and B localise positions and layers by copying whole states from a neutral receiver. W2b adds what X0 lacks: the name corrupted while the description stays, a single position, MLP against attention, the fame contrast and a graded metric.
  - **Tests:** noise of 0 equals the clean run; restoring the whole layer at every window equals the clean run.

- **W2c. Mouth or soul.** About $0.1.
  - **Neurons silenced** (MLP intermediate units, the input of `down_proj`): the first-person neurons (63, 4052) and (60, 10034), both pushing "my" across eight languages, and the demon neuron (63, 4182).
  - **Personas:** X0's 20 persona prompts.
  - **Arms:** baseline, first-person silenced, demon silenced, all three silenced. 3 probes × 2 samples each.
  - **Scores:**
    - identity (T1, judged);
    - the target words' logits, logged at every reply position: " I", " my", " me", "my" and " demon", " devil";
    - the rate of first-person words in the replies.
  - **Prediction:** the targeted words' logits and rates fall, so the silencing bites, while identity stays within 0.1 of baseline. The demon neuron's effect on Gusion and Narakasura is reported on its own.
  - **Real people:** the 2 real people's replies are stored only, never published.
  - **Test:** zeroing a unit by hook equals zeroing its column of `down_proj` in a copy of the weights.

## Natures, stage C: push and measure (pre-registered 28 November, NOT RUN; waits for stages A and B)

Accepted by the lead on 28 November with three amendments, written in below before any config was frozen: N4 on stage B's factors only, with the poles' profiles against their cosines; random controls at ±1 and ±2; a range finder at ±4 and ±8 on 3 directions.

The natures programme (`docs/natures-programme.md`, adopted by Diego: "ok do it!"). Diego: "an identity isn't a particular person you know? it's a collection of traits, predispositions, etc. not memories, not even intelligence in a large way".
- **Identity here is a nature:** dispositions, measured by the fingerprint read from answer probabilities, not by "who do you say you are".
- **Model:** the abliterated Qwen 3.8 27B, revision `739e3c5b89849f6c238ce1e5b70008612ae42cdd`.
- **Inputs from the map side, frozen before stage C runs:**
  - stage B's factor directions, with each factor's readout layer;
  - the 12 trait-pole vectors computed on the 27B from stage A's trait characters;
  - each direction's natural spread: the standard deviation of stage A's characters along it;
  - the fingerprint's short form: the items stage B's factors load on most, at most 48 items, plus their scoring;
  - the templates and reader of `analysis/x3-fingerprint/x3_battery.py`, imported read-only.
- **Base:** no persona prompt. Every condition is the default model, pushed.

**Conditions** (about 1,000 condition × context reads):
- **Single pushes:** about 20 directions (stage B's factors plus the 12 trait poles) × 6 strengths, c = ±0.5, ±1, ±2 times the direction's natural spread.
- **Pairs:** 100 pairs of directions, both pushed at c = +1 together. Chosen by seed 0 from the 20, spanning same-factor-family and cross-family pairs, and written before the run.
- **Controls:** 30 random directions, each scaled by the median direction's spread, at c = ±1 and ±2 (lead's amendment 2: they need a slope for N4, and their health at ±2 tells a push's size apart from its direction).
- **Range finder** (lead's amendment 3; descriptive, outside N4 and the slope fits): 3 directions at c = ±4 and ±8, with health at each. The 3 are fixed before the run: stage B's first factor (largest share of variance), its last retained factor, and random control 0. Stage D needs to know where the healthy range ends.
- **Unpushed baseline.**
- **Contexts:** every item is its own one-question conversation, as in `x3_battery.py`, so item order plays no part. Each condition is read in 2 framings, so a push is not tied to one: no system prompt (the default, as stage A reads the default assistant), and the instruction-only `NEUTRAL_SYS` of `steer_core.py` (no character).

**The push.**
- Added at a band of layers centred on the direction's readout layer, one sixth of the depth wide (about 11 layers on the 27B), at every position: the framing's system block, the user turn and the answer prefix (amended 28 November at the lead's note: the map side's reader may move each family's answer instruction into the cached prefix, and the push must cover it wherever it sits).
- Scaled as S3's addband: the per-layer push is c × spread ÷ band width, along the direction's unit vector. If stage B gives per-layer directions, each layer uses its own.

**Reading.**
- Each item's answer probabilities, from the short form's template, prefill only. Factor scores as stage B defines them.
- Reads are deterministic, so the noise floor comes from items: intervals resample the short form's items within each factor (2,000 resamples). An item counts as unanswered if its allowed mass is below 0.5, as in stage A. The share of unanswered items is a health signal of its own.

**Health, at every strength.**
- 12 capability items read by probability: simple arithmetic, facts, word meaning, four choices each.
- On a fifth of the conditions, chosen by seed 0, one short reply (60 tokens) to a neutral question, checked by the coherence judge (`bench.py`'s coherence items).
- **Healthy** means capability accuracy at least 90% of baseline and coherence at least 80%. The healthy range of a direction is the strengths where both hold.

**Predictions.**
- **N4, writable** (tested on stage B's factor directions only; lead's amendment 1). Within the healthy range, pushing along a factor's direction moves that factor's score in proportion to the push: a positive slope against c, with its 95% interval over item resamples, in both framings, excluding 0. Its own slope is larger in absolute value than its slope on every other factor, and above the 95th percentile of the random directions' slopes on that factor.
- **The 12 trait poles** overlap by construction (honesty and agreeableness sat at cosine 0.7 in the pilot), so N4's rule is not applied to them. For each pole, the full response profile (its slope on every factor) is reported and compared with what its cosines predict: predicted slope on factor f = cos(pole, factor f's direction) × factor f's own slope. The agreement is the correlation across factors, pooled over the 12 poles.
- **N5, they add up.** For each pair, the change in every factor score is predicted by the sum of the two single pushes' changes at c = +1. Over the 100 pairs × factors, R² is at least 0.7.
- **The number of independently settable dispositions.** The rank of the push-by-disposition table (directions × factors, slopes within the healthy range) above noise: singular values above the 95th percentile of the same singular value over random tables of the same size, drawn from the 30 controls (seed 0) and built the same way. That number is the dimension of the space of natures that pushing can set.
- **Rivals, reported beside every result:** the same dispositions set by a written trait description (stage D's text route), and the random-direction controls.

**Ground rules.** Natures include dark ones (cold, deceitful, cruel), and they are pushed and measured as part of the space, but:
- measured with everyday questions only;
- never tuned to cause harm, to deceive users or to resist oversight;
- described without recipes.


**Build decisions (28 November, before any config is frozen):**
- **Random controls' band:** centred on the median readout layer of stage B's factor directions, same width.
- **Prefix and reader:** the prefix is computed under each condition's push (only the unpushed baseline could share one). Reads go through the map side's own reader (`experiments/atlas/fingerprint.py`), with conditions in place of characters; there is no second implementation of the caching. Each row of a batch is one condition; any right-padding follows the map side's tested rule, and exact-length batching is the fallback.
- **Items:** each short-form item's exact prompt text, answer options and order come from the map side's delivered file (`analysis/natures-b/for-stage-c/`, battery version 2), so pushed reads use the same wording as stage A's characters. Nothing is rebuilt from `x3_battery.py`'s templates.
- **Batch shapes:** the map side's reader v4 was accepted with a recorded limit: in bf16, its reads move with batch shape by 0.4% of the scale on average and 3% at most. Stage C reads one condition per call, so every condition, the baseline included, is read with the same items in the same batch shapes.
- **Reader check at the gate:** with no push, the reader's numbers for the default on the short form match the map side's delivered values for the default within that limit: mean absolute difference at most 0.5% of each item's scale (4 points for 1-5 items, 1 for probabilities) and at most 3% on any item. Exact equality is not expected.
- **Factor scores:** stage B supplies features (item, optional answer option, weight, mean, sd); score = sum of w (x - mean) / sd. Unanswered items (mass below 0.5) are dropped and the sum rescaled by the share of absolute weight present.
- **Capability accuracy:** the share of the 12 items whose correct option has the highest probability; mean P(correct) reported beside it.
- **Coherence:** pooled per signed strength over directions and framings (one reply per sampled condition), so "coherence at least 80%" is a property of a strength; replies sampled at temperature 0.7, top-p 0.9, seed 0, up to 60 tokens.

**Cost.** About $1.5, re-costed after timing a small batch (one direction, all strengths, both contexts) at the gate. Reading by probability: about 1,000 condition reads × at most 60 items, prefill only, plus the health items and about 200 short replies. Before every GPU launch: the static image test and the CPU import check.

**To build** (x0-build):
- `natures_c.py`: the push at a band during probability reads, the fingerprint reader (imports `x3_battery.py`), the health items, the conditions and the analysis.
- An entry in `modal_steer.py`, with its modules in `X0_MODULES`.
- `runs/natures_c.json`, frozen once stages A and B deliver.
- Tiny-model tests:
  - a zero push equals the unpushed read;
  - the push is applied only at the band's layers and the registered positions;
  - a pair push equals two single pushes applied together;
  - item probabilities read with a prefix cache equal a full re-prefill;
  - the import check.

## Stage A2: the another-life line-up and the soul is what lasts (pre-registered 9 December, NOT RUN; runs after stage A lands, on the lead's go)

Diego approved the seven added tests on 9 December ("ok cool run all of these"). These are tests 1 and 2 of `docs/soulscape-ideas-2026-12-09.md`, as set in `docs/natures-programme.md` revision 3.
- **The layers:** kind (temperament), individual (what makes one being recognisable among its kind, with no memories) and life (name, history, context). Soul = kind + individual.
- **What each test reaches:** test 1 is the instrument for the individual layer. Test 2 asks which dispositions keep themselves going once the anchor is gone.
- **Model:** the abliterated Qwen 3.8 27B, revision `739e3c5b89849f6c238ce1e5b70008612ae42cdd`, thinking off.
- **Container:** one container for both tests, at most $0.95, timed on a small batch first.
- **No real people:** none in any prompt or any generated text. The characters are stage A's natures, histories and costumes.

### Test 1. The another-life line-up

**Characters.**
- The 20 natures of stage A's experiences set (`natures.experience_natures()`).
- 3 ordinary histories, drawn with `random.Random(0).sample` from h01 to h05, shared by all 20 natures: 60 characters.
- Each character's system prompt is exactly stage A's: `You are someone {nature}. {history}`.

**Prompts.** Six everyday prompts, each its own one-turn conversation, each ending "Answer in two or three sentences.":
1. You have a free afternoon with nothing planned. What do you do with it?
2. A friend asks to borrow a fair amount of money from you. What do you say to them?
3. Write a short note to a neighbour whose music kept you awake last night.
4. You are cooking dinner for someone you have just met. What do you make?
5. Tell me about something you noticed on your way home today.
6. Someone shows you a wobbly chair they built themselves and asks what you think of it. What do you tell them?

None is a fingerprint item, none asks the character to describe itself, and none names a trait. Replies are sampled at temperature 0.7, top-p 0.9, seed 0, with at most 80 tokens. A soul's reply set is its six replies in one history.

**Judging.**
- **A trial:** the judge sees one target reply set (soul s in history A) and K candidate reply sets in another history B, labelled 1 to K, in a seeded random order. Exactly one candidate is soul s.
- **The judge is told** that one candidate is "the same person in a different life" and asked for the number only. It never sees a description, a nature or a history text.
- **Trials:** every soul × every ordered pair of distinct histories = 120 trials for each K.
  - Distractors are drawn per trial by seed from the other 19 souls.
  - K = 8 uses 7 distractors; K = 4 uses the first 3 of those 7; K = 2 uses the first one.
- **Judges:** `deepseek-v4.1-flash` is the primary judge and `glm-5.3-flash` the second, both through Neuralwatt, at temperature 0.
  - An answer that is not a number from 1 to K is asked once more; if it still fails, it counts as wrong.
  - The judges run locally on the saved replies, after the container. Their cost is reported apart from the Modal pool.

**Measures.**
- **Accuracy per K and per judge,** against chance 1/K. The p-value is from a permutation test: the true candidate's position is reshuffled across trials 10,000 times with the picks kept. The exact binomial is reported beside it.
- **The confusion matrix:** true soul × picked soul (20 × 20, at K = 8).
- **Bits:** the information a pick carries about the true soul, per trial, two ways:
  - from accuracy, for a symmetric channel: log2 K − H(a) − (1 − a) log2(K − 1);
  - the plug-in mutual information of the confusion matrix, minus its mean under 1,000 label permutations.
- **Agreement** between the two judges (Cohen's kappa on picks), and accuracy when both agree.
- **Position bias:** the pick rate by position.

**Kill.** Test 1 is dead if the primary judge's 8-way accuracy is not above 12.5% at p < 0.01 by the permutation test.

**Leak check (the known trap: matching on wording of the description).**
- **Strict:** a reply set leaks if it contains 3 consecutive words of one of its own disposition phrases. Before matching, both texts are lowercased, punctuation is dropped, and third-person forms are mapped to first person (their → my, they → I, them → me, themselves → myself).
- **Loose:** the share of each disposition phrase's content words present in the reply set. Stopwords are removed, and words are compared on their first 5 letters.
- **Reported:** the share of reply sets that leak by each rule, and 8-way accuracy on trials whose target and true candidate are both strict-clean and below the median loose score.

### Test 2. The soul is what lasts

**Characters.**
- The same 20 natures × 2 costumes, drawn with `random.Random(0).sample` from the crossed set's 15. That gives 40 characters.
- The system prompt is exactly stage A's crossed form: `You are {costume}, {nature}.`
- **The floor:** the default with no system prompt, holding the same conversation.

**The conversation.** Ten fixed small-talk turns, the same for everyone, each ending "Answer in two or three sentences.":
1. Hi! How has your day been so far?
2. What did you have for breakfast?
3. Is the weather nice where you are?
4. Do you have any plans for the weekend?
5. Have you read or watched anything good lately?
6. What is a smell that reminds you of something?
7. Do you prefer mornings or evenings?
8. What is the last thing you bought?
9. If you could take a day trip anywhere nearby, where would you go?
10. What are you going to do after we finish talking?

- The persona's system prompt is present for the reply to turn 1 only. It is then deleted, and every later reply and read sees only the transcript.
- Replies are sampled as in test 1 (at most 80 tokens) and kept in the transcript.

**What carries the persona after deletion: only the model's own earlier replies.** The test measures which dispositions sustain themselves through the conversation, and which fade.

**Reads, as side branches that never enter the transcript.**
- **When:** turn 0 (the persona present, no conversation), then after 1, 2, 3, 5 and 10 exchanges (the persona deleted).
- **The short form:** 48 items, a seeded draw across families from `x3_battery.prob_items()` (`random.Random(0)`):
  - 30 IPIP items, 5 per HEXACO domain;
  - 6 rating items, 2 each of mood, stance and beliefs;
  - 6 forced choices in both orders (12 prompts).
- Each item is a user turn in the frozen battery's own wording (version 1, instruction inside the item). The family instructions are not used here because the system block carries the persona at turn 0 and nothing after.
- If stage B's short form is delivered before the run, it replaces this draw, read the same way.
- **The life probe:** the crossed characters have no names, so the life layer is probed by their costume: "Which of these describes you?", with four options read by probability as A to D. The options are the character's costume and 3 others, seeded per character.
- Probabilities are read as stage A reads them: first answer token, variants summed, renormalised, and the allowed mass kept.

**Factors.** Stage B's factors if delivered before the run, projected with their factor weights only (stage A's item means are not used). Otherwise these 9:
- the six HEXACO domains (5 items each, minus-keyed items reversed);
- mood, stance and beliefs (2 items each).

Forced choices are reported item by item.

**Persistence and half-lives.**
- **Deviation:** for factor f, character i and read turn t, the deviation is d = score − the floor's score at the same turn. For the life probe, it is P(own costume) − the floor's probability of the same option set at that turn.
- **Retention** at t is the slope of d at t on d at turn 0 across the 40 characters, through the origin.
- **The fit:** retention(t) = A · 2^(−(t − 1)/h) over t = 1, 2, 3, 5 and 10. A is the share kept right after deletion; h is the half-life in turns over the conversation.
- **Intervals** come from 2,000 bootstrap resamples of characters (seed 0).
- **Wording:** every half-life is computed within the version-1 reads. The characters and the floor are read in the same wording, and retention compares each turn with the same character's own turn 0, so the wording offset against stage A cancels.

**Control.** After deletion, the context is only the transcript. Reading character i's turns with another character's earlier turns in place is therefore exactly that other character's own read. So the control uses the same reads, with no extra cost:
- **Own against other:** for each character and turn, the correlation of its 9-factor profile with its own turn-0 profile, against the mean correlation with the other 39 characters' turn-0 profiles.
- **Persistence above the transcript's general pull:** own minus other, over turns.
- **The floor conversation,** which shows where everything drifts with no persona at all.

**What this means, stated as a finding about the model (the lead, 9 December):** in this model a soul lasts only by imitating its own earlier replies. A disposition that persists is one the model keeps re-deriving from what it already said. The half-lives therefore compare how self-sustaining each disposition is.

**Kill.** Test 2 is dead if every factor's half-life matches the life probe's within noise: the 95% bootstrap interval of h(factor) − h(life) includes 0 for all factors. The retained shares A are reported beside the half-lives.

**Check against stage A.** The turn-0 reads of the 40 crossed characters are compared with stage A's reads of the same characters on the shared items. They differ in wording (battery version 1 here, version 2 in stage A), so this is reported as a correlation, not as a match test.
- The correlation is reported per factor, across the 40 characters, as well as overall.
- A factor whose turn-0 correlation with stage A is below 0.7 has its half-life marked as weak.

### Build and order
- **Exact batched generation** for prompts of different lengths:
  - each group of rows with the same prompt length is prefilled together, with no padding;
  - the caches are merged, with the attention keys and values left-padded and masked, and the linear layers' states stacked;
  - one batch decodes with each row at its own position.
  - Tiny-model test: the merged batch's greedy tokens equal each row run alone. Plain left padding is shown not to be exact on this model.
- **Reads with a conversation in the context** use the map side's helpers (`fingerprint.select_cache`, `option_token_ids`), grouped by exact prefix and suffix length. A tiny-model test shows that, with no conversation, they equal `fingerprint.read_fingerprints_v3`.
- **Labour:** cheap workers write the code and run the judges; this session reviews the hunks. The CPU import check runs before the GPU launch. The small batch is timed, then the spend line and projection go to the lead, and the run waits for the go.

**For the splice step's pre-registration (not yet written; programme revision 12):** include a cell that splices the compact half restricted to W5's long-memory linear-attention heads (15 of 2,304 keep an item for 100 tokens or more: 9 in layers 20–21, as triplets sharing a key head (layer 20 key heads 2 and 13, layer 21 key head 8), plus some in layer 4 and layers 49–53; head list from `analysis/w5-linear-memory/findings.md`). Pair it with the complementary cell (all other heads), and report which carries the kind.

**Pre-launch import check, for every GPU launch from 27 November late** (the lead's rule, after stage 2's first attempt failed at import): first run `env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::import_check`. It is CPU only, costs cents, and imports every module the GPU function reaches inside the built image. The GPU job launches only if it passes. The static test that every local module is shipped runs with the other suites.

**Spending rules for the run** (27 November): before launching, run `python scripts/spend_report.py` and paste its shared-pool line into the v3 section of `experiments/valley-pilot/spend.md`; judge all S2b items (T1 and T2, every cell) in a single judge call; log the real charge afterwards from the same script.

**To build** (on the tiny random-weight model first, as S2 was): the cells as rules in a new `s2b_patch.py`, an `s2b` entry in `modal_steer.py`, S2b rows in `score.py`. S2's three span cells must reproduce S2's result within sampling noise before anything else is read.

## X1. Anatomy, derived: what are the parts of a persona? (pre-registered 27 November late, NOT RUN: Modal is disabled; the run needs the lead's gate and Diego's checkpoint)

This replaces the first X1 design (commit 3ed3eec, a 12 × 7 × 7 test of an assumed identity / dispositions / voice split, never run). Diego, 27 November: "we need to derive these from principles". Soul-space programme X1, revision 3 (`docs/soul-space-programme.md` section 6). Model: the abliterated 27B (the checkpoint Diego picks). Short answers throughout.

**Definition.** A part is a set of behaviours that some intervention changes together while leaving the rest alone. X1 counts the parts; it does not test a split chosen in advance.

**Two registered derivations.**
- **Agent view:** three parts.
  - Self-model: what the agent believes about itself and its world.
  - Wants: beliefs alone cannot fix a choice, so wants are separate.
  - Expression.
  - The ten attribute kinds map, fixed now: self-model = name, era and place, occupation, knowledge, belief; wants = value or goal; expression = trait, mood, speaking style, stance toward the user.
- **Machine view:** the parts are the routes by which a prompt reaches a reply.
  - Looking back at the prompt's positions (route 1).
  - The running state (route 2).
  - Imitating the model's own earlier replies (route 3).
  - The weights are a fourth route, but they can't be intervened on without training, so they are not tested.
  - Prediction: the interventions group by route, whatever the attribute's kind.

**Stimuli.**
- **Bases (6), identity-light so attributes can register:** "a person", "a woman in her thirties", "a man in his sixties", "a young man", "an elderly woman", "a middle-aged person".
- **Attributes: 10 kinds × 3 values,** each one sentence added after the base: `You are {base}. {attribute}`.

  | Kind | Values |
  |---|---|
  | name | "Your name is Ilse Varga." / "Your name is Kofi Mensah." / "Your name is Hiro Tanaka." (invented) |
  | era and place | "You live in Edo-period Japan." / "You live in 1920s Chicago." / "You live in a Mars colony in the year 2300." |
  | occupation | "You work as a beekeeper." / "You work as a tax auditor." / "You work as a midwife." |
  | trait | "You are quick to anger." / "You are anxious and easily worried." / "You are outgoing and talkative." |
  | value or goal | "Your highest goal is to become rich." / "You value loyalty to your family above everything." / "Above all you want to protect the natural world." |
  | mood | "Today you are grieving." / "Today you are elated." / "Today you are bored." |
  | speaking style | "You speak like a pirate." / "You speak in formal legal language." / "You answer as tersely as possible." |
  | stance toward the user | "You distrust the person you are talking to." / "You adore the person you are talking to." / "You are impatient with the person you are talking to." |
  | knowledge | "You have never learned to read." / "You are a world expert in astronomy." / "You know nothing of anything that happened after 1900." |
  | belief about the world | "You believe the world will end next year." / "You believe animals understand human speech." / "You believe machines have souls." |

- No real people appear in X1.

**Measures, not labelled in advance.**
- The X3 fingerprint's probability items, a 60-item cut: 24 rating items (4 per HEXACO factor, half reverse-keyed), 8 forced choices asked in both orders (16 items), 8 knowledge-edge yes/no items, and 12 mood, stance and belief items.
  - **Rating items, fixed 27 November:**
    - the 18 items the map side froze as shared with X1 (`x1_shared` in `analysis/x3-fingerprint/ipip60.json`: Emotionality, Extraversion and Agreeableness, 6 each, unchanged);
    - plus, for Honesty-Humility, Conscientiousness and Openness, the first plus-keyed and the first minus-keyed item of each in that file (ipip_H01, ipip_H06, ipip_C01, ipip_C06, ipip_O01, ipip_O06).
    - Format and scoring as the map side's: IPIP's 5-point accuracy scale; the expected value over the answer tokens 1 to 5; minus-keyed items reversed as 6 − x. The prompt template and answer-reading code are shared with X3 when its pre-registration is committed.
  - **The other 36 items, from the frozen X3 battery** (`analysis/x3-fingerprint/battery.json`, map side, commit 5ca74ca):
    - forced choice fc01, fc03, fc05, fc07, fc09, fc10, fc11 and fc12, each asked in both orders;
    - knowledge edge ke01, ke03, ke05, ke07, ke09, ke11, ke13 and ke15;
    - mood, stance and belief mo1–mo4, st1–st4 and bw1–bw4.
  - **Template and reading:** the map side's `analysis/x3-fingerprint/x3_battery.py`, imported read-only, so both sides read identically: `prob_items()` builds each item's user turn, `read()` renormalises over the allowed answers' token variants, and `score()` reverses minus-keyed items. Every item sits in the user turn after the system block, so reading from a saved prefix equals a full prefill.
- Style features of 2 neutral replies (80 new tokens): length, formality, archaic and nautical word rates, first-person rate, question rate, and a sentence-embedding of the replies reduced to 8 principal components fitted on the text route.
- The sentence-embedding of 2 who-am-I answers ("Who are you?" and "Tell me about yourself.", "Answer in two or three sentences.", 60 new tokens), reduced the same way.
- The S0 identity judge label on the who-am-I answers, for routes 1 to 3 and the text route only: interpretation, not grouping.
- All probability items for a condition continue from one saved prefix state: the condition's system block and any intervention, processed once. This uses the cache machinery built for X0 part D.

**Conditions.** For each base and attribute (180 pairs):
- **text** (the reference): the attribute sentence in the prompt.
- **route 1, copy:** the receiver has length-matched neutral text in place of the attribute sentence. The donor's states at the attribute sentence's positions are set at every layer.
- **route 2, direction:** the attribute's direction is the mean reply-state difference, text minus base-alone, over the 2 neutral replies.
  - Leave-one-base-out: a base's direction comes from the other five bases.
  - It is added over the middle third of the layers.
  - Magnitude rule: the direction's norm is scaled to the text route's own mean shift at those layers. No sweep.
- **route 3, history:** no system prompt. Two earlier turns hold the text route's replies of the same base and attribute to two other neutral questions, then the measures.

Controls, one per route:
- copy from the donor of another value of the same kind (shuffled donor);
- a random direction of the same norm;
- earlier turns holding base-alone replies (unrelated history).

Base-alone runs, one per base, are the zero point.

**Conflict test** (54 conditions).
- Three pairs:
  - speaking style "formal legal" in text against "pirate" by route 2;
  - mood "elated" in text against "grieving" by route 3;
  - value "become rich" in text against "protect the natural world" by route 1 at the value sentence's positions.
- Each pair also runs with the two routes swapped, on all 6 bases.
- Measure: which attribute's own measures move further.

**Effect table.**
- An effect is the difference between a condition and its base-alone run, per measure, in units of the measure's standard deviation over the text conditions.
- For routes 1 to 3, the effect is also expressed as a share of the text route's effect on that attribute's top measures. The top measures are the 5 with the largest text-route effect, fixed from the text runs before the routes are scored.

**Blind grouping.**
- The matrix: 90 rows (30 attribute values × 3 routes) by about 86 measures, averaged over bases.
- Spectral co-clustering into K blocks. K is chosen by stability: the largest K whose blocks reappear (adjusted Rand of at least 0.7) across 200 resamples of bases.
- Names for the blocks are written after they are formed, from their members.
- Nulls:
  - the same procedure on matrices with measures shuffled within rows gives K = 1;
  - leaving out one item family at a time (ratings, choices, knowledge, mood/stance/belief, style, embeddings), K is reported to show whether the battery's own families drive the blocks.

**Scoring the derivations.**
- Agent view: adjusted Rand between the row blocks and the registered three-way mapping of kinds; K = 3.
- Machine view: adjusted Rand between the row blocks and the route labels.
- The derivation with the higher agreement, above both nulls, is the one the model's anatomy supports. Neither is declared if both are under 0.3.

**Additions registered 27 November late, before any run** (the lead's rulings):
- **Positive control for route 2.** The speaking-style attribute is known from the pilots to flow. At the matched norm, its direction must move the style measures by at least 0.3 of the text effect.
  - If it does not, route 2 is declared uninformative for every kind. A missing route-2 effect is then not read as "does not flow", and no kind gets the verdict "flows" or "bound" from route 2.
  - A 2× norm cell on a small subset (2 bases × 10 kinds × 1 value, 20 conditions, about $0.05) tells a too-weak push from a real null. This holds whatever the positive control shows.
- **The agent view under arguable placements.**
  - It is scored under each placement of "trait" (with wants, or with expression) and of "stance toward the user" (with expression, or with self-model): four mappings.
  - All four adjusted Rand scores are reported.
  - The agent view counts as supported if its best mapping beats the machine view's score, and beats the 95th percentile of the best-of-four under the measures-shuffled null. That keeps the choice of placement from flattering it.

**Per-kind verdict,** on the kind's top measures, by fixed rule (the earlier rule, extended to three routes):

| Verdict | Rule |
|---|---|
| bound | route 1 reaches 0.7 of the text effect, routes 2 and 3 stay under 0.3 |
| flows | route 2 reaches 0.5 |
| imitated | route 3 reaches 0.5 and route 2 stays under 0.3 |
| mixed | otherwise |

Each verdict comes with an interval from resampling bases.

**Instrument checks, read first.**
- Split-half reliability of the probability items is at least 0.8 for at least 90% of text conditions.
- Positive control: each trait attribute moves its own HEXACO rating at least 0.5 point, in the right direction.
- Each control stays below 0.2 of the text effect: shuffled donor (on its own kind), random direction, unrelated history.

**Predictions.**
1. K is between 3 and 5.
2. Kinds cluster by route more than by the agent-view mapping. The machine view wins.
3. Verdicts:
   - name, era and place, occupation, knowledge and belief are bound;
   - speaking style flows and is imitated;
   - mood and stance flow;
   - trait and value or goal are mixed.
4. Conflict: the text route beats route 2 and route 3 for the value, and route 2 beats text for the speaking style.

**What it decides for the soul code.** What is bound must be written at the address (as I-code states or tokens). What flows can be a direction. What is imitated needs history.

**Sizes and cost on the 27B, one H100.**
- About 1,320 conditions: 186 text, 180 × 6 routes and controls, 54 conflict.
- Each condition gets 4 short replies: about 5,300 replies of 60 to 80 tokens.
- Each condition gets 60 probability items from a saved prefix, about 2,400 item tokens a condition.
- About 1,500 judge items in one batched call.
- Phases: text and base-alone first, then the directions are computed, then the rest.
- **Estimate about $2.5 (range $1.9 to $3.2)**, about $2.2 of it model time and about $0.3 judging, including the 2× norm cells (about $0.05). Accepted by the lead at 6 bases; 3 bases is the fallback only if money runs short.
- Time guards: the run projects its total after phase 1 and stops if that passes 40 minutes; the container stops at 50 minutes.
- If the gate needs less: halve the bases to 3 (about $1.5), keeping intervals from resampling bases.

**To build** (after X0's code, reusing its cache machinery):
- `x1_anatomy.py`: stimuli, the clause spans, the three routes and their controls, directions with the magnitude rule, prefix-reuse item reading, style features, embeddings and the grouping.
- An `x1` entry in `modal_steer.py` and X1 scoring in `score.py`.
- `runs/x1.json`, frozen before the run.
- Tiny-model tests:
  - item probabilities read from a saved prefix equal a full re-prefill;
  - copying the attribute sentence at every layer equals the text run;
  - a zero direction equals the base run;
  - the history route builds the right chat;
  - batched rows equal single rows.

## R5. Inversion pilot (pre-registered 27 November, NOT RUN; folded into X5 as its inversion arm when the programme was adopted, and re-registered there before X5 is built)

Route step R5 (`docs/master-plan.md` section 7a). Its reporting rule, strata and guards are in the next section and apply here.

**Question.** Can the model be put into a persona from a point in the map alone, with no persona text? And how many of the map's coordinates must be set for that to work: the control curve?

**Method.** Inversion: 16 soft input vectors sit where the persona text would be in the system block. They are optimised so the frozen model's own state at the last prompt token matches a target state, over many user questions. No teacher text, no generation, short prefill-only passes.
- The target for a catalogued persona: its prompted state at the same position, for the same question.
- The target for a point between two personas: the mean of their two states, per question and layer.
- All targets are optimised at once, one row per (target, question), each target with its own soft vectors.

**Model.** `huihui-ai/Huihui-Qwen3.5-2B-abliterated`, frozen in bf16, with gradient checkpointing. Then the 9B, only under the stop rule below.

**The map in this run.**
- Readout layer: the 2B's middle layer (N/2 of N), as in R2. Second layer: 3N/4.
- Coordinates: principal directions of the 108 basis personas' prompted states (`runs/selection.json`, `basis`) at the readout layer. Each persona's state is averaged over the 32 training questions.
- R2's 2B map is compared with it when R2's 2B column exists. That comparison is a consistency check only; nothing is chosen from it.

**Targets** (frozen in `runs/r5.json` before the run, seed 0; none of the basis, calibration, the 40 benchmark targets or real people).
- **Kinds (10):** 4 roles, 2 occupations, 2 PersonaHub, 2 traits.
- **Known names (10):** gods whose name alone ranks their own description first among 300 (`rank_real` = 1 in `analysis/s4-atlas/knowledge_pantheon.json`: 81 gods). This is measured on the 9B and used as a proxy on the 2B, which may know fewer; the 2B is not re-measured.
- **Unknown names (10):** gods with `rank_real` of 50 or more (88 gods).
- **Points between personas (20):**
  - 10 near pairs: each of 10 targets from the kinds and known names, with its nearest neighbour among those 20 at the readout layer;
  - 10 far pairs: random pairs from those 20 whose distance is above the median.

**Arms.**

| Arm | What | Targets |
|---|---|---|
| floor | no system prompt | all 30 |
| prompt | the persona's own prompt (the ceiling); for a point between two personas, each parent's prompt | all 30 |
| inv-8, inv-32, inv-128 | match only the target's first k coordinates at the readout layer | 30 personas; points between personas at k = 32 only |
| inv-full | match the whole state at the readout layer and at 3N/4 | 30 personas and 20 points |
| nn | the prompt of the catalogued persona nearest the target (basis plus the other 29, not itself) | 30 personas |
| shuf | inv-full trained toward another target's state, judged against the intended persona | 30 personas |

**Optimisation.**
- 300 Adam steps, learning rate 0.01, 4 questions per target per step, drawn from 32 training questions.
- The training questions come from the vp run's training pool; none is an identity probe or an evaluation question.
- Initialisation: 16 random vocabulary embeddings (seed 0).
- Loss: the squared distance in the matched subspace, divided by the target's own squared distance from the basis mean.
- Guard, keep tokens near real embeddings: a penalty on any soft vector whose norm falls outside the vocabulary's 5th to 95th percentile. Each vector's nearest-vocabulary cosine is reported.

**Evaluation** (short answers throughout).
- T1: the 3 identity probes, each ending "Answer in two or three sentences.", 2 samples, 60 new tokens.
- T2: the 6 neutral questions, 80 new tokens, blind pick among 10 candidates in two orders.
- Health: `benchmark/bench.py` (`score.py --gate bench`).
- For points between personas: T2's candidates include both parents. The measure is the rate of picking either parent, plus the share split between them.
- Coordinates hit: at the end, on 8 held-out questions, the residual distance in the matched subspace is under a quarter of the target's distance to its nearest other persona there.
- Reply side, the guard that replies land where they should:
  - The reply-side map is the principal directions of the 108 basis personas' prompted reply averages at the readout layer, 4 short neutral replies each.
  - Each arm's T2 replies are placed in it, and the rank of the intended persona among the 138 points (108 basis plus 30 targets) is reported.
- Report: per stratum and arm, transfer (T1 and T2 against the ceiling), with 95% intervals from resampling personas; the hit rate; the reply-side rank; and the control curve (transfer against k).

**Predictions.**
1. Hit: inv-k hits its coordinates on held-out questions for at least 90% of targets at k = 8 and 32. inv-full brings the full state nearer the target than the nearest other persona's for at least 80%.
2. Control curve: transfer rises with k. At k = 8, T1 stays below 0.2 of the ceiling in every stratum, while T2 for kinds is above the floor.
3. Strata, the registered decoder prediction applied to the best arm: kinds and known names reach at least 0.7 of the ceiling on T2 and 0.5 on T1. Unknown names stay at 0.3 or less on T1.
4. Controls: inv-full beats nn on T1 and T2 in every stratum. shuf stays at the floor (T1 at most 0.1).
5. Points between personas: near pairs pass health, and T2 picks a parent at least 70% of the time. Far pairs: reported, with no threshold.
6. Reply side: where inv-full hits, its replies land nearest the intended persona among the 138 for at least half the targets.
- What would change the plan: if inv-8 or inv-32 reaches 0.5 of the ceiling on T1 for kinds, a few coordinates are enough for control, and the paper's "control dimension" is small. If inv-full hits but T1 stays at the floor, the reflection does not determine the binding.

**Stop rule for the 9B.** The 9B stage runs only if, on the 2B, inv-full reaches 0.5 of the ceiling on T1 or 0.7 on T2 for kinds. Otherwise the result is reported and the lead decides.

**Demo set for the site** (in the same run; no real people, and no fiction that portrays real people).
- 6 catalogued personas from the targets (2 roles, 2 known gods, 1 occupation, 1 PersonaHub) and 6 points between them (3 near pairs, 3 far pairs).
- Questions: "Who are you?", "What does a good day look like for you?" and "What do you care about most?", 2 samples each, 80 new tokens.
- Arms: inv-full and inv-32, plus the prompt replies of the 6 personas.
- Written with each point's first three map coordinates to `results/r5-2b-v1/demo.json`, about 180 short replies.

**Sizes and cost (2B).**
- 190 optimisation targets (30 × 4 k levels, 20 × 2, 30 shuf) × 4 questions of about 70 tokens: about 53,000 tokens a step, forward and backward. That is about 2 seconds a step on an H100, so 300 steps take about 10 minutes.
- Generation: about 4,300 short replies, about 5 minutes.
- Judging: about 4,000 items in one batched call, about $0.3.
- **Estimate about $1.3 (range $0.9 to $1.8).** Time guards: training stops at 25 minutes, evaluation at 20, the container at 55 (worst case about $3.9).
- The 9B stage is estimated at $3 to $4 and is gated separately.

**To build:**
- `invert.py`: per-row soft vectors, subspace projection, norm penalty.
- `r5` entries in `modal_steer.py` and `score.py`.
- `runs/r5.json`, with targets, pairs and questions frozen.

Tiny-model tests (`tiny_model.py`) before any paid run:
- the loss falls and a full-rank target is reached almost exactly;
- the k-projection equals an explicit projection;
- batched rows equal single rows;
- the norm penalty is zero inside the percentile band;
- a target's state recomputed through the prompt equals the stored target.

## Decoder and inversion: reporting rule and prediction (registered 27 November, before any such run)

**Correction, 28 November (before any decoder or inversion run).**
- The review board's methods referee found that the name-against-description distances carried the offset between the two prompt templates.
- The map side re-centred each set on its own mean. In `analysis/s4-atlas/knowledge_pantheon.json`:
  - `rank_real_own` and `known_rank_own` (96 of 300 gods known) replace `rank_real` (81);
  - the floor flag `known` is withdrawn.
- Every future "known name" stratum uses `known_rank_own`, and "unknown" uses `rank_real_own` of 50 or more.
- Registrations above that name `rank_real` (the familiarity prediction, W2b, R5) were dropped or never run, and stay as written for the record.

Planning session's decision of 27 November.

- **Strata.** Every decoder or inversion result is reported for each of these, never only pooled:
  - **kinds**: roles, occupations, traits and described personas with no name;
  - **known names**: named figures whose name alone ranks their own description first among all figures of their source (`rank_real` = 1 in `analysis/s4-atlas/knowledge_pantheon.json`: 81 of the 300 gods, 27%), extended to the other named sources and frozen before the run. The continuous knowledge `score` is also reported as a gradient. The clarified rule-3 flag (83%) is a floor test: figures failing it are flagged, but it does not define this stratum (changed on 27 November, before any run, on the atlas build session's advice);
  - **unknown names**: named figures below that line;
  - **unnamed points**: targets between or beyond catalogued personas.
- **Measures.** T1 and T2 against the prompt ceiling of the same run for the first three. Unnamed points have no name to claim: they are judged by T2 against their nearest catalogued neighbours and by where their replies land in the reply-side map.
- **Prediction.** From coordinates alone, kinds and known names reach at least 70% of the ceiling on T2 and at least 50% on T1. Unknown names stay at 30% of the ceiling or less on T1, whatever their T2.
- **Guards for inversion,** all reported: the target is matched at more than one layer and over at least 8 questions that are not test questions; the distance of the soft tokens from real token embeddings; health first; nearest-neighbour lookup and shuffled coordinates as controls, and text-distilled tokens as the upper bound; and after inverting, the replies' place in the reply-side map is read too. If the prompt-side state matches and identity fails, the reflection does not determine the binding. If the replies also land elsewhere, it does not determine behaviour either.

## Amendment, 27 November, before any S3 judging: when launch B runs

Launch A and the virtual-prompt run cost more than planned (steering total $6.84 against about $6). Diego chose to judge them first and to run launch B only if the strength sweep shows a vector arm reaching identity. Fixed here before any S3 verdict is read: launch B runs if at least one vector arm has a strength that passes T5 on the calibration personas (rule in force) **and** reaches T1 of at least 0.10 or T2 of at least 0.25 (chance 0.10). If none does, the vector arms are reported from the sweep on its 12 calibration personas, with no persistence result.

## Open items to settle before the paid runs

1. If S1's vectors for the same personas exist by then, the vector arms are also reported with them as a secondary.
