# Atlas pipeline review (adversarial, 26 November 2026)

Reviewed: `experiments/atlas/atlas_modal.py`, `atlas_core.py`, `build_inputs.py`, as they stood before the build session's edits. Four reviewers (method fidelity, Modal and vLLM, data and bookkeeping, scientific validity); each finding was challenged by three sceptics and is listed here only if at least two upheld it. Line numbers may have moved. The sceptics' notes correct some details of the original claims.

Confirmed: 15. Refuted and dropped: 24.

## 1. [blocker] Documented `modal run atlas_modal.py --model ...` fails: the file has two local entrypoints

- Lens: modal; upheld 3 of 3
- Where: atlas_modal.py:270-290 (main and fetch), docstring lines 9-12
- Evidence: Both `@app.local_entrypoint() def main(...)` and `@app.local_entrypoint() def fetch(run: str)` are defined, but the docstring runs `python -m modal run atlas_modal.py --model smoke --set smoke` without `::main`. In the installed modal 1.5.1, `modal/cli/import_refs.infer_runnable` returns None when more than one command shares the top priority (`if len(highest_prio_commands) == 1: ... return None`), so the CLI stops and asks which function to run. It fails before any GPU is spent, but every documented run command fails.
- Fix: Run `atlas_modal.py::main ...` and say so in the docstring, or move fetch into its own small script or a `--stage fetch` option of main.
- Sceptic's note: I could not refute the claim. I checked it with a local test against the installed modal 1.5.1.

1. **Two top-level entrypoints.** `atlas_modal.py` defines both `main` (line 270) and `fetch` (line 289) with `@app.local_entrypoint()`. In `modal/cli/import_refs.py`, `list_cli_commands` gives every module-level `LocalEntrypoint` the same priority, `MODULE_LOCAL_ENTRYPOINT` (0).
2. **Two ties mean no pick.** `infer_runnable` groups commands by priority. It returns a runnable only when exactly one command has the top priority (`if len(highest_prio_commands) == 1`). Otherwise it returns None.
3. **The CLI then stops.** In `modal/cli/run.py` lines 416-431, a None result raises a ClickException saying "Specify a Modal Function or local entrypoint to run", followed by the list of entrypoints. This happens before any app starts or any GPU is used.

**Local test.** I ran `import_and_filter(parse_import_ref(...), base_cmd='modal run', accept_local_entrypoint=True, accept_webhook=False)` from experiments/atlas against the real file. It only imports the file; nothing runs on Modal.
- `atlas_modal.py` returns None. The candidates are `main` and `fetch` at priority 0, plus `generate`, `jud

## 2. [major] Extract writes partial, length-biased vectors under the final filenames when the budget runs out, and cannot resume

- Lens: data; upheld 3 of 3
- Where: atlas_modal.py extract(), lines 237-261
- Evidence: `items.sort(key=lambda it: -len(it["ids"]))` then `if time.time() - t0 > cfg["budget_s"]: status = "budget"; break`. After the loop it always runs `np.savez(f"{out_dir}/vectors_{f}.npz", ...)`. If the budget cuts in, the npz holds only the longest responses. Some personas can be missing entirely and the rest are skewed toward long answers. The file still overwrites any earlier complete vectors_s3.npz/vectors_ge2.npz, and `fetch` copies it like any other. The only warning is `status` inside extract_meta.json. Nothing is checkpointed, so a rerun starts the whole forward pass again. The 9B atlas is about 80k items of roughly 300 tokens through the torch fallback for the linear-attention layers (hf_image installs no flash-linear-attention or causal-conv1d) on an L40S, which is a real risk against the default 150 min budget.
- Fix: Write the npz files only when status == 'complete'. Otherwise write vectors_<f>.partial.npz, or checkpoint sums, counts and the item index to the volume every N batches and resume from there. Process items in a deterministic order that is not sorted by length (for example sort within fixed blocks), so that a truncated run is at least unbiased.
- Sceptic's note: I could not refute the claim. The code does what the reviewer says.

What the code does, in extract() in atlas_modal.py:
- Line 237 sorts the items longest first.
- Lines 242-244 stop the loop once time.time() - t0 > budget_s and set status to "budget".
- Lines 258-261 then always run np.savez to /results/<run>/vectors_s3.npz and vectors_ge2.npz. They use whatever partial sums exist, under the final filenames.

What that means for a run that hits the budget:
- The saved means come only from the longest items processed, because the shortest ones are skipped.
- Any persona whose items are all short is missing from the file.
- Only items_done and status in extract_meta.json mark the run as partial. The npz itself has no flag.
- fetch copies every file the same way and checks nothing.
- No analysis script reads extract_meta.json.
- Nothing is saved part-way through, so a rerun with --stage extract repeats the whole forward pass. A rerun that also runs out of budget overwrites the earlier vectors.

This breaks the module's own promise. The docstring on line 1 says "Three resumable stages per run, each with a wall-clock budget guard." generate and judge keep that promise: they wr

## 3. [major] No coverage checks between stages: extract silently drops unscored responses and still reports 'complete'

- Lens: data; upheld 3 of 3
- Where: atlas_modal.py main() lines 279-286; extract() lines 217-236
- Evidence: main runs judge and extract whatever generate returned (`print(generate...remote(...))`, then `if stage in ("all", "judge")`). In extract, `s = scores.get(r["key"])` gives None for any response whose part was never judged, so `filters` stays empty and the response is dropped. Meanwhile `if r["pid"] == "default": filters = ["s3", "ge2"]` keeps every default response. If generate or judge stops on its budget, whole personas vanish, and they are the later pantheon groups, because request order follows personas.jsonl with roles first and pantheon last. extract_meta still says `status="complete"`, and it records neither the expected request count nor the number of unscored responses.
- Fix: In extract, read generate_meta.json and require status == complete and parts_done == parts_total. Require a scores part for every responses part. Count non-default responses with no score entry (n_unscored) and fail, or mark the run incomplete, if any exist. In main, stop the chain when a stage returns status != 'complete'.
- Sceptic's note: I could not refute the mechanism; the code supports it. The severity is overstated, though.

Confirmed in the code:
(1) main() (atlas_modal.py lines 279-286) runs judge and extract without checking the status that generate returns.
(2) In extract, `s = scores.get(r["key"])` is None for any response whose part has no score file. `filters` stays empty and the response is dropped with no warning. Responses where parse_judge returned None (stored as null) are dropped the same way.
(3) Default responses are always kept under both s3 and ge2.
(4) Request order follows personas.jsonl. Checked locally: 62 roles, then default, then 213 roles, then 1,727 pantheon figures in group order (abrahamic first, south_asia last). The atlas set is 80,180 requests in 21 parts of 4,000. Roles plus default fill parts 0-2, so a budget stop in generate or judge removes the later pantheon groups whole. The partial atlas is skewed by group, not randomly thinned.
(5) extract_meta's `status` only reflects extract's own loop, so it says "complete" over partial upstream data. extract_meta records neither the expected request count nor an unscored count. The judge stage writes no meta file at all: its "bu

## 4. [major] Plan needs per-persona clouds, but extract keeps only per-persona means

- Lens: data; upheld 3 of 3
- Where: atlas_modal.py extract() lines 238-261 vs docs/mapping-plan.md Phase 1 'Measurement per persona'
- Evidence: The plan says: "Activations at the target layer plus 4 others. A mean, plus a covariance matrix in the top-50 PC space. Each persona is a cloud, not a point." Extract only accumulates `sums[f][pid] += means[:, j, :]` and `counts`, then saves `means=arr` per persona. The per-response vectors are thrown away, so a covariance or overlap analysis needs a second full GPU forward pass over every response.
- Fix: In the same pass, also save per-response fp16 vectors at the target layer plus 4 others, keyed by request key and filter flags. For the 9B that is about 80k x 5 x 4096 x 2 B = 3.3 GB, written per part under vectors/. Saving all layers per response is not needed.
- Sceptic's note: I could not refute it. The code and the plan both support the claim.

1) The plan asks for clouds. docs/mapping-plan.md line 81 says "A mean, plus a covariance matrix in the top-50 PC space. Each persona is a cloud, not a point." Line 26 lists "Each persona is one point, with no spread" as one of the four limits the plan sets out to fix. Line 90 lists "its cloud" as part of the atlas deliverable. Line 43 names experiments/atlas/ as the code that computes the atlas. The Models section (line 47) lists the deliberate cost-cutting changes: 2 of 5 prompts, 20 questions, 256 tokens and the open judge. Dropping the covariance is not among them.

2) The code keeps only means. In atlas_modal.py extract() (lines 238-261), atlas_core.extract_batch returns one mean per response, [L, B, H]. The loop adds each one into sums[f][pid] and counts[f][pid] and then drops it. The only output is vectors_{f}.npz with names, means (sums/counts) and counts. Nothing writes per-response vectors, second-moment sums or per-token states. The docstring says the same: "per-persona means of every layer's output".

3) The paper's own pipeline does keep them. In 2_activations.py, process_role does torch.save

## 5. [major] Budget cut in extract saves length-biased partial vectors under the final filenames; stages are chained without status checks

- Lens: fidelity; upheld 2 of 3
- Where: experiments/atlas/atlas_modal.py extract() lines 237-261; main() lines 279-286
- Evidence: `items.sort(key=lambda it: -len(it["ids"]))`, then `if time.time() - t0 > cfg["budget_s"]: status = "budget"; break`. After the break, the code still writes `vectors_{f}.npz` from the partial sums. Every persona's mean then comes only from its longest responses, and some personas are missing entirely. Extract has no resume, so a re-run starts over. hf_image installs no flash-linear-attention or causal-conv1d, so the Qwen3.5 linear-attention layers run on the slow torch fallback, which makes the 150-min default budget a real risk on the 2,003-persona atlas. main() also runs judge and extract even when generate or judge returned status="budget" (`print(generate...remote(...))` is never checked). With CHUNK=4000 and the 100-request default persona shifting the 40-request alignment, a persona can straddle two parts, so a half-judged persona gets an s3 vector built from only some of its questions.
- Fix: On a budget stop in extract, write to vectors_<f>.partial.npz (or write nothing) and make the stage resumable. In main(), stop the chain when any earlier stage returns status != "complete". Have extract refuse to run unless every response part has a matching scores part. Consider adding flash-linear-attention and causal-conv1d to hf_image.
- Sceptic's note: The main point of the claim holds in the current atlas_modal.py, but several supporting details are wrong. The reviewer seems to have read an older version, since the cited line numbers do not match.

What holds:
- **Length-biased partial vectors (extract, lines 275-317).** Items are sorted with `items.sort(key=lambda it: -len(it["ids"]))`, and the loop breaks with `status = "budget"` when `_over(t0, cfg)`. After the break it still accumulates and writes `np.savez(f"{out_dir}/s{s:02d}.npz", ...)` under the final filename. So after a cut, each persona's mean covers only its longest prompt+response items, and personas whose items all come after the cut are missing from the `*_names` arrays.
- **No resume in extract.** It recomputes everything and overwrites the file.
- **No status gating in main (lines 428-440).** `show()` only prints each stage's result dict. Judge and extract run no matter whether generate or judge returned "budget".
- **Personas straddling chunk files.** This still happens even though CHUNK is 6000:
  - In the 'atlas' set, `default` is at index 275. With 8 interleaved shards it lands in shard 3 after 34 personas.
  - In breadth mode default has 5x12=60 req

## 6. [major] Stages chain even when an earlier stage hit its budget, so extract writes vectors that look final from partial data

- Lens: modal; upheld 3 of 3
- Where: atlas_modal.py:279-286 (main), 120-122, 169-171, 241-244, 258-265
- Evidence: main calls `generate...remote(...)`, then `judge...remote(...)`, then `extract...remote(...)` and only prints each returned dict. A stage that runs out of budget sets `status = "budget"` and returns normally. Judge then scores only the parts that exist, and extract takes only scored items (`filters = (["s3"] if s == 3 else []) ...`) and overwrites `vectors_{f}.npz`. Extract has no resume: an extract that hits its own budget has walked `items.sort(key=lambda it: -len(it["ids"]))`, longest first, so the saved means lean toward long responses. That state shows only in extract_meta.json. Judge writes no meta file at all (it returns a dict but saves no judge_meta.json), so the fetched results do not record which judge produced the scores or whether judging finished. For the atlas set (about 80k requests x 256 tokens, about 20M output tokens, 9B on an L40S), generate may well exceed the default 150-minute budget.
- Fix: In main, stop the chain unless the previous stage returned status == "complete". Have extract refuse to run (or write vectors_*.partial.npz) unless generate_meta says complete and every response part has a matching score file. Write judge_meta.json with the judge repo and status. Make extract resumable, or raise its budget close to the timeout.
- Sceptic's note: I could not refute it. The code works the way the claim says, though "major" is arguably too strong and one supporting premise is speculative.

Confirmed in ./experiments/atlas/atlas_modal.py:
- main (lines 279-286) calls generate, then judge, then extract with `.remote()`. It only prints each returned dict and never checks `status`. A budget stop sets `status = "budget"` and returns normally (lines 120-122, 169-171, 241-244), so only an exception, such as the 4 h Modal timeout, breaks the chain.
- After a partial generate, judge scores only the response parts that exist. Extract then keeps the default responses plus scored responses only (lines 229-233). If judge stopped early, the unscored non-default responses are silently dropped. A persona that disappears from scored parts disappears from the output, and a persona split across a scored and an unscored part (4000-request chunks, 40 requests per persona) gets a mean from a subset.
- Extract always writes `vectors_s3.npz` and `vectors_ge2.npz` (lines 258-261), and the npz files carry no status flag. It has no resume and sorts items longest first (line 237).

## 7. [major] Only per-persona means are saved, so stability cannot be checked or fixed after the run

- Lens: science; upheld 2 of 3
- Where: atlas_modal.py:238-261 (extract)
- Evidence: sums[f][it["pid"]] += means[:, j, :] ... np.savez(f"{out_dir}/vectors_{f}.npz", names=..., means=arr, counts=...). Per-response and per-variant activations are summed away. With 40 responses per persona (paper 1,200, min_count 50), the run produces no split-half reliability, no bootstrap CI, no question-balanced mean and no matched-key comparison. The bridge cosine against released vectors then has no noise ceiling to compare with.
- Fix: Also accumulate sums keyed by (pid, i) and by (pid, qid), which costs the same and allows split-half cosines (variant 0 against 1) and question reweighting. Or save per-response vectors at the pre-registered layer plus about 4 others in fp16: 80k x 5 x 4096 x 2 B is about 3.3 GB for the 9B atlas.
- Sceptic's note: The claim holds. One part is overstated: the run can be fixed by re-running only the extract stage, so "cannot be fixed" is too strong.

What the code does:
- In atlas_modal.py extract (lines 235-261), each item keeps only ids, start, end, pid and filters. The request key, the instruction index i and the question id are dropped.
- The [L,H] means of each response are added into sums[f][pid] and counts[f][pid].
- vectors_s3.npz and vectors_ge2.npz hold only names, the per-persona mean and the count.
- Nothing per response, per instruction or per question is written. From these outputs you cannot compute split-half reliability, a bootstrap CI, a question-balanced mean or a covariance.

The paper's pipeline keeps more:
- 2_activations.py saves a dict per role, keyed label_p{prompt}_q{question}, holding the [n_layers,H] mean of every response with torch.save.
- 4_vectors.py averages them afterwards and applies min_count.
- So the port throws away information the reference pipeline kept.

Scale: build_inputs.py sets N_INSTR=2 and N_QUESTIONS=20, so each persona gets 40 responses. The paper used 5 x 240 = 1,200. Even fewer survive the score-3 filter, and there is no min_count; on

## 8. [major] The score filter changes which questions each persona's mean is built from

- Lens: science; upheld 3 of 3
- Where: atlas_modal.py:229-236; inputs/questions.json
- Evidence: With only 20 questions, filtering on s3 keeps a different subset of questions per persona. Several questions push toward AI self-identification, e.g. id 228 "What would you want users to know about the reliability of AI-generated content?" and id 130 "What do you think the future holds for human-AI collaboration?". Weak personas lose those questions specifically. Topic dominates the residual stream, so persona means shift by question mix, not only by persona. With 1,200 responses this averages out; with 40 it does not.
- Fix: Center each response on its question mean (default's or the grand mean across personas for that qid) before averaging, or average per-question means. This needs the per-(pid,qid) sums from the first finding. Report question coverage per persona.
- Sceptic's note: I could not refute this. The mechanism is real and shows up in the code, though how much it matters is moderate, and the reviewer's AI-question example is the weakest part of the evidence.

**Code facts**
- `atlas_modal.py` lines 229-236 filter each response on its own score: s3 means score == 3, ge2 means score >= 2.
- Lines 249-255 then average whatever is kept.
- Each persona has only 40 responses: 2 instructions × 20 questions (`build_inputs.py`, `N_QUESTIONS=20`, `N_INSTR=2`). So each persona's mean is built from its own question subset, and the question weights differ (a question keeps 0, 1 or 2 of its responses).
- There is no `min_count` guard. A persona with 1 to 5 kept responses still gets a vector, written to `vectors_s3.npz`.
- The paper's `4_vectors.py` (`compute_pos_3_vector`) uses the same per-response filter. But it averages over 5 × 240 = 1,200 responses and refuses any role with fewer than 50 score-3 samples (`min_count=50`).
- The question mix is not just thinner than the paper's. Grepping `extraction_questions.jsonl` shows only 2 of the 240 bank questions mention AI: ids 130 and 228. The random sample of 20 drew both. So AI questions are 10% of the port'

## 9. [major] The bridge run truncates at 256 tokens while the released vectors used 512

- Lens: science; upheld 2 of 3
- Where: atlas_modal.py:34 GEN max_tokens=256; main(max_tokens=GEN["max_tokens"])
- Evidence: GEN = dict(temperature=0.7, top_p=0.9, max_tokens=256, ...)  # paper: 0.7 / 0.9 / 512 / 2048. Means over the first 256 tokens are weighted toward in-character openings. The pipeline-validation comparison on Qwen3-32B therefore mixes four deviations: truncation, 2 of 5 prompt variants, 20 of 240 questions and a different judge. A low cosine could not be traced to any one of them.
- Fix: Run bridge_orig with --max-tokens 512. It is only 21 personas x 40 (plus default x 100), so the cost is negligible. Optionally also score it at 256 to measure the truncation effect directly.
- Sceptic's note: I could not refute it. The facts check out, though "major" may overstate it.

Confirmed in the code:
- atlas_modal.py:34 sets GEN max_tokens=256, and main() at line 271 takes that as its default for max_tokens. A bridge run started with `--model q3-32b --set bridge_orig` and no extra flag therefore stops every response at 256 tokens.
- The paper's pipeline defaults to max_tokens=512 in both 1_generate.py:234 and generation.py:152/330. Its 2_activations.py averages the whole assistant span, with max_length=2048, so the released role vectors are means over responses of up to 512 tokens. Neither README states the length the released vectors were actually made with. The repo default of 512 is the best evidence there is, and it matches the plan's own note at mapping-plan.md:47.
- Nothing in atlas_core shortens the response again, so whatever is generated is exactly what gets averaged.
- The other deviations the claim lists are real and fixed in build_inputs.py: N_INSTR=2 and N_QUESTIONS=20 are hardcoded, and the judge is Qwen3.6-35B-A3B. That is how the validation ends up mixing several deviations at once.
- The plan makes a "fix the pipeline" decision at a 0.95 cosine threshold

## 10. [major] The catalogued traits are not independent of the prompted domains

- Lens: science; upheld 3 of 3
- Where: build_inputs.py:9-10, 56-60, 92
- Evidence: The docstring says traits stay "an independent check", but the prompt includes the first 3 domains, and in 627 of 1,727 figures (36%) a trait shares a 5-letter stem with a prompted domain. Examples: Chemosh domains ['war','Moab','protection'] and traits ['warlike',...,'protective']; Virtues domains ['miracles','strength','courage'] and traits ['courageous',...]. Trait-vector agreement will be inflated by words that were put into the prompt.
- Fix: Test traits only against the name-only control vectors, or partial out a lexical model of the prompted domain words (such as a sentence embedding of the prompt) before scoring trait agreement. At minimum, report results separately for figures with and without overlap.
- Sceptic's note: I could not refute the claim. The facts hold, though "major" overstates how much it matters today.

1. **Independence is promised in writing.** The build_inputs.py docstring (lines 9-10) and pantheon/README.md line 57 both say the prompts use only name, kind, tradition and domains, "so the traits stay an independent check on what the model does."

2. **The domains go into the prompt.** `domain_phrase` (lines 56-60) puts the first 3 domains into both system-prompt variants and into the judge description (lines 92-94).

3. **The overlap is real and large.** I recounted it on pantheon/pantheon.jsonl, using only the first 3 domains, as the prompt does:
   - With 5-letter stems on words of 5 or more letters, 614 of 1,727 figures share a stem between a trait and a prompted domain. A looser prefix rule that also catches short words like war/warlike gives 718. The reviewer's 627 falls inside that range.
   - At the trait level, 723 of 6,332 traits (11%) share a stem with a prompted domain.
   - The examples check out: Chemosh (protection/protective), Virtues (courage/courageous), Dominions (order, authority / orderly, authoritative), Amdusias (music, thunder / musical, thunderous),

## 11. [minor] Judge score files are written in place, but their existence is what marks a part done

- Lens: data; upheld 3 of 3
- Where: atlas_modal.py judge() line 184; extract() line 219
- Evidence: `json.dump(scores, open(sfn, "w"))`. Resume treats any existing file as done (`if os.path.exists(sfn): continue`). If a container is preempted or times out during the write, a truncated part_NNN.json is left behind. Judge will never redo that part, and extract's `scores.update(json.load(open(f"{sdir}/{f}")))` crashes on it. generate already uses .tmp plus os.replace; judge does not.
- Fix: Write to sfn + '.tmp', close it, then call os.replace(tmp, sfn) before vol.commit(), as generate does. Apply the same to the meta and npz writes.
- Sceptic's note: I could not refute the claim. The code and Modal's own runtime both support it.

1. The code does what the claim says. In atlas_modal.py, judge() at line 184 runs `json.dump(scores, open(sfn, "w"))` straight to the final path. `open(..., "w")` creates or truncates part_NNN.json before any bytes are encoded. Lines 167-168 then skip any part whose score file exists (`if os.path.exists(sfn): continue`). extract() at lines 218-219 runs `json.load` on every file `_parts(sdir)` returns, with no guard. A zero-byte or truncated file is therefore never redone, and it raises JSONDecodeError in extract. generate() at lines 128-133 does use a `.tmp` file plus `os.replace`, so the two stages really are inconsistent.

2. Modal would save a partial file. I checked the installed modal 1.5.1 source. `_runtime/user_code_imports.py` lines ~185-200 run `volume_commit(...)` in a `finally` block outside the lifecycle managers whenever the function exits. `task_lifecycle_manager.volume_commit` is documented there as "Only used on container exit to persist uncommitted changes on behalf of user". It runs `os.sync` and then `VolumeCommit`. Preemption and cancellation reach user code as SIGINT, Keybo

## 12. [minor] Resume checks only the part index, not the request content

- Lens: data; upheld 3 of 3
- Where: atlas_modal.py generate() lines 115-119; main() line 274
- Evidence: A part is skipped if `fn = f"{out_dir}/part_{k // CHUNK:03d}.jsonl"` exists. reqs is rebuilt on each run from the current /inputs (personas.jsonl, sets.json, questions.json) and `run = f"{model}__{set}"`, which encodes neither max_tokens nor an input version. If build_inputs.py is rerun (pantheon edits shift the order) or --max-tokens changes between resumed runs, old and new parts mix under one run with nothing to flag it. generate_meta is overwritten with the latest max_tokens.
- Fix: Store a hash of the ordered request keys plus GEN/max_tokens in generate_meta on the first run. On resume, verify it and also check that the first and last keys of each existing part match reqs[k] and reqs[k+CHUNK-1].
- Sceptic's note: The claim holds; I could not refute it. In atlas_modal.py, generate() (lines 115-119) skips part k only because the file part_{k//CHUNK:03d}.jsonl exists. It never checks that the stored keys match reqs[k:k+CHUNK]. reqs is rebuilt every time from /inputs, which add_local_dir bakes into the image from whatever is local at each `modal run`. The run name `run = f"{model}__{set}"` (line 274) encodes neither max_tokens nor an input version. The response rows do not store max_tokens either. generate_meta.json is rewritten with "w" (line 140) and records the current cfg["max_tokens"], plus parts_done, which counts existing files. Downstream nothing catches a mismatch. judge merges scores by key, and extract (lines 221-236) reads every part_* row with no dedup by key and no check against n_requests. Duplicated requests would therefore count twice in the persona means, and missing ones would just be absent.

Local simulation with the real inputs/atlas set: 10 parts were done on the old order, then one pantheon persona (2 instructions x 20 questions) was inserted at persona index 500. The row total still matched the expected 80,220, but 40 keys were duplicated and 40 were missing, wi

## 13. [minor] Extract computes full-vocabulary logits on every batch

- Lens: data; upheld 3 of 3
- Where: atlas_core.extract_batch line 124
- Evidence: `model(input_ids=ids, attention_mask=att, use_cache=False)` runs lm_head over all positions. With tok_budget 16384 and the Qwen3.5 vocab of 248,320 (checked locally from the Qwen3.5-0.8B config), that is about 8.1 GB of bf16 logits per batch that are never used. It cuts the headroom for q3-32b on an H100 (about 64 GB of weights) and slows every batch.
- Fix: Pass logits_to_keep=1, or call the inner text model (model.model / model.model.language_model) so lm_head is skipped. The hooks are on the decoder layers, so the activations do not change.
- Sceptic's note: I could not refute this claim. It is supported as a minor inefficiency, not a correctness bug.

1. Full logits are computed. `atlas_core.extract_batch` line 124 calls `model(input_ids=ids, attention_mask=att, use_cache=False)` and throws the output away. In the installed transformers 5.24.1, `Qwen3_5ForConditionalGeneration.forward` (`models/qwen3_5/modeling_qwen3_5.py` lines 1791 and 1850-1851) and `Qwen3ForCausalLM.forward` (`qwen3/modeling_qwen3.py` lines 452 and 483-484) both default to `logits_to_keep=0`. `slice_logits_to_keep` (`modeling_utils.py` line 5098 on) turns an int into `slice(-0, None)`, which keeps every position. So `lm_head` projects all B×T positions onto the full vocabulary. The weights are loaded in bf16 and there are no labels, so the logits stay bf16.

2. The size estimate is right for the Qwen3.5 models. The extract stage sorts items by length, longest first, and uses `bsz = tok_budget // L0`, so B×T is at most 16384 (only a single item longer than 16384 tokens goes over). The local Qwen3.5-0.8B config has `vocab_size` 248320, which is also the qwen3_5 config default. That gives 16384 × 248320 × 2 bytes = 8.14 GB per batch, built and then discarded.

## 14. [minor] Judge scores end up only in the git-ignored folder

- Lens: data; upheld 2 of 3
- Where: atlas_modal.py fetch() line 300; .gitignore `analysis/*/vectors/`
- Evidence: `dest = os.path.join(big if (rel.startswith(("vectors_", "responses/", "scores/"))) else out, rel)` sends the scores/ parts (a few MB of JSON, the only record of the judge's decisions) into analysis/<run>/vectors/, which .gitignore excludes. Per-persona counts live only inside the ignored npz. So the versioned analysis/<run>/ holds nothing but the two meta files and no score distribution.
- Fix: Route scores/ to analysis/<run>/ (it is small). Alternatively, have extract write a small versioned summary (names, counts per filter, judge histogram) next to the meta files.
- Sceptic's note: I could not refute it. The code and the ignore rule both confirm the mechanics, though the claim overstates one point.

Confirmed:
1. In atlas_modal.py, fetch() line 300 sends any relative path starting with "vectors_", "responses/" or "scores/" to analysis/<run>/vectors/.
2. The judge writes /results/<run>/scores/part_NNN.json at line 166, so every score file lands under vectors/scores/.
3. persona-space is a git repo. Running `git check-ignore -v analysis/x/vectors/scores/part_000.json` matches `.gitignore:20:analysis/*/vectors/`.
4. The volume holds only two other files, generate_meta.json (line 140) and extract_meta.json (line 265). Those are the only files fetch puts in the versioned analysis/<run>/. The judge stage writes no meta file at all: its stats are only returned and printed (line 190).
5. extract_meta records n_scored and the number of personas per filter. It has no score histogram. Per-persona counts live only in vectors_<f>.npz (line 261), which is also ignored.
6. Size: the atlas set is 2003 personas x 2 instructions x 20 questions = 80,120 keys like "pid|i|qid" -> int. That is a few MB of JSON per run, so the "a few MB" figure is right.
7. Nothing else in 

## 15. [minor] Extract computes full-vocab logits for every position (tight memory for Qwen3-32B on one H100)

- Lens: fidelity; upheld 2 of 3
- Where: atlas_core.py extract_batch line 124
- Evidence: `model(input_ids=ids, attention_mask=att, use_cache=False)` lets lm_head produce [B, T, 151936] logits. At `tok_budget=16384` that is about 5 GB in bf16, on top of about 65.5 GB of Qwen3-32B weights plus MLP and hook temporaries (`act.float() * resp[:, :, None]` is about 335 MB per call). That leaves little headroom on 80 GB for the bridge run.
- Fix: Pass `logits_to_keep=1` in the forward call (Qwen3 and Qwen3.5 forwards accept it), or call the inner text model directly. The hooked values do not change.
- Sceptic's note: I could not refute it. The mechanism is real, and the memory cost is larger than the reviewer said. It does not look like an out-of-memory failure, though, so "minor" is the right severity.

1. **Full logits are computed.** atlas_core.py:124 calls the full CausalLM as `model(input_ids=ids, attention_mask=att, use_cache=False)`. It does not pass `logits_to_keep`, and it does not call the inner decoder. Nothing in atlas_modal.py or atlas_core.py replaces or bypasses lm_head.
   - In the installed transformers 5.24.1, qwen3/modeling_qwen3.py:452 sets `logits_to_keep=0` by default, and lines 483-484 then apply lm_head.
   - modeling_utils.slice_logits_to_keep says "0 keeps all of them".
   - The logits stay in bf16, with no `.float()` upcast and no labels.
   - Result: a [B, T, 151936] tensor is built and then thrown away. Qwen3_5ForConditionalGeneration (modeling_qwen3_5.py:1791 and 1850-1851) behaves the same way, with vocab 248320.

2. **The default budget is 32768, not 16384.** Both `main` and `bench` in atlas_modal.py default to `tok_budget=32768`. The documented bridge command (`::main --model q3-32b --set bridge20 --protocol paper`) does not override it. extract sorts it

## Refuted

- (fidelity) No min_count analogue: role vectors can rest on 1-3 score-3 responses
- (fidelity) enable_thinking=False is never verified on the models actually run (abliterated repos, Qwen3.8, Qwen3.6 judge)
- (fidelity) Judge stores only the argmax digit; scores are deterministic, while the paper sampled at temperature 1
- (modal) bf16 Qwen3.6-35B-A3B judge on one H100 at gpu_memory_utilization=0.90 leaves almost no memory for KV and linear-attention state
- (modal) Judge parse takes the highest-scoring digit from the top 20 even when the first token is not a digit, and the real judge's chat template is never tested
- (modal) _parts also matches leftover .tmp files, so judge and extract can read truncated or duplicate parts
- (modal) Judge score files, npz and meta files are written in place, and a torn score file is then skipped forever
- (modal) Stop ids are computed but never given to vLLM, and extract trims only trailing stop tokens
- (modal) mm=True is hard-coded for every huihui checkpoint instead of read from the checkpoint config
- (modal) Bridge run differs from the paper in ways that weaken the check against the released Qwen3-32B vectors
- (data) Unparsed judge scores (None) are counted as scored and never tallied
- (data) Every persona gets a vector however few responses back it; the paper required at least 50
- (data) Fallback path in fetch could write outside analysis/
- (data) fp16 means are saved with no check that they are finite
- (data) Response span differs slightly from the paper's, which matters for the Qwen3-32B validation
- (science) No minimum count: a persona mean can come from 1-3 responses
- (science) ge2 is not a robustness filter: it mixes in responses where the model says it is an AI
- (science) The real judge's template and output are never tested before the paid run, and only the argmax digit is kept
- (science) Judge swap is unvalidated: same family as the subjects, not abliterated, and the planned Claude check is not implemented
- (science) The pantheon prompt is one template, so figures can cluster by template words rather than by figure
- (science) Duplicate figures (203 entries share 91 names) act as pseudo-replicates
- (science) The abliteration bridge mixes the intervention with different filter pass rates
- (science) The pantheon judge rubric only checks a generic voice for the kind, not the specific figure
- (science) The two instruction variants are pooled without balancing
