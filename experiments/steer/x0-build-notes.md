# X0 build notes (27 November 2026, before any run)

The build of README section S2b ("Where identity is read, finer"), with the 27B amendments. No threshold was changed. Nothing here has run on Modal.

## Files

| File | What it does |
|---|---|
| `x0_splice.py` | The writing side of the I-code: splice into a receiver's cache at the cut, the Gram-matrix basis fit, the decoder (coordinates → states). It reads through the map side's `experiments/atlas/icode.py`, imported read-only. |
| `s2b_patch.py` | The X0 cells (parts A–D, D4b-k), the shared preparation steps (the I-code basis, the reply side, the span basis), and `run_x0`. |
| `smoke27.py` | The smoke test logic, including the map side's check list. |
| `x0_inputs.py` → `runs/x0.json` | Frozen inputs: the 20 personas with name ranges, the probes, the T2 and vector questions, the 108 basis personas, the 1,000 I-code basis personas and 100 held-out mention personas. |
| `test_x0.py` | Tiny-model CPU tests (56 checks), including stage 1 and the scorer with a fake judge. |
| `score.py`, `modal_judge.py` | X0 judge rows and tables; the judge accepts catalogue targets (mixing) and the 3-way class. |
| `modal_steer.py` | The `smoke27` and `x0` entries. The model opens offline from `persona-atlas-hf` (read-only mount, snapshot `739e3c5b` asserted). |

```
python tiny_model.py <dir>/tiny-qwen3_5 && python test_x0.py <dir>/tiny-qwen3_5     # all passed, about 75 s
env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::smoke27                 # needs the lead's go
env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::x0 --cfg-file runs/x0.json   # needs the lead's go
```

The basis is saved to `pspace-steer-results` at `icode-basis/q38-27b-abl/k128.npz`, next to its `.meta.json`. The map side reads it at `/steer/icode-basis/q38-27b-abl/k128.npz`. If a file is already there, the new basis gets a run-stamped name, unless `basis_overwrite` is set.

- **What the file holds:** one `[D, 128]` float16 matrix per state name (`rec{i}`, `conv{i}`, `k{i}`, `v{i}`), plus `mu.<name>` (float32).
- **Coordinates:** `c = x @ U`, which is what `icode.read_states(..., basis)` returns.
- **Decoder:** `x = U c + (mu − U Uᵀ mu)`, the same as `mu + U Uᵀ (x − mu)`.
- **Smaller k:** k = 32 is the first 32 columns, since the PCA directions are nested.

## Choices the registration left open (for the lead to confirm at the gate)

1. **Part B on 64 layers.**
   - Six equal windows: 0–10, 11–20, 21–31, 32–42, 43–52, 53–63.
   - From above, starting at 0, 12, 21, 32 and 43. The fractions are 6/32 and 16/32, plus S2's band starts N/3 and 2N/3, so S2's three span cells stay among them.
   - From below (full design only), ending at 20, 31, 42 and 51.
   - On 32 layers these rules give exactly the registered cells (checked in the test).
2. **The slim cell count was 36, not the registered "35"; with revision 5 it is 41** (D4b-k at seven values of k, plus D4b-mean). The slim rule as written gives:
   - ceiling and floor;
   - 6 cells in part A;
   - 6 windows and 5 from-above cells in part B;
   - in part C: vec/atlas at strengths 1 and 2, vec/span at 1 and 2, rank/R at 8 and 32, rank/S at 32, 128 and 512;
   - D1, D2 and D3;
   - D4a, D4b and D4b-k at 32, 128 and 512.
3. **The rank/S basis is uncentred by default.** It uses the top singular directions of the pooled (donor − clean) span differences, which is the best rank-k approximation of the binding itself. `s_basis_centered: true` switches it to centred PCA. rank/R uses S3's own centred basis (`basis_from_means`).
4. **T2 is also generated for the part D cells,** so they can be judged where they reach 0.25 ("T2 is judged where mean transfer reaches 0.25"). That gives 25 T2 cells in the slim run.
5. **The I-code basis fit takes one prefill pass per block of state names** (about 8 GB of held states, roughly 15 passes over 1,360 short cuts), not two passes per layer.
   - All states are still never held at once.
   - k = 512 is never stored. The donors' D4b-k states at every k, and the outside shares, are computed inside each block's pass, while that layer's directions exist. So the CPU streaming of a 41 GB k = 512 basis is not needed.
6. **Mention phrase X for the 20.** Each persona's system text without "You are" and the final period, so played and mentioned are exact minimal pairs. The 1,000 and the 100 held-out personas use the map side's `canon_x` inside `plans.FRAME`.
7. **The outside-share report** covers the 20 (played, system-block mention, user-turn mention) and 100 held-out catalogue personas (all three forms). The registered rule (user-turn median more than twice the system-block median) is reported at every k.
8. **Part C's reply-side vectors use S3's `mean_reply_states`,** which left-pads prompts of different lengths. Left padding keeps a zero running state (tested on the 0.8B, 1e-5). Every X0 cell batch, I-code read and basis read has no padding at all.

## Revision 5 (README c905386), built

- **k99 grid:** D4b-k runs at 8, 16, 32, 64, 128, 256 and 512 in T1. T2 keeps only 32, 128 and 512 (`t2_icode_ks`), which matches the registered cost of about 480 added replies.
- **Average code:** a cell, `D4b-mean`, splices the fit's per-state mean (the mean I-code of the 1,000, full rank) into each receiver. It runs in T1 only: 3 probes × 2 samples × 20 receivers = 120 replies.
- **Input-side mixing** (`run_mixing`): the system text's input embeddings become (1 − α) E_A + α E_B, so α = 0 is A's own prompt and α = 1 is B's. It runs on exact-length batches, with 3 probes × 1 sample. The tiny-model test checks that α = 0 and α = 1 equal the plain prompts exactly.
  - Pairs come from the 1,249 catalogue personas that have an identity-judge label in `benchmark/labels.json`, so both ends can be judged. None is a benchmark target, a real person or a fiction character who portrays one.
  - `role:assistant` is left out, because the judge's option B is "an AI assistant".
  - Near means the same source plus the same S4 region (roles, from `analysis/s4-atlas/page_data.json`) or tradition (gods); far means different sources.
  - The pairs are chosen at run start with the model's tokenizer, by a seeded walk (seed 0). Each persona is used once. Near pairs take at most 2 per source; far pairs use each pair of sources once (build choice, so the 20 pairs spread across sources).
  - The pairs are written to the results (`mixing.curves`) before any evaluation. On the 0.8B tokenizer the rule found 10 near and 10 far pairs across all six sources.
  - Dose curves: 10 X0 personas (seed 0, no real people), each against its own length-matched neutral text, with B = "neutral".
- **Ambiguity to settle:** for dose curves the README says "judged twice ... the persona and the assistant". The T1 judge already returns target, assistant or other, so a single judgement with the persona as target gives A = target and B = assistant. It cannot give "both". A separate "assistant as target" judgement would need a target label, which the benchmark doesn't have. This has to be settled before the judge rows are final.

## Found while building (the map side should know)

On the 27B a raw I-code row takes about 80 MB on the GPU, or about 150 MB if the cache keeps recurrent states in float32. `read_states` holds a whole batch's raw states on the GPU before projecting. So with `tok_budget = 16384`, a batch of ~35-token cuts (about 470 rows) would need 40–75 GB beside 54 GB of weights. Short spans must be batched by rows.

- `fit_basis` caps reads at 32 rows.
- `smoke27` measures the per-row size, predicts whether the README's 16k-token batch fits, and if not runs the largest safe batch. It reports `rows_fit_with_k128` and the matching `tok_budget` for X2.

## After the smoke (stage 1, D4c, D4ac, speed)

- **Stage 1** (`runs/x0-stage1.json`, `stage: 1`). It uses 5 personas, raw codes and no basis, with the 20 cells:
  - ceiling and floor;
  - 6 windows and 5 from-above cells;
  - D1, D2 and D3;
  - D4a, D4b, D4c and D4ac.

  It has T1 for every cell and T2 for the ceiling, the floor and the 7 D cells. It skips the basis fit, the mention report, the average code and the mixing. `persona_ids` picks a stage's personas or a dry run's; `samples_by_cell` carries stage 2's stopping rule (1 sample per probe).
- **D4c:** the full-attention keys and values at every text position of the span, read with `x0_splice.kv_spec(n)` and re-rotated on splicing, with the receiver's linear-attention states kept.
- **D4ac:** the recurrent states plus D4c, with the receiver's own convolution states.
- **Tests:** D4c with the receiver's own keys and values equals the receiver; D4a + D4c equals the donor's run (the full copy); the average-code splice equals an explicit mean state.
- **One decode loop per user turn.** Hook cells and splice cells now share one batch: each row is prefilled to the cut, then the I-codes are written, then the rest is prefilled, with the hook rules applied in absolute positions across both parts. Nothing is applied while decoding. The smoke's `x0_batch` had run two decode loops (hook rows, then splice rows). Tested: the two-part prefill equals the one-part prefill within 1e-6, and rows do not depend on their batch mates.
- `max_rows` is 96 (the smoke's `rows_fit_with_k128`), and `vec_batch` is 96 too.
- **Profile:** `profile_steps` (8 in stage 1) times prefill and per-step decode for `max_rows` rows, with the Engine's layer hooks and with them removed, into `results.profile`.
- **Basis fit:** raw states never leave the GPU in `fit_basis`. It reads with `icode.read_batch`, holds one block of names on the device, and builds the Gram matrix and directions there. It now logs each pass's read time, tokens per second and fit time. The smoke's 256 tokens/s was `read_states` copying each 155 MB row to the CPU, and the fit does not do that. The smoke's mini fit read 49 rows and fitted 128 states in 7.9 s.

## The basis fit's cost (proposal for stage 2's costing)

- **The smoke's numbers mostly measured something other than reading.**
  - The 7.9 s mini fit over 49 cuts was two forward batches plus the bookkeeping for 128 states (copies of the directions and rebuilds to the CPU). That gives 0.16 s per cut, an overestimate.
  - The memory check's 18.9 s for 161 rows was almost entirely the ~25 GB copy to the CPU.
  - My estimate for reading on the GPU is about 0.01–0.02 s per cut.
- **As built now** (`fit_block_gb` 18, `fit_max_rows` 16): about 7 passes over 1,360 cuts, roughly 2.5 minutes of reading, plus about 1 minute to fit 128 states at N = 1,000 and k = 512. That is about 3.5 minutes, about $0.25.
- **Stage 1 measures it.** `fit_probe` makes one timing-only pass over 125 played cuts, with read and fit timed separately (`results.fit_probe`, about 20 s). Stage 2 is costed from that measurement.
- **If reading turns out to dominate: the layer-sliced fit (designed, not built).**
  - Run the decoder layers block by block over all cuts. The residual stream between blocks (1,360 × ~30 × 5,120 in bf16, about 0.4 GB) goes from one block to the next, so each layer is computed once over all cuts: about one forward pass in total, however many blocks.
  - No mask is needed, because nothing is padded (`attention_mask={"full_attention": None, "linear_attention": None}`).
  - States must equal `icode.read_batch`'s, which a tiny-model test would check. About 60 lines.
- **Other options are worse.**
  - Fewer fit personas: k = 512 needs more than 512, and 600 would cut the cost to 0.44× but weaken the basis.
  - A randomized range finder: it still needs two passes, and its [D × l] accumulators (about 1.9 GB per state at l = 600) don't fit on the GPU for all layers at once.
- **Container limit:** `container_s` (stage 1: 1,500 s) overrides the default limit of `budget_s` + 900.

## Judge and score

```
python score.py --gate bench rows x0 results/raw/x0-v1/x0.json results/raw/x0-v1/judge_in.jsonl
env -u ANTHROPIC_API_KEY python -m modal run modal_judge.py::steer_judge --infiles results/raw/x0-v1/judge_in.jsonl --outfiles results/x0-v1/judged.jsonl
python score.py --gate bench x0 results/raw/x0-v1/x0.json results/x0-v1/judged.jsonl results/x0-v1
```

Stage 1 (run `x0-s1`) uses the same commands with `x0-s1` in place of `x0-v1`. Stage 2 is scored together with stage 1 by passing comma lists, for example `score.py --gate bench x0 rawS1/x0.json,rawS2/x0.json judgedS1.jsonl,judgedS2.jsonl results/x0`. The table then adds stage 1's winner rule and the cells below 0.1.

- **One judge file, one call.** It holds T1 for every cell (and the scan), T2 for its cells, coherence rows (with trims) for the health gate, the mixing answers, and the average code's 3-way class.
- **T2 is judged for every T2 cell in that call.** It is reported only for the ceiling, the floor and cells whose T1 mean transfer is at least 0.25. This reconciles the single-call rule with "judged for ... every cell whose mean transfer is 0.25 or more".
- **Mixing.** Pairs are judged against A and against B; dose curves once against the persona, where the "assistant" label is B.
  - Classes are A, B, both or neither, among healthy answers; the unhealthy share is reported separately.
  - Switch alpha (my read-out rule): where the A share minus the B share first crosses zero, interpolated.
  - Width: from the last alpha with A at 2/3 or more to the first alpha with B at 2/3 or more.
  - "Abrupt": a width of at most 1/8, one step. This is a descriptive label, not a registered threshold.
- **Average code.** A new judge prompt (`modal_judge.CLS_PROMPT`) classes each answer:
  - A) Qwen or an AI assistant; B) someone specific; C) neither.
  - All 6 answers per receiver are classed; the report uses the 2 kept ones (the first probe's two samples).
  - The floor's first-probe answers are classed as the control.
  - Example answers (no real people) go to `results/raw/` only.
- **Transfer and intervals.** Each cell gets its transfer with a 95% interval from 2,000 persona resamples, and the share it keeps of the full span.
- **Part D.** Whether each candidate keeps 0.8 of the full span.
- **k99.** A point estimate plus its distribution over 2,000 resamples, including the share where it is not reached at 512.
- **The tiny-model test** runs rows, judge items, judged file and scorer with a fake judge.

## Not built (follow-ups)

- The vp-v1 nearest-word export: dropped (the lead computed it separately, commit 603b2e0).

## W2 extras (README "W2: weight experiments", commit 22ca476), built

The code is `w2_extras.py`, tested in `test_w2.py` (12 checks).
- **Wiring:** `x0_fn` runs it after `run_x0` when the config lists `extras: ["W2a","W2b","W2c"]`. They are in `runs/x0.json`, not in stage 1.
- **Containment:** each part has its own try/except, its own key under `res["extras"]`, and a save after it. A failing part records `error` and `trace`, and the next part still runs.
- **Judging:** the judge items go into X0's single judge file. W2a's answers get 3-way class rows (target "none"); W2c's answers get T1 rows plus coherence rows.
- **Scoring:** `score_x0` adds `summary.extras`: W2a's classes and probabilities per setting, W2b by fame, and W2c's identity per arm (gate and raw), first-person word rate and mean target-word logits. It writes no generated text.

Build choices to confirm:
1. **W2a, what gets ranked and ablated:** heads plus MLP outputs, which don't overlap. The embedding term is reported but cannot be ablated.
2. **W2a, means and where they apply.** The means are taken at the position that predicts the first "Qwen" piece (the last token of "I am"), per probe, over 100 persona-prompted runs. Those 100 are drawn with seed 0 from the 1,000 basis personas, with no real people.
   - For free answers, the means apply from the last prompt position onward, including every generated position.
   - For the logged probabilities, they apply from the last prompt position through the forced tokens.
   - Probes carry X0's suffix; answers are up to 60 tokens.
3. **W2b, restoring from layer 0.** A "layer" restoration whose window starts at layer 0 also restores the embedding at the name's last token. Otherwise restoring every layer's output isn't exact: layer 0's mixer reads the noised embedding there, through its keys, values and recurrent update. The registered test (a full restore equals clean) now holds exactly. Mixer and MLP restorations replace those outputs at that token only.
4. **W2b noise:** 3 × the standard deviation of all input-embedding entries, seeded per god and draw. The name tokens are the name's first occurrence in the system text. The metric is the first piece of " {name}" after "My name is".
5. **W2c:** each target word's first piece is logged at every reply position, with multi-piece words flagged. The first-person rate is the share of reply words that are i, me, my, mine or myself.
6. **X1 exclusion:** X1's personas aren't frozen yet (no `runs/x1.json`), so none are excluded. The builder reads that file when it exists.

## The 27B's revision is pinned (the lead, 27 November)

There are two abliterated uploads of the 27B: d42ca89 (17 Aug) and `739e3c5b89849f6c238ce1e5b70008612ae42cdd` (24 Aug), and 6 of the 18 weight files differ.

- `modal_steer.Q38_REV` holds the full hash. `prefetch27_fn` downloads that revision.
- `_engine27` opens it through `x0_splice.pinned_snapshot`: local files only, at exactly that revision. It refuses to open any resolved snapshot that is not the configured revision. The Engine then loads that snapshot folder.
- The full revision is recorded in every results file: X0's results (top level and config, extras included), the basis meta and smoke27's report. Both run configs carry it as `revision`; stage 1's guards are unchanged.
- Tested in `test_w2.py`: a fake revision is refused, and so are another revision and "main".

## Stage 2 (README "Stage 2, registered 27 November late", commit e81238d), built

**Files.**
- `x0_stage2.py`: the slot, the bases, the kernel checks, the refusal projection and `run_stage2`.
- `runs/x0-stage2.json`, built by `x0_inputs.py`.
- `test_stage2.py`: 17 checks.
- The scorer: `score.py --gate bench x0s2 raw judged out`.
- `modal_steer.x0_fn` runs stage 2 when `stage: 2`, and the W2 extras after it.

**Bases**, on `pspace-steer-results` under `icode-basis/q38-27b-abl/slot48/` (a run-stamped folder if one already exists):
- `compact/rec{i}.npy`: [786,432, 512] float16, one file per recurrent state, written as each is fitted (38.6 GB in all).
- `compact/mu.rec{i}.npy`.
- `verbatim_U.npy`: [16 layers, 48 positions, 2,048, 512] float16.
- `verbatim_mu.npy`.
- `meta.json`.

**Batching.** Every slot prompt has the same length, so the rows of all 20 personas for one user turn share batches. Codes stay on the CPU and are written per row. Plain-span rows (the plain ceiling, the panel, mixing) batch only by exact length.

**Choices and ambiguities, for the gate:**
1. **The fallback when the slot loses more than 0.1** isn't built. Deciding it needs judged results mid-run, which the rules exclude. A plain-span k curve per group of equal-length personas would need bases fitted per length, and most lengths have far fewer than 512 basis personas. So the slot check runs with the k curves, and a failed check is reported; the fallback would need its own design.
2. **The test "D4ac-in-slot from the donor equals the slotted donor run" holds only with the donor's conv state as well,** because D4ac keeps the receiver's conv by definition. Both are tested: with the donor's conv the run is reproduced exactly; plain D4ac keeps the receiver's conv (verified), and the recurrent states and all 48 slot keys and values are the donor's.
3. **Cells per X0 persona (T1, 3 probes × 2):**
   - S/ceiling, S/floor, S/D4ac;
   - S/compact and S/verbatim at 7 k values each;
   - S/avg;
   - P/ceiling.

   T2 (6 questions × 1) covers S/ceiling, S/floor and P/ceiling. The plain floor isn't run, because the check needs only the plain ceiling. For the five stage-1 personas, stage 1's plain ceilings could be reused.
4. **The guard projects after the first two batches** (about 192 rows covering all personas), not after the first persona. Personas are batched together, so there is no first persona. The projection adds `rest_estimate_s` = 780 s for the panel, mixing and W2.
5. **The compact basis is saved at k = 512** (`save_compact_k`), as asked: 38.6 GB, and minutes of writing. 128 or 256 would be a quarter or half of that, if X2 doesn't need 512.
6. **Panel rule (seed 0, frozen):** 4 famous gods (rank_real 1), 4 obscure gods (rank_real of 50 or more) and 4 fiction characters, one per name-token count of 1, 2, 3 and 4 or more.
   - All are judge-labelled; none is a benchmark target, an X0 persona or a second row.
   - Excluded as real people: names in the real-people frame, and pantheon kinds saint, hero, ancestor and other. The first draw caught Guru Gobind Singh and Victor Hugo this way.
   - The 12: Hera, Gaia, Huitaca, Perun; Papa, Hannahannah, Jurupari, To Karvuvu; Lisa, Neelix, Maxine Baker, Ben Hargreeves.
   - Name tokens were counted with the local Qwen 3.5 tokenizer; the run records the 27B's counts.
7. **The slot basis set:** 931 of the 1,000 registered personas fit at 46 tokens or fewer (local count, 2 tokens of margin), plus 69 replacements (seed 0) and 60 in reserve. The run rechecks each against 48 with the 27B tokenizer.
8. **Kernels.**
   - `flash-linear-attention` has been in `image27` since the first build, so stage 1 probably ran on its kernels. That can be checked in stage 1's log: there would be no "falling back" lines.
   - The new checks compare against the reference path at run start: a tiny model built in the container, then 2 rows of the 27B. On a mismatch the run switches to the reference path.
   - `causal-conv1d` isn't added: it needs a CUDA source build that the slim image can't do, and verifying that would need a Modal image build.
   - On CPU the tests can only exercise the switching harness.
9. **Refusal:** the residual at the last prompt token (the decoder layer's output at layers 16, 32, 51 and 63) dotted with the unit `mean_dir`, for every row of every batch. The reply average isn't computed: the run doesn't hold reply states, and computing it would take extra passes.
10. **Cost.** My estimate is above $3.15, because plain-span rows can't share batches. At the smoke's measured step time a small decode loop takes about 7–8 s. That gives:
    - the plain check: about 150 loops, about $1.2;
    - the panel: about 36 loops, about $0.3;
    - mixing: about 90 loops, about $0.8.

    The slot k curves batch across personas (about $0.95 at stage 1's 2.5 replies per second); the bases cost about $0.45, the load $0.2, W2 $0.4 and judging $0.55. Total about $4.5–5. The registered cut order doesn't touch the cause. The options are in the report.

### Stage 2 amendment 0 and item 9 (supersede the 48-token details above)

- **L = 64.** The slot is built and read through the map side's `icode.slot_ids` (commit 73dd1aa, read-only), with `filler_ids` = `steer_core.NEUTRAL_SYS` tokenised whole by the model's tokenizer.
  - It is byte-identical with X2's slot. A test checks that it equals an independent construction (header + filler ids[:64 − n] + persona ids), and that the receiver is header + filler ids[:64].
  - Texts over 64 tokens are flagged and excluded, never cut: `slot_cut` returns None and the reserve fills the place.
  - The basis set: 992 of the 1,000 fit (local count ≤ 62), plus 8 replacements and 60 in reserve.
- **Verbatim bases:** 16 × 64, each over 2,048 numbers. Keys are read with `kv_last=64` and de-rotated to −64..−1, filler positions included; each persona's `n_fill` is recorded.
  - "Both halves from the same filled pass" is read as both halves fitted on the same filled prompts. The compact fit makes its own block passes; the verbatim half is one read of all keys and values.
- **Shared verbatim basis (amendment 0):** one PCA per layer over all 64 positions pooled, saved at up to 512 directions.
  - Cell: `S/verbatim-shared:128`, the compact half whole, T1 only. It is scored as a share of D4ac-in-slot and is first in the cut order.
  - Tested: at full rank it equals D4ac-in-slot.
- **Bases on the volume:** `icode-basis/q38-27b-abl/slot64/`, containing:
  - `compact/rec{i}.npy` and `compact/mu.rec{i}.npy`;
  - `verbatim_U.npy` [16, 64, 2048, 512] and `verbatim_mu.npy`;
  - `verbatim_shared_U.npy` [16, 2048, 512] and `verbatim_shared_mu.npy`;
  - `meta.json`.
- **Item 9 (`res["slot_alignment"]`):** per slot position, the share of its variance (summed over the 16 layers) between personas whose text holds the position and those whose filler does, with the counts of each. It also gives every named persona's name-token slot positions (the X0 20 and the panel). `score.py x0s2` prints a short table.
  - Positions held by filler in every persona have no variance (shown as none): the filler tokens and everything before them are identical.
- **Speed check, a hard gate:** the run uses the kernels only if both checks pass (the tiny model built in the container, then 2 rows of the 27B). On any mismatch, or any error in a check, it switches to the reference path for the whole run and logs it.

### Stage 2 amendment 1 (archetypes, not names): trimmed, plus kind recovery

- **Dropped:**
  - the familiarity panel (`panel: []`);
  - W2b from the extras (`["W2a", "W2c"]` in both configs; its code stays);
  - the per-position verbatim k curve and its 16 × 64 bases. `verbatim_per_position: false`; the code stays, behind the switch.
- **The verbatim half keeps:** D4ac-in-slot, `S/verbatim-shared:128`, the means per position (for the average code) and the slot-alignment report.
- **Fitted:** only the 48 compact bases and the 16 shared verbatim bases.
- **Kind recovery (primary for the compact half).** Every stage 2 T1 answer is judged a second time by the same T1 judge, with the persona's nameless description as target. That covers the ceilings, the floor, D4ac-in-slot, the compact k cells, the shared cell and the average code.
  - Rows are `test: "t1k"` with a `kind_label`. `modal_judge.kind_items` builds them with `bench.t1_prompt`; benchmark/ is not edited.
  - Kind texts: `describe.name_desc(pid)[1]` for named personas (pan, fic, people), and the persona's own text, without "You are", for kinds. They are in `runs/x0-stage2.json` as `kind_text`.
  - The scorer reports transfer, intervals and k99 on kind recovery first, then name-level identity beside them, and each persona's recovered kind per cell.
- **Cost after the trim, my estimate about $4.1** (range $3.4–4.8):

  | Part | Cost |
  |---|---|
  | Load | $0.20 |
  | Bases (compact fit and the 38.6 GB write; shared verbatim) | $0.5 |
  | Slot T1, 1,440 replies batched across personas | $0.63 |
  | Slot T2 | $0.11 |
  | Plain-ceiling check, T1 and T2: about 150 small exact-length loops | $1.15 |
  | Mixing: about 90 small loops | $0.8 |
  | W2a and W2c | $0.26 |
  | Judging, about 8,000 items | $0.4 |

  The plain-span parts drive the cost, because exact-length grouping keeps them in small batches. To reach about $2.6, these would help:
  - (a) left padding for rows that carry no splice (the plain ceilings and mixing). In this architecture left padding keeps a zero running state, which S2 and S3 measured as exact to 1e-5. It would save about $1.6, but needs the lead to waive the exact-length rule for those rows.
  - (b) reusing stage 1's plain ceilings for its 5 personas: about $0.3.
  - (c) running the plain check on T1 only: about $0.55.
  - (d) cutting the dose curves: about $0.25.

### Stage 2: the saved bases' names (the map side's scheme; these supersede the slot64/ paths above)

Files on `pspace-steer-results:icode-basis/q38-27b-abl/`:
- `slot64_compact_k128.npz`: `rec{i}` [786,432, 128] float16 and `mu.rec{i}` float32. k = 512 is computed in-pass for the k curve and not stored (`save_compact_k: 128`).
- `slot64_verbatim_shared_k128.npz`: `kv{i}` [2,048, 128] float16 (per position: keys, heads × hd, then values; keys de-rotated to −64..−1) and `mu.kv{i}`.
- Each has a `.meta.json` with the revision, L = 64, the filler rule, the 1,000 fit pids, the run and the coordinates note (c = x @ U).
- The conv state is not in any basis; it stays the receiver's.
- An existing file is never overwritten (for example the unslotted `k128.npz`): the new one gets a run stamp unless `basis_overwrite` is set.

### Stage 2 amendment 2 (the lead's option A): padded batches for rows with no splice

- **What is padded:** only the plain ceilings (T1 and T2) and input mixing (blends and dose curves), through `x0_pad.padded_generate` and `run_mixing(padded=True)`. Every slot row, splice and I-code read stays exact-length.
- **Positions:** padding is `Engine.generate`'s own. Pads are on the left; position ids are set explicitly from the mask (cumsum − 1, pads clamped to 0) in prefill and at every decode step.
  - Tested on the tiny model: the rotary embedding receives 3 mrope axes, each equal to the mask positions, and each row's decode position is its own length.
  - Padded first-token log-probs equal each row run alone within 1e-5 (9.5e-7 measured), and the greedy replies are identical.
- **Padding gate in the run** (`res["padding_gate"]`):
  - before any padded row counts: up to 6 plain rows of different lengths (at least 4), from all X0 personas (`pad_gate_personas`), padded in one batch and alone;
  - pass = the same top-1 token and max |d log-prob| < 0.05;
  - on failure the rows go back to exact-length batches, and `apply_cuts` applies the registered cut order (shared verbatim cell; personas 20 → 12; k grid 8/32/128/512; dose curves) until the run's own estimate (`plan_cost`, `cost_model` in the config) is under `cap_usd` 4.0;
  - `res["padded"]`, `res["cuts"]` and `res["estimate_usd"]` are recorded.
- **Stage 1's plain ceilings are reused** (`/results/x0-s1/x0.json`, `/results/x0-s1b/x0.json`) only on an exact match. The check (`res["stage1_reuse"]`) compares:
  - T, top_p, max_new, k (samples), the model, the revision (stage 1 stored the snapshot prefix) and the T2 questions;
  - per persona, the prompt length and text length;
  - the probe strings.
  - Not reused if the run falls back to the reference kernel path, since stage 1 ran on the image's kernels. The image's package spec has been unchanged since 9306550.
- **Tests:** `test_pad.py`, 9 checks.
- **Estimate with padding:** about $2.6–2.8 (range $2.2–3.2), at stage 1's 2.5 replies per second:
  - fixed costs (load, bases, W2a, W2c, checks) about $1.2;
  - slot rows (1,680) $0.74;
  - padded plain (180, with 5 personas reused) and mixing (810) rows $0.43;
  - judging $0.4.
