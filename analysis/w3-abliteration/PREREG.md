# W3 what abliteration changed: pre-registration

27 November 2026, written before either checkpoint is compared. This is weight experiment W3 ([`docs/weights-first-look-2026-11-27.md`](../../docs/weights-first-look-2026-11-27.md)), approved by Diego ("Yes, add them"). It analyses two public checkpoints. It describes what was changed; it is not a method for changing a model.

## Checkpoints

- **Edited:** `huihui-ai/Huihui-Qwen3.8-27B-abliterated` at revision 739e3c5b ("main"; the weights come from the upload of 24 August, 075e5f26). This is the checkpoint every programme run uses.
- **Original:** `Qwen/Qwen3.8-27B`, the base model named in the edited model's card (card_data `base_model`).
- **Optional:** the edited model's earlier revision d42ca89 (17 August), which the card's download line pins. 6 of its 18 weight files differ from main. If run, it is compared with main the same way.

## Measures

Every tensor is read from both checkpoints by byte range on CPU.

1. **Which tensors changed.** Exact comparison of the raw bf16 values. For each changed tensor:
   - the share of entries changed;
   - the relative change ‖ΔW‖ / ‖W‖ (Frobenius).
2. **Shape of each change** (matrices only).
   - Randomised SVD of ΔW: the top 16 singular values, from a 32-column sketch with two power iterations.
   - The share of ‖ΔW‖² in the top 1, top 4 and top 16 directions.
   - The leading direction on the side that lives in the model's hidden space (5,120-d).
3. **Is it one direction?** Cosines between the leading hidden-space directions of every pair of changed matrices, by layer and by part.
4. **What it points at.**
   - The leading direction, scaled by the final norm's gain, read through the output word table: the 20 tokens with the highest and the lowest scores.
   - The same for the mean direction across layers.
5. **Profile.** The relative change and the top-1 share by layer (0–63) and by part:
   - attention output (full and linear attention);
   - MLP output;
   - input word table and output word table;
   - norms;
   - everything else.

## What "a thin slice" means (decided before the comparison)

- **The change is thin** if all of these hold:
  - changed tensors are at most 15% of all parameters, counted by tensor size;
  - in each changed matrix the top direction carries at least 95% of ‖ΔW‖²;
  - the median relative change of changed matrices is at most 5%.
- **"One direction"** means the median absolute cosine between changed matrices' leading hidden-space directions is at least 0.9.
- **The expectation** (from how directional ablation is described in the literature):
  - only the matrices that write into the hidden stream change;
  - each by a rank-1 change;
  - with one shared or slowly varying direction.

  This is reported against the data, whichever way it comes out.

## Rules

- Results describe the size and shape of the change, and which words its direction points toward.
- No step-by-step reproduction is given.
- The comparison of the two abliterated revisions, if run, is reported the same way.

## Cost

About $0.05 to download the original into `persona-atlas-hf` (CPU), and about $0.15–0.25 for the comparison (CPU, 8 cores). The optional second comparison adds about $0.07. The lead gates it.
