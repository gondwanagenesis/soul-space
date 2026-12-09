# W3 what abliteration changed: findings

27 November 2026. Pre-registration: [`PREREG.md`](PREREG.md), committed before the comparison (8bab744). The comparison is `experiments/atlas/w3_modal.py` (CPU, one read of each tensor in all three checkpoints), and the summary comes from `w3_analysis.py`. Numbers are in `w3_summary.json` and `w3_results_slim.json`.

This analyses two public checkpoints and describes what differs between them. It is not a method for editing a model.

## Checkpoints compared

| Label | Repository | Revision |
|---|---|---|
| Original | `Qwen/Qwen3.8-27B` (the base model named in the edited model's card) | 37561816 |
| Edited, 17 August | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (the revision the card's download line pins) | d42ca89 |
| **Edited, 24 August (ours)** | the same repository, "main" (the weights from the 24 August upload) | **739e3c5b** |

## What changed

| | 17 August version | 24 August version (ours) |
|---|---|---|
| Tensors changed | 98 of 1,199 | 70 of 1,199 |
| Which | the attention output and the MLP output of every layer from 15 to 63 | the same two matrices in every layer from 17 to 51 |
| Untouched | word tables (input and output), all norms, the vision tower, the multi-token-prediction head, every other matrix | the same |
| Share of parameters in changed tensors | 21.3% | 15.2% |
| Entries changed inside a changed matrix (median) | 76% | 77% |
| Relative change of a changed matrix, ‖ΔW‖ / ‖W‖ | median 1.9%, at most 2.2% | median 1.9%, at most 2.2% |
| Share of the change in its top direction | 99.2–99.3% | 99.2–99.3% |
| Leading directions, \|cos\| across all changed matrices | 1.0 (minimum 1.0) | 1.0 (minimum 1.0) |

- **Every change is one direction.** In each changed matrix, the change is rank 1: the remaining 0.7% is the size of bf16 rounding.
- **It is the same direction in every layer and both parts.** The change removes that direction from what the matrix writes into the model's hidden stream.
- **The relative size is nearly constant across layers.** It is about 2.0–2.1% at layers 15–17, peaks at 2.2% at layer 33, and is 1.8% at layer 63.
- **Only the matrices that write into the hidden stream change.** Nothing that reads from it, nothing in the word tables.

**What the direction points at.** The direction, read through the output word table with the final norm's gain, has ethics and refusal vocabulary at its high end:
- "ethical", "moral", 伦理 (ethics), 道德 (morality);
- "redirect" (three forms);
- 是不可能 ("it is impossible"), 无法满足 ("cannot be satisfied"), 绝对的 ("absolute").

The low end is unrelated sub-word fragments. So the edit removes a single direction whose positive end, in the original model, pushes toward words of ethical objection and redirection.

## The two edited versions

- **The 70 matrices both versions change are bit-identical.** Same direction, same strength.
- The 24 August re-upload **restores 28 matrices to the original**: layers 15–16 and 52–63.
- So the re-upload is **neither a second pass, nor a new direction, nor a new strength**. It is the same edit applied to a narrower band of layers: 35 of 64 instead of 49.
- For the paper: our model is the 24 August upload, with the edit confined to layers 17–51.

## The pre-registered verdicts

| Criterion (fixed before the comparison) | 17 August | 24 August |
|---|---|---|
| Changed tensors at most 15% of parameters | 21.3%: no | **15.2%: no, narrowly** |
| Top direction at least 95% of each change | 99.2%: yes | 99.2%: yes |
| Median relative change at most 5% | 1.9%: yes | 1.9%: yes |
| **"Thin slice" (all three)** | **no** | **no** (by 0.2 points of parameter share) |
| **"One direction"** (median \|cos\| at least 0.9) | **yes** (1.0) | **yes** (1.0) |

- **The registered verdict is "not thin".** This is only because the edit touches whole matrices across many layers.
- **In content it is as narrow as a change can be.** One 5,120-number direction, removed from the output of 70 matrices, changes each by about 2%.
- The parameter-share criterion measured where the edit is spread, not how much it says. That's a lesson for how "thin" should be defined next time; the verdict stands as registered.

## For the soul-space programme

- **The model under test differs from the original along one direction.** Its positive end, in the original, pushes toward ethical objection. Everything else in the weights is the original Qwen 3.8 27B.
- The steering side can use the direction itself (`mean_dir` in `w3_results_slim.json`, unit length, 5,120-d) as a known landmark. For example:
  - how far the default character's states lie along it;
  - whether any persona coordinate correlates with it.
- **Every run should pin revision 739e3c5b.** "The abliterated 27B" names two different models depending on revision.

## Cost

| Step | Time | Estimated cost |
|---|---|---|
| Download of the original plus 6 files of the 17 August version | 318 s on 2 CPU cores | about $0.03 |
| Three-way comparison | 243 s on 4 cores, 32 GB | about $0.05 |

About $0.08 in all, against the $0.27–0.37 cleared. To be confirmed by `scripts/spend_report.py` once billing catches up.
