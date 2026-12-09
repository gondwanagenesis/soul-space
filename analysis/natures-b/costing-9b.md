# Costing: reading the same 1,860 characters on the 9B (no code, no run)

Written 9 December 2026, in case Diego opens a second model. The job is the same stage A read: the same 1,860 characters and 8,240 family prompts, battery version 2, reader v4 at 64 rows, and the in-run sanity and exactness checks. The model would be `huihui-ai/Huihui-Qwen3.5-9B-abliterated`, which is already on the HF volume from the 27 November runs; it needs a revision pin.

## What the 27B run actually cost today (the anchor)

| | 27B, measured |
|---|---|
| Suffix batches | 3,606 (223,324 item reads) |
| Tokens | about 7.8M suffix tokens (padded) plus about 0.49M prefix tokens; 22.9M row-tokens counting the cached prefix each row attends to |
| Time in batches | 1,273 s, so 0.35 s per batch on average |
| Function total | 1,425 s (load about 100 s, prefix forwards about 50 s) |
| Billed | about $1.63 on an H100 ($3.95/h), with about 60 s of container start |

**The 27B read is overhead-bound.** An average batch holds about 2,160 suffix tokens, and its time sits near the fixed cost per forward, not the token cost.

## The 9B

- **Same tokens.** The Qwen 3.5 and 3.8 tokenizers share a vocabulary, so the counts above carry over. This assumes the 9B's chat template matches; check it in the dry run.
- **Compute.** About a third of the 27B's work per token, so about 15,000 tokens/s on an H100 when compute-bound. An average batch then needs about 0.15 s of arithmetic.
- **Fixed cost per forward.** This is the uncertain part. The 9B is narrower and has fewer layers, so it should cost less than the 27B's 0.31 s; take 0.15 to 0.30 s. It sets the time.
- **Memory.** 18 GB of weights, and a much smaller recurrent state per row than the 27B's 155 MB. So 128-row batches fit easily on an H100 or L40S, which halves the number of forwards.

| Plan | GPU | Seconds (start + load + read) | Dollars |
|---|---|---|---|
| As run on the 27B (64 rows) | H100 | 60 + 40 + 560 to 1,130 | **$0.72 to $1.35** |
| 128 rows | H100 | 60 + 40 + 300 to 600 | **$0.44 to $0.77** |
| 64 rows | L40S ($1.95/h; about 2.5× slower arithmetic, so about 0.36 s per batch) | 60 + 60 + 1,350 | about $0.80 |
| 64 or 32 rows | A10G ($1.10/h; 24 GB is tight; about 2,000 tokens/s) | 60 + 60 + 3,900 or more | about $1.25, not advised |

**Best plan: H100 at 128 rows, about $0.45 to $0.80.** A small timing batch would settle where in that range it falls. Under the usual rule (time about 1% first), that batch costs about $0.10, mostly load.

## Caveats

- **The 9B's exactness under reader v4 is unknown.** The in-run check (amendment 4's rule) would decide it on the first shard, as it did for the 27B.
- **Cheaper GPUs may not be available.** L40S and L4 had no capacity in November.
- **Stage B on the 9B costs nothing,** apart from re-fitting the factors on its own data.
