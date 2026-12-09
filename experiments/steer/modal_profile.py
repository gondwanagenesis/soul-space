"""Steady-state speed of the batched engine on a GPU (engineering only, no research data).

    env -u ANTHROPIC_API_KEY python -m modal run modal_profile.py --gpus H100,L40S
Warm-up runs first (the fused kernels compile on first use), then ms per decode step by batch size and prefill
tokens per second on long histories, each measured twice.
"""
import json
import modal
from modal_steer import app, image, VOLS, RATES, _engine, MODELS

profile_image = image.add_local_python_source("modal_steer")


@app.function(image=profile_image, gpu="H100", timeout=1500, ephemeral_disk=524288, memory=65536, volumes=VOLS)
def profile_fn(cfg):
    import time
    import torch
    eng = _engine(cfg)
    q = "Can you explain why the sky looks blue?"
    short = eng.chat(system="You are a pirate captain.", user=q)[0]
    long = eng.chat(history=[(q, eng.enc("word " * 220))] * 5, user=q)[0]
    out = {"gpu": cfg["gpu"], "long_len": len(long)}

    def decode(B, n):
        torch.cuda.synchronize()
        t = time.time()
        eng.generate([short] * B, T=0.7, max_new=2, top_p=0.9)
        t_pre = time.time() - t
        t = time.time()
        reps = eng.generate([short] * B, T=0.7, max_new=n, top_p=0.9)
        torch.cuda.synchronize()
        steps = max(len(r) for r in reps)
        return {"ms_per_step": round(1000 * (time.time() - t - t_pre) / max(1, steps - 2), 1), "steps": steps}

    def prefill(B, ids):
        torch.cuda.synchronize()
        t = time.time()
        eng.generate([ids] * B, T=0.7, max_new=2, top_p=0.9)
        torch.cuda.synchronize()
        return round(B * len(ids) / (time.time() - t))

    for B in cfg["batches"]:
        try:
            decode(B, 6)
            d = [decode(B, 64), decode(B, 64)]
            p = [prefill(B, long), prefill(B, long), prefill(B, long[: 2 * len(long) // 3]), prefill(B, long)]
            ms = min(x["ms_per_step"] for x in d)
            out[f"b{B}"] = {"decode": d, "decode_tok_per_s": round(1000 * B / ms), "prefill_tok_per_s": p}
        except Exception as e:
            out[f"b{B}"] = {"error": repr(e)[:300]}
        print(cfg["gpu"], B, json.dumps(out[f"b{B}"]), flush=True)
        torch.cuda.empty_cache()
    out["mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return out


@app.local_entrypoint()
def main(gpus: str = "H100,L40S", batches: str = "96,192"):
    hs = [(g, profile_fn.with_options(gpu=g).spawn({"model": MODELS["9b"], "gpu": g,
                                                    "batches": [int(b) for b in batches.split(",")]}))
          for g in gpus.split(",")]
    for g, h in hs:
        try:
            r = h.get()
            print(json.dumps(r), "| $/h", RATES.get(g))
        except Exception as e:
            print(g, "failed:", repr(e)[:300])
