"""Point -> persona decoder (exploratory; not part of the pre-registered pilot).

A point z in p-space (coordinates on the top-k principal axes of the released Qwen 3 32B role vectors at
layer 32) is turned into a steering vector:
    target(z) = mu + z @ C          (mu = mean role vector, C = k principal axes)
    s(z)      = target(z) - default (the offset from the default Assistant)
and instantiated by adding gain * s(z) to the residual stream at layer 32 for the new tokens. No training.

Round trip: the reply is re-read with steering off (reply + its question only) and projected back onto the
same axes, z_hat = (h - mu_iso) @ C.T, to measure how faithfully a point becomes a persona.
"""
import time
import torch
from valley_pilot import Pilot


def run_decoder(model_path, cfg, log=print, save=None):
    t_start = cfg.get("t0") or time.time()
    budget = lambda: time.time() - t_start > cfg.get("budget_s", 1e9)
    dtype = getattr(torch, cfg.get("dtype", "bfloat16"))
    p = Pilot(model_path, cfg["layer"], cfg["layer"], device=cfg.get("device", "cuda"), dtype=dtype, seed=cfg.get("seed", 7),
              log=log, think=True)
    mu = torch.tensor(cfg["mu"], dtype=torch.float32)
    C = torch.tensor(cfg["comps"], dtype=torch.float32)          # k x d
    dflt = torch.tensor(cfg["default"], dtype=torch.float32)
    out = {"points": [], "cfg": {k: v for k, v in cfg.items() if k not in ("mu", "comps", "default", "points")}}
    # anchor for the round trip: re-read of unsteered default replies, so z_hat is measured from the same reading
    base = []
    for q in cfg["prompts"]:
        for _ in range(cfg.get("n_base", 4)):
            o = p.turn(p.new_cache(None), q, cfg["T"], cfg["max_new"], None)
            base.append(o["h_iso"].float().cpu())
    mu_iso_def = torch.stack(base).mean(0)
    z_def = ((dflt - mu) @ C.T)                                  # where the default sits in z coordinates
    out["z_default"] = [round(float(v), 4) for v in z_def]

    def save_now():
        out["tokens_generated"] = p.tokens_generated
        out["seconds"] = round(time.time() - t_start, 1)
        if save is not None:
            try:
                save(out)
            except Exception as e:
                log(f"save failed: {e}")

    for i, pt in enumerate(cfg["points"]):
        if budget():
            log("budget reached; stopping decoder"); break
        z = torch.tensor(pt["z"], dtype=torch.float32)
        s = (mu + z @ C) - dflt
        rec = {"name": pt["name"], "kind": pt["kind"], "z": pt["z"], "samples": []}
        for gain in cfg["gains"]:
            vec = p.as_vec(s)
            for q in cfg["prompts"]:
                o = p.turn(p.new_cache(None), q, cfg["T"], cfg["max_new"], None, gain, vec)
                # round trip: same reading as the unsteered default anchor, shifted to the default's z
                zh = ((o["h_iso"].float().cpu() - mu_iso_def) @ C.T) + z_def
                rec["samples"].append({"gain": gain, "q": q, "text": o["text"][:240],
                                       "z_hat": [round(float(v), 4) for v in zh], "flu_nll": round(o["flu_nll"], 3),
                                       "distinct": round(o["distinct"], 3)})
        out["points"].append(rec)
        if i % 10 == 0:
            log(f"[decoder] {i + 1}/{len(cfg['points'])} {pt['name']}: {rec['samples'][0]['text'][:90]!r}")
            save_now()
    out["done"] = True
    save_now()
    return out
