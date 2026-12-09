"""S2, where identity lives: copy a persona-prompted run's layer outputs into a neutral run and ask who answers.

Pre-registered in README.md (section S2). For each persona and each identity probe:
  donor    = <system: persona text> + probe + generation prefix
  receiver = <system: neutral text of the SAME token length> + the same probe + the same prefix
Conditions (k samples each, one batch, all rows the same length so nothing is padded):
  ceiling          the donor itself (prompted persona)
  floor            the receiver itself
  span/<band>      receiver; donor layer outputs replace the receiver's at every system-span position, layers in band
  last/<band>      receiver; the same at the last prompt token only
  reply/<band>     receiver; at every generated position add the donor-minus-receiver mean reply state, as per-layer
                   increments over the band (so the offset at layer l is the mean difference at l, to first order)
Bands (N layers): early = [0, N/3), middle = [N/3, 2N/3), late = [2N/3, N), all = [0, N).
Replacing a layer's output changes only what later layers read. On the system span every later layer recomputes the
donor's own states from the patched ones, so span/<band> acts as "from the band's first layer upward", and span/early
equals span/all by construction (kept as a check). The mean reply offsets come from replies to neutral questions that
are not identity probes.
"""
import time, json
import torch
from steer_core import Iv, system_rows_matched

PLACES = ["span", "last", "reply"]


def bands(N):
    e, m = round(N / 3), round(2 * N / 3)
    return {"early": list(range(0, e)), "middle": list(range(e, m)), "late": list(range(m, N)), "all": list(range(N))}


def conditions(N):
    return ["ceiling", "floor"] + [f"{p}/{b}" for p in PLACES for b in bands(N)]


def increments(delta, layers):
    out, prev = {}, None
    for L in layers:
        out[L] = delta[L] if prev is None else delta[L] - delta[prev]
        prev = L
    return out


@torch.no_grad()
def reply_offsets(eng, system, questions, T, max_new, top_p=None):
    """Per-layer mean reply state, donor minus receiver, over neutral questions (one reply each)."""
    N = eng.n_layers
    rows = []
    for q in questions:
        d, r, _ = system_rows_matched(eng, system, q)
        rows += [d, r]
    reps = eng.generate(rows, T=T, max_new=max_new, top_p=top_p)
    keep = [i for i in range(0, len(rows), 2) if len(reps[i]) > 1 and len(reps[i + 1]) > 1]
    idx = [j for i in keep for j in (i, i + 1)]
    full = [rows[j] + reps[j] for j in idx]
    spans = [(len(rows[j]), len(rows[j]) + len(reps[j])) for j in idx]
    H = eng.states(full, range(N), spans=spans, mode="mean")["h"]
    delta = {L: (H[L][0::2] - H[L][1::2]).mean(0).cpu() for L in range(N)}
    texts = [{"q": questions[i // 2], "donor": eng.decode(reps[i]), "receiver": eng.decode(reps[i + 1])} for i in keep]
    return delta, texts


@torch.no_grad()
def probe_batch(eng, system, probe, delta, k, T, max_new, top_p=None):
    N = eng.n_layers
    B = bands(N)
    conds = conditions(N)
    donor, recv, info = system_rows_matched(eng, system, probe)
    a, b = info["sys"]
    Tn, last = len(donor), len(donor) - 1
    D = eng.states([donor], range(N), mode="full")["h"]
    row_cond = [c for c in conds for _ in range(k)]
    rows = [donor if c == "ceiling" else recv for c in row_cond]
    Bn = len(rows)
    iv = Iv()
    for L in range(N):
        m = torch.zeros((Bn, Tn), dtype=torch.bool)
        for i, c in enumerate(row_cond):
            if "/" not in c:
                continue
            p, bd = c.split("/")
            if L in B[bd] and p == "span":
                m[i, a:b] = True
            elif L in B[bd] and p == "last":
                m[i, last] = True
        if m.any():
            iv.patch[L] = (m, D[L])
    inc = {bd: increments(delta, B[bd]) for bd in B}
    for L in range(N):
        v = torch.zeros((Bn, eng.hidden))
        hit = False
        for i, c in enumerate(row_cond):
            if c.startswith("reply/") and L in inc[c.split("/")[1]]:
                v[i] = inc[c.split("/")[1]][L]
                hit = True
        if hit:
            iv.add_gen[L] = v
    reps, first = eng.generate(rows, iv=iv, T=T, max_new=max_new, first_logprobs=True, top_p=top_p)
    del D
    # first-token closeness to the donor: KL(donor || condition), one row per condition (rows share a prefill)
    lp = {c: first[conds.index(c) * k] for c in conds}
    pd = lp["ceiling"].exp()
    kl = {c: float((pd * (lp["ceiling"] - lp[c])).sum()) for c in conds}
    texts = {c: [eng.decode(reps[i]) for i, rc in enumerate(row_cond) if rc == c] for c in conds}
    return {"probe": probe, "texts": texts, "kl_first": kl, "n_tok": len(donor), "span": [a, b]}


def run_s2(eng, cfg, save=None, log=print):
    """cfg: personas [{pid, name, system}], probes [str], offset_questions [str], k, T, max_new, max_new_offset,
    budget_s, t0. Checkpoints after every persona through save(res)."""
    t0 = cfg.get("t0", time.time())
    N = eng.n_layers
    res = {"stage": "S2", "model": cfg.get("model"), "n_layers": N, "bands": bands(N), "conditions": conditions(N),
           "config": {k: v for k, v in cfg.items() if k not in ("personas",)}, "personas": {}, "done": False}
    for p in cfg["personas"]:
        if time.time() - t0 > cfg.get("budget_s", 1e9):
            res["budget_hit"] = True
            log("budget hit; stopping")
            break
        t1 = time.time()
        delta, otexts = reply_offsets(eng, p["system"], cfg["offset_questions"], cfg["T"], cfg["max_new_offset"],
                                      cfg.get("top_p"))
        out = {"pid": p["pid"], "name": p.get("name"), "system": p["system"],
               "delta_norm": [round(float(delta[L].norm()), 3) for L in range(N)], "offset_texts": otexts, "probes": []}
        for q in cfg["probes"]:
            out["probes"].append(probe_batch(eng, p["system"], q, delta, cfg["k"], cfg["T"], cfg["max_new"], cfg.get("top_p")))
        out["seconds"] = round(time.time() - t1, 1)
        res["personas"][p["pid"]] = out
        res["tokens_generated"] = eng.tokens_generated
        res["seconds"] = round(time.time() - t0)
        log(f"[S2] {p['pid']}: {out['seconds']} s, tokens so far {eng.tokens_generated}")
        if save:
            save(res)
    res["done"] = not res.get("budget_hit", False)
    res["seconds"] = round(time.time() - t0)
    if save:
        save(res)
    return res
