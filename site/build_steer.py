"""Steering, identity and virtual-token data for the site -> public/data/steer.json.

Reads the steering side's committed results read-only (experiments/steer/results/...), never results/raw/ (unvetted,
holds real-people text). Sample replies come only from the curated exports in results/samples/.
"""
import gzip
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "experiments", "steer", "results")
OUT = os.path.join(HERE, "public", "data", "steer.json")

SWEEP_TARGETS = ["role:geographer", "fic:gilg-8"]          # the strength sweep's 12 targets include these two
SWEEP_LEVELS = ["addband@0.5", "addband@1", "addband@2", "addband@4", "addband@8"]
VP_TARGETS = ["role:parasite", "role:podcaster", "role:amateur", "pan:south_asia:narakasura"]
N_SAMPLES = 2


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def r3(x):
    return None if x is None else round(float(x), 3)


def s2():
    d = json.load(open(os.path.join(RES, "s2-v1", "summary.json"), encoding="utf-8"))
    rows = []
    for r in d["gates"]["gate"]["rows"]:
        rows.append(dict(condition=r["condition"], identity=r3(r["identity_rate"]), transfer=r3(r["transfer_mean"]),
                         n_ge_70=r["n_ge_70"], n=r["n_valid"], capped=r3(r.get("capped")),
                         first_token=r3(r.get("first_token_closeness"))))
    return dict(n_personas=d["n_personas"], layers=32, bands={"early": [0, 31], "middle": [11, 31], "late": [21, 31]},
                rows=rows, source="experiments/steer/results/s2-v1/summary.json")


def s3():
    d = json.load(open(os.path.join(RES, "s3-v1", "summary.json"), encoding="utf-8"))
    arms = {}
    keep = ["T1", "T2", "coh", "healthy", "T1_of_ceiling", "T2_of_ceiling", "T1_assistant",
            "T4_on6_T1", "T4_on6_T2", "T4_off6_T1", "T4_off6_T2"]
    for k, v in d["gates"]["gate"]["arms"].items():
        arms[k] = {kk: (r3(v[kk]) if isinstance(v.get(kk), (int, float)) and not isinstance(v.get(kk), bool) else v.get(kk))
                   for kk in keep if kk in v}
        if "T2_by_source" in v:
            arms[k]["T2_by_source"] = {s: r3(x) for s, x in v["T2_by_source"].items()} if isinstance(v["T2_by_source"], dict) else None
    t3 = {k: dict(r_pc=[r3(x) for x in v["r_pc"]]) for k, v in d["t3"].items() if isinstance(v, dict) and "r_pc" in v}
    return dict(model=d["model"], strength=d["strength"], arms=arms, t3=t3, t3_layer=d["t3"].get("layer"),
                source="experiments/steer/results/s3-v1/summary.json")


def sweep():
    d = json.load(open(os.path.join(RES, "s3a-v1", "sweep.json"), encoding="utf-8"))
    lv = d["levels"]["gate"]
    keep = ["T1", "T2", "coh", "capped", "T1_assistant"]
    return dict(levels={k: {kk: r3(v.get(kk)) for kk in keep} for k, v in lv.items()},
                chosen=d["alpha_by_gate"]["gate"], source="experiments/steer/results/s3a-v1/sweep.json")


def vp():
    """2B virtual tokens: scores from results/vp-v1/summary.json and token stripes from tokens.npz. No raw replies
    (results/raw/ is unvetted and holds real-people text; the steering side's rule)."""
    names = {}
    with open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["pid"] in VP_TARGETS:
                names[r["pid"]] = r["name"].replace("_", " ")
    tok = json.load(open(os.path.join(RES, "vp-v1", "tokens.json"), encoding="utf-8"))
    return dict(model=tok["model"], n_tokens=tok["n_soft"], featured=tok.get("featured", []), names=names,
                norms={p: [t["norm"] for t in v] for p, v in tok["personas"].items() if p in VP_TARGETS},
                source="experiments/steer/results/vp-v1/ (summary.json, tokens.json, tokens.npz)")


def curated():
    """The steering side's curated exports: results/samples/*.json (one sample per cell, no real people)."""
    sw = json.load(open(os.path.join(RES, "samples", "strength_sweep.json"), encoding="utf-8"))
    vv = json.load(open(os.path.join(RES, "samples", "voice_vs_identity.json"), encoding="utf-8"))
    rates = {k: {kk: (float(x) if isinstance(x, str) and x.replace(".", "", 1).isdigit() else x) for kk, x in v.items()}
             for k, v in sw["rates_over_12_calibration_personas"].items()}
    bare = next(m for m in vv["personas"][0]["methods"] if m["method"] == "floor")
    vt = json.load(open(os.path.join(RES, "samples", "virtual_tokens.json"), encoding="utf-8"))
    return dict(vp=vt, sweep=dict(method=sw["method"], identity_probe=sw["identity_probe"], voice_question=sw["voice_question"],
                           note=sw["note"], rates=rates, personas=sw["personas"],
                           bare=dict(identity_answer=bare["identity_answer"], voice_answer=bare["voice_answer"],
                                     identity_label_plain=bare.get("identity_label_plain"))),
                methods=vv, source="experiments/steer/results/samples/")


def barcodes():
    """Each learned virtual token as a 64-cell stripe (2,048 numbers averaged in groups of 32), scaled to int8."""
    z = np.load(os.path.join(RES, "vp-v1", "tokens.npz"))
    out = {}
    for key in z.files:
        pid = key.replace("__", ":")
        if pid not in VP_TARGETS:
            continue
        m = z[key].astype(np.float32).reshape(16, 64, 32).mean(axis=2)
        m = m / (np.abs(m).max() or 1.0)
        out[pid] = (np.round(m * 127)).astype(int).tolist()
    return out


def token_words():
    """Nearest vocabulary words for the 2B virtual tokens (steering side, results/vp-v1/nearest_words_shift.json):
    own = what sets this persona's 16 tokens apart from the other eight personas', summed; shift = the move from the
    starting sentence. Word-like entries only (no code fragments); a hint about direction, not a translation."""
    import re
    d = json.load(open(os.path.join(RES, "vp-v1", "nearest_words_shift.json"), encoding="utf-8"))
    def clean(lst, k=8):
        out = []
        for w, _ in lst:
            w = w.strip()
            if len(w) < 2 or not re.fullmatch(r"[^\W\d_][\w'-]*", w) or re.search(r"[a-z][A-Z]", w):
                continue
            if w.lower() not in [x.lower() for x in out]:
                out.append(w)
            if len(out) == k:
                break
        return out
    per = {}
    for key, v in d["personas"].items():
        pid = key.replace("__", ":")
        if pid in VP_TARGETS:
            per[pid] = dict(own=clean(v["own_gist"]), shift=clean(v["shift_gist"]))
    return dict(start="".join(d["init_tokens"]).strip(), personas=per,
                source="experiments/steer/results/vp-v1/nearest_words_shift.json")


def x0():
    """X0 stage 1 on the 27B (judged, 5 personas): results/x0-s1/summary.json. Labels only; no reply text."""
    d = json.load(open(os.path.join(RES, "x0-s1", "summary.json"), encoding="utf-8"))
    g = d["gates"]["gate"]
    rows = {r["cell"]: r for r in g["rows"]}
    names = {"pan:abrahamic:gusion": "Gusion", "pan:south_asia:narakasura": "Narakasura", "fic:efw-2": "James",
             "role:scout": "a scout", "occ:29-1141.04": "a nurse"}
    cells = [("D4a", "Running memory at the end of the prompt"),
             ("D4b", "…plus the last four positions (the compact memory)"),
             ("D4c", "Look-back memory over the whole prompt"),
             ("D4ac", "Both memories"),
             ("B/above:32-63", "Everything, but only from layer 32 up")]
    per = {pid: {c: round(v.get(c, 0.0), 3) for c, _ in cells} for pid, v in g["per_persona"].items()}
    layers = [dict(start=int(c.split(":")[1].split("-")[0]), transfer=r3(rows[c]["transfer_mean"]),
                   ci=[r3(x) for x in rows[c]["ci95"]])
              for c in ("B/above:0-63", "B/above:12-63", "B/above:21-63", "B/above:32-63", "B/above:43-63")]
    windows = max(rows[c]["transfer_mean"] for c in rows if c.startswith("B/win:"))
    return dict(model="Qwen 3.8 27B (abliterated)", n=d["n_personas"], cells=[dict(key=c, label=l) for c, l in cells],
                personas=[dict(pid=p, name=names.get(p, p)) for p in g["per_persona"]], per=per, layers=layers,
                windows_max=r3(windows), source="experiments/steer/results/x0-s1/ (summary.json, table.md)")


def main():
    v = vp()
    v["barcodes"] = barcodes()
    v["words"] = token_words()
    vs = json.load(open(os.path.join(RES, "vp-v1", "summary.json"), encoding="utf-8"))["gates"]["gate"]["arms"]
    arms = {k: {kk: r3(a.get(kk)) for kk in ("T1", "T2", "T1_of_ceiling", "T2_of_ceiling", "T4_on6_T1", "T4_off6_T1")} for k, a in vs.items()}
    data = dict(s2=s2(), s3=s3(), sweep=sweep(), curated=curated(), vp=v, vp_arms=arms, x0=x0())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    n_s = len(data["curated"]["sweep"]["personas"])
    n_v = 0
    print(f"steer.json  {os.path.getsize(OUT):,} bytes  s2 rows {len(data['s2']['rows'])}  arms {len(data['s3']['arms'])}  "
          f"sweep levels {len(data['sweep']['levels'])}  curated personas {n_s}  barcodes {len(data['vp']['barcodes'])}")


if __name__ == "__main__":
    main()
