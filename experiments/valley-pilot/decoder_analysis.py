"""Analyse the point -> persona decoder run (exploratory).

Usage (from this folder):  python decoder_analysis.py
Reads results/decoder.json and results/decoder_basis.npz. Writes results/decoder_summary.json and
../../atlas/decoder-data.json (points, coordinates in the page's units, and what the model said at each point).

Round trip: each role is turned into a steering vector from its k coordinates, the steered reply is read back
into coordinates, and we ask (a) how well each coordinate is recovered (Pearson r across roles) and
(b) whether the nearest role to the read-back point is the intended one (top-1 / top-5, chance 1/275 and 5/275).
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ATLAS = os.path.join(HERE, "..", "..", "atlas")


def fluency_limit():
    p = os.path.join(RES, "summary.json")
    if os.path.exists(p):
        s = json.load(open(p, encoding="utf-8"))
        v = [r["fluency"]["flu_max"] for r in s.values() if r.get("fluency")]
        if v:
            return float(np.mean(v))
    return None


def main():
    d = json.load(open(os.path.join(RES, "decoder.json"), encoding="utf-8"))
    B = np.load(os.path.join(RES, "decoder_basis.npz"))
    Z, names = B["Z"], [str(n) for n in B["names"]]
    k = Z.shape[1]
    sd = Z.std(0)
    scale = float(sd[0])
    thr = fluency_limit()
    gains = sorted({s["gain"] for p in d["points"] for s in p["samples"]})
    roles = [p for p in d["points"] if p["kind"] == "role"]
    summary = {"k": k, "n_points": len(d["points"]), "n_roles": len(roles), "fluency_limit": thr,
               "evr": d["cfg"].get("evr"), "median_recon_cos": d["cfg"].get("median_recon_cos"), "by_gain": {}}
    for g in gains:
        zt, zh, ok = [], [], []
        for p in roles:
            s = next((s for s in p["samples"] if s["gain"] == g), None)
            if s is None:
                continue
            zt.append(p["z"]); zh.append(s["z_hat"])
            ok.append((thr is None or s["flu_nll"] <= thr) and s["distinct"] >= 0.3)
        zt, zh = np.array(zt), np.array(zh)
        r = [float(np.corrcoef(zt[:, j], zh[:, j])[0, 1]) for j in range(k)]
        # retrieval in standardised coordinates
        Zs, zhs = Z / sd, zh / sd
        idx = {n: i for i, n in enumerate(names)}
        top1 = top5 = 0
        for p_i, p in enumerate([p for p in roles if any(s["gain"] == g for s in p["samples"])]):
            dist = ((Zs - zhs[p_i]) ** 2).sum(1)
            order = np.argsort(dist)
            top1 += int(order[0] == idx[p["name"]])
            top5 += int(idx[p["name"]] in order[:5])
        n = len(zt)
        summary["by_gain"][str(g)] = {"n": n, "coord_r": [round(x, 3) for x in r], "top1": top1 / n, "top5": top5 / n,
                                      "chance_top1": 1 / len(names), "coherent": float(np.mean(ok)) if ok else None}
        print(f"gain {g}: coordinate r = {[round(x, 2) for x in r]} | retrieval top-1 {top1 / n:.2%} top-5 {top5 / n:.2%} "
              f"(chance {1 / len(names):.2%}) | coherent {np.mean(ok):.0%}")
    pts = []
    for p in d["points"]:
        rec = {"name": p["name"], "kind": p["kind"], "z": [round(v / scale, 3) for v in p["z"][:3]], "said": {}}
        for s in p["samples"]:
            rec["said"][str(s["gain"])] = {"text": s["text"], "z_hat": [round(v / scale, 3) for v in s["z_hat"][:3]],
                                           "coherent": (thr is None or s["flu_nll"] <= thr) and s["distinct"] >= 0.3}
        pts.append(rec)
    json.dump(summary, open(os.path.join(RES, "decoder_summary.json"), "w", encoding="utf-8"), indent=1)
    json.dump({"summary": summary, "scale": scale, "prompt": d["cfg"].get("prompts", [""])[0],
               "z_default": [round(v / scale, 3) for v in d.get("z_default", [0, 0, 0])[:3]], "points": pts},
              open(os.path.join(ATLAS, "decoder-data.json"), "w", encoding="utf-8"), separators=(",", ":"))
    print("wrote results/decoder_summary.json and atlas/decoder-data.json")


if __name__ == "__main__":
    main()
