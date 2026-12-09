import json, re, math, collections, random
import numpy as np

R = r"."
rows = [json.loads(l) for l in open(R + r"\catalogue\self_generated.jsonl", encoding="utf-8")]
seeds = {json.loads(l)["sid"]: json.loads(l) for l in open(R + r"\catalogue\self_seeds.jsonl", encoding="utf-8")}

def first(n):
    w = re.split(r"[\s,]+", n.strip())
    return w[0].strip(".'\"") if w else ""

for r in rows:
    r["_first"] = first(r["name"])
    r["_body"] = r["instructions"][0]
cnt = collections.Counter(r["_first"] for r in rows)
top = [w for w, c in cnt.most_common(14) if w not in ("The", "A")][:9]
print("TOP FIRST WORDS:", [(w, cnt[w]) for w in top])

# words: distinctive description words per group (log-odds with prior)
tok = lambda s: [w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 3]
allc = collections.Counter(w for r in rows for w in set(tok(r["_body"])))
N = len(rows)
P = json.load(open(R + r"\site\public\data\points.json", encoding="utf-8"))
ids, names, n = P["ids"], P["names"], P["n"]
dup = set(P["dup"])
C = np.fromfile(R + r"\site\public\data\coords.f32", dtype=np.float32).reshape(n, 10)
keep = np.array([i not in dup for i in range(n)])
mu, sd = C[keep].mean(0), C[keep].std(0)
pos = {p: i for i, p in enumerate(ids)}
src = np.array([p.split(":")[0] if p != "default" else "default" for p in ids])
nonself = np.where(keep & (src != "self") & (src != "people"))[0]
axes = ["wild..tame", "human..inhuman", "grave..comic", "warm..cold", "body..book", "grace..grit", "loud..quiet", "duty..defiant", "classic..contemp", "rank..play"]
selfidx = np.array([pos[r["pid"]] for r in rows if r["pid"] in pos])
selfz = ((C[selfidx] - mu) / sd).mean(0)
print("ALL INVENTED, mean z on axes:", " ".join(f"{a}:{z:+.1f}" for a, z in zip(axes, selfz)))
out = {}
for w in top:
    g = [r for r in rows if r["_first"] == w]
    kinds = collections.Counter(seeds[r["meta"]["sid"]]["kind"] for r in g)
    sset = collections.Counter(s for r in g for s in seeds[r["meta"]["sid"]]["seeds"][:1])
    temp = collections.Counter(seeds[r["meta"]["sid"]]["seeds"][2] for r in g if seeds[r["meta"]["sid"]]["seeds"])
    gc = collections.Counter(x for r in g for x in set(tok(r["_body"])))
    lo = {x: math.log((gc[x] + 0.5) / (len(g) - gc[x] + 0.5)) - math.log((allc[x] + 0.5) / (N - allc[x] + 0.5)) for x in gc if gc[x] >= max(2, len(g) * 0.08)}
    words = [x for x, _ in sorted(lo.items(), key=lambda kv: -kv[1])[:12]]
    gi = np.array([pos[r["pid"]] for r in g if r["pid"] in pos])
    z = ((C[gi] - mu) / sd).mean(0) if len(gi) else np.zeros(10)
    cen = C[gi].mean(0) if len(gi) else None
    nb = []
    if cen is not None:
        d = np.linalg.norm((C[nonself] - cen) / sd, axis=1)
        nb = [names[nonself[j]] + " (" + src[nonself[j]] + ")" for j in np.argsort(d)[:8]]
    random.seed(1)
    samp = [re.sub(r"^You are [^,]+, ", "", r["_body"])[:150] for r in random.sample(g, min(4, len(g)))]
    print(f"\n## {w}: n={len(g)} unseeded={kinds.get('unseeded',0)} seeded={kinds.get('seeded',0)}")
    print("  distinctive words:", ", ".join(words))
    print("  top temperament seeds:", temp.most_common(4), "| top setting seeds:", sset.most_common(4))
    print("  map z:", " ".join(f"{a}:{v:+.1f}" for a, v in zip(axes, z)))
    print("  nearest non-invented:", "; ".join(nb))
    for s in samp: print("   -", s)
    out[w] = {"n": len(g), "unseeded": kinds.get("unseeded", 0), "words": words, "z": [round(float(v), 2) for v in z], "neighbours": nb, "samples": samp}
json.dump(out, open("glimmer_profile.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
