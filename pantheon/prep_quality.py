"""Prepare inputs for the pantheon quality workflow and run the source-link check.

Usage:
  python prep_quality.py prep    -> qa/sample_batch_XX.json, qa/names_<group>.txt, qa/gaps_top300.txt
  python prep_quality.py links   -> qa/source_check.csv and a per-group summary (fetches each unique URL once)
"""
import csv, json, os, random, re, sys, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

os.makedirs("qa", exist_ok=True)
recs = [json.loads(l) for l in open("pantheon.jsonl", encoding="utf-8") if l.strip()]
for i, r in enumerate(recs):
    r["rid"] = i


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


if sys.argv[1] == "prep":
    rng = random.Random(7)
    by_g = defaultdict(list)
    for r in recs:
        by_g[r["group"]].append(r)
    sample = []
    for g, L in sorted(by_g.items()):
        sample += rng.sample(L, min(12, len(L)))
    keep = ["rid", "name", "alt_names", "tradition", "kind", "domains", "traits", "disposition", "source_url", "traits_basis", "group"]
    for b in range(0, len(sample), 4):
        with open(f"qa/sample_batch_{b // 4:02d}.json", "w", encoding="utf-8") as f:
            json.dump([{k: r.get(k) for k in keep} for r in sample[b:b + 4]], f, ensure_ascii=False, indent=1)
    for g, L in by_g.items():
        with open(f"qa/names_{g}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(sorted(f"{r['name']} | {r['tradition']} | {r['kind']}" for r in L)))
    gaps = list(csv.DictReader(open("gaps_from_census.csv", encoding="utf-8")))[:300]
    with open("qa/gaps_top300.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(f"{g['label']} | {g.get('religion', '')} | {g['sitelinks']} | {g['description'][:100]}" for g in gaps))
    print("batches:", (len(sample) + 3) // 4, "sample:", len(sample), "groups:", sorted(by_g))

elif sys.argv[1] == "links":
    import requests
    from html import unescape
    UA = {"User-Agent": "persona-space-research/0.1 (research script)"}
    urls = sorted({r["source_url"] for r in recs if (r.get("source_url") or "").startswith("http")})

    def fetch(u):
        try:
            resp = requests.get(u, headers=UA, timeout=25)
            txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", resp.text, flags=re.S | re.I)
            txt = norm(unescape(re.sub(r"<[^>]+>", " ", txt)))
            return u, resp.status_code, txt
        except Exception as e:
            return u, f"ERR {type(e).__name__}", ""

    with ThreadPoolExecutor(6) as ex:
        pages = {u: (st, txt) for u, st, txt in ex.map(fetch, urls)}
    out = []
    for r in recs:
        u = r.get("source_url") or ""
        st, txt = pages.get(u, ("no url", ""))
        names = [r["name"]] + list(r.get("alt_names") or [])
        hit = any(norm(n) and f" {norm(n)} " in f" {txt} " for n in names)
        out.append({"rid": r["rid"], "group": r["group"], "name": r["name"], "url": u, "status": st, "name_on_page": hit})
    with open("qa/source_check.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    tot = Counter(o["group"] for o in out)
    ok = Counter(o["group"] for o in out if o["status"] == 200)
    hit = Counter(o["group"] for o in out if o["name_on_page"])
    print("unique urls:", len(urls), "| pages 200:", sum(1 for s, _ in pages.values() if s == 200))
    for g in sorted(tot):
        print(f"{g:18s} records={tot[g]:4d} page_ok={ok[g] / tot[g]:.0%} name_on_page={hit[g] / tot[g]:.0%}")
