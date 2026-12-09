import csv, json, re, time, unicodedata, requests
from html import unescape
from collections import Counter
def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()
recs = {i: json.loads(l) for i, l in enumerate(open("pantheon.jsonl", encoding="utf-8")) if l.strip()}
rows = list(csv.DictReader(open("qa/source_check.csv", encoding="utf-8")))
todo = sorted({r["url"] for r in rows if r["status"] == "429"})
print("retrying", len(todo), "urls; domains:", Counter(u.split("/")[2] for u in todo).most_common(5), flush=True)
UA = {"User-Agent": "persona-space-research/0.1 (research script)"}
pages = {}
for u in todo:
    for attempt in range(3):
        try:
            r = requests.get(u, headers=UA, timeout=25)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1)); continue
            txt = re.sub(r"<script.*?</script>|<style.*?</style>", " ", r.text, flags=re.S | re.I)
            pages[u] = (str(r.status_code), norm(unescape(re.sub(r"<[^>]+>", " ", txt)))); break
        except Exception as e:
            pages[u] = ("ERR " + type(e).__name__, ""); break
    time.sleep(2)
for r in rows:
    if r["url"] in pages:
        st, txt = pages[r["url"]]
        rec = recs[int(r["rid"])]
        names = [rec["name"]] + list(rec.get("alt_names") or [])
        r["status"] = st
        r["name_on_page"] = str(any(norm(n) and f" {norm(n)} " in f" {txt} " for n in names))
with open("qa/source_check.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
st = Counter(r["status"] for r in rows)
reach = [r for r in rows if r["status"] == "200"]
print("after retry:", st.most_common(6), "| name on reachable page:", sum(r["name_on_page"] == "True" for r in reach), "/", len(reach))
