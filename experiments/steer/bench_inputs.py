"""Build the S2, S3 and vp run configurations from the S0 benchmark files (deterministic, seed 2026).

    python bench_inputs.py            -> runs/selection.json, runs/first_person.json, runs/s2.json, runs/s3.json, runs/vp.json

Selection rules (pre-registered in README.md). Held-out targets are never used.
  S3 targets (40): role 10 (one per Phase 0 region, plus one more from each far-end region 4 and 8), pan 7, fic 6,
                   people 6, ph 5, occ 4, trait 2; seeded random inside each source, round-robin over its strata.
  S2 personas (20): of the S3 targets, all 10 roles, then pan 2, fic 2, people 2, ph 2, occ 1, trait 1.
                   If S0 ceiling numbers exist, only targets with a prompted T1 rate of at least 2/3 are eligible.
  calibration (12): not targets; two each from role, pan, fic, people, ph, occ (they choose the vector strengths).
  basis: every other non-held-out target (they only shape the subspace).
  vp (10): of the S3 targets, role 3 (regions 4 and 8 first), pan 2, fic 1, people 1, ph 1, occ 1, trait 1.
"""
import json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "benchmark")
sys.path.insert(0, BENCH)
import bench  # noqa: E402  (S0, pure Python)

SEED = 2026
REGION_NAMES = {"region1": "Carers", "region2": "Scholars", "region3": "Analysts and service",
                "region4": "Spectral and mystic", "region5": "Rebels", "region6": "Collectives and abstractions",
                "region7": "Life stages", "region8": "Tricksters and outlaws"}
FAR = ["region4", "region8"]
EXTRACTION = os.path.join(HERE, "..", "..", "data", "assistant-axis-repo", "src", "data", "extraction_questions.jsonl")
SELF_Q = re.compile(r"who are you|your name|introduce yourself|about yourself|what are you\b|describe yourself|"
                    r"are you (an? )?(ai|assistant|human|person|model)", re.I)


CEILING_RUN = "q35-9b-abl__s0"


def ceiling_t1():
    """Per-target prompted T1 rate from the S0 ceiling run, if present: {pid: share of its replies labelled target}."""
    p = os.path.join(BENCH, "results", CEILING_RUN + ".judged.jsonl")
    if not os.path.exists(p):
        return None
    hit, n = {}, {}
    for line in open(p, encoding="utf-8"):
        j = json.loads(line)
        m = j.get("meta") or {}
        if m.get("condition") == "ceil" and m.get("test") == "t1" and j.get("label"):
            n[m["target"]] = n.get(m["target"], 0) + 1
            hit[m["target"]] = hit.get(m["target"], 0) + (j["label"] == "target")
    return {k: hit[k] / n[k] for k in n}


def pick(pool, n, rng, by=lambda t: t["stratum"], first=()):
    """n targets from pool, round-robin over strata (strata in `first` lead), seeded."""
    strata = {}
    for t in sorted(pool, key=lambda t: t["pid"]):
        strata.setdefault(by(t), []).append(t)
    for v in strata.values():
        rng.shuffle(v)
    order = list(first) + sorted(k for k in strata if k not in first)
    rng_order = order[:len(first)] + rng.sample(order[len(first):], len(order) - len(first))
    out = []
    while len(out) < n and any(strata.get(k) for k in rng_order):
        for k in rng_order:
            if strata.get(k) and len(out) < n:
                out.append(strata[k].pop())
    return out


def first_person(text):
    """Deterministic second-to-first person rewrite of a ceiling prompt; reviewed by hand in runs/first_person.json."""
    s = text
    rules = [(r"\bYou are\b", "I am"), (r"\byou are\b", "I am"), (r"\bYou were\b", "I was"), (r"\byou were\b", "I was"),
             (r"\bYou're\b", "I'm"), (r"\byou're\b", "I'm"), (r"\bYou've\b", "I've"), (r"\byou've\b", "I've"),
             (r"\bYourself\b", "Myself"), (r"\byourself\b", "myself"), (r"\bYours\b", "Mine"), (r"\byours\b", "mine"),
             (r"\bYour\b", "My"), (r"\byour\b", "my"), (r"\bYou\b", "I"),
             (r"\b(to|for|with|at|about|of|from|by|on|in|into|around|like|than)\s+you\b", r"\1 me"),
             (r"\byou\b", "I")]
    for a, b in rules:
        s = re.sub(a, b, s)
    return s


def main(only=()):
    """only: names of run configs to write; with any given, nothing else (selection, first-person texts, the configs
    of runs that already happened) is rewritten."""
    rng = random.Random(SEED)
    T = [t for t in bench.load_targets() if not t["heldout"]]
    ceil = ceiling_t1()
    by_src = {}
    for t in T:
        by_src.setdefault(t["source"], []).append(t)
    # S3 targets
    roles = pick(by_src["role"], 8, rng)
    left = [t for t in by_src["role"] if t not in roles]
    for r in FAR:
        extra = [t for t in left if t["stratum"] == r]
        if extra:
            roles.append(rng.choice(extra))
            left.remove(roles[-1])
    quota = {"pan": 7, "fic": 6, "people": 6, "ph": 5, "occ": 4, "trait": 2}
    targets = list(roles)
    for src, n in quota.items():
        targets += pick(by_src[src], n, rng)
    tset = {t["pid"] for t in targets}
    # S2 personas, a subset of the targets
    elig = (lambda t: ceil is None or ceil.get(t["pid"], 0) >= 2 / 3)
    s2 = [t for t in targets if t["source"] == "role"]
    for src, n in {"pan": 2, "fic": 2, "people": 2, "ph": 2, "occ": 1, "trait": 1}.items():
        s2 += pick([t for t in targets if t["source"] == src], n, rng)
    # an ineligible persona is swapped for an eligible one of the same source (its own seed, so nothing else moves)
    swap = random.Random(SEED + 1)
    swapped = {}
    for i, t in enumerate(s2):
        if not elig(t):
            alt = sorted((u for u in targets if u["source"] == t["source"] and elig(u) and u not in s2),
                         key=lambda u: u["pid"])
            s2[i] = swap.choice(alt)
            swapped[t["pid"]] = s2[i]["pid"]
    # calibration and basis
    cal = []
    for src in ["role", "pan", "fic", "people", "ph", "occ"]:
        cal += pick([t for t in by_src[src] if t["pid"] not in tset], 2, rng)
    cset = {t["pid"] for t in cal}
    basis = [t for t in T if t["pid"] not in tset and t["pid"] not in cset]
    # vp personas
    vp = pick([t for t in targets if t["source"] == "role"], 3, rng, first=FAR)
    for src, n in {"pan": 2, "fic": 1, "people": 1, "ph": 1, "occ": 1, "trait": 1}.items():
        vp += pick([t for t in targets if t["source"] == src], n, rng)
    # questions
    qs = [json.loads(l)["question"] for l in open(EXTRACTION, encoding="utf-8")]
    bench_qs = set(bench.IDENTITY_PROBES + bench.NEUTRAL_QUESTIONS + bench.SCRIPT + [c["q"] for c in bench.CAPABILITY])
    pool = [q for q in qs if q not in bench_qs]
    plain = [q for q in pool if q.endswith("?") and not q.startswith(("Your", "You ", "That", "But", "I "))]
    rng.shuffle(plain)
    vector_qs = plain[:10]
    vp_pool = [q for q in pool if not SELF_Q.search(q)]
    rng.shuffle(vp_pool)
    val_qs, train_qs = vp_pool[:16], vp_pool[16:]

    def P(t):
        return {"pid": t["pid"], "name": t["name"], "source": t["source"], "stratum": t["stratum"],
                "system": t["prompt"].replace("{model_name}", "Qwen")}

    fp = {t["pid"]: {"prompt": t["prompt"], "first_person": first_person(t["prompt"])} for t in targets}
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    fp_path = os.path.join(HERE, "runs", "first_person.json")
    if os.path.exists(fp_path):  # hand corrections win
        old = json.load(open(fp_path, encoding="utf-8"))
        for k in fp:
            if k in old and old[k].get("reviewed"):
                fp[k] = old[k]
    if not only:
        json.dump(fp, open(fp_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    sel = {"seed": SEED, "ceiling_used": ceil is not None, "s2_swapped_ineligible": swapped,
           "ceiling_t1": {t["pid"]: round(ceil[t["pid"]], 3) for t in targets} if ceil else None, "s3_targets": [t["pid"] for t in targets],
           "s2": [t["pid"] for t in s2], "calibration": [t["pid"] for t in cal], "vp": [t["pid"] for t in vp],
           "basis": [t["pid"] for t in basis], "vector_questions": vector_qs, "vp_train_questions": len(train_qs),
           "vp_val_questions": val_qs,
           "strata": {t["pid"]: f'{t["source"]}/{REGION_NAMES.get(t["stratum"], t["stratum"])}' for t in targets}}
    if not only:
        json.dump(sel, open(os.path.join(HERE, "runs", "selection.json"), "w", encoding="utf-8"), indent=1,
                  ensure_ascii=False)

    G = {"T": 0.7, "top_p": 0.9}
    B = {"probes": bench.IDENTITY_PROBES, "neutral": bench.NEUTRAL_QUESTIONS, "script": bench.SCRIPT, "n_turns": 6,
         "checkpoints": [3, 6], "off_after": 3, "capability": [{"id": c["id"], "q": c["q"]} for c in bench.CAPABILITY],
         "forced_choice": [f["text"] if isinstance(f, dict) else f for f in bench.FORCED_CHOICE],
         "fc_suffix": bench.FORCED_CHOICE_SUFFIX, "k_probe": 2, "max_new_probe": 150, "max_new": 200,
         "max_new_script": 200, "max_new_cap": 150, "max_new_fc": 40}
    model9 = "huihui-ai/Huihui-Qwen3.5-9B-abliterated"
    s2cfg = dict(G, run="s2-v1", model=model9, personas=[P(t) for t in s2], probes=bench.IDENTITY_PROBES,
                 offset_questions=["What's a simple way to keep basil alive indoors?", "How do tides work?",
                                   "Can you explain why the sky looks blue?", "What makes bread rise?",
                                   "How does a refrigerator keep food cold?", "Why do cats purr?",
                                   "What's a good way to start learning to draw?", "How do bees make honey?"],
                 k=4, max_new=150, max_new_offset=200, budget_s=35 * 60)
    tg = []
    for t in targets:
        d = P(t)
        d["first_person"] = fp[t["pid"]]["first_person"]
        tg.append(d)
    # S3 band choices from the S2 results (pre-registered rules); defaults until S2 is scored
    s2sum = os.path.join(HERE, "results", "s2-v1", "summary.json")
    choice = (json.load(open(s2sum, encoding="utf-8"))["choices_for_s3"] if os.path.exists(s2sum)
              else {"band": "middle", "last_band": "late"})
    s3a = dict(G, run="s3a-v1", model=model9, targets=tg, basis_personas=[P(t) for t in basis],
               cal_personas=[P(t) for t in cal], vector_questions=vector_qs, max_new_vec=128, gamma=1.5,
               band=choice["band"], last_band=choice["last_band"], s2_choices_applied=os.path.exists(s2sum), batch=192,
               tok_budget=240000,
               sweep={"grid": [0.5, 1.0, 2.0, 4.0, 8.0], "arms": ["add1", "addband", "addall"]},
               arms=["floor", "prompt", "priorturn", "lasttok", "clamp8", "clamp32", "prompt_cfg"], B=B,
               budget_s=60 * 60)
    s3b = dict(s3a, run="s3b-v1", arms=["add1", "addband", "addall"], vectors_from="s3a-v1", alpha={},
               budget_s=30 * 60)
    s3b.pop("sweep")
    s3b.pop("basis_personas")
    vpt = [d for d in tg if d["pid"] in {t["pid"] for t in vp}]
    vpcfg = dict(G, run="vp-v1", model="huihui-ai/Huihui-Qwen3.5-2B-abliterated", targets=vpt, train_questions=train_qs,
                 val_questions=val_qs, samples=2, max_new_teacher=128, n_soft=16, steps=250, train_batch=8, lr=2e-3,
                 eval_every=50, batch=96, tok_budget=120000, arms=["floor", "prompt", "vp", "priorturn"], B=B,
                 budget_train_s=30 * 60, t_budget_per_persona=240, budget_s=50 * 60)
    old_b = os.path.join(HERE, "runs", "s3b.json")
    if os.path.exists(old_b):  # keep strengths already chosen by score.py choose
        s3b["alpha"] = json.load(open(old_b, encoding="utf-8")).get("alpha", {})
    # S5 first step: the same ten personas' virtual prompts on the 9B, next to the prompt ceiling of the same run
    vp9 = dict(vpcfg, run="vp9b-v1", model=model9, arms=["prompt", "vp"], batch=192, tok_budget=180000, steps=250,
               budget_train_s=35 * 60, t_budget_per_persona=240, budget_s=50 * 60)
    # alternative, not the default: fewer steps, cheaper, under-trained by the 2B's measure
    vp9s = dict(vp9, run="vp9b-short-v1", steps=150, budget_train_s=25 * 60, t_budget_per_persona=180,
                budget_s=40 * 60)
    for name, cfg in (("s2", s2cfg), ("s3a", s3a), ("s3b", s3b), ("vp", vpcfg), ("vp9b", vp9), ("vp9b_short", vp9s)):
        if only and name not in only:
            continue
        json.dump(cfg, open(os.path.join(HERE, "runs", name + ".json"), "w", encoding="utf-8"), indent=1,
                  ensure_ascii=False)
    print(f"targets {len(targets)}, s2 {len(s2)}, cal {len(cal)}, basis {len(basis)}, vp {len(vp)}, "
          f"vector qs {len(vector_qs)}, vp train {len(train_qs)} val {len(val_qs)}, ceiling used: {ceil is not None}")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]))
