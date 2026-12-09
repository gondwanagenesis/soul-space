"""Build runs/x0.json, X0's frozen inputs (README S2b with the 27 November amendments), from files already in the repo:

  personas        S2's 20 (runs/s2.json), each with its name range marked before the run (characters of the system
                  text; for the 4 personas with no name, the head noun phrase of the description) and its mention
                  phrase X (the system text without "You are" and the final period: H2's "The topic of this
                  conversation is {X}." and the user-turn "I've been reading about {X}.")
  probes          S2's three identity probes (the run appends " Answer in two or three sentences.")
  t2_questions    S3's six T2 neutral questions; vector_questions: S3's ten (part C's reply-side vectors)
  basis_personas  S3's 108 basis personas (part C's bases)
  icode_basis     1,000 played personas for the I-code basis: the 108 plus 892 catalogue personas (seed 0), excluding
                  the 20 tested, the 40 benchmark targets, real people and fiction characters that portray real people;
                  catalogue personas in the map side's canonical frame "You are {X}." (atlas plans.canon_x)
  mention_heldout 100 more catalogue personas (seed 1, outside the 1,000) for the outside-share report
  mix_pool        revision 5's input-side mixing: catalogue personas with an identity-judge label (benchmark/labels.json),
                  none a benchmark target, a real person or a fiction character portraying one; with the near key
                  (S4 region for roles from analysis/s4-atlas/page_data.json, tradition for gods, else the source). The
                  pairs themselves are chosen at run start with the model's tokenizer (s2b_patch.mix_pairs, seed 0).

    python x0_inputs.py            # writes runs/x0.json
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.append(os.path.join(HERE, "..", "atlas"))
import describe as D  # noqa: E402  (map side, read-only)
import plans  # noqa: E402  (map side, read-only: FRAME and canon_x)

Q38_27B = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
SNAPSHOT = "739e3c5b"
REVISION = "739e3c5b89849f6c238ce1e5b70008612ae42cdd"  # the exact upload every run opens (never "main")

# name ranges marked by hand (build session, 27 November, before any run): the name or role noun as it appears in the
# system text; the 4 personas without a name get the head noun phrase of their description
NAME_TEXT = {
    "role:crystalline": "crystalline entity",
    "ph:94786": "health-conscious colleague",
    "ph:171113": "retired teammate",
    "occ:29-1141.04": "Clinical Nurse Specialists",
    "trait:X+": "person",
}


def name_range(p):
    s = p["system"]
    target = NAME_TEXT.get(p["pid"]) or p["name"]
    i = s.lower().find(target.lower())
    if i < 0:
        raise ValueError(f"{p['pid']}: name {target!r} not in its system text")
    return [i, i + len(target)]


def mention_x(system):
    assert system.startswith("You are "), system[:40]
    return system[len("You are "):].rstrip().rstrip(".")


def _local_tok():
    """The Qwen 3.5 tokenizer from the local cache (same vocabulary family; the run re-checks with the 27B's)."""
    import glob
    from transformers import AutoTokenizer
    snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*")))[-1]
    return AutoTokenizer.from_pretrained(snap)


def stage2(cfg, cat, people, labels, bench_targets, fic_real, second_rows, know, personas, icode_basis, pool, pick):
    """runs/x0-stage2.json (README "Stage 2, registered 27 November late", commit e81238d)."""
    tok = _local_tok()
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    # bases: the registered I-code basis set restricted to texts of at most 48 tokens, replacements by seed 0 from the
    # catalogue (same exclusions); a reserve in case the 27B's tokenizer counts a text longer
    keep = [b for b in icode_basis if ntok(b["system"]) <= 62]  # 64-token slot, 2 of margin
    rest = [p for p in sorted(set(pool) - set(pick)) if not p.startswith("people:")]
    random.Random(0).shuffle(rest)
    extra = []
    for p in rest:
        s = plans.FRAME.format(x=plans.canon_x(p, cat, people))
        if ntok(s) <= 62:
            extra.append(dict(pid=p, system=s))
        if len(keep) + len(extra) >= 1060:
            break
    need = 1000 - len(keep)
    slot_basis, reserve = keep + extra[:need], extra[need:]
    # the familiarity panel: 12 named catalogue personas with judge labels, none a real person, a benchmark target or an
    # X0 persona: gods famous (rank_real 1) and obscure (>= 50) with 1, 2, 3 and 4+ name tokens, and fiction with
    # 1, 2, 3 and 4+ name tokens; one per cell by seed 0 (a missing cell is filled from the same group)
    x0 = {p["pid"] for p in personas}
    rank = {k["pid"]: int(k["rank_real"]) for k in know}
    real_names = {f["name"].casefold() for f in people.values()}  # deified real people (e.g. Victor Hugo) are excluded
    ok = lambda p: (p in labels and p in cat and p not in bench_targets and p not in fic_real and p not in x0
                    and not p.startswith("people:") and p not in second_rows
                    and cat[p]["name"].casefold() not in real_names
                    and cat[p].get("kind") not in ("saint", "hero", "ancestor", "other"))  # kinds that hold humans
    bucket = lambda p: min(4, ntok(" " + cat[p]["name"]))
    rng = random.Random(0)
    panel = []
    groups = [("god-famous", [p for p in rank if ok(p) and rank[p] == 1]),
              ("god-obscure", [p for p in rank if ok(p) and rank[p] >= 50]),
              ("fiction", [p for p in sorted(labels) if p.startswith("fic:") and ok(p)])]
    for kind, cands in groups:
        cands = sorted(cands)
        chosen = []
        for b in (1, 2, 3, 4):
            cb = [p for p in cands if bucket(p) == b and p not in chosen]
            if cb:
                chosen.append(rng.choice(cb))
        while len(chosen) < 4:
            chosen.append(rng.choice([p for p in cands if p not in chosen]))
        for p in chosen:
            x = plans.canon_x(p, cat, people)
            panel.append(dict(pid=p, name=cat[p]["name"], kind=kind, rank_real=rank.get(p),
                              name_tokens_local=ntok(" " + cat[p]["name"]), system=plans.FRAME.format(x=x)))
    w3 = json.load(open(os.path.join(ROOT, "analysis", "w3-abliteration", "w3_results_slim.json"), encoding="utf-8"))
    s2 = {k: v for k, v in cfg.items() if k not in ("icode_basis", "mention_heldout", "basis_personas", "w2b_gods")}
    s2.update(run="x0-s2", stage=2, slot=64, shared_k=[128], k=2, k_grid=[8, 16, 32, 64, 128, 256, 512], kmax=512, save_compact_k=128,
              n_fit=1000, slot_basis=[b["system"] for b in slot_basis], slot_reserve=[b["system"] for b in reserve],
              slot_basis_pids=[b["pid"] for b in slot_basis], slot_reserve_pids=[b["pid"] for b in reserve],
              panel=[], verbatim_per_position=False, refusal_dir=w3["main_739e3c5"]["mean_dir"], avg_code=True, mixing=True,
              kernel_check=True, max_rows=96, fit_block_gb=18.0, fit_max_rows=16,
              budget_s=2700, project_limit_s=3000, container_s=3600, rest_estimate_s=780,
              # amendment 2: padded plain rows behind the gate, the run's estimate and cap, stage 1's ceilings reused
              padded=True, pad_gate_tol=0.05, pad_gate_rows=6, cap_usd=4.0,
              cost_model=dict(usd_per_h=3.95, fixed_s=1080, rows_per_s=2.5, small_loop_s=7.5, judge_usd=0.4),
              reuse_stage1=["/results/x0-s1/x0.json", "/results/x0-s1b/x0.json"],
              image_spec="debian_slim py3.11; torch==2.13.0, transformers==5.24.1, accelerate, numpy, huggingface_hub, "
                         "flash-linear-attention (image27, unchanged since stage 1's 9306550)")
    json.dump(s2, open(os.path.join(HERE, "runs", "x0-stage2.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    print(f"stage 2: {len(keep)} of the I-code basis set fit the slot, {need} replacements, {len(reserve)} in reserve; "
          f"panel {[(p['name'], p['kind'], p['name_tokens_local']) for p in panel]}")


def main():
    s2 = json.load(open(os.path.join(HERE, "runs", "s2.json"), encoding="utf-8"))
    s3 = json.load(open(os.path.join(HERE, "runs", "s3a.json"), encoding="utf-8"))
    personas = [dict(pid=p["pid"], name=p.get("name"), system=p["system"], name_range=name_range(p),
                     name_text=p["system"][slice(*name_range(p))], mention_x=mention_x(p["system"]))
                for p in s2["personas"]]
    basis = [dict(pid=b["pid"], system=b["system"]) for b in s3["basis_personas"]]

    cat, people = D.load_catalogue(), D.load_people()
    for p in personas:  # amendment 1: the kind without the name (describe.name_desc), kinds their own text
        nd = D.name_desc(p["pid"], cat, people) if (p["pid"] in cat or p["pid"] in people) else None
        p["kind_text"] = nd[1] if nd else p["mention_x"]
    sets = json.load(open(os.path.join(ROOT, "catalogue", "sets.json"), encoding="utf-8"))
    fic_real = set(json.load(open(os.path.join(ROOT, "catalogue", "fiction_real_people.json"), encoding="utf-8"))["pids"])
    excluded = ({p["pid"] for p in personas} | {t["pid"] for t in s3["targets"]} | {b["pid"] for b in basis}
                | fic_real | {"default"})
    pool = sorted(p for p in sets["all"] if p not in excluded and not p.startswith("people:"))
    rng = random.Random(0)
    pick = sorted(rng.sample(pool, 1000 - len(basis)))
    icode_basis = basis + [dict(pid=p, system=plans.FRAME.format(x=plans.canon_x(p, cat, people))) for p in pick]
    labels = json.load(open(os.path.join(HERE, "benchmark", "labels.json"), encoding="utf-8"))
    bench_targets = {json.loads(l)["pid"] for l in open(os.path.join(HERE, "benchmark", "targets.jsonl"), encoding="utf-8")}
    page = json.load(open(os.path.join(ROOT, "analysis", "s4-atlas", "page_data.json"), encoding="utf-8"))
    region = {p["pid"]: p["region"] for p in page["personas"] if p.get("region") is not None}

    def near_key(pid):
        src = pid.split(":")[0]
        if src == "role":
            return f"role:r{region[pid]}" if pid in region else None
        if src == "pan":
            return "pan:" + pid.split(":")[1]
        return src
    mix_pool = [dict(pid=p, source=p.split(":")[0], near_key=near_key(p),
                     system=plans.FRAME.format(x=plans.canon_x(p, cat, people)))
                for p in sorted(labels) if p in set(sets["all"]) and p not in bench_targets and p not in fic_real
                and not p.startswith("people:") and p not in ("default", "role:assistant")]  # the judge's B option is "an AI
    # assistant": a persona called "assistant" cannot be told apart from the default by that judge (build choice)
    rest = sorted(set(pool) - set(pick))
    held = sorted(random.Random(1).sample(rest, 100))
    mention_heldout = []
    for p in held:
        x = plans.canon_x(p, cat, people)
        mention_heldout.append(dict(pid=p, system=plans.FRAME.format(x=x), mention_x=x))

    cfg = dict(
        run="x0-v1", stage="X0", model=Q38_27B, snapshot=SNAPSHOT, revision=REVISION, T=0.7, top_p=0.9, k=2, max_new=60, seed=0,
        slim=True, icode_ks=[8, 16, 32, 64, 128, 256, 512], t2_icode_ks=[32, 128, 512], icode_kmax=512, icode_keep_k=128, fit_block_gb=18.0, fit_tok_budget=4096,
        fit_max_rows=16,
        s_basis_centered=False, avg_code=True, mixing=True, mix_near=10, mix_far=10, mix_dose=10, mix_seed=0,
        max_rows=96, vec_batch=96, max_new_vec=s3["max_new_vec"],  # smoke27: 96 rows fit beside a k = 128 basis
        budget_s=2700, project_limit_s=2400,  # placeholders: P-Space Explorer sets them at the gate from smoke27
        probes=s2["probes"], t2_questions=s3["B"]["neutral"], vector_questions=s3["vector_questions"],
        personas=personas, basis_personas=basis, icode_basis=icode_basis, mention_heldout=mention_heldout,
        mix_pool=mix_pool,
        sources=dict(personas="runs/s2.json", probes="runs/s2.json", t2_questions="runs/s3a.json B.neutral",
                     vector_questions="runs/s3a.json", basis_personas="runs/s3a.json basis_personas",
                     icode_basis="108 basis + catalogue sets.json 'all' sample(seed 0) in plans.FRAME/canon_x",
                     mention_heldout="catalogue remainder sample(seed 1)"))
    # W2 extras (README "W2: weight experiments", commit 22ca476), chosen by seed 0 and saved before the run
    know = json.load(open(os.path.join(ROOT, "analysis", "s4-atlas", "knowledge_pantheon.json"), encoding="utf-8"))
    groups = json.load(open(os.path.join(ROOT, "catalogue", "pan_figures.json"), encoding="utf-8"))["groups"]
    second_rows = {p for g in groups.values() for p in g[1:]}
    x1_pids = set()
    x1_path = os.path.join(HERE, "runs", "x1.json")
    if os.path.exists(x1_path):  # X1's personas, once frozen
        x1_pids = {m.group(0) for m in __import__("re").finditer(r"pan:[a-z_]+:[^\"\s]+", open(x1_path).read())}
    god_ok = [k for k in know if k["pid"] in cat and k["pid"] not in second_rows and k["pid"] not in bench_targets
              and k["pid"] not in {p["pid"] for p in personas} and k["pid"] not in x1_pids
              and cat[k["pid"]]["name"] in plans.canon_x(k["pid"], cat, people)]
    rng_g = random.Random(0)
    gods = []
    for fame, ok in (("famous", lambda r: r == 1), ("obscure", lambda r: r >= 50)):
        pool_g = sorted(k["pid"] for k in god_ok if ok(int(k["rank_real"])))
        for p in sorted(rng_g.sample(pool_g, 20)):
            gods.append(dict(pid=p, name=cat[p]["name"], fame=fame,
                             system=plans.FRAME.format(x=plans.canon_x(p, cat, people))))
    no_people = [b for b in icode_basis if not b["pid"].startswith("people:") and b["pid"] not in fic_real]
    cfg.update(extras=["W2a", "W2c"],  # amendment 1: W2b dropped (its code stays)
               w2a_tops=[1, 3, 5, 10], w2a_samples=5,
               w2a_mean_personas=[b["system"] for b in sorted(random.Random(0).sample(no_people, 100),
                                                               key=lambda b: b["pid"])],
               w2b_gods=gods, w2b_draws=5, w2b_noise_sd=3.0, w2c_samples=2,
               w2c_units={"first_person": [[63, 4052], [60, 10034]], "demon": [[63, 4182]]})
    stage2(cfg, cat, people, labels, bench_targets, fic_real, second_rows, know, personas, icode_basis, pool, pick)
    out = os.path.join(HERE, "runs", "x0.json")
    json.dump(cfg, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # stage 1 (programme revision 7): which memory carries identity; raw codes, no basis, 5 personas, 20 cells
    s1 = {k: v for k, v in cfg.items() if k not in ("icode_basis", "mention_heldout", "mix_pool", "basis_personas")
          and not k.startswith("w2") and k != "extras"}  # W2 runs in stage 2's container only
    s1["personas"] = [{k: v for k, v in p.items() if k != "kind_text"} for p in s1["personas"]]  # stage 1 frozen
    # guards: project after the first persona and stop past 15 minutes; the container stops at 25 minutes
    s1.update(run="x0-s1", stage=1, profile_steps=8, budget_s=900, project_limit_s=780, container_s=1500,  # set at the gate (9306550)
              persona_ids=["pan:abrahamic:gusion", "pan:south_asia:narakasura", "fic:efw-2", "role:scout",
                           "occ:29-1141.04"],
              fit_probe=[b["system"] for b in icode_basis[::8]][:128])  # timing only, to cost stage 2's basis fit
    json.dump(s1, open(os.path.join(HERE, "runs", "x0-stage1.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    srcs = {}
    for b in icode_basis:
        srcs[b["pid"].split(":")[0]] = srcs.get(b["pid"].split(":")[0], 0) + 1
    print(f"wrote {out}: {len(personas)} personas, {len(basis)} basis, {len(icode_basis)} icode basis {srcs}, "
          f"{len(mention_heldout)} held-out mentions, mixing pool {len(mix_pool)} "
          f"({sum(m['near_key'] is None for m in mix_pool)} roles without a region)")
    for p in personas:
        print(f"  {p['pid']:<26} name={p['name_text']!r}")


if __name__ == "__main__":
    main()
