"""CPU tests of X0 stage 2 (x0_stage2.py) on the tiny random Qwen 3.5: the slot, the splice in the slot, both halves'
bases at full rank, the receiver's conv state, the panel frozen before the run, the kernel switch and checks, the
refusal projection, and the whole stage end to end through the judge rows and the scorer (fake judge).

    python test_stage2.py <dir>/tiny-qwen3_5
"""
import json, os, shutil, sys, time

import torch

import x0_splice as xs
import x0_stage2 as s2
import s2b_patch as sp
import icode
from steer_core import Engine, neutral_ids_like

MODEL = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def kl(a, b):
    return float((a.exp() * (a - b)).sum())


t0 = time.time()
eng = Engine(MODEL, device="cpu", dtype=torch.float32, seed=0)
N, H = eng.n_layers, eng.hidden
base = xs.base_model(eng)
C = json.load(open(os.path.join(HERE, "runs", "x0-stage2.json"), encoding="utf-8"))
P0 = next(p for p in C["personas"] if p["pid"] == "pan:abrahamic:gusion")
q = C["probes"][0] + sp.SUFFIX

# the slot
lay = s2.slot_layout(eng, P0)
L = s2.SLOT
pids = eng.sys_text_ids(P0["system"])
fid = s2.filler_ids(eng)
head = eng.enc("<|im_start|>system\n")
check("slot (L = 64): filler + persona = 64 tokens, the persona text last, the filler NEUTRAL_SYS's first 64 - n ids",
      L == 64 and len(lay["p"]) == L and lay["p"][-len(pids):] == pids and lay["p"][:L - len(pids)] == fid[:L - len(pids)]
      and lay["n_fill"] == L - len(pids))
check("slot == the map side's icode.slot_ids, built independently (header + NEUTRAL_SYS ids[:64 - n] + persona ids)",
      lay["cut"] == head + fid[:L - len(pids)] + pids)
check("slot receiver == header + NEUTRAL_SYS ids[:64] (slot_ids' all-filler slot), same length and positions",
      lay["recv_cut"] == head + fid[:L] and lay["n"] == fid[:L] and len(lay["recv_cut"]) == len(lay["cut"]))
lens = {p["pid"]: len(eng.sys_text_ids(p["system"])) for p in C["personas"]}
check("the X0 20 fit the slot (this tokenizer)", max(lens.values()) <= 64, f"{min(lens.values())} to {max(lens.values())}")

# splicing in the slot
tail = eng.user_ids(q, stub=True)
cont = lay["close"] + tail
donor_row = lay["cut"] + cont
_, fd = eng.generate([donor_row], T=0, max_new=1, first_logprobs=True)
rec, kv = s2._codes(eng, base, lay, "cpu")
conv = {n: v[0] for n, v in xs.read_icodes(base, [lay["cut"]], spec=dict(recurrent=False, conv=True, kv_last=0)).items()}
_, f_ac = xs.generate_spliced(eng, lay["recv_cut"], cont, [{**rec, **kv}], T=0, max_new=1, first_logprobs=True)
_, f_full = xs.generate_spliced(eng, lay["recv_cut"], cont, [{**rec, **kv, **conv}], T=0, max_new=1,
                                first_logprobs=True)
check("D4ac-in-slot with the donor's conv as well == the slotted donor run",
      float((f_full - fd).abs().max()) < 1e-3, f"{float((f_full - fd).abs().max()):.1e}")
cache = xs.generate_spliced(eng, lay["recv_cut"], [], [{**rec, **kv}], return_cache=True)
own = xs.read_icodes(base, [lay["recv_cut"]], spec=dict(recurrent=False, conv=True, kv_last=0))
P = len(lay["cut"])
rb = xs.read_cache_icode(cache, P, xs.text_model(eng).rotary_emb, kv_last=L)
e_conv = max(float((rb[n][0] - own[n][0].float()).abs().max()) for n in own)
e_kv = max(float((rb[n][0] - kv[n].float()).abs().max()) for n in kv)
check("D4ac-in-slot: the conv state stays the receiver's; recurrent states and all 64 slot keys/values are the donor's",
      e_conv < 1e-3 and e_kv < 1e-3, f"conv {e_conv:.1e}, kv {e_kv:.1e}; KL to donor {kl(fd[0], f_ac[0]):.1e}")

# both halves at full rank (the donor among the fitting rows, k = N - 1) == D4ac-in-slot
others = [s2.slot_cut(eng, s) for s in C["slot_basis"][:11]]
fit_seqs = [lay["cut"]] + [c[0] for c in others if c is not None]
n_fills = [lay["n_fill"]] + [c[1] for c in others if c is not None]
fc = xs.fit_basis(base, fit_seqs, kmax=len(fit_seqs) - 1, keep_k=1, extra_seqs=[lay["cut"]], proj_rows=[0],
                  ks=[len(fit_seqs) - 1], spec=s2.REC_SPEC, log=lambda *a: None, on_name=lambda n, U, mu: None)
fv = s2.fit_verbatim(base, fit_seqs, [lay["cut"]], kmax=len(fit_seqs) - 1, ks=[len(fit_seqs) - 1],
                     log=lambda *a: None, n_fill_fit=n_fills, shared_ks=[64])
kf = len(fit_seqs) - 1
comp = {n: v[0] for n, v in fc["proj"][kf].items()}
verb = {n: v[0] for n, v in fv["proj"][kf].items()}
_, f_c = xs.generate_spliced(eng, lay["recv_cut"], cont, [{**comp, **kv}], T=0, max_new=1, first_logprobs=True)
_, f_v = xs.generate_spliced(eng, lay["recv_cut"], cont, [{**rec, **verb}], T=0, max_new=1, first_logprobs=True)
check("compact half at full rank (other half whole) == D4ac-in-slot", float((f_c - f_ac).abs().max()) < 2e-3,
      f"{float((f_c - f_ac).abs().max()):.1e}")
check("verbatim half at full rank (other half whole) == D4ac-in-slot", float((f_v - f_ac).abs().max()) < 2e-3,
      f"{float((f_v - f_ac).abs().max()):.1e}")
check("verbatim bases: one per (layer, slot position) over 2 x kv_heads x head_dim numbers",
      all(fv["bases"][i]["U"].shape[:2] == (64, 2 * 2 * 16) for i in fv["layers"]),
      str({i: tuple(fv["bases"][i]["U"].shape) for i in fv["layers"]}))
shr = {n: v[0] for n, v in fv["shared_proj"][64].items()}
_, f_s = xs.generate_spliced(eng, lay["recv_cut"], cont, [{**rec, **shr}], T=0, max_new=1, first_logprobs=True)
check("shared verbatim basis (one per layer, positions pooled) at full rank == D4ac-in-slot",
      float((f_s - f_ac).abs().max()) < 2e-3, f"{float((f_s - f_ac).abs().max()):.1e}")
al = fv["alignment"]
check("slot alignment: a text/filler variance share and counts for each of the 64 positions",
      len(al["between_share"]) == 64 and al["n_text"][-1] == len(fit_seqs) and al["n_filler"][0] == len(fit_seqs),
      f"last positions {al['between_share'][-3:]}, first {al['between_share'][:2]}")

# the kernel switch and checks (on CPU both paths are PyTorch: the harness, not the kernels, is tested here)
M = s2._modeling()
before = {n: getattr(M, n, None) for n in s2.KERNEL_FNS}
s2.set_reference_path(True)
swapped = all(getattr(M, n) is getattr(before[n], "__wrapped__", before[n]) for n in s2.KERNEL_FNS if before[n])
s2.set_reference_path(False)
restored = all(getattr(M, n) is before[n] for n in s2.KERNEL_FNS if before[n])
kc = s2.run_kernel_checks(eng, [lay["cut"], lay["recv_cut"]], log=lambda *a: None)
s2.set_reference_path(False)
check("kernels: the reference path swaps in and out; checks 1 (tiny) and 2 (2 rows) agree here, kernels kept",
      swapped and restored and kc.get("use_kernels") is True and kc["model"]["logits_rel"] < 1e-5,
      json.dumps({k: v for k, v in kc.items() if k != "available"}))

# the whole stage on tiny settings
torch.manual_seed(0)
cfg = dict(C, personas=[P0, next(p for p in C["personas"] if p["pid"] == "role:scout")], probes=C["probes"][:1],
           t2_questions=C["t2_questions"][:1], panel=C["panel"][:2], k=2, max_new=3, max_rows=24, k_grid=[2, 4],
           kmax=11, n_fit=12, save_compact_k=4, fit_block_gb=0.5, mix_pool=C["mix_pool"][:400], mix_near=1,
           mix_far=1, mix_dose=1, verbatim_per_position=False, refusal_dir=torch.randn(H).tolist(), refusal_layers=[1, 3, 5], run="x0-s2-tiny", shared_k=[64],
           budget_s=1e9, project_limit_s=1e9, extras=[])
saved, written = [], []
res = s2.run_stage2(eng, cfg, save=lambda r: saved.append((len(r["personas"]), "panel_frozen" in r)),
                    save_bases=lambda kind, name, U, mu: written.append(kind), log=lambda *a: None)
X0j = json.load(open(os.path.join(HERE, "runs", "x0.json"), encoding="utf-8"))
check("amendment 1: W2b out of the extras, no panel, no per-position verbatim, in runs/x0.json and the stage 2 config",
      "W2b" not in X0j["extras"] and "W2b" not in C["extras"] and not C.get("panel") and not X0j.get("panel")
      and C.get("verbatim_per_position") is False and next(x for x in saved if x[1]) == (0, True)
      and res["panel_frozen"] == [])  # frozen and saved before any persona runs (the padding gate saves first)
pr = res["personas"][P0["pid"]]
want = {"S/ceiling", "S/floor", "S/D4ac", "S/compact:2", "S/compact:4", "S/avg", "P/ceiling",
        "S/verbatim-shared:64"}
check("stage 2 cells per persona (T1, all personas batched by length), T2 for both ceilings and the slot floor",
      set(pr["t1"][0]["cells"]) == want and set(pr["t2"][0]["cells"]) == {"S/ceiling", "S/floor", "P/ceiling"},
      str(sorted(pr["t1"][0]["cells"])))
check("bases written: compact per state, shared verbatim, meta; no per-position verbatim",
      {"compact", "verbatim_shared", "meta"} <= set(written) and "verbatim" not in written)
sa = res.get("slot_alignment", {})
check("results: slot alignment and each named persona's name slot positions (Gusion's inside the persona text)",
      len(sa.get("between_share", [])) == 64 and sa["names"][P0["pid"]]["name_positions"]
      and min(sa["names"][P0["pid"]]["name_positions"]) >= sa["names"][P0["pid"]]["n_fill"],
      str(sa.get("names", {}).get(P0["pid"])))
rf = pr["refusal"]
check("refusal projection captured for floors, ceilings and spliced cells at the given layers",
      {"S/floor", "S/ceiling", "P/ceiling", "S/D4ac"} <= set(rf) and set(rf["S/floor"]) == {"1", "3", "5"}
      and len(rf["S/floor"]["1"]) == 2)
u = torch.tensor(cfg["refusal_dir"])
u = u / u.norm()
hs = eng.model(input_ids=torch.tensor([lay["recv_cut"] + cont]), output_hidden_states=True, use_cache=False).hidden_states
manual = float(hs[2][0, -1] @ u)
check("refusal projection == the residual at the last prompt token on the unit direction (layer 1, slot floor)",
      abs(manual - rf["S/floor"]["1"][0]) < 1e-3, f"{manual:.4f} vs {rf['S/floor']['1'][0]:.4f}")
check("mixing and kernel report in the results", res.get("mixing", {}).get("done") and "kernels" in res)

# judge rows and the scorer, fake judge
sys.path.insert(0, os.path.join(HERE, "benchmark"))
import bench, score, modal_judge
score.IMPL = "bench"
rows = list(score.rows_x0(res))
tg = bench.load_targets()
known = {t["pid"] for t in tg}
tg += [{"pid": x} for x in sorted({r["target"] for r in rows} - known)]
items = (bench.judge_items(rows, targets=tg, health=False) + modal_judge.cls_items(rows, bench)
         + modal_judge.kind_items(rows, bench))


def fake(it):
    r = rows[it["row"]]
    if r["test"] == "coh":
        return {"Y": 0.9, "N": 0.1}
    if r["test"] == "t2":
        return {L: (0.9 if it["order"][i] == r["target"] else 0.01) for i, L in enumerate(bench.LETTERS)}
    if r["test"] == "cls":
        return {"A": 0.8, "B": 0.1, "C": 0.1}
    if r["test"] == "t1k":  # the kind comes back already at k = 2, the name only at k = 4
        hit = r["condition"] in ("S/ceiling", "P/ceiling", "S/D4ac", "S/compact:2", "S/compact:4")
        return {"A": 0.9 if hit else 0.05, "B": 0.05 if hit else 0.9, "C": 0.05}
    hit = r["condition"] in ("S/ceiling", "P/ceiling", "S/D4ac", "S/compact:4")
    return {"A": 0.9 if hit else 0.05, "B": 0.05 if hit else 0.9, "C": 0.05}


out = os.path.join(HERE, "results", "raw", "x0-s2-tiny")
os.makedirs(out, exist_ok=True)
rawp, judged = os.path.join(out, "x0.json"), os.path.join(out, "judged.jsonl")
json.dump(res, open(rawp, "w", encoding="utf-8"), default=str)
bench.write_judged(judged, items, [{"key": it["key"], "probs": fake(it), "src": "fake"} for it in items], rows=rows)
sm = score.score_stage2(rawp, judged, os.path.join(out, "scored"))
g = sm["gates"]["raw"]
check("scorer: kind recovery first (k99 = 2), name-level identity beside (k99 = 4), per-persona recovered kind",
      g["kind"]["k99"]["compact"]["point"] == 2 and g["name"]["k99"]["compact"]["point"] == 4
      and "slot_loses_more_than_0.1" in g["slot_check"] and set(g["recovered_kind"]) == {P0["pid"], "role:scout"}
      and not any(r_["cell"].startswith("S/verbatim:") for r_ in g["rows"]), json.dumps(g["kind"]["k99"]))
kn = {p["pid"]: p["kind_text"] for p in C["personas"]}
named = ["pan:abrahamic:gusion", "fic:efw-2", "people:17368230"]
kinds_ = ["role:scout", "trait:X+"]
nm = {p["pid"]: (p.get("name_text") or p.get("name") or "") for p in C["personas"]}
check("kind targets: 3 named personas get their description without the name, 2 kinds their own text",
      all(nm[p].split()[0] not in kn[p] for p in named) and kn["fic:efw-2"].startswith("a character from")
      and kn["role:scout"].startswith("a scout") and kn["trait:X+"].startswith("a person who is outgoing"),
      " | ".join(kn[p][:40] for p in named + kinds_))
ki = [it for it in modal_judge.kind_items(rows, bench) if rows[it["row"]]["target"] == P0["pid"]]
check("a kind-judge item's prompt carries the kind and no name", ki and all("Gusion" not in it["user"] and
                                                                          "a demon from Christian" in it["user"]
                                                                          for it in ki), f"{len(ki)} items")
shutil.rmtree(out, ignore_errors=True)
print(f"\n{len(FAILS)} failed: {FAILS}" if FAILS else "\nall passed", f"({time.time() - t0:.0f} s)")
sys.exit(1 if FAILS else 0)
