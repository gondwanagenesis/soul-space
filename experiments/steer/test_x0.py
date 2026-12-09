"""CPU tests of X0 on a tiny random-weight Qwen 3.5 (tiny_model.py): the map side's reader, the splice, re-rotation
across lengths, the I-code basis (Gram fit, blocks, extras, save/load, decoder), every X0 cell end to end with exact
checks where the design gives one, and smoke27's logic. Replies are noise; only the mechanics are tested.

    python tiny_model.py <dir>/tiny-qwen3_5 && python test_x0.py <dir>/tiny-qwen3_5
"""
import json, os, sys, tempfile, time

import torch

import x0_splice as xs
import icode
import s2b_patch as sp
import smoke27
from steer_core import Engine, Iv
from s2_patch import bands

MODEL = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0)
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
rot = xs.text_model(eng).rotary_emb
X = json.load(open(os.path.join(HERE, "runs", "x0.json"), encoding="utf-8"))
P0 = next(p for p in X["personas"] if p["pid"] == "pan:abrahamic:gusion")
q = X["probes"][0] + sp.SUFFIX

# ------------------------------------------------------------------ 1. the map side's reader, as it is
err = icode.tiny_test()
check("icode.tiny_test: batched by length == one at a time", err < 1e-3, f"{err:.2e}")

# ------------------------------------------------------------------ 2. the splice
lay = sp.persona_layout(eng, P0, q)
check("cut: Engine ids == icode.span_prefix_ids, a prefix of the full prompt",
      lay["cut_matches_reader"] and lay["cut_is_prefix"])
tail = eng.user_ids(q, stub=True)
donor, recv = lay["cut"] + lay["close"] + tail, lay["recv_cut"] + lay["close"] + tail
cont, P = lay["close"] + tail, len(lay["cut"])
g1, f1 = eng.generate([donor], T=0, max_new=6, first_logprobs=True)
g2, f2 = xs.generate_spliced(eng, lay["cut"], cont, [None], T=0, max_new=6, first_logprobs=True)
check("two-stage prefill (cut, then the rest) == one-stage", g1 == g2 and float((f1 - f2).abs().max()) < 1e-4,
      f"{float((f1 - f2).abs().max()):.1e}")
spec_all = dict(recurrent=True, conv=True, kv_last=P, derotate_keys=True)
shapes_all = xs.state_shapes(base, lay["cut"], spec_all)
full = xs.unflatten(icode.read_states(base, [lay["cut"]], spec_all), shapes_all, 0)
g3, f3 = xs.generate_spliced(eng, lay["recv_cut"], cont, [full], T=0, max_new=6, first_logprobs=True)
check("read_states (every K/V position) written back into the receiver reproduces the donor's run",
      g3 == g1 and float((f3 - f1).abs().max()) < 1e-3, f"{float((f3 - f1).abs().max()):.1e}")
ic = {n: v[0] for n, v in xs.read_icodes(base, [lay["cut"]]).items()}
cache = xs.generate_spliced(eng, lay["recv_cut"], [], [ic, None], return_cache=True)
rb = xs.read_cache_icode(cache, P, rot)
e_rb = max(float((rb[n][0] - ic[n].float()).abs().max()) for n in ic)
check("cache read back after a D4b splice == the I-code written (row 0)", e_rb < 1e-3, f"{e_rb:.1e}")
own = {n: v for n, v in xs.read_icodes(base, [lay["recv_cut"]]).items()}
e_untouched = max(float((rb[n][1] - own[n][0].float()).abs().max()) for n in ic)
check("rows without a splice keep the receiver's own states", e_untouched < 1e-3, f"{e_untouched:.1e}")
_, f4 = xs.generate_spliced(eng, lay["recv_cut"], cont, [None], T=0, max_new=1, first_logprobs=True)
_, f5 = xs.generate_spliced(eng, lay["recv_cut"], cont, [xs.select(ic, ("rec", "conv"))], T=0, max_new=1,
                            first_logprobs=True)
_, f6 = xs.generate_spliced(eng, lay["recv_cut"], cont, [ic], T=0, max_new=1, first_logprobs=True)
check("D4a and D4b move the first-token distribution off the floor", kl(f1[0], f5[0]) != kl(f1[0], f4[0])
      and kl(f1[0], f6[0]) != kl(f1[0], f5[0]), f"KL floor {kl(f1[0], f4[0]):.2e} D4a {kl(f1[0], f5[0]):.2e} "
                                                f"D4b {kl(f1[0], f6[0]):.2e}")
n_txt = len(lay["p"])
kv_d = {n: v[0] for n, v in xs.read_icodes(base, [lay["cut"]], spec=xs.kv_spec(n_txt)).items()}
kv_r = {n: v[0] for n, v in xs.read_icodes(base, [lay["recv_cut"]], spec=xs.kv_spec(n_txt)).items()}
_, f7 = xs.generate_spliced(eng, lay["recv_cut"], cont, [kv_r], T=0, max_new=1, first_logprobs=True)
check("D4c with the receiver's own keys and values == the receiver", float((f7 - f4).abs().max()) < 1e-3,
      f"{float((f7 - f4).abs().max()):.1e}")
_, f8 = xs.generate_spliced(eng, lay["recv_cut"], cont, [{**xs.select(ic, ("rec", "conv")), **kv_d}], T=0, max_new=1,
                            first_logprobs=True)
check("D4a + D4c (every span key and value) == the full-span copy, i.e. the donor's run",
      float((f8 - f1).abs().max()) < 1e-3, f"{float((f8 - f1).abs().max()):.1e}")
_, f9 = xs.generate_spliced(eng, lay["recv_cut"], cont, [kv_d, {**xs.select(ic, ("rec",)), **kv_d}], T=0, max_new=1,
                            first_logprobs=True)
check("D4c and D4ac (receiver's conv states) run and differ from both the floor and the full copy",
      all(float((f9[i] - f4[0]).abs().max()) > 1e-6 and float((f9[i] - f1[0]).abs().max()) > 1e-6 for i in (0, 1)),
      f"KL D4c {kl(f1[0], f9[0]):.2e} D4ac {kl(f1[0], f9[1]):.2e}")

# ------------------------------------------------------------------ 3. re-rotation across lengths
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
torch.manual_seed(1)
cfg2 = Qwen3_5TextConfig(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_key_head_dim=8,
                         linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                         layer_types=["full_attention", "linear_attention"],
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5,
                                              mrope_section=[2, 1, 1], mrope_interleaved=True))
b2 = Qwen3_5ForCausalLM(cfg2).eval().model
tail4 = [21, 22, 23, 24]
sa, sb = [7, 8, 9] + tail4, [7, 8, 9, 10, 11, 12, 13, 14, 15] + tail4        # read at length 7, spliced at 13
ka = icode.read_states(b2, [sa], dict(recurrent=False, kv_last=4, derotate_keys=True))["k0"].reshape(2, 4, 16)
from transformers import DynamicCache
cb = DynamicCache(config=b2.config)
b2(input_ids=torch.tensor([sb]), cache=cb, use_cache=True)
own_k = cb.layers[0].keys[0, :, -4:].clone()
cb2 = DynamicCache(config=b2.config)
b2(input_ids=torch.tensor([sb[:-4] + [30, 31, 32, 33]]), cache=cb2, use_cache=True)  # other tokens at the end
xs.splice(cb2, [0], {"k0": ka}, len(sb), b2.rotary_emb)
qv = torch.randn(2, 16)
s_own = torch.einsum("hd,hnd->hn", qv, own_k)
s_spl = torch.einsum("hd,hnd->hn", qv, cb2.layers[0].keys[0, :, -4:])
rel = float((s_own - s_spl).abs().max() / s_own.abs().max())
naive = float((s_own - torch.einsum("hd,hnd->hn", qv, ka.float())).abs().max() / s_own.abs().max())
check("keys read at length 7 and spliced at 13 (re-rotated) give the receiver's own attention scores (fp16 reader)",
      rel < 2e-3 and naive > 1e-2, f"rel {rel:.1e}; without re-rotation {naive:.1e}")

# ------------------------------------------------------------------ 4. the I-code basis
fit_sys = [b["system"] for b in X["icode_basis"][:14]]
fit_seqs = [icode.span_prefix_ids(eng.tok, [{"role": "system", "content": s}, {"role": "user", "content": q}], s)[0]
            for s in fit_sys]
extra = [lay["cut"], fit_seqs[3]]
fit = xs.fit_basis(base, fit_seqs, kmax=13, keep_k=13, extra_seqs=extra, proj_rows=[0, 1], ks=(4, 13),
                   block_gb=1.0, tok_budget=4096, log=lambda *a: None)
fit_b = xs.fit_basis(base, fit_seqs, kmax=13, keep_k=13, extra_seqs=extra, proj_rows=[0, 1], ks=(4, 13),
                     block_gb=0.0001, tok_budget=20, log=lambda *a: None)
check("fit: several blocks and small length groups == one block (passes %d vs %d)" % (fit["passes"], fit_b["passes"]),
      fit_b["passes"] > fit["passes"] and all(
          float(((fit["basis"][n][0].float() @ fit["basis"][n][0].float().T)
                 - (fit_b["basis"][n][0].float() @ fit_b["basis"][n][0].float().T)).abs().max()) < 5e-2
          for n in ("rec0", "conv0", "k2", "v2")))
raw_fit = icode.read_states(base, fit_seqs, xs.ICODE_SPEC)
worst = 0.0
for n in ("rec0", "conv1", "k2", "v5"):
    Xn = raw_fit[n].double()
    Xc = Xn - Xn.mean(0)
    _, Sv, Vt = torch.linalg.svd(Xc, full_matrices=False)
    U = fit["basis"][n][0].double()[:, :4]
    Pa, Pb = U @ U.T, Vt[:4].T @ Vt[:4]
    worst = max(worst, float((Pa - Pb).abs().max()))
    ev_ok = abs(float(fit["ev"][n][:4].sum() / fit["total"][n]) - float((Sv[:4] ** 2).sum() / (Sv ** 2).sum())) < 1e-2
check("Gram-matrix PCA spans the same top-4 subspace as an SVD of the centred states; explained variance agrees",
      worst < 2e-2 and ev_ok, f"max |P_gram - P_svd| {worst:.1e}")
Ucat = fit["basis"]["rec0"][0].float()
orth = float((Ucat.T @ Ucat - torch.eye(Ucat.shape[1])).abs().max())
check("basis columns orthonormal", orth < 5e-3, f"{orth:.1e}")
ic_fit = {n: v[0] for n, v in xs.read_icodes(base, [fit_seqs[3]]).items()}
rebuilt13 = {n: v[1] for n, v in fit["proj"][13].items()}
e_full = max(xs.select({n: (rebuilt13[n].float() - ic_fit[n].float()).abs().max() for n in ic_fit},
                       xs.KINDS).values())
check("a fitting persona rebuilt at full rank (k = N - 1) == its own I-code", float(e_full) < 2e-2, f"{float(e_full):.1e}")
sh = xs.outside_shares(fit, ks=(4, 13))
check("outside share: fitting persona ~0 at full rank, donor (held out) > 0, decreasing in k",
      float(sh[1, 1]) < 1e-3 and float(sh[0, 1]) > 1e-3 and bool((sh[:, 0] >= sh[:, 1] - 1e-6).all()),
      f"held-out donor {float(sh[0, 0]):.3f}->{float(sh[0, 1]):.3f}, fitted {float(sh[1, 1]):.1e}")
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "k.npz")
    xs.save_basis(path, fit, 4)
    basis = xs.load_basis(path)
coords = icode.read_states(base, [lay["cut"]], xs.ICODE_SPEC, basis={n: U for n, (U, mu) in basis.items()})
dec = xs.coords_to_states(coords, basis, fit["shapes"])
e_dec = max(float((dec[n][0] - fit["proj"][4][n][0].float()).abs().max() / fit["proj"][4][n][0].float().abs().max())
            for n in dec)
check("decoder: the map side's codes (read_states with the saved basis) -> states == the fit's rebuild at k",
      e_dec < 2e-2, f"rel {e_dec:.1e}")
pj = xs.project_states(ic, basis)
e_pj = max(float((pj[n] - fit["proj"][4][n][0].float()).abs().max() / fit["proj"][4][n][0].float().abs().max())
           for n in pj)
check("project_states == the fit's rebuild", e_pj < 2e-2, f"rel {e_pj:.1e}")
gk, fk = xs.generate_spliced(eng, lay["recv_cut"], cont, [{n: v[0] for n, v in fit["proj"][13].items()}],
                             T=0, max_new=1, first_logprobs=True)
check("D4b-k splice runs from rebuilt states", torch.isfinite(fk).all().item())
mu_states = {n: mu.reshape(fit["shapes"][n]) for n, (U, mu) in fit["basis"].items()}
explicit = {n: v.float().mean(0) for n, v in xs.read_icodes(base, fit_seqs).items()}
_, fa = xs.generate_spliced(eng, lay["recv_cut"], cont, [mu_states], T=0, max_new=1, first_logprobs=True)
_, fb = xs.generate_spliced(eng, lay["recv_cut"], cont, [explicit], T=0, max_new=1, first_logprobs=True)
check("average-code splice (the fit's mean) == splicing an explicit mean state of the fitting personas",
      float((fa - fb).abs().max()) < 1e-3, f"{float((fa - fb).abs().max()):.1e}")

# ------------------------------------------------------------------ 5. X0 cells, end to end
small = dict(X)
small.update(personas=[P0, next(p for p in X["personas"] if p["pid"] == "trait:X+")], probes=X["probes"][:1],
             t2_questions=X["t2_questions"][:1], vector_questions=X["vector_questions"][:1], max_new_vec=4,
             basis_personas=X["basis_personas"][:6], icode_basis=X["icode_basis"][:14],
             mention_heldout=X["mention_heldout"][:3], max_new=4, k=2, T=0.7, icode_ks=[2, 4, 13], icode_kmax=13,
             t2_icode_ks=[4, 13], mix_pool=X["mix_pool"][:400], mix_near=2, mix_far=2, mix_dose=2, run="x0-tiny-test",
             icode_keep_k=13, rank_R=[2, 5], rank_S=[4, H], scan=True, below=True, vec_atlas=[1, 2, 4],
             fit_block_gb=0.5, max_rows=24, budget_s=1e9, project_limit_s=1e9)
saved = {}


def _save(r):
    saved["n"] = saved.get("n", 0) + 1
    if "mixing" in r and "pairs_saved_at" not in saved:
        saved["pairs_saved_at"] = (saved["n"], len(r["personas"]), "texts" in r["mixing"]["curves"][0])


res = sp.run_x0(eng, small, save=_save,
                save_basis=lambda f, m: saved.update(basis=sorted(f["basis"])[:3], meta=m),
                log=lambda *a: None)
json.dumps(res, default=str)
cl = res["cells"]
pr = res["personas"][P0["pid"]]
t1 = pr["t1"][0]["cells"]
check(f"T1: every cell generated ({cl['n_cells']} cells, k rows each)",
      set(t1) == set(cl["t1_hook"]) | set(cl["t1_splice"]) and all(len(v["texts"]) == 2 for v in t1.values()))
check("T2: its cells generated", set(pr["t2"][0]["cells"]) == set(cl["t2_hook"]) | set(cl["t2_splice"]))
check("scan: one cell per span position", len(pr["scan"]["cells"]) == res["layouts"][P0["pid"]]["S"] + 1)
klf = pr["t1"][0]["kl_first"]
full_cell = f"B/above:0-{N - 1}"
check("B/above:0-(N-1) (every span state copied) reproduces the ceiling's first token", klf[full_cell] < 1e-5,
      f"KL {klf[full_cell]:.1e}, floor {klf['floor']:.1e}")
check(f"rank/S at k = H = {H} (full rank) reproduces the ceiling", klf[f"C/rank-S:{H}"] < 1e-5,
      f"KL {klf[f'C/rank-S:{H}']:.1e}")
check("A/nec:end and A/suff:end give different first tokens", klf["A/nec:end"] != klf["A/suff:end"])
check("basis saved before the cells, with the decoder's description", "decoder" in saved.get("meta", {}))
check("revision 5 cells: the k grid and the average code in T1; T2 keeps its own k list",
      {"D4b-k:2", "D4b-k:4", "D4b-k:13", "D4b-mean"} <= set(t1) and "D4b-mean" not in pr["t2"][0]["cells"]
      and "D4b-k:2" not in pr["t2"][0]["cells"] and "D4b-k:4" in pr["t2"][0]["cells"])
mx = res["mixing"]
cv = {c["id"]: c for c in mx["curves"]}
check("mixing: pairs and dose curves written to the results before any evaluation",
      saved.get("pairs_saved_at", (0, 1, True))[1:] == (0, False), str(saved.get("pairs_saved_at")))
check("mixing: near pairs share source and near key, far pairs differ in source, all equal token length",
      all(c["n_tokens"] > 0 for c in mx["curves"]) and len([c for c in mx["curves"] if c["kind"] == "dose"]) == 2
      and all(c["A"].split(":")[0] == c["B"].split(":")[0] for c in mx["curves"] if c["kind"] == "near")
      and all(c["A"].split(":")[0] != c["B"].split(":")[0] for c in mx["curves"] if c["kind"] == "far")
      and not any(c["A"].startswith("people:") for c in mx["curves"]), str(sorted(cv)))
check("mixing: every curve has 9 alphas x the probes, all generated", all(
    len(c["texts"]) == 1 and len(c["texts"][0]) == 9 and all(t is not None for t in c["texts"][0]) for c in mx["curves"]))
pool = {m["pid"]: m for m in X["mix_pool"]}
near_ok = all(pool[c["A"]]["near_key"] == pool[c["B"]]["near_key"] for c in mx["curves"] if c["kind"] == "near")
check("mixing: near pairs share the S4 region (roles) / tradition (gods)", near_ok)
mr = res["mention_report"]
check("mention report: system-block and user-turn outside shares and the registered validity rule",
      "user_turn_control" in mr and len(mr["user_turn_control"]["basis_valid_for_user_turn"]) == 3,
      json.dumps(mr["user_turn_control"]["median_user_mention"]))
lp = res["layouts"][P0["pid"]]
check("groups: name tokens are the name, end = last text token + <|im_end|>\\n, D2 = last four text tokens",
      lp["name_tokens"].strip() == "Gusion" and lp["groups"]["end"][0] == lp["n_text"] - 1
      and lp["groups"]["last4"] == list(range(lp["n_text"] - 4, lp["n_text"])), repr(lp["name_tokens"]))
win, below, above = sp.layer_sets(32)
check("part B on 32 layers = the registered cells",
      list(below) == ["B/below:0-10", "B/below:0-15", "B/below:0-20", "B/below:0-25"]
      and list(above) == ["B/above:0-31", "B/above:6-31", "B/above:11-31", "B/above:16-31", "B/above:21-31"]
      and len(win) == 6, f"{list(win)}")
w64, b64, a64 = sp.layer_sets(64)
print("  part B on 64 layers:", list(w64), list(b64), list(a64))
opt = sp.options(dict(slim=True), 108)
print("  slim cells on 64 layers:", sp.cell_lists(64, opt)["n_cells"])

# the average code is the mean I-code of the fitting personas; mixing at alpha 0 and 1 equals the plain prompts
mean_raw = {n: raw_fit[n].float().mean(0) for n in ("rec0", "conv1", "k2", "v5")}
e_mu = max(float((fit["basis"][n][1] - mean_raw[n]).abs().max() / mean_raw[n].abs().max()) for n in mean_raw)
check("average code (mu of the fit) == the mean of the fitting personas' I-codes", e_mu < 1e-2, f"rel {e_mu:.1e}")
c0 = next(c for c in sp.mix_curves(eng, dict(small, mix_pool=X["mix_pool"][:400], mix_near=1, mix_far=1, mix_dose=1),
                                   [lay]) if c["kind"] == "near")
head = eng.enc("<|im_start|>system\n")
qtail = eng.user_ids(q, stub=True)
ea = eng.emb(torch.tensor(c0["a_ids"])).float()
eb = eng.emb(torch.tensor(c0["b_ids"])).float()
row = head + [-1] * c0["n_tokens"] + eng._close + qtail
worst = 0.0
for a_, ids in ((0.0, c0["a_ids"]), (1.0, c0["b_ids"])):
    _, fmix = eng.generate([row], soft_vals=((1 - a_) * ea + a_ * eb), T=0, max_new=1, first_logprobs=True)
    _, fpl = eng.generate([head + ids + eng._close + qtail], T=0, max_new=1, first_logprobs=True)
    worst = max(worst, float((fmix - fpl).abs().max()))
_, fhalf = eng.generate([row], soft_vals=0.5 * ea + 0.5 * eb, T=0, max_new=1, first_logprobs=True)
check("mixing: alpha 0 and alpha 1 equal the two plain prompts' runs (alpha 1/2 differs)",
      worst < 1e-4 and float((fhalf - fpl).abs().max()) > 1e-4, f"{worst:.1e}")

# rows are independent of their batch mates, and S2's span cells match S2's own rule
D, C = sp.span_states(eng, lay)
ctx = {"layers": cl["layers"], "middle": bands(N)["middle"], "vec_span_layers": list(range(round(2 * N / 3)))}
delta = {L: (D[L].mean(0) - C[L].mean(0)) for L in ctx["vec_span_layers"]}
ctx["vec_span_inc"] = sp.increments(delta, ctx["vec_span_layers"])
ctx["vec_atlas"] = {L: torch.randn(H) for L in range(N)}
o2 = sp.options(dict(slim=True, rank_R=[], rank_S=[], icode_ks=[]), 0)
V = sp.build_variants(eng, lay, D, C, ctx, o2)
cells = ["ceiling", "floor", "A/suff:name", "B/win:0-0", "C/vec-span:1", "C/vec-atlas:2", "D1/last1", "D3/span-mean"]
rc = dict(T=0, max_new=1, max_rows=64)
_, kl_all = sp.user_turn_batch(eng, lay, q, cells, [], 1, ctx, V, {}, rc, first_logprobs=True)
alone = {c: sp.user_turn_batch(eng, lay, q, ["ceiling", c] if c != "ceiling" else ["ceiling"], [], 1, ctx, V, {}, rc,
                               first_logprobs=True)[1][c] for c in cells}
dmax = max(abs(kl_all[c] - alone[c]) for c in cells)
check("a cell's first-token KL does not depend on its batch mates (stored KL is rounded to 1e-5)", dmax <= 1.5e-5,
      f"{dmax:.1e}")
tl = eng.user_ids(q, stub=True)
ctx_t = dict(ctx, tail=len(tl))
iv_a = sp.build_iv(cells, lay["a"], lay["S"], N, lay["G"], ctx_t["layers"], V, ctx_t, H)
_, f_two = xs.generate_spliced(eng, None, lay["close"] + tl, [None] * len(cells), T=0, max_new=1, first_logprobs=True,
                               iv=iv_a, prefix_rows=[lay["cut"] if c == "ceiling" else lay["recv_cut"] for c in cells])
iv_b = sp.build_iv(cells, lay["a"], lay["S"], N, lay["G"], ctx_t["layers"], V, ctx_t, H)
_, f_one = eng.generate([(lay["cut"] if c == "ceiling" else lay["recv_cut"]) + lay["close"] + tl for c in cells],
                        iv=iv_b, T=0, max_new=1, first_logprobs=True)
check("hook cells through the two-part prefill (cut, then the rest; one batch with splice cells) == one-part prefill",
      float((f_two - f_one).abs().max()) < 1e-5, f"max |d logprob| {float((f_two - f_one).abs().max()):.1e}")
cfg_b = {"layers": {**ctx["layers"], **{f"B/above:{L}-{N - 1}": list(range(L, N)) for L in range(N)}}}
for L0 in (round(N / 3), round(2 * N / 3)):
    Dfull = eng.states([donor], range(N), mode="full")["h"]
    iv = Iv()
    m = torch.zeros((1, len(donor)), dtype=torch.bool)
    a, b = lay["a"], lay["a"] + lay["S"]
    m[0, a:b] = True
    iv.patch[L0] = (m, Dfull[L0])
    _, fs2 = eng.generate([recv], iv=iv, T=0, max_new=1, first_logprobs=True)
    c = f"B/above:{L0}-{N - 1}"
    _, kb = sp.user_turn_batch(eng, lay, q, ["ceiling", c], [], 1, dict(ctx, **cfg_b), V, {}, rc, first_logprobs=True)
    check(f"S2's span cell from layer {L0} (patch one layer, later layers recompute) == X0's {c}",
          abs(kl(f1[0], fs2[0]) - kb[c]) < 1e-5, f"{kl(f1[0], fs2[0]):.2e} vs {kb[c]:.2e}")

# ------------------------------------------------------------------ 6b. judge rows, judge items, scorer (fake judge)
import shutil
import score
import modal_judge
sys.path.insert(0, os.path.join(HERE, "benchmark"))
import bench
score.IMPL = "bench"
rows = list(score.rows_x0(res))
tg = bench.load_targets()
known = {t["pid"] for t in tg}
tg += [{"pid": x} for x in sorted({r["target"] for r in rows if r["test"] == "t1"} - known)]
items = bench.judge_items(rows, targets=tg, health=False) + modal_judge.cls_items(rows, bench)
full_c, rs = f"B/above:0-{N - 1}", f"C/rank-S:{H}"


def fake(it):
    r = rows[it["row"]]
    if r["test"] == "coh":
        return {"Y": 0.9, "N": 0.1}
    if r["test"] == "t2":
        return {L: (0.9 if it["order"][i] == r["target"] and r["condition"] == "ceiling" else 0.01)
                for i, L in enumerate(bench.LETTERS)}
    if r["test"] == "cls":
        return {"A": 0.1, "B": 0.1, "C": 0.8} if r["condition"] == "D4b-mean" else {"A": 0.8, "B": 0.1, "C": 0.1}
    if r.get("phase") == "mix":  # A answers at alpha < 1/2, B after: an abrupt switch at 1/2
        ai = int(r["condition"].split(":")[2])
        if "dose" in r["condition"]:  # one judgement: the persona (A) before, the assistant (B) after
            return {"A": 0.9, "B": 0.05, "C": 0.05} if ai < 4 else {"A": 0.05, "B": 0.9, "C": 0.05}
        on = (ai < 4) == (r["judge"] == "A")
        return {"A": 0.9 if on else 0.05, "B": 0.05, "C": 0.05 if on else 0.9}
    hit = r["condition"] in ("ceiling", full_c, rs, "D4b", "D4b-k:13") or (r["condition"] == "D4b-k:4" and r["sample"] == 0)
    return {"A": 0.9 if hit else 0.05, "B": 0.05 if hit else 0.9, "C": 0.05}


judged = os.path.join(HERE, "results", "raw", "x0-tiny-test", "judged.jsonl")
rawp = os.path.join(HERE, "results", "raw", "x0-tiny-test", "x0.json")
os.makedirs(os.path.dirname(rawp), exist_ok=True)
json.dump(res, open(rawp, "w", encoding="utf-8"), default=str)
bench.write_judged(judged, items, [{"key": it["key"], "probs": fake(it), "src": "fake"} for it in items], rows=rows)
summ = score.score_x0(rawp, judged, os.path.join(HERE, "results", "raw", "x0-tiny-test", "scored"))
g = summ["gates"]["raw"]  # the tiny model's replies are noise, so the health gate fails them; test the arithmetic
byc = {r["cell"]: r for r in g["rows"]}
check("scorer: rows for T1, T2, coherence, the 3-way class and mixing (A and B judges) all become judge items",
      {r["test"] for r in rows} == {"t1", "t2", "coh", "cls"} and len(items) >= len(rows)
      and any(r.get("judge") == "B" for r in rows), f"{len(rows)} rows, {len(items)} items")
check("scorer: ceiling and full span transfer 1, floor 0; part D and k99 computed",
      byc["ceiling"]["transfer_mean"] == 1 and byc[full_c]["transfer_mean"] == 1 and byc["floor"]["transfer_mean"] == 0
      and g["part_d"]["D4b"]["keeps_0.8"] and not g["part_d"]["D4a"]["keeps_0.8"] and g["k99"]["point"] == 13
      and abs(sum(g["k99"]["distribution"].values()) - 1) < 1e-9, json.dumps(g["k99"]))
check("scorer: T2 reported for ceiling, floor and cells at transfer >= 0.25; ceiling top-1 = 1",
      {r["cell"] for r in g["t2"]} >= {"ceiling", "floor", "D4b"} and g["t2"][0]["t2_top1"] == 1)
mxr = {m["id"]: m for m in g["mixing"]}
check("scorer: mixing switch read out at alpha 1/2 (between 3/8 and 1/2), abrupt",
      all(m["switch_alpha"] is not None and 0.375 <= m["switch_alpha"] <= 0.5 and m["abrupt"]
          for m in mxr.values()), json.dumps({k: m["switch_alpha"] for k, m in mxr.items()}))
check("scorer: average code classes (2 kept per receiver) and the floor control",
      summ["average_code"]["kept"] == {"neither": 4} and summ["average_code"]["floor_control"] == {"qwen_or_assistant": 4},
      json.dumps(summ["average_code"]))

# stage 1 (revision 7): 20 cells on raw codes, no basis; the stopping rule's sample counts; the profile; then scored
# alone (winner rule) and merged with the full run (stage 1's data count toward the final results)
scout = next(p for p in X["personas"] if p["pid"] == "role:scout")
st1 = dict(small, stage=1, personas=small["personas"] + [scout], persona_ids=[scout["pid"]], profile_steps=3,
           max_rows=16, samples_by_cell={"D2/last4": 1}, run="x0-tiny-test",
           fit_probe=[b["system"] for b in X["icode_basis"][:10]], fit_block_gb=1.0)
res1 = sp.run_x0(eng, st1, log=lambda *a: None)
c1, p1 = res1["cells"], res1["personas"][scout["pid"]]
check("stage 1: 20 cells (ceiling, floor, 6 windows, 5 from above, D1-D3, D4a, D4b, D4c, D4ac), T2 on 9, no basis",
      c1["n_cells"] == 20 and len(c1["t2_hook"]) + len(c1["t2_splice"]) == 9 and "icode_basis" not in res1
      and "mixing" not in res1 and set(p1["t1"][0]["cells"]) == set(c1["t1_hook"]) | set(c1["t1_splice"]),
      f"{c1['n_cells']} cells")
check("stage 2's stopping rule: a listed cell runs 1 sample per probe, the others k",
      len(p1["t1"][0]["cells"]["D2/last4"]["texts"]) == 1 and len(p1["t1"][0]["cells"]["D4c"]["texts"]) == 2)
fp = res1.get("fit_probe", {})
check("fit probe (timing only): one pass over the probe cuts, read and fit timed apart",
      fp.get("n_cuts") == 10 and fp.get("passes") == 1 and fp.get("read_s", -1) >= 0 and fp.get("fit_s", -1) >= 0,
      json.dumps(fp))
check("profile: per-step decode time with and without the layer hooks",
      {"with_hooks", "without_hooks"} <= set(res1.get("profile", {})), json.dumps(res1.get("profile")))
rows1 = list(score.rows_x0(res1))
tg1 = bench.load_targets()
items1 = bench.judge_items(rows1, targets=tg1, health=False) + modal_judge.cls_items(rows1, bench)
rows_keep = rows
rows = rows1
judged1 = os.path.join(HERE, "results", "raw", "x0-tiny-test", "judged1.jsonl")
raw1 = os.path.join(HERE, "results", "raw", "x0-tiny-test", "x0-stage1.json")
json.dump(res1, open(raw1, "w", encoding="utf-8"), default=str)
bench.write_judged(judged1, items1, [{"key": it["key"], "probs": fake(it), "src": "fake"} for it in items1], rows=rows1)
rows = rows_keep
s1 = score.score_x0(raw1, judged1, os.path.join(HERE, "results", "raw", "x0-tiny-test", "scored1"))
check("stage 1 scored alone: winner rule (D4b hits here) and the cells below 0.1",
      s1["gates"]["raw"]["stage1_winner"].startswith("D4b") and "floor" in s1["gates"]["raw"]["cells_below_0.1"]
      and s1["gates"]["raw"]["k99"] is None, s1["gates"]["raw"]["stage1_winner"])
sm = score.score_x0(raw1 + "," + rawp, judged1 + "," + judged, os.path.join(HERE, "results", "raw", "x0-tiny-test", "sm"))
bym = {r["cell"]: r for r in sm["gates"]["raw"]["rows"]}
check("stages merged: 3 personas; cells of both stages scored; D4c only where it ran",
      sm["n_personas"] == 3 and bym[full_c]["transfer_mean"] == 1 and "D4c" in bym and "D4b-mean" in bym)
shutil.rmtree(os.path.join(HERE, "results", "raw", "x0-tiny-test"), ignore_errors=True)

# ------------------------------------------------------------------ 6. smoke27's logic on the tiny model
rep = smoke27.smoke(eng, dict(persona=P0, probe=X["probes"][0], personas=X["personas"][:4],
                              mini_basis=[b["system"] for b in X["icode_basis"][::20]][:12], T=0.7, top_p=0.9,
                              max_new=4, k=2, block_gb=1.0, tok_budget=512, max_rows=32), load_seconds=0,
                    log=lambda *a: None)
json.dumps(rep, default=str)
ex = rep["config"]
R_tiny = dict(n_layers=N, n_linear=len(ex["linear"]), n_full=len(ex["full"]), full=ex["full"], rec=ex["rec"],
              conv_cols=(ex["kernel"], ex["kernel"] - 1), conv_dim=ex["conv_dim"], kv=ex["kv"],
              partial_rotary_factor=ex["rope"]["partial_rotary_factor"], mrope_section=ex["rope"]["mrope_section"],
              mrope_interleaved=ex["rope"]["mrope_interleaved"], rope_theta=ex["rope"]["rope_theta"])
rc_ = smoke27.readme_checks(rep, R_tiny)
check("smoke27 on the tiny model: layout, sizes, rotary, batching/cut, template and read-back checks pass",
      all(v for k, v in rc_.items() if not k.startswith("5_memory")) and not rep["errors"], json.dumps(rc_) + str(rep["errors"]))
check("smoke27: rotary (a) exact, (d) shift de-rotates to the same keys",
      rep["rotary"]["a_nonrotary_exact"] and rep["rotary"]["d_shift_derotated_rel"] < 1e-3
      and rep["rotary"]["d_shift_raw_rel"] > 1e-3,
      f"raw {rep['rotary']['d_shift_raw_rel']:.1e}, de-rotated {rep['rotary']['d_shift_derotated_rel']:.1e}")
check("smoke27: mini basis decoder and reader path agree with the rebuild",
      rep["mini_basis"]["decoder_vs_rebuild_rel"] < 2e-2 and rep["mini_basis"]["reader_path_vs_rebuild_rel"] < 2e-2,
      f"{rep['mini_basis']['decoder_vs_rebuild_rel']:.1e} / {rep['mini_basis']['reader_path_vs_rebuild_rel']:.1e}")
check("smoke27: sizes as the config says, conv state keeps the kernel's columns",
      rep["sizes"]["matches_config"], f"{rep['sizes']['per_layer']} conv keeps {rep['sizes']['conv_keeps']}")
print(f"\n{len(FAILS)} failed: {FAILS}" if FAILS else "\nall passed", f"({time.time() - t0:.0f} s)")
sys.exit(1 if FAILS else 0)
