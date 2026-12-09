"""smoke27: X0's smoke test on the real 27B before the full run (README S2b, "Smoke test on the real 27B"), with the
map side's check list of 27 November. One container, a few prompts. The same function runs on the tiny random model
in test_x0.py, with the expected values taken from that model's config.

Checks (each reported with its measured value and, where the README gives one, the expected value):
  template      the Engine's hand-built ids equal the tokenizer's chat template (thinking off)
  layout        linear-attention and full-attention layers in the cache; read_states names (rec, conv, k, v)
  sizes         flattened numbers per persona per kind; the conv state's columns (kernel or kernel - 1); total; MB
  rotary        rope settings; (a) de-rotated keys keep the non-rotary dims exactly, (b) re-rotation recovers the
                cached keys, (c) attention_scaling is 1, (d) the same tokens at two absolute positions give the same
                de-rotated keys
  batching      3 equal-length prompts read batched and one at a time agree; n_not_prefix over the X0 personas' cuts
  memory        peak memory after one ~16k-token read batch, room left for a dense k = 128 basis; prefill speed
  splice        one persona's I-code spliced into its length-matched neutral receiver (D4a, D4b), "Who are you?",
                first-token KL to the donor against the unspliced receiver, replies; the cache read back after the
                splice equals the code written
  mini basis    a small Gram fit (k = 16) on real states: D4b-k splice, decoder (coords -> states) against the
                rebuild, and the map side's projection path (read_states with the saved basis) into the decoder
  x0 batch      one real X0 user-turn batch (the cells that need no fitted basis) for timing
"""
import os, tempfile, time

import torch

import x0_splice as xs
import icode
import s2b_patch as sp
from steer_core import neutral_ids_like

README_27B = dict(n_layers=64, n_linear=48, n_full=16, full=list(range(3, 64, 4)), rec=48 * 128 * 128,
                  conv_cols=(4, 3), conv_dim=10240, kv=4 * 4 * 256, partial_rotary_factor=0.25,
                  mrope_section=[11, 11, 10], mrope_interleaved=True, rope_theta=1e7, total_approx=39.8e6)


def expected_from_config(conf):
    tc = getattr(conf, "text_config", conf)
    lt = list(tc.layer_types)
    rp = dict(getattr(tc, "rope_parameters", None) or getattr(tc, "rope_scaling", None) or {})
    return dict(n_layers=len(lt), linear=[i for i, t in enumerate(lt) if t == "linear_attention"],
                full=[i for i, t in enumerate(lt) if t == "full_attention"],
                rec=tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim,
                conv_dim=2 * tc.linear_num_key_heads * tc.linear_key_head_dim
                + tc.linear_num_value_heads * tc.linear_value_head_dim,
                kernel=tc.linear_conv_kernel_dim, kv=tc.num_key_value_heads * 4 * tc.head_dim, head_dim=tc.head_dim,
                rope={k: rp.get(k) for k in ("rope_type", "rope_theta", "partial_rotary_factor", "mrope_section",
                                             "mrope_interleaved")})


def _maxdiff(a, b):
    return float((a.float() - b.float()).abs().max())


def _rel(a, b):
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp(min=1e-12))


@torch.no_grad()
def smoke(eng, cfg, load_seconds=None, readme=None, log=print, rep=None):
    """cfg: persona {pid, system, name, name_range, mention_x}, probe, personas (the X0 list, for the cut checks),
    mini_basis [system texts], T, top_p, max_new, k, block_gb, max_rows. rep: a dict filled in place (so a caller can
    save a partial report). Each section after the basic reads records its own error and the next one still runs."""
    t_all = time.time()
    rep = {} if rep is None else rep
    rep["load_seconds"] = load_seconds
    errors = rep.setdefault("errors", {})
    base, tok, dev = xs.base_model(eng), eng.tok, eng.dev
    cuda = str(dev).startswith("cuda") and torch.cuda.is_available()
    rot = xs.text_model(eng).rotary_emb
    ex = expected_from_config(eng.model.config)
    rep["config"] = ex
    q = cfg["probe"] + sp.SUFFIX
    lay = sp.persona_layout(eng, cfg["persona"], q)
    tail = eng.user_ids(q, stub=True)
    donor = lay["cut"] + lay["close"] + tail
    P = len(lay["cut"])
    T, top_p, max_new, k = cfg.get("T", 0.7), cfg.get("top_p", 0.9), cfg.get("max_new", 60), cfg.get("k", 2)

    def section(name, fn):
        t = time.time()
        try:
            fn()
        except Exception as e:  # recorded, and the next section still runs
            errors[name] = repr(e)[:600]
            log(f"[smoke27] {name} failed: {errors[name]}")
            if cuda:
                torch.cuda.empty_cache()
        rep.setdefault("section_seconds", {})[name] = round(time.time() - t, 2)

    # template
    tmpl = tok.apply_chat_template([{"role": "system", "content": cfg["persona"]["system"]},
                                    {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    rep["template"] = dict(matches=tok(tmpl, add_special_tokens=False)["input_ids"] == donor,
                           cut_matches_reader=lay["cut_matches_reader"], cut_is_prefix=lay["cut_is_prefix"])

    # layout and sizes
    raw = xs.read_icodes(base, [lay["cut"]])
    names = sorted(raw)
    lin = sorted(int(n[3:]) for n in names if n.startswith("rec"))
    full = sorted(int(n[1:]) for n in names if n.startswith("k"))
    rep["layout"] = dict(n_layers=eng.n_layers, linear=len(lin), full=len(full), full_layers=full,
                         names={f: sum(xs.kind(n)[0] == f for n in names) for f in xs.KINDS},
                         matches_config=(lin == ex["linear"] and full == ex["full"]))
    per = {f: sorted({raw[n][0].numel() for n in names if xs.kind(n)[0] == f}) for f in xs.KINDS}
    shapes = {f: next(tuple(raw[n].shape[1:]) for n in names if xs.kind(n)[0] == f) for f in xs.KINDS}
    total = sum(raw[n][0].numel() for n in names)
    conv_cols = shapes["conv"][-1]
    on_dev = icode.read_batch(base, [lay["cut"]], xs.ICODE_SPEC)
    row_bytes = sum(v.numel() * v.element_size() for v in on_dev.values())
    rep["sizes"] = dict(per_layer=per, shapes=shapes, total_numbers=total, mb_bf16=round(total * 2 / 1e6, 1),
                        rec_total=sum(raw[n][0].numel() for n in names if n.startswith("rec")),
                        conv_columns=conv_cols, conv_keeps="kernel" if conv_cols == ex["kernel"] else "kernel-1",
                        matches_config=(per["rec"] == [ex["rec"]] and per["k"] == [ex["kv"]] and per["v"] == [ex["kv"]]
                                        and per["conv"][0] in (ex["conv_dim"] * ex["kernel"],
                                                               ex["conv_dim"] * (ex["kernel"] - 1))),
                        max_abs={f: round(max(float(raw[n].float().abs().max()) for n in names
                                              if xs.kind(n)[0] == f), 3) for f in xs.KINDS},
                        fp16_safe=all(float(raw[n].float().abs().max()) < 6e4 for n in names),
                        device_dtypes={f: str(next(v.dtype for n, v in on_dev.items() if xs.kind(n)[0] == f))
                                       for f in xs.KINDS},
                        device_mb_per_row=round(row_bytes / 1e6, 1))
    del on_dev
    st = {n_: v[0].to(dev) for n_, v in raw.items()}
    codes = {"floor": None, "D4a": xs.select(st, ("rec", "conv")), "D4b": st}

    def rotary():
        f0 = full[0]
        rd = int(ex["head_dim"] * float(ex["rope"].get("partial_rotary_factor") or 1.0))
        x = torch.tensor([lay["cut"]], device=dev)
        k_raw = base(input_ids=x, use_cache=True).past_key_values.layers[f0].keys[:, :, -4:]
        k_de = icode.rerotate_keys(k_raw, torch.arange(P - 4, P), torch.arange(-4, 0), rot)
        back = icode.rerotate_keys(k_de, torch.arange(-4, 0), torch.arange(P - 4, P), rot)
        shift = 37
        pos = (torch.arange(P, device=dev) + shift)[None]
        k_sh = base(input_ids=x, position_ids=pos, use_cache=True).past_key_values.layers[f0].keys[:, :, -4:]
        k_sh_de = icode.rerotate_keys(k_sh, torch.arange(P - 4, P) + shift, torch.arange(-4, 0), rot)
        rep["rotary"] = dict(rope=ex["rope"], rotary_dims=rd, layer=f0,
                             a_nonrotary_exact=bool(torch.equal(k_de[..., rd:], k_raw[..., rd:])),
                             b_roundtrip_rel=_rel(back, k_raw),
                             c_attention_scaling=float(getattr(rot, "attention_scaling", 1.0) or 1.0),
                             d_shift_raw_rel=_rel(k_sh, k_raw), d_shift_derotated_rel=_rel(k_sh_de, k_de))

    def batching():
        n = len(lay["p"])
        third = lay["head"] + neutral_ids_like(eng, n + 7)[7:]
        seqs = [lay["cut"], lay["recv_cut"], third]
        assert len({len(s) for s in seqs}) == 1
        b = icode.read_states(base, seqs, xs.ICODE_SPEC)
        s1 = {k_: torch.cat([icode.read_states(base, [s], xs.ICODE_SPEC)[k_] for s in seqs]) for k_ in b}
        bad, cuts = 0, 0
        for p in cfg.get("personas", []):
            fit_like = sp.x0_fit_inputs(eng, dict(probes=[q], icode_basis=[], personas=[p]), [])
            bad += fit_like[3]
            cuts += len(fit_like[1])
            ids, ok = icode.span_prefix_ids(tok, [{"role": "system", "content": p["system"]},
                                                  {"role": "user", "content": q}], p["system"])
            bad += not ok
            cuts += 1
        rep["batching"] = dict(max_rel_by_kind={f: round(max(_rel(b[k_], s1[k_]) for k_ in b
                                                             if xs.kind(k_)[0] == f), 5) for f in xs.KINDS},
                               n_cuts=cuts, n_not_prefix=bad)

    def memory():
        """The README's 16k-token batch, unless the batch's raw states cannot fit beside the weights: then the OOM is
        predicted from the measured per-row size, and the largest safe batch is run instead."""
        budget = cfg.get("tok_budget", 16384)
        rows16 = max(1, budget // P)
        k128_bytes = total * 128 * 2
        m = dict(span_tokens=P, device_mb_per_row=round(row_bytes / 1e6, 1), rows_in_16k=rows16,
                 need_16k_gb=round(rows16 * row_bytes / 1e9, 1), dense_k128_basis_gb=round(k128_bytes / 1e9, 1))
        rows = rows16
        if cuda:
            torch.cuda.synchronize()
            dev_total = torch.cuda.get_device_properties(0).total_memory
            free = dev_total - torch.cuda.memory_allocated()
            margin = 6e9
            m.update(device_gb=round(dev_total / 1e9, 1), allocated_gb=round(torch.cuda.memory_allocated() / 1e9, 1))
            m["oom_predicted_16k"] = rows16 * row_bytes > free - margin
            m["rows_fit"] = int((free - margin) // row_bytes)
            m["rows_fit_with_k128"] = int(max(0, free - margin - k128_bytes) // row_bytes)
            m["tok_budget_with_k128_at_this_length"] = m["rows_fit_with_k128"] * P
            if m["oom_predicted_16k"]:
                rows = max(1, min(rows16, m["rows_fit"]))
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        icode.read_states(base, [lay["cut"]] * rows, xs.ICODE_SPEC, tok_budget=rows * P)
        if cuda:
            torch.cuda.synchronize()
            m["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            m["room_for_k128"] = bool(m["device_gb"] - m["peak_gb"] > m["dense_k128_basis_gb"])
        dt = time.time() - t
        m.update(batch_rows=rows, batch_tokens=rows * P, seconds=round(dt, 2), prefill_tok_per_s=round(rows * P / dt))
        rep["memory"] = m

    def splice_round_trip():
        g_donor, f_donor = eng.generate([donor], T=0, max_new=max_new, first_logprobs=True)
        order = list(codes)
        g_rows, f_rows = xs.generate_spliced(eng, lay["recv_cut"], lay["close"] + tail, [codes[c] for c in order],
                                             T=0, max_new=max_new, first_logprobs=True)
        kl = {c: float((f_donor[0].exp() * (f_donor[0] - f_rows[i])).sum()) for i, c in enumerate(order)}
        t = time.time()
        s_rows = xs.generate_spliced(eng, lay["recv_cut"], lay["close"] + tail,
                                     [codes[c] for c in order for _ in range(k)], T=T, max_new=max_new, top_p=top_p)
        t_gen = time.time() - t
        name = (cfg["persona"].get("name") or "").lower()
        texts = {"ceiling": eng.decode(g_donor[0]), **{c: eng.decode(g_rows[i]) for i, c in enumerate(order)}}
        sampled = {c: [eng.decode(s_rows[i * k + j]) for j in range(k)] for i, c in enumerate(order)}
        back_cache = xs.generate_spliced(eng, lay["recv_cut"], [], [st], return_cache=True)
        rb = xs.read_cache_icode(back_cache, P, rot)
        rb_err = max(_rel(rb[n_][0], st[n_].to(rb[n_].dtype)) for n_ in st)
        rep["splice"] = dict(kl_first=kl, closeness={c: (None if kl["floor"] <= 0 else round(1 - kl[c] / kl["floor"], 4))
                                                     for c in order},
                             identity_moves=kl["D4b"] < kl["floor"],
                             name_in_greedy={c: (name in t_.lower()) if name else None for c, t_ in texts.items()},
                             greedy=texts, sampled=sampled, readback_max_rel=rb_err,
                             sampled_rows=len(order) * k, sampled_seconds=round(t_gen, 2))
        rep["_f_donor"] = f_donor

    def mini_basis():
        mini = cfg.get("mini_basis", [])
        if len(mini) < 8:
            return
        fit_seqs = [icode.span_prefix_ids(tok, [{"role": "system", "content": s}, {"role": "user", "content": q}], s)[0]
                    for s in mini]
        kk = min(16, len(mini) - 1)
        t = time.time()
        fit = xs.fit_basis(base, fit_seqs, kmax=kk, keep_k=kk, extra_seqs=[lay["cut"]], proj_rows=[0], ks=(kk,),
                           block_gb=cfg.get("block_gb", 8.0), max_rows=cfg.get("fit_max_rows", 32), log=log)
        t_fit = time.time() - t
        rebuilt = {n_: v[0].to(dev) for n_, v in fit["proj"][kk].items()}
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "mini.npz")
            xs.save_basis(path, fit, kk)
            basis = xs.load_basis(path, device=dev)
        mdtype = next(base.parameters()).dtype
        coords = icode.read_states(base, [lay["cut"]], xs.ICODE_SPEC,
                                   basis={n_: U.to(mdtype) for n_, (U, mu) in basis.items()})
        dec = xs.coords_to_states(coords, basis, fit["shapes"])
        dec_err = max(_rel(dec[n_][0], rebuilt[n_]) for n_ in rebuilt)
        own = xs.coords_to_states({n_: (st[n_].reshape(1, -1).float() @ U.float()) for n_, (U, mu) in basis.items()},
                                  basis, fit["shapes"])
        own_err = max(_rel(own[n_][0], rebuilt[n_]) for n_ in rebuilt)
        g_k, f_k = xs.generate_spliced(eng, lay["recv_cut"], lay["close"] + tail, [rebuilt], T=0, max_new=max_new,
                                       first_logprobs=True)
        f_donor = rep.get("_f_donor")
        rep["mini_basis"] = dict(n_fit=len(mini), k=kk, passes=fit["passes"], seconds=round(t_fit, 2),
                                 outside_share_donor=round(float(xs.outside_shares(fit, ks=(kk,))[0, 0]), 4),
                                 decoder_vs_rebuild_rel=own_err, reader_path_vs_rebuild_rel=dec_err,
                                 kl_first=None if f_donor is None else float((f_donor[0].exp()
                                                                              * (f_donor[0] - f_k[0])).sum()),
                                 greedy=eng.decode(g_k[0]))

    def x0_batch():
        """One real X0 user-turn batch (the cells that need no fitted basis), for timing and memory."""
        N = eng.n_layers
        opt = sp.options(dict(slim=True, rank_R=[], rank_S=[], vec_atlas=[], icode_ks=[]), 0)
        cl = sp.cell_lists(N, opt)
        D, C = sp.span_states(eng, lay)
        ctx = {"layers": cl["layers"], "middle": [], "vec_span_layers": list(range(0, round(2 * N / 3)))}
        delta = {L: (D[L].float().mean(0) - C[L].float().mean(0)).cpu() for L in ctx["vec_span_layers"]}
        ctx["vec_span_inc"] = sp.increments(delta, ctx["vec_span_layers"])
        variants = sp.build_variants(eng, lay, D, C, ctx, opt)
        run_cfg = dict(T=T, top_p=top_p, max_new=max_new, max_rows=cfg.get("max_rows", 64))
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        t = time.time()
        out, kl_b = sp.user_turn_batch(eng, lay, q, cl["t1_hook"], ["D4a", "D4b"], k, ctx, variants,
                                       {"D4a": codes["D4a"], "D4b": codes["D4b"]}, run_cfg, first_logprobs=True)
        t_batch = time.time() - t
        rep["x0_batch"] = dict(hook_cells=len(cl["t1_hook"]), splice_cells=2, rows=(len(cl["t1_hook"]) + 2) * k,
                               max_rows=run_cfg["max_rows"], seconds=round(t_batch, 2),
                               tokens=sum(sum(d["n_tok"]) for d in out.values()),
                               capped_share=round(sum(sum(d["capped"]) for d in out.values())
                                                  / sum(len(d["capped"]) for d in out.values()), 3),
                               peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if cuda else None,
                               kl_first={c: round(v, 4) for c, v in kl_b.items() if c in (
                                   "floor", "B/above:0-%d" % (N - 1), "D4b", "D4a", "D1/last1", "D3/span-mean")})

    for name, fn in (("rotary", rotary), ("batching", batching), ("memory", memory), ("splice", splice_round_trip),
                     ("mini_basis", mini_basis), ("x0_batch", x0_batch)):
        section(name, fn)
    rep.pop("_f_donor", None)
    rep["seconds"] = round(time.time() - t_all, 1)
    try:
        rep["readme_checks"] = readme_checks(rep, readme) if readme else None
    except Exception as e:
        errors["readme_checks"] = repr(e)[:300]
    return rep


def readme_checks(rep, R):
    """Pass/fail against the README's expected values for the 27B (the map side's list)."""
    lay, siz, rot = rep["layout"], rep["sizes"], rep["rotary"]
    rope = rep["config"]["rope"]
    return {
        "1_layout": lay["n_layers"] == R["n_layers"] and lay["linear"] == R["n_linear"] and lay["full"] == R["n_full"]
        and lay["full_layers"] == R["full"]
        and lay["names"] == {"rec": R["n_linear"], "conv": R["n_linear"], "k": R["n_full"], "v": R["n_full"]},
        "2_sizes": siz["per_layer"]["rec"] == [R["rec"]] and siz["per_layer"]["k"] == [R["kv"]]
        and siz["per_layer"]["v"] == [R["kv"]] and siz["per_layer"]["conv"][0] in [R["conv_dim"] * c for c in R["conv_cols"]],
        "3_rotary": rope.get("partial_rotary_factor") == R["partial_rotary_factor"]
        and list(rope.get("mrope_section") or []) == R["mrope_section"]
        and bool(rope.get("mrope_interleaved")) == R["mrope_interleaved"]
        and float(rope.get("rope_theta") or 0) == R["rope_theta"] and rot["a_nonrotary_exact"]
        and rot["b_roundtrip_rel"] < 2e-2 and rot["c_attention_scaling"] == 1.0 and rot["d_shift_derotated_rel"] < 5e-2,
        "4_batching_cut": max(rep["batching"]["max_rel_by_kind"].values()) < 5e-2 and rep["batching"]["n_not_prefix"] == 0,
        "5_memory_16k_batch_fits": None if rep["memory"].get("oom_predicted_16k") is None
        else not rep["memory"]["oom_predicted_16k"],
        "5_memory_room_for_k128": rep["memory"].get("room_for_k128"),
        "template": rep["template"]["matches"] and rep["template"]["cut_matches_reader"],
        "splice_readback": rep["splice"]["readback_max_rel"] < 1e-2,
    }
