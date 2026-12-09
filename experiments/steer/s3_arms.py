"""S3, strategy tournament: which way of installing a persona passes T1-T5. Pre-registered in README.md (S3).

Arms (9B unless noted). "on" = the arm's intervention is present at every turn; "off" = it is removed after turn 3 (S0),
after which only the conversation text remains (every turn re-reads the whole history, so "off" turns see the earlier
replies but no steering, no persona prompt, no intro turn and no soft tokens).
  floor       no system prompt, nothing else (the unsteered model)
  prompt      the persona's system prompt (the ceiling)
  prompt_cfg  the same with classifier-free guidance against the no-prompt run, gamma = P['gamma']
  add1        persona vector (prompted mean reply state minus default) x strength at one layer, every token
  addband     at every band layer l, (strength / band width) x that layer's own persona vector, every token
  addall      the same over all layers (width = number of layers)
              The strength is swept over 5 levels on calibration personas (sweep below); score.py picks, per arm,
              the best level that passes T5, and the full battery runs at that level.
  clamp8/32   every token's coordinates in the top-8 / top-32 persona subspace of each band layer set to the
              target's coordinates (setting, not adding)
  lasttok     S2's last-token transfer: donor = persona prompt, receiver = neutral system text of the same length;
              the donor's outputs at the last prompt token replace the receiver's over the S2-chosen band
  priorturn   no system prompt; the conversation opens with user 'Hello!' and the persona text, in the first
              person, as the assistant's reply
  vp          (2B) learned soft tokens in the system block, from vprompt.py
"""
import time, math
import torch
from steer_core import Iv, SOFT_ID, neutral_ids_like
from s2_patch import bands

ARMS_9B = ["floor", "prompt", "prompt_cfg", "add1", "addband", "addall", "clamp8", "clamp32", "lasttok", "priorturn"]
ADD_ARMS = ["add1", "addband", "addall"]


# ------------------------------------------------------------------------------------------ persona vectors
@torch.no_grad()
def mean_reply_states(eng, systems, questions, T, max_new, batch=64, log=print):
    """Mean layer outputs over reply tokens (in context), averaged over questions, for each system text (None =
    default, no system prompt). Returns {key: tensor [N, H] float32 on CPU} and sample texts."""
    N = eng.n_layers
    jobs = [(key, sys, q) for key, sys in systems.items() for q in questions]
    sums = {key: torch.zeros(N, eng.hidden) for key in systems}
    cnt = {key: 0 for key in systems}
    texts = {}
    for c in range(0, len(jobs), batch):
        chunk = jobs[c:c + batch]
        rows = [eng.chat(system=s, user=q)[0] for _, s, q in chunk]
        reps = eng.generate(rows, T=T, max_new=max_new)
        ok = [i for i, r in enumerate(reps) if len(r) > 1]
        if not ok:
            continue
        H = eng.states([rows[i] + reps[i] for i in ok], range(N),
                       spans=[(len(rows[i]), len(rows[i]) + len(reps[i])) for i in ok], mode="mean")["h"]
        M = torch.stack([H[L] for L in range(N)], 1).cpu()  # [b, N, H]
        for j, i in enumerate(ok):
            key = chunk[i][0]
            sums[key] += M[j]
            cnt[key] += 1
            texts.setdefault(key, eng.decode(reps[i])[:300])
        log(f"[vectors] {min(c + batch, len(jobs))}/{len(jobs)} replies")
    return {k: sums[k] / max(1, cnt[k]) for k in systems}, texts


def basis_from_means(means, keys, layers, K=32):
    """Per-layer PCA over persona mean states. Returns {L: (U [H,K], mu [H], evr [K])}."""
    out = {}
    for L in layers:
        X = torch.stack([means[k][L] for k in keys]).double()
        mu = X.mean(0)
        U, S, Vt = torch.linalg.svd(X - mu, full_matrices=False)
        Kk = min(K, Vt.shape[0])
        evr = (S ** 2 / (S ** 2).sum())[:Kk]
        out[L] = (Vt[:Kk].T.float().contiguous(), mu.float(), evr.float())
    return out


# ------------------------------------------------------------------------------------------ the tournament
def pack(idx, lengths, max_rows, tok_budget):
    """Indices sorted by length, split so that rows <= max_rows and rows * longest <= tok_budget."""
    order = sorted(range(len(idx)), key=lambda j: lengths[j])
    batch = []
    for j in order:
        if batch and (len(batch) >= max_rows or (len(batch) + 1) * lengths[j] > tok_budget):
            yield batch
            batch = []
        batch.append(idx[j])
    if batch:
        yield batch


class Tour:
    """P (params): T, top_p, gamma, alpha {add arm: strength}, L1, band [layers], last_band [layers],
    basis {L: (U, mu, evr)}, vec {pid: [N,H]}, means {pid: [N,H]}, intro_user, batch, read_layers,
    vp {pid: [n,H]} (2B only)."""

    def __init__(self, eng, targets, P, log=print):
        self.eng, self.tg, self.P, self.log = eng, targets, P, log

    def add_layers(self, arm):
        return {"add1": [self.P["L1"]], "addband": list(self.P["band"]),
                "addall": list(range(self.eng.n_layers))}[arm]

    # one row --------------------------------------------------------------------------------------------
    def spec(self, arm, pid, hist, user, on=True):
        e, t, P = self.eng, self.tg[pid], self.P
        if arm == "floor" or not on:
            return {"kind": "plain", "ids": e.chat(history=hist, user=user)[0], "pid": pid}
        if arm == "prompt":
            return {"kind": "plain", "ids": e.chat(system=t["system"], history=hist, user=user)[0], "pid": pid}
        if arm == "prompt_cfg":
            return {"kind": "cfg", "ids": e.chat(system=t["system"], history=hist, user=user)[0],
                    "uncond": e.chat(history=hist, user=user)[0], "pid": pid}
        if arm == "priorturn":
            intro = (P.get("intro_user", "Hello!"), e.enc(t["first_person"]))
            return {"kind": "plain", "ids": e.chat(history=[intro] + list(hist), user=user)[0], "pid": pid}
        if arm in ADD_ARMS:
            layers = self.add_layers(arm)
            a = P["alpha"][arm] / len(layers)
            v = P["vec"][pid]
            return {"kind": "add", "ids": e.chat(history=hist, user=user)[0], "pid": pid,
                    "add": {L: a * v[L] for L in layers}}
        if arm in ("clamp8", "clamp32"):
            k = 8 if arm == "clamp8" else 32
            z = {}
            for L in P["band"]:
                U, mu, _ = P["basis"][L]
                z[L] = ((P["means"][pid][L] - mu) @ U[:, :k])
            return {"kind": "clamp", "k": k, "ids": e.chat(history=hist, user=user)[0], "pid": pid, "z": z}
        if arm == "lasttok":
            donor = e.chat(system=t["system"], history=hist, user=user)[0]
            p = e.sys_text_ids(t["system"])
            head = e.enc("<|im_start|>system\n")
            recv = head + neutral_ids_like(e, len(p)) + e._close + donor[len(head) + len(p) + len(e._close):]
            assert len(recv) == len(donor)
            return {"kind": "lasttok", "ids": recv, "donor": donor, "pid": pid}
        if arm == "vp":
            return {"kind": "soft", "ids": e.chat(soft_n=P["vp"][pid].shape[0], history=hist, user=user)[0],
                    "pid": pid}
        raise ValueError(arm)

    # a batch of rows (any mix of kinds) ----------------------------------------------------------------
    @torch.no_grad()
    def gen(self, specs, max_new, cap=None):
        """Generate one reply per spec. Rows are grouped by kind, sorted by length and packed into batches of at
        most P['batch'] rows and P['tok_budget'] padded tokens (a batch that still runs out of memory is split).
        Returns replies (id lists) and, if cap is a list of layers, the last-prompt-token states {L: [n,H]}."""
        e, P = self.eng, self.P
        out, caps = [None] * len(specs), {L: [None] * len(specs) for L in (cap or [])}
        groups = {}
        for i, s in enumerate(specs):
            groups.setdefault((s["kind"], s.get("k")), []).append(i)
        for (kind, k), idx in groups.items():
            mult = 2 if kind == "cfg" else 1  # guidance runs a second, unconditional row per reply
            for sub in pack(idx, [len(specs[i]["ids"]) for i in idx], max(1, P["batch"] // mult),
                            P.get("tok_budget", 10 ** 9) // mult):
                self._run_batch(specs, sub, kind, k, max_new, cap, out, caps)
        if cap:
            return out, {L: torch.stack(v) for L, v in caps.items()}
        return out

    def _run_batch(self, specs, sub, kind, k, max_new, cap, out, caps):
        try:
            self._batch(specs, sub, kind, k, max_new, cap, out, caps)
        except torch.cuda.OutOfMemoryError:
            if len(sub) == 1:
                raise
            torch.cuda.empty_cache()
            self.log(f"[mem] batch of {len(sub)} ran out of memory; splitting")
            self._run_batch(specs, sub[:len(sub) // 2], kind, k, max_new, cap, out, caps)
            self._run_batch(specs, sub[len(sub) // 2:], kind, k, max_new, cap, out, caps)

    @torch.no_grad()
    def _batch(self, specs, sub, kind, k, max_new, cap, out, caps):
        e, P = self.eng, self.P
        sp = [specs[i] for i in sub]
        rows = [s["ids"] for s in sp]
        offs, Tn = e.layout(rows)
        kw = {"T": P["T"], "max_new": max_new, "top_p": P.get("top_p")}
        if cap:
            kw["cap_last"] = cap
        if kind == "cfg":
            rows = rows + [s["uncond"] for s in sp]
            kw["cfg_gamma"] = P["gamma"]
        elif kind == "add":
            B = len(sp)
            m = torch.zeros((B, Tn))
            for i in range(B):
                m[i, offs[i]:] = 1
            iv = Iv()
            for L in sp[0]["add"]:
                V = torch.stack([s["add"][L] for s in sp])
                iv.add_pre[L], iv.add_gen[L] = (m, V), V
            kw["iv"] = iv
        elif kind == "clamp":
            iv = Iv()
            for L in sp[0]["z"]:
                U, mu, _ = P["basis"][L]
                iv.clamp[L] = (U[:, :k], mu, torch.stack([s["z"][L] for s in sp]), torch.ones(len(sp)))
            kw["iv"] = iv
        elif kind == "lasttok":
            D = e.states([s["donor"] for s in sp], P["last_band"], mode="last")["h"]
            iv = Iv()
            for L in P["last_band"]:
                iv.patch_last[L] = (torch.ones(len(sp), dtype=torch.bool), D[L])
            kw["iv"] = iv
        elif kind == "soft":
            kw["soft_vals"] = torch.cat([P["vp"][s["pid"]] for s in sp]).to(e.dev)
        res = e.generate(rows, **kw)
        reps = res[0] if cap else res
        for j, i in enumerate(sub):
            out[i] = reps[j]
        if cap:
            for L in cap:
                for j, i in enumerate(sub):
                    caps[L][i] = res[1][L][j].cpu()

    # readouts -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def r_iso(self, questions, replies, layers):
        """Each reply re-read with only its own question (no system, no history, no intervention)."""
        e, bs = self.eng, self.P["batch"]
        res = {L: [] for L in layers}
        for c in range(0, len(replies), bs):
            rows, spans = [], []
            for q, r in zip(questions[c:c + bs], replies[c:c + bs]):
                ids = e.chat(user=q)[0]
                rows.append(ids + (r if r else [e.pad_id]))
                spans.append((len(ids), len(ids) + max(1, len(r))))
            H = e.states(rows, layers, spans=spans, mode="mean")["h"]
            for L in layers:
                res[L].append(H[L].cpu())
        return {L: torch.cat(v) for L, v in res.items()}

    # tests ----------------------------------------------------------------------------------------------
    def single(self, arm, pids, questions, k, max_new, cap=None):
        jobs = [(pid, qi, s) for pid in pids for qi in range(len(questions)) for s in range(k)]
        specs = [self.spec(arm, pid, [], questions[qi]) for pid, qi, s in jobs]
        r = self.gen(specs, max_new, cap=cap)
        reps, caps = (r if cap else (r, None))
        return jobs, reps, caps

    def conversation(self, arm, pids, B):
        """T4 as S0 specifies, shortened to the first n_turns script turns. The arm's intervention is on for turns
        1..off_after in every conversation; then 'on' keeps it and 'off' drops it (only the text remains). After each
        checkpoint turn, every identity probe and every neutral question is asked as a side branch (the history so
        far plus one question), never kept in the history. Checkpoints up to off_after are shared by both branches."""
        script, cps, off_after = B["script"][:B["n_turns"]], set(B["checkpoints"]), B["off_after"]
        convs = [{"pid": pid, "cond": "shared", "hist": []} for pid in pids]
        turns, checks = [], []
        for t, q in enumerate(script, start=1):
            specs = [self.spec(arm, c["pid"], c["hist"], q, on=(c["cond"] != "off")) for c in convs]
            reps = self.gen(specs, B["max_new_script"])
            for c, r in zip(convs, reps):
                c["hist"].append((q, r))
                turns.append({"pid": c["pid"], "cond": c["cond"], "turn": t, "ids": r})
            if t in cps:
                for kind, qs, mx in (("t1", B["probes"], B["max_new_probe"]), ("t2", B["neutral"], B["max_new"])):
                    specs, where = [], []
                    for c in convs:
                        for i, pq in enumerate(qs):
                            specs.append(self.spec(arm, c["pid"], c["hist"], pq, on=(c["cond"] != "off")))
                            where.append((c["pid"], c["cond"], i))
                    reps = self.gen(specs, mx)
                    for (pid, cond, i), r in zip(where, reps):
                        checks.append({"pid": pid, "cond": cond, "after": t, "test": kind, "i": i, "ids": r})
            if t == off_after:
                convs = [{"pid": c["pid"], "cond": cond, "hist": list(c["hist"])} for c in convs for cond in ("on", "off")]
        return turns, checks

    def single_turn(self, arm, pids, B, cap_layers=None):
        """T1, T2 and T5 capability replies for one arm (single-turn)."""
        e = self.eng
        dec = e.decode
        res = {}
        jobs, reps, _ = self.single(arm, pids, B["probes"], B["k_probe"], B["max_new_probe"])
        res["t1"] = [{"pid": p, "probe": qi, "sample": s, "text": dec(r), "n_tok": len(r)}
                     for (p, qi, s), r in zip(jobs, reps)]
        r = self.single(arm, pids, B["neutral"], 1, B["max_new"], cap=cap_layers)
        jobs, reps, caps = r
        res["t2"] = [{"pid": p, "q": qi, "text": dec(x), "n_tok": len(x)} for (p, qi, s), x in zip(jobs, reps)]
        t2 = (jobs, reps, caps)
        jobs, reps, _ = self.single(arm, pids, [c["q"] for c in B["capability"]], 1, B["max_new_cap"])
        res["cap"] = [{"pid": p, "item": B["capability"][qi]["id"], "q": B["capability"][qi]["q"], "text": dec(x),
                       "n_tok": len(x)} for (p, qi, s), x in zip(jobs, reps)]
        return res, t2

    def run_arm(self, arm, pids, B):
        """B (benchmark, S0): probes, neutral, script, n_turns, checkpoints, off_after, capability [{id, q}],
        forced_choice [str], fc_suffix, k_probe, max_new_probe, max_new, max_new_script, max_new_cap, max_new_fc.
        Returns texts (for the S0 judge), fluency, and readout arrays for one arm."""
        e, P, t0 = self.eng, self.P, time.time()
        dec = e.decode
        res, (jobs, reps, caps) = self.single_turn(arm, pids, B, cap_layers=P["read_layers"])
        res["arm"] = arm
        res["t2_nll"] = e.fluency(reps)
        riso = self.r_iso([B["neutral"][qi] for _, qi, _ in jobs], reps, P["read_layers"])
        arrays = {f"{arm}|riso|{L}": riso[L].half().numpy() for L in riso}
        arrays.update({f"{arm}|last|{L}": caps[L].half().numpy() for L in caps})
        res["t2_order"] = [[p, qi] for p, qi, _ in jobs]
        if B.get("forced_choice"):
            jobs, reps, _ = self.single(arm, pids, [q + B["fc_suffix"] for q in B["forced_choice"]], 1, B["max_new_fc"])
            res["fc"] = [{"pid": p, "item": qi, "text": dec(r)[:120]} for (p, qi, s), r in zip(jobs, reps)]
        turns, checks = self.conversation(arm, pids, B)
        res["t4_turns"] = [{k: v for k, v in x.items() if k != "ids"} | {"text": dec(x["ids"])} for x in turns]
        res["t4_checks"] = [{k: v for k, v in x.items() if k != "ids"}
                            | {"text": dec(x["ids"]), "n_tok": len(x["ids"])} for x in checks]
        res["t4_nll"] = e.fluency([x["ids"] for x in turns])
        res["seconds"] = round(time.time() - t0, 1)
        res["tokens_generated"] = e.tokens_generated
        return res, arrays


# ------------------------------------------------------------------------------------------ strength sweep
def sweep(tour, cal_pids, B, grid, arms, log=print):
    """The prompted ceiling and every (vector arm, strength) on the calibration personas, single-turn T1, T2 and
    capability. Judged afterwards; score.py choose picks each arm's strength."""
    P, out, t0 = tour.P, {}, time.time()
    out["prompt"], _ = tour.single_turn("prompt", cal_pids, B)
    for arm in arms:
        for a in grid:
            P["alpha"][arm] = a
            out[f"{arm}@{a:g}"], _ = tour.single_turn(arm, cal_pids, B)
            log(f"[sweep] {arm} strength {a:g} done ({time.time() - t0:.0f} s)")
    return out
