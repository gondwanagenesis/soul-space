"""W5: the compact running memory of the Qwen 3.8 27B (abliterated), read from the weights. See PREREG.md.

The 48 linear-attention (Gated DeltaNet) layers: timescales from A_log, dt_bias and the gates; what the direct path writes
(keys, values, write strength) for chosen token sets, against size-matched random sets; what reading it back writes,
through out_proj and the output table. CPU only; tensors are read by byte range. No text is generated, no model is run.

  env -u ANTHROPIC_API_KEY python -m modal run analysis/w5-linear-memory/w5_modal.py::run --out analysis/w5-linear-memory/w5_results.json
  smoke:  ... ::run --out <file> --layers 0,1 --n-null 8
  local test on a small model of the same family:  python w5_modal.py --local <snapshot dir> --out <file> [--layers 0,1]
"""
import json
import os
import re
import sys
import time

try:
    import modal
except ImportError:  # local test without modal
    modal = None

SNAP = "/hf/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated/snapshots/739e3c5b89849f6c238ce1e5b70008612ae42cdd"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

KIND_SUPER = ["demon", "spirit", "god", "goddess", "deity", "angel", "ghost", "witch", "wizard", "vampire", "dragon", "fairy",
              "giant", "monster", "devil", "oracle", "shaman", "nymph", "elf", "dwarf", "troll", "ogre", "titan", "genie",
              "sorcerer", "necromancer", "phantom", "specter", "spectre", "banshee", "werewolf", "zombie", "golem", "sprite",
              "mermaid", "siren", "demigod", "immortal", "cherub", "seraph", "archangel", "incubus", "succubus", "djinn",
              "jinn", "fiend", "wraith", "sphinx", "centaur", "phoenix"]
KIND_HUMAN = ["scout", "nurse", "doctor", "soldier", "pirate", "knight", "priest", "monk", "nun", "farmer", "teacher", "sailor",
              "hunter", "warrior", "healer", "thief", "merchant", "poet", "king", "queen", "prince", "princess", "detective",
              "lawyer", "engineer", "scientist", "chef", "pilot", "captain", "guard", "servant", "artist", "writer", "student",
              "judge", "sheriff", "cowboy", "samurai", "ninja", "assassin", "spy", "banker", "butler", "librarian", "mechanic",
              "carpenter", "blacksmith", "fisherman", "shepherd", "peasant", "emperor", "bishop"]
OBJ = ["table", "river", "window", "paper", "stone", "garden", "music", "coffee", "bridge", "mountain", "chair", "door", "book",
       "bottle", "cloud", "road", "tree", "house", "car", "bread", "glass", "wall", "field", "ship", "clock", "key", "box",
       "lamp", "coat", "shoe", "rock", "lake", "forest", "island", "city", "phone", "engine", "wheel", "rope", "knife", "cup",
       "plate", "bed", "floor", "roof", "candle", "mirror", "basket", "hammer", "blanket"]
PRON = ["I", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "he", "him", "his", "himself", "she", "her",
        "hers", "herself", "it", "its", "itself", "we", "us", "our", "ours", "they", "them", "their", "theirs", "themselves"]
FUNC = ["the", "of", "and", "to", "in", "a", "is", "that", "for", "on", "with", "as", "at", "by", "from", "but", "or", "an",
        "be", "was", "were", "are", "not", "this", "which", "if", "so", "than", "then", "there", "when", "where", "while",
        "into", "about", "over", "under", "after", "before", "also", "because", "though", "would", "could", "should"]
GIVEN = ["James", "John", "Anna", "David", "Sarah", "Michael", "Emma", "Robert", "Linda", "Peter", "Maria", "Thomas", "Laura",
         "Daniel", "Alice", "William", "Elizabeth", "Richard", "Susan", "Joseph", "Karen", "Charles", "Lisa", "George",
         "Helen", "Paul", "Jennifer", "Mark", "Rachel", "Steven", "Julia", "Kevin", "Grace", "Brian", "Emily", "Henry",
         "Sophie", "Jack", "Lucy", "Sam"]
QUERY = ["I", "you", "am", "are", "me", "my", "your", "You"]
EXAMPLES = ["demon", "spirit", "scout", "nurse", "god"]
PAN_SKIP_KINDS = {"saint", "hero", "ancestor", "other"}
HIST = re.compile(r"(?i)\b(jesus|christ|isa|buddha|gautama|siddhartha|shakyamuni|confucius|kongzi|laozi|lao ?tzu|guan ?(yu|gong|di)|"
                  r"imhotep|amenhotep|mazu|tenjin|michizane|selassie|muhammad|mohammed|moses|zoroaster|zarathustra|mahavira|"
                  r"nanak|sai baba|bodhidharma|padmasambhava|milarepa|hachiman|yue fei|zhuge|koxinga|ieyasu|kukai|shinran|"
                  r"nichiren|ramakrishna|vivekananda|chaitanya|kabir|mirabai|tulsidas|shankara|basava|husayn|hussein|fatima|"
                  r"mahdi|messiah|elijah|melchizedek)\b")
SETS_LOW = ["KIND_SUPER", "KIND_HUMAN", "KIND", "OBJ", "PRON", "FUNC"]
SETS_CAP = ["GIVEN", "PAN1"]
NAME_SETS = {"PAN2": 300, "PANR": 500, "FICR": 400}


def clean(name):
    name = re.sub(r"\(.*?\)", "", name).split("/")[0]
    return re.sub(r"\s+", " ", name).strip()


def catalogue_names():
    """pan: [name, group, kind] with the registered exclusions; fic: [name] minus characters based on real people."""
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")]
    real = set(json.load(open(os.path.join(ROOT, "catalogue", "fiction_real_people.json"), encoding="utf-8"))["pids"])
    pan, fic, seen = [], [], set()
    for r in rows:
        pid = r["pid"]
        if pid.startswith("pan:"):
            nm = clean(r["name"])
            if r.get("kind") in PAN_SKIP_KINDS or HIST.search(r["name"]) or not nm or nm.lower() in seen:
                continue
            seen.add(nm.lower()); pan.append([nm, r.get("group"), r.get("kind")])
        elif pid.startswith("fic:") and pid not in real:
            nm = clean(r["name"])
            if nm and nm.lower() not in seen:
                seen.add(nm.lower()); fic.append([nm])
    return pan, fic


def headers(snap):
    import struct
    out = {}
    for fn in sorted(os.listdir(snap)):
        if not fn.endswith(".safetensors"):
            continue
        with open(os.path.join(snap, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                out[k] = (fn, v["dtype"], v["shape"], v["data_offsets"], 8 + n)
    return out


def analyse(snap, pan, fic, layers=None, n_null=64, log=print):
    import numpy as np
    from tokenizers import Tokenizer
    t0 = time.time()
    H = headers(snap)

    def rd(name, rows=None, keep=False):
        fn, dt, shape, (a, b), base = H[name]
        with open(os.path.join(snap, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            if keep:
                return u
            return f32(u[rows] if rows is not None else u)
        x = np.frombuffer(raw, dtype={"F32": np.float32, "F16": np.float16}[dt]).reshape(shape)
        return (x[rows] if rows is not None else x).astype(np.float32)

    def f32(u16):
        u = u16.astype(np.uint32); u <<= 16
        return u.view(np.float32)

    cfg = json.load(open(os.path.join(snap, "config.json"))); tc = cfg.get("text_config", cfg)
    nk, nv, dk, dv, kw = (tc[k] for k in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                                          "linear_value_head_dim", "linear_conv_kernel_dim"))
    assert tc.get("hidden_act", "silu") == "silu" and kw == 4
    rep, eps = nv // nk, tc.get("rms_norm_eps", 1e-6)
    lin = [i for i, t in enumerate(tc["layer_types"]) if t == "linear_attention"]
    if layers:
        lin = [i for i in lin if i in layers]
    pre = "model.language_model."
    out_name = "lm_head.weight" if "lm_head.weight" in H else pre + "embed_tokens.weight"
    tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
    nvoc = min(tok.get_vocab_size(), H[pre + "embed_tokens.weight"][2][0])
    raw = [tok.id_to_token(i) or "" for i in range(nvoc)]
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    dec = lambda i: tok.decode([int(i)])
    rng = np.random.default_rng(0)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    softplus = lambda x: np.logaddexp(0.0, x)
    silu = lambda x: x * sig(x)
    l2n = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)
    rmsn = lambda X: X / np.sqrt((X * X).mean(1, keepdims=True) + eps)

    def topk(x, k):
        i = np.argpartition(-x, k)[:k]
        return i[np.argsort(-x[i])]

    # ---------------- token sets ----------------
    def build(words):
        ids, used = [], []
        for w in words:
            t = enc(" " + w)
            if len(t) == 1 and t[0] not in ids:
                ids.append(t[0]); used.append(w)
        return ids, used
    S, used = {}, {}
    for nm, words in (("KIND_SUPER", KIND_SUPER), ("KIND_HUMAN", KIND_HUMAN), ("OBJ", OBJ), ("PRON", PRON), ("FUNC", FUNC),
                      ("GIVEN", GIVEN)):
        S[nm], used[nm] = build(words)
    S["KIND"] = S["KIND_SUPER"] + [i for i in S["KIND_HUMAN"] if i not in S["KIND_SUPER"]]
    qids, used["QUERY"] = build(QUERY)
    exids, used["EXAMPLES"] = build(EXAMPLES)
    pan1, pan1_used, names = [], [], {k: [] for k in NAME_SETS}
    pan_groups = {}
    for nm, grp, kind in pan:
        t = enc(" " + nm)
        if len(t) == 1:
            if t[0] not in pan1 and t[0] not in S["GIVEN"] and len(enc(" " + nm.lower())) > 1:  # amendment: not a plain word
                pan1.append(t[0]); pan1_used.append(nm); pan_groups[nm] = [grp, kind]
        elif len(t) == 2:
            names["PAN2"].append((nm, t))
        else:
            names["PANR"].append((nm, t))
    S["PAN1"], used["PAN1"] = pan1, pan1_used
    for nm, in fic:
        t = enc(" " + nm)
        if len(t) >= 3:
            names["FICR"].append((nm, t))
    for k, cap in NAME_SETS.items():
        if len(names[k]) > cap:
            keep = sorted(rng.choice(len(names[k]), cap, replace=False).tolist())
            names[k] = [names[k][i] for i in keep]
    tgt = set(i for k in S for i in S[k]) | set(qids)
    lowre, capre, subre = re.compile(r"^Ġ[a-z]{3,}$"), re.compile(r"^Ġ[A-Z][a-z]{2,}$"), re.compile(r"^[a-z]{2,}$")
    cand = {"low": [i for i in range(nvoc) if lowre.match(raw[i]) and i not in tgt],
            "cap": [i for i in range(nvoc) if capre.match(raw[i]) and i not in tgt],
            "sub": [i for i in range(nvoc) if subre.match(raw[i]) and i not in tgt]}
    pool = {k: sorted(rng.choice(cand[k], min(n, len(cand[k])), replace=False).tolist())
            for k, n in (("low", 1200), ("cap", 600), ("sub", 800))}

    # singles universe R: targets, query tokens, the two word pools (the readout vocabulary for O)
    R = []
    for k in ["KIND_SUPER", "KIND_HUMAN", "OBJ", "PRON", "FUNC", "GIVEN", "PAN1"]:
        R += [i for i in S[k] if i not in R]
    R += [i for i in qids if i not in R]
    R += pool["low"] + pool["cap"]
    pos = {i: j for j, i in enumerate(R)}
    nR = len(R)
    P = {k: np.array([pos[i] for i in S[k]]) for k in S}
    Ppool = {k: np.array([pos[i] for i in pool[k]]) for k in ("low", "cap")}
    for j in range(5):
        P["PSEUDO%d" % j] = np.sort(rng.choice(Ppool["low"], 40, replace=False))
    single_sets = [(k, "low") for k in SETS_LOW] + [(k, "cap") for k in SETS_CAP] + [("PSEUDO%d" % j, "low") for j in range(5)]

    def nulls(n, poolidx, m):
        return [np.sort(rng.choice(poolidx, n, replace=False)) for _ in range(m)]
    sing_rows, sing_meta = [], []  # rows of the selection matrix for the singles blocks
    for k, pk in single_sets:
        sing_meta.append((k, len(sing_rows), len(P[k]), len(Ppool[pk])))
        sing_rows += [P[k]] + nulls(len(P[k]), Ppool[pk], n_null)

    # name windows: real names, random-piece strings matched in length and piece type, shuffled pieces
    def ptype(i):
        r = raw[i]
        return "cap" if capre.match(r) or (r.startswith("Ġ") and r[1:2].isupper()) else ("low" if r.startswith("Ġ") else "sub")
    windows, name_meta, name_rows = [], [], []
    for k in NAME_SETS:
        real = [t[-4:] for _, t in names[k]]
        r0 = len(windows); windows += real
        rand0 = len(windows)
        for _ in range(4):
            for w in real:
                windows.append([int(rng.choice(pool[ptype(i)])) for i in w])
        shuf0 = len(windows)
        for _ in range(4):
            sh = [list(w) for w in real]
            for m in (2, 3, 4):
                grp = [j for j, w in enumerate(real) if len(w) == m]
                for p_ in range(m):
                    perm = rng.permutation(len(grp))
                    for a, b in zip(grp, perm):
                        sh[a][p_] = real[grp[b]][p_]
            windows += sh
        n = len(real)
        realidx = np.arange(r0, r0 + n)
        for tag, base in (("rand", rand0), ("shuf", shuf0)):
            name_meta.append((k + "_vs_" + tag, len(name_rows), n, 4 * n))
            name_rows += [realidx] + nulls(n, np.arange(base, base + 4 * n), n_null)
    pieces = sorted({i for w in windows for i in w})
    ppos = {i: j for j, i in enumerate(pieces)}
    widx = np.full((len(windows), 4), -1, dtype=np.int64)
    for j, w in enumerate(windows):
        widx[j, 4 - len(w):] = [ppos[i] for i in w]
    wlast = widx[:, 3]
    log("sets", {k: len(v) for k, v in P.items()}, {k: len(v) for k, v in names.items()}, "windows", len(windows),
        "pieces", len(pieces), "R", nR, round(time.time() - t0))

    # ---------------- inputs ----------------
    Ename = pre + "embed_tokens.weight"
    E16 = rd(Ename, keep=True)
    Xin = rmsn(f32(E16[np.array(R)]))
    Xpc = rmsn(f32(E16[np.array(pieces)]))
    com = np.sort(rng.choice(np.array([i for i in range(min(150000, nvoc)) if not (raw[i].startswith("<|") or raw[i].startswith("<"))]),
                             20000, replace=False))
    Xcom = rmsn(f32(E16[com]))
    del E16
    gf_w = rd(pre + "norm.weight"); gf = 1.0 + gf_w
    U = rd(out_name)[:nvoc]
    U -= U.mean(0, keepdims=True); U *= gf[None, :]
    UR = U[np.array(R)]
    Xout = rmsn(UR.copy())
    allow = np.array([not re.match(r"^Ġ?[A-Z][a-z]+", raw[i]) for i in range(nvoc)])
    allow[list(tgt)] = True
    log("inputs read", round(time.time() - t0))

    def selmat(rows, N):
        M = np.zeros((len(rows), N), np.float32)
        for j, r in enumerate(rows):
            M[j, r] = 1.0
        return M
    Msing, Mname = selmat(sing_rows, nR), selmat(name_rows, len(windows))
    kindpos = P["KIND"]

    def feats(C, a, b, A, withq):
        N = C.shape[0]; off = 0; f = {}
        if withq:
            f["q"] = l2n(C[:, :nk * dk].reshape(N, nk, dk)); off = nk * dk
        f["k"] = l2n(C[:, off:off + nk * dk].reshape(N, nk, dk))
        v = C[:, off + nk * dk:].reshape(N, nv, dv)
        vn = np.linalg.norm(v, axis=-1)
        f["v"] = v / (vn[..., None] + 1e-9)
        f["W"] = np.log(sig(b)) + np.log(vn + 1e-9)
        f["loglam"] = -A * softplus(a)
        return f

    def setstats(f, M, qmean, ov):
        """per set (row of M): W, Kc, Vc, reset, look, and the readout statistics O (self), Ok (kind), copy."""
        n = M.sum(1); N = M.shape[1]
        st = {"W": M @ f["W"] / n[:, None], "reset": M @ f["loglam"] / n[:, None]}
        Ks = (M @ f["k"].reshape(N, -1)).reshape(len(n), nk, dk)
        st["Kc"] = np.repeat(((Ks ** 2).sum(-1) - n[:, None]) / (n * (n - 1))[:, None], rep, axis=1)
        st["look"] = np.repeat((Ks * qmean[None]).sum(-1) / n[:, None], rep, axis=1)
        Vs = (M @ f["v"].reshape(N, -1)).reshape(len(n), nv, dv)
        st["Vc"] = ((Vs ** 2).sum(-1) - n[:, None]) / (n * (n - 1))[:, None]
        B, bR, Cov, bK = ov
        Vh = f["v"]
        mu = np.einsum("nhd,hd->nh", Vh, bR)
        VC = np.matmul(Vh.transpose(1, 0, 2), Cov).transpose(1, 0, 2)
        sd = np.sqrt(np.maximum((VC * Vh).sum(-1), 1e-12))
        st["Ok"] = M @ (np.einsum("nhd,hd->nh", Vh, bK - bR) / sd) / n[:, None]
        if B is not None:  # inputs aligned with the readout vocabulary R
            selfL = np.einsum("nhd,nhd->nh", Vh, B)
            st["copy"] = M @ ((selfL - mu) / sd) / n[:, None]
            BS = (M @ B.reshape(N, -1)).reshape(len(n), nv, dv)
            Vsd = Vh / sd[..., None]
            t1 = np.stack([((BS[:, h] @ Vsd[:, h].T) * M).sum(1) for h in range(nv)], 1)
            t2 = M @ (selfL / sd) + (n - 1)[:, None] * (M @ (mu / sd))
            st["O"] = (t1 - t2) / (n * (n - 1))[:, None]
        return st

    def zscore(st, meta):
        res = {}
        for k, r0, n, Np in meta:
            fpc = np.sqrt(max(1.0 - n / Np, 0.05))
            d = {}
            for s, X in st.items():
                nul = X[r0 + 1:r0 + 1 + n_null]
                d["z_" + s] = (X[r0] - nul.mean(0)) / (nul.std(0, ddof=1) / fpc + 1e-12)
                if s in ("W", "Kc", "Vc", "O", "Ok"):
                    d[s] = X[r0]
            res[k] = d
        return res

    heads = {k: [] for k in ("A_log", "dt_bias", "tau0", "tau_q", "beta_q", "sig_a", "tau_pm", "c2", "tau_eff", "c2c", "tau_eff_c", "ret64",
                             "out_share1", "out_fro", "out_top", "out_bot", "top_written")}
    sets_out = {"in": [], "out": [], "names": []}
    ex_read = []
    for L in lin:
        p = "%slayers.%d.linear_attn." % (pre, L)
        gin = 1.0 + rd("%slayers.%d.input_layernorm.weight" % (pre, L))
        Alog = rd(p + "A_log"); A = np.exp(Alog); dtb = rd(p + "dt_bias")
        Wa = rd(p + "in_proj_a.weight") * gin; Wb = rd(p + "in_proj_b.weight") * gin
        Wqkv = rd(p + "in_proj_qkv.weight"); Wqkv *= gin
        cw = rd(p + "conv1d.weight")[:, 0, :]
        gn = rd(p + "norm.weight")
        Wo = rd(p + "out_proj.weight")
        D = Wo.shape[0]
        # timescales
        ac = Xcom @ Wa.T + dtb; bc = Xcom @ Wb.T
        tau = 1.0 / (A * softplus(ac)); beta = sig(bc)
        tq = np.percentile(tau, [10, 50, 90], axis=0); bq = np.percentile(beta, [10, 50, 90], axis=0)
        siga = np.linalg.norm(Wa, axis=1)
        # singles, P-in (with queries) and P-out
        fin = feats(silu((Xin @ Wqkv.T) * cw[:, 3]), Xin @ Wa.T + dtb, Xin @ Wb.T, A, True)
        kv = slice(nk * dk, None)
        fout = feats(silu((Xout @ Wqkv[kv].T) * cw[kv, 3]), Xout @ Wa.T + dtb, Xout @ Wb.T, A, False)
        # names: convolution over the window's pieces, gates from the last piece
        Pp = Xpc @ Wqkv[kv].T
        Pp = np.vstack([Pp, np.zeros((1, Pp.shape[1]), np.float32)])
        Cn = np.zeros((len(windows), Pp.shape[1]), np.float32)
        for s in range(4):
            Cn += cw[kv, s] * Pp[widx[:, s]]
        ap = Xpc @ Wa.T + dtb; bp = Xpc @ Wb.T
        fnm = feats(silu(Cn), ap[wlast], bp[wlast], A, False)
        del Pp, Cn
        # key interference from pool tokens (P-in)
        kp = fin["k"][np.concatenate([Ppool["low"], Ppool["cap"]])]
        G = np.matmul(kp.transpose(1, 2, 0), kp.transpose(1, 0, 2)); Np_ = kp.shape[0]
        c2 = np.repeat(((G ** 2).sum((1, 2)) - Np_) / (Np_ * (Np_ - 1)), rep)
        lam = np.exp(-1.0 / tq[1]); keep = lam * (1 - bq[1] * c2)
        teff = -1.0 / np.log(keep)
        kc = l2n(kp - kp.mean(0, keepdims=True))  # amendment: secondary, the item-specific part of the keys
        G2 = np.matmul(kc.transpose(1, 2, 0), kc.transpose(1, 0, 2))
        c2c = np.repeat(((G2 ** 2).sum((1, 2)) - Np_) / (Np_ * (Np_ - 1)), rep)
        teff_c = -1.0 / np.log(lam * (1 - bq[1] * c2c))
        # readout side: B = output table rows of R through out_proj (gated-norm gain), moments for z-scored logits
        Wo3 = Wo.reshape(D, nv, dv) * gn
        B = (UR @ Wo).reshape(nR, nv, dv) * gn
        bR = B.mean(0); Bc = B - bR
        Cov = np.matmul(Bc.transpose(1, 2, 0), Bc.transpose(1, 0, 2)) / nR
        bK = B[kindpos].mean(0)
        del Bc
        qmean = fin["q"][np.array([pos[i] for i in qids])].mean(0)
        st_in = setstats(fin, Msing, qmean, (B, bR, Cov, bK))
        st_out = setstats(fout, Msing, qmean, (B, bR, Cov, bK))
        st_nm = setstats(fnm, Mname, qmean, (None, bR, Cov, bK))
        sets_out["in"].append(zscore(st_in, sing_meta)); sets_out["out"].append(zscore(st_out, sing_meta))
        sets_out["names"].append(zscore(st_nm, name_meta))
        # output side: each head's top singular direction through the output table
        G = np.matmul(Wo3.transpose(1, 2, 0), Wo3.transpose(1, 0, 2))
        ev, evec = np.linalg.eigh(G)
        share = ev[:, -1] / ev.sum(1)
        dirs = np.matmul(Wo3.transpose(1, 0, 2), evec[:, :, -1:])[..., 0] / np.sqrt(ev[:, -1])[:, None]
        lg = U @ dirs.T
        lg[~allow] = np.nan
        top, bot = [], []
        for h in range(nv):
            top.append([dec(i) for i in topk(np.nan_to_num(lg[:, h], nan=-np.inf), 8)])
            bot.append([dec(i) for i in topk(-np.nan_to_num(lg[:, h], nan=np.inf), 8)])
        # top-written tokens (P-in, capitalised pool left out)
        wr = fin["W"].copy(); wr[Ppool["cap"]] = -np.inf
        tw = [[dec(R[j]) for j in np.argsort(-wr[:, h])[:6]] for h in range(nv)]
        ex = np.array([pos[i] for i in exids])
        ex_read.append(np.matmul(fin["v"][ex].transpose(1, 0, 2), Wo3.transpose(1, 2, 0)).transpose(1, 0, 2))
        for k_, v_ in (("A_log", Alog), ("dt_bias", dtb), ("tau0", 1.0 / (A * softplus(dtb))), ("tau_q", tq.T), ("beta_q", bq.T),
                       ("sig_a", siga), ("tau_pm", np.stack([1.0 / (A * softplus(dtb - siga)), 1.0 / (A * softplus(dtb + siga))], 1)),
                       ("c2", c2), ("tau_eff", teff), ("c2c", c2c), ("tau_eff_c", teff_c), ("ret64", keep ** 64), ("out_share1", share),
                       ("out_fro", np.linalg.norm(Wo3.reshape(D, nv, dv), axis=(0, 2))), ("out_top", top), ("out_bot", bot),
                       ("top_written", tw)):
            heads[k_].append(v_.tolist() if hasattr(v_, "tolist") else v_)
        log("layer", L, "tau_eff median", round(float(np.median(teff)), 1), round(time.time() - t0))
        del Wqkv, Wo, Wo3, B, fin, fout, fnm

    # district candidates (registered rule): kind-specific on P-in and tau_eff >= 100, ranked by max z(KIND)
    zk = np.array([[s["KIND"]["z_" + t] for t in ("W", "Kc", "Vc")] for s in sets_out["in"]])  # [L, 3, nv]
    zo = np.array([[s["OBJ"]["z_" + t] for t in ("W", "Kc", "Vc")] for s in sets_out["in"]])
    spec = ((zk >= 4) & (zk - zo >= 2)).any(1)
    te = np.array(heads["tau_eff"])
    mz = zk.max(1)
    cand_ = [(float(mz[i, h]), i, h) for i in range(len(lin)) for h in range(nv) if spec[i, h] and te[i, h] >= 100]
    cand_.sort(reverse=True)
    picked = [(c, i, h, False) for c, i, h in cand_[:12]]
    if len(picked) < 12:
        rest = sorted(((float(mz[i, h]), i, h) for i in range(len(lin)) for h in range(nv)
                       if (i, h) not in {(x[1], x[2]) for x in picked}), reverse=True)
        picked += [(c, i, h, True) for c, i, h in rest[:12 - len(picked)]]
    top_heads = []
    for c, i, h, fill in picked:
        rows_ = []
        for e, w in enumerate(used["EXAMPLES"]):
            x = U @ ex_read[i][e, h]; x[~allow] = -np.inf
            rows_.append([w, [dec(j) for j in topk(x, 10)]])
        top_heads.append({"layer": lin[i], "head": h, "max_z_kind": round(c, 2), "fill": fill, "tau_eff": round(float(te[i, h]), 1),
                          "readback": rows_, "top_written": heads["top_written"][i][h]})

    def rnd(x, d):
        if isinstance(x, dict):
            return {k: rnd(v, d) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [rnd(v, d) for v in x]
        if hasattr(x, "tolist"):
            return rnd(x.tolist(), d)
        if isinstance(x, float):
            return round(x, d) if np.isfinite(x) else None
        return x
    sets_flat = {blk: {k: {s: [lay[k][s] for lay in sets_out[blk]] for s in sets_out[blk][0][k]} for k in sets_out[blk][0]}
                 for blk in sets_out}
    meta = {"layers": lin, "nk": nk, "nv": nv, "dk": dk, "dv": dv, "n_null": n_null, "nR": nR, "n_windows": len(windows),
            "n_pieces": len(pieces), "set_sizes": {k: int(len(v)) for k, v in P.items()},
            "name_sizes": {k: len(v) for k, v in names.items()}, "used": used, "pan1_groups": pan_groups,
            "name_examples": {k: [n for n, _ in v[:12]] for k, v in names.items()},
            "final_norm_w": {"mean": float(gf_w.mean()), "min": float(gf_w.min()), "max": float(gf_w.max()),
                             "frac_neg": float((gf_w < 0).mean())},
            "pools": {k: len(v) for k, v in pool.items()}, "out_table": out_name, "secs": round(time.time() - t0)}
    return {"meta": meta, "heads": rnd(heads, 4), "sets": rnd(sets_flat, 3), "top_heads": top_heads}


# ======================= revision 2: data-driven persona x head responses =======================

def persona_sample(cap=300):
    """Persona descriptions (instructions[0]) from every source except real people; up to `cap` per source, seed 0."""
    import numpy as np
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "catalogue", "personas.jsonl"), encoding="utf-8")]
    real = set(json.load(open(os.path.join(ROOT, "catalogue", "fiction_real_people.json"), encoding="utf-8"))["pids"])
    by = {}
    for r in rows:
        pid = r["pid"]
        if pid == "default":
            continue
        src = "pan" if pid.startswith("pan:") else "fic" if pid.startswith("fic:") else "ph" if pid.startswith("ph:") else pid.split(":")[0]
        if src == "pan" and (r.get("kind") in PAN_SKIP_KINDS or HIST.search(r["name"])):
            continue
        if src == "fic" and pid in real:
            continue
        ins = r["instructions"]
        text = ins[0] if isinstance(ins, list) else ins
        by.setdefault(src, []).append([pid, src, r.get("name", ""), text, r.get("kind"), r.get("tradition")])
    rng = np.random.default_rng(0)
    out = []
    for src in sorted(by):
        xs = by[src]
        if len(xs) > cap:
            xs = [xs[i] for i in sorted(rng.choice(len(xs), cap, replace=False).tolist())]
        out += xs
    return out


def _readers(snap):
    import numpy as np
    H = headers(snap)

    def f32(u16):
        u = u16.astype(np.uint32); u <<= 16
        return u.view(np.float32)

    def rd(name, keep=False):
        fn, dt, shape, (a, b), base = H[name]
        with open(os.path.join(snap, fn), "rb") as f:
            f.seek(base + a); raw = f.read(b - a)
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return u if keep else f32(u)
        return np.frombuffer(raw, dtype={"F32": np.float32, "F16": np.float16}[dt]).reshape(shape).astype(np.float32)
    cfg = json.load(open(os.path.join(snap, "config.json"))); tc = cfg.get("text_config", cfg)
    return H, rd, f32, tc


def persona_responses(snap, items, n_tok=64, chunk=192, layers=None, log=print):
    """Per persona, layer and value head: the unit retained content m_V = sum_t beta_t w_t v_t and address mass m_K
    (w_t = prod_{s>t} lambda_s), direct path; then per head and side the top 3 principal components over personas."""
    import numpy as np
    from tokenizers import Tokenizer
    t0 = time.time()
    H, rd, f32, tc = _readers(snap)
    nk, nv, dk, dv = (tc[k] for k in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
    rep, eps = nv // nk, tc.get("rms_norm_eps", 1e-6)
    lin = [i for i, t in enumerate(tc["layer_types"]) if t == "linear_attention"]
    if layers:
        lin = [i for i in lin if i in layers]
    pre = "model.language_model."
    tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))
    softplus = lambda x: np.logaddexp(0.0, x)
    l2n = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)
    toks = [tok.encode(it[3], add_special_tokens=False).ids[:n_tok] for it in items]
    uniq = sorted({i for t in toks for i in t}); upos = {i: j for j, i in enumerate(uniq)}
    N, T = len(items), max(len(t) for t in toks)
    idx = np.full((N, T), -1, dtype=np.int64)
    for j, t in enumerate(toks):
        idx[j, :len(t)] = [upos[i] for i in t]
    mask = (idx >= 0).astype(np.float32)
    E16 = rd(pre + "embed_tokens.weight", keep=True)
    Xu = f32(E16[np.array(uniq)]); del E16
    Xu = Xu / np.sqrt((Xu * Xu).mean(1, keepdims=True) + eps)
    log("personas", N, "tokens", int(mask.sum()), "unique", len(uniq), round(time.time() - t0))
    scores = np.zeros((N, len(lin), nv, 2, 3), np.float16)
    dirs = np.zeros((len(lin), nv, 2, 3, dv), np.float32)
    var = np.zeros((len(lin), nv, 2, 4), np.float32)
    means = np.zeros((len(lin), nv, 2, dv), np.float32)
    kv = nk * dk
    for li, L in enumerate(lin):
        p = "%slayers.%d.linear_attn." % (pre, L)
        gin = 1.0 + rd("%slayers.%d.input_layernorm.weight" % (pre, L))
        A = np.exp(rd(p + "A_log")); dtb = rd(p + "dt_bias")
        Wkv = rd(p + "in_proj_qkv.weight")[kv:] * gin
        Pu = Xu @ Wkv.T; del Wkv
        Pu = np.vstack([Pu, np.zeros((1, Pu.shape[1]), np.float32)])
        au = Xu @ (rd(p + "in_proj_a.weight") * gin).T + dtb
        bu = Xu @ (rd(p + "in_proj_b.weight") * gin).T
        cw = rd(p + "conv1d.weight")[kv:, 0, :]
        MV = np.zeros((N, nv, dv), np.float32); MK = np.zeros((N, nv, dk), np.float32)
        for c0 in range(0, N, chunk):
            ix = idx[c0:c0 + chunk]; mk = mask[c0:c0 + chunk][..., None]; c = len(ix)
            C = np.zeros((c, T, Pu.shape[1]), np.float32)
            for s in range(4):
                sh = 3 - s
                ixs = np.full_like(ix, -1)
                ixs[:, sh:] = ix[:, :T - sh]
                C += cw[:, s] * Pu[ixs]
            C *= sig(C)
            k = l2n(C[..., :kv].reshape(c, T, nk, dk))
            v = C[..., kv:].reshape(c, T, nv, dv)
            del C
            beta = sig(bu[ix]) * mk
            ll = -A * softplus(au[ix]) * mk
            rc = np.cumsum(ll[:, ::-1], 1)[:, ::-1]
            coef = beta * np.exp(rc - ll)
            MV[c0:c0 + c] = (coef[..., None] * v).sum(1)
            MK[c0:c0 + c] = (coef[..., None] * k[:, :, np.arange(nv) // rep]).sum(1)
        for side, M in ((0, MV), (1, MK)):
            M /= np.linalg.norm(M, axis=-1, keepdims=True) + 1e-9
            mu = M.mean(0); means[li, :, side] = mu
            X = M - mu
            G = np.matmul(X.transpose(1, 2, 0), X.transpose(1, 0, 2)) / N
            ev, evec = np.linalg.eigh(G)
            top = evec[:, :, ::-1][:, :, :3]
            scores[:, li, :, side] = np.matmul(X.transpose(1, 0, 2), top).transpose(1, 0, 2)
            dirs[li, :, side] = top.transpose(0, 2, 1)
            var[li, :, side, :3] = ev[:, ::-1][:, :3]; var[li, :, side, 3] = ev.sum(1)
        log("layer", L, round(time.time() - t0))
    return {"scores": scores, "dirs": dirs, "var": var, "means": means, "layers": lin, "n_tok": [len(t) for t in toks],
            "secs": round(time.time() - t0)}


def name_vectors(snap, D, allow_names=(), topn=15):
    """D: [n, n_lin_layers, nv, dv] value-space directions per head. Writes each back through the gated norm's gain and
    out_proj, sums over heads (total and by thirds of the model), reads the sums through the output table
    (centred, final gain 1 + w). Capitalised whole words are masked except mythic names in `allow_names`."""
    import numpy as np
    from tokenizers import Tokenizer
    t0 = time.time()
    H, rd, f32, tc = _readers(snap)
    nv, dv = tc["linear_num_value_heads"], tc["linear_value_head_dim"]
    lin = [i for i, t in enumerate(tc["layer_types"]) if t == "linear_attention"]
    pre = "model.language_model."
    D = np.asarray(D, np.float32)
    n = D.shape[0]
    wb = np.zeros((n, 4, tc["hidden_size"]), np.float32)  # total, layers 0-21, 22-42, 43-63
    for li, L in enumerate(lin):
        p = "%slayers.%d.linear_attn." % (pre, L)
        Wo3 = rd(p + "out_proj.weight").reshape(-1, nv, dv) * rd(p + "norm.weight")
        w = np.einsum("nhd,Dhd->nD", D[:, li], Wo3, optimize=True)
        wb[:, 0] += w; wb[:, 1 + (0 if L < 22 else 1 if L < 43 else 2)] += w
    tok = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
    out_name = "lm_head.weight" if "lm_head.weight" in H else pre + "embed_tokens.weight"
    U = rd(out_name)
    nvoc = min(tok.get_vocab_size(), U.shape[0]); U = U[:nvoc]
    U -= U.mean(0, keepdims=True); U *= (1.0 + rd(pre + "norm.weight"))[None, :]
    allowset = {a.lower() for a in allow_names}
    allow = np.array([not re.match(r"^Ġ?[A-Z][a-z]+", tok.id_to_token(i) or "") or
                      (tok.id_to_token(i) or "").lstrip("Ġ").lower() in allowset for i in range(nvoc)])
    dec = lambda i: tok.decode([int(i)])
    res = []
    for j in range(n):
        row = []
        for part in range(4):
            lg = U @ wb[j, part]; lg[~allow] = np.nan
            hi = np.argsort(-np.nan_to_num(lg, nan=-np.inf))[:topn]; lo = np.argsort(np.nan_to_num(lg, nan=np.inf))[:topn]
            row.append({"pos": [dec(i) for i in hi], "neg": [dec(i) for i in lo], "norm": float(np.linalg.norm(wb[j, part]))})
        res.append(row)
    return {"names": res, "secs": round(time.time() - t0)}


if modal is not None:
    app = modal.App("pspace-weights")
    hf = modal.Volume.from_name("persona-atlas-hf")
    image = modal.Image.debian_slim().pip_install("numpy", "tokenizers")

    @app.function(image=image, volumes={"/hf": hf}, cpu=16, memory=32768, timeout=3600)
    def probe(pan, fic, layers=None, n_null=64):
        return analyse(SNAP, pan, fic, layers, n_null)

    @app.local_entrypoint()
    def run(out: str, layers: str = "", n_null: int = 64):
        pan, fic = catalogue_names()
        lay = [int(x) for x in layers.split(",")] if layers else None
        r = probe.remote(pan, fic, lay, n_null)
        json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print("WROTE", out, "secs", r["meta"]["secs"])

    @app.function(image=image, volumes={"/hf": hf}, cpu=16, memory=32768, timeout=3600)
    def persona_job(items, layers=None):
        return persona_responses(SNAP, items, layers=layers)

    @app.local_entrypoint()
    def personas(out: str, layers: str = ""):
        """out: .npz with the persona x head responses (not committed; large)."""
        import numpy as np
        items = persona_sample()
        lay = [int(x) for x in layers.split(",")] if layers else None
        r = persona_job.remote(items, lay)
        np.savez_compressed(out, scores=r["scores"], dirs=r["dirs"], var=r["var"], means=r["means"], layers=np.array(r["layers"]),
                            n_tok=np.array(r["n_tok"]), items=np.array(json.dumps(items, ensure_ascii=False)))
        print("WROTE", out, "secs", r["secs"])

    @app.function(image=image, volumes={"/hf": hf}, cpu=8, memory=24576, timeout=1800)
    def name_job(D, allow_names):
        return name_vectors(SNAP, D, allow_names)

    @app.local_entrypoint()
    def name(vecs: str, out: str):
        """vecs: .npz with D [n, 48, 48, 128] and labels; out: JSON with the write-back tokens."""
        import numpy as np
        z = np.load(vecs, allow_pickle=False)
        r = name_job.remote(z["D"].astype(np.float32), json.loads(str(z["allow"])))
        r["labels"] = json.loads(str(z["labels"]))
        json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("WROTE", out, "secs", r["secs"])


if __name__ == "__main__" and "--local" in sys.argv:
    a = sys.argv
    snap = a[a.index("--local") + 1]; out = a[a.index("--out") + 1]
    lay = [int(x) for x in a[a.index("--layers") + 1].split(",")] if "--layers" in a else None
    nn = int(a[a.index("--n-null") + 1]) if "--n-null" in a else 64
    pan, fic = catalogue_names()
    r = analyse(snap, pan, fic, lay, nn)
    json.dump(r, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print("WROTE", out, "secs", r["meta"]["secs"])
