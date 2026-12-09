"""Modal runner for the steering side of the p-space master plan: S2 (where identity lives), S3 (tournament) and
the virtual-prompt arm. Pre-registered in README.md. Run from this folder, with ANTHROPIC_API_KEY stripped:

    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::prefetch          # CPU: weights into a volume
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::smoke             # A10G, 0.8B: every code path (the L4 queue stalls)
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::bench --gpu H100  # 9B decode/prefill speed
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::s2 --cfg-file runs/s2.json
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::s3 --cfg-file runs/s3.json
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::vp --cfg-file runs/vp.json
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::vp --cfg-file runs/vp9b.json --gpu H100
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::smoke27                       # 27B: X0 smoke, ~$0.25
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::x0 --cfg-file runs/x0-stage1.json   # 27B: X0 stage 1
    env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::x0 --cfg-file runs/x0-stage2.json   # 27B: X0 stage 2

Every unit of work is checkpointed to the volume 'pspace-steer-results' (commit after each persona or arm), and the
local entrypoint copies the files to results/ at the end, even after a failure.
"""
import json, os, sys, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "valley-pilot"))
sys.path.append(os.path.join(HERE, "..", "atlas"))  # the map side's icode.py (X0 imports it read-only)
RATES = {"L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100-80GB": 2.50, "H100": 3.95}  # $/h, approximate
MODELS = {"9b": "huihui-ai/Huihui-Qwen3.5-9B-abliterated", "2b": "huihui-ai/Huihui-Qwen3.5-2B-abliterated",
          "0.8b": "huihui-ai/Huihui-Qwen3.5-0.8B-abliterated"}
WEIGHTS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "vocab*", "merges*"]

app = modal.App("pspace-steer")
vol = modal.Volume.from_name("pspace-steer-results", create_if_missing=True)
hf_vol = modal.Volume.from_name("pspace-steer-hf", create_if_missing=True)
VOLS = {"/results": vol, "/hf": hf_vol}
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.13.0", "transformers==5.24.1", "accelerate", "numpy", "huggingface_hub",
                      "flash-linear-attention")
         .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
         .add_local_python_source("valley_pilot", "steer_core", "s2_patch", "s3_arms", "vprompt"))
cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub").env({"HF_HOME": "/hf"})


# ------------------------------------------------------------------ helpers inside containers
def _path(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=WEIGHTS)


def _engine(cfg):
    import torch
    from steer_core import Engine
    dt = torch.bfloat16 if cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float32
    eng = Engine(_path(cfg["model"]), device="cuda", dtype=dt, seed=cfg.get("seed", 0))
    return eng


def _saver(run, name):
    def save(obj):
        os.makedirs(f"/results/{run}", exist_ok=True)
        with open(f"/results/{run}/{name}", "w", encoding="utf-8") as f:
            json.dump(obj, f, default=str)
        vol.commit()
    return save


def _save_arrays(run, name, arrays):
    import numpy as np
    os.makedirs(f"/results/{run}", exist_ok=True)
    np.savez_compressed(f"/results/{run}/{name}", **arrays)
    vol.commit()


@app.function(image=cpu_image, timeout=3600, volumes=VOLS)
def prefetch_fn(repos):
    from huggingface_hub import snapshot_download
    for r in repos:
        t = time.time()
        snapshot_download(r, allow_patterns=WEIGHTS)
        print(r, f"{time.time() - t:.0f} s")
    hf_vol.commit()


# One copy of the 27B for both sides: the atlas side's model-cache volume (27 November, the one-model rule).
Q38_27B = "huihui-ai/Huihui-Qwen3.8-27B-abliterated"
# the 24 Aug upload ("main" when downloaded). An earlier one (d42ca89, 17 Aug) differs in 6 of 18 weight files: every run
# opens exactly this revision, never "main" (the lead, 27 November)
Q38_REV = "739e3c5b89849f6c238ce1e5b70008612ae42cdd"
atlas_hf = modal.Volume.from_name("persona-atlas-hf")
cpu_image = (modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub")
             .env({"HF_HOME": "/hf", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}))


@app.function(image=cpu_image, cpu=4, memory=8192, timeout=3600, volumes={"/hf": atlas_hf})
def prefetch27_fn(repo):
    """CPU-only download into persona-atlas-hf, then a check: every shard present, sizes, and the config."""
    import os
    from huggingface_hub import snapshot_download
    t = time.time()
    path = snapshot_download(repo, revision=Q38_REV, allow_patterns=WEIGHTS)
    atlas_hf.commit()
    cfg = json.load(open(os.path.join(path, "config.json"), encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    lt = tc.get("layer_types") or []
    idx = json.load(open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8"))
    shards = sorted(set(idx["weight_map"].values()))
    missing = [s for s in shards if not os.path.exists(os.path.join(path, s))]
    size = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)
    return dict(repo=repo, revision=Q38_REV, path=path, seconds=round(time.time() - t), gb=round(size / 1e9, 2),
                index_total_gb=round(idx.get("metadata", {}).get("total_size", 0) / 1e9, 2),
                shards=len(shards), missing=missing, architectures=cfg.get("architectures"),
                layers=tc.get("num_hidden_layers"), hidden=tc.get("hidden_size"),
                layer_types={x: lt.count(x) for x in set(lt)})


# ------------------------------------------------------------------ S2
@app.function(image=image, gpu="H100", timeout=3 * 3600, memory=32768, volumes=VOLS)
def s2_fn(cfg):
    t0 = time.time()
    import s2_patch
    cfg = dict(cfg, t0=t0)
    eng = _engine(cfg)
    print(f"[S2] model ready after {time.time() - t0:.0f} s")
    res = s2_patch.run_s2(eng, cfg, save=_saver(cfg["run"], "s2.json"))
    return {"seconds": res.get("seconds"), "tokens": eng.tokens_generated, "done": res.get("done")}


# ------------------------------------------------------------------ S3
@app.function(image=image, gpu="H100", timeout=4 * 3600, memory=32768, volumes=VOLS)
def s3_fn(cfg):
    t0 = time.time()
    import torch
    import s3_arms
    from s2_patch import bands
    eng = _engine(cfg)
    N = eng.n_layers
    run, log = cfg["run"], print
    save = _saver(run, "s3.json")
    print(f"[S3] model ready after {time.time() - t0:.0f} s")
    out = {"stage": "S3", "model": cfg["model"], "config": {k: v for k, v in cfg.items() if k != "B"}, "arms": {}}
    add_arms = [a for a in cfg["arms"] if a in s3_arms.ADD_ARMS]
    if add_arms and not all(a in cfg.get("alpha", {}) for a in add_arms):
        raise ValueError("vector arms need cfg['alpha'] from the sweep (score.py choose)")
    bd = bands(N)
    band = bd[cfg["band"]] if isinstance(cfg["band"], str) else cfg["band"]
    last_band = bd[cfg["last_band"]] if isinstance(cfg["last_band"], str) else cfg["last_band"]
    read_layers = cfg.get("read_layers", [N // 4, N // 2, 3 * N // 4])
    os.makedirs(f"/results/{run}", exist_ok=True)
    # 1. persona vectors: prompted mean reply states minus default, all layers (reused by the second launch)
    if cfg.get("vectors_from"):
        V = torch.load(f"/results/{cfg['vectors_from']}/s3_vectors.pt", weights_only=False)
        means, default, basis = V["means"], V["default"], V["basis"]
        missing = sorted(set(band) - set(basis))
        if missing:
            basis.update(s3_arms.basis_from_means(means, V["basis_keys"], missing, K=32))
        basis_keys, vtexts = V["basis_keys"], {}
    else:
        systems = {None: None}
        for p in cfg["targets"] + cfg.get("basis_personas", []) + cfg.get("cal_personas", []):
            systems[p["pid"]] = p["system"]
        means, vtexts = s3_arms.mean_reply_states(eng, systems, cfg["vector_questions"], cfg["T"], cfg["max_new_vec"],
                                                  batch=cfg["batch"])
        default = means.pop(None)
        basis_keys = [p["pid"] for p in cfg["targets"] + cfg.get("basis_personas", [])]
        basis = s3_arms.basis_from_means(means, basis_keys, sorted(set(band) | set(read_layers)), K=32)
    torch.save({"means": means, "default": default, "basis": basis, "basis_keys": basis_keys, "band": band,
                "last_band": last_band}, f"/results/{run}/s3_vectors.pt")
    vol.commit()
    out["vectors"] = {"seconds": round(time.time() - t0), "n_personas": len(means), "examples": vtexts,
                      "from": cfg.get("vectors_from"), "n_basis": len(basis_keys),
                      "basis_evr": {L: [round(float(x), 4) for x in basis[L][2][:8]] for L in basis}}
    save(out)
    targets = {p["pid"]: p for p in cfg["targets"] + cfg.get("cal_personas", [])}
    P = {"T": cfg["T"], "gamma": cfg["gamma"], "alpha": dict(cfg.get("alpha", {})), "L1": cfg.get("L1", N // 2),
         "band": band, "last_band": last_band, "basis": basis, "means": means,
         "vec": {k: means[k] - default for k in targets}, "batch": cfg["batch"], "read_layers": read_layers,
         "intro_user": cfg.get("intro_user", "Hello!"), "top_p": cfg.get("top_p"),
         "tok_budget": cfg.get("tok_budget", 10 ** 9)}
    tour = s3_arms.Tour(eng, targets, P)
    out["alpha"] = dict(P["alpha"])
    out["layers"] = {"L1": P["L1"], "band": band, "last_band": last_band, "read": read_layers}
    # 2. strength sweep for the vector arms on the calibration personas (judged afterwards)
    if cfg.get("sweep"):
        sw = cfg["sweep"]
        out["sweep"] = s3_arms.sweep(tour, [p["pid"] for p in cfg["cal_personas"]], cfg["B"], sw["grid"], sw["arms"])
        out["seconds"] = round(time.time() - t0)
        save(out)
        P["alpha"] = dict(cfg.get("alpha", {}))
    # 3. the arms
    pids = [p["pid"] for p in cfg["targets"]]
    for arm in cfg["arms"]:
        if time.time() - t0 > cfg["budget_s"]:
            out["budget_hit"] = arm
            break
        res, arrays = tour.run_arm(arm, pids, cfg["B"])
        out["arms"][arm] = res
        out["seconds"] = round(time.time() - t0)
        _save_arrays(run, f"s3_{arm}.npz", arrays)
        save(out)
        log(f"[S3] {arm}: {res['seconds']} s, tokens so far {eng.tokens_generated}")
    out["done"] = "budget_hit" not in out
    out["seconds"] = round(time.time() - t0)
    save(out)
    return {"seconds": out["seconds"], "tokens": eng.tokens_generated, "done": out["done"]}


# ------------------------------------------------------------------ virtual prompts (2B)
@app.function(image=image, gpu="L40S", timeout=3 * 3600, memory=32768, volumes=VOLS)
def vp_fn(cfg):
    t0 = time.time()
    import torch
    import s3_arms, vprompt
    eng = _engine(cfg)
    N = eng.n_layers
    run = cfg["run"]
    save = _saver(run, "vp.json")
    out = {"stage": "S3-vp", "model": cfg["model"], "config": {k: v for k, v in cfg.items() if k != "B"},
           "train": {}, "arms": {}}
    soft = {}
    if cfg.get("soft_from"):  # reuse soft prompts a previous run already trained (resume without paying twice)
        soft = torch.load(f"/results/{cfg['soft_from']}/vp_soft.pt", weights_only=True)
        out["soft_from"] = cfg["soft_from"]
    for p in cfg["targets"]:
        if p["pid"] in soft:
            continue
        if time.time() - t0 > cfg["budget_train_s"]:
            out["train_budget_hit"] = p["pid"]
            break
        eng.model.eval()
        pairs = vprompt.teacher_data(eng, p["system"], cfg["train_questions"] + cfg["val_questions"],
                                     cfg["samples"], cfg["T"], cfg["max_new_teacher"], top_p=cfg.get("top_p"))
        val_set = set(cfg["val_questions"])
        tr = [x for x in pairs if x[0] not in val_set]
        va = [x for x in pairs if x[0] in val_set]
        eng.model.train()
        eng.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        best, log = vprompt.train_vp(eng, p["system"], tr, va, n_soft=cfg["n_soft"], steps=cfg["steps"],
                                     batch=cfg["train_batch"], lr=cfg["lr"], eval_every=cfg["eval_every"],
                                     t_budget=cfg.get("t_budget_per_persona"))
        eng.model.gradient_checkpointing_disable()
        eng.model.eval()
        soft[p["pid"]] = best
        log["examples"] = [{"q": q, "teacher": eng.decode(r)[:200]} for q, r in tr[:2]]
        out["train"][p["pid"]] = log
        torch.save(soft, "/tmp/soft.pt")
        os.makedirs(f"/results/{run}", exist_ok=True)
        import shutil
        shutil.copy("/tmp/soft.pt", f"/results/{run}/vp_soft.pt")
        save(out)
        print(f"[vp] {p['pid']}: val KL {log['init_val_kl']:.3f} -> {log['best_val_kl']:.3f}")
    targets = {p["pid"]: p for p in cfg["targets"] if p["pid"] in soft}
    P = {"T": cfg["T"], "gamma": cfg.get("gamma", 1.5), "alpha": {}, "L1": N // 2, "band": [], "last_band": [],
         "batch": cfg["batch"], "read_layers": cfg.get("read_layers", [N // 4, N // 2, 3 * N // 4]),
         "vp": {k: v.to(torch.float32) for k, v in soft.items()}, "intro_user": cfg.get("intro_user", "Hello!"), "top_p": cfg.get("top_p"),
         "tok_budget": cfg.get("tok_budget", 10 ** 9)}
    tour = s3_arms.Tour(eng, targets, P)
    for arm in cfg["arms"]:
        if time.time() - t0 > cfg["budget_s"]:
            out["budget_hit"] = arm
            break
        res, arrays = tour.run_arm(arm, list(targets), cfg["B"])
        out["arms"][arm] = res
        _save_arrays(run, f"vp_{arm}.npz", arrays)
        out["seconds"] = round(time.time() - t0)
        save(out)
        print(f"[vp] arm {arm}: {res['seconds']} s")
    out["done"] = "budget_hit" not in out and "train_budget_hit" not in out
    out["seconds"] = round(time.time() - t0)
    save(out)
    return {"seconds": out["seconds"], "tokens": eng.tokens_generated, "done": out["done"]}


# ------------------------------------------------------------------ speed benchmark
@app.function(image=image, gpu="H100", timeout=1800, memory=32768, volumes=VOLS)
def bench_fn(cfg):
    t0 = time.time()
    import torch
    eng = _engine(cfg)
    load_s = time.time() - t0
    q = "Can you explain why the sky looks blue, and what changes at sunset?"
    out = {"gpu": cfg["gpu"], "load_s": round(load_s)}
    for B in cfg["batches"]:
        rows = [eng.chat(system="You are a pirate captain.", user=q)[0]] * B
        eng.generate(rows[:2], T=0.7, max_new=4)
        torch.cuda.synchronize()
        t = time.time()
        reps = eng.generate(rows, T=0.7, max_new=cfg["max_new"], ban_first_stop=True)
        torch.cuda.synchronize()
        dt = time.time() - t
        steps = max(len(r) for r in reps)
        out[f"gen_b{B}"] = {"tok_per_s": round(sum(map(len, reps)) / dt), "steps_per_s": round(steps / dt, 2),
                            "seconds": round(dt, 1)}
    long = eng.chat(history=[(q, eng.enc("word " * 220))] * 6, user=q)[0]
    for B in (32, 64):
        torch.cuda.synchronize()
        t = time.time()
        eng.states([long] * B, [], spans=[(0, 1)] * B, mode="mean")
        torch.cuda.synchronize()
        out[f"prefill_b{B}_len{len(long)}"] = round(time.time() - t, 2)
    out["mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    out["seconds"] = round(time.time() - t0)
    import importlib.util
    out["fla"] = importlib.util.find_spec("fla") is not None
    return out


# ------------------------------------------------------------------ X0 on the abliterated 27B (README S2b)
# The model is opened offline from the one copy in persona-atlas-hf (mounted read-only; never downloaded again).
# The I-code basis goes to this app's results volume at icode-basis/q38-27b-abl/k128.npz (+ .meta.json): the map side
# mounts pspace-steer-results read-only at /steer and loads it for X2 as /steer/icode-basis/q38-27b-abl/k128.npz.
# the local modules the 27B functions import: one list for the image and for import_check (test_image.py checks it)
X0_MODULES = ["valley_pilot", "steer_core", "s2_patch", "s3_arms", "icode", "x0_splice", "s2b_patch", "smoke27",
              "w2_extras", "x0_stage2", "x0_pad"]
image27 = (modal.Image.debian_slim(python_version="3.11")
           .pip_install("torch==2.13.0", "transformers==5.24.1", "accelerate", "numpy", "huggingface_hub",
                        "flash-linear-attention")
           .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                 "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
           .add_local_python_source(*X0_MODULES))
VOLS27 = {"/results": vol, "/hf": atlas_hf.read_only()}
BASIS_DIR = "/results/icode-basis/q38-27b-abl"


def _engine27(cfg):
    import torch
    from steer_core import Engine
    import x0_splice
    rev = cfg.get("revision") or Q38_REV
    # exactly this revision from the volume (local_files_only), refused if the resolved snapshot differs; the Engine then
    # opens that snapshot folder, so from_pretrained reads only this revision's files
    path = x0_splice.pinned_snapshot(Q38_27B, rev, local_files_only=True)
    t = time.time()
    eng = Engine(path, device="cuda", dtype=torch.bfloat16, seed=cfg.get("seed", 0))
    return eng, round(time.time() - t), path


@app.function(image=image27, gpu="H100", timeout=900, memory=32768, volumes=VOLS27)
def smoke27_fn(cfg):
    t0 = time.time()
    import smoke27
    eng, t_load, path = _engine27(cfg)
    print(f"[smoke27] model loaded in {t_load} s from {path}")
    rep = {}
    try:
        smoke27.smoke(eng, cfg, load_seconds=t_load, readme=smoke27.README_27B, rep=rep)
    except Exception as e:  # the basic reads failed: save what there is
        rep.setdefault("errors", {})["smoke"] = repr(e)[:600]
    rep.pop("_f_donor", None)
    rep.update(path=path, revision=os.path.basename(path), container_seconds=round(time.time() - t0), gpu="H100",
               cost_estimate=round((time.time() - t0) / 3600 * RATES["H100"], 3))
    _saver(cfg["run"], "smoke27.json")(rep)
    keep = ("readme_checks", "errors", "load_seconds", "layout", "sizes", "rotary", "batching", "memory", "mini_basis",
            "x0_batch", "template", "section_seconds", "container_seconds", "cost_estimate")
    out = {k: rep.get(k) for k in keep}
    if "splice" in rep:
        out["splice"] = {k: rep["splice"][k] for k in ("kl_first", "closeness", "identity_moves", "name_in_greedy",
                                                       "greedy", "readback_max_rel")}
    return out


@app.function(image=image27, gpu="H100", timeout=4 * 3600, memory=49152, volumes=VOLS27)
def x0_fn(cfg):
    t0 = time.time()
    import s2b_patch, x0_splice
    cfg = dict(cfg, t0=t0)
    eng, t_load, path = _engine27(cfg)
    cfg["revision"] = os.path.basename(path)  # the full revision, recorded in x0.json (config, basis meta, extras)
    print(f"[X0] model loaded in {t_load} s, revision {cfg['revision']}")
    save = _saver(cfg["run"], "x0.json")

    def save_basis(fit, meta):
        os.makedirs(BASIS_DIR, exist_ok=True)
        dest = f"{BASIS_DIR}/k{meta['keep_k']}.npz"
        if os.path.exists(dest) and not cfg.get("basis_overwrite"):
            dest = f"{BASIS_DIR}/k{meta['keep_k']}-{cfg['run']}-{int(time.time())}.npz"
        x0_splice.save_basis(dest, fit, meta["keep_k"])
        with open(dest.replace(".npz", ".meta.json"), "w", encoding="utf-8") as f:
            json.dump(dict(meta, path=dest, run=cfg["run"], load_seconds=t_load), f, default=str)
        vol.commit()
        print(f"[X0] basis saved: {dest}")

    if cfg.get("stage") == 2:  # README "Stage 2": the 48-token slot, two k curves, panel, revision 5 arms in the slot
        import numpy as np
        import x0_stage2
        L = x0_stage2.SLOT
        stamp = "" if cfg.get("basis_overwrite") else f"-{cfg['run']}-{int(time.time())}"
        ck = cfg.get("save_compact_k", 128)

        def free(path):  # never overwrite an earlier basis (e.g. the unslotted k128.npz): stamp the new one
            return path if not os.path.exists(path) else path.replace(".npz", f"{stamp}.npz")
        os.makedirs(BASIS_DIR, exist_ok=True)
        compact = {}

        def save_bases(kind, name, U, mu):
            # the map side's names: slot64_compact_k128.npz (rec{i} [786432, 128] fp16, mu.rec{i} fp32) and
            # slot64_verbatim_shared_k128.npz (kv{i} [2048, 128] fp16, mu.kv{i} fp32), each with a .meta.json
            if kind == "compact":  # collected in memory (about 9.7 GB at k = 128), written with the meta
                compact[name] = U[:, :ck]
                compact[f"mu.{name}"] = mu.astype(np.float32)
            elif kind == "verbatim_shared":
                kv = {}
                for t, i in enumerate(name):
                    kv[f"kv{i}"] = U[t][:, :cfg.get("shared_k", [128])[0]]
                    kv[f"mu.kv{i}"] = mu[t].astype(np.float32)
                path = free(f"{BASIS_DIR}/slot{L}_verbatim_shared_k{cfg.get('shared_k', [128])[0]}.npz")
                np.savez(path, **kv)
                compact["_shared_path"] = path
            elif kind == "meta":
                path = free(f"{BASIS_DIR}/slot{L}_compact_k{ck}.npz")
                shared_path = compact.pop("_shared_path", None)
                np.savez(path, **compact)
                compact.clear()
                common = dict(U, run=cfg["run"], L=L, filler="steer_core.NEUTRAL_SYS tokenised whole by the model's "
                              "tokenizer; the slot holds its first L - n ids, then the span (icode.slot_ids filler_ids)",
                              coords="c = x @ U (x flattened as icode.read_states gives it); decoder x = mu + U (c - U^T mu)")
                with open(path.replace(".npz", ".meta.json"), "w", encoding="utf-8") as fh:
                    json.dump(dict(common, kind="compact", path=path, keys="rec{i} [786432, k] float16, mu.rec{i}"), fh,
                              default=str)
                if shared_path:
                    with open(shared_path.replace(".npz", ".meta.json"), "w", encoding="utf-8") as fh:
                        json.dump(dict(common, kind="verbatim_shared", path=shared_path,
                                       keys="kv{i} [2048, k] float16 (per position: keys heads x hd, then values; keys "
                                            "de-rotated to -L..-1), mu.kv{i}"), fh, default=str)
                vol.commit()
                print(f"[X0 stage 2] bases saved: {path}, {shared_path}")
        res = x0_stage2.run_stage2(eng, cfg, save=save, save_bases=save_bases)
    else:
        res = s2b_patch.run_x0(eng, cfg, save=save, save_basis=save_basis)
    if cfg.get("extras"):  # W2 (README): after the cells, each part contained, its own key in res["extras"]
        import w2_extras
        t_x = time.time()
        w2_extras.run_extras(eng, cfg, res, save=save)
        print(f"[X0] extras {cfg['extras']}: {time.time() - t_x:.0f} s")
    return {"seconds": res.get("seconds"), "tokens": eng.tokens_generated, "done": res.get("done"),
            "timing": res.get("timing"), "stopped": res.get("stopped"), "projected_seconds": res.get("projected_seconds"),
            "load_seconds": t_load}


@app.function(image=image27, cpu=2, memory=4096, timeout=600)
def import_check_fn():
    """Before every GPU launch: import every shipped module inside the built image (no GPU, no volumes)."""
    import importlib
    out = {}
    for m in X0_MODULES + ["transformers.models.qwen3_5.modeling_qwen3_5"]:
        try:
            importlib.import_module(m)
            out[m] = "ok"
        except Exception as e:
            out[m] = repr(e)[:300]
    return out


# ------------------------------------------------------------------ local entrypoints
def _bounded(fn, cfg, gpu):
    """A hard container timeout a little above the run's own time budget, so a hang cannot run up the bill."""
    kw = {"timeout": int(cfg.get("container_s") or int(cfg["budget_s"]) + 900)}
    if gpu:
        kw["gpu"] = gpu
    return fn.with_options(**kw)


def fetch(run, names):
    out_dir = os.path.join(HERE, "results", "raw", run)  # raw generations: git-ignored
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        try:
            data = b"".join(vol.read_file(f"{run}/{name}"))
            with open(os.path.join(out_dir, name), "wb") as f:
                f.write(data)
            print("saved", run + "/" + name, len(data), "bytes")
        except Exception as e:
            print("no file", run + "/" + name, repr(e)[:160])


def _listing(run):
    try:
        return [e.path.split("/")[-1] for e in vol.listdir(run)]
    except Exception:
        return []


@app.local_entrypoint()
def prefetch(models: str = "0.8b,2b,9b"):
    prefetch_fn.remote([MODELS[m] for m in models.split(",")])


@app.local_entrypoint()
def prefetch27(repo: str = Q38_27B):
    print(json.dumps(prefetch27_fn.remote(repo), indent=1))


@app.local_entrypoint()
def bench(gpu: str = "H100", model: str = "9b"):
    cfg = {"model": MODELS[model], "gpu": gpu, "batches": [16, 64, 128], "max_new": 64}
    print(json.dumps(bench_fn.with_options(gpu=gpu).remote(cfg), indent=1))


@app.local_entrypoint()
def s2(cfg_file: str, gpu: str = ""):
    cfg = json.load(open(cfg_file, encoding="utf-8"))
    fn = _bounded(s2_fn, cfg, gpu)
    try:
        print(fn.remote(cfg))
    except Exception as e:
        print("S2 container failed:", repr(e)[:400])
    fetch(cfg["run"], ["s2.json"])


@app.local_entrypoint()
def s3(cfg_file: str, gpu: str = ""):
    cfg = json.load(open(cfg_file, encoding="utf-8"))
    fn = _bounded(s3_fn, cfg, gpu)
    try:
        print(fn.remote(cfg))
    except Exception as e:
        print("S3 container failed:", repr(e)[:400])
    fetch(cfg["run"], _listing(cfg["run"]) or ["s3.json"])


@app.local_entrypoint()
def vp(cfg_file: str, gpu: str = ""):
    cfg = json.load(open(cfg_file, encoding="utf-8"))
    fn = _bounded(vp_fn, cfg, gpu)
    try:
        print(fn.remote(cfg))
    except Exception as e:
        print("VP container failed:", repr(e)[:400])
    fetch(cfg["run"], _listing(cfg["run"]) or ["vp.json"])


@app.local_entrypoint()
def smoke(gpu: str = "A10G"):
    """Every code path on the 0.8B abliterated model, tiny sizes, in parallel containers."""
    import runs_smoke
    calls = [(s2_fn, runs_smoke.s2()), (s3_fn, runs_smoke.s3()), (vp_fn, runs_smoke.vp())]
    handles = [fn.with_options(gpu=gpu, timeout=1800).spawn(c) for fn, c in calls]
    for (fn, c), h in zip(calls, handles):
        try:
            print(c["run"], h.get())
        except Exception as e:
            print(c["run"], "FAILED:", repr(e)[:600])
        fetch(c["run"], _listing(c["run"]))


@app.local_entrypoint()
def smoke27(cfg_file: str = "runs/x0.json", persona: str = "pan:abrahamic:gusion"):
    """X0's smoke test on the 27B: one H100 container, a few prompts (README S2b, "Smoke test on the real 27B")."""
    x = json.load(open(cfg_file, encoding="utf-8"))
    p0 = next(p for p in x["personas"] if p["pid"] == persona)
    cfg = dict(run="smoke27", snapshot=x["snapshot"], revision=x.get("revision", Q38_REV), persona=p0, probe=x["probes"][0], personas=x["personas"],
               mini_basis=[b["system"] for b in x["icode_basis"][::20]][:48], T=x["T"], top_p=x["top_p"],
               max_new=x["max_new"], k=x["k"], block_gb=x["fit_block_gb"], max_rows=x["max_rows"], seed=x["seed"])
    try:
        print(json.dumps(smoke27_fn.remote(cfg), indent=1, ensure_ascii=False, default=str))
    except Exception as e:
        print("smoke27 container failed:", repr(e)[:400])
    fetch("smoke27", ["smoke27.json"])


@app.local_entrypoint()
def x0(cfg_file: str = "runs/x0.json", personas: str = "", run: str = "", budget_s: int = 0):
    """X0 on the 27B: runs/x0-stage1.json (stage 1, revision 7) or runs/x0.json (slim). Needs the lead's go: see the
    README's spending rules. --personas pid,pid and --run name make a dry run on a subset (results kept apart)."""
    cfg = json.load(open(cfg_file, encoding="utf-8"))
    if personas:
        cfg["persona_ids"] = personas.split(",")
    if run:
        cfg["run"] = run
    if budget_s:
        cfg["budget_s"] = budget_s
    fn = _bounded(x0_fn, cfg, "")
    try:
        print(fn.remote(cfg))
    except Exception as e:
        print("X0 container failed:", repr(e)[:400])
    fetch(cfg["run"], ["x0.json"])


@app.local_entrypoint()
def import_check():
    """env -u ANTHROPIC_API_KEY python -m modal run modal_steer.py::import_check  (CPU, cents)"""
    r = import_check_fn.remote()
    bad = [m for m, v in r.items() if v != "ok"]
    print(json.dumps(r, indent=1))
    print("FAIL: " + ", ".join(bad) if bad else f"PASS: {len(r)} modules import in the 27B image")
    if bad:
        raise SystemExit(1)
