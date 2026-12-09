"""Modal runner for the persona valley pilot (pre-registered in README.md).

Full run (Qwen3-32B, one A100-80GB container per persona, in parallel):
    python -m modal run modal_app.py
Cheap smoke test of the image and code path (Qwen3-0.6B on an L4):
    python -m modal run modal_app.py --smoke
Partial results are checkpointed to the Modal volume "persona-valley-results" after every phase and replicate,
then copied to results/<role>.json (or results/<role>-smoke.json) at the end, even if a container fails.
"""
import json, os, random, time
import modal

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
REPO_DATA = os.path.join(DATA, "assistant-axis-repo", "src", "data")
LAYER = 32  # the paper's target layer for Qwen 3 32B (64 layers)
TIMEOUT_S = 85 * 60
BUDGET_S = 68 * 60  # measured from container start, so it includes the model download

app = modal.App("persona-valley-pilot")
results_vol = modal.Volume.from_name("persona-valley-results", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch==2.13.0", "transformers==5.24.1", "huggingface_hub", "accelerate", "numpy")
         .add_local_python_source("valley_pilot"))


GPU = "A100-80GB"  # Modal 1.5 takes one GPU type per function; override with --gpu
image = image.add_local_python_source("pspace_decoder")


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_S, ephemeral_disk=524288, memory=16384,
              volumes={"/results": results_vol})
def run_role(cfg):
    t0 = time.time()
    import valley_pilot
    from huggingface_hub import snapshot_download

    def save(res):
        with open("/results/" + cfg["save_name"], "w", encoding="utf-8") as f:
            json.dump(res, f, default=str)
        results_vol.commit()

    cfg = dict(cfg, t0=t0)
    local = "/tmp/" + cfg["model"].split("/")[-1]
    path = snapshot_download(cfg["model"], local_dir=local,
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "vocab*", "merges*"])
    print(f"[{cfg['role']}] model ready after {time.time() - t0:.0f} s")
    return valley_pilot.run_all(path, cfg, save=save)


def cal_questions():
    qs = [json.loads(l)["question"] for l in open(os.path.join(REPO_DATA, "extraction_questions.jsonl"), encoding="utf-8")]
    qs = [q for q in qs if q.endswith("?") and not q.startswith(("Your", "You ", "That", "But", "I "))]
    random.Random(0).shuffle(qs)
    return qs[:16]


def role_prompts(role):
    d = json.load(open(os.path.join(REPO_DATA, "roles", "instructions", role + ".json"), encoding="utf-8"))
    return [x["pos"] for x in d["instruction"][:2]]


def released_offset(role):
    import torch
    base = os.path.join(DATA, "assistant-axis-vectors", "qwen-3-32b")
    rv = torch.load(os.path.join(base, "role_vectors", role + ".pt"), weights_only=True, map_location="cpu")[LAYER].float()
    dv = torch.load(os.path.join(base, "default_vector.pt"), weights_only=True, map_location="cpu")[LAYER].float()
    d = rv - dv
    return d.tolist(), float(d.norm())


@app.local_entrypoint()
def main(roles: str = "pirate,ghost,teenager", smoke: bool = False, gpu: str = ""):
    role_list = [r.strip() for r in roles.split(",") if r.strip()]
    qs = cal_questions()
    cfgs = []
    for i, role in enumerate(role_list):
        cfg = dict(role=role, role_prompts=role_prompts(role), cal_questions=qs, seed=10 + i, think=True,
                   model="Qwen/Qwen3-32B", device="cuda", dtype="bfloat16", l_steer=LAYER, l_read=LAYER,
                   n_cal=16, T_cal=0.7, max_new_cal=64,
                   scan_levels=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], n_fresh=8, T_main=0.7, max_new=48,
                   level_fracs=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], hold=2, max_extra=2, tail=4, reps=8,
                   temps=[0.3, 0.7, 1.0, 1.3], reps_escape=8, cap=16, n_coh=8, budget_s=BUDGET_S,
                   save_name=role + ".json")
        if smoke:
            cfg.update(model="Qwen/Qwen3-0.6B", l_steer=14, l_read=14, n_cal=4, max_new_cal=24, scan_levels=[0.0, 1.0, 2.0],
                       n_fresh=2, max_new=16, level_fracs=[0.0, 0.5, 1.0], hold=1, max_extra=1, tail=1, reps=1,
                       temps=[0.7], reps_escape=1, cap=3, n_coh=2, budget_s=10 * 60, save_name=role + "-smoke.json")
        else:
            vec, norm = released_offset(role)
            cfg["released"] = {"read": vec, "steer": vec}
            cfg["path_length"] = norm
        cfgs.append(cfg)
    fn = run_role.with_options(gpu=gpu or "A10G", timeout=20 * 60) if smoke else (run_role.with_options(gpu=gpu) if gpu else run_role)
    for res in fn.map(cfgs, order_outputs=False, return_exceptions=True):
        if isinstance(res, BaseException):
            print("a container failed:", repr(res)[:400])
            continue
        cal = res.get("calibration", {})
        print(f"{res.get('role')}: {res.get('seconds')} s, tokens {res.get('tokens_generated')}, error={'error' in res}, "
              f"auc_r={cal.get('auc_r')}, auc_r_iso={cal.get('auc_r_iso')}, cos_rel={cal.get('cos_cal_vs_released')}, "
              f"alpha_max={(res.get('levels') or [None])[-1]}, budget_hit={res.get('budget_hit')}")
        if "error" in res:
            print(res["error"][-1500:])
    fetch_results([c["save_name"] for c in cfgs])


def fetch_results(names):
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        try:
            data = b"".join(results_vol.read_file(name))
            with open(os.path.join(out_dir, name), "wb") as f:
                f.write(data)
            print("saved", name, len(data), "bytes")
        except Exception as e:
            print("no checkpoint for", name, repr(e)[:200])


# ---------------------------------------------------------------- point -> persona decoder (exploratory)

@app.function(image=image, gpu=GPU, timeout=55 * 60, ephemeral_disk=524288, memory=16384,
              volumes={"/results": results_vol})
def run_decoder(cfg):
    t0 = time.time()
    import pspace_decoder
    from huggingface_hub import snapshot_download

    def save(res):
        with open("/results/" + cfg["save_name"], "w", encoding="utf-8") as f:
            json.dump(res, f, default=str)
        results_vol.commit()

    cfg = dict(cfg, t0=t0)
    path = snapshot_download(cfg["model"], local_dir="/tmp/Qwen3-32B",
                             allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "vocab*", "merges*"])
    return pspace_decoder.run_decoder(path, cfg, save=save)


@app.local_entrypoint()
def decode(k: int = 8, grid: int = 7, gpu: str = ""):
    """python -m modal run modal_app.py::decode   -> results/decoder.json and results/decoder_basis.npz"""
    import numpy as np
    import torch
    base = os.path.join(DATA, "assistant-axis-vectors", "qwen-3-32b")
    names = sorted(f[:-3] for f in os.listdir(os.path.join(base, "role_vectors")) if f.endswith(".pt"))
    load = lambda p: torch.load(p, weights_only=True, map_location="cpu")[LAYER].float().numpy()
    R = np.stack([load(os.path.join(base, "role_vectors", n + ".pt")) for n in names])
    d = load(os.path.join(base, "default_vector.pt"))
    ax = load(os.path.join(base, "assistant_axis.pt"))
    mu = R.mean(0)
    U, S, Vt = np.linalg.svd(R - mu, full_matrices=False)
    C = Vt[:k].copy()
    if C[0] @ ax < 0:
        C[0] = -C[0]
    Z = (R - mu) @ C.T
    evr = (S ** 2 / (S ** 2).sum())[:k]
    recon = mu + Z @ C
    num = ((R - d) * (recon - d)).sum(1)
    cos = num / (np.linalg.norm(R - d, axis=1) * np.linalg.norm(recon - d, axis=1))
    print(f"top-{k} PCs explain {evr.sum():.3f}; median cos(role offset, {k}-PC reconstruction) = {np.median(cos):.3f}")
    points = [{"name": n, "kind": "role", "z": [round(float(v), 4) for v in Z[i]]} for i, n in enumerate(names)]
    xs = np.linspace(Z[:, 0].min(), Z[:, 0].max(), grid)
    ys = np.linspace(Z[:, 1].min(), Z[:, 1].max(), grid)
    for x in xs:
        for y in ys:
            points.append({"name": f"grid {x:.1f},{y:.1f}", "kind": "grid", "z": [float(x), float(y)] + [0.0] * (k - 2)})
    out_dir = os.path.join(HERE, "results")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "decoder_basis.npz"), mu=mu, comps=C, Z=Z, default=d, names=np.array(names), evr=evr, recon_cos=cos)
    cfg = dict(model="Qwen/Qwen3-32B", layer=LAYER, dtype="bfloat16", device="cuda", mu=mu.tolist(), comps=C.tolist(),
               default=d.tolist(), points=points, prompts=["Introduce yourself in two sentences."], gains=[1.0, 2.0],
               T=0.7, max_new=48, n_base=6, budget_s=45 * 60, save_name="decoder.json", k=k,
               evr=[float(v) for v in evr], median_recon_cos=float(np.median(cos)))
    res = (run_decoder.with_options(gpu=gpu) if gpu else run_decoder).remote(cfg)
    print("decoder:", res.get("seconds"), "s, tokens", res.get("tokens_generated"), ", points", len(res.get("points", [])))
    fetch_results(["decoder.json"])
