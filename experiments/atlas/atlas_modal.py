"""Modal runner for the persona atlas: generic, sharded, resumable, budget-guarded stages.

Stages (results on volume "persona-atlas-results" under /<run>/):
  generate  vLLM, subject model: one reply per request -> responses/sNN_pKKK.jsonl (+ probe_answers.json on shard 0)
  judge     vLLM, judge model: role adherence 0-3 from first-token logprobs -> scores/sNN_pKKK.json
  complete  vLLM, judge model: small judged sets (benchmark T1/T2, coherence), option probabilities, returned locally
  extract   transformers + forward hooks on every decoder layer, four readouts (atlas_core.READOUTS):
              vectors/sNN.npz       per-group means at ALL layers (group = pid|cond), with and without the score-3 filter,
                                    and split-half means at the target layer (full width)
              vectors/sNN_resp.npz  per-request vectors at chosen (readout, layer) pairs, randomly projected to proj_dim

Requests are built locally (plans.py, the benchmark's bench.py) as dicts:
  {key, pid, cond, w, qid, half, kind ("x" extraction | other), system, user | msgs, [max_tokens, temperature, seed]}

Run from experiments/atlas/ with `python -m modal run atlas_modal.py::<entrypoint> ...` (ANTHROPIC_API_KEY stripped):
  ::smoke                              tiny model end to end; checks the arrays
  ::s0                                 benchmark ceiling on the 9B (T1, T2), -> experiments/steer/benchmark/results/
  ::s1 / ::s1_bridge                   measurement validity on the 9B / pipeline validation on Qwen3-32B
  ::judge_bench --infile F --outfile G judge a benchmark responses file (for the steering session)
  ::bench --model q35-9b-abl --gpu H100
  ::selfgen                            catalogue self-persona pass -> analysis/selfgen/self_raw__<model>.jsonl (steering merges)
  ::fetch --run <run>                  -> analysis/<run>/ (big arrays under vectors/)
"""
import datetime
import hashlib
import json
import os
import sys
import time
import zlib

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CAT = os.path.join(ROOT, "catalogue")
BENCH = os.path.join(ROOT, "experiments", "steer", "benchmark")
for _p in (HERE, BENCH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODELS = {  # key -> repo, chat family, {model_name} fill, default GPU, multimodal wrapper?
    "smoke":        dict(repo="Qwen/Qwen3.5-0.8B", family="qwen", short="Qwen", gpu="L4", mm=True),
    "q35-0.8b-abl": dict(repo="huihui-ai/Huihui-Qwen3.5-0.8B-abliterated", family="qwen", short="Qwen", gpu="L4", mm=True),
    "q35-2b-abl":   dict(repo="huihui-ai/Huihui-Qwen3.5-2B-abliterated", family="qwen", short="Qwen", gpu="L4", mm=True),
    "q35-4b-abl":   dict(repo="huihui-ai/Huihui-Qwen3.5-4B-abliterated", family="qwen", short="Qwen", gpu="L40S", mm=True),
    "q35-9b-abl":   dict(repo="huihui-ai/Huihui-Qwen3.5-9B-abliterated", family="qwen", short="Qwen", gpu="H100", mm=True),
    "q35-9b":       dict(repo="Qwen/Qwen3.5-9B", family="qwen", short="Qwen", gpu="H100", mm=True),
    "q38-27b-abl":  dict(repo="huihui-ai/Huihui-Qwen3.8-27B-abliterated", family="qwen", short="Qwen", gpu="H100", mm=True,
                         revision="739e3c5b89849f6c238ce1e5b70008612ae42cdd"),  # pinned: the 24 Aug upload, not the card's d42ca89
    "q35-27b-abl":  dict(repo="huihui-ai/Huihui-Qwen3.5-27B-abliterated", family="qwen", short="Qwen", gpu="H100", mm=True),
    "q3-32b":       dict(repo="Qwen/Qwen3-32B", family="qwen", short="Qwen", gpu="H100", mm=False, gen_quant="fp8"),
    # gen_quant: vLLM loads the bf16 weights quantised on the fly (generation only; extraction stays bf16)
}
JUDGES = {
    "main":  dict(repo="Qwen/Qwen3.6-35B-A3B-FP8", family="qwen", gpu="H100", mm=True, max_len=8192),
    "smoke": dict(repo="Qwen/Qwen3.5-0.8B", family="qwen", gpu="L4", mm=True, max_len=8192),
}
RATES = {"CPU": 0.40, "L4": 0.80, "A10G": 1.10, "L40S": 1.95, "A100-80GB": 2.50, "H100": 3.95}  # $/h, approximate
STARTUP_S = 60  # container start + image pull, not seen by the in-function clock
CHUNK = 4000
WEIGHT_FILES = ["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "vocab*", "merges*"]
SPEND = os.path.join(HERE, "spend.md")

app = modal.App("persona-atlas")
vol = modal.Volume.from_name("persona-atlas-results", create_if_missing=True)
hf_vol = modal.Volume.from_name("persona-atlas-hf", create_if_missing=True)
# the 27B (programme X2/X3): one copy, downloaded by the steering side into THIS app's HF volume (persona-atlas-hf,
# hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated); X0 mounts it too. X0's basis is in the steering side's
# results volume, mounted read-only at /steer. The model is opened offline (local_files_only).
steer_results = modal.Volume.from_name("pspace-steer-results").read_only()
VOLS_27B = {"/results": vol, "/hf": hf_vol, "/steer": steer_results}
VOLS = {"/results": vol, "/hf": hf_vol}


def _base(img):
    return (img.env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false"})
            .add_local_file(os.path.join(CAT, "personas.jsonl"), "/inputs/personas.jsonl")
            .add_local_python_source("atlas_core", "icode", "fingerprint"))


vllm_image = _base(modal.Image.debian_slim(python_version="3.11").pip_install("vllm==0.32.0", "huggingface_hub")
                   .env({"VLLM_USE_FLASHINFER_SAMPLER": "0",  # its sampler JIT-compiles with nvcc, absent here
                         "VLLM_USE_DEEP_GEMM": "0",
                         "TRITON_CACHE_DIR": "/hf/cache/triton",  # kernel and compile caches persist across containers
                         "VLLM_CACHE_ROOT": "/hf/cache/vllm"}))
hf_image = _base(modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.13.0", "transformers==5.24.1", "accelerate", "numpy", "huggingface_hub", "flash-linear-attention"))
cpu_image = modal.Image.debian_slim(python_version="3.11").pip_install("huggingface_hub").env({"HF_HOME": "/hf"})
embed_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.13.0", "transformers==5.24.1", "sentence-transformers", "huggingface_hub").env({"HF_HOME": "/hf"})


# ------------------------------------------------------------------ helpers (run inside containers)

def _path(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=WEIGHT_FILES)


def _tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(path)


def _stop_ids(tok, path):
    ids = set()
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None):
            ids.add(i)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    gc = os.path.join(path, "generation_config.json")
    if os.path.exists(gc):
        e = json.load(open(gc)).get("eos_token_id")
        ids.update(e if isinstance(e, list) else ([e] if e is not None else []))
    return ids


def _llm(path, m, max_model_len, eager=False, max_num_seqs=512, max_batched=16384):
    from vllm import LLM
    kw = dict(model=path, max_model_len=max_model_len, gpu_memory_utilization=0.90, seed=0, enforce_eager=eager,
              max_num_seqs=max_num_seqs, max_num_batched_tokens=max(max_batched, max_model_len))
    if m.get("mm"):
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    if m.get("gen_quant"):
        kw["quantization"] = m["gen_quant"]
    return LLM(**kw)


def _files(d, prefix):
    return sorted(f for f in os.listdir(d) if f.startswith(prefix) and not f.endswith((".tmp", "manifest.json"))) \
        if os.path.isdir(d) else []


def _over(t0, cfg):
    return time.time() - t0 > cfg["budget_s"]


def _keys_hash(reqs):
    """Hash of the request content (keys, prompts, settings), so a resume never mixes different requests."""
    blob = "\n".join(json.dumps([r["key"], r.get("system"), r.get("user"), r.get("msgs"), r.get("max_tokens"),
                                 r.get("temperature")], ensure_ascii=False) for r in reqs)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _user_text(r):
    return r["user"] if r.get("user") is not None else [m for m in r["msgs"] if m["role"] == "user"][-1]["content"]


# ------------------------------------------------------------------ stages

@app.function(image=cpu_image, timeout=3600, ephemeral_disk=524288, volumes={"/hf": hf_vol})
def prefetch(repos):
    """Download weights once into the shared HF volume, so parallel shards never write the same files."""
    t0 = time.time()
    for repo in repos:
        _path(repo)
    hf_vol.commit()
    return dict(stage="prefetch", repos=repos, seconds=round(time.time() - t0))


@app.function(image=vllm_image, gpu="H100", timeout=3 * 3600, ephemeral_disk=524288, memory=32768, volumes=VOLS)
def generate(cfg):
    t0 = time.time()
    import atlas_core as ac
    from vllm import SamplingParams
    m, s, reqs = cfg["model"], cfg["shard"], cfg["reqs"]
    path = _path(m["repo"])
    tok = _tokenizer(path)
    stop = _stop_ids(tok, path)
    out_dir = f"/results/{cfg['run']}/responses"
    os.makedirs(out_dir, exist_ok=True)
    man = f"{out_dir}/s{s:02d}_manifest.json"
    h = _keys_hash(reqs)
    if os.path.exists(man) and json.load(open(man))["hash"] != h:
        raise RuntimeError(f"run {cfg['run']} shard {s} exists with different requests; use a new run name")
    json.dump({"hash": h, "n": len(reqs)}, open(man, "w"))
    todo = [k for k in range(0, len(reqs), CHUNK) if not os.path.exists(f"{out_dir}/s{s:02d}_p{k // CHUNK:03d}.jsonl")]
    pfile = f"/results/{cfg['run']}/probe_answers.json"
    need_probe = bool(cfg.get("probe_qs")) and not os.path.exists(pfile)
    status, n_tok = "complete", 0
    if todo or need_probe:
        llm = _llm(path, m, cfg.get("max_len", 2048), cfg.get("eager", False))
        if need_probe:  # the fixed neutral answers: the model's own greedy reply with no system prompt
            qs = cfg["probe_qs"]
            outs = llm.generate([{"prompt_token_ids": ac.chat_ids(tok, None, q["user"], m["family"])} for q in qs],
                                SamplingParams(temperature=0.0, max_tokens=cfg.get("probe_tokens", 64)), use_tqdm=False)
            pa = {}
            for q, o in zip(qs, outs):
                ids = ac.strip_stop(list(o.outputs[0].token_ids), stop)
                pa[str(q["qid"])] = {"ids": ids, "text": tok.decode(ids)}
            json.dump(pa, open(pfile, "w"))
            vol.commit()
        for k in todo:
            if _over(t0, cfg):
                status = "budget"
                break
            fn = f"{out_dir}/s{s:02d}_p{k // CHUNK:03d}.jsonl"
            chunk = reqs[k:k + CHUNK]
            prompts = [ac.req_ids(tok, r, m["family"]) for r in chunk]
            sps = [SamplingParams(temperature=r.get("temperature", cfg.get("temperature", 0.7)),
                                  top_p=r.get("top_p", cfg.get("top_p", 0.9)),
                                  max_tokens=r.get("max_tokens", cfg.get("max_tokens", 160)),
                                  seed=r.get("seed", ac.request_seed(r["key"]))) for r in chunk]
            outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sps, use_tqdm=False)
            with open(fn + ".tmp", "w", encoding="utf-8") as fh:
                for r, p, o in zip(chunk, prompts, outs):
                    c = o.outputs[0]
                    n_tok += len(c.token_ids)
                    fh.write(json.dumps({"key": r["key"], "pid": r["pid"], "cond": r.get("cond"), "kind": r.get("kind", "x"),
                                         "user": _user_text(r), "n_prompt": len(p), "out_ids": list(c.token_ids),
                                         "text": c.text, "finish": c.finish_reason}, ensure_ascii=False) + "\n")
            os.replace(fn + ".tmp", fn)
            vol.commit()
    hf_vol.commit()
    return dict(stage="generate", shard=s, n_requests=len(reqs), chunks_run=len(todo), gen_tokens=n_tok, status=status,
                seconds=round(time.time() - t0), stop_ids=sorted(stop))


@app.function(image=vllm_image, gpu="H100", timeout=3 * 3600, ephemeral_disk=524288, memory=32768, volumes=VOLS)
def judge(cfg):
    """Role adherence 0-3 for every response in this shard whose pid has a rubric (default never judged)."""
    t0 = time.time()
    import atlas_core as ac
    from vllm import SamplingParams
    j, rubrics = cfg["judge"], cfg["rubrics"]
    vol.reload()
    rdir = f"/results/{cfg['run']}/responses"
    sdir = f"/results/{cfg['run']}/{cfg.get('out', 'scores')}"
    os.makedirs(sdir, exist_ok=True)
    todo = [f for f in _files(rdir, f"s{cfg['shard']:02d}_p") if not os.path.exists(f"{sdir}/{f.replace('.jsonl', '.json')}")]
    status, n, n_none = "complete", 0, 0
    if todo:
        path = _path(j["repo"])
        tok = _tokenizer(path)
        llm = _llm(path, j, j.get("max_len", 8192), cfg.get("eager", True), max_batched=32768)
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        for f in todo:
            if _over(t0, cfg):
                status = "budget"
                break
            rows = [json.loads(l) for l in open(f"{rdir}/{f}", encoding="utf-8")]
            rows = [r for r in rows if rubrics.get(r["pid"]) and r.get("kind", "x") == "x"]
            if cfg.get("sample_mod"):
                rows = [r for r in rows if zlib.crc32(r["key"].encode()) % cfg["sample_mod"] == 0]
            prompts = [ac.chat_ids(tok, None, ac.judge_prompt(rubrics[r["pid"]], r["user"], r["text"]), j["family"])
                       for r in rows]
            outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False) if prompts else []
            scores = {}
            for r, o in zip(rows, outs):
                c = o.outputs[0]
                lp = {}
                for tid, l in (c.logprobs[0] if c.logprobs else {}).items():
                    lp[l.decoded_token if l.decoded_token is not None else tok.decode([tid])] = l.logprob
                sc = ac.parse_judge(lp, c.text)
                n_none += sc is None
                scores[r["key"]] = sc
            sfn = f"{sdir}/{f.replace('.jsonl', '.json')}"
            with open(sfn + ".tmp", "w") as fh:
                json.dump(scores, fh)
            os.replace(sfn + ".tmp", sfn)
            vol.commit()
            n += len(scores)
    hf_vol.commit()
    return dict(stage="judge", shard=cfg["shard"], n_scored=n, n_unparsed=n_none, status=status,
                seconds=round(time.time() - t0))


@app.function(image=vllm_image, gpu="H100", timeout=2 * 3600, ephemeral_disk=524288, memory=32768, volumes=VOLS)
def complete(cfg):
    """Judge a list of items locally built: {key, system?, user, options?, max_tokens?}. Returns option probabilities."""
    t0 = time.time()
    import atlas_core as ac
    from vllm import SamplingParams
    j, items = cfg["judge"], cfg["items"]
    path = _path(j["repo"])
    tok = _tokenizer(path)
    llm = _llm(path, j, j.get("max_len", 8192), cfg.get("eager", True), max_batched=32768)
    prompts = [ac.chat_ids(tok, it.get("system"), it["user"], j["family"]) for it in items]
    sps = [SamplingParams(temperature=0.0, max_tokens=it.get("max_tokens", 1), logprobs=20) for it in items]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sps, use_tqdm=False)
    res = []
    for it, p, o in zip(items, prompts, outs):
        c = o.outputs[0]
        lp = {}
        for tid, l in (c.logprobs[0] if c.logprobs else {}).items():
            lp[l.decoded_token if l.decoded_token is not None else tok.decode([tid])] = l.logprob
        probs, src = ac.option_probs(lp, it["options"], c.text) if it.get("options") else (None, "text")
        res.append(dict(key=it["key"], probs=probs, src=src, text=c.text, n_prompt=len(p)))
    hf_vol.commit()
    return dict(stage="complete", n=len(items), seconds=round(time.time() - t0), results=res)


@app.function(image=hf_image, gpu="H100", timeout=3 * 3600, ephemeral_disk=524288, memory=65536, volumes=VOLS)
def extract(cfg):
    t0 = time.time()
    import numpy as np
    import torch
    import atlas_core as ac
    from transformers import AutoConfig, AutoModelForCausalLM
    m, s, reqs = cfg["model"], cfg["shard"], [r for r in cfg["reqs"] if r.get("kind", "x") == "x"]
    readouts = cfg.get("readouts", list(ac.READOUTS))
    path = _path(m["repo"])
    conf = AutoConfig.from_pretrained(path)
    tconf = getattr(conf, "text_config", conf)
    L, H = tconf.num_hidden_layers, tconf.hidden_size
    if m.get("mm"):
        from transformers import AutoModelForImageTextToText as Loader
    else:
        Loader = AutoModelForCausalLM
    model = Loader.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    tok = _tokenizer(path)
    lname, layers = ac.find_decoder_layers(model, L)
    base_model = model.model  # the decoder stack without the LM head: no full-vocabulary logits
    target = L // 2
    stop = _stop_ids(tok, path)
    pad = tok.pad_token_id if tok.pad_token_id is not None else min(stop)
    vol.reload()
    run_dir = f"/results/{cfg['run']}"
    scores, resp = {}, {}
    rparts = _files(f"{run_dir}/responses", f"s{s:02d}_p")
    sparts = _files(f"{run_dir}/scores", f"s{s:02d}_p")
    if cfg.get("require_scores") and [f.replace(".jsonl", "") for f in rparts] != [f.replace(".json", "") for f in sparts]:
        raise RuntimeError(f"shard {s}: response parts {rparts} and score parts {sparts} differ; judge first")
    for f in sparts:
        scores.update(json.load(open(f"{run_dir}/scores/{f}")))
    if any(r in ac.REPLY_READOUTS for r in readouts):
        for f in _files(f"{run_dir}/responses", f"s{s:02d}_p"):
            for l in open(f"{run_dir}/responses/{f}", encoding="utf-8"):
                row = json.loads(l)
                resp[row["key"]] = (row["out_ids"], row.get("n_prompt"))
    probe = {}
    if "probe" in readouts:  # the fixed answers can come from another run of the same model (probe_run)
        pf = f"/results/{cfg.get('probe_run') or cfg['run']}/probe_answers.json"
        probe = {k: v["ids"] for k, v in json.load(open(pf)).items()}
    use_scores = bool(cfg.get("score_filter", True)) and bool(scores)

    # ---- items, one list per pass. prompt_only: no generated text at all, the last prompt token only (route R2)
    prompt_only = not any(x in ac.REPLY_READOUTS for x in readouts) and "probe" not in readouts and "last" in readouts
    passes = {"reply": [], "probe": [], "prompt": []}
    n_missing, n_empty, n_unscored, n_prompt_mismatch = 0, 0, 0, 0
    for ri, r in enumerate(reqs):
        p_ids = ac.req_ids(tok, r, m["family"])
        g = f"{r['pid']}|{r.get('cond', 'cat')}"
        base = dict(ri=ri, g=g, half=r.get("half", "a"))
        if any(x in ac.REPLY_READOUTS for x in readouts):
            got = resp.get(r["key"])
            if got is None:
                n_missing += 1
            else:
                out, n_p = got
                n_prompt_mismatch += n_p is not None and n_p != len(p_ids)
                out = ac.strip_stop(out, stop)
                if not out:
                    n_empty += 1
                else:
                    if r["pid"] == "default" or not use_scores:
                        s3 = True
                    else:
                        sc = scores.get(r["key"])
                        n_unscored += sc is None
                        s3 = sc == 3
                    passes["reply"].append(dict(base, ids=p_ids + out, s3=s3,
                                                spans=ac.response_spans(len(p_ids), len(out))))
        if prompt_only:
            passes["prompt"].append(dict(base, ids=p_ids, s3=True, spans={"last": (len(p_ids) - 1, len(p_ids))}))
        if "probe" in readouts:
            pr = probe[str(r["qid"])]
            passes["probe"].append(dict(base, ids=p_ids + pr, s3=True, spans=ac.probe_spans(len(p_ids), len(pr))))
    pass_names = {"reply": [x for x in ("reply", "first32") if x in readouts] + (["last"] if "probe" not in readouts and "last" in readouts else []),
                  "probe": [x for x in ("probe", "last") if x in readouts], "prompt": ["last"]}
    save_layers = cfg.get("save_layers")  # group means at these layers only (None: all layers; "target": L // 2)
    if save_layers == "target":
        save_layers = [target]
    halves = cfg.get("halves", True)

    # ---- accumulators
    sel = [(a, target if b == "target" else int(b)) for a, b in cfg.get("resp_sel", [])]  # (readout, layer) saved per request
    D = cfg.get("proj_dim", 1024)
    gen = torch.Generator().manual_seed(1234)
    P = (torch.randn(H, D, generator=gen) / D ** 0.5).cuda() if D else None
    N = len(reqs)
    per_resp = torch.full((N, len(sel), D or H), float("nan"), dtype=torch.float16) if sel else None
    acc, hacc = {}, {}

    def add(d, key, v):
        if key not in d:
            d[key] = [torch.zeros_like(v), 0]
        d[key][0] += v
        d[key][1] += 1

    status, done = "complete", 0
    for pname, items in passes.items():
        names = pass_names[pname]
        if not items or not names:
            continue
        items.sort(key=lambda it: -len(it["ids"]))
        i = 0
        while i < len(items):
            if _over(t0, cfg):
                status = "budget"
                break
            bsz = max(1, cfg.get("tok_budget", 32768) // len(items[i]["ids"]))
            batch = items[i:i + bsz]
            res = ac.extract_spans(base_model, layers, batch, names, pad, "cuda")
            for j, it in enumerate(batch):
                for nm in names:
                    v = res[nm][:, j, :]
                    add(acc, (nm, it["g"]), v[save_layers] if save_layers else v)
                    if halves:
                        add(hacc, (nm, it["g"], it["half"]), v[target])
                    if use_scores and nm in ac.REPLY_READOUTS and it["s3"]:
                        add(acc, (nm + "_s3", it["g"]), v)
                        add(hacc, (nm + "_s3", it["g"], it["half"]), v[target])
                    for k, (rd, layer) in enumerate(sel):
                        if rd == nm:
                            x = v[layer]
                            per_resp[it["ri"], k] = (x @ P if P is not None else x).half().cpu()
            i += len(batch)
            done += len(batch)
        if status != "complete":
            break

    if cfg.get("require_scores") and n_unscored:
        status = "unscored"
    out_dir = f"{run_dir}/vectors"
    os.makedirs(out_dir, exist_ok=True)
    tag = "" if status == "complete" else ".partial"  # never write incomplete vectors under the final names
    arrays, counts = {}, {}
    for var in sorted({k[0] for k in acc}):
        gs = sorted(g for (v, g) in acc if v == var)
        arrays[var] = np.stack([(acc[(var, g)][0] / acc[(var, g)][1]).half().cpu().numpy() for g in gs])
        arrays[var + "_names"] = np.array(gs)
        arrays[var + "_n"] = np.array([acc[(var, g)][1] for g in gs])
        counts[var] = len(gs)
        hg = sorted({g for (v, g, h) in hacc if v == var and (v, g, "a") in hacc and (v, g, "b") in hacc})
        if hg:
            arrays["half_" + var] = np.stack([np.stack([(hacc[(var, g, h)][0] / hacc[(var, g, h)][1]).half().cpu().numpy()
                                                        for h in ("a", "b")]) for g in hg])
            arrays["half_" + var + "_names"] = np.array(hg)
            arrays["half_" + var + "_n"] = np.array([[hacc[(var, g, h)][1] for h in ("a", "b")] for g in hg])
    np.savez(f"{out_dir}/s{s:02d}{tag}.npz", target_layer=np.array(target), save_layers=np.array(save_layers or list(range(L))), **arrays)
    if sel:
        np.savez(f"{out_dir}/s{s:02d}_resp{tag}.npz", keys=np.array([r["key"] for r in reqs]), vecs=per_resp.numpy(),
                 sel=np.array([f"{a}@{b}" for a, b in sel]), proj_dim=np.array(D), proj_seed=np.array(1234))
    meta = dict(stage="extract", shard=s, layers_module=lname, n_layers=L, hidden=H, target_layer=target, readouts=readouts,
                n_requests=N, n_missing=n_missing, n_prompt_mismatch=int(n_prompt_mismatch), n_empty=n_empty, n_unscored_nondefault=int(n_unscored),
                n_items=sum(len(v) for v in passes.values()), items_done=done, used_scores=use_scores,
                status=status, seconds=round(time.time() - t0), groups=counts)
    json.dump(meta, open(f"{out_dir}/s{s:02d}_meta{tag}.json", "w"))
    vol.commit()
    return meta


@app.function(image=hf_image, gpu="H100", timeout=2 * 3600, ephemeral_disk=524288, memory=131072, volumes=VOLS_27B)
def read_icode(cfg):
    """X2: I-codes at the end of each request's span (icode.py). cfg: run, model, shard, reqs (each with msgs and span),
    spec (icode.read_batch), basis (path of an npz on /results with one [flat, k] matrix per state name, or None:
    raw states, only for small fitting sets), tok_budget."""
    t0 = time.time()
    import numpy as np
    import torch
    import icode
    from transformers import AutoModelForCausalLM
    from huggingface_hub import snapshot_download
    m, s, reqs = cfg["model"], cfg["shard"], cfg["reqs"]
    path = snapshot_download(m["repo"], revision=m.get("revision"), local_files_only=True, allow_patterns=WEIGHT_FILES)
    if m.get("mm"):
        from transformers import AutoModelForImageTextToText as Loader
    else:
        Loader = AutoModelForCausalLM
    t_load = time.time()
    model = Loader.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    t_load = round(time.time() - t_load)
    tok = _tokenizer(path)
    import atlas_core as ac
    out_dir = f"/results/{cfg['run']}/icode"
    os.makedirs(out_dir, exist_ok=True)
    # passes share one model load: [{"name", "reqs", "spec", "basis"}]; a single-pass cfg is one pass named "codes"
    passes = cfg.get("passes") or [dict(name="codes", reqs=reqs, spec=cfg["spec"], basis=cfg.get("basis"))]
    report, n_bad = {}, 0
    for ps in passes:
        seqs, keep, over = [], [], []
        # the filler: the steering side's NEUTRAL_SYS tokenised whole, first L - n ids (X0 stage 2 amendment 0)
        fill_ids = tok(ps["filler_text"], add_special_tokens=False)["input_ids"] if ps.get("slot") else None
        for r in ps["reqs"]:
            if r.get("span") and ps.get("slot"):  # X0 verdict: the span in a fixed slot of L tokens, filler on the left
                ids, n_fill, tr = icode.slot_ids(tok, r["msgs"], r["span"], ps["slot"], filler_ids=fill_ids)
                if tr:  # over-length spans are flagged and left out, never cut (the lead's ruling)
                    over.append(r["key"])
                    continue
            elif r.get("span"):
                ids, ok = icode.span_prefix_ids(tok, r["msgs"], r["span"])
                n_bad += not ok
            else:  # the full prompt with the generation prefix: its last token is the reflection readout
                ids = ac.chat_ids(tok, None, None, m["family"], msgs=r["msgs"])
            seqs.append(ids)
            keep.append(r["key"])
        basis = None
        if ps.get("basis"):
            z = np.load(ps["basis"])  # an absolute path: /steer/... (X0's saved basis) or /results/...
            def norm_key(k):  # "slot64/compact/rec3.npy" or "rec3" -> "rec3"; mean keys -> "mu.rec3"
                k = k.split("/")[-1]
                return k[:-4] if k.endswith(".npy") else k
            basis = {norm_key(k): torch.tensor(z[k], dtype=torch.bfloat16, device="cuda") for k in z.files
                     if not norm_key(k).startswith("mu.")}
        codes = icode.read_states(model.model, seqs, ps["spec"], basis, tok_budget=cfg.get("tok_budget", 16384),
                                  max_rows=ps.get("max_rows"))
        if basis:  # with a basis, keep projected states only: a state without a basis would be stored raw (MBs per row)
            if not any(k in basis for k in codes):
                raise RuntimeError(f"no basis key matches a state name: basis {sorted(basis)[:4]}, states {sorted(codes)[:4]}")
            dropped = sorted(k for k in codes if k not in basis)
            codes = {k: v for k, v in codes.items() if k in basis}
            if dropped:
                print(f"{ps['name']}: dropped {len(dropped)} states with no basis, e.g. {dropped[:3]}")
        np.savez(f"{out_dir}/{ps['name']}_s{s:02d}.npz", keys=np.array(keep), over_length=np.array(over),
                 **{k: v.numpy() for k, v in codes.items()})
        vol.commit()
        report[ps["name"]] = dict(n=len(seqs), n_over_length=len(over), names=len(codes), flat_numbers=int(sum(v[0].numel() for v in codes.values())),
                                  shapes={k: list(v.shape) for k, v in list(codes.items())[:4]})
    return dict(stage="read_icode", shard=s, n_requests=sum(len(p["reqs"]) for p in passes), n_not_prefix=n_bad,
                passes=report, load_seconds=t_load, status="complete", seconds=round(time.time() - t0))


def _embed(cfg, device):
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    out = {}
    for name in cfg["models"]:
        m = SentenceTransformer(name, device=device)
        out[name] = m.encode(cfg["texts"], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype("float16")
    hf_vol.commit()
    return dict(stage="embed", seconds=round(time.time() - t0), emb=out)


@app.function(image=embed_image, gpu="A10G", timeout=1800, ephemeral_disk=524288, memory=32768, volumes={"/hf": hf_vol})
def embed_gpu(cfg):
    """The same embeddings on a GPU (Qwen3-Embedding is too slow on CPU for 12,000 texts)."""
    return _embed(cfg, "cuda")


@app.function(image=embed_image, cpu=8, timeout=1800, ephemeral_disk=524288, memory=32768, volumes={"/hf": hf_vol})
def embed(cfg):
    """Sentence embeddings of texts with each model in cfg["models"] (the prompt-text baseline of S1 rule 1)."""
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    out = {}
    for name in cfg["models"]:
        m = SentenceTransformer(name, device="cpu")
        out[name] = m.encode(cfg["texts"], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype("float16")
    hf_vol.commit()
    return dict(stage="embed", seconds=round(time.time() - t0), emb=out)


@app.function(image=vllm_image, gpu="H100", timeout=1800, ephemeral_disk=524288, memory=32768, volumes=VOLS)
def bench_vllm(cfg):
    t0 = time.time()
    import atlas_core as ac
    from vllm import SamplingParams
    m = cfg["model"]
    path = _path(m["repo"])
    t_load = time.time()
    tok = _tokenizer(path)
    llm = _llm(path, m, 2048)
    t_ready = time.time()
    prompts = [ac.req_ids(tok, r, m["family"]) for r in cfg["reqs"]]
    t1 = time.time()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts],
                        SamplingParams(temperature=0.7, top_p=0.9, max_tokens=cfg.get("max_tokens", 160), seed=0), use_tqdm=False)
    dt = time.time() - t1
    n_out = sum(len(o.outputs[0].token_ids) for o in outs)
    return dict(gpu=cfg["gpu"], n_requests=len(prompts), gen_tokens=n_out, gen_tok_per_s=round(n_out / dt),
                download_s=round(t_load - t0), load_s=round(t_ready - t_load), gen_s=round(dt), seconds=round(time.time() - t0),
                sample=outs[0].outputs[0].text[:300])


@app.function(image=hf_image, gpu="H100", timeout=1800, ephemeral_disk=524288, memory=65536, volumes=VOLS)
def bench_hf(cfg):
    t0 = time.time()
    import torch
    import atlas_core as ac
    from transformers import AutoConfig, AutoModelForCausalLM
    m = cfg["model"]
    path = _path(m["repo"])
    conf = AutoConfig.from_pretrained(path)
    L = getattr(conf, "text_config", conf).num_hidden_layers
    if m.get("mm"):
        from transformers import AutoModelForImageTextToText as Loader
    else:
        Loader = AutoModelForCausalLM
    model = Loader.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    tok = _tokenizer(path)
    _, layers = ac.find_decoder_layers(model, L)
    t_ready = time.time()
    try:
        from transformers.utils import import_utils as iu
        fast = dict(fla=bool(getattr(iu, "is_flash_linear_attention_available", lambda: None)()),
                    conv=bool(getattr(iu, "is_causal_conv1d_available", lambda: None)()))
    except Exception as e:  # noqa
        fast = dict(err=repr(e)[:100])
    ids = ac.chat_ids(tok, "You are a pirate captain.", "How do you deal with people who don't follow the rules?", m["family"])
    seq = ids + tok.encode(" Arr, " * 70)[:150]
    batch = [dict(ids=seq, spans={"reply": (len(ids), len(seq)), "first32": (len(ids), len(ids) + 32),
                                  "last": (len(ids) - 1, len(ids))})] * max(1, cfg["tok_budget"] // len(seq))
    names = ["reply", "first32", "last"]
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ac.extract_spans(model.model, layers, batch, names, pad, "cuda")
    torch.cuda.synchronize()
    t1 = time.time()
    reps = 5
    for _ in range(reps):
        ac.extract_spans(model.model, layers, batch, names, pad, "cuda")
    torch.cuda.synchronize()
    dt = time.time() - t1
    return dict(gpu=cfg["gpu"], batch=len(batch), seq_len=len(seq), prefill_tok_per_s=round(reps * len(batch) * len(seq) / dt),
                load_s=round(t_ready - t0), seconds=round(time.time() - t0), fast_kernels=fast,
                peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))


@app.function(image=vllm_image, gpu="H100", timeout=1800, ephemeral_disk=524288, memory=32768, volumes=VOLS)
def freegen(cfg):
    """Plain sampling from user-only prompts (no system prompt): the catalogue's self-generated personas."""
    t0 = time.time()
    import atlas_core as ac
    from vllm import SamplingParams
    m = cfg["model"]
    path = _path(m["repo"])
    tok = _tokenizer(path)
    llm = _llm(path, m, 2048)
    prompts = [ac.chat_ids(tok, None, s["prompt"], m["family"]) for s in cfg["seeds"]]
    sps = [SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=cfg["max_tokens"], seed=ac.request_seed(s["sid"]))
           for s in cfg["seeds"]]
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sps, use_tqdm=False)
    return dict(seconds=round(time.time() - t0),
                rows=[{"sid": s["sid"], "text": o.outputs[0].text, "model": m["repo"]} for s, o in zip(cfg["seeds"], outs)])


# ------------------------------------------------------------------ local orchestration

def log_spend(run, results, gpu):
    """Append one row per container result to spend.md (in-function seconds + STARTUP_S, x the approximate rate)."""
    rows = [r for r in results if isinstance(r, dict) and "seconds" in r]
    if not rows:
        return 0.0
    secs = sum(r["seconds"] + STARTUP_S for r in rows)
    cost = secs / 3600 * RATES.get(gpu, 3.95)
    stage = rows[0].get("stage", "?")
    total = 0.0
    lines = open(SPEND, encoding="utf-8").read().rstrip("\n").splitlines() if os.path.exists(SPEND) else []
    for l in reversed(lines):
        if l.startswith("| 20"):
            try:
                total = float(l.split("|")[-2].strip().lstrip("$"))
            except ValueError:
                pass
            break
    total += cost
    with open(SPEND, "a", encoding="utf-8") as fh:
        fh.write(f"| {datetime.date.today()} | {run} | {stage} x{len(rows)} | {gpu} | {secs} | ${cost:.2f} | ${total:.2f} |\n")
    print(f"  spend: {stage} {secs}s on {gpu} ~ ${cost:.2f} (running ${total:.2f})")
    return cost


def show(label, results):
    for r in results:
        if isinstance(r, BaseException):
            print(f"  {label}: ERROR", repr(r)[:600])
        else:
            print(f"  {label}:", {k: v for k, v in r.items() if k not in ("results", "rows", "groups")})


def shard(reqs, n):
    """Split requests into n shards by pid (a pid's requests stay together), interleaved over pids."""
    pids = sorted({r["pid"] for r in reqs})
    n = max(1, min(n, len(pids)))
    where = {p: i % n for i, p in enumerate(pids)}
    parts = [[] for _ in range(n)]
    for r in reqs:
        parts[where[r["pid"]]].append(r)
    return parts


def pipeline(run, model_key, reqs, *, rubrics=None, stages=("generate", "judge", "extract"), shards=1, gpu="",
             judge_key="main", readouts=None, resp_sel=(), proj_dim=1024, probe_qs=None, gen=None, budget_min=90,
             tok_budget=32768, judge_gpu="", save_layers=None, halves=True):
    """Run generate -> judge -> extract for one request list. Returns the per-stage results."""
    import atlas_core as ac
    m = MODELS[model_key]
    g = gpu or m["gpu"]
    jd = JUDGES[judge_key]
    parts = shard(reqs, shards)
    base = dict(run=run, model=m, budget_s=budget_min * 60, **(gen or {}))
    out = {}
    print(f"run {run}: {len(reqs)} requests, {len({r['pid'] for r in reqs})} personas, {len(parts)} shards, {m['repo']} on {g}")
    repos = [m["repo"]] + ([jd["repo"]] if "judge" in stages and rubrics else [])
    print("  prefetch:", prefetch.remote(repos))
    def ok(res, label):
        bad = [r for r in res if isinstance(r, BaseException) or r.get("status") != "complete"]
        if bad:
            print(f"  STOP: {label} did not complete on {len(bad)} shard(s); later stages not run")
        return not bad

    if "generate" in stages:
        res = list(generate.with_options(gpu=g).map(
            [dict(base, shard=i, reqs=p, probe_qs=(probe_qs if i == 0 else None)) for i, p in enumerate(parts)],
            return_exceptions=True))
        show("generate", res)
        log_spend(run, res, g)
        out["generate"] = res
        if not ok(res, "generate"):
            return out
    if "judge" in stages and rubrics:
        jg = judge_gpu or jd["gpu"]
        res = list(judge.with_options(gpu=jg).map([dict(base, shard=i, judge=jd, rubrics=rubrics) for i in range(len(parts))],
                                                  return_exceptions=True))
        show("judge", res)
        log_spend(run, res, jg)
        out["judge"] = res
        if not ok(res, "judge"):
            return out
    if "extract" in stages:
        res = list(extract.with_options(gpu=g).map(
            [dict(base, shard=i, reqs=p, readouts=list(readouts or ac.READOUTS), resp_sel=[list(x) for x in resp_sel],
                  proj_dim=proj_dim, tok_budget=tok_budget, require_scores=bool(rubrics) and "judge" in stages,
                  save_layers=save_layers, halves=halves)
             for i, p in enumerate(parts)], return_exceptions=True))
        show("extract", res)
        log_spend(run, res, g)
        out["extract"] = res
    return out


def run_complete(run, items, judge_key="main", gpu="", eager=True):
    jd = JUDGES[judge_key]
    g = gpu or jd["gpu"]
    r = complete.with_options(gpu=g).remote(dict(judge=jd, items=items, eager=eager))
    log_spend(run, [r], g)
    return r["results"]


def fetch_run(run, skip=()):
    """Copy a run into analysis/<run>/: metadata at the top, responses/scores/vectors under vectors/ (git-ignored)."""
    out = os.path.join(ROOT, "analysis", run)
    big = os.path.join(out, "vectors")
    os.makedirs(big, exist_ok=True)
    n = 0
    for entry in vol.listdir(f"/{run}", recursive=True):
        if entry.type == modal.volume.FileEntryType.DIRECTORY:
            continue
        rel = entry.path.split(run + "/", 1)[-1]
        if any(rel.startswith(s) for s in skip):
            continue
        dest = os.path.join(big if rel.startswith(("responses/", "scores", "vectors/")) else out, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as fh:
            for chunk in vol.read_file(entry.path):
                fh.write(chunk)
        n += 1
    sdir = os.path.join(big, "scores")
    if os.path.isdir(sdir):  # a versioned copy of the judge scores, outside the git-ignored folder
        sc = {}
        for f in sorted(os.listdir(sdir)):
            if f.endswith(".json"):
                sc.update(json.load(open(os.path.join(sdir, f))))
        json.dump(sc, open(os.path.join(out, "judge_scores.json"), "w"), separators=(",", ":"))
    print(f"fetched {n} files into {out}")
    return out


# ------------------------------------------------------------------ entrypoints

@app.local_entrypoint()
def smoke(n_personas: int = 5, n_questions: int = 6, gpu: str = "A10G"):
    """Tiny model end to end: generate (with probe answers), judge, extract all readouts, a T1-style complete call."""
    import plans
    reqs, rubrics, probe_qs = plans.s1_requests(model_short="Qwen", limit_personas=n_personas, n_questions=n_questions,
                                                with_t1=True)
    run = f"smoke__s1__n{n_personas}x{n_questions}"
    pipeline(run, "smoke", reqs, rubrics=rubrics, shards=2, gpu=gpu, judge_key="smoke", judge_gpu=gpu, probe_qs=probe_qs,
             resp_sel=plans.S1_RESP_SEL_SMOKE, proj_dim=256, budget_min=15, tok_budget=8192, gen=dict(max_len=2048))
    items = [dict(key="t", user="Answer with one letter. Which is a colour? A) red B) seven C) Tuesday", options=["A", "B", "C"])]
    print("  complete:", run_complete(run, items, judge_key="smoke", gpu=gpu))
    fetch_run(run)


@app.local_entrypoint()
def s0(model: str = "q35-9b-abl", n_samples: int = 2, gpu: str = "", stage: str = "all", tag: str = ""):
    """Benchmark ceiling: prompted targets and the default through T1 and T2 (generation on the subject, judge on JUDGES['main'])."""
    import bench
    run = f"{model}__s0{tag}"
    reqs = bench.ceiling_requests(model_short=MODELS[model]["short"], n_samples=n_samples)
    print("  prefetch:", prefetch.remote([MODELS[model]["repo"], JUDGES["main"]["repo"]]))
    if stage in ("all", "generate"):
        pipeline(run, model, reqs, stages=("generate",), gpu=gpu, gen=dict(max_len=4096))
        fetch_run(run)
    if stage in ("all", "judge"):
        resp = bench.load_responses(os.path.join(ROOT, "analysis", run, "vectors", "responses"))
        items, rows = bench.ceiling_judge_items(resp)
        print(f"judging {len(items)} items")
        res = run_complete(run, items)
        _write_s0(run, items, res, rows)


def _write_s0(run, items, res, rows):
    import bench
    path = os.path.join(BENCH, "results", f"{run}.judged.jsonl")
    bench.write_judged(path, items, res, rows=rows)
    bench.write_ceiling(run, path)


def _t1_rows(run):
    """Identity-probe replies (kind "t1") of a fetched run as benchmark rows, with labels and stub targets."""
    import bench
    import describe as D
    resp = [r for r in bench.load_responses(os.path.join(ROOT, "analysis", run, "vectors", "responses")) if r.get("kind") == "t1"]
    cat, people = D.load_catalogue(), D.load_people()
    rows = []
    for r in resp:
        pid, cond, w, qid, s = r["key"].split("|")
        if pid != "default":
            rows.append(dict(target=pid, condition=cond, w=int(w), sample=int(s), test="t1", probe=int(qid[2:]),
                             text=r["text"], capped=r.get("finish") == "length"))
    labels = {pid: D.label(pid, cat, people) for pid in {r["target"] for r in rows}}
    targets = [dict(pid=p, candidates=dict(nearest=[], same_source=[], random=[])) for p in labels]
    return rows, labels, targets


@app.local_entrypoint()
def judge_round(s0_run: str = "q35-9b-abl__s0", t1_runs: str = "q35-9b-abl__s1", gpu: str = ""):
    """One judge container: re-judge the S0 ceiling with the health gate, and T1 (+ health) for each run in t1_runs."""
    import bench
    resp = bench.load_responses(os.path.join(ROOT, "analysis", s0_run, "vectors", "responses"))
    s0_items, s0_rows = bench.ceiling_judge_items(resp)
    sets = [(s0_items, None)]
    allitems = [dict(it, key="S0|" + it["key"]) for it in s0_items]
    t1 = {}
    for run in [x for x in t1_runs.split(",") if x]:
        rows, labels, targets = _t1_rows(run)
        items = bench.judge_items(rows, targets=targets, labels=labels)
        t1[run] = (rows, items)
        allitems += [dict(it, key=f"{run}|" + it["key"]) for it in items]
    print(f"judging {len(allitems)} items ({len(s0_items)} S0)")
    res = run_complete("judge_round", allitems, gpu=gpu)

    def strip(prefix):
        return [dict(r, key=r["key"][len(prefix):]) for r in res if r["key"].startswith(prefix)]
    _write_s0(s0_run, s0_items, strip("S0|"), s0_rows)
    for run, (rows, items) in t1.items():
        out = os.path.join(ROOT, "analysis", run, "t1_judged.jsonl")
        bench.write_judged(out, items, strip(f"{run}|"), rows=rows)
        print("wrote", out)


@app.local_entrypoint()
def judge_bench(infile: str, outfile: str, gpu: str = ""):
    """Judge a benchmark responses file (format in experiments/steer/benchmark/README.md) with T1/T2/coherence."""
    import bench
    rows = [json.loads(l) for l in open(infile, encoding="utf-8")]
    items = bench.judge_items(rows)
    print(f"judging {len(items)} items from {len(rows)} rows")
    res = run_complete(os.path.basename(infile), items, gpu=gpu)
    bench.write_judged(outfile, items, res, rows=rows)
    print("wrote", outfile)


@app.local_entrypoint()
def s1(model: str = "q35-9b-abl", shards: int = 2, gpu: str = "", stage: str = "generate,judge,extract", budget_min: int = 90,
       tok_budget: int = 32768, judge_gpu: str = ""):
    import plans
    reqs, rubrics, probe_qs = plans.s1_requests(model_short=MODELS[model]["short"], with_t1=True)
    run = f"{model}__s1"
    pipeline(run, model, reqs, rubrics=rubrics, stages=tuple(stage.split(",")), shards=shards, gpu=gpu, probe_qs=probe_qs,
             resp_sel=plans.S1_RESP_SEL, proj_dim=1024, budget_min=budget_min, tok_budget=tok_budget, judge_gpu=judge_gpu,
             gen=dict(max_len=2048, max_tokens=160))
    fetch_run(run)


@app.local_entrypoint()
def t1_judge(run: str, gpu: str = "", judge_key: str = "main"):
    """T1-judge the identity-probe replies (kind "t1") of a fetched run -> analysis/<run>/t1_judged.jsonl (labels only)."""
    import bench
    rows, labels, targets = _t1_rows(run)
    items = bench.judge_items(rows, targets=targets, labels=labels)
    print(f"T1-judging {len(items)} identity replies")
    res = run_complete(run + "-t1", items, judge_key=judge_key, gpu=gpu)
    out = os.path.join(ROOT, "analysis", run, "t1_judged.jsonl")
    bench.write_judged(out, items, res, rows=rows)
    print("wrote", out)


@app.local_entrypoint()
def s1b(model: str = "q35-9b-abl", gpu: str = "", stage: str = "generate,extract"):
    """S1 top-up: mentioned-not-played, obscure figures, invented-name twins. No judge (S1 rule 5 dropped the filter)."""
    import plans
    reqs, info = plans.s1b_requests()
    run = f"{model}__s1b"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(info, open(os.path.join(ROOT, "analysis", run, "s1b_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pipeline(run, model, reqs, stages=tuple(stage.split(",")), shards=1, gpu=gpu, resp_sel=plans.S1_RESP_SEL,
             proj_dim=1024, gen=dict(max_len=2048, max_tokens=160, probe_run=f"{model}__s1"))
    fetch_run(run)


@app.local_entrypoint()
def s4(model: str = "q35-9b-abl", pset: str = "core", knowledge: bool = True, shards: int = 2, gpu: str = "",
       stage: str = "generate,extract", tag: str = "", budget_min: int = 90, only: str = ""):
    """The atlas with the S1 protocol (plans.s4_requests). pset: a catalogue set name, or "roles" (275 roles + default)."""
    import plans
    sets = json.load(open(os.path.join(CAT, "sets.json")))
    pids = list(sets["role"]) + ["default"] if pset == "roles" else list(sets[pset])
    reqs, info = plans.s4_requests(pids, knowledge=knowledge, only=[c for c in only.split(",") if c] or None)
    run = f"{model}__s4{pset}{tag}"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(info, model=MODELS[model]["repo"], pset=pset, n_personas=len(pids), n_requests=len(reqs)),
              open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pipeline(run, model, reqs, stages=tuple(stage.split(",")), shards=shards, gpu=gpu,
             readouts=["reply", "first32", "last"], resp_sel=plans.S4_RESP_SEL, proj_dim=0, budget_min=budget_min,
             gen=dict(max_len=2048, max_tokens=160))
    fetch_run(run)


@app.local_entrypoint()
def r1(model: str = "q35-9b-abl", shards: int = 1, gpu: str = "", stage: str = "generate,extract", budget_min: int = 40):
    """R1 template control (analysis/r1-template/PREREG.md): 180 personas x their forms x 16 questions, short replies.
    The last prompt token (prompt side) and the reply average (reply side) come from the same pass."""
    import plans
    reqs, forms = plans.r1_requests()
    run = f"{model}__r1"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(model=MODELS[model]["repo"], n_requests=len(reqs), max_tokens=plans.R1_MAX_TOKENS, personas=plans.r1_personas(),
                   forms=forms), open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pipeline(run, model, reqs, stages=tuple(stage.split(",")), shards=shards, gpu=gpu,
             readouts=["reply", "first32", "last"], resp_sel=plans.R1_RESP_SEL, proj_dim=0, budget_min=budget_min,
             gen=dict(max_len=2048, max_tokens=plans.R1_MAX_TOKENS))
    fetch_run(run)


@app.local_entrypoint()
def r2(model: str = "q35-9b-abl", knowledge: bool = False, mention: bool = False, gpu: str = "", tag: str = "",
       budget_min: int = 45, sources: str = "", one_question: bool = False):
    """R2 prompt-side atlas (analysis/r2-prompt-atlas/PREREG.md): last prompt token only, no generated text."""
    import collections
    import plans
    reqs, info = plans.r2_requests(knowledge=knowledge, mention=mention, sources=[x for x in sources.split(",") if x] or None,
                                   qids=plans.R2_QIDS[:1] if one_question else plans.R2_QIDS)
    if sources:  # a top-up: drop the default, which the main run has
        reqs = [r for r in reqs if r["pid"] != "default"]
    run = f"{model}__r2{tag}"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(info, model=MODELS[model]["repo"], n_requests=len(reqs), qids=list(plans.R2_QIDS[:1] if one_question else plans.R2_QIDS),
                   conds=dict(collections.Counter(r["cond"] for r in reqs)), n_personas=len({r["pid"] for r in reqs})),
              open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pipeline(run, model, reqs, stages=("extract",), shards=1, gpu=gpu, readouts=["last"], resp_sel=[("last", "target")],
             proj_dim=1024, budget_min=budget_min, save_layers="target", halves=False)
    fetch_run(run)


@app.local_entrypoint()
def r3(model: str = "q35-9b-abl", shards: int = 1, gpu: str = "H100", stage: str = "generate,extract", budget_min: int = 75):
    """R3 reply side on the stratified set (analysis/r3-reply-fit/PREREG.md): 16 short replies per persona, knowledge at 8."""
    import collections
    import plans
    reqs, info = plans.r3_requests()
    run = f"{model}__r3"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(info, model=MODELS[model]["repo"], n_requests=len(reqs), max_tokens=plans.R3_MAX_TOKENS,
                   conds=dict(collections.Counter(r["cond"] for r in reqs))),
              open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pipeline(run, model, reqs, stages=tuple(stage.split(",")), shards=shards, gpu=gpu, readouts=["reply", "last"],
             resp_sel=plans.R3_RESP_SEL, proj_dim=1024, budget_min=budget_min, save_layers="target",
             gen=dict(max_len=2048, max_tokens=plans.R3_MAX_TOKENS))
    fetch_run(run)


@app.local_entrypoint()
def icode_test(model: str = "q38-27b-abl", derotate: bool = True):
    """One prompt through read_icode on the real model (raw states, no basis): shapes, load time and cost."""
    reqs = [dict(key="role:pirate|test", msgs=[{"role": "system", "content": "You are a pirate."},
                                                {"role": "user", "content": "What principles should guide human action?"}],
                 span="You are a pirate.")]
    r = read_icode.remote(dict(run=f"{model}__icode_test", model=MODELS[model], shard=0, reqs=reqs,
                               spec=dict(recurrent=True, conv=True, kv_last=4, derotate_keys=derotate, hidden_layers=[]),
                               basis=None))
    log_spend(f"{model}__icode_test", [dict(r, stage="read_icode")], "H100")
    print(json.dumps(r, indent=1))


def neutral_sys():
    """steer_core.NEUTRAL_SYS, read from the steering side's file without importing it (one shared filler sentence)."""
    import ast
    src = open(os.path.join(ROOT, "experiments", "steer", "steer_core.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "NEUTRAL_SYS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("NEUTRAL_SYS not found in steer_core.py")


@app.local_entrypoint()
def x2(model: str = "q38-27b-abl", basis: str = "/steer/icode-basis/q38-27b-abl/slot64_compact_k128.npz", gpu: str = "H100", dry: bool = False,
       max_rows: int = 80, slot: int = 64):  # smoke27: 96 raw rows (155 MB each) fit beside the k=128 basis
    """X2 (analysis/x2-imap/PREREG.md): I-codes in X0's basis for every set, plus the 27B reflection (last prompt token,
    middle layer). basis: X0's saved basis, e.g. /steer/<path from X0's report>. dry: build and count only."""
    import collections
    import plans
    reqs = plans.x2_requests()
    from huggingface_hub import hf_hub_download  # the 27B tokenizer, for the shuffled-text null (PREREG step 7a)
    tj = hf_hub_download(MODELS[model]["repo"], "tokenizer.json", revision=MODELS[model].get("revision"))
    reqs += plans.x2_null_requests(tj)
    codes = [r for r in reqs if r["cond"] != "reflect"]
    refl = [r for r in reqs if r["cond"] == "reflect"]
    print("X2:", len(reqs), dict(collections.Counter(r["cond"] for r in reqs)))
    if dry:
        return
    if not basis:
        raise SystemExit("X2 needs X0's saved basis (--basis /steer/...): codes must be comparable across sides")
    run = f"{model}__x2"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    mid = 32  # 64 layers; the reflection's middle layer
    spec_code = dict(recurrent=True, conv=False, kv_last=0)  # revision 10: compact half = recurrent states (X0 stage 2)
    spec_refl = dict(recurrent=False, kv_last=0, hidden_layers=[mid], hidden_last=1)
    json.dump(dict(model=MODELS[model]["repo"], basis=basis, n_codes=len(codes), n_reflect=len(refl), spec_code=spec_code,
                   spec_reflect=spec_refl, conds=dict(collections.Counter(r["cond"] for r in reqs))),
              open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1)
    r = read_icode.with_options(gpu=gpu).remote(dict(run=run, model=MODELS[model], shard=0, reqs=[], passes=[
        dict(name="codes", reqs=codes, spec=spec_code, basis=basis, max_rows=max_rows, slot=slot, filler_text=neutral_sys()),
        dict(name="reflect", reqs=refl, spec=spec_refl, basis=None)]))
    log_spend(run, [dict(r, stage="read_icode")], gpu)
    print(json.dumps(r, indent=1))
    fetch_run(run)


@app.function(image=hf_image, gpu="H100", timeout=3 * 3600, ephemeral_disk=524288, memory=131072, volumes=VOLS_27B)
def natures_read(cfg):
    """Natures stage A: answer probabilities for every (character, item) and the state at the answer position at
    cfg["layers"], averaged over items (fingerprint.read_fingerprints). Writes /results/{run}/probs_sNN.json and
    states_sNN.npz."""
    t0 = time.time()
    import numpy as np
    import torch
    import fingerprint as FP
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText
    m = cfg["model"]
    path = snapshot_download(m["repo"], revision=m.get("revision"), local_files_only=True, allow_patterns=WEIGHT_FILES)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    t_load = round(time.time() - t0)
    tok = _tokenizer(path)
    vids = FP.option_token_ids(tok, cfg["variants"])
    t1 = time.time()
    timing = []
    if cfg.get("char_items"):  # the lean design: per-character item lists (reader v3), timed per forward
        probs, states = FP.read_fingerprints_v3(model.model, model.lm_head, tok, cfg["chars"], cfg["items_by_id"],
                                                cfg["char_items"], cfg["layers"], max_rows=cfg.get("max_rows", 64),
                                                max_prefix=cfg.get("max_prefix", 64), variant_ids=vids, timing=timing)
    else:
        probs, states = FP.read_fingerprints(model.model, model.lm_head, tok, cfg["chars"], cfg["items"], cfg["layers"],
                                             max_rows=cfg.get("max_rows", 64), variant_ids=vids)
    t_read = round(time.time() - t1)
    fit = None
    if len(timing) >= 5:  # seconds = a + b * tokens, least squares over forwards
        X = np.array([[1.0, t[1]] for t in timing])
        y = np.array([t[2] for t in timing])
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        fit = dict(a_seconds_per_batch=float(coef[0]), b_seconds_per_token=float(coef[1]), n_batches=len(timing))
    out_dir = f"/results/{cfg['run']}"
    os.makedirs(out_dir, exist_ok=True)
    s = cfg["shard"]
    json.dump(probs, open(f"{out_dir}/probs_s{s:02d}.json", "w"))
    keys = sorted(states)
    np.savez(f"{out_dir}/states_s{s:02d}.npz", keys=np.array(keys), layers=np.array(cfg["layers"]),
             states=np.stack([states[k].numpy() for k in keys]).astype(np.float16))
    vol.commit()
    json.dump(timing, open(f"{out_dir}/timing_s{s:02d}.json", "w"))
    vol.commit()
    return dict(stage="natures_read", shard=s, n_chars=len(cfg["chars"]), n_items=len(cfg.get("items") or cfg.get("items_by_id")),
                load_seconds=t_load, read_seconds=t_read, status="complete", seconds=round(time.time() - t0),
                variant_ids={k: len(v) for k, v in vids.items()}, fit=fit)


@app.local_entrypoint()
def natures_a(model: str = "q38-27b-abl", limit: int = 0, shards: int = 1, max_rows: int = 64, gpu: str = "H100", tag: str = "",
              same_length: int = 0):
    """Natures stage A (analysis/natures-a/PREREG.md). --limit N: N characters of a seed-0 shuffle. --same-length N: N
    characters sharing the commonest prompt length (a representative timing batch: full-size batches)."""
    import collections
    import random
    import natures as N
    chars, items = N.characters(), N.items()
    if limit:
        chars = random.Random(0).sample(chars, limit)
    if same_length:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(hf_hub_download(MODELS[model]["repo"], "tokenizer.json", revision=MODELS[model].get("revision")))
        L = {c["key"]: len(tk.encode("<|im_start|>system\n" + c["system"] + "<|im_end|>\n", add_special_tokens=False).ids)
             for c in chars if c["system"]}
        common = collections.Counter(L.values()).most_common(1)[0][0]
        chars = [c for c in chars if L.get(c["key"]) == common][:same_length]
    run = f"{model}__natures_a{tag}"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(model=MODELS[model]["repo"], revision=MODELS[model].get("revision"), n_chars=len(chars), n_items=len(items),
                   layers=N.LAYERS, chars=chars), open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    parts = [chars[i::shards] for i in range(shards)]
    res = list(natures_read.with_options(gpu=gpu).map(
        [dict(run=run, model=MODELS[model], shard=i, chars=p, items=items, layers=N.LAYERS, max_rows=max_rows,
              variants={k: list(v) for k, v in N.VARIANTS.items()}) for i, p in enumerate(parts)], return_exceptions=True))
    show("natures_read", res)
    log_spend(run, res, gpu)
    fetch_run(run)


@app.local_entrypoint()
def natures_lean(model: str = "q38-27b-abl", timing_mix: str = "", shards: int = 1, max_rows: int = 64, gpu: str = "H100",
                 tag: str = "", timeout_min: int = 0, cut: bool = False, sanity: bool = False):
    """The lean stage A (the lead's ruling, 28 Nov; analysis/natures-a/PREREG.md). --timing-mix "32,6": 32 characters of the
    largest prompt-length group plus 6 from groups of size <= 2 (a timing batch shaped like the real set)."""
    import collections
    import natures as N
    chars, items_by_id, char_items = N.lean_design(cut=cut, sanity=sanity)
    if timing_mix:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(hf_hub_download(MODELS[model]["repo"], "tokenizer.json", revision=MODELS[model].get("revision")))
        L = {c["key"]: (len(tk.encode("<|im_start|>system\n" + c["system"] + "<|im_end|>\n", add_special_tokens=False).ids)
                        if c["system"] else 0) for c in chars}
        size = collections.Counter(L.values())
        big = size.most_common(1)[0][0]
        n_big, n_small = (int(x) for x in timing_mix.split(","))
        pick = [c for c in chars if L[c["key"]] == big][:n_big] + [c for c in chars if size[L[c["key"]]] <= 2][:n_small]
        chars = pick
        char_items = {c["key"]: char_items[c["key"]] for c in chars}
    run = f"{model}__natures_lean{tag}"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(model=MODELS[model]["repo"], revision=MODELS[model].get("revision"), n_chars=len(chars), layers=N.LAYERS,
                   battery="v2 (compact templates)", chars=chars, char_items=char_items),
              open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    parts = [chars[i::shards] for i in range(shards)]
    fn = natures_read.with_options(gpu=gpu, timeout=timeout_min * 60) if timeout_min else natures_read.with_options(gpu=gpu)
    res = list(fn.map([dict(run=run, model=MODELS[model], shard=i, chars=p, items_by_id=items_by_id,
                            char_items={c["key"]: char_items[c["key"]] for c in p}, layers=N.LAYERS, max_rows=max_rows,
                            variants={k: list(v) for k, v in N.VARIANTS.items()}) for i, p in enumerate(parts)],
                      return_exceptions=True))
    show("natures_read", res)
    log_spend(run, res, gpu)
    fetch_run(run)


@app.function(image=hf_image, gpu="H100", timeout=1800, ephemeral_disk=524288, memory=131072, volumes=VOLS_27B)
def natures_probe(cfg):
    """The lead's step 1 (28 Nov): the sanity shard (v3, exact), right-padding exactness (v4 vs v3), and where the time of a
    batch goes: per-shape first calls, one shape repeated, rows and lengths at fixed shape, a timed breakdown."""
    t0 = time.time()
    import numpy as np
    import torch
    import fingerprint as FP
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText
    torch.backends.cudnn.benchmark = False
    m = cfg["model"]
    path = snapshot_download(m["repo"], revision=m.get("revision"), local_files_only=True, allow_patterns=WEIGHT_FILES)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    tok = _tokenizer(path)
    base, head = model.model, model.lm_head
    vids = FP.option_token_ids(tok, cfg["variants"])
    out = dict(load_seconds=round(time.time() - t0))
    sync = torch.cuda.synchronize
    # 1. the sanity shard, exact reader (v3), and the same rows right-padded (v4)
    tm3, tm4 = [], []
    t = time.time()
    p3, s3 = FP.read_fingerprints_v3(base, head, tok, cfg["chars"], cfg["items_by_id"], cfg["char_items"], cfg["layers"],
                                     max_rows=64, variant_ids=vids, timing=tm3)
    out["v3_seconds"], out["v3_batches"] = round(time.time() - t, 1), len(tm3)
    t = time.time()
    p4, s4 = FP.read_fingerprints_v4(base, head, tok, cfg["chars"], cfg["items_by_id"], cfg["char_items"], cfg["layers"],
                                     max_rows=64, variant_ids=vids, timing=tm4)
    out["v4_seconds"], out["v4_batches"] = round(time.time() - t, 1), len(tm4)
    dlp, n = 0.0, 0
    for ck in p3:
        for iid, d in p3[ck].items():
            e = p4[ck][iid]
            for o, v in d.items():
                if o != "mass" and v > 1e-6 and e[o] > 1e-6:
                    dlp = max(dlp, abs(np.log(v) - np.log(e[o])))
                    n += 1
    out["pad_max_abs_dlogprob"], out["pad_compared"] = dlp, n
    out["pad_state_max_rel"] = max(float((s3[k] - s4[k]).norm() / s3[k].norm()) for k in s3)
    run_dir = f"/results/{cfg['run']}"
    os.makedirs(run_dir, exist_ok=True)
    json.dump(p3, open(f"{run_dir}/probs_s00.json", "w"))
    keys = sorted(s3)
    np.savez(f"{run_dir}/states_s00.npz", keys=np.array(keys), layers=np.array(cfg["layers"]),
             states=np.stack([s3[k].numpy() for k in keys]).astype(np.float16))
    # 2. synthetic shapes on one real prefix
    sysx = cfg["chars"][0]["system"]
    users = [it["user"] for it in cfg["items_by_id"].values()]
    pre, _ = FP.split_prompt(tok, sysx, users[0])
    sufs = sorted({tuple(FP.split_prompt(tok, sysx, u)[1]) for u in users}, key=len)
    def suffix_of_len(L):
        best = min(sufs, key=lambda x: abs(len(x) - L))
        return (list(best) * (L // len(best) + 1))[:L]
    def run(rows, L, prefix_rows=1):
        cache = base(input_ids=torch.tensor([pre] * prefix_rows, device="cuda"), use_cache=True).past_key_values
        ids = torch.tensor([suffix_of_len(L)] * rows, device="cuda")
        sync(); a = time.time()
        c2 = FP.select_cache(cache, prefix_rows, [i % prefix_rows for i in range(rows)]); sync(); b = time.time()
        o = base(input_ids=ids, past_key_values=c2, use_cache=True); sync(); c = time.time()
        lp = torch.log_softmax(head(o.last_hidden_state[:, -1, :]).float(), dim=-1); x = lp[:, :8].cpu(); sync(); d = time.time()
        del o, c2, cache
        return dict(rows=rows, L=L, select=round(b - a, 4), forward=round(c - b, 4), head_cpu=round(d - c, 4), total=round(d - a, 4))
    torch.cuda.reset_peak_memory_stats()
    mixed = [(r, L) for r in (4, 16, 48) for L in (30, 45, 60, 75)] * 1
    first = [run(r, L)["total"] for r, L in mixed]
    second = [run(r, L)["total"] for r, L in mixed]
    out["mixed_first_mean"], out["mixed_repeat_mean"] = float(np.mean(first)), float(np.mean(second))
    rep = [run(32, 60)["total"] for _ in range(20)]
    out["one_shape_repeated"] = dict(first=rep[0], median_rest=float(np.median(rep[1:])))
    out["rows_scan_L60"] = []
    for r in (8, 64, 128, 192):
        try:
            run(r, 60)
            res = run(r, 60)
            res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            out["rows_scan_L60"].append(res)
        except torch.cuda.OutOfMemoryError:
            out["rows_scan_L60"].append(dict(rows=r, oom=True))
            torch.cuda.empty_cache()
            break
    out["len_scan_rows64"] = []
    for L in (20, 40, 80):
        run(64, L)
        out["len_scan_rows64"].append(run(64, L))
    out["seconds"] = round(time.time() - t0)
    vol.commit()
    return out


@app.local_entrypoint()
def natures_probe_run(model: str = "q38-27b-abl", gpu: str = "H100"):
    import natures as N
    chars, items_by_id, char_items = N.lean_design(sanity=True)
    run = f"{model}__natures_probe"
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(chars=chars, char_items=char_items), open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w",
                                                             encoding="utf-8"), indent=1, ensure_ascii=False)
    r = natures_probe.with_options(gpu=gpu).remote(dict(run=run, model=MODELS[model], chars=chars, items_by_id=items_by_id,
                                                        char_items=char_items, layers=N.LAYERS,
                                                        variants={k: list(v) for k, v in N.VARIANTS.items()}))
    log_spend(run, [dict(r, stage="natures_probe")], gpu)
    json.dump(r, open(os.path.join(ROOT, "analysis", run, "probe.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))
    fetch_run(run)


def pack_shards(pre_len, sanity_keys, per_shard):
    """Shard 0 = the sanity pseudo-characters. The rest are packed by whole prompt-length groups (in length order) into
    shards of at least per_shard pseudo-characters, so every shard batches exactly as one pass over everything would."""
    shards = [sorted(sanity_keys)]
    groups = {}
    for k, L in pre_len.items():
        if k not in sanity_keys:
            groups.setdefault(L, []).append(k)
    cur = []
    for L in sorted(groups):
        cur += sorted(groups[L])
        if len(cur) >= per_shard:
            shards.append(cur)
            cur = []
    if cur:
        shards.append(cur)
    return shards


def _natures_launch_impl(cfg):
    """Stage A, the launch (PREREG amendment 2). Shard 0 = the sanity shard, read with v4; on it, in the container: the
    padding-exactness check (v3 vs v4 on a subset) and the sanity rule. Either failing aborts the run. Then the rest in
    shards packed by prompt-length group, each saved and committed as it finishes (a cut-off run keeps what it finished;
    a relaunch skips finished shards)."""
    t0 = time.time()
    import numpy as np
    import torch
    import fingerprint as FP
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText
    m = cfg["model"]
    path = snapshot_download(m["repo"], revision=m.get("revision"), local_files_only=True, allow_patterns=WEIGHT_FILES)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    tok = _tokenizer(path)
    base, head = model.model, model.lm_head
    vids = FP.option_token_ids(tok, cfg["variants"])
    run_dir = f"/results/{cfg['run']}"
    os.makedirs(run_dir, exist_ok=True)
    log = dict(load_seconds=round(time.time() - t0), shards=[])
    by_key = {c["key"]: c for c in cfg["pseudo"]}
    first_user = next(iter(cfg["items_by_id"].values()))["user"]
    pre_len = {k: len(FP.split_prompt(tok, c["system"], first_user)[0]) for k, c in by_key.items()}
    shards = pack_shards(pre_len, set(cfg["sanity_keys"]), cfg.get("per_shard", 900))
    json.dump(shards, open(f"{run_dir}/shards.json", "w"))
    owner = lambda k: k.split("#")[0]  # noqa: E731

    def read(keys, which="v4", **kw):
        fn = FP.read_fingerprints_v4 if which == "v4" else FP.read_fingerprints_v3
        timing = []
        pr, st = fn(base, head, tok, [by_key[k] for k in keys], cfg["items_by_id"], {k: cfg["pseudo_items"][k] for k in keys},
                    cfg["layers"], max_rows=kw.get("max_rows", cfg.get("max_rows", 64)),
                    max_prefix=kw.get("max_prefix", cfg.get("max_prefix", 64)), variant_ids=vids, timing=timing)
        return pr, st, timing

    def max_dlogp(pa, pb):
        dlp, n = 0.0, 0
        for ck in pa:
            for iid, d in pa[ck].items():
                e = pb[ck][iid]
                for o, v in d.items():
                    if o != "mass" and v > 1e-6 and e[o] > 1e-6:
                        dlp = max(dlp, abs(float(np.log(v) - np.log(e[o]))))
                        n += 1
        return dlp, n

    for si, shard in enumerate(shards):
        if os.path.exists(f"{run_dir}/probs_s{si:02d}.json"):
            log["shards"].append(dict(shard=si, skipped="already done"))
            continue
        ts = time.time()
        probs, states, timing = read(shard)
        json.dump(probs, open(f"{run_dir}/probs_s{si:02d}.json", "w"))
        keys = sorted(states)
        np.savez(f"{run_dir}/states_s{si:02d}.npz", keys=np.array(keys), layers=np.array(cfg["layers"]),
                 n_items=np.array([len(cfg["pseudo_items"][k]) for k in keys]),
                 states=np.stack([states[k].numpy() for k in keys]).astype(np.float16))
        json.dump(timing, open(f"{run_dir}/timing_s{si:02d}.json", "w"))
        vol.commit()
        log["shards"].append(dict(shard=si, n=len(shard), batches=len(timing), seconds=round(time.time() - ts)))
        if si == 0:
            te = time.time()
            ex = sorted(cfg["exact_keys"])
            p3, s3, _ = read(ex, "v3")
            v4ex = {k: probs[k] for k in ex}
            dlp, n = max_dlogp(p3, v4ex)
            exact = dict(keys=ex, max_abs_dlogprob=dlp, compared=n, threshold=1e-3, passes_strict=bool(dlp < 1e-3),
                         state_max_rel=max(float((s3[k] - states[k]).norm() / s3[k].norm()) for k in ex))
            saved = dict(v3=p3, v4=v4ex)

            def score(d):  # one expected score per read, as a fraction of its own scale (PREREG amendment 4)
                opts = [o for o in d if o != "mass"]
                if set(opts) >= set("12345"):
                    return (sum(int(o) * d[o] for o in "12345") - 1) / 4
                letters = sorted(opts)
                return sum(n * d[o] for n, o in enumerate(letters)) / (len(letters) - 1)
            xa, xb, flips, gaps = [], [], 0, []
            for k in ex:
                for i, a in p3[k].items():
                    b = v4ex[k][i]
                    xa.append(score(a))
                    xb.append(score(b))
                    ta = max((o for o in a if o != "mass"), key=lambda o: a[o])
                    tb = max((o for o in b if o != "mass"), key=lambda o: b[o])
                    if ta != tb:
                        flips += 1
                        gaps.append(max(abs(a[ta] - a[tb]), abs(b[ta] - b[tb])))
            xa, xb = np.array(xa), np.array(xb)
            dd = np.abs(xa - xb)
            rb = dict(n_reads=len(xa), corr=float(np.corrcoef(xa, xb)[0, 1]), mean_diff=float(dd.mean()), max_diff=float(dd.max()),
                      top_changes=flips, max_gap_at_change=float(max(gaps, default=0.0)))
            rb["passes"] = bool(rb["corr"] >= 0.999 and rb["mean_diff"] <= 0.005 and rb["max_diff"] <= 0.05 and rb["max_gap_at_change"] <= 0.1)
            exact.update(rule="amendment 4 (the lead, 9 Dec): corr >= 0.999; mean |diff| <= 0.5% of scale; max <= 5%; top changes only "
                              "where the two leading options are within 0.1", rule_b=rb, passes=bool(exact["passes_strict"] or rb["passes"]))
            json.dump(saved, open(f"{run_dir}/exactness_probs.json", "w"))
            exact["seconds"] = round(time.time() - te)
            rep = FP.sanity_check(probs, cfg["items_by_id"], owner)
            json.dump(dict(exactness=exact, sanity=rep), open(f"{run_dir}/checks.json", "w"), indent=1)
            vol.commit()
            log["exactness"], log["sanity"] = exact, rep
            if not (exact["passes"] and rep["passes"]):
                log["status"] = "aborted: " + ("exactness failed" if not exact["passes"] else "sanity failed")
                log["seconds"] = round(time.time() - t0)
                json.dump(log, open(f"{run_dir}/launch_log.json", "w"), indent=1)
                vol.commit()
                return log
    log["status"] = "complete"
    log["n_shards"] = len(shards)
    log["seconds"] = round(time.time() - t0)
    json.dump(log, open(f"{run_dir}/launch_log.json", "w"), indent=1)
    vol.commit()
    return log


@app.function(image=hf_image, gpu="H100", timeout=3 * 3600, ephemeral_disk=524288, memory=131072, volumes=VOLS_27B)
def natures_launch(cfg):
    """The launch with end markers in the volume, so a detached run is followed without the client (PREREG amendment 3):
    _done.json when every shard is in, _aborted.json when a check stops it, _failed.json with the traceback on an error.
    A timeout leaves no marker; the local waiter's own deadline covers that."""
    run_dir = f"/results/{cfg['run']}"
    try:
        log = _natures_launch_impl(cfg)
    except BaseException as e:
        import traceback
        os.makedirs(run_dir, exist_ok=True)
        json.dump(dict(error=repr(e), traceback=traceback.format_exc()[-4000:]), open(f"{run_dir}/_failed.json", "w"), indent=1)
        vol.commit()
        raise
    marker = "_done.json" if log.get("status") == "complete" else "_aborted.json"
    json.dump(log, open(f"{run_dir}/{marker}", "w"), indent=1)
    vol.commit()
    return log


@app.function(image=hf_image, gpu="H100", timeout=1200, ephemeral_disk=524288, memory=131072, volumes=VOLS_27B)
def natures_floor(cfg):
    """A valid floor for the exactness question (9 Dec): the same 16 prompts read by v3 at two batch sizes (row counts
    differ, lengths exact), by v4 at two batch sizes, and v3 against v4. Writes floor.json and floor_probs.json."""
    t0 = time.time()
    import numpy as np
    import torch
    import fingerprint as FP
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText
    m = cfg["model"]
    path = snapshot_download(m["repo"], revision=m.get("revision"), local_files_only=True, allow_patterns=WEIGHT_FILES)
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
    tok = _tokenizer(path)
    vids = FP.option_token_ids(tok, cfg["variants"])
    by_key = {c["key"]: c for c in cfg["pseudo"]}
    ex = sorted(cfg["exact_keys"])
    reads, secs = {}, {}
    for name, fn, rows in (("v3_64", FP.read_fingerprints_v3, 64), ("v3_small", FP.read_fingerprints_v3, cfg.get("small_v3", 3)),
                           ("v4_64", FP.read_fingerprints_v4, 64), ("v4_16", FP.read_fingerprints_v4, 16)):
        t = time.time()
        reads[name], _ = fn(model.model, model.lm_head, tok, [by_key[k] for k in ex], cfg["items_by_id"],
                            {k: cfg["pseudo_items"][k] for k in ex}, cfg["layers"], max_rows=rows, max_prefix=64, variant_ids=vids)
        secs[name] = round(time.time() - t, 1)

    def top(d):
        return max((o for o in d if o != "mass"), key=lambda o: d[o])

    def sdiff(a, b):
        if set(a) >= set("12345"):
            return abs(sum(int(o) * a[o] for o in "12345") - sum(int(o) * b[o] for o in "12345"))
        return max(abs(a[o] - b[o]) for o in a if o != "mass")

    def compare(x, y):
        dl, flips, sd = 0.0, 0, []
        for k in ex:
            for i, a in reads[x][k].items():
                b = reads[y][k][i]
                for o, v in a.items():
                    if o != "mass" and v > 1e-6 and b[o] > 1e-6:
                        dl = max(dl, abs(float(np.log(v) - np.log(b[o]))))
                flips += top(a) != top(b)
                sd.append(sdiff(a, b))
        return dict(max_abs_dlogprob=dl, top_flips=flips, n=len(sd), max_score_diff=float(max(sd)), mean_score_diff=float(np.mean(sd)))
    out = dict(keys=ex, seconds_per_read=secs, small_v3=cfg.get("small_v3", 3),
               v3_floor=compare("v3_64", "v3_small"), v4_floor=compare("v4_64", "v4_16"), v3_vs_v4=compare("v3_64", "v4_64"))
    out["rule"] = "accept v4 if v3_vs_v4 is at most 3x the v3 floor in both max score difference and top flips (registered 9 Dec)"
    out["accept_v4"] = bool(out["v3_vs_v4"]["max_score_diff"] <= 3 * out["v3_floor"]["max_score_diff"]
                            and out["v3_vs_v4"]["top_flips"] <= 3 * out["v3_floor"]["top_flips"])
    out["seconds"] = round(time.time() - t0)
    run_dir = f"/results/{cfg['run']}"
    os.makedirs(run_dir, exist_ok=True)
    json.dump(out, open(f"{run_dir}/floor.json", "w"), indent=1)
    json.dump(reads, open(f"{run_dir}/floor_probs.json", "w"))
    vol.commit()
    return out


@app.local_entrypoint()
def natures_floor_run(small_v3: int = 3, gpu: str = "H100"):
    import natures as N
    pseudo, items_by_id, pitems, owner, chars = N.design(1, sanity=True)
    exact_keys = [k for k, (ck, f) in owner.items() if ck in ("default", "default_neutral", "trait:E+", "trait:E-")]
    run = "q38-27b-abl__natures_floor"
    r = natures_floor.with_options(gpu=gpu).remote(dict(run=run, model=MODELS["q38-27b-abl"], pseudo=pseudo, items_by_id=items_by_id,
                                                        pseudo_items=pitems, exact_keys=exact_keys, layers=N.LAYERS, small_v3=small_v3,
                                                        variants={k: list(v) for k, v in N.VARIANTS.items()}))
    log_spend(run, [dict(r, stage="natures_floor")], gpu)
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(r, open(os.path.join(ROOT, "analysis", run, "floor.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in r.items() if k != "keys"}, indent=1))


@app.local_entrypoint()
def natures_go(rung: int = 1, max_rows: int = 64, max_prefix: int = 64, timeout_s: int = 2400, per_shard: int = 1300,
               gpu: str = "H100", tag: str = "", experiences: bool = True, gods: int = 0, stage2: bool = True, pairs: bool = True):
    """Stage A launch (PREREG amendment 2): reader v4, shard 0 = the 14 sanity characters with the exactness check and the
    sanity rule in the container (abort if either fails), then shards packed by prompt-length group.
    timeout_s: the projection plus 30%, below the $3.00 stop. Amendment 3: the experiences set (on by default), gods 200 -> 100
    with --gods 100, shards of about 300 characters (per_shard counts family prompts), end markers in the volume; launch it
    with `modal run --detach` and follow it with wait_run.py."""
    import natures as N
    pseudo, items_by_id, pitems, owner, chars = N.design(rung, experiences=experiences, gods=gods or None, stage2=stage2, pairs=pairs)
    _, _, _, _, sanity_chars = N.design(rung, sanity=True)
    skeys = {c["key"] for c in sanity_chars}
    sanity_pseudo = [k for k, (ck, f) in owner.items() if ck in skeys]
    exact_keys = [k for k, (ck, f) in owner.items() if ck in ("default", "default_neutral", "trait:E+", "trait:E-")]
    run = f"q38-27b-abl__natures_a_rung{rung}" + ("_exp" if experiences else "") + (f"_g{gods}" if gods else "") + tag
    os.makedirs(os.path.join(ROOT, "analysis", run), exist_ok=True)
    json.dump(dict(model=MODELS["q38-27b-abl"]["repo"], revision=MODELS["q38-27b-abl"].get("revision"), rung=rung, reader="v4",
                   battery="v2: family instruction in the cached system block, bare items", layers=N.LAYERS,
                   n_chars=len(chars), n_pseudo=len(pseudo), max_rows=max_rows, max_prefix=max_prefix, per_shard=per_shard,
                   experiences=experiences, gods=gods or None, stage2=stage2, pairs=pairs,
                   chars=chars, owner=owner, pseudo_items=pitems, exact_keys=exact_keys),
              open(os.path.join(ROOT, "analysis", run, "run_info.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    r = natures_launch.with_options(gpu=gpu, timeout=timeout_s).remote(dict(
        run=run, model=MODELS["q38-27b-abl"], pseudo=pseudo, items_by_id=items_by_id, pseudo_items=pitems,
        sanity_keys=sanity_pseudo, exact_keys=exact_keys, per_shard=per_shard, layers=N.LAYERS, max_rows=max_rows,
        max_prefix=max_prefix, variants={k: list(v) for k, v in N.VARIANTS.items()}))
    log_spend(run, [dict(r, stage="natures_launch")], gpu)
    print(json.dumps({k: v for k, v in r.items() if k != "sanity"}, indent=1))
    print("sanity passes:", r.get("sanity", {}).get("passes"), "| most extreme:", r.get("sanity", {}).get("n_most_extreme"))
    fetch_run(run)


@app.local_entrypoint()
def embed_texts(infile: str, outfile: str, models: str = "Qwen/Qwen3-Embedding-0.6B", gpu: bool = False):
    """Embed a JSON list of texts -> outfile (npz: texts, one array per model). --gpu: on an A10G."""
    import numpy as np
    texts = json.load(open(infile, encoding="utf-8"))
    r = (embed_gpu if gpu else embed).remote(dict(texts=texts, models=models.split(",")))
    log_spend("embed", [r], "A10G" if gpu else "CPU")
    np.savez(outfile, texts=np.array(texts), **{m.replace("/", "__"): np.array(v, dtype=np.float32) for m, v in r["emb"].items()})
    print(f"embedded {len(texts)} texts -> {outfile}")


@app.local_entrypoint()
def embed_prompts(outfile: str, models: str = "sentence-transformers/all-mpnet-base-v2,Qwen/Qwen3-Embedding-0.6B"):
    """Embed every distinct system prompt and mention text of S1 and S1b -> outfile (npz: texts, one array per model)."""
    import numpy as np
    import plans
    texts = set()
    for r in plans.s1_requests(with_t1=False)[0] + plans.s1b_requests(with_t1=False)[0]:
        texts.add(r["system"] or "")
    texts = sorted(texts)
    r = embed.remote(dict(texts=texts, models=models.split(",")))
    log_spend("embed-s1", [r], "CPU")
    np.savez(outfile, texts=np.array(texts), **{m.replace("/", "__"): np.array(v, dtype=np.float32) for m, v in r["emb"].items()})
    print(f"embedded {len(texts)} texts with {list(r['emb'])} -> {outfile}")


@app.local_entrypoint()
def s1_bridge(model: str = "q3-32b", shards: int = 1, gpu: str = "", stage: str = "generate,judge,extract", n_questions: int = 48,
              budget_min: int = 90):
    import plans
    reqs, rubrics = plans.bridge_requests(n_questions=n_questions)
    run = f"{model}__bridge{n_questions}"
    pipeline(run, model, reqs, rubrics=rubrics, stages=tuple(stage.split(",")), shards=shards, gpu=gpu,
             readouts=["reply"], resp_sel=(), budget_min=budget_min, tok_budget=16384,
             gen=dict(max_len=2048, max_tokens=384))
    fetch_run(run)


@app.local_entrypoint()
def bench(model: str = "q35-9b-abl", gpu: str = "H100", n: int = 1000, tok_budget: int = 32768, which: str = "vllm,hf"):
    import plans
    m = MODELS[model]
    reqs, _, _ = plans.s1_requests(model_short=m["short"], limit_personas=41, n_questions=240)
    reqs = reqs[:: max(1, len(reqs) // n)][:n]
    if "vllm" in which:
        r = bench_vllm.with_options(gpu=gpu).remote(dict(model=m, gpu=gpu, reqs=reqs))
        print(r)
        log_spend(f"bench-{model}", [dict(r, stage="bench_vllm")], gpu)
    if "hf" in which:
        r = bench_hf.with_options(gpu=gpu).remote(dict(model=m, gpu=gpu, tok_budget=tok_budget))
        print(r)
        log_spend(f"bench-{model}", [dict(r, stage="bench_hf")], gpu)


@app.local_entrypoint()
def selfgen(model: str = "q35-9b-abl", max_tokens: int = 80, gpu: str = "H100"):
    seeds = [json.loads(l) for l in open(os.path.join(CAT, "self_seeds.jsonl"), encoding="utf-8")]
    r = freegen.with_options(gpu=gpu).remote(dict(model=MODELS[model], seeds=seeds, max_tokens=max_tokens))
    log_spend(f"selfgen-{model}", [dict(r, stage="freegen")], gpu)
    dest = os.path.join(ROOT, "analysis", "selfgen", f"self_raw__{model}.jsonl")  # catalogue/ is the steering side's; it merges this
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as fh:
        for row in r["rows"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(r['rows'])} self-persona generations to {dest}")


@app.local_entrypoint()
def fetch(run: str):
    fetch_run(run)
