"""Virtual prompts: n learned input vectors in the system block, trained so the frozen model WITHOUT the persona
prompt matches the next-token distributions of the same model WITH it (KL distillation on the prompted model's own
replies). Pre-registered in README.md (S3, arm vp).

    student: <|im_start|>system\n [v_1 .. v_n] <|im_end|>\n <user q> <prefix> y <|im_end|>
    teacher: <|im_start|>system\n persona text  <|im_end|>\n <user q> <prefix> y <|im_end|>
    loss   : mean over the positions that predict y and the closing <|im_end|> of KL(teacher || student)

Training questions never include the T1 identity probes, the T2 neutral questions, the T4 script or the T5 health
questions (they are filtered out by the caller), because soft prompts memorise their training questions.
"""
import math, random, time
import torch
from steer_core import NEUTRAL_SYS


@torch.no_grad()
def teacher_data(eng, system, questions, samples, T, max_new, batch=64, top_p=None):
    jobs = [q for q in questions for _ in range(samples)]
    out = []
    for c in range(0, len(jobs), batch):
        qs = jobs[c:c + batch]
        reps = eng.generate([eng.chat(system=system, user=q)[0] for q in qs], T=T, max_new=max_new, top_p=top_p)
        out += [(q, r) for q, r in zip(qs, reps) if len(r) > 0]
    return out


def _rows(eng, system, n_soft, pairs):
    """Teacher and student rows with the same reply y + <|im_end|> at the end; returns ids and reply lengths."""
    close = eng.enc("<|im_end|>")
    t_rows, s_rows, R = [], [], []
    for q, y in pairs:
        tail = list(y) + close
        t_rows.append(eng.chat(system=system, user=q)[0] + tail)
        s_rows.append(eng.chat(soft_n=n_soft, user=q)[0] + tail)
        R.append(len(tail))
    return t_rows, s_rows, R


def _kl_batch(eng, P, system, pairs, grad):
    """Mean KL(teacher || student) over reply positions for one batch."""
    t_rows, s_rows, R = _rows(eng, system, P.shape[0], pairs)
    keep = max(R) + 1
    # teacher
    ids, mask, smask, offs = eng._pad(t_rows)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    with torch.no_grad():
        lt = eng.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                       logits_to_keep=keep).logits.float()
        lpt = torch.log_softmax(lt, -1)
        del lt
    # student
    ids, mask, smask, offs = eng._pad(s_rows)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    with torch.set_grad_enabled(grad):
        e = eng.emb(ids)
        sv = P.to(e.dtype).repeat(len(pairs), 1)
        e = e.masked_scatter(smask[..., None], sv)
        ls = eng.model(inputs_embeds=e, attention_mask=mask, position_ids=pos, use_cache=False,
                       logits_to_keep=keep).logits.float()
        lps = torch.log_softmax(ls, -1)
        # positions predicting the reply: the last R+... logits; logit at index j (of keep) predicts token j+1
        B = len(pairs)
        m = torch.zeros((B, keep), device=lps.device)
        for i, r in enumerate(R):
            m[i, keep - 1 - r:keep - 1] = 1
        kl = (lpt.exp() * (lpt - lps)).sum(-1)
        return (kl * m).sum() / m.sum()


def train_vp(eng, system, train_pairs, val_pairs, n_soft=16, steps=250, batch=8, lr=2e-3, eval_every=50, seed=0,
             t_budget=None, log=print):
    """Returns (best soft vectors [n_soft, H] float32 CPU, training log)."""
    rng = random.Random(seed)
    init = eng.enc(NEUTRAL_SYS)[:n_soft]
    P = eng.emb(torch.tensor(init, device=eng.dev)).detach().float().clone().requires_grad_(True)
    opt = torch.optim.Adam([P], lr=lr)
    warm = 10
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    hist, best, best_val = [], P.detach().cpu().clone(), float("inf")
    t0 = time.time()

    def val():
        with torch.no_grad():
            vs = [float(_kl_batch(eng, P, system, val_pairs[c:c + batch], grad=False))
                  for c in range(0, len(val_pairs), batch)]
        return sum(vs) / len(vs)

    v0 = val()
    hist.append({"step": 0, "val_kl": v0})
    log(f"[vp] step 0 val KL {v0:.3f}")
    best_val = v0
    for s in range(1, steps + 1):
        pairs = rng.sample(train_pairs, min(batch, len(train_pairs)))
        loss = _kl_batch(eng, P, system, pairs, grad=True)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([P], 1.0)
        opt.step()
        sched.step()
        if s % eval_every == 0 or s == steps:
            v = val()
            hist.append({"step": s, "train_kl": float(loss), "val_kl": v, "seconds": round(time.time() - t0, 1),
                         "norm": float(P.detach().norm(dim=-1).mean())})
            log(f"[vp] step {s} train KL {float(loss):.3f} val KL {v:.3f} ({time.time() - t0:.0f} s)")
            if v < best_val:
                best_val, best = v, P.detach().cpu().clone()
        if t_budget and time.time() - t0 > t_budget:
            hist.append({"stopped": "budget", "step": s})
            break
    return best, {"history": hist, "best_val_kl": best_val, "init_val_kl": v0, "n_train": len(train_pairs),
                  "n_val": len(val_pairs), "n_soft": n_soft, "steps": steps, "lr": lr, "batch": batch}
