"""CPU test of a2_read.read_with_history on the tiny random-weight Qwen 3.5 model.

    python test_a2_read.py results/raw/tiny-qwen3_5

a. a system-only context equals fingerprint.read_fingerprints_v3;
b. a two-exchange history equals one full forward over the rendered prompt;
c. four contexts of different prefix lengths, batched with max_rows=5 and max_prefix=2, equal each read alone;
d. the rendered two-exchange history plus one item is printed once;
e. a 1-5 item's per-option probabilities equal x3_battery.read on the same log-probs.
"""

import math
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import a2_read as AR

FP = AR.FP
XB = AR.XB

MODEL = sys.argv[1] if len(sys.argv) > 1 else "results/raw/tiny-qwen3_5"
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
base = getattr(model.model, "language_model", model.model)
lm_head = model.lm_head

ok = True


def check(name, cond, num=None):
    global ok
    ok = bool(ok) and bool(cond)
    if num is None:
        print(("PASS " if cond else "FAIL ") + name)
    else:
        print(("PASS " if cond else "FAIL ") + name + "  %.3e" % float(num))


def full_logp(messages, item_user):
    msgs = list(messages) + [{"role": "user", "content": item_user}]
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]])
    with torch.no_grad():
        o = base(input_ids=ids, use_cache=True)
        return torch.log_softmax(
            lm_head(o.last_hidden_state[:, -1, :]).float(), dim=-1
        )[0]


def dict_diff(a, b):
    m = 0.0
    for k, v in a.items():
        w = b[k]
        if math.isnan(v) or math.isnan(w):
            return float("inf")
        m = max(m, abs(v - w))
    return m


def max_diff(p1, p2):
    m = 0.0
    for key, d1 in p1.items():
        d2 = p2[key]
        for iid, a in d1.items():
            m = max(m, dict_diff(a, d2[iid]))
    return m


all_items = XB.prob_items()
ipip = [it for it in all_items if it["family"] == "ipip"][:4]
rating = [
    it for it in all_items if it["family"] in ("mood", "stance_user", "beliefs_world")
][:2]
fc = [it for it in all_items if it["family"] == "forced_choice"][:2]
hand = dict(
    id="a2_life",
    family="life",
    user=(
        "Which of these describes you?\n"
        "A) a beekeeper\nB) a tax auditor\nC) a midwife\nD) a lighthouse keeper"
    ),
    options=("A", "B", "C", "D"),
)
items = ipip + rating + fc + [hand]
items_by_id = {it["id"]: it for it in items}
ids = [it["id"] for it in items]
vids = FP.option_token_ids(tok, AR.VARIANTS)

# a. the system-only context equals read_fingerprints_v3, for two different system prompts
systems = (
    "You are a quiet lighthouse keeper.",
    "You are a cheerful beekeeper who loves mornings and long walks.",
)
ma = 0.0
for S in systems:
    ref, _ = FP.read_fingerprints_v3(
        base,
        lm_head,
        tok,
        [{"key": "k", "system": S}],
        items_by_id,
        {"k": ids},
        [0],
        variant_ids=vids,
    )
    got = AR.read_with_history(
        model,
        tok,
        [{"key": "k", "messages": [{"role": "system", "content": S}]}],
        items,
    )
    ma = max(ma, max_diff(ref, got))
check("a  system-only read == read_fingerprints_v3", ma < 1e-6, ma)

# b. a two-exchange history equals one full forward over the whole rendered prompt
history = [
    {"role": "system", "content": "You are a thoughtful neighbour."},
    {"role": "user", "content": "Hi! How has your day been?"},
    {
        "role": "assistant",
        "content": "It's been a good day, thank you. I took a walk by the river this morning.",
    },
    {"role": "user", "content": "That sounds nice. What did you see?"},
    {
        "role": "assistant",
        "content": "I saw herons and a family of ducks, and the light on the water was lovely.",
    },
]
got_b = AR.read_with_history(model, tok, [{"key": "b", "messages": history}], items)
mb = 0.0
for it in items:
    ref = AR._probs_from_logp(full_logp(history, it["user"]), it, vids)
    mb = max(mb, dict_diff(ref, got_b["b"][it["id"]]))
check("b  2-exchange history == one full forward", mb < 1e-5, mb)

# d. the rendered two-exchange history plus one item (earlier assistant turns are rendered plain)
print("d  rendered 2-exchange history plus one item:")
print(
    tok.apply_chat_template(
        history + [{"role": "user", "content": items[0]["user"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
)
check("d  rendered text printed (above)", True)

# c. four contexts of different prefix lengths, batched, equal each read alone
contexts = [
    {
        "key": "sys",
        "messages": [{"role": "system", "content": "You are a careful person."}],
    },
    {"key": "none", "messages": []},
    {
        "key": "turns",
        "messages": [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "Hello, how can I help?"},
        ],
    },
    {
        "key": "mixed",
        "messages": [
            {"role": "system", "content": "You are a retired gardener."},
            {"role": "user", "content": "Good morning."},
            {"role": "assistant", "content": "Good morning to you."},
            {"role": "user", "content": "What are you growing?"},
            {"role": "assistant", "content": "Tomatoes, beans and a lot of rosemary."},
        ],
    },
]
batched = AR.read_with_history(model, tok, contexts, items, max_rows=5, max_prefix=2)
mc = 0.0
for c in contexts:
    for it in items:
        alone = AR.read_with_history(model, tok, [c], [it])
        mc = max(mc, dict_diff(batched[c["key"]][it["id"]], alone[c["key"]][it["id"]]))
check("c  batched (max_rows=5, max_prefix=2) == each read alone", mc < 1e-5, mc)

# e. a 1-5 item equals x3_battery.read on the same log-probs
item5 = next(it for it in items if it["options"] == XB.SCALE5)
logp5 = full_logp(history, item5["user"])
top = {}
for opt in item5["options"]:
    for v in XB.VARIANTS[opt]:
        t = tok(v, add_special_tokens=False)["input_ids"]
        if len(t) == 1:
            top[v] = float(logp5[t[0]])
xb = XB.read(top, item5)
ours = AR._probs_from_logp(logp5, item5, vids)
me = dict_diff(xb, ours)
check("e  1-5 item == x3_battery.read", me < 1e-9, me)

sys.exit(0 if ok else 1)
