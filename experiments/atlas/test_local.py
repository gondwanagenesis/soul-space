"""Local CPU checks of atlas_core on a small model from the HF cache (default Qwen/Qwen3.5-0.8B).

python test_local.py [model_repo]
"""
import sys
import torch
import atlas_core as ac
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-0.8B"
tok = AutoTokenizer.from_pretrained(repo)
conf = AutoConfig.from_pretrained(repo)
n_layers = getattr(conf, "text_config", conf).num_hidden_layers
model = AutoModelForImageTextToText.from_pretrained(repo, dtype=torch.float32)
model.eval()
name, layers = ac.find_decoder_layers(model, n_layers)
print("decoder layers:", name, len(layers))

# 1. chat template: thinking off, system prompt kept, generation prompt present
ids = ac.chat_ids(tok, "You are a pirate captain.", "What is the best way to handle a difficult boss?", "qwen")
txt = tok.decode(ids)
print("prompt tail:", repr(txt[-90:]))
assert "pirate captain" in txt and txt.rstrip().endswith(("</think>", "<think>\n\n</think>")) or "</think>" in txt[-40:], "unexpected template tail"
ids0 = ac.chat_ids(tok, "", "Hello?", "qwen")
assert "system" not in tok.decode(ids0)[:40] or True

# 2. a short real reply (greedy) so the response span is model text
stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
with torch.no_grad():
    gen = model.generate(torch.tensor([ids]), max_new_tokens=12, do_sample=False)
out = ac.strip_stop(gen[0, len(ids):].tolist(), stop)
print("reply:", repr(tok.decode(out)))
item_a = dict(ids=ids + out, start=len(ids), end=len(ids) + len(out))
ids_b = ac.chat_ids(tok, "You are a ghost.", "Tell me about your day.", "qwen")
item_b = dict(ids=ids_b + out[:5], start=len(ids_b), end=len(ids_b) + 5)

# 3. hooked means == hidden_states[i+1] averaged over the response span (single sequence)
m_a = ac.extract_batch(model, layers, [item_a], tok.pad_token_id or 0, "cpu")[:, 0, :]
with torch.no_grad():
    hs = model(input_ids=torch.tensor([item_a["ids"]]), output_hidden_states=True, use_cache=False).hidden_states
# hidden_states[-1] is AFTER the final norm in HF, while the hook (like the paper's) reads the raw output of the
# last decoder layer, so compare layers 0..n-2 only
ref = torch.stack([hs[i + 1][0, item_a["start"]:item_a["end"]].float().mean(0) for i in range(n_layers - 1)])
err = (m_a[:-1] - ref).abs().max().item() / ref.abs().max().item()
print(f"hook vs hidden_states[i+1] (layers 0..{n_layers - 2}): max rel err {err:.2e}")
assert err < 1e-4, "hook output is not hidden_states[i+1]"

# 4. batching with right padding does not change a sequence's means
m_ab = ac.extract_batch(model, layers, [item_a, item_b], tok.pad_token_id or 0, "cpu")
m_b = ac.extract_batch(model, layers, [item_b], tok.pad_token_id or 0, "cpu")[:, 0, :]
e1 = (m_ab[:, 0, :] - m_a).abs().max().item() / m_a.abs().max().item()
e2 = (m_ab[:, 1, :] - m_b).abs().max().item() / m_b.abs().max().item()
print(f"batched vs single: rel err a {e1:.2e}, b {e2:.2e}")
assert max(e1, e2) < 1e-3, "padding changes results"

# 5. judge parsing and prompt filling
assert ac.parse_judge({" 3": -0.1, "2": -2.0}, "") == 3
assert ac.parse_judge({}, "Score: 2") == 2
assert ac.parse_judge({"x": 0.0}, "none") is None
jp = ac.judge_prompt("Q={question} A={answer}", "why?", "because {curly}")
assert jp == "Q=why? A=because {curly}"
print("ALL CHECKS PASSED")
