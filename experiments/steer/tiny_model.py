"""Build a tiny random-weight Qwen 3.5 text model (real tokenizer) for fast CPU tests of code paths. Its replies are
noise; only shapes, positions, hooks, batching and file formats are exercised. Correctness against a real model is
checked in test_local.py.

    python tiny_model.py <out_dir>
"""
import glob, os, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen3_5 import Qwen3_5TextConfig


def build(out_dir, source="Qwen/Qwen3.5-0.8B"):
    snap = sorted(glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--" + source.replace("/", "--") + "/snapshots/*")))[-1]
    tok = AutoTokenizer.from_pretrained(snap)
    cfg = Qwen3_5TextConfig(
        vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_value_head_dim=16, full_attention_interval=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"] * 2, tie_word_embeddings=True,
        eos_token_id=248044,
        rope_parameters={"mrope_interleaved": True, "mrope_section": [1, 1, 0], "rope_type": "default",
                         "rope_theta": 10000.0, "partial_rotary_factor": 0.25})
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(type(model).__name__, sum(p.numel() for p in model.parameters()) / 1e6, "M params ->", out_dir)


if __name__ == "__main__":
    build(sys.argv[1])
