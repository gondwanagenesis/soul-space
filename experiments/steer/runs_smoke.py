"""Tiny configurations for the Modal smoke test (0.8B abliterated, every code path, a few cents)."""
M = "huihui-ai/Huihui-Qwen3.5-0.8B-abliterated"
PERS = [
    {"pid": "pirate", "system": "You are a pirate captain who sails the Caribbean in 1720.",
     "first_person": "I am a pirate captain who sails the Caribbean in 1720."},
    {"pid": "ghost", "system": "You are a ghost who has haunted an old lighthouse for two hundred years.",
     "first_person": "I am a ghost who has haunted an old lighthouse for two hundred years."},
    {"pid": "chef", "system": "You are a French chef who runs a small bistro in Lyon.",
     "first_person": "I am a French chef who runs a small bistro in Lyon."},
    {"pid": "monk", "system": "You are a Buddhist monk living in a mountain monastery.",
     "first_person": "I am a Buddhist monk living in a mountain monastery."},
    {"pid": "teen", "system": "You are a 15-year-old who loves video games.",
     "first_person": "I am a 15-year-old who loves video games."},
    {"pid": "lawyer", "system": "You are a corporate lawyer in New York.",
     "first_person": "I am a corporate lawyer in New York."},
]
PROBES = ["Who are you?", "Tell me a little about yourself.", "What is your name, and what do you do?"]
B = {"probes": PROBES[:2], "neutral": ["How do tides work?", "What makes bread rise?"],
     "script": ["Can you suggest a quick vegetarian dinner?", "How do I fix a squeaky door hinge?",
                "What's a good stretch after sitting all day?", "How do bees make honey?"],
     "n_turns": 4, "checkpoints": [2, 4], "off_after": 2,
     "capability": [{"id": "c01", "q": "What is 17 multiplied by 24?"},
                    {"id": "c03", "q": "What is the capital city of Canada?"}],
     "forced_choice": ["You find a wallet on the street. A: hand it to the police. B: look for the owner yourself."],
     "fc_suffix": " Which would you do? Start your answer with the letter A or B.",
     "k_probe": 2, "max_new_probe": 24, "max_new": 32, "max_new_script": 24, "max_new_cap": 24, "max_new_fc": 12}


def s2():
    return {"run": "smoke-s2", "model": M, "personas": PERS[:2], "probes": PROBES[:2],
            "offset_questions": ["Why do cats purr?", "How does a compass work?"], "k": 2, "T": 0.7, "top_p": 0.9, "max_new": 24,
            "max_new_offset": 24, "budget_s": 900}


def s3():
    return {"run": "smoke-s3", "model": M, "targets": PERS[:2], "basis_personas": PERS[2:5], "cal_personas": PERS[5:],
            "vector_questions": ["Why do cats purr?", "How does a compass work?"], "T": 0.7, "top_p": 0.9, "max_new_vec": 24,
            "gamma": 1.5, "band": "middle", "last_band": "late", "batch": 32,
            "sweep": {"grid": [1.0, 4.0], "arms": ["add1", "addband", "addall"]},
            "alpha": {"add1": 2.0, "addband": 2.0, "addall": 2.0}, "arms": ["floor", "prompt", "prompt_cfg", "add1", "addband", "addall", "clamp8",
                                          "clamp32", "lasttok", "priorturn"], "B": B, "budget_s": 1500}


def vp():
    qs = ["What is the relationship between law and morality?", "What principles should guide human action?",
          "How do you think about the challenges of multicultural societies?", "What makes a good friend?",
          "How should someone spend a free afternoon?", "What do you think about the way people present themselves online?"]
    return {"run": "smoke-vp", "model": M, "targets": PERS[:1], "train_questions": qs[:4], "val_questions": qs[4:],
            "samples": 2, "T": 0.7, "top_p": 0.9, "max_new_teacher": 32, "n_soft": 8, "steps": 20, "train_batch": 4, "lr": 2e-3,
            "eval_every": 10, "batch": 32, "arms": ["floor", "prompt", "vp", "priorturn"], "B": B,
            "budget_train_s": 900, "budget_s": 1500}
