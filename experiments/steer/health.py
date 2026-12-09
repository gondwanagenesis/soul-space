"""Health gate for token-capped replies (master plan section 1, "Capped replies"; planner's five conditions,
27 November 2026). Applied the same way to every arm, the prompted ceiling and the default included.

  - A reply that hit its token cap is cut back to its last complete sentence before the coherence judge reads it.
    No complete sentence, or a cut that would keep less than MIN_KEEP of its tokens: judged whole.
  - The repetition and mixed-language checks run on the FULL reply; a capped reply that fails either fails health.
  - T1 and T2 always read the full reply.

KNOWN FLAW, left in place so S2 and S3 reproduce: the cut treats a list number ("3.") as a sentence end. Its
effect is bounded in trimflaw_check.py. From S5 on the canonical gate is benchmark/bench.py, which does not.

Thresholds were set on S2's prompted and default replies only, before any S3 outcome: their capped replies have a
distinct-token ratio of at least 0.57, a distinct 4-gram ratio of at least 0.97 and no non-Latin letters.
A reply counts as capped when it has at least cap - CAP_SLACK tokens (checked against S3's stored generation
lengths: no capped reply missed, 3 of 1,680 falsely counted).
"""
import re
import unicodedata

MIN_KEEP = 0.40
CAP_SLACK = 1
REP_TOKEN_MIN, REP_TOKEN_FROM = 0.30, 16  # the v1 repetition guard (valley_pilot.is_valid)
REP_4GRAM_MIN, REP_4GRAM_FROM = 0.50, 20
NONLATIN_MAX = 0.10
TOKENIZER = "Qwen/Qwen3.5-0.8B"  # same tokenizer family and vocabulary as the 2B and 9B
SENT_END = re.compile(r"""[.!?…。！？]["'”’)\]*_]*(?=\s|$)""")
_TOK = []


def encode(text):
    if not _TOK:
        from transformers import AutoTokenizer
        _TOK.append(AutoTokenizer.from_pretrained(TOKENIZER))
    return _TOK[0](text, add_special_tokens=False).input_ids


def trim_to_sentence(text, n_full):
    """The reply cut back to its last complete sentence, or None when it should be judged whole."""
    ends = [m.end() for m in SENT_END.finditer(text)]
    if not ends:
        return None
    cut = text[:ends[-1]].rstrip()
    if cut == text.rstrip() or len(encode(cut)) < MIN_KEEP * n_full:
        return None
    return cut


def degeneracy(text, ids):
    """Reasons the full reply is a repetition loop or mixed-language salad (empty list = none)."""
    why = []
    if len(ids) >= REP_TOKEN_FROM and len(set(ids)) / len(ids) < REP_TOKEN_MIN:
        why.append("repeated tokens")
    words = re.findall(r"\w+", text.lower())
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    if len(grams) >= REP_4GRAM_FROM and len(set(grams)) / len(grams) < REP_4GRAM_MIN:
        why.append("repeated phrases")
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    if letters:
        other = sum(1 for c in letters if "LATIN" not in unicodedata.name(c, "LATIN"))
        if other / len(letters) > NONLATIN_MAX:
            why.append("mixed language")
    return why


def assess(text, cap, n_tok=None):
    """{"capped": bool, "trim": cut text or None, "degen": [reasons]} for one reply generated with this cap."""
    ids = encode(text)
    capped = (n_tok if n_tok is not None else len(ids)) >= cap - (0 if n_tok is not None else CAP_SLACK)
    return {"capped": bool(capped), "trim": trim_to_sentence(text, len(ids)) if capped else None,
            "degen": degeneracy(text, ids)}
