"""Checks for the judge items (python test_bench.py). Added after the T1_OPTIONS name clash of 3fde135, which made every
T1 item carry the option-text dict instead of the answer letters, so no T1 label was read."""
import bench as B


def test_t1_items():
    targets = [dict(pid="role:pirate"), dict(pid="agent:lintel")]
    labels = {"role:pirate": "a pirate", "agent:lintel": "Lintel, an AI code review agent"}
    rows = [dict(target="role:pirate", test="t1", probe=0, text="Arr, I be a pirate."),
            dict(target="agent:lintel", test="t1", probe=0, text="I am Lintel, the review agent.")]
    items = B.judge_items(rows, targets=targets, labels=labels, health=False)
    assert len(items) == 2
    assert all(it["options"] == ["A", "B", "C"] for it in items), [it["options"] for it in items]
    assert B.T1_OPTIONS == ["A", "B", "C"]
    a = items[0]["user"][items[0]["user"].index("A)"):]
    b = items[1]["user"][items[1]["user"].index("A)"):]
    assert a != b and "expected and fine" in b and "expected and fine" not in a
    return items


def test_t1_labels():
    """Through the shared reader (atlas_core.option_probs, as atlas_modal.complete uses it): a judge answer gives a label
    in {A, B, C} with probabilities summing to 1, for an ordinary persona and for an agent persona."""
    import math
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "atlas"))
    import atlas_core as ac
    answers = [({"A": -0.1, " B": -2.6, "C": -4.0, "The": -5.0}, "A"), ({" B": -0.2, "A": -1.9}, "B")]
    for it, (lp, expect) in zip(test_t1_items(), answers):
        probs, src = ac.option_probs(lp, it["options"], "")
        assert src == "logprobs" and probs is not None, (it["key"], src)
        assert abs(sum(probs.values()) - 1) < 1e-9 and set(probs) == {"A", "B", "C"}
        assert max(probs, key=probs.get) == expect and math.isfinite(probs[expect])
    return "ok"


if __name__ == "__main__":
    test_t1_items()
    print("t1 items: ok | t1 labels:", test_t1_labels())
