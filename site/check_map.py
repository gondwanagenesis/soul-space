"""Validate the map data files written by build_map.py."""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "public", "data")


def load_json(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return json.load(f)


def main():
    points = load_json("points.json")
    n = points["n"]
    assert points["ids"] and len(points["ids"]) == n
    assert len(points["names"]) == n
    assert len(points["src"]) == n
    assert len(points["stab"]) == n
    assert len(points["pc_var"]) == 10

    coords = np.fromfile(os.path.join(DATA, "coords.f32"), dtype="<f4")
    assert coords.size == n * 10, coords.size
    coords = coords.reshape(n, 10)
    assert np.isfinite(coords).all()

    for m in ("2b", "4b"):
        c = np.fromfile(os.path.join(DATA, f"coords_{m}.f32"), dtype="<f4")
        assert c.size == n * 3, (m, c.size)
        assert np.isfinite(c.reshape(n, 3)).all()

    nn = np.fromfile(os.path.join(DATA, "nn.u16"), dtype="<u2").reshape(n, 10)
    assert nn.max() < n
    rows = np.arange(n)[:, None]
    assert (nn != rows).all()

    cards = {}
    for path in sorted(glob.glob(os.path.join(DATA, "cards", "*.json"))):
        with open(path, encoding="utf-8") as f:
            shard = json.load(f)
        for key, card in shard.items():
            i = int(key)
            assert 0 <= i < n, key
            assert card["pid"] == points["ids"][i]
            cards[i] = card
    assert len(cards) == n, len(cards)
    for card in cards.values():
        if card["source"] == "people":
            assert "prompt" not in card

    stab = np.array(points["stab"])
    default_i = points["ids"].index("default")
    assert int(np.median(stab)) == 1, np.median(stab)
    zeros = np.where(stab == 0)[0]
    assert len(zeros) == 1 and zeros[0] == default_i, zeros

    print("MAP OK")


if __name__ == "__main__":
    main()
