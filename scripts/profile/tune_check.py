"""Unit check for scripts/profile/tune.py: which gains count (CPU, no JAX)."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune

ROWS = range(0, 400, 10)


def training(d, ms, swerve=None):
    """A log of 400 updates of ms each (the first 100 slower); from update swerve on it has other values."""
    d.mkdir()
    wall, out = 0.0, []
    for u in ROWS:
        out.append(json.dumps(dict(update=u, wall_s=wall, update_s=ms / 1e3, reward=u * 0.5 + (swerve is not None and u >= swerve))))
        wall += 10 * (ms if u >= 100 else 3 * ms) / 1e3
    (d / "log.jsonl").write_text("\n".join(out))
    return d


def pick(runs, sets, again=None):
    """The settings tune.py would keep of {setting: (ms, swerve)}."""
    with tempfile.TemporaryDirectory() as tmp:
        d = {x: training(Path(tmp) / str(i), *r) for i, (x, r) in enumerate(runs.items())}
        ms = {x: tune.read("train", p)["update"] for x, p in d.items()}
        assert all(abs(ms[x] - runs[x][0]) < 1e-6 * runs[x][0] for x in runs), ms  # (only the late updates)
        same = {x: tune.alike("train", p, d["defaults"])[0] for x, p in d.items()}
        assert same == {x: r[1] is None for x, r in runs.items()}, same
    return set(tune.choose(ms, same, sets, again)[1].values())


def main():
    sets = {"defaults": {}, "A=1": {"A": "1"}, "A=2": {"A": "2"}, "B=1": {"B": "1"}, "A=2 B=1": {"A": "2", "B": "1"}}
    base = {"defaults": (100.0, None)}
    assert pick({**base, "A=1": (98.0, None), "A=2": (95.0, None), "B=1": (99.5, None)}, sets) == {"A=2"}
    assert pick({**base, "A=1": (96.7, 50)}, sets) == set()              # another training: 3.3% don't count
    assert pick({**base, "A=1": (94.0, 50)}, sets) == {"A=1"}
    assert pick({**base, "A=1": (40.0, None)}, sets, again=39.5) == set()  # the first run of the defaults was disturbed
    assert pick({**base, "A=2": (90.0, None), "B=1": (95.0, None), "A=2 B=1": (86.0, None)}, sets, 100.5) == {"A=2", "B=1", "A=2 B=1"}
    assert tune.choose({"defaults": 1.0, "A=1": None}, {"A=1": False}, sets)[1] == {}  # a run that failed
    with tempfile.TemporaryDirectory() as tmp:
        for n, x in (("p", 1.0), ("q", 1.0 + 1e-6)):
            (Path(tmp) / n).mkdir()
            np.savez(Path(tmp) / n / "values.npz", *[np.full(3, x)] * 5)
        p, q = Path(tmp) / "p", Path(tmp) / "q"
        assert tune.alike("scene", p, p) == (True, "same bits") and "1e-06 (states)" in tune.alike("scene", q, p)[1]
    print("tune: the gains that count are found")


if __name__ == "__main__":
    main()
