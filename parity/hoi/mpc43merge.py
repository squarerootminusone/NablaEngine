"""Merge hoi.mpc43 runs: per world, keep the better plan of the first pass and later passes (held beats not held, then
the lower end error of the MuJoCo C replay), and write the first pass's batch files with those worlds replaced to OUT.

  python -m hoi.mpc43merge OUT FIRST [LATER ...]    (directories of *.mpc.json / *.ctrl.npy)"""
import json
import sys
from pathlib import Path

import numpy as np


def load(d):
    """{(scene, world): (judge row, controls (T, nu), source file)} of one directory."""
    out = {}
    for f in sorted(Path(d).glob("*.mpc.json")):
        r = json.loads(f.read_text())
        C = np.load(f.with_name(f.name.replace(".mpc.json", ".ctrl.npy")))
        for i, x in enumerate(r["planned"]):
            out[(r["scene"], x["world"])] = (x, C[:, i], f.name)
    return out


def better(a, b):
    return (a["held"], -a["end_err"]) > (b["held"], -b["end_err"])


def main():
    out, first, later = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    cand = [load(d) for d in later]
    changed = []
    for f in sorted(first.glob("*.mpc.json")):
        r = json.loads(f.read_text())
        C = np.load(f.with_name(f.name.replace(".mpc.json", ".ctrl.npy")))
        src = [str(first)] * len(r["worlds"])
        for i, x in enumerate(r["planned"]):
            for d, c in zip(later, cand):
                y = c.get((r["scene"], x["world"]))
                if y and better(y[0], r["planned"][i]):
                    r["planned"][i], C[:, i], src[i] = y[0], y[1], f"{d}/{y[2]}"
            if src[i] != str(first):
                changed.append((r["scene"], x["world"], src[i], r["planned"][i]["held"], r["planned"][i]["end_err"]))
        r["merged_from"] = src
        np.save(out / f.name.replace(".mpc.json", ".ctrl.npy"), C)
        (out / f.name).write_text(json.dumps(r, indent=1))
    for c in changed:
        print("replaced", *c)
    print(f"{len(changed)} worlds replaced")


if __name__ == "__main__":
    main()
