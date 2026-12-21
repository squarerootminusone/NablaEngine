"""Bit-for-bit comparison of two parity chain output folders (out/<sha>-fp<k>-w<n>[-q<k>][-<tag>]/<mode>), scene by
scene: every array of the scene's .npz and every number of its .json except timings and build provenance. For an
engine switch that should not change results (a register cap, a launch shape), run the chain with and without it and
expect every scene common to both folders to be identical.

  python bitcmp.py A_DIR B_DIR [--quiet]       exit status 0 only if every common scene is identical
"""
import json
import sys
from pathlib import Path

import numpy as np

SKIP = {"seconds", "engine_source", "engine", "flags", "cache", "built", "host", "date", "time", "job"}


def walk(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            if k in SKIP or "second" in k or k.endswith("_s") or "time" in k:
                continue
            yield from walk(v, f"{path}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, x


def same(x, y):
    """Equal JSON leaves, NaN equal to NaN (a field that is NaN in both runs is the same result)."""
    if isinstance(x, float) and isinstance(y, float) and x != x and y != y:
        return True
    return x == y


def same_npz(a, b):
    A, B = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
    diff = []
    for k in sorted(set(A.files) | set(B.files)):
        if k not in A.files or k not in B.files:
            diff.append(f"{k}: missing in one")
            continue
        x, y = A[k], B[k]
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            d = ""
            if x.shape == y.shape and np.issubdtype(x.dtype, np.number):
                d = f" max|diff| {float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))):.3e}"
            diff.append(f"{k}{d}")
    return diff


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    quiet = "--quiet" in sys.argv
    sa = {p.relative_to(a).with_suffix(""): p for p in a.glob("stage*/*.json")}
    sb = {p.relative_to(b).with_suffix(""): p for p in b.glob("stage*/*.json")}
    common = sorted(set(sa) & set(sb))
    bad = 0
    for s in common:
        ja, jb = json.loads(sa[s].read_text()), json.loads(sb[s].read_text())
        da, db = dict(walk(ja)), dict(walk(jb))
        jd = [k for k in sorted(set(da) | set(db)) if not same(da.get(k), db.get(k))]
        na, nb = sa[s].with_suffix(".npz"), sb[s].with_suffix(".npz")
        nd = same_npz(na, nb) if na.exists() and nb.exists() else ([] if not na.exists() and not nb.exists() else ["npz missing in one"])
        if jd or nd:
            bad += 1
            print(f"DIFFERENT {s}: json {jd[:4]}{' ...' if len(jd) > 4 else ''} npz {nd[:4]}")
        elif not quiet:
            print(f"identical {s} (verdict {ja.get('verdict')})")
    print(f"{len(common)} common scenes ({len(sa)} in A, {len(sb)} in B), {len(common) - bad} identical, {bad} different")
    sys.exit(0 if bad == 0 and common else 1)


if __name__ == "__main__":
    main()
