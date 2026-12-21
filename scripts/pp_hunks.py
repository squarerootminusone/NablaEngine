"""pp_hunks.py BASE_PP HEAD_PP TOKENS [--max N]: what changed in the code the compiler sees, for a change that is meant
to keep the machine code (dead code folded, a constant inlined). BASE_PP / HEAD_PP: source_matrix.py pp outputs (the
work dir's pp_base.json / pp_head.json of source_check.py) made with $SRCMATRIX_TOKENS=TOKENS, so each preprocessed unit's
tokens are in TOKENS/<its hash>. Every unit that differs is diffed by tokens; the distinct hunks (removed => added) are
counted over units. Review the list: each hunk should be one of the change's intended folds."""
import argparse
import collections
import difflib
import json
import zlib
from pathlib import Path


def tokens(d, h):
    """The unit's tokens as statement chunks (split after ; { }): few, mostly distinct elements for the diff."""
    f = Path(d) / h
    if not f.exists():
        return None
    out, cur = [], []
    for t in zlib.decompress(f.read_bytes()).decode().split("\x00"):
        cur.append(t)
        if t in (";", "{", "}"):
            out.append(" ".join(cur))
            cur = []
    return out + ([" ".join(cur)] if cur else [])


def _diff(args):
    """The hunks (removed, added) of one (base, head) unit pair; None without token files. GNU diff (Myers) on the
    statement chunks, one per line: difflib was far too slow on whole units with hunks all over them."""
    import subprocess
    import tempfile
    d, ha, hb, width = args
    ta, tb = tokens(d, ha), tokens(d, hb)
    if ta is None or tb is None:
        return None
    with tempfile.TemporaryDirectory() as t:
        fa, fb = Path(t) / "a", Path(t) / "b"
        fa.write_text("\n".join(x.replace("\n", " ") for x in ta) + "\n")
        fb.write_text("\n".join(x.replace("\n", " ") for x in tb) + "\n")
        r = subprocess.run(["diff", "--minimal", str(fa), str(fb)], capture_output=True, text=True)
    out, rem, add = [], [], []
    for ln in r.stdout.splitlines() + ["@"]:
        if ln.startswith("< "):
            rem.append(ln[2:])
        elif ln.startswith("> "):
            add.append(ln[2:])
        elif ln == "---":
            continue
        else:
            if rem or add:
                out.append((" | ".join(rem)[:width], " | ".join(add)[:width]))
            rem, add = [], []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("tokens")
    ap.add_argument("--max", type=int, default=60)
    ap.add_argument("--width", type=int, default=240)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--per-group", type=int, default=0, help="K > 0: at most K unit pairs per (model, unit name)")
    a = ap.parse_args()
    A, B = json.loads(Path(a.base).read_text()), json.loads(Path(a.head).read_text())
    hunks, units, missing, pairs = collections.Counter(), collections.defaultdict(set), 0, {}
    for cid in sorted(set(A) & set(B)):
        pa, pb = A[cid].get("pp", {}), B[cid].get("pp", {})
        for n in sorted(set(pa) & set(pb)):
            for pas in sorted(set(pa[n] or {}) & set(pb[n] or {})):
                ha, hb = pa[n][pas], pb[n][pas]
                if ha != hb and not str(ha).startswith("cpp-error") and not str(hb).startswith("cpp-error"):
                    pairs.setdefault((ha, hb), []).append(f"{cid} {n} {pas}")
    from concurrent.futures import ProcessPoolExecutor
    items = list(pairs.items())
    if a.per_group:  # at most K pairs per (model, unit): the hunk kinds repeat over a model's knob cases
        seen, keep = collections.Counter(), []
        for (ha, hb), where in sorted(items, key=lambda x: -len(x[1])):
            g = {(w.split("|")[0], w.split()[1]) for w in where}
            if any(seen[k] < a.per_group for k in g):
                keep.append(((ha, hb), where))
                for k in g:
                    seen[k] += 1
        print(f"--per-group {a.per_group}: {len(keep)} of {len(items)} unit pairs diffed")
        items = keep
    with ProcessPoolExecutor(a.jobs) as ex:
        for ((ha, hb), where), ks in zip(items, ex.map(_diff, [(a.tokens, ha, hb, a.width) for (ha, hb), _ in items],
                                                      chunksize=8)):
            if ks is None:
                missing += len(where)
                continue
            for k in ks:
                hunks[k] += len(where)
                units[k].add(where[0])
    print(f"{len(pairs)} distinct (base, head) unit pairs, {sum(map(len, pairs.values()))} unit passes differing, "
          f"{missing} without token files; {len(hunks)} distinct hunks")
    for (r, s), c in hunks.most_common(a.max):
        print(f"\n[{c}] e.g. {sorted(units[(r, s)])[0]}\n  - {r}\n  + {s}")


if __name__ == "__main__":
    main()
