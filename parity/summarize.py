"""Summary of one parity run: per step, how many scenes match MuJoCo C (validate) or pass the gradient check.

  python summarize.py OUT_DIR [PARITY_SHA]   # OUT_DIR = $P/out/<sha12>-fp1-w16/<mode>; writes OUT_DIR/summary.json

Run it in the chain's environment (it reads the scene registry to know which scenes are still missing).
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

from hoi import scenes
from subset import install


def _anon(v):
    """A recorded environment value with the user's own paths written as $SCRATCH / $HOME (no user names in results)."""
    for k in ("SCRATCH", "HOME"):
        p = os.environ.get(k)
        if p and len(p) > 1:
            v = v.replace(p, "$" + k)
    return v

install()


def main():
    out = Path(sys.argv[1])
    mode = out.name
    run = out.parent.name                                   # <sha12>-fp<0|1>-w<worlds>[-q<K>]
    steps = {}
    for d in sorted(out.glob("stage*"), key=lambda p: int(p.name[5:])):
        st = int(d.name[5:])
        names = scenes.names(st)
        rows = []
        for n in names:
            f = d / (f"{n}.grad.json" if mode == "gradcheck" else f"{n}.json")
            if not f.exists():
                rows.append(dict(scene=n, done=False))
                continue
            r = json.loads(f.read_text())
            row = dict(scene=n, done=True, passed=bool(r.get("passed")), error=bool(r.get("error")))
            if mode == "validate":
                row["verdict"] = r.get("verdict")
                row["seconds"] = r.get("seconds")
            else:
                row["cosine"] = {k: b.get("cosine") for k, b in (r.get("blocks") or {}).items()}
            rows.append(row)
        done = [r for r in rows if r["done"]]
        steps[st] = dict(scenes=len(names), done=len(done), passed=sum(r["passed"] for r in done),
                         verdicts=dict(Counter(r.get("verdict") or ("pass" if r["passed"] else "fail") for r in done)),
                         rows=rows)
    sha, fp, w = run.split("-")[:3]
    if not sha or not fp.startswith("fp") or not w.startswith("w"):
        raise SystemExit(f"summarize.py: invalid run directory name {run!r} (expected <sha>-fp<0|1>-w<worlds>)")
    res = dict(subset=int(os.environ.get("PARITY_SUBSET") or 1), engine=sha, parity=sys.argv[2] if len(sys.argv) > 2 else sha, fp64=fp == "fp1", worlds=int(w[1:]), mode=mode, cluster=os.environ.get("PARITY_CLUSTER", "local"), steps=steps,
               flags={k: _anon(v) for k, v in os.environ.items() if k.startswith("DK_")})
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    tot = sum(s["scenes"] for s in steps.values())
    done = sum(s["done"] for s in steps.values())
    ok = sum(s["passed"] for s in steps.values())
    for st, s in steps.items():
        print(f"step {st:2d}: {s['passed']}/{s['done']} pass, {s['scenes'] - s['done']} missing  {s['verdicts']}")
    print(f"{run} {mode}: {ok}/{done} pass, {tot - done} of {tot} scenes missing")


if __name__ == "__main__":
    main()
