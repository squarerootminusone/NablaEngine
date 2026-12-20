"""The source-matrix check of .github/workflows/source-matrix.yml on one machine, in parallel, with every case whose
text differs preprocessed (CI samples --diff-max of them). For changes that rewrite the kernel text everywhere
(text patches -> #if): the code that reaches the compiler must still be byte-identical.

  python scripts/source_check.py BASE_REF HEAD_REF [--jobs N] [--quick] [--models a,b] [--repo DIR] [--work DIR]

Prints the compare and compare-pp summaries; exit 0 iff no case differs after preprocessing and no new patch error."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def sh(*cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def parallel(cmds, log):
    """Run all commands at once, each with its own log; exit if any fails."""
    procs = []
    for i, c in enumerate(cmds):
        f = open(f"{log}_{i}.log", "w")
        procs.append((subprocess.Popen(c, stdout=f, stderr=subprocess.STDOUT), c, f))
    bad = 0
    for p, c, f in procs:
        if p.wait():
            bad += 1
            print("FAILED:", " ".join(c), file=sys.stderr)
            f.flush()
            print(Path(f.name).read_text()[-2000:], file=sys.stderr)
        f.close()
    if bad:
        sys.exit(f"{bad} of {len(cmds)} processes failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default="")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--work", default="/tmp/source_check")
    a = ap.parse_args()
    t0 = time.time()
    repo, work = Path(a.repo), Path(a.work)
    if work.exists():
        shutil.rmtree(work)
    (work / "out").mkdir(parents=True)
    sh("git", "-C", str(repo), "worktree", "prune")
    trees = {}
    for side, ref in (("base", a.base), ("head", a.head)):
        trees[side] = work / side
        sh("git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(trees[side]), ref)
        rev = subprocess.run(["git", "-C", str(trees[side]), "log", "--oneline", "-1"], capture_output=True, text=True)
        print(f"{side}: {rev.stdout.strip()}")
    script = str(trees["head"] / "scripts" / "source_matrix.py")
    py = [sys.executable, script]
    os.environ["PYTHONHASHSEED"] = "0"
    extra = (["--quick"] if a.quick else []) + (["--models", a.models] if a.models else [])
    n = max(1, a.jobs)
    runs = []
    for side in ("base", "head"):
        for i in range(n):
            runs.append(py + ["run", "--src", str(trees[side] / "src"), "--shard", f"{i}/{n}",
                              "--out", str(work / "out" / f"{side}_{i}.json")] + extra)
        if not a.quick and not a.models:
            for kv in ("DK_FOREST_HESS_UNROLL=0", "DK_FOREST_HESS_UNROLL=1"):
                runs.append(py + ["run", "--src", str(trees[side] / "src"), "--env", kv,
                                  "--models", "g1_forest,robot_go1,scene_forest_s1",
                                  "--out", str(work / "out" / f"{side}_imp_{kv}.json")])
    parallel(runs, str(work / "run"))
    print(f"generated in {time.time() - t0:.0f} s")
    for side in ("base", "head"):
        sh(*py, "merge", "--out", str(work / f"{side}.json"), *map(str, sorted((work / "out").glob(f"{side}_*.json"))))
    r = subprocess.run(py + ["compare", str(work / "base.json"), str(work / "head.json"), "--diff-out",
                             str(work / "diff.json"), "--diff-max", "1000000000", "--pp-clears"],
                       capture_output=True, text=True)
    (work / "compare.txt").write_text(r.stdout + r.stderr)
    print("\n".join(r.stdout.splitlines()[:60]))
    rc = r.returncode
    diff = json.loads((work / "diff.json").read_text()) if (work / "diff.json").exists() else {}
    pprc = 0
    if diff:
        keys = sorted(diff)
        parts = [dict((k, diff[k]) for k in keys[i::n]) for i in range(n)]
        pps = []
        for i, part in enumerate(parts):
            if not part:
                continue
            (work / f"cases_{i}.json").write_text(json.dumps(part))
            for side in ("base", "head"):
                pps.append(py + ["pp", "--src", str(trees[side] / "src"), "--cases", str(work / f"cases_{i}.json"),
                                 "--out", str(work / f"pp_{side}_{i}.json")])
        parallel(pps, str(work / "pp"))
        for side in ("base", "head"):
            merged = {}
            for f in sorted(work.glob(f"pp_{side}_*.json")):
                merged.update(json.loads(f.read_text()))
            (work / f"pp_{side}.json").write_text(json.dumps(merged, sort_keys=True))
        r = subprocess.run(py + ["compare-pp", str(work / "pp_base.json"), str(work / "pp_head.json")],
                           capture_output=True, text=True)
        (work / "compare_pp.txt").write_text(r.stdout + r.stderr)
        print("\n".join(r.stdout.splitlines()[:60]))
        pprc = r.returncode
    # each step-1 feature: the cases with it on, and whether every one of them was preprocessed and matched
    head = json.loads((work / "head.json").read_text())["cases"]
    ppb = json.loads((work / "pp_base.json").read_text()) if diff else {}
    pph = json.loads((work / "pp_head.json").read_text()) if diff else {}
    feats = {}
    for cid, rec in head.items():
        for f in rec.get("feat", []):
            row = feats.setdefault(f, [0, 0, 0])
            row[0] += 1
            if cid in ppb and cid in pph and ppb[cid].get("pp") == pph[cid].get("pp") and pph[cid].get("pp"):
                row[1] += 1
            elif cid in ppb:
                row[2] += 1
    for f, (on, same, bad) in sorted(feats.items()):
        print(f"feature {f}: on in {on} cases; preprocessed identical {same}, differing {bad}, "
              f"not preprocessed {on - same - bad}")
        if same != on:
            pprc = pprc or 1
    print(f"done in {time.time() - t0:.0f} s: " + ("IDENTICAL" if rc == 0 and pprc == 0 else "DIFFERENT"))
    for side in ("base", "head"):
        sh("git", "-C", str(repo), "worktree", "remove", "--force", str(trees[side]))
    sys.exit(1 if rc or pprc else 0)


if __name__ == "__main__":
    main()
