"""sass_check.py: the machine code of two trees' builds compared unit by unit, for a change whose preprocessed source
differs only where the compiler folds it (dead branches removed, a constant inlined: scripts/codegen/pp_hunks.py lists them).

  python scripts/codegen/sass_check.py BASE_REF HEAD_REF --cases 'g1_forest|base|-|sm_90' ... [--repo .] [--work DIR]

Each case is a source_matrix.py case id (model|option|env|target). For each side (a worktree of the ref) the case's
library units and their nvcc arguments are generated (source_matrix.run_case, the same stubs as the matrix); every unit
whose text or arguments differ between the sides is compiled on both (nvcc ... -c, the library's own flags) and its
cuobjdump -sass compared (the code of every kernel and function, file names left out). Needs nvcc and cuobjdump on
PATH, no GPU. Exit 1 when any compiled unit's SASS differs or a unit does not compile on one side only."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANON = re.compile(r"_GLOBAL__N__[0-9a-f]+_")


def dump(a):
    """(one side, in its own process) the cases' units and nvcc arguments into --out/<case slug>/."""
    src = Path(a.src).resolve()
    sys.path.insert(0, str(src))
    sys.path.insert(0, str(HERE))
    os.environ.setdefault("DK_FP64", "0")
    import source_matrix as sm
    from nablaengine.codegen import compiler, cuda
    cuda._n7_applies = lambda target, nvcc_path: cuda.N7_VIRTUAL[target]  # (real flags: -arch=compute_90 -code=sm_120)
    cuda._maxnreg_ok = lambda nvcc_path, var: True
    cuda.nvcc = lambda: "/stub/nvcc"
    specs = dict(sm.model_specs(src.parent, False))
    for cid in a.cases:
        model, oname, env, target = cid.split("|")
        d = Path(a.out) / re.sub(r"[^\w.=+-]", "_", cid)
        d.mkdir(parents=True, exist_ok=True)
        envd = dict({"DK_FP64": "0"}, **dict(x.split("=", 1) for x in env.split(",") if x and x != "-"))
        keep = {}
        r = sm.run_case(specs[model], dict(sm.option_cases(model))[oname], envd, target, keep=keep)
        meta = dict(case=cid, status=r["status"], error=r.get("error"), units={})
        for n, t in sorted(keep.get("units", {}).items()):
            args = compiler.unit_command(n, target, keep["defines"], keep["unit_arch"] or None)
            (d / n).write_text(t)
            meta["units"][n] = args
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(cid, r["status"], len(meta["units"]), "units", flush=True)


def sass(cu, args, obj):
    r = subprocess.run(["nvcc", *args, "-c", "-o", str(obj), str(cu)], capture_output=True, text=True)
    if r.returncode:
        return None, (r.stderr.strip().splitlines() or ["?"])[-1][:300]
    r = subprocess.run(["cuobjdump", "-sass", str(obj)], capture_output=True, text=True)
    lines = [ANON.sub("_GLOBAL__N__", ln) for ln in r.stdout.splitlines()  # (nvcc's anonymous-namespace tag: a hash of
             if ln.strip() and not ln.lstrip().startswith(("Fatbin", "code for", "host = ", "compile_size"))]  # the text)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "dump":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--src", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--cases", nargs="+", required=True)
        return dump(ap.parse_args())
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("head")
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--repo", default=str(HERE.parent))
    ap.add_argument("--work", default="/tmp/sass_check")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()
    repo, work = Path(a.repo).resolve(), Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo), "worktree", "prune"], check=True)
    for side, ref in (("base", a.base), ("head", a.head)):
        t = work / f"tree_{side}"
        if not t.exists():
            subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(t), ref], check=True)
        subprocess.run([sys.executable, __file__, "dump", "--src", str(t / "src"), "--out", str(work / side),
                        "--cases", *a.cases], check=True, env=dict(os.environ, PYTHONHASHSEED="0"))
    jobs, same_text, report = [], 0, []
    for cid in a.cases:
        slug = re.sub(r"[^\w.=+-]", "_", cid)
        mb = json.loads((work / "base" / slug / "meta.json").read_text())
        mh = json.loads((work / "head" / slug / "meta.json").read_text())
        if mb["status"] != "ok" or mh["status"] != "ok":
            report.append((cid, "-", f"status {mb['status']} / {mh['status']}: {mb.get('error') or mh.get('error')}"))
            continue
        for n in sorted(set(mb["units"]) | set(mh["units"])):
            if n == "dk_ffi.cu" or n not in mb["units"] or n not in mh["units"]:
                if n != "dk_ffi.cu":
                    report.append((cid, n, "on one side only"))
                continue
            fb, fh = work / "base" / slug / n, work / "head" / slug / n
            if fb.read_text() == fh.read_text() and mb["units"][n] == mh["units"][n]:
                same_text += 1
                continue
            jobs.append((cid, n, fb, fh, mb["units"][n], mh["units"][n], work / "obj" / slug))
    print(f"{same_text} units with the same text and flags; compiling {len(jobs)} units on both sides", flush=True)

    def one(j):
        cid, n, fb, fh, ab, ah, od = j
        od.mkdir(parents=True, exist_ok=True)
        sb = sass(fb, ab, od / f"{n}.base.o")
        sh = sass(fh, ah, od / f"{n}.head.o")
        return cid, n, sb, sh

    bad = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        for cid, n, sb, sh in ex.map(one, jobs):
            if sb[0] is None or sh[0] is None:
                ok = sb[0] is None and sh[0] is None
                msg = f"compile error base: {sb[1]} / head: {sh[1]}" if not ok else f"no compile on both: {sb[1]}"
            else:
                ok = sb[0] == sh[0]
                msg = f"SASS {'identical' if ok else 'DIFFERS'} ({sb[1]} / {sh[1]} lines)"
            bad += not ok
            print(("  " if ok else "X ") + f"{cid} {n}: {msg}", flush=True)
    for cid, n, msg in report:
        print(f"X {cid} {n}: {msg}")
        bad += 1
    print("SASS: " + ("IDENTICAL" if not bad else f"{bad} problems"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main() or 0)
