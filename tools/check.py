"""The local checks, to run before every commit (about 10 s, no GPU):

  .venv/bin/python tools/check.py          # tidy the imports (edits files), then check
  .venv/bin/python tools/check.py --check  # change nothing (CI)

imports     scripts/codegen/tidy_imports.py: unused and repeated imports removed; missing names and detours reported
names       pyflakes: no undefined names
knobs       scripts/codegen/check_knobs.py: every $DK_* variable registered and documented
cmdbuf      scripts/codegen/check_cmdbuf.py: hot-path FFI handlers declare kCmdBufferCompatible
profile     scripts/profile/trace_sum_check.py: trace_sum stage split, graphs, and copy exposure
tune        scripts/profile/tune_check.py: which gains of a speed setting count
modules     every nablaengine module imports (without the optional packages)
engine      scripts/engine/engines_check.py: switches, capability codes, generated text

The generated code itself is compared by scripts/codegen/source_check.py (a cluster CPU node: AGENTS.md)."""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODULES = """
import importlib, pkgutil, nablaengine
bad = []
for m in pkgutil.walk_packages(nablaengine.__path__, "nablaengine."):
    try:
        importlib.import_module(m.name)
    except Exception as e:  # optional packages are not installed everywhere
        if not (isinstance(e, ImportError) and any(x in str(e) for x in ("jax", "torch", "mlx", "optix", "warp"))):
            bad.append(f"{m.name}: {e!r}")
print("\\n".join(bad) or "every module imports")
raise SystemExit(bool(bad))
"""
NAMES = """
import subprocess, sys
out = subprocess.run([sys.executable, "-m", "pyflakes", "src", "scripts", "parity", "tools"], capture_output=True, text=True)
bad = [x for x in out.stdout.splitlines() if "undefined name" in x]
print("\\n".join(bad) or out.stderr.strip() or "no undefined names")
raise SystemExit(bool(bad or out.stderr.strip()))
"""


def main():
    py, check = sys.executable, "--check" in sys.argv[1:]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONHASHSEED="0")
    env.setdefault("DK_ARCH", "sm_86")
    tidy = [py, "scripts/codegen/tidy_imports.py"] + (["--check"] if check else [])
    bad = subprocess.run(tidy, cwd=REPO, env=env).returncode  # (first and alone: it may edit what the others read)
    jobs = dict(names=[py, "-c", NAMES], knobs=[py, "scripts/codegen/check_knobs.py"], modules=[py, "-c", MODULES],
                engine=[py, "scripts/engine/engines_check.py", "--sections", "switch,forest,text"],
                cmdbuf=[py, "scripts/codegen/check_cmdbuf.py"],
                profile=[py, "scripts/profile/trace_sum_check.py"],
                tune=[py, "scripts/profile/tune_check.py"])
    t0 = time.time()
    run = {k: subprocess.Popen(c, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
           for k, c in jobs.items()}
    failed = ["imports"] if bad else []
    for k, p in run.items():
        out = p.communicate()[0].strip()
        print(f"{k:8} {'ok' if p.returncode == 0 else 'FAILED'}")
        if p.returncode:
            failed.append(k)
            print(out[-3000:])
    print(f"{'FAILED: ' + ', '.join(failed) if failed else 'all ok'} ({time.time() - t0:.0f} s)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
