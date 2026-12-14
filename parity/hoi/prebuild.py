"""Compile the engine programs of scenes on a machine without a GPU (a CPU cluster), for a GPU machine to load later.

Nearly all of a scene's wall time is compiling its generated CUDA program; the GPU work is seconds. The engine keeps
each compiled program in a cache ($DK_CACHE_DIR), under a key made of the program text, the compiler and the target
GPU. With DK_ARCH set to the GPU machine's architecture (sm_120 for Lyra's RTX PRO 6000) the same build runs here: it
ends with an error when it tries to load the library, after the library is in the cache. Copy the new files into the
GPU machine's cache and its runs start from a cache hit.

    python -m hoi.prebuild --stage 2 --kind grad --jobs 24 --out ../out/prebuild
    python -m hoi.prebuild --scene s2_table_rock --kind validate      # prints the cache key: compare across machines

kind validate: the forward's variant only (hoi.validate). kind grad: also the adjoint hoi.gradcheck uses."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def build(name, kind):
    import mujoco
    from nablaengine import jax_ffi

    from . import scenes
    from .engine import engine_model, narrow_variants, scene_kw
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    narrow_variants([(1, 0)] if kind == "grad" else None)
    got = []
    orig = jax_ffi._build

    def spy(*a, **k):
        r = orig(*a, **k)
        got.append(r)
        return r

    jax_ffi._build = spy
    t0 = time.time()
    err = None
    try:
        jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc))
    except Exception as e:   # no GPU here: the library is already in the cache when loading it fails
        err = repr(e)[:300]
    if not got:
        raise RuntimeError(f"{name}: the build did not run: {err}")
    path, built, key = got[0]
    return dict(scene=name, kind=kind, file=Path(path).name, key=key, built=bool(built), seconds=round(time.time() - t0, 1),
                load_error=err)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--stage", type=int)
    p.add_argument("--kind", choices=["validate", "grad"], default="validate")
    p.add_argument("--match", default="")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--reverse", action="store_true", help="last scene first")
    p.add_argument("--out")
    a = p.parse_args()
    if a.scene:
        print("PREBUILD " + json.dumps(build(a.scene, a.kind)), flush=True)
        return
    from . import pool, scenes
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def work(n):
        f = out / f"{n}.{a.kind}.json"
        if f.exists():
            return json.loads(f.read_text())
        pr = subprocess.run([sys.executable, "-m", "hoi.prebuild", "--scene", n, "--kind", a.kind], capture_output=True,
                            text=True)
        hit = [l for l in pr.stdout.splitlines() if l.startswith("PREBUILD ")]
        if pr.returncode or not hit:
            return dict(scene=n, kind=a.kind, error=(pr.stderr.strip().splitlines() or ["?"])[-1][:300])
        f.write_text(hit[-1][9:])
        return json.loads(hit[-1][9:])

    rows = []
    order = [n for n in scenes.names(a.stage) if a.match in n]
    for n, r in pool.run_all(order[::-1] if a.reverse else order, work, a.jobs):
        rows.append(r)
        print(f"{n:30s} " + (f"ERROR {r['error']}" if "error" in r else f"{r['file']} built {r['built']} {r['seconds']} s"),
              flush=True)
    print(f"{sum('error' not in r for r in rows)} of {len(rows)} built", flush=True)


if __name__ == "__main__":
    main()
