"""Runtime smoke of a refactor: the G1's control step and its gradient through the JAX interface, written as digests.

Run it once on the base tree and once on the changed tree (PYTHONPATH=<tree>/src), then compare the two JSON files:
a refactor that leaves the generated source unchanged (scripts/codegen/source_matrix.py) must also leave these bits unchanged,
and this exercises the Python paths the source matrix does not (init, the FFI calls, the custom VJP).

  PYTHONPATH=src python scripts/codegen/refactor_smoke.py --out runs/smoke_head.json
  python scripts/codegen/refactor_smoke.py --compare runs/smoke_base.json runs/smoke_head.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(x):
    import numpy as np
    a = np.ascontiguousarray(np.asarray(x))
    return dict(shape=list(a.shape), dtype=a.dtype.str, sha256=hashlib.sha256(a.tobytes()).hexdigest()[:16],
                finite=bool(np.isfinite(a).all()) if a.dtype.kind == "f" else True)


def run(out, worlds):
    import jax
    import jax.numpy as jnp
    import nablaengine
    from nablaengine.data import fixtures
    from nablaengine import jax_ffi
    import numpy as np
    dt = jax_ffi.real_dtype()  # float64 in a DK_FP64=1 process (the parity environment's default)
    if dt == np.float64:
        jax.config.update("jax_enable_x64", True)
    info = jax_ffi.init()
    z = fixtures.load_corpus("mf_s0")
    qpos, qvel, warm, ctrl, friction, com = (jnp.asarray(np.asarray(z[k][:worlds], dt)) for k in
                                             ("qpos", "qvel", "qacc_warmstart", "ctrl", "friction", "com"))
    q1, v1, w1 = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com)

    def loss(ctrl, qpos, qvel):
        q, v, _ = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com)
        return jnp.sum(v ** 2) + jnp.sum(q ** 2)

    g = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(ctrl, qpos, qvel)
    res = dict(engine=str(Path(nablaengine.__file__).parent), key=info.get("key"), engine_name=info.get("engine"),
               config=info.get("config"), qpos1=digest(q1), qvel1=digest(v1), warm1=digest(w1),
               g_ctrl=digest(g[0]), g_qpos=digest(g[1]), g_qvel=digest(g[2]))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, sort_keys=True))
    print(json.dumps(res, sort_keys=True))


def compare(a, b):
    A, B = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    keys = [k for k in A if isinstance(A[k], dict) and "sha256" in A[k]]
    bad = [k for k in keys if A[k] != B.get(k)]
    print(f"library key {A.get('key')} vs {B.get('key')}; {len(keys) - len(bad)}/{len(keys)} outputs bitwise equal")
    for k in bad:
        print("DIFFERS", k, A[k], B.get(k))
    return 1 if bad or not all(A[k]["finite"] for k in keys) else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--compare", nargs=2)
    a = p.parse_args()
    if a.compare:
        sys.exit(compare(*a.compare))
    run(a.out, a.worlds)


if __name__ == "__main__":
    main()
