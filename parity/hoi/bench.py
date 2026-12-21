"""Wall time of one engine step on a scene's own states, for several batch sizes.

  python -m hoi.bench --scene s5_grab_phone [--worlds 256,1024,4096] [--reps 20]

Prints milliseconds per step and per world-substep. Run it twice with DK_CCD_DOUBLE=0 and =1 to see what the
double-precision collision routine costs, and with MuJoCo C (one CPU core) for scale.
"""
import argparse
import time

import mujoco
import numpy as np

from . import mjc, scenes


def run(scene, worlds="256,1024,4096", reps=20):
    """Benchmark one scene at each batch size in the engine's own precision (float64 when DK_FP64=1), plus MuJoCo C."""
    from .engine import Engine
    sc = scenes.get(scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    Q, V, W = (ref[k][:T].reshape(T * B, -1) for k in ("qpos", "qvel", "warm"))
    U = sc.ctrl.reshape(T * B, -1)
    eng = Engine(m, sc.substeps, max_contacts=sc.meta.get("max_contacts"), max_rows=sc.meta.get("max_rows"))
    print(f"{scene}: substeps {sc.substeps}, nv {m.nv}, pairs {m.npair}, engine {eng.describe()}", flush=True)
    rng = np.random.default_rng(0)
    for n in [int(x) for x in worlds.split(",")]:
        idx = rng.choice(len(Q), n, replace=len(Q) < n)
        f = lambda x: eng.jnp.asarray(np.asarray(x[idx], eng.R))
        q, v, w, u = f(Q), f(V), f(W), f(U)
        eng.jax.block_until_ready(eng._step(q, v, w, u))          # compile
        t0 = time.perf_counter()
        for _ in range(reps):
            out = eng._step(q, v, w, u)
        eng.jax.block_until_ready(out)
        dt = (time.perf_counter() - t0) / reps
        print(f"  worlds {n:6d}: {1e3 * dt:8.3f} ms per step, {1e9 * dt / n / sc.substeps:8.1f} ns per world-substep",
              flush=True)
    # MuJoCo C on one core, for scale
    d = mujoco.MjData(m)
    k = min(200, len(Q))
    t0 = time.perf_counter()
    for i in range(k):
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = Q[i], V[i], W[i], U[i]
        for _ in range(sc.substeps):
            mujoco.mj_step(m, d)
    dt = (time.perf_counter() - t0) / k
    print(f"  MuJoCo C, one core: {1e3 * dt:.3f} ms per step, {1e9 * dt / sc.substeps:.0f} ns per substep", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--worlds", default="256,1024,4096")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    run(a.scene, a.worlds, a.reps)


if __name__ == "__main__":
    main()
