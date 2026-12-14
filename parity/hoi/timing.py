"""Wall time of one control step of a scene: MuJoCo C on one CPU core, and the engine on one GPU in the process's
precision (float64, the default, or float32 under DK_FP64=0), with the same model settings (the scene's own, line-search cap 50 as
in the validation).

  python -m hoi.timing --stage 1 --out ../out/timing            (float64 engine)
  DK_FP64=0 python -m hoi.timing --stage 1 --out ../out/timing  (float32 engine and MuJoCo C)

Writes <scene>.<mode>.json (mode mjc, f32 or f64) with milliseconds per control step for 64 worlds (a scene's own
count) run together, and for 1024 worlds (or --worlds), drawn from the states of MuJoCo's rollout (HOI_WORLDS shortens that rollout). MuJoCo C steps the worlds one after another on one core. Skips files that exist.
"""
import argparse
import subprocess
import sys
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .pool import atomic_write


def states(m, sc):
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    T, B, _ = sc.ctrl.shape
    f = lambda k: ref[k][:T].reshape(T * B, -1)
    return f("qpos"), f("qvel"), f("warm"), sc.ctrl.reshape(T * B, -1), B


def time_mjc(m, sc, Q, V, W, U, k=256):
    d = mujoco.MjData(m)
    idx = np.random.default_rng(0).choice(len(Q), min(k, len(Q)), replace=False)
    for i in idx[:8]:   # warm-up
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = Q[i], V[i], W[i], U[i]
        mujoco.mj_step(m, d, sc.substeps)
    t0 = time.perf_counter()
    for i in idx:
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = Q[i], V[i], W[i], U[i]
        mujoco.mj_step(m, d, sc.substeps)
    return (time.perf_counter() - t0) / len(idx)


def time_mjc_grad(m, sc, Q, V, W, U, k=32):
    """MuJoCo C's derivative of one control step: mjd_transitionFD (forward differences) at each of its substeps, the
    cost a vector-Jacobian product needs on top of the step itself (the Jacobian products are negligible)."""
    d = mujoco.MjData(m)
    nx = 2 * m.nv + m.na
    A, Bm = np.zeros((nx, nx)), np.zeros((nx, m.nu))
    idx = np.random.default_rng(0).choice(len(Q), min(k, len(Q)), replace=False)
    t0 = time.perf_counter()
    for i in idx:
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = Q[i], V[i], W[i], U[i]
        for _ in range(sc.substeps):
            mujoco.mjd_transitionFD(m, d, 1e-6, 0, A, Bm, None, None)
            mujoco.mj_step(m, d)
    return (time.perf_counter() - t0) / len(idx)


def time_engine(m, sc, Q, V, W, U, worlds, reps=20, grad=False):
    """Seconds per control step for each world count: "step" (the validation's step: forward plus its contact table)
    and, with grad, "fwd" (the step alone) and "fwdbwd" (the step and its vector-Jacobian product for (qpos, qvel, ctrl),
    one jitted call, as a training step would call it)."""
    from .engine import Engine
    from .engine import post_shared
    post_shared(sc, m)   # the scene's own build capacities (step 12 on)
    eng = Engine(m, sc.substeps, max_contacts=sc.meta.get("max_contacts"), max_rows=sc.meta.get("max_rows"))
    jax, jnp, ffi = eng.jax, eng.jnp, eng.ffi
    dt = eng.R   # float64, or float32 in a DK_FP64=0 process
    it = int(m.opt.iterations)
    fns = {"step": eng._step}
    if grad:
        def fwd(q, v, w, u):
            B = q.shape[0]
            return ffi.step(q, v, w, u, jnp.ones((B,), dt), jnp.zeros((B, eng.cw), dt), substeps=sc.substeps,
                            iterations=it)[:2]

        def loss(q, v, w, u, gq, gv):
            q1, v1 = fwd(q, v, w, u)
            return (q1 * gq).sum() + (v1 * gv).sum()

        g = jax.grad(loss, argnums=(0, 1, 3))
        fns["fwd"] = jax.jit(fwd)
        fns["fwdbwd"] = jax.jit(lambda q, v, w, u, gq, gv: (fwd(q, v, w, u), g(q, v, w, u, gq, gv)))
    out = {k: {} for k in fns}
    rng = np.random.default_rng(0)
    for n in worlds:
        idx = rng.choice(len(Q), n, replace=len(Q) < n)
        f = lambda x: jnp.asarray(np.asarray(x[idx], dt))
        for k, fn in fns.items():
            try:
                q, v, w, u = f(Q), f(V), f(W), f(U)
                args = (q, v, w, u)
                if k == "fwdbwd":
                    args += (jnp.asarray(rng.standard_normal((n, m.nq)), dt), jnp.asarray(rng.standard_normal((n, m.nv)), dt))
                jax.block_until_ready(fn(*args))   # compile and load
                jax.block_until_ready(fn(*args))
                t0 = time.perf_counter()
                for _ in range(reps):
                    r = fn(*args)
                jax.block_until_ready(r)
                out[k][n] = (time.perf_counter() - t0) / reps
            except Exception as e:   # e.g. out of GPU memory at 16384 worlds: recorded as missing
                print(f"{k} {n} worlds failed: {e!r}"[:300], flush=True)
                out[k][n] = None
            args = r = q = v = w = u = None
    return out


def run_scene(name, out, worlds=(64, 1024), grad=False):
    f64 = os.environ.get("DK_FP64", "1") not in ("", "0")
    mode = "f64" if f64 else "f32"
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    m.opt.ls_iterations = 50
    Q, V, W, U, B = states(m, sc)
    host = os.uname().nodename
    ms = lambda d: {str(n): None if s is None else 1e3 * s for n, s in d.items()}
    if not f64 and not (out / f"{name}.mjc.json").exists():   # one core, worlds one after another: scales with n
        s = time_mjc(m, sc, Q, V, W, U)
        rec = dict(scene=name, mode="mjc", host=host, worlds=B, ms_per_world_step=1e3 * s,
                   ms_per_step={str(n): 1e3 * s * n for n in worlds})
        if grad:
            sg = time_mjc_grad(m, sc, Q, V, W, U)
            rec.update(ms_per_world_fwdbwd=1e3 * (s + sg), ms_per_fwdbwd={str(n): 1e3 * (s + sg) * n for n in worlds})
        atomic_write(out / f"{name}.mjc.json", json.dumps(rec))
    t = time_engine(m, sc, Q, V, W, U, worlds, reps=20 if max(worlds) <= 1024 else 5, grad=grad)
    rec = dict(scene=name, mode=mode, host=host, worlds=B, ms_per_step=ms(t["step"]))
    if grad:
        rec.update(ms_per_fwd=ms(t["fwd"]), ms_per_fwdbwd=ms(t["fwdbwd"]))
    atomic_write(out / f"{name}.{mode}.json", json.dumps(rec))
    return f"{name} {mode} " + " ".join(f"{k} {n}w " + ("failed" if s is None else f"{1e3 * s:.2f} ms")
                                        for k, d in t.items() for n, s in d.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene")
    ap.add_argument("--stage", type=int)
    ap.add_argument("--match", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worlds", default="64,1024", help="world counts, e.g. 64,1024,4096,16384")
    ap.add_argument("--grad", action="store_true", help="also time the forward and forward+backward (and MuJoCo C's mjd_transitionFD)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mode = "f64" if os.environ.get("DK_FP64", "1") not in ("", "0") else "f32"
    names = [a.scene] if a.scene else [n for n in scenes.names(a.stage) if a.match in n]
    for n in names:
        if (out / f"{n}.{mode}.json").exists():
            continue
        lock = out / f"{n}.{mode}.lock"
        if not a.scene:
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL)
                os.close(fd)
            except FileExistsError:
                continue
        try:
            if a.scene:
                print(run_scene(n, out, tuple(int(x) for x in a.worlds.split(",")), a.grad), flush=True)
            else:   # one process per scene: jax_ffi loads one model per process
                r = subprocess.run([sys.executable, "-m", "hoi.timing", "--scene", n, "--out", str(out), "--worlds", a.worlds] + ["--grad"] * a.grad,
                                   capture_output=True, text=True, timeout=1500)
                lines = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith(n) or "Error" in x]
                print(lines[-1] if lines else f"{n} {mode} exit {r.returncode}", flush=True)
        except Exception as e:   # one scene's failure does not stop the others
            print(f"{n} {mode} ERROR {e!r}", flush=True)
        finally:
            if not a.scene:
                lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
