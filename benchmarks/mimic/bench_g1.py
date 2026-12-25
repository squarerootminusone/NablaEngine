"""Engine-only speed on ∇Mimic's G1: NablaPO's tracking model (Menagerie scene_mjx.xml through
nablapo.tasks.g1.model.build_model, 10 solver iterations, sensors off, the tree engine) built the way NablaPO's training
builds it (nablapo.physics.engine.make). One call is one 20 ms control step (4 substeps of 5 ms); a window is 32 calls
in a lax.scan from LAFAN1 reference states (random frames, seed 0), the servo targets held at the reference joint
positions, per-world foot friction 0.75 and no COM offset. "fwd" times the window, "grad" the window and its reverse
pass (jax.value_and_grad of a loss on the final state with respect to the 32 targets). One JSON line per (worlds,
mode) appended to OUT.

  python bench_g1.py OUT --label NAME [--worlds 2048 8192] [--min-s 3]
"""
import argparse
import json
import os
import socket
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--label", required=True)
    ap.add_argument("--worlds", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--min-s", type=float, default=3.0)
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.physics import engine
    from nablapo.tasks.g1 import model as g1
    from nablapo.tasks.tracking import motion
    from nablapo.tasks.tracking.env import ANCHOR, BODIES
    from nablapo.tasks.tracking.task import scene_path

    m, _ = g1.build_model(scene_path(), 10)
    foot = np.asarray([i for i in range(m.npair) if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")])
    torso = m.body(ANCHOR).id
    d = motion.lafan1_dir("")
    lib = motion.load_lafan1(d, motion.clip_names(d), mujoco.MjModel.from_xml_path(str(scene_path())), BODIES)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    phys = engine.make(m, a.worlds, foot, torso, normal=3, clamp_kv=0, engine="tree")
    build_s = time.perf_counter() - t0
    info = engine.info(phys[a.worlds[0]])
    for B in a.worlds:
        f = rng.integers(0, len(lib.qpos), B)
        q = jnp.asarray(lib.qpos[f], jnp.float32)
        v = jnp.asarray(lib.qvel[f], jnp.float32)
        w = jnp.zeros((B, m.nv), jnp.float32)
        u = jnp.broadcast_to(jnp.asarray(lib.qpos[f, 7:], jnp.float32), (a.horizon, B, m.nu))
        fr, com = jnp.full((B,), 0.75, jnp.float32), jnp.zeros((B, 3), jnp.float32)
        step = phys[B].step

        def roll(q, v, w, u):
            def body(c, ut):
                out = step(c[0], c[1], c[2], ut, fr, com)
                return (out[0], out[1], out[2]), None
            return jax.lax.scan(body, (q, v, w), u)[0]

        def loss(u, q, v, w):
            q1, v1, _ = roll(q, v, w, u)
            return jnp.sum(q1[:, 2]) + 1e-3 * jnp.sum(v1 ** 2)

        for mode in ("fwd", "grad"):
            f_ = jax.jit(roll) if mode == "fwd" else jax.jit(jax.value_and_grad(loss))
            call = (lambda: f_(q, v, w, u)) if mode == "fwd" else (lambda: f_(u, q, v, w))
            t0 = time.perf_counter()
            out = jax.block_until_ready(call())
            first = time.perf_counter() - t0
            for _ in range(3):
                jax.block_until_ready(call())
            ts, t_end = [], time.perf_counter() + a.min_s
            while time.perf_counter() < t_end or len(ts) < 5:
                t0 = time.perf_counter()
                jax.block_until_ready(call())
                ts.append(time.perf_counter() - t0)
            per = float(np.median(ts))
            res = out[0] if mode == "fwd" else out[1]
            rec = dict(label=a.label, mode=mode, worlds=B, horizon=a.horizon, steps_per_s=B * a.horizon / per,
                       s_per_window=per, reps=len(ts), first_call_s=first, build_s=build_s,
                       finite=bool(np.all(np.isfinite(np.asarray(res)))), engine=info,
                       peak_gb=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9,
                       gpu=jax.devices()[0].device_kind, host=socket.gethostname(), cluster="Clariden (CSCS)",
                       jax=jax.__version__, engine_sha=os.environ.get("ENGINE_SHA"))
            print("RESULT", json.dumps(rec), flush=True)
            with open(a.out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
