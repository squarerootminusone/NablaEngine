"""Speed of one engine build on a few scenes of the chain, as JSON (wraps hoi.bench).

  python bench.py OUT.json --scenes s1_push_cube,s5_grab_phone [--worlds 256,1024,4096]

Each scene runs in its own process. Per scene: ms per control step at each batch size, ns per world-substep, and MuJoCo C on one CPU core for scale.
Build time is not included (kernels compiled before timing).
"""
import argparse
import json
import os
import re
import subprocess
import sys

DEFAULT = "s1_push_cube,s2_rod_cube,s3_shadow_poke_cube,s4_g1_smallbox,s5_grab_phone,s17_g1_largebox_rubble,s21_g1_largebox_artic"


def one(scene, worlds, reps):
    """hoi.bench's measurement, with the inputs in the engine's own precision (float64 when DK_FP64=1)."""
    import time
    import mujoco
    import numpy as np
    from hoi import mjc, scenes
    from hoi.engine import Engine
    sc = scenes.get(scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    Q, V, W = (ref[k][:T].reshape(T * B, -1) for k in ("qpos", "qvel", "warm"))
    U = sc.ctrl.reshape(T * B, -1)
    eng = Engine(m, sc.substeps, max_contacts=sc.meta.get("max_contacts"))
    print(f"{scene}: substeps {sc.substeps}, nv {m.nv}, pairs {m.npair}, engine {eng.describe()}", flush=True)
    rng = np.random.default_rng(0)
    for n in [int(x) for x in worlds.split(",")]:
        idx = rng.choice(len(Q), n, replace=len(Q) < n)
        f = lambda x: eng.jnp.asarray(np.asarray(x[idx], eng.R))
        q, v, w, u = f(Q), f(V), f(W), f(U)
        eng.jax.block_until_ready(eng._step(q, v, w, u))      # compile
        t0 = time.perf_counter()
        for _ in range(reps):
            out = eng._step(q, v, w, u)
        eng.jax.block_until_ready(out)
        dt = (time.perf_counter() - t0) / reps
        print(f"  worlds {n:6d}: {1e3 * dt:8.3f} ms per step, {1e9 * dt / n / sc.substeps:8.1f} ns per world-substep", flush=True)
    d = mujoco.MjData(m)
    k = min(200, len(Q))
    t0 = time.perf_counter()
    for i in range(k):
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = Q[i], V[i], W[i], U[i]
        for _ in range(sc.substeps):
            mujoco.mj_step(m, d)
    print(f"  MuJoCo C, one core: {1e3 * (time.perf_counter() - t0) / k:.3f} ms per step", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--scenes", default=DEFAULT)
    ap.add_argument("--worlds", default="256,1024,4096")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    if a.one:
        return one(a.one, a.worlds, a.reps)
    rows = []
    for sc in a.scenes.split(","):
        r = subprocess.run([sys.executable, __file__, "--one", sc, "--worlds", a.worlds, "--reps", str(a.reps)],
                           capture_output=True, text=True)
        row = dict(scene=sc, worlds={}, ok=r.returncode == 0)
        for line in r.stdout.splitlines():
            m = re.search(r"worlds\s+(\d+):\s+([\d.]+) ms per step,\s+([\d.]+) ns", line)
            if m:
                row["worlds"][m.group(1)] = dict(ms_per_step=float(m.group(2)), ns_per_world_substep=float(m.group(3)))
            m = re.search(r"MuJoCo C, one core: ([\d.]+) ms per step", line)
            if m:
                row["mujoco_c_ms_per_step"] = float(m.group(1))
            m = re.search(r"substeps (\d+), nv (\d+), pairs (\d+)", line)
            if m:
                row.update(substeps=int(m.group(1)), nv=int(m.group(2)), pairs=int(m.group(3)))
        if not row["ok"]:
            row["error"] = r.stderr[-1500:]
        rows.append(row)
        print(json.dumps(row)[:300], flush=True)
    res = dict(flags={k: v for k, v in os.environ.items() if k.startswith("DK_")},
               gpu=subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                                  capture_output=True, text=True).stdout.strip(), scenes=rows)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
