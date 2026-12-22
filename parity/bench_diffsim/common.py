"""What every simulator's bench shares: the scene, the start states, the controls, the timing and the JSON record.

A step is one physics step of the scene's timestep (6.67 ms) in one world. Forward: a rollout of H steps from the
start states. Forward + backward: the same rollout and the gradient of a scalar loss (the tool's height and the
squared velocities at the end) with respect to all H x nu controls of every world.
"""
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE_XML = HERE / "p2p_sharpa_iiwa.xml"
XML = Path(os.environ.get("BENCH_XML") or BASE_XML)        # BENCH_XML: a variant of the scene (make_notendon.py)
H = 16


def states(B):
    """World i starts from grasp state i mod 128 (make_scene.py): qpos, qvel, warm (MuJoCo's qacc_warmstart), ctrl."""
    z = np.load(HERE / "states.npz")
    i = np.arange(B) % len(z["qpos"])
    return {k: z[k][i] for k in ("qpos", "qvel", "warm", "ctrl")}


def controls(m, ctrl0, seed=0):
    """(H, B, nu) servo targets: each world's grasp targets, the finger servos' with noise of 1% of their range per
    step (clipped to it). The arm holds its targets: noise on the arm's stiff servos throws the tool in MuJoCo C at
    this step in nearly every world."""
    import mujoco
    cols = slice(None)
    if ctrl0.shape[-1] != m.nu:     # a variant with fewer servos: the scene's controls, noise included, at their columns
        base = mujoco.MjModel.from_xml_path(str(BASE_XML))
        names = [mujoco.mj_id2name(base, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(base.nu)]
        cols = [names.index(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)) for i in range(m.nu)]
        m = base
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    fing = np.array([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i).startswith("a_left") for i in range(m.nu)])
    rng = np.random.default_rng(seed)
    u = ctrl0[None] + 0.01 * (hi - lo) * fing * rng.standard_normal((H,) + ctrl0.shape)
    return np.clip(u, lo, hi)[..., cols]


def tool_z(m):
    """qpos index of the tool's height."""
    import mujoco
    return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]) + 2


def plausible(z_end, z_start):
    """The tool's height after the rollout: its median, and the share of worlds where it moved more than 1 cm (MuJoCo C:
    1 to 3 % of the start states over 16 steps of these controls, the rest within a millimetre)."""
    z_end, z_start = np.asarray(z_end, np.float64), np.asarray(z_start, np.float64)
    ok = np.isfinite(z_end)
    return dict(tool_z_end_median=float(np.median(z_end[ok])) if ok.any() else None,
                tool_moved_1cm=float(np.mean(~ok | (np.abs(z_end - z_start) > 0.01))))


def gpu_mem_mb():
    """This process's GPU memory as nvidia-smi reports it (MB): with the allocators' caches, the peak of the run."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        for line in out.splitlines():
            pid, mb = (x.strip() for x in line.split(","))
            if int(pid) == os.getpid():
                return float(mb)
    except Exception:
        pass
    return None


def timeit(call, sync, min_reps=10, min_s=5.0, max_reps=500):
    """The first call (compilation and the first run), one more warm-up call, then calls until min_reps and min_s:
    (first call s, median s per call, all times)."""
    t0 = time.perf_counter()
    sync(call())
    first = time.perf_counter() - t0
    sync(call())
    ts, start = [], time.perf_counter()
    while len(ts) < min_reps or (time.perf_counter() - start < min_s and len(ts) < max_reps):
        t0 = time.perf_counter()
        sync(call())
        ts.append(time.perf_counter() - t0)
    return first, float(np.median(ts)), ts


def record(out, sim, mode, B, first, per_call, ts, **extra):
    r = dict(sim=sim, mode=mode, worlds=B, horizon=H, steps_per_s=B * H / per_call, s_per_call=per_call,
             s_per_call_min=float(np.min(ts)), s_per_call_max=float(np.max(ts)), reps=len(ts), first_call_s=first,
             gpu_mem_mb=gpu_mem_mb(), host=socket.gethostname(), cluster=os.environ.get("BENCH_CLUSTER", socket.gethostname()), **extra)
    print("RESULT " + json.dumps(r), flush=True)
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
    return r


def fail(out, sim, mode, B, err, **extra):
    r = dict(sim=sim, mode=mode, worlds=B, horizon=H, error=f"{type(err).__name__}: {err}"[:2000],
             host=socket.gethostname(), cluster=os.environ.get("BENCH_CLUSTER", socket.gethostname()), **extra)
    print("RESULT " + json.dumps(r), flush=True)
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(r) + "\n")
    return r


def args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="JSON lines file to append to")
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--mode", choices=("fwd", "grad"), default="fwd")
    ap.add_argument("--min-s", type=float, default=5.0)
    ap.add_argument("--dump", help="grad mode: save the gradient, (H, worlds, nu), to this .npy (gradcheck.py)")
    return ap.parse_args()


def dump(path, g):
    """The gradient with respect to the controls, (H, B, nu) float64, for gradcheck.py."""
    if path:
        np.save(path, np.asarray(g, np.float64))
