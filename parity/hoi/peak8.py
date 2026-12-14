"""MuJoCo C only: each step 8 (or --stage) scene's start states (penetration between bodies) and the contact counts along its free
run, against the scene's contact buffer. python -m hoi.peak8 [--jobs N] [scene ...]"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from . import scenes

W = int(os.environ.get("HOI_WORLDS", "16"))


def one(name):
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    d = mujoco.MjData(m)
    cap = sc.meta.get("max_contacts", 64)
    peak, over, pen = 0, 0, 0.0
    T = sc.ctrl.shape[0]
    for b in range(min(W, len(sc.qpos0))):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = sc.qpos0[b], sc.qvel0[b]
        mujoco.mj_forward(m, d)
        pen = min(pen, min((float(d.contact.dist[i]) for i in range(d.ncon)), default=0.0))
        for t in range(T):
            d.ctrl[:] = sc.ctrl[t, b]
            for _ in range(sc.substeps):
                mujoco.mj_step(m, d)
            peak = max(peak, d.ncon)
            over += d.ncon > cap
    return f"{name:24s} buffer {cap:4d} peak {peak:4d} states over {over / (T * min(W, len(sc.qpos0))):.4f} deepest start penetration {pen * 1e3:.1f} mm"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="*")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--stage", type=int, default=8)
    a = ap.parse_args()
    names = a.scene or scenes.names(a.stage)
    with ProcessPoolExecutor(a.jobs) as ex:
        for r in ex.map(one, names):
            print(r, flush=True)
