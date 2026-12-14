"""How much of a one-step difference single-precision positions alone explain.

A float32 simulator carries every world position with a rounding error of about 1.2e-7 of its distance from the world
origin (one unit in the last place). Two shapes in contact get independent errors, so the contact depth is off by that
much, and a stiff contact turns it into a force error. MuJoCo's state-noise floor (1e-7 on the generalised coordinates)
does not contain this: 1e-7 rad on a finger joint moves a 2 cm link by 2e-9 m.

This runs MuJoCo against itself from the same float32 states, once with each collision shape displaced by a random
vector of `ulps` float32 units of its distance from the origin, and prints the one-step velocity difference next to the
engine's from the scene's result file. No engine needed.

  python -m hoi.posfloor --scene s3_shadow_poke_ball --dir ../out/stage3 [--ulps 0.5,1,2] [--every 4]
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import rel, stats

ULP = mjc.ULP32


def one_step_displaced(m, qpos, qvel, warm, ctrl, substeps, ulps, seed=0):
    return mjc.one_step(m, qpos, qvel, warm, ctrl, substeps, displace=ulps, seed=seed)["qvel"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--dir")
    ap.add_argument("--ulps", default="0.5,1,2")
    ap.add_argument("--every", type=int, default=4, help="use every n-th state")
    a = ap.parse_args()
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    pick = slice(None, None, a.every)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)[pick]
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)[pick]
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)[pick]
    u = sc.ctrl.reshape(T * B, -1)[pick]
    d = mujoco.MjData(m)
    d.qpos[:] = q[0]
    mujoco.mj_kinematics(m, d)
    print(f"{a.scene}: {len(q)} states; collision shapes lie {np.linalg.norm(d.geom_xpos[1:], axis=1).mean():.2f} m from "
          f"the origin on average, so one float32 unit there is {ULP * np.linalg.norm(d.geom_xpos[1:], axis=1).mean():.1e} m")
    v0 = one_step_displaced(m, q, v, w, u, sc.substeps, 0.0)
    rng = np.random.default_rng(0)
    vn = mjc.one_step(m, mjc.jitter(rng, q.astype(np.float64)), mjc.jitter(rng, v.astype(np.float64)), w, u, sc.substeps)["qvel"]
    s = stats(rel(vn, v0))
    print(f"  MuJoCo with 1e-7 state noise (the floor used so far): median {s['median']:.1e} p99 {s['p99']:.1e}")
    for ul in [float(x) for x in a.ulps.split(",")]:
        s = stats(rel(one_step_displaced(m, q, v, w, u, sc.substeps, ul), v0))
        print(f"  MuJoCo with shapes displaced by {ul:g} float32 units:        median {s['median']:.1e} p99 {s['p99']:.1e}")
    if a.dir and (Path(a.dir) / f"{a.scene}.json").exists():
        o = json.loads((Path(a.dir) / f"{a.scene}.json").read_text())["one_step"]["rel_qvel"]
        print(f"  NablaEngine against MuJoCo (all states):                    median {o['median']:.1e} p99 {o['p99']:.1e}")


if __name__ == "__main__":
    main()
