"""Print the states of a scene where one control step differs most between NablaEngine and MuJoCo.

  python -m hoi.inspect_states --scene s1_slide_slab [--top 8]
"""
import argparse

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import rel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--iterations", type=int)
    a = p.parse_args()
    from .engine import Engine
    np.set_printoptions(precision=5, suppress=True, linewidth=200)
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    if a.iterations:
        m.opt.iterations = a.iterations
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q32 = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v32 = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w32 = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    r1 = mjc.one_step(m, q32, v32, w32, u, sc.substeps)
    eng = Engine(m, sc.substeps, max_contacts=sc.meta.get("max_contacts"))
    e1 = eng.one_step(q32, v32, w32, u)
    rv = rel(e1["qvel"], r1["qvel"])
    # per substep count: after how many substeps do the two first differ
    order = np.argsort(-rv)[:a.top]
    hist, _ = np.histogram(np.arange(T * B)[rv > 1e-4] // B, bins=np.arange(0, T + 1, 10))
    print("states above 1e-4 per 10 control steps:", hist.tolist())
    print("worlds with any state above 1e-4:", int((rv.reshape(T, B) > 1e-4).any(0).sum()), "of", B)
    for i in order:
        t, b = divmod(int(i), B)
        print(f"\n--- t={t} world={b} rel={rv[i]:.3e}  mujoco niter={r1['niter'][i]}")
        print(" qpos0 ", q32[i])
        print(" qvel0 ", v32[i])
        print(" ctrl  ", u[i])
        print(" qvel1 mujoco", r1["qvel"][i])
        print(" qvel1 engine", e1["qvel"][i])
        print(" ncon mujoco", r1["ncon"][i], "engine", e1["ncon"][i], "| fn mujoco", r1["fn"][i], "engine", e1["fn"][i],
              "| dist mujoco", r1["dist"][i], "engine", e1["dist"][i])
        # substep by substep in MuJoCo, and the engine with 1..S substeps
        d = mujoco.MjData(m)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q32[i], v32[i], w32[i], u[i]
        for s in range(sc.substeps):
            mujoco.mj_step(m, d)
            print(f"   mujoco substep {s + 1}: ncon {d.ncon} niter {d.solver_niter[0]} qvel {d.qvel}")


if __name__ == "__main__":
    main()
