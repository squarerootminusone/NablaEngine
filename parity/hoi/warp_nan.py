"""Where MuJoCo Warp's NaN on the GRAB scenes comes from: one step of MuJoCo Warp from MuJoCo C's states, with growing
contact and row buffers, then the first stage of the step whose output is not finite.

  python -m hoi.warp_nan --scene s5_grab_phone [--states 256]
"""
import argparse

import mujoco
import numpy as np

from . import mjc, scenes
from .backends import _pylib


def run(m, q, v, w, u, nconmax, njmax):
    import mujoco_warp as mjw
    import warp as wp
    N = len(q)
    mw = mjw.put_model(m)
    import inspect
    par = inspect.signature(mjw.make_data).parameters
    kw = dict(nworld=N, njmax=njmax)
    if "naconmax" in par:   # newer mujoco_warp: nconmax per world, naconmax in all
        kw.update(nconmax=nconmax // N, naconmax=nconmax)
    else:
        kw.update(nconmax=nconmax)
    d = mjw.make_data(m, **{k: x for k, x in kw.items() if k in par})
    mjw.reset_data(mw, d)
    for arr, x in ((d.qpos, q), (d.qvel, v), (d.qacc_warmstart, w), (d.ctrl, u)):
        wp.copy(arr, wp.array(np.ascontiguousarray(x, np.float32), dtype=wp.float32))
    stages = []
    for fn in ("fwd_position", "fwd_velocity", "fwd_actuation", "fwd_acceleration", "solve"):
        if hasattr(mjw, fn):
            getattr(mjw, fn)(mw, d)
            wp.synchronize()
            bad = {}
            for name in ("xpos", "qM", "qLD", "efc.J", "efc.D", "efc.aref", "efc.pos", "qfrc_smooth", "qacc_smooth",
                         "qacc", "efc.force", "contact.dist", "contact.frame"):
                obj = d
                try:
                    for part in name.split("."):
                        obj = getattr(obj, part)
                    a = obj.numpy()
                except Exception:
                    continue
                if a.size and not np.isfinite(a).all():
                    bad[name] = float((~np.isfinite(a)).mean())
            stages.append((fn, bad))
    nac = int(d.nacon.numpy().reshape(-1)[0])
    nefc = d.nefc.numpy().reshape(-1) if hasattr(d, "nefc") else None
    qacc = d.qacc.numpy()
    return stages, nac, nefc, qacc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--states", type=int, default=256)
    a = ap.parse_args()
    _pylib()
    import mujoco_warp as mjw
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1)
    v = ref["qvel"][:T].reshape(T * B, -1)
    w = ref["warm"][:T].reshape(T * B, -1)
    u = sc.ctrl.reshape(T * B, -1)
    idx = np.random.default_rng(0).choice(len(q), min(a.states, len(q)), replace=False)
    q, v, w, u = q[idx], v[idx], w[idx], u[idx]
    d = mujoco.MjData(m)
    nc, ne = [], []
    for i in range(len(q)):
        d.qpos[:], d.qvel[:] = q[i], v[i]
        mujoco.mj_forward(m, d)
        nc.append(d.ncon)
        ne.append(d.nefc)
    import inspect
    print("make_data", list(inspect.signature(mjw.make_data).parameters))
    print(f"{a.scene}: mujoco_warp {getattr(mjw, '__version__', '?')}, nv {m.nv}, ngeom {m.ngeom}, npair {m.npair}, "
          f"cone {m.opt.cone}, MuJoCo C contacts per state max {max(nc)}, rows max {max(ne)}")
    N = len(q)
    for per_c, per_j in ((max(nc) + 8, max(ne) + 32), (4 * max(nc), 4 * max(ne))):
        stages, nac, nefc, qacc = run(m, q, v, w, u, per_c * N, per_j)
        badw = ~np.isfinite(qacc).all(1)
        print(f"  buffers: {per_c} contacts and {per_j} rows per world: contacts used {nac} of {per_c * N}, "
              f"rows max {None if nefc is None else int(nefc.max())}, NaN worlds {int(badw.sum())} of {N}")
        for fn, bad in stages:
            print(f"    after {fn:16s} non-finite: {bad if bad else 'none'}")
        if badw.any():
            i = int(np.nonzero(badw)[0][0])
            print(f"    first NaN world: MuJoCo C contacts {nc[i]}, rows {ne[i]}")


if __name__ == "__main__":
    main()
