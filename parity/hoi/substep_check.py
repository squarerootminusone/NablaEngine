"""One control step taken whole against the same step taken one substep at a time, in the engine and in MuJoCo C.

From states on MuJoCo's trajectory of a scene: the engine's step with all its substeps at once (as validate runs it),
the engine's one-substep step chained substeps times (each with the previous one's warm start), and MuJoCo C chained
the same way. Prints the relative velocity difference after each substep. Separates "a substep is computed wrong"
from "something carried from one substep to the next is wrong".

  python -m hoi.substep_check --scene s2_grip_pad_cube_elliptic [--states 2000] [--iterations 200 --tolerance 0 ...]
"""
import argparse

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import rel, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--tolerance", type=float)
    ap.add_argument("--ls-iterations", type=int)
    ap.add_argument("--ccd-iterations", type=int)
    ap.add_argument("--ccd-tolerance", type=float)
    a = ap.parse_args()
    from .engine import Engine
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    for k, v in (("iterations", a.iterations), ("tolerance", a.tolerance), ("ls_iterations", a.ls_iterations),
                 ("ccd_iterations", a.ccd_iterations), ("ccd_tolerance", a.ccd_tolerance)):
        if v is not None:
            setattr(m.opt, k, v)
    S = sc.substeps
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, S)
    q = ref["qpos"][:T].reshape(T * B, -1)
    v = ref["qvel"][:T].reshape(T * B, -1)
    w = ref["warm"][:T].reshape(T * B, -1)
    u = sc.ctrl.reshape(T * B, -1)
    pick = np.random.default_rng(0).choice(len(q), min(a.states, len(q)), replace=False)
    q, v, w, u = q[pick], v[pick], w[pick], u[pick]
    kw = {"max_contacts": sc.meta["max_contacts"]} if sc.meta.get("max_contacts") else {}
    whole = Engine(m, S, **kw).one_step(q, v, w, u)
    e1 = Engine(m, 1, **kw)
    eq, ev, ew = q, v, w
    mq, mv, mw = q, v, w
    print(f"{a.scene}: {len(q)} states, {S} substeps, cone {'elliptic' if m.opt.cone else 'pyramidal'}")
    for k in range(S):
        loc = mjc.one_step(m, eq, ev, ew, u, 1)   # MuJoCo's substep from the engine's own state and warm start
        r = e1.one_step(eq, ev, ew, u)
        eq, ev, ew = r["qpos"], r["qvel"], r["warm"]
        c = mjc.one_step(m, mq, mv, mw, u, 1)
        mq, mv, mw = c["qpos"], c["qvel"], c["warm"]
        print(f"  after substep {k + 1}: engine chained vs MuJoCo chained {fmt(rel(ev, mv))} | this substep alone "
              f"(MuJoCo from the engine's state) {fmt(rel(ev, loc['qvel']))}")
        if k == 0:   # which part of the state after the first substep differs, and which one the next substep feels
            print(f"    state after substep 1, engine vs MuJoCo: qpos {fmt(np.abs(eq - mq).max(-1))} (abs) | warm start "
                  f"{fmt(rel(ew, mw))}")
            dq = np.abs(eq - mq)
            h = m.opt.timestep
            print("    per qpos coordinate, median |engine - MuJoCo|, median |MuJoCo's qpos change in the substep|, "
                  "median |h qvel_new|:")
            for i in range(m.nq):
                print(f"      {i:3d} {np.median(dq[:, i]):.2e} {np.median(np.abs(mq[:, i] - q[:, i])):.2e}"
                      + (f" {np.median(np.abs(h * mv[:, i])):.2e}" if m.nq == m.nv else ""))
            for lab, st in (("engine qpos, MuJoCo warm start", (eq, mv, mw)), ("MuJoCo qpos, engine warm start", (mq, mv, ew)),
                            ("MuJoCo qpos and qvel, engine warm start", (mq, ev, ew))):
                x = mjc.one_step(m, *st, u, 1)
                print(f"    MuJoCo's substep 2 from {lab} vs from MuJoCo's own state: {fmt(rel(x['qvel'], mjc.one_step(m, mq, mv, mw, u, 1)['qvel']))}")
    mw_whole = mjc.one_step(m, q, v, w, u, S)
    print(f"  engine whole step vs engine chained: {fmt(rel(whole['qvel'], ev))}")
    print(f"  engine whole step vs MuJoCo whole step: {fmt(rel(whole['qvel'], mw_whole['qvel']))}")
    print(f"  MuJoCo whole step vs MuJoCo chained: {fmt(rel(mw_whole['qvel'], mv))}")
    print(f"  warm start out, engine whole vs engine chained: {fmt(rel(whole['warm'], ew))}")


def fmt(x):
    s = stats(x)
    return f"med {s['median']:.1e} p99 {s['p99']:.1e} max {s['max']:.1e}"


if __name__ == "__main__":
    main()
