"""How soft contact is in a scene, measured on MuJoCo C (float64) along the scene's own open-loop rollout.

  python -m hoi.softness SCENE [SCENE ...] [--worlds 8] [--out DIR]

Four numbers per scene, all on the scene's objects (Scene.obj_bodies):
- sinking: penetration depth (-dist) of every active contact an object makes, split into contacts with static
  geoms (table, floor, terrain) and with moving geoms (hands, robot, other objects); median, p99, max in mm. Also the
  static contacts of objects at rest (slower than 1 cm/s), which is what a viewer sees as sinking.
- grasp creep (frozen): at up to 6 held moments per world (the object touches at least two moving non-object bodies
  and no static geom), a copy of the state runs 1 s with the controls held fixed; creep is how far the object moves
  in the frame of the body it touches most, in mm and degrees over that second. A rigid grasp holds still.
- rest drift (frozen): the same at up to 6 moments per world where every object touches something and moves slower
  than 1 cm/s; how far the objects move in that second (mm).
- bounce: at each impact on a static geom (normal approach faster than 0.3 m/s), the coefficient of restitution
  e = (largest separating normal speed in the next 50 ms) / (approach speed), kept only when nothing but static geoms
  touches the object during those 50 ms (a free drop or slide, not a push); median and max.
"""
import argparse
import os
import json
from pathlib import Path

import mujoco
import numpy as np

from hoi import scenes


def _stats(x, scale=1.0):
    x = np.asarray(x, float) * scale
    if not len(x):
        return None
    return dict(n=int(len(x)), median=float(np.median(x)), p99=float(np.percentile(x, 99)), max=float(x.max()))


def measure(sc, worlds=8):
    m = mujoco.MjModel.from_xml_string(sc.xml)
    d = mujoco.MjData(m)
    obj = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in sc.obj_bodies} - {-1}
    static = np.array([m.body_weldid[m.geom_bodyid[g]] == 0 for g in range(m.ngeom)])
    dt = m.opt.timestep
    T, B = sc.ctrl.shape[0], min(worlds, sc.ctrl.shape[1])
    pen_s, pen_m, pen_r, drift, creep_mm, creep_deg, bounce = [], [], [], [], [], [], []
    n_hold, n_rest = [0] * B, [0] * B
    for b in range(B):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = sc.qpos0[b], sc.qvel0[b]
        mujoco.mj_forward(m, d)
        pending = {}   # object body -> (approach speed, normal, substeps left)
        for t in range(T):
            d.ctrl[:] = sc.ctrl[t, b]
            if t % max(1, T // 12) == 0:   # sample moments for the frozen tests
                for o in obj:
                    h = _holder(m, d, o, obj, static)
                    if h is not None and n_hold[b] < 6:
                        n_hold[b] += 1
                        mm_, dg_ = _frozen(m, d, sc.ctrl[t, b], lambda dd: _rel(dd, h, o), 1.0)
                        creep_mm.append(mm_); creep_deg.append(dg_)
                if n_rest[b] < 6 and all(_touches(m, d, o) and np.linalg.norm(_body_vel(m, d, o)[3:]) < 0.01 for o in obj):
                    n_rest[b] += 1
                    for o in obj:
                        drift.append(_frozen(m, d, sc.ctrl[t, b], lambda dd: (dd.xpos[o].copy(), dd.xmat[o].reshape(3, 3).copy()), 1.0)[0])
            for _ in range(sc.substeps):
                mujoco.mj_step(m, d)
                for i in range(d.ncon):
                    c = d.contact[i]
                    if c.exclude or c.dist >= 0:
                        continue
                    b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                    if b1 in obj or b2 in obj:
                        ob, other_g = (b1, c.geom2) if b1 in obj else (b2, c.geom1)
                        (pen_s if static[other_g] else pen_m).append(-c.dist)
                        if static[other_g] and np.linalg.norm(_body_vel(m, d, ob)[3:]) < 0.01:
                            pen_r.append(-c.dist)
                for o in obj:
                    v = _body_vel(m, d, o)
                    n_static = _static_normal(m, d, o, static)
                    if o in pending and _touches_moving(m, d, o, static):
                        del pending[o]   # (a hand or another body is on it: not a free bounce)
                    elif o in pending:
                        a, nrm, left, mx = pending[o]
                        mx = max(mx, float(v[3:] @ nrm))
                        if left <= 1:
                            bounce.append(mx / a)
                            del pending[o]
                        else:
                            pending[o] = (a, nrm, left - 1, mx)
                    elif n_static is not None:
                        vn = float(v[3:] @ n_static)
                        if vn < -0.3:
                            pending[o] = (-vn, n_static, int(round(0.05 / dt)), 0.0)
    return dict(scene=sc.name, worlds=B, timestep=dt, substeps=sc.substeps,
                sink_static_mm=_stats(pen_s, 1e3), sink_moving_mm=_stats(pen_m, 1e3), sink_rest_mm=_stats(pen_r, 1e3),
                rest_drift_mm=_stats(drift, 1e3), creep_mm=_stats(creep_mm, 1e3), creep_deg=_stats(creep_deg),
                bounce_e=_stats(bounce), solref=_pairs(m, "pair_solref"), solimp=_pairs(m, "pair_solimp"),
                cone="elliptic" if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else "pyramidal",
                noslip=int(m.opt.noslip_iterations))


def _frozen(m, d, ctrl, pose, seconds):
    """Run a copy of d for `seconds` with ctrl held; how far pose(data) -> (position, rotation) moves: (m, degrees)."""
    d2 = mujoco.MjData(m)
    mujoco.mj_copyData(d2, m, d)
    d2.ctrl[:] = ctrl
    p0, R0 = pose(d2)
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d2)
    p1, R1 = pose(d2)
    return float(np.linalg.norm(p1 - p0)), _angle(R0, R1)


def _touches(m, d, o):
    return any(o in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]) for i in range(d.ncon))


def _holder(m, d, o, obj, static):
    """The moving non-object body touching object o most, if o touches at least two such bodies and no static geom."""
    touch = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if o not in (b1, b2) or c.exclude:
            continue
        g = c.geom2 if b1 == o else c.geom1
        if static[g]:
            return None
        if m.geom_bodyid[g] not in obj:
            touch[m.geom_bodyid[g]] = touch.get(m.geom_bodyid[g], 0) + 1
    return max(touch, key=touch.get) if len(touch) >= 2 else None


def _touches_moving(m, d, o, static):
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if o in (b1, b2) and not c.exclude and not static[c.geom2 if b1 == o else c.geom1]:
            return True
    return False


def _pairs(m, field):
    a = np.asarray(getattr(m, field)) if m.npair else np.zeros((0, 2))
    return sorted({tuple(round(float(x), 4) for x in r) for r in a})[:6]


def _body_vel(m, d, b):
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)   # world frame: [angular, linear]
    return v


def _static_normal(m, d, o, static):
    """Mean contact normal pointing from static geoms into body o, or None if o touches no static geom."""
    ns = []
    for i in range(d.ncon):
        c = d.contact[i]
        if c.exclude:
            continue
        g1, g2 = c.geom1, c.geom2
        n = np.array(c.frame[:3])   # from geom1 to geom2
        if m.geom_bodyid[g2] == o and static[g1]:
            ns.append(n)
        elif m.geom_bodyid[g1] == o and static[g2]:
            ns.append(-n)
    if not ns:
        return None
    n = np.mean(ns, axis=0)
    return n / max(np.linalg.norm(n), 1e-12)


def _rel(d, h, o):
    Rh = d.xmat[h].reshape(3, 3)
    return Rh.T @ (d.xpos[o] - d.xpos[h]), Rh.T @ d.xmat[o].reshape(3, 3)


def _angle(R0, R1):
    c = (np.trace(R0.T @ R1) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="+")
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--out", default="")
    a = p.parse_args()
    f = lambda s: "-" if not s else f"{s['median']:.3g}/{s['p99']:.3g}/{s['max']:.3g}"
    for n in a.scenes:
        r = measure(scenes.get(n), a.worlds)
        r["contact"] = os.environ.get("HOI_CONTACT", "F0")
        print(f"{n}: sink at rest {f(r['sink_rest_mm'])} mm, static {f(r['sink_static_mm'])} mm, moving {f(r['sink_moving_mm'])} mm | rest drift "
              f"{f(r['rest_drift_mm'])} mm/1s | frozen grasp creep {f(r['creep_mm'])} mm/1s {f(r['creep_deg'])} deg/1s | bounce "
              f"{f(r['bounce_e'])} | dt {r['timestep']} x{r['substeps']} {r['cone']} noslip {r['noslip']} "
              f"solref {r['solref'][:2]} solimp {r['solimp'][:2]}", flush=True)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"{n}.{r['contact']}.soft.json").write_text(json.dumps(r))


if __name__ == "__main__":
    main()
