"""MuJoCo only: run a few worlds of a hand scene, print what the object and the hand do, and save a contact sheet.
For designing the stage 3 scenes before they go through the comparison.

  python -m hoi.tune3 --scene s3_shadow_wrap_can --out ../out/tune3 [--worlds 8]
"""
import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, render, scenes


def search(a):
    """Random search over the side-grasp parameters: how many of a few worlds still hold the object after the lift
    and after the carry."""
    from .scenes import scenes3
    rng = np.random.default_rng(a.seed)
    hand, obj = a.scene.split("_")[1], a.scene.split("_")[3]
    best = []
    for it in range(a.search):
        H = scenes3.HANDS[hand]
        g = {k: float(rng.uniform(*r)) for k, r in H.ranges.items()} if it else dict(H.grasp)
        try:
            sc = scenes3.hand_scene(a.scene, hand, obj, B=a.worlds, grasp=g)
        except Exception as e:
            print("candidate failed:", type(e).__name__, str(e)[:100], flush=True)
            continue
        m = mujoco.MjModel.from_xml_string(sc.xml)
        ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
        adr = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")])
        z = ref["qpos"][:, :, adr + 2]
        lift = np.array(sc.meta["lift"])
        k1, k2 = int(round(1.9 / scenes.CONTROL_DT)), int(round(2.3 / scenes.CONTROL_DT))
        held = (z[k1] - z[0] > 0.7 * lift) & (z[k2] - z[0] > 0.7 * lift)
        up = ref["qpos"][-1, :, adr + 2] > 0.8 * z[0]           # put down standing
        score = float(held.mean() + 0.3 * (held & up).mean())
        best.append((score, int(held.sum()), int((held & up).sum()), g))
        best.sort(key=lambda x: -x[0])
        if it % 10 == 0 or score >= best[0][0]:
            print(f"{it:4d} score {score:.2f} held {int(held.sum())}/{a.worlds} standing after {int((held & up).sum())} | best "
                  f"{best[0][0]:.2f} {({k: round(v, 3) for k, v in best[0][3].items()})}", flush=True)
    for sc_, h, u, g in best[:5]:
        print(f"score {sc_:.2f} held {h} standing {u}: dict(" + ", ".join(f"{k}={v:.3f}" for k, v in g.items()) + ")")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--show", type=int, default=0)
    p.add_argument("--search", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    if a.search:
        return search(a)
    t0 = time.time()
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    W = min(a.worlds, sc.qpos0.shape[0])
    print("hand pairs left out because they touch with the fingers straight:", sc.meta.get("excluded_rest_contacts"))
    print(f"{a.scene}: nq {m.nq} nv {m.nv} nu {m.nu} nbody {m.nbody} npair {m.npair} substeps {sc.substeps} "
          f"build {time.time() - t0:.1f} s; notes {sc.meta.get('notes')}")
    t0 = time.time()
    ref = mjc.rollout(m, sc.qpos0[:W], sc.qvel0[:W], sc.ctrl[:, :W], sc.substeps)
    T = sc.ctrl.shape[0]
    print(f"rollout of {W} worlds x {T} steps: {time.time() - t0:.1f} s")
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")
    adr = int(m.jnt_qposadr[j])
    z = ref["qpos"][:, :, adr + 2]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, k) or "" for k in range(m.npair)]
    og = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    hand_obj = [k for k in range(m.npair) if og in (m.pair_geom1[k], m.pair_geom2[k])
                and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor") not in (m.pair_geom1[k], m.pair_geom2[k])]
    self_pairs = [k for k in range(m.npair) if og not in (m.pair_geom1[k], m.pair_geom2[k])]
    n = ref["ncon"]
    print("time s      :", np.arange(0, T, 10) * scenes.CONTROL_DT)
    print("object z, median over worlds:", np.median(z[:T:10], 1))
    print("object z, min / max         :", z.min(1)[:T:10], z.max(1)[:T:10])
    print("hand-object contacts, median:", np.median(n[::10][:, :, hand_obj].sum(-1), 1))
    print("hand-object pairs touching  :", np.median((n[::10][:, :, hand_obj] > 0).sum(-1), 1))
    print("other contacts (hand-hand, hand-floor), median:", np.median(n[::10][:, :, self_pairs].sum(-1), 1) -
          np.median(n[::10][:, :, [k for k in self_pairs if 'floor' in names[k] and 'obj' in names[k]]].sum(-1), 1))
    print("total contacts max:", int(n.sum(-1).max()), "per-pair max:", int(n.max()))
    lift = np.array(sc.meta.get("lift", [0] * W))[:W]
    if lift.any():
        k = int(round(2.0 / scenes.CONTROL_DT))
        print("lifted at 2.0 s (object above half the commanded lift):", int((z[k] - z[0] > 0.5 * lift).sum()), "of", W,
              "| rise mm", np.round(1e3 * (z[k] - z[0]), 1), "| commanded mm", np.round(1e3 * lift, 1))
    used = sorted({names[k] for k in hand_obj if n[:, :, k].any()})
    print("hand-object pairs ever touching:", [u.split("_", 1)[1] for u in used][:30])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    q = ref["qpos"]
    err = np.zeros(q.shape[:2])
    steps = np.linspace(0, T, 8).round().astype(int)
    render.sheet(render.frames(sc, q, q, a.show, steps, size=(360, 270), err=err)).save(out / f"{a.scene}.jpg", quality=85)
    print("wrote", out / f"{a.scene}.jpg")


if __name__ == "__main__":
    main()
