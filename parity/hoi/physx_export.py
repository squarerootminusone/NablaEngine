"""Write a scene's free objects, static shapes and start states as JSON for the PhysX reference (hoi/physx_ref.py,
run inside the Isaac Lab container).  python -m hoi.physx_export OUTDIR SCENE [SCENE ...] [--worlds 8]

Only scenes PhysX can build from primitives: every free body is one box, sphere, capsule or cylinder, statics are
planes, boxes, spheres, capsules or cylinders. Bodies on joints (pushers, hands) are left out, so use scenes whose
controlled bodies stay clear of the objects (drops, piles, slides).
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from hoi import scenes

G = mujoco.mjtGeom
KIND = {int(G.mjGEOM_BOX): "box", int(G.mjGEOM_SPHERE): "sphere", int(G.mjGEOM_CAPSULE): "capsule",
        int(G.mjGEOM_CYLINDER): "cylinder", int(G.mjGEOM_PLANE): "plane"}


def export(sc, worlds):
    m = mujoco.MjModel.from_xml_string(sc.xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    bodies = []
    for j in free:
        b = int(m.jnt_bodyid[j])
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g] or m.npair)]
        gs = [g for g in gs if m.geom_group[g] < 3 or m.npair]
        assert len(gs) == 1 and int(m.geom_type[gs[0]]) in KIND, f"body {b}: needs exactly one primitive geom"
        g = gs[0]
        fr = [float(m.pair_friction[p][0]) for p in range(m.npair) if g in (m.pair_geom1[p], m.pair_geom2[p])]
        bodies.append(dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b), kind=KIND[int(m.geom_type[g])],
                           size=[float(x) for x in m.geom_size[g]], gpos=[float(x) for x in m.geom_pos[g]],
                           gquat=[float(x) for x in m.geom_quat[g]], mass=float(m.body_mass[b]),
                           inertia=[float(x) for x in m.body_inertia[b]], iquat=[float(x) for x in m.body_iquat[b]],
                           ipos=[float(x) for x in m.body_ipos[b]],
                           friction=max(fr) if fr else float(m.geom_friction[g][0]), qadr=int(m.jnt_qposadr[j]),
                           dadr=int(m.jnt_dofadr[j])))
    statics = []
    for g in range(m.ngeom):
        if m.body_weldid[m.geom_bodyid[g]] == 0 and int(m.geom_type[g]) in KIND:
            statics.append(dict(kind=KIND[int(m.geom_type[g])], size=[float(x) for x in m.geom_size[g]],
                                pos=[float(x) for x in d.geom_xpos[g]],
                                mat=[float(x) for x in d.geom_xmat[g]]))
    W = min(worlds, len(sc.qpos0))
    starts = [dict(pos=[[float(x) for x in sc.qpos0[w, b["qadr"]:b["qadr"] + 3]] for b in bodies],
                   quat=[[float(x) for x in sc.qpos0[w, b["qadr"] + 3:b["qadr"] + 7]] for b in bodies],
                   vel=[[float(x) for x in sc.qvel0[w, b["dadr"]:b["dadr"] + 6]] for b in bodies]) for w in range(W)]
    return dict(scene=sc.name, timestep=float(m.opt.timestep), seconds=float(sc.ctrl.shape[0] * sc.substeps * m.opt.timestep),
                gravity=[float(x) for x in m.opt.gravity], bodies=bodies, statics=statics, starts=starts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("scenes", nargs="+")
    p.add_argument("--worlds", type=int, default=8)
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for n in a.scenes:
        try:
            r = export(scenes.get(n), a.worlds)
        except AssertionError as e:
            print(n, "skipped:", e)
            continue
        (Path(a.out) / f"{n}.json").write_text(json.dumps(r))
        print(n, len(r["bodies"]), "bodies", len(r["statics"]), "statics", len(r["starts"]), "worlds", r["seconds"], "s")


if __name__ == "__main__":
    main()
