"""Stage 46 scenes: terrain under hands and feet at once. Step 45's planned two-hand G1 pick-ups over a heightfield of
bumps up to 2 cm. The feet and legs (capsules), the hands (Inspire meshes) and the object's convex pieces all have
heightfield pairs, while the pelvis stays on the servo base that follows the clip (scenes4 puppet with floor_robot=True:
the feet stand on the ground although the base carries the robot, step 4's s4_g1_smallbox_feet). One field serves all
worlds, so it is not flattened anywhere (a flat patch under every world's object flattened most of the ground the
robots stand on). Instead each world's robot (base z, its targets and its start) and its object are raised together by
the highest bump under the feet and the object's footprint: the feet and the object start on the bumps rather than in
them, as far apart as in the clip. The planner's arm and finger targets are step 45's, made on flat ground."""
import dataclasses

import mujoco
import numpy as np

from ... import contactvar

from .. import scenes45
from ..datasets.scenes4 import LABEL, g1_scene
from .scenes27 import N, add_hfield, heights
from ..hands.scenes3 import viz
from ..datasets.scenes43 import ARM_KP, ARM_LIM, VAR, WINDOWS

HI, LO, SIZE, SIG, NB, SEED = 0.02, -0.005, 2.0, (0.05, 0.15), 48, 46
MAXCON46 = 128   # (MuJoCo C: at most 72 contacts in a state of these scenes)


def _base(obj):
    """Step 43's scene with the robot's floor pairs kept (floor_robot=True), stiff contact as step 43."""
    sc = g1_scene(f"s43_g1_{obj}_pickup", obj, stage=43, windows=WINDOWS[obj], arm_kp=ARM_KP, arm_lim=ARM_LIM,
                  max_contacts=MAXCON46, floor_robot=True,
                  what=f"G1 with Inspire hands picks {LABEL[obj]} up from the floor with both hands (OMOMO clips, pelvis on "
                       f"the servo base); arm servos 10 times stiffer at the G1's own torque limits")
    return dataclasses.replace(sc, xml=contactvar.apply(sc.xml, VAR), viz_xml=contactvar.apply(sc.viz_xml, VAR, need_pairs=False),
                               substeps=sc.substeps * contactvar.mult(VAR), meta=dict(sc.meta, contact=VAR, grad_eps=1e-7))


def _make(obj):
    import json
    from pathlib import Path
    from ..datasets.scenes4 import DATA
    sc = scenes45._make(obj, base=_base(obj), name=f"s46_g1_{obj}_pickup_planned_hf", stage=46)
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    a_obj = int(m0.jnt_qposadr[m0.joint("obj").id])
    a_x, a_y, a_z = (int(m0.jnt_qposadr[m0.joint(f"base_{n}").id]) for n in "xyz")
    u_z = m0.actuator("base_az").id
    q = sc.qpos0.astype(np.float64).copy()
    U = sc.ctrl.astype(np.float64).copy()
    centre = np.r_[np.c_[q[:, a_x], q[:, a_y]], q[:, a_obj:a_obj + 2]].mean(0)
    info = json.loads((Path(DATA) / obj / "asset.json").read_text())
    orad = float(np.linalg.norm(np.abs(np.array(info["bounds"])[:, :2]).max(0)))
    h = heights(SEED, 0.0, HI - LO, SIG, NB) + LO
    xs = np.linspace(-SIZE, SIZE, N)
    X, Y = np.meshgrid(xs + centre[0], xs + centre[1])
    P = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_MESH)}
    shapes = {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_type[g]) in P and m0.geom_bodyid[g] != 0}
    xml, paired = add_hfield(sc.xml, h, LO, float(h.max()), centre=centre, size=SIZE, only=shapes)
    # each world's robot and object up by the highest bump under the feet (the ankle-roll links' capsules) and under the
    # object's footprint at the start
    d = mujoco.MjData(m0)
    feet = [g for g in range(m0.ngeom) if m0.body(m0.geom_bodyid[g]).name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    lift = np.zeros(len(q))
    for b in range(len(q)):
        d.qpos[:] = q[b]
        mujoco.mj_kinematics(m0, d)
        for g in feet:
            p = d.geom_xpos[g]
            near = np.hypot(X - p[0], Y - p[1]) < max(float(m0.geom_rbound[g]), 0.03)
            lift[b] = max(lift[b], float(h[near].max(initial=0.0)))
        under = np.hypot(X - q[b, a_obj], Y - q[b, a_obj + 1]) < orad
        lift[b] = max(lift[b], float(h[under].max(initial=0.0)))
    q[:, a_z] += lift
    q[:, a_obj + 2] += lift
    U[:, :, u_z] += lift[None, :]
    meta = dict(sc.meta, hfield=dict(geom="hf", geoms=paired, mode="native"), robot_lift_mm=[float(1e3 * x) for x in lift],
                ter_view="close-up, feet or hands on the bumps",
                terrain=dict(heightfield=f"{N} x {N}, {2 * SIZE:g} x {2 * SIZE:g} m, up to {100 * HI:g} cm"))
    return dataclasses.replace(
        sc, xml=xml, viz_xml=viz(xml), qpos0=q.astype(np.float32), ctrl=U.astype(np.float32), meta=meta,
        what=sc.what + "; over bumps up to 2 cm, the feet, the hands and the object meeting them")


def stage46():
    return {f"s46_g1_{o}_pickup_planned_hf": (lambda o=o: _make(o)) for o in WINDOWS}
