"""The arm and hand of p2p_sharpa_iiwa.xml as SDF, for simulators that read URDF / SDF only (JaxSim; its URDF path
needs Gazebo's converter, SDF does not).

  python make_sdf.py p2p_sharpa_iiwa_arm_hand.sdf

From the compiled MuJoCo model: every body of the arm and the hand with its inertial (link poses in the model frame at
qpos0), each hinge as a revolute joint at its body's origin, the arm's base fixed to the world and the hand fixed to
link 7. Left out: the tool, the table, the inert pad joint and its tendon. SDF / URDF have no joint armature, so each
joint's armature is added to its child link's inertia (isotropically: every principal moment, a valid inertia).
Collision shapes are the hand's only
(boxes as boxes, capsules as a sphere at each end): in MuJoCo the arm touches nothing above the table but the table's
edge, and the arm's base lies below the table top, where JaxSim's ground plane is.
"""
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import common  # noqa: E402


def rpy(q):
    """Fixed-axis roll, pitch, yaw of a MuJoCo quaternion (w, x, y, z)."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    R = R.reshape(3, 3)
    p = np.arcsin(-np.clip(R[2, 0], -1, 1))
    if abs(np.cos(p)) > 1e-9:
        return np.arctan2(R[2, 1], R[2, 2]), p, np.arctan2(R[1, 0], R[0, 0])
    return 0.0, p, np.arctan2(-R[0, 1], R[1, 1])


f = lambda v: " ".join(f"{x:.9g}" for x in v)


def main():
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    name = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    keep = []                                          # the arm's tree: from body "base"
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    for b in range(1, m.nbody):
        a = b
        while a and a != base:
            a = int(m.body_parentid[a])
        if a == base:
            keep.append(b)
    hand_root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_hand_C_MC")
    in_hand = lambda b: any(a == hand_root for a in _chain(m, b))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)                          # body frames at qpos0 (MuJoCo's reference pose)
    pose = lambda p, q: f(list(p) + list(rpy(q)))
    sdf = ET.Element("sdf", version="1.7")
    mod = ET.SubElement(sdf, "model", name="p2p_sharpa_iiwa")
    joints = []                                        # written after the links (rod reads them only so)
    for b in keep:
        L = ET.SubElement(mod, "link", name=name(b))
        ET.SubElement(L, "pose").text = pose(d.xpos[b], d.xquat[b])
        arm = float(m.dof_armature[m.jnt_dofadr[m.body_jntadr[b]]]) if m.body_jntnum[b] else 0.0
        I = m.body_inertia[b] + arm
        i = ET.SubElement(L, "inertial")
        ET.SubElement(i, "pose").text = pose(m.body_ipos[b], m.body_iquat[b])
        ET.SubElement(i, "mass").text = f"{max(m.body_mass[b], 1e-6):.9g}"
        it = ET.SubElement(i, "inertia")
        for k, v in zip(("ixx", "iyy", "izz", "ixy", "ixz", "iyz"), (*I, 0, 0, 0)):
            ET.SubElement(it, k).text = f"{v:.9g}"
        if in_hand(b):
            n = 0
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) != b or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                t, sz, gp, gq = int(m.geom_type[g]), m.geom_size[g], m.geom_pos[g], m.geom_quat[g]
                if t == mujoco.mjtGeom.mjGEOM_BOX:
                    c = ET.SubElement(L, "collision", name=f"c{n}")
                    n += 1
                    ET.SubElement(c, "pose").text = pose(gp, gq)
                    ET.SubElement(ET.SubElement(ET.SubElement(c, "geometry"), "box"), "size").text = f(2 * sz[:3])
                elif t in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_SPHERE):
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, gq)
                    ends = ([gp + s * sz[1] * R.reshape(3, 3)[:, 2] for s in (-1, 1)]
                            if t == mujoco.mjtGeom.mjGEOM_CAPSULE else [gp])
                    for e in ends:
                        c = ET.SubElement(L, "collision", name=f"c{n}")
                        n += 1
                        ET.SubElement(c, "pose").text = f(list(e) + [0, 0, 0])
                        ET.SubElement(ET.SubElement(ET.SubElement(c, "geometry"), "sphere"), "radius").text = f"{sz[0]:.9g}"
        p = int(m.body_parentid[b])
        if m.body_jntnum[b]:
            j = int(m.body_jntadr[b])
            assert int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_HINGE and np.allclose(m.jnt_pos[j], 0)
            J = ET.Element("joint", name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j), type="revolute")
        else:
            J = ET.Element("joint", name=f"fix_{name(b)}", type="fixed")
        joints.append(J)
        ET.SubElement(J, "parent").text = "world" if p == 0 else name(p)
        ET.SubElement(J, "child").text = name(b)
        ax = ET.SubElement(J, "axis")                  # (a fixed joint too: JaxSim reads one when lumping it)
        ET.SubElement(ax, "xyz").text = f(m.jnt_axis[j]) if m.body_jntnum[b] else "0 0 1"
        lim = ET.SubElement(ax, "limit")
        if True:
            lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (-3.14, 3.14)) if m.body_jntnum[b] else (0.0, 0.0)
            for k, v in (("lower", lo), ("upper", hi), ("effort", 1000), ("velocity", 100)):
                ET.SubElement(lim, k).text = f"{v:.9g}"
            dyn = ET.SubElement(ax, "dynamics")             # (rod needs the spring fields)
            ET.SubElement(dyn, "spring_reference").text = "0"
            ET.SubElement(dyn, "spring_stiffness").text = "0"
            ET.SubElement(dyn, "damping").text = f"{m.dof_damping[m.jnt_dofadr[j]]:.9g}" if m.body_jntnum[b] else "0"
            ET.SubElement(dyn, "friction").text = "0"
    mod.extend(joints)
    rob = sdf
    ET.indent(rob)
    open(sys.argv[1], "w").write(ET.tostring(rob, encoding="unicode") + "\n")
    print(len(keep), "links,", sum(1 for b in keep if m.body_jntnum[b]), "joints")


def _chain(m, b):
    while b:
        yield b
        b = int(m.body_parentid[b])


if __name__ == "__main__":
    main()
