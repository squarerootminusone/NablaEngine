"""FetchSlide (Gymnasium-Robotics' MujocoFetchSlideEnv, Copyright Farama Foundation, MIT License) on the engine: the
benchmark's own MJCF model and meshes (read from an installed gymnasium_robotics), start state, control, observation
and success threshold. The gripper hangs on a weld to a mocap body, here a heavy free body whose pose every control
step writes into qpos (envs.convert.mocap_to_free)."""
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from nablaengine.contact.ccd.convex_ccd import FLAT, GRAD64, HELD_MESH
from nablaengine.envs.convert import mocap_to_free
from nablaengine.envs.tasks.dmc import Spec

DOWN = (1.0, 0.0, 1.0, 0.0)  # the benchmark's fixed rotation command, added to the gripper's quaternion each step


def _source():
    """(MJCF text, assets) of the published slide.xml, the weld's frames aligned as the benchmark does at start-up
    (reset_mocap_welds)."""
    found = importlib.util.find_spec("gymnasium_robotics")
    if found is None:
        raise ImportError("fetch-slide reads its model from the gymnasium_robotics package: install gymnasium-robotics")
    root = Path(found.submodule_search_locations[0]) / "envs" / "assets"
    slide, shared = (ET.parse(root / "fetch" / f"{n}.xml").getroot() for n in ("slide", "shared"))
    weld = shared.find("equality/weld")
    weld.set("anchor", "0 0 0")
    weld.set("relpose", "0 0 0 1 0 0 0")
    assets = {"shared.xml": ET.tostring(shared), "robot.xml": (root / "fetch" / "robot.xml").read_bytes()}
    for at in ("meshdir", "texturedir"):
        slide.find("compiler").attrib.pop(at)
    for doc in (slide, shared):
        for tag, folder in (("mesh", root / "stls" / "fetch"), ("texture", root / "textures")):
            for el in doc.iter(tag):
                if el.get("file"):
                    assets[el.get("file")] = (folder / el.get("file")).read_bytes()
    return ET.tostring(slide, encoding="unicode"), assets


# The body pairs that touch in 390 episodes of random, one-directional, wandering and puck-striking motion of the
# published model and involve one of the robot's meshes. The base on the floor counts although its joints' damping of
# 1e11 holds it: Euler adds that damping after the constraint solve, in which the base would fall without the floor
_TOUCH = tuple(tuple(x if x in ("world", "table0", "object0") else f"robot0:{x}" for x in p.split()) for p in (
    "base_link world",
    "shoulder_lift_link torso_lift_link", "head_pan_link upperarm_roll_link", "head_tilt_link upperarm_roll_link",
    "gripper_link table0", "gripper_link object0", "gripper_link base_link", "gripper_link torso_lift_link",
    "gripper_link shoulder_lift_link", "base_link r_gripper_finger_link", "base_link l_gripper_finger_link",
    "base_link object0", "elbow_flex_link head_pan_link", "forearm_roll_link wrist_roll_link",
    "forearm_roll_link head_pan_link", "head_pan_link wrist_roll_link", "head_pan_link wrist_flex_link",
    "gripper_link shoulder_pan_link", "wrist_roll_link table0", "wrist_flex_link table0", "base_link elbow_flex_link",
    "base_link forearm_roll_link", "base_link wrist_flex_link"))


def _exclude(root, m):
    """root (the slide.xml element) without the contacts of mesh body pairs outside _TOUCH; the number left out."""
    from nablaengine.model.capability import filter_pairs
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    keep, out, seen = {frozenset(p) for p in _TOUCH}, set(), set()
    for a, b in filter_pairs(m):
        pair = frozenset(m.body(int(m.geom_bodyid[g])).name for g in (a, b))
        seen.add(pair)
        if mesh in (int(m.geom_type[a]), int(m.geom_type[b])) and pair not in keep:
            out.add(tuple(sorted(pair)))
    if keep - seen:
        raise ValueError(f"fetch-slide: not contact pairs of the model: {[sorted(p) for p in keep - seen]}")
    el = ET.SubElement(root, "contact")
    for a, b in sorted(out):
        ET.SubElement(el, "exclude", body1=a, body2=b)
    return len(out)


def _quat(o, R):
    """The unit quaternion (w > 0) of the rotation matrices R (B, 3, 3), away from half turns."""
    w = 0.5 * o.sqrt(1.0 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2])
    return o.stack([w, (R[:, 2, 1] - R[:, 1, 2]) / (4 * w), (R[:, 0, 2] - R[:, 2, 0]) / (4 * w),
                    (R[:, 1, 0] - R[:, 0, 1]) / (4 * w)], 1)


def _euler(o, R):
    """gymnasium_robotics.utils.rotations.mat2euler away from its gimbal lock."""
    cy = o.sqrt(R[:, 2, 2] ** 2 + R[:, 1, 2] ** 2)
    return o.stack([-o.arctan2(R[:, 1, 2], R[:, 2, 2]), -o.arctan2(-R[:, 0, 2], cy), -o.arctan2(R[:, 0, 1], R[:, 0, 0])], 1)


class FetchSlide(Spec):
    domain, task, control_dt, time_limit = "fetch", "slide", 0.04, 2.0
    DENSE = False
    REACH, THRESHOLD = 0.05, 0.05  # m: the gripper target's largest step per control step; the success distance
    START = {"robot0:slide0": 0.05, "robot0:slide1": 0.48, "robot0:slide2": 0.0,
             "object0:joint": (1.7, 1.1, 0.41, 1.0, 0.0, 0.0, 0.0)}
    LIFT = (-0.498, 0.005, -0.431 - 0.02)
    OBJ_RANGE, TARGET_RANGE, TARGET_OFFSET = 0.1, 0.3, (0.4, 0.0, 0.0)

    def __init__(self, pairs="touching"):
        if pairs not in ("touching", "all"):
            raise ValueError(f"pairs={pairs!r}: 'touching' (_TOUCH) or 'all' (every pair of the published model)")
        self.pairs, self.left_out = pairs, 0

    def source(self):
        xml, assets = _source()
        m = mujoco.MjModel.from_xml_string(xml, assets)
        self._start(m)
        if self.pairs == "touching":
            root = ET.fromstring(xml)
            self.left_out = _exclude(root, m)
            xml = ET.tostring(root, encoding="unicode")
        root = ET.fromstring(mocap_to_free(xml, assets)[0])
        custom = ET.SubElement(root, "custom")  # (backward pass only: docs/engines.md, "Convex contacts of flat cylinders")
        for name, value in ((GRAD64, "1"), (FLAT, "0.1"), (HELD_MESH, "1")):
            ET.SubElement(custom, "numeric", name=name, data=value)
        return ET.tostring(root, encoding="unicode"), assets

    def adjust_model(self, m):
        """Box against box (a finger on the table) by the separating-axis routine: MuJoCo C's own, and faster."""
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD

    def action_range(self, m):
        return np.full(4, -1.0, np.float32), np.full(4, 1.0, np.float32)

    def notes(self, task):
        return ["reward: the benchmark's (sparse: -1, or 0 on success; dense: minus the distance) + 1",
                f"contacts of {self.left_out} body pairs left out: robot meshes that never touch (pairs='all' keeps them)",
                "observation: the benchmark's observation and desired_goal (achieved_goal is the object's position)"]

    def _start(self, m):
        """The benchmark's _env_setup: the state every episode starts from (before the puck is placed)."""
        d = mujoco.MjData(m)
        for name, v in self.START.items():
            a = int(m.jnt_qposadr[m.joint(name).id])
            d.qpos[a:a + np.size(v)] = v
        mujoco.mj_forward(m, d)
        site, puck = m.site("robot0:grip").id, m.site("object0").id
        d.mocap_pos[0], d.mocap_quat[0] = np.array(self.LIFT) + d.site_xpos[site], DOWN
        mujoco.mj_step(m, d, nstep=10 * round(self.control_dt / m.opt.timestep))
        self.grip0, self.height = d.site_xpos[site].copy(), float(d.site_xpos[puck][2])
        self.q0, self.v0 = d.qpos.copy(), d.qvel.copy()
        self.puck_q = int(m.jnt_qposadr[m.joint("object0:joint").id])
        joints = [m.joint(f"robot0:{s}_gripper_finger_joint").id for s in "rl"]
        self.finger_q, self.finger_v = [int(m.jnt_qposadr[j]) for j in joints], [int(m.jnt_dofadr[j]) for j in joints]
        self.nq0, self.nv0 = m.nq, m.nv

    def reset(self, env, rnd, B):
        o = env.o
        # the puck: uniform on the square of half-width 0.1 around the gripper, at least 0.1 from it (its corners)
        side = rnd.uniform((B, 2, 16), -self.OBJ_RANGE, self.OBJ_RANGE)
        far = o.sum(side * side, 1) >= self.OBJ_RANGE ** 2
        first = o.np.argmax(far, -1)
        xy = o.np.take_along_axis(side, first[:, None, None], 2)[:, :, 0]
        xy = o.where(o.np.any(far, -1)[:, None], xy, o.full((B, 2), self.OBJ_RANGE))
        q = o.const(np.r_[self.q0, self.grip0, np.array(DOWN) / np.linalg.norm(DOWN)])[None] * o.full((B, 1), 1.0)
        a = self.puck_q
        q = o.concat([q[:, :a], xy + o.const(self.grip0[:2]), q[:, a + 2:]], -1)
        v = o.const(np.r_[self.v0, np.zeros(6)])[None] * o.full((B, 1), 1.0)
        goal = o.const(self.grip0 + np.array(self.TARGET_OFFSET)) + rnd.uniform((B, 3), -self.TARGET_RANGE, self.TARGET_RANGE)
        goal = o.concat([goal[:, :2], o.full((B, 1), self.height)], -1)
        return q, v, {"goal": goal}

    def inputs(self, env, s, u):
        """The benchmark's mocap command: the target 5 cm times the action from where the gripper is now."""
        o, F, b = env.o, env.frames(s), env.kin.body("robot0:gripper_link")
        quat = _quat(o, F.xmat[:, b]) + o.const(DOWN)
        quat = quat / o.norm(quat)[:, None]
        q = o.concat([s.qpos[:, :self.nq0], F.xpos[:, b] + self.REACH * u[:, :3], quat], -1)
        v = o.concat([s.qvel[:, :self.nv0], o.zeros((q.shape[0], 6))], -1)
        return q, v, u[:, :0]

    def settle(self, env, q, v):
        """block_gripper: the fingers' positions are set back to 0 after every control step."""
        keep = np.ones(env.nq, np.float32)
        keep[self.finger_q] = 0.0
        return q * env.o.const(keep), v

    def puck(self, s):
        """The puck's position and linear velocity (B, 3) each."""
        a, d = self.puck_q, self.nv0 - 6
        return s.qpos[:, a:a + 3], s.qvel[:, d:d + 3]

    def obs(self, env, s, F):
        o, dt = env.o, self.control_dt
        g, p = env.kin.site("robot0:grip"), env.kin.site("object0")
        bg, bp = int(env.kin.site_body[g]), int(env.kin.site_body[p])
        grip, obj = F.site_xpos(g), F.site_xpos(p)
        vg, vo = F.point_vel(bg, grip) * dt, F.point_vel(bp, obj) * dt
        return {"grip_pos": grip, "object_pos": obj, "object_rel_pos": obj - grip,
                "gripper_state": s.qpos[:, np.array(self.finger_q)], "object_rot": _euler(o, F.site_xmat(p)),
                "object_velp": vo - vg, "object_velr": F.w[:, bp] * dt, "grip_velp": vg,
                "gripper_vel": s.qvel[:, np.array(self.finger_v)] * dt, "desired_goal": s.aux["goal"]}

    def reward(self, env, s2, action, s, F):
        o = env.o
        d = o.norm(F.site_xpos(env.kin.site("object0")) - s2.aux["goal"])
        hit = o.where(d < self.THRESHOLD, o.ones_like(d), o.zeros_like(d))
        return 1.0 - d if self.DENSE else hit, {"success": hit, "goal_distance": d}


class FetchSlideDense(FetchSlide):
    """FetchSlideDense-v4: the same task, rewarded with minus the puck's distance to the target (here + 1)."""
    task, DENSE = "slide-dense", True


TASKS = {"fetch-slide": FetchSlide, "fetch-slide-dense": FetchSlideDense}
