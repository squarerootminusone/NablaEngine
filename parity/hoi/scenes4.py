"""Stage 4 scenes: the G1 with Inspire hands replays windows of the retargeted OMOMO clips next to the clip's object.

The robot is the model the clips were retargeted to (g1_inspire.xml: 29 body joints, 12 joints per hand of which 6 are
driven and 6 follow through joint couplings; capsules on the body, convex meshes on the hands). The object is the
clip's own, built from its convex pieces (at most 16 hulls, ew/hoir) with the mass and inertia of its asset file. Each
of the 64 worlds is another 3 s window of the clip set (hoi.pick4): half start with the object on the floor, half
with the object in the hands.

Two ways to hold the robot, both open loop:
  puppet  the pelvis sits on a six-joint servo base that follows the clip's root pose, and every joint has a position
          servo that follows the clip. The robot cannot fall, so the hands reach the object as in the clip and the
          object is pushed, lifted and carried by contact forces alone. The robot does not touch the floor here: the
          base already carries it, and legs that are servoed onto the floor from a base that is servoed too form a
          stiff closed chain in which a micrometre of foot height decides hundreds of newtons (floor_robot=True
          keeps that contact, one scene does).
  free    the pelvis is free, as in training. Without a policy the robot falls within a second or two; the comparison
          then covers feet on the floor and a body landing on the object.

The robot's own parts do not collide with each other here (hands against object, robot against floor, object against
floor do), unless self_collide is set.
"""
import copy
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .scenes import CONTROL_DT, Scene, settle
from .scenes3 import ASSET, ASSETS, FLOOR, INSPIRE_DRIVEN, VISUAL, convert, viz

DATA = Path(os.environ.get("HOI_DATA4", os.path.expandvars("/scratch/$USER/nabla-hoi-20261209/data4")))
# the G1-Inspire ParaHome set (ew/dexfit refit_ph, measured glove fingers), objects from hoi.ph_assets
DATA_PH = Path(os.environ.get("HOI_DATA4PH", str(DATA.parent / "data4ph")))

# joint-name part, kp, kv, armature, force limit (N m). The armatures and limits are the G1's; the gains are stiffer
# than a tracking policy's, because nothing else corrects the replay. First match wins.
BODY_GAINS = (
    ("hip_pitch", 250.0, 12.0, 0.0102, 88.0), ("hip_roll", 400.0, 20.0, 0.0251, 139.0),
    ("hip_yaw", 250.0, 12.0, 0.0102, 88.0), ("knee", 400.0, 20.0, 0.0251, 139.0), ("ankle", 80.0, 4.0, 0.0072, 50.0),
    ("waist_yaw", 250.0, 12.0, 0.0102, 88.0), ("waist", 150.0, 10.0, 0.0072, 50.0),
    ("shoulder", 90.0, 5.0, 0.0036, 25.0), ("elbow", 90.0, 5.0, 0.0036, 25.0),
    ("wrist_roll", 60.0, 3.0, 0.0036, 25.0), ("wrist", 40.0, 2.0, 0.0043, 5.0),
)
BASE = (("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"),
        ("rz", "hinge", "0 0 1"), ("rx", "hinge", "1 0 0"), ("ry", "hinge", "0 1 0"))


def _is_hand(joint):
    return joint.startswith(("L_", "R_"))


def _gains(joint):
    return next(g for g in BODY_GAINS if g[0] in joint)


def base_angles(quat):
    """Root quaternions (..., 4; w x y z) as the base's hinge angles (yaw about z, then roll about x, then pitch about
    y: R = Rz Rx Ry). Roll is the middle angle because a humanoid's roll stays far from 90 degrees."""
    w, x, y, z = np.moveaxis(np.asarray(quat, np.float64), -1, 0)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    r01, r11 = 2 * (x * y - w * z), 1 - 2 * (x * x + z * z)
    r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return np.stack([np.arctan2(-r01, r11), np.arcsin(np.clip(r21, -1, 1)), np.arctan2(-r20, r22)], -1)


def compose4(obj, mode="puppet", timestep=0.002, mu_floor=0.8, mu_obj=1.0, iterations=50, cone="elliptic",
             impratio=10.0, self_collide=False, mass=None, floor_robot=None, data=None, terrain=(), extra=(), artic=(),
             arm_kp=None, arm_lim=None, hand_kp=None, hand_lim=None):
    """The MJCF text of robot + floor + object, before conversion."""
    path = ASSETS / "g1_inspire/g1_inspire.xml"
    root = ET.parse(path).getroot()
    meshdir = (path.parent / root.find("compiler").get("meshdir", ".")).resolve()
    root.find("compiler").set("meshdir", str(meshdir))
    for tag in ("sensor", "keyframe", "tendon", "visual"):   # (the tendons are the ankles' coupled range limits)
        for el in root.findall(tag):
            root.remove(el)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    for k, v in (("timestep", timestep), ("integrator", "implicitfast"), ("iterations", iterations),
                 ("ls_iterations", 20), ("cone", cone), ("impratio", impratio)):
        opt.set(k, str(v))
    root.append(ET.fromstring(VISUAL))
    wb = root.find("worldbody")
    pelvis = next(b for b in wb.findall("body") if b.get("name") == "pelvis")
    used = set()
    for parent in pelvis.iter():
        for el in list(parent):
            if el.tag in ("light", "camera", "site") or (el.tag == "geom" and el.get("class") == "visual"):
                parent.remove(el)
            elif el.tag == "geom":
                el.set("contype", "1")
                el.set("conaffinity", "1" if self_collide else "0")
                if el.get("mesh"):
                    used.add(el.get("mesh"))
    asset = root.find("asset")
    for el in list(asset):                         # the visual meshes are not needed
        if el.tag == "mesh" and el.get("name") not in used:
            asset.remove(el)
    for el in ET.fromstring(f"<a>{ASSET}</a>"):
        asset.append(el)
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")
    for j in pelvis.iter("joint"):
        n = j.get("name")
        if _is_hand(n):
            j.set("armature", "0.002")
            j.set("damping", "0.02")
            if n[2:-6] in INSPIRE_DRIVEN:
                # finger servos: kp 5, kv 0.2, limit 1; hand_kp / hand_lim scale them ($HOI_G1_HAND_KP / _LIM: diagnostics)
                fk = float(hand_kp if hand_kp is not None else os.environ.get("HOI_G1_HAND_KP", "1"))
                flim = float(hand_lim if hand_lim is not None else os.environ.get("HOI_G1_HAND_LIM", str(fk)))
                ET.SubElement(act, "position", name=f"A_{n}", joint=n, kp=f"{5 * fk:g}", kv=f"{0.2 * fk ** 0.5:g}",
                              ctrlrange=j.get("range"), forcerange=f"{-flim:g} {flim:g}")
        else:
            _, kp, kv, arm, lim = _gains(n)
            if any(k in n for k in ("shoulder", "elbow", "wrist")):   # arm servos: arm_kp times stiffer (kv by its root),
                # force limits arm_lim times (step 43: kp x 10 at the G1's own limits); $HOI_G1_ARM_KP / _LIM: diagnostics
                f = float(arm_kp if arm_kp is not None else os.environ.get("HOI_G1_ARM_KP", "1"))
                fl = float(arm_lim if arm_lim is not None else os.environ.get("HOI_G1_ARM_LIM", str(f)))
                kp, kv, lim = kp * f, kv * f ** 0.5, lim * fl
            j.set("armature", str(arm))
            ET.SubElement(act, "position", name=f"A_{n}", joint=n, kp=str(kp), kv=str(kv), forcerange=f"{-lim} {lim}")
    wb.remove(pelvis)
    if mode == "puppet":
        pelvis.remove(next(el for el in pelvis if el.tag == "freejoint"))
        pelvis.set("pos", "0 0 0")
        top = cur = None
        for n, typ, ax in BASE:
            b = ET.Element("body", name=f"base_{n}")
            ET.SubElement(b, "joint", name=f"base_{n}", type=typ, axis=ax, damping="0", armature="0.01")
            ET.SubElement(b, "inertial", pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
            if cur is None:
                top = b
            else:
                cur.append(b)
            cur = b
            lin = typ == "slide"
            ET.SubElement(act, "position", name=f"base_a{n}", joint=f"base_{n}", kp="40000" if lin else "4000",
                          kv="2400" if lin else "200")
        cur.append(pelvis)
        robot = top
    else:
        robot = pelvis
    if floor_robot is None:
        floor_robot = mode != "puppet"
    for el in ET.fromstring(f"<a>{FLOOR.format(mu=mu_floor)}</a>"):
        if el.tag == "geom" and not floor_robot:   # the floor meets the object (contype 2) only
            el.set("contype", "4")
            el.set("conaffinity", "2")
        wb.append(el)
    for k, (typ, size, pos, quat) in enumerate(terrain):   # (step 10) static ground shapes, in group 3, as the floor
        g = ET.SubElement(wb, "geom", name=f"terrain{k}", type=typ, size=" ".join(f"{x:.9g}" for x in size),
                          pos=" ".join(f"{x:.9g}" for x in pos), quat=" ".join(f"{x:.9g}" for x in quat), group="3",
                          friction=f"{mu_floor} 0.005 0.0001", rgba="0.55 0.5 0.45 1")
        if not floor_robot:
            g.set("contype", "4")
            g.set("conaffinity", "2")
    wb.append(robot)
    data = Path(data or DATA)
    info = json.loads((data / obj / "asset.json").read_text())
    parts = sorted((data / obj).glob("part_*.obj"))
    for i, f in enumerate(parts):
        ET.SubElement(asset, "mesh", name=f"obj_part_{i}", file=str(f.resolve()))
    q = info["inertia_quat"]
    body = ET.SubElement(wb, "body", name="obj")
    ET.SubElement(body, "freejoint", name="obj")
    ET.SubElement(body, "inertial", pos=" ".join(f"{x:.9g}" for x in info["com"]), quat=" ".join(f"{x:.9g}" for x in q),
                  mass=str(mass or info["mass"]), diaginertia=" ".join(f"{x:.9g}" for x in info["inertia_principal"]))
    for i in range(len(parts)):
        ET.SubElement(body, "geom", name=f"obj_{i}", type="mesh", mesh=f"obj_part_{i}", contype="2", conaffinity="1",
                      condim="3", friction=f"{mu_obj} 0.01 0.0001", rgba="0.2 0.5 0.85 1")
    for k, o in enumerate(extra):   # (step 11) more OMOMO objects as free bodies objx0, ...: collision bits 3 / 3, so
        # they meet the robot, the floor, the terrain, the clip's object and each other
        ei = json.loads((data / o / "asset.json").read_text())
        eparts = sorted((data / o).glob("part_*.obj"))
        eb = ET.SubElement(wb, "body", name=f"objx{k}")
        ET.SubElement(eb, "freejoint", name=f"objx{k}")
        ET.SubElement(eb, "inertial", pos=" ".join(f"{x:.9g}" for x in ei["com"]),
                      quat=" ".join(f"{x:.9g}" for x in ei["inertia_quat"]), mass=str(ei["mass"]),
                      diaginertia=" ".join(f"{x:.9g}" for x in ei["inertia_principal"]))
        for i, f in enumerate(eparts):
            ET.SubElement(asset, "mesh", name=f"objx{k}_part_{i}", file=str(f.resolve()))
            ET.SubElement(eb, "geom", name=f"objx{k}_{i}", type="mesh", mesh=f"objx{k}_part_{i}", contype="3",
                          conaffinity="3", condim="3", friction=f"{mu_obj} 0.01 0.0001", rgba="0.2 0.5 0.85 1")
    for a in artic:   # (step 21) articulated free objects: MJCF body text, a free root with hinged children
        wb.append(ET.fromstring(a["xml"]))
        if a.get("pairs"):   # (step 24) contacts MuJoCo skips by default (a body against its parent), as explicit pairs
            ct = root.find("contact")
            if ct is None:
                ct = ET.SubElement(root, "contact")
            for g1, g2 in a["pairs"]:
                ET.SubElement(ct, "pair", geom1=g1, geom2=g2, condim="3", friction="0.4 0.4 0.005 0.0001 0.0001")
    if self_collide:
        # finger and palm hulls of one hand that overlap with the fingers straight (see scenes3.compose): left out
        m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        rest = sorted({tuple(sorted((m.body(int(m.geom_bodyid[c.geom[0]])).name, m.body(int(m.geom_bodyid[c.geom[1]])).name)))
                       for c in d.contact[:d.ncon]})
        con = root.find("contact")
        for b1, b2 in rest:
            if b1[:2] == b2[:2] and b1[:2] in ("L_", "R_"):
                ET.SubElement(con, "exclude", body1=b1, body2=b2)
    return ET.tostring(root, encoding="unicode")


def ground_height(m, d, xy, r, dense=False):
    """(step 10) the highest point of the terrain (geom group 3) under a circle of radius r at xy, at least 0 (the
    floor): rays straight down from 3 m at the centre and 8 points on the circle. dense (step 26): the centre and 16
    points on each of three rings (r/3, 2r/3, r), for objects wide enough that a slab fits between the 8."""
    grp = np.array([0, 0, 0, 1, 0, 0], np.uint8)
    gid = np.zeros(1, np.int32)
    h = 0.0
    rings = ((r, 8),) if not dense else ((r / 3, 16), (2 * r / 3, 16), (r, 16))
    pts = [(0.0, 0.0)] + [(rr * np.cos(a), rr * np.sin(a)) for rr, n in rings for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    for dx, dy in pts:
        p = np.array([xy[0] + dx, xy[1] + dy, 3.0])
        dist = mujoco.mj_ray(m, d, p, np.array([0.0, 0.0, -1.0]), grp, 1, -1, gid)
        if dist >= 0:
            h = max(h, 3.0 - dist)
    return h


def g1_scene(name, obj, mode="puppet", what="", B=64, seconds=3.0, away=(0.0, 0.0), max_contacts=None, data=None,
             stage=4, **kw):
    dense_ground = kw.pop("dense_ground", False)   # (step 26) articulated objects placed over the terrain sampled densely
    data = Path(data or DATA)
    W = np.load(data / obj / "windows.npz")
    sel = kw.pop("windows", None)   # (step 43) these windows of the object's set, in this order
    # (step 43) a squeeze: the shoulder-roll targets turned by this many radians, the left arm one way and the right
    # the other (the mirror), for the whole clip; $HOI_G1_SQUEEZE as a diagnostic
    squeeze = float(kw.pop("squeeze", None) or os.environ.get("HOI_G1_SQUEEZE", "0"))
    if sel is not None:
        per = ("joint_pos", "root_pos_w", "root_quat_w", "obj_pos_w", "obj_quat_w", "obj_min_height", "clip", "start",
               "contact", "lifted", "pickup")
        W = {k: (W[k][np.asarray(sel)] if k in per else W[k]) for k in W.files}
    names = [str(n) for n in W["joint_names"]]
    T = int(round(seconds / CONTROL_DT))
    jp = W["joint_pos"][:B, :T + 1].astype(np.float64)                  # (B, T + 1, 53)
    rp = W["root_pos_w"][:B, :T + 1].astype(np.float64)
    rq = W["root_quat_w"][:B, :T + 1].astype(np.float64)
    op, oq = W["obj_pos_w"][:B, 0].astype(np.float64), W["obj_quat_w"][:B, 0].astype(np.float64)
    B = len(jp)
    rp[..., :2] += np.asarray(away)
    op[:, :2] += np.asarray(away)
    timestep = kw.get("timestep", 0.002)
    xml, notes = convert(compose4(obj, mode, data=data, **kw))
    m = mujoco.MjModel.from_xml_string(xml)
    aid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    jadr = lambda n: int(m.jnt_qposadr[jid(n)])

    # targets for every frame (B, T + 1, nu); frame t + 1 is the control of step t
    tgt = np.zeros((B, T + 1, m.nu))
    for k, n in enumerate(names):
        if f"A_{n}" in aid:
            a = aid[f"A_{n}"]
            lo, hi = m.actuator_ctrlrange[a]
            tgt[:, :, a] = np.clip(jp[:, :, k], lo, hi) if m.actuator_ctrllimited[a] else jp[:, :, k]
    if squeeze:
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            a = aid[f"A_{side}_shoulder_roll_joint"]
            tgt[:, :, a] += sgn * squeeze
    q = np.tile(m.qpos0, (B, 1))
    for k, n in enumerate(names):
        lo, hi = m.jnt_range[jid(n)]
        q[:, jadr(n)] = np.clip(jp[:, 0, k], lo, hi) if m.jnt_limited[jid(n)] else jp[:, 0, k]
    if mode == "puppet":
        ang = base_angles(rq)
        ang[..., 0] = np.unwrap(ang[..., 0], axis=1)
        ang[..., 2] = np.unwrap(ang[..., 2], axis=1)
        base = np.concatenate([rp, ang], -1)                            # (B, T + 1, 6)
        for k, (n, _, _) in enumerate(BASE):
            tgt[:, :, aid[f"base_a{n}"]] = base[:, :, k]
            q[:, jadr(f"base_{n}")] = base[:, 0, k]
    else:
        a = jadr("floating_base_joint")
        q[:, a:a + 3] = rp[:, 0]
        q[:, a + 3:a + 7] = rq[:, 0] / np.linalg.norm(rq[:, 0], axis=1, keepdims=True)
    a = jadr("obj")
    q[:, a:a + 3] = op
    q[:, a + 2] += np.maximum(0.0, 0.002 - W["obj_min_height"][:B, 0])     # at least 2 mm above the floor
    q[:, a + 3:a + 7] = oq / np.linalg.norm(oq, axis=1, keepdims=True)
    order = np.arange(B)
    if kw.get("terrain"):   # (step 10) the object, and a free robot, start on the terrain under them
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)

        info = json.loads((data / obj / "asset.json").read_text())
        orad = float(np.linalg.norm(np.abs(np.array(info["bounds"])[:, :2]).max(0)))
        low = np.maximum(W["obj_min_height"][:B, 0], 0.002)   # the object's lowest point above the floor at the start
        for b in range(B):   # raised only as far as the terrain under it needs (an object in the hands stays put)
            q[b, a + 2] += max(0.0, ground_height(m, d, q[b, a:a + 2], orad) + 0.002 - low[b])
            if mode != "puppet":
                r = jadr("floating_base_joint")
                q[b, r + 2] += ground_height(m, d, q[b, r:r + 2], 0.2)
    extra = kw.get("extra", ())
    if extra:   # (step 11) each extra object upright on the floor (or terrain), 5 to 40 cm beyond the clip object's
        # circle, at least 0.3 m plus its radius from the pelvis path of the window, at a random heading
        import zlib
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        oi = json.loads((data / obj / "asset.json").read_text())
        orad = float(np.linalg.norm(np.abs(np.array(oi["bounds"])[:, :2]).max(0)))
        for k, o in enumerate(extra):
            ei = json.loads((data / o / "asset.json").read_text())
            eb = np.array(ei["bounds"])
            erad = float(np.linalg.norm(np.abs(eb[:, :2]).max(0)))
            ax = jadr(f"objx{k}")
            for b in range(B):
                path = rp[b, :, :2]
                best, bc = None, -np.inf
                for _ in range(400):
                    r, phi = rng.uniform(orad + erad + 0.05, orad + erad + 0.40), rng.uniform(0, 2 * np.pi)
                    xy = op[b, :2] + r * np.array([np.cos(phi), np.sin(phi)])
                    c = np.linalg.norm(path - xy, axis=1).min() - (0.3 + erad)
                    for j in range(k):   # and clear of the extra objects placed before it
                        aj = jadr(f"objx{j}")
                        c = min(c, np.linalg.norm(q[b, aj:aj + 2] - xy) - 2 * erad)
                    if c > bc:
                        best, bc = xy, c
                    if c > 0:
                        break
                yaw = rng.uniform(0, 2 * np.pi)
                q[b, ax:ax + 2] = best
                q[b, ax + 2] = -eb[0, 2] + 0.002 + (ground_height(m, d, best, erad) if kw.get("terrain") else 0.0)
                q[b, ax + 3:ax + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    artic = kw.get("artic", ())
    if artic:   # (step 21) each articulated object where the clip's object passes in the second half of the window,
        # within reach of its sweep, clear of the object, the pelvis and the others at the start
        import zlib
        rng = np.random.default_rng(zlib.crc32(name.encode()) + 21)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        info = json.loads((data / obj / "asset.json").read_text())
        orad = float(np.linalg.norm(np.abs(np.array(info["bounds"])[:, :2]).max(0)))
        opath = W["obj_pos_w"][:B, :T + 1, :2].astype(np.float64) + np.asarray(away)
        for k, art in enumerate(artic):
            ra = art["radius"]
            ax = jadr(art["root"])
            for b in range(B):
                best, bc = None, -np.inf
                for _ in range(600):
                    t_ = rng.integers((T + 1) // 2, T + 1)
                    r, phi = rng.uniform(0.0, orad + ra), rng.uniform(0, 2 * np.pi)
                    xy = opath[b, t_] + r * np.array([np.cos(phi), np.sin(phi)])
                    c = min(np.linalg.norm(op[b, :2] - xy) - (orad + ra + 0.03),
                            np.linalg.norm(rp[b, 0, :2] - xy) - (0.35 + ra))
                    for j in range(k):
                        aj = jadr(artic[j]["root"])
                        c = min(c, np.linalg.norm(q[b, aj:aj + 2] - xy) - (artic[j]["radius"] + ra + 0.02))
                    if c > bc:
                        best, bc = xy, c
                    if c > 0:
                        break
                yaw = rng.uniform(0, 2 * np.pi)
                q[b, ax:ax + 2] = best
                q[b, ax + 2] = art["z"] + 0.002 + (ground_height(m, d, best, ra, dense=dense_ground)
                                                   if kw.get("terrain") else 0.0)
                q[b, ax + 3:ax + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
                for jn, (lo, hi) in art.get("init", {}).items():
                    q[b, jadr(jn)] = rng.uniform(lo, hi)
    v = np.zeros((B, m.nv))
    substeps = int(round(CONTROL_DT / timestep))
    q, v = settle(xml, q, v, tgt[:, 0], substeps, seconds=0.4)
    worse = np.zeros(B, bool)
    if kw.get("terrain"):
        # the terrain is one for all worlds: where it lifts an object into the hands holding it at floor level, the
        # settled start has the hand deep in the object (stage 4's clips: at most 9 mm). Those windows go last
        # (validation takes the first HOI_WORLDS); the others keep their order.
        ob = m.body("obj").id
        for b in range(B):
            d.qpos[:] = q[b]
            mujoco.mj_forward(m, d)
            for i in range(d.ncon):
                b1, b2 = m.geom_bodyid[d.contact.geom1[i]], m.geom_bodyid[d.contact.geom2[i]]
                if ob in (b1, b2) and 0 not in (b1, b2) and d.contact.dist[i] < -0.012:
                    worse[b] = True
        order = np.argsort(worse, kind="stable")
        q, v, tgt = q[order], v[order], tgt[order]
    U = np.transpose(tgt[:, 1:], (1, 0, 2))                             # (T, B, nu)
    meta = dict(obj=obj, mode=mode, notes=notes, clips=[str(c) for c in W["clip"][:B][order]],
                starts=[int(s) for s in W["start"][:B][order]], contact=float(W["contact"][:B].mean()),
                lifted=float(W["lifted"][:B].mean()), pickups=int(W["pickup"][:B].sum()), nv=int(m.nv), npair=int(m.npair), parts=int(m.body("obj").geomnum[0]))
    if max_contacts:
        meta["max_contacts"] = int(max_contacts)
    if kw.get("terrain"):
        meta["terrain_geoms"] = len(kw["terrain"])
        meta["terrain_lifted_into_hands"] = int(worse.sum())
    if extra:
        meta["extra"] = list(extra)
    return Scene(name, stage, what, xml, viz(xml), q.astype(np.float32), v.astype(np.float32), U.astype(np.float32),
                 substeps, obj_bodies=("obj",) + tuple(f"objx{k}" for k in range(len(extra)))
                 + tuple(b for a in artic for b in a["bodies"]), meta=meta)


LABEL = {"smallbox": "a small box", "largebox": "a large box", "plasticbox": "a plastic crate", "suitcase": "a suitcase",
         "trashcan": "a trash can", "monitor": "a monitor", "smalltable": "a small table", "largetable": "a large table",
         "woodchair": "a wooden chair", "whitechair": "a white chair", "floorlamp": "a floor lamp",
         "clothesstand": "a clothes stand", "tripod": "a tripod"}


MAXCON = dict(plasticbox=128, woodchair=128)
LABEL_PH = {"book": "a book", "bowl": "a bowl", "chair": "a chair", "cup": "a cup", "cuttingboard": "a cutting board",
            "kettle": "a kettle", "knife": "a knife", "laptop": "a laptop", "pan": "a pan", "pot": "a pot",
            "potlid": "a pot lid", "salt": "a salt shaker"}


def stage4():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: g1_scene(name, *a, **kw)

    for o, label in LABEL.items():
        # the engine keeps 64 contacts per world unless told otherwise; the many-piece objects reach more
        add(f"s4_g1_{o}", o, max_contacts=MAXCON.get(o), what=f"G1 with Inspire hands replays OMOMO clips with {label}; the pelvis follows the clip "
                                   "on a servo base")
    for o in ("smallbox", "largebox", "suitcase"):
        add(f"s4_g1_{o}_free", o, mode="free",
            what=f"G1 with Inspire hands and {LABEL[o]}; free pelvis, joints replay the clip open loop (the robot falls)")
    add("s4_g1_smallbox_dt5ms", "smallbox", timestep=0.005,
        what="G1 replays OMOMO clips with a small box; 5 ms timestep (four substeps per control step, as in training)")
    add("s4_g1_largebox_pyramidal", "largebox", cone="pyramidal", impratio=1.0,
        what="G1 replays OMOMO clips with a large box; pyramidal friction cone, impratio 1")
    add("s4_g1_smallbox_feet", "smallbox", floor_robot=True,
        what="G1 replays OMOMO clips with a small box; the feet touch the floor although the pelvis is on the servo base "
             "(a stiff closed chain)")
    add("s4_g1_smallbox_self", "smallbox", self_collide=True,
        what="G1 replays OMOMO clips with a small box; the robot's own parts collide with each other too")
    add("s4_g1_suitcase_far5", "suitcase", away=(5.0, 0.0),
        what="G1 replays OMOMO clips with a suitcase; the whole scene 5 m from the world origin")
    # ParaHome: the clips' kitchen furniture is not in the scene, so an object that is let go falls to the floor
    if (DATA_PH / "summary.json").exists():
        for o in json.loads((DATA_PH / "summary.json").read_text()):
            add(f"s4_ph_{o}", o, data=DATA_PH, max_contacts=128,
                what=f"G1 with Inspire hands replays ParaHome clips (measured glove fingers) with {LABEL_PH.get(o, o)}; "
                     "the pelvis follows the clip on a servo base, the kitchen furniture is left out")
    return S
