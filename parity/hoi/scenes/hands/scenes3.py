"""Stage 3 scenes: a floating hand with fingers and one free object.

The hand model is taken as published (MuJoCo Menagerie's Shadow hand; the Inspire hand of the G1 model), mounted on a
six-joint floating base (three slides, three hinges, position servos), put in a scene with a floor and an object, and
passed through NablaEngine's own converter (nablaengine.envs.convert.to_engine), which turns the contype / conaffinity
collisions into explicit pairs: finger against finger, hand against object, hand against floor, object against floor.
MuJoCo and the engine both run that converted model.

Controls are open loop: the base follows a path and the finger servos move between a few hand poses.
"""
import copy
import os
import re
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import mujoco
import numpy as np

from .. import CONTROL_DT, Scene, settle
from ..primitives.scenes2 import MESHES, track

ASSETS = Path(os.environ.get("HOI_ASSETS", Path.home() / ".cache" / "nablaengine" / "hoi" / "assets"))
SHELL, OBJ_SHELL, CORE = "0.88 0.48 0.16 0.38", "0.05 0.31 0.54 0.38", "0.12 0.62 0.33 1"

FLOOR = """
    <light pos="0.5 -0.5 2.5" dir="-0.2 0.2 -1" diffuse="0.28 0.28 0.28" specular="0 0 0"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="hoi_grid" friction="{mu} 0.005 0.0001"/>"""
ASSET = """
    <texture name="hoi_sky" type="skybox" builtin="gradient" rgb1="0.97 0.975 0.985" rgb2="0.90 0.915 0.94" width="64" height="64"/>
    <texture name="hoi_grid" type="2d" builtin="checker" rgb1="0.80 0.82 0.85" rgb2="0.70 0.72 0.76" width="256" height="256"/>
    <material name="hoi_grid" texture="hoi_grid" texrepeat="20 20" reflectance="0"/>"""
VISUAL = """<visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.42 0.42 0.42" specular="0 0 0"/></visual>"""

OBJECTS = {
    # geom attributes, half height (the object stands on the floor), mass
    "can": ('type="cylinder" size="0.030 0.08"', 0.08, 0.15),
    "thincan": ('type="cylinder" size="0.022 0.08"', 0.08, 0.10),
    "box": ('type="box" size="0.026 0.026 0.08"', 0.08, 0.15),
    "pill": ('type="capsule" size="0.028 0.055"', 0.083, 0.15),
    "ball": ('type="sphere" size="0.035"', 0.035, 0.10),
    "cube": ('type="box" size="0.03 0.03 0.03"', 0.03, 0.15),
    "prism": ('type="mesh" mesh="hoi_prism"', 0.08, 0.15),
    "rock": ('type="mesh" mesh="hoi_rock"', 0.04, 0.12),
    "egg": ('type="ellipsoid" size="0.03 0.034 0.045"', 0.045, 0.10),   # (step 32)
}


def _mesh_assets():
    a = np.arange(8) * np.pi / 4
    prism = np.array([(0.03 * np.cos(t), 0.03 * np.sin(t), z) for z in (-0.08, 0.08) for t in a])
    rock = MESHES["rock"] * np.array([0.6, 0.7, 1.0])
    rock = rock - np.array([0, 0, rock[:, 2].min() + 0.04])
    f = lambda v: " ".join(f"{x:.6g}" for x in v.ravel())
    return f'<mesh name="hoi_prism" vertex="{f(prism)}"/><mesh name="hoi_rock" vertex="{f(rock)}"/>'


class Hand:
    """root: the hand's top body. mount_quat: that body in the base frame so that, with the base at zero, the fingers
    point along +x, the palm faces +y and the thumb side is up. palm: (body, point in its frame) at the centre of the
    palm surface. tip: the index finger's last body. thumb: what the thumb's servo names contain. grasp / ranges: the
    side-grasp parameters and the box hoi.tune3 --search draws them from."""

    def __init__(self, name, load, root, mount_quat, poses, palm, tip, thumb, grasp, ranges, wrap):
        self.name, self.load, self.root, self.mount_quat, self.poses, self.palm = name, load, root, mount_quat, poses, palm
        self.tip, self.thumb, self.grasp, self.ranges, self.wrap = tip, thumb, grasp, ranges, wrap


def _load_shadow():
    path = ASSETS / "mujoco_menagerie/shadow_hand/right_hand.xml"
    root = ET.parse(path).getroot()
    comp = root.find("compiler")
    comp.set("meshdir", str((path.parent / comp.get("meshdir", ".")).resolve()))
    return root


INSPIRE_DRIVEN = ("thumb_proximal_yaw", "thumb_proximal_pitch", "index_proximal", "middle_proximal", "ring_proximal",
                  "pinky_proximal")


def _load_inspire():
    """The right Inspire hand cut out of the G1 + Inspire model (body R_hand_base_link with its meshes and the six
    joint couplings). That model has no actuators: the six driven joints get position servos here, and every hand
    joint a little armature and damping (the finger links weigh 2 to 7 g)."""
    path = ASSETS / "g1_inspire/g1_inspire.xml"
    src = ET.parse(path).getroot()
    hand = next(b for b in src.iter("body") if b.get("name") == "R_hand_base_link")
    root = ET.Element("mujoco", model="inspire_right")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true",
                  meshdir=str((path.parent / src.find("compiler").get("meshdir", ".")).resolve()))
    ET.SubElement(root, "option", cone="elliptic", impratio="10")
    root.append(copy.deepcopy(src.find("default")))
    used = {g.get("mesh") for g in hand.iter("geom") if g.get("mesh")}
    asset = ET.SubElement(root, "asset")
    for el in src.find("asset"):
        if (el.tag == "mesh" and el.get("name") in used) or el.tag == "material":
            asset.append(copy.deepcopy(el))
    hand = copy.deepcopy(hand)
    hand.set("childclass", "g1")
    for j in hand.iter("joint"):
        j.set("armature", "0.002")
        j.set("damping", "0.02")
    ET.SubElement(root, "worldbody").append(hand)
    eq = ET.SubElement(root, "equality")
    for e in src.find("equality"):
        if e.get("joint1", "").startswith("R_"):
            eq.append(copy.deepcopy(e))
    act = ET.SubElement(root, "actuator")
    for n in INSPIRE_DRIVEN:
        j = next(j for j in hand.iter("joint") if j.get("name") == f"R_{n}_joint")
        ET.SubElement(act, "position", name=f"R_A_{n}", joint=f"R_{n}_joint", kp="5", kv="0.2", ctrlrange=j.get("range"),
                      forcerange="-1 1")
    return root


def _shadow_poses():
    """Finger servo targets by actuator name (unnamed ones are 0)."""
    fingers = lambda j3, j0, j4=0.0: {f"rh_A_{f}J3": j3 for f in ("FF", "MF", "RF", "LF")} | {
        f"rh_A_{f}J0": j0 for f in ("FF", "MF", "RF", "LF")} | {f"rh_A_{f}J4": j4 for f in ("FF", "MF", "RF", "LF")}
    return {
        "open": {},
        "pre": fingers(0.1, 0.1),
        "fist": fingers(1.5, 3.0) | {"rh_A_THJ5": 0.2, "rh_A_THJ4": 1.2, "rh_A_THJ2": 0.6, "rh_A_THJ1": 0.5},
        "point": fingers(1.5, 3.0) | {"rh_A_FFJ3": 0.0, "rh_A_FFJ0": 0.0, "rh_A_THJ5": 0.2, "rh_A_THJ4": 1.2,
                                      "rh_A_THJ2": 0.6, "rh_A_THJ1": 0.5},
        "pinch": {"rh_A_FFJ3": 0.75, "rh_A_FFJ0": 1.2, "rh_A_MFJ3": 0.75, "rh_A_MFJ0": 1.2, "rh_A_THJ5": 0.55,
                  "rh_A_THJ4": 1.22, "rh_A_THJ2": 0.25, "rh_A_THJ1": 0.35},
    }


def _wrap_shadow(g):
    f = ("FF", "MF", "RF", "LF")
    return ({f"rh_A_{x}J3": g["j3"] for x in f} | {f"rh_A_{x}J0": g["j0"] for x in f} | {
        "rh_A_LFJ5": g["lf5"], "rh_A_THJ5": g["th5"], "rh_A_THJ4": g["th4"], "rh_A_THJ2": g["th2"], "rh_A_THJ1": g["th1"]})


def _wrap_inspire(g):
    return {f"R_A_{x}_proximal": g["fing"] for x in ("index", "middle", "ring", "pinky")} | {
        "R_A_thumb_proximal_yaw": g["yaw"], "R_A_thumb_proximal_pitch": g["pitch"]}


def _inspire_poses():
    fingers = lambda v: {f"R_A_{x}_proximal": v for x in ("index", "middle", "ring", "pinky")}
    return {
        "open": {},
        "pre": {},
        "fist": fingers(1.6) | {"R_A_thumb_proximal_yaw": 1.2, "R_A_thumb_proximal_pitch": 0.5},
        "point": fingers(1.6) | {"R_A_index_proximal": 0.0, "R_A_thumb_proximal_yaw": 1.2, "R_A_thumb_proximal_pitch": 0.5},
    }


HANDS = {
    "shadow": Hand(
        "shadow", _load_shadow, "rh_forearm", "0.5 0.5 0.5 0.5", _shadow_poses(), ("rh_palm", (0.0, -0.012, 0.055)),
        tip="rh_ffdistal", thumb="TH",
        grasp=dict(dx=0.013, dy=0.007, j3=1.564, j0=2.641, th5=-0.029, th4=0.689, th2=0.578, th1=0.113, lead=0.125, lf5=0.473),
        ranges=dict(dx=(-0.01, 0.05), dy=(0.0, 0.02), j3=(0.6, 1.57), j0=(1.0, 3.1), th5=(-1.0, 1.0), th4=(0.3, 1.22),
                    th2=(-0.3, 0.7), th1=(0.0, 1.3), lead=(-0.3, 0.3), lf5=(0.0, 0.6)), wrap=_wrap_shadow),
    "inspire": Hand(
        "inspire", _load_inspire, "R_hand_base_link", "0 0.7071068 -0.7071068 0", _inspire_poses(),
        (None, (0.095, 0.02, 0.0)), tip="R_index_intermediate", thumb="thumb",
        grasp=dict(dx=0.037, dy=0.007, fing=1.208, yaw=1.016, pitch=0.509, lead=-0.213),
        ranges=dict(dx=(-0.03, 0.04), dy=(0.0, 0.02), fing=(0.6, 1.7), yaw=(0.6, 1.3), pitch=(0.0, 0.6), lead=(-0.3, 0.3)),
        wrap=_wrap_inspire),
}


def _base(prefix, inner, kp_lin, kv_lin, kp_rot, kv_rot):
    """Six one-joint bodies around `inner` (an Element), outermost first, and their position servos."""
    inert = dict(pos="0 0 0", mass="0.05", diaginertia="1e-4 1e-4 1e-4")
    spec = [("x", "slide", "1 0 0"), ("y", "slide", "0 1 0"), ("z", "slide", "0 0 1"), ("rx", "hinge", "1 0 0"),
            ("ry", "hinge", "0 1 0"), ("rz", "hinge", "0 0 1")]
    top = cur = None
    for n, typ, ax in spec:
        b = ET.Element("body", name=f"{prefix}base_{n}")
        ET.SubElement(b, "joint", name=f"{prefix}base_{n}", type=typ, axis=ax, damping="0", armature="0.01")
        ET.SubElement(b, "inertial", **inert)
        if cur is None:
            top = b
        else:
            cur.append(b)
        cur = b
    cur.append(inner)
    acts = [ET.Element("position", name=f"{prefix}base_a{n}", joint=f"{prefix}base_{n}",
                       kp=str(kp_lin if typ == "slide" else kp_rot), kv=str(kv_lin if typ == "slide" else kv_rot))
            for n, typ, _ in spec]
    return top, acts


def compose(hand, obj, timestep=0.002, mu_floor=0.8, mu_obj=1.0, mass=None, obj_condim=3, iterations=50, cone=None,
            impratio=None, noslip=0, frictionloss=None, integrator="implicitfast", multiccd=True):
    """The MJCF text of hand + floating base + floor + object, before conversion."""
    H = HANDS[hand]
    root = H.load()
    for k in list(root.findall("keyframe")):
        root.remove(k)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", str(timestep))
    opt.set("integrator", integrator)
    if not multiccd:               # one contact point per convex pair (MuJoCo's default is several)
        flag = opt.find("flag")
        (flag if flag is not None else ET.SubElement(opt, "flag")).set("multiccd", "disable")
    if frictionloss is not None:   # the hand's dry joint friction (Shadow: 0.01 N m), replaced
        for el in root.iter("joint"):
            if "frictionloss" in el.attrib:
                el.set("frictionloss", str(frictionloss))
    opt.set("iterations", str(iterations))
    opt.set("ls_iterations", "20")
    if cone:
        opt.set("cone", cone)
    if impratio:
        opt.set("impratio", str(impratio))
    if noslip:
        opt.set("noslip_iterations", str(noslip))
    for el in root.findall("visual"):
        root.remove(el)
    root.append(ET.fromstring(VISUAL))
    asset = root.find("asset")
    for el in ET.fromstring(f"<a>{ASSET}{_mesh_assets()}</a>"):
        asset.append(el)
    wb = root.find("worldbody")
    hroot = next(b for b in wb.findall("body") if b.get("name") == H.root)
    wb.remove(hroot)
    hroot.set("pos", "0 0 0")
    hroot.set("quat", H.mount_quat)
    base, acts = _base("", hroot, 20000.0, 800.0, 400.0, 20.0)
    for el in ET.fromstring(f"<a>{FLOOR.format(mu=mu_floor)}</a>"):
        wb.append(el)
    wb.append(base)
    gattr, hz, m0 = OBJECTS[obj]
    wb.append(ET.fromstring(
        f'<body name="obj"><freejoint name="obj"/><geom name="obj" {gattr} mass="{mass or m0}" condim="{obj_condim}" '
        f'friction="{mu_obj} 0.01 0.0001" rgba="0.2 0.5 0.85 1"/></body>'))
    act = root.find("actuator")
    for a in acts:
        act.append(a)
    # hand parts that already overlap with the fingers straight (the Inspire palm and thumb hulls do, by 2 mm) would
    # be in contact for the whole clip, with a contact point that no collision routine pins down: leave those pairs
    # out, as one does when preparing a robot model
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    rest = sorted({tuple(sorted((int(m.geom_bodyid[c.geom[0]]), int(m.geom_bodyid[c.geom[1]])))) for c in d.contact[:d.ncon]})
    rest = [(a, b) for a, b in rest if a != 0 and ob not in (a, b)]
    if rest:
        con = root.find("contact")
        if con is None:
            con = ET.SubElement(root, "contact")
        for a, b in rest:
            ET.SubElement(con, "exclude", body1=m.body(a).name, body2=m.body(b).name)
    return ET.tostring(root, encoding="unicode"), [f"{m.body(a).name} - {m.body(b).name}" for a, b in rest]


GEOM_INVW = re.compile(r'\s*<numeric name="nablaengine_geom_invweight"[^>]*/>')


def convert(xml, geom_invweight=False):
    """NablaEngine's converter: explicit pairs, static bodies fused. Returns (converted MJCF text, notes).

    Fusing a jointless body into its parent changes the inverse weight MuJoCo gives the contacts of its shapes, and
    with it their stiffness. The converter therefore writes the unfused value of such shapes into a custom field
    (nablaengine_geom_invweight) that the engine reads and MuJoCo ignores: the engine then follows the unfused robot,
    and MuJoCo on the converted file does not (the G1's hand base against an object: contact forces 12 to 18% apart).
    A comparison needs one model for both, so the field is dropped here unless geom_invweight is set."""
    from nablaengine.envs import convert as cv
    c = cv.to_engine(xml)
    out = c.xml
    if not geom_invweight:
        out = re.sub(r"\s*<custom>\s*</custom>", "", GEOM_INVW.sub("", out))
    return out, [str(n) for n in c.notes]


def viz(xml):
    """The converted scene with every moving body twice: as it is (translucent, MuJoCo's state) and a copy with the
    prefix ghost_ (solid green, the engine's state; its primitive shapes 7% smaller). Collision shapes only."""
    root = ET.fromstring(xml)
    for tag in ("actuator", "tendon", "equality", "contact", "sensor", "keyframe", "custom"):
        for el in root.findall(tag):
            root.remove(el)
    wb = root.find("worldbody")

    def dress(body, rgba, prefix, scale):
        for el in body.iter():
            if prefix and el.get("name"):
                el.set("name", prefix + el.get("name"))
        for parent in body.iter():
            for g in list(parent.findall("geom")):
                if g.get("group") == "2":       # the visual meshes
                    parent.remove(g)
                    continue
                g.set("group", "0")
                g.set("rgba", rgba)
                g.attrib.pop("material", None)
                if scale != 1.0 and g.get("size") and g.get("type", "sphere") != "mesh":
                    g.set("size", " ".join(f"{scale * float(x):.6g}" for x in g.get("size").split()))
            for s in list(parent.findall("site")):
                parent.remove(s)

    is_obj = lambda b: (b.get("name") or "").startswith(("obj", "h2_obj"))
    for b in list(wb.findall("body")):
        g = copy.deepcopy(b)
        dress(b, OBJ_SHELL if is_obj(b) else SHELL, "", 1.0)
        dress(g, CORE, "ghost_", 0.93)
        wb.append(g)
    for f in list(wb.findall("frame")):   # bodies attached through a frame (stage 15's second hand): the frame copied too
        gf = copy.deepcopy(f)
        if gf.get("name"):
            gf.set("name", "ghost_" + gf.get("name"))
        for b in f.findall("body"):
            dress(b, OBJ_SHELL if is_obj(b) else SHELL, "", 1.0)
        for b in gf.findall("body"):
            dress(b, CORE, "ghost_", 0.93)
        wb.append(gf)
    opt = root.find("option")
    flag = opt.find("flag") if opt is not None else None
    if opt is not None:
        (flag if flag is not None else ET.SubElement(opt, "flag")).set("contact", "disable")
    return ET.tostring(root, encoding="unicode")


def _ctrl_index(m):
    return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}


def _pose_ctrl(m, pose):
    idx = _ctrl_index(m)
    u = np.zeros(m.nu)
    for k, v in pose.items():
        lo, hi = m.actuator_ctrlrange[idx[k]]
        u[idx[k]] = np.clip(v, lo, hi) if m.actuator_ctrllimited[idx[k]] else v
    return u


def palm_point(m, hand):
    """The palm centre and the hand axes in the base frame at the zero pose: (point, fingers, palm normal, thumb side)."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    body, local = HANDS[hand].palm
    if body is None:            # given in the base frame (the hand's root has no joint and is fused into the base)
        return np.array(local)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    return d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(local)


def hand_scene(name, hand, obj, kind="wrap", what="", B=64, seconds=3.2, seed=0, standoff=(0.0, 0.045, 0.0),
               closure=(0.9, 1.1), grasp=None, edit=None, obj_z=0.0, place=None, extra_bodies=(), stage=3, target=None,
               pull=None, **kw):
    """kind: wrap (side grasp of a standing object: approach, close, lift, carry, lower, open), poke (the index finger
    pushes the object along the floor), fist (the hand closes on the object from the side and squeezes without
    lifting), pull (step 20: approach, close, move the hand by pull[b] metres towards itself, -y, or away if negative,
    open, withdraw). target (step 20): dict(radius, z) of what the hand grasps when that is not the free object, e.g. a
    handle standing at the origin; the free object is then put elsewhere by place."""
    rng = np.random.default_rng(zlib.crc32(name.encode()) + seed)
    H = HANDS[hand]
    timestep = kw.get("timestep", 0.002)
    away = kw.pop("away", (0.0, 0.0))                 # the whole scene moved this far from the world origin (m)
    xml0, excluded = compose(hand, obj, **kw)
    if edit is not None:   # (scenes7) more objects and fixed geoms, added before the conversion
        xml0 = edit(xml0)
    xml, notes = convert(xml0)
    m = mujoco.MjModel.from_xml_string(xml)
    idx = _ctrl_index(m)
    base_i = [idx[f"base_a{n}"] for n in ("x", "y", "z", "rx", "ry", "rz")]
    T = int(round(seconds / CONTROL_DT))
    hz = OBJECTS[obj][1]
    palm = palm_point(m, hand)                        # in the base frame at zero base pose
    one = np.ones(B)
    # object at the origin (plus a little scatter); the base goes where the palm centre meets the object's side
    oxy = rng.uniform(-0.004, 0.004, (B, 2))
    radius = {"can": 0.030, "thincan": 0.022, "box": 0.026, "pill": 0.028, "ball": 0.035, "cube": 0.03, "prism": 0.03,
              "rock": 0.03, "egg": 0.03}[obj]
    zc = np.clip(hz + rng.uniform(-0.01, 0.01, B), 0.062, None) if kind != "poke" else hz * one
    if target is not None:
        radius = target["radius"]
        zc = target["z"] + rng.uniform(-0.01, 0.01, B)
    zc = zc + obj_z                                   # (scenes7) the object stands on a block of this height
    floor_z = 0.004 - _lowest(m)                      # base height at which the hand clears the floor by 4 mm
    G = dict(H.grasp, **(grasp or {}))
    grasp = np.stack([oxy[:, 0] - palm[0] - G["dx"] + rng.uniform(-0.003, 0.003, B),
                      oxy[:, 1] - palm[1] - radius - G["dy"] + rng.uniform(-0.002, 0.002, B),
                      np.maximum(zc - palm[2] + standoff[2], floor_z)], -1)
    if target is not None:          # (step 20) where the handle stands in y in each world
        grasp[:, 1] += np.asarray(target.get("y", 0.0))
    back = grasp - np.array([0.0, standoff[1] + 0.02, 0.0])
    poses = {k: _pose_ctrl(m, v) for k, v in (H.poses | {"wrap": H.wrap(G)}).items()}
    thumb = np.array([H.thumb in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)])
    c = rng.uniform(closure[0], closure[1], B)
    U = np.zeros((T, B, m.nu))

    def fingers(times, names, scale=None, thumb_times=None):
        t = np.arange(T) * CONTROL_DT
        P = np.stack([poses[n] for n in names])                      # (K, nu)
        for b in range(B):
            Pb = P.copy()
            if scale is not None:
                for k, n in enumerate(names):
                    if n in scale:
                        Pb[k] = poses["pre"] + c[b] * (P[k] - poses["pre"])
            for a in range(m.nu):
                U[:, b, a] = np.interp(t, thumb_times if thumb[a] and thumb_times is not None else times, Pb[:, a])

    if kind == "wrap":
        lift = rng.uniform(0.05, 0.14, B)
        dx, dy = rng.uniform(-0.08, 0.08, B), rng.uniform(-0.08, 0.08, B)
        times = np.stack([t * one for t in (0.0, 0.5, 1.0, 1.2, 1.8, 2.3, 2.8, 3.0, 3.2)])
        up = np.stack([0 * one, 0 * one, lift], -1)
        mv = np.stack([dx, dy, 0 * one], -1)
        P = np.stack([back, grasp, grasp, grasp, grasp + up, grasp + up + mv, grasp + mv + np.array([0, 0, 0.003]),
                      grasp + mv + np.array([0, 0, 0.003]), back + mv])
        ld = G["lead"]    # > 0: the thumb closes after the fingers, < 0: before
        fingers((0.0, 0.5 + max(-ld, 0), 0.95 + max(-ld, 0) * 0.5, 2.8, 3.0, 3.2), ("pre", "pre", "wrap", "wrap", "pre", "pre"),
                scale={"wrap"}, thumb_times=(0.0, 0.5 + max(ld, 0), 0.95 + max(ld, 0) * 0.5, 2.8, 3.0, 3.2))
        meta = dict(lift=lift.tolist())
    elif kind == "fist":
        times = np.stack([t * one for t in (0.0, 0.5, 2.6, 3.2)])
        P = np.stack([back, grasp, grasp, back])
        fingers((0.0, 0.5, 1.0, 1.6, 2.2, 2.6, 3.0), ("pre", "pre", "wrap", "pre", "wrap", "wrap", "pre"), scale={"wrap"})
        meta = {}
    elif kind == "pull":
        dist = np.asarray(pull, float)
        speed = rng.uniform(0.08, 0.15, B)
        t2 = 1.2 + np.abs(dist) / speed
        assert t2.max() < 2.55, "pull too long for the clip"
        times = np.stack([0 * one, 0.5 * one, 1.2 * one, t2, 2.95 * one, 3.2 * one])
        d3 = np.stack([0 * one, dist, 0 * one], -1)
        P = np.stack([back, grasp, grasp, grasp - d3, grasp - d3, back - d3])
        ld = G["lead"]
        fingers((0.0, 0.5 + max(-ld, 0), 0.95 + max(-ld, 0) * 0.5, 2.6, 2.85, 3.2), ("pre", "pre", "wrap", "wrap", "pre", "pre"),
                scale={"wrap"}, thumb_times=(0.0, 0.5 + max(ld, 0), 0.95 + max(ld, 0) * 0.5, 2.6, 2.85, 3.2))
        meta = dict(pull=dist.tolist())
    else:  # poke: the pointing index finger, hand pitched down, pushes the object along +x
        pitch = 0.45
        tip = _fingertip(m, poses["point"], pitch, H.tip)   # index fingertip in the base frame, hand in the point pose
        h = np.clip(rng.uniform(0.3, 0.8, B) * 2 * hz, 0.02, None) + obj_z
        yoff = rng.uniform(-0.6, 0.6, B) * radius
        start = np.stack([oxy[:, 0] - radius - 0.03 - tip[0], oxy[:, 1] + yoff - tip[1],
                          np.maximum(h - tip[2], 0.004 - _lowest(m, pitch))], -1)
        travel = rng.uniform(0.06, 0.16, B)
        speed = np.exp(rng.uniform(np.log(0.08), np.log(0.4), B))
        t1 = 0.4 + (travel + 0.03) / speed
        times = np.stack([0 * one, 0.4 * one, t1, t1 + 0.3, np.maximum(t1 + 0.3 + 0.5, 3.2)])
        fwd = np.stack([travel + 0.03, 0 * one, 0 * one], -1)
        P = np.stack([start, start, start + fwd, start + fwd, start])
        fingers((0.0, seconds), ("point", "point"))
        meta = dict(speed=speed.tolist())
    xyz = track(T, times, P)
    for k in range(3):
        U[:, :, base_i[k]] = xyz[:, :, k]
    wob = rng.uniform(-0.08, 0.08, (B, 3)) if kind != "poke" else np.zeros((B, 3))
    for k in range(3):
        U[:, :, base_i[3 + k]] = wob[:, k] * (kind == "wrap") * np.clip((np.arange(T)[:, None] * CONTROL_DT - 1.2) / 0.6, 0, 1) \
            * np.clip((2.8 - np.arange(T)[:, None] * CONTROL_DT) / 0.5, 0, 1)
    if kind == "poke":
        U[:, :, base_i[4]] = pitch

    # start state: base at its first target, fingers at their first targets, object standing on the floor
    q = np.tile(m.qpos0, (B, 1))
    v = np.zeros((B, m.nv))
    jadr = lambda n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
    for k, n in enumerate(("x", "y", "z")):
        q[:, jadr(f"base_{n}")] = xyz[0, :, k]
    if kind == "poke":
        q[:, jadr("base_ry")] = pitch
    a = jadr("obj")
    q[:, a:a + 2] = oxy
    q[:, a + 2] = hz + 0.001 + obj_z
    yaw = rng.uniform(0, 2 * np.pi, B)
    q[:, a + 3], q[:, a + 6] = np.cos(yaw / 2), np.sin(yaw / 2)
    if place is not None:   # (scenes7) the start poses of the extra objects
        place(q, m, rng, jadr)
    substeps = int(round(CONTROL_DT / timestep))
    if tuple(away) != (0.0, 0.0):
        r = ET.fromstring(xml)
        next(e for e in r.iter("body") if e.get("name") == "base_x").set("pos", f"{away[0]} {away[1]} 0")
        xml = ET.tostring(r, encoding="unicode")
        q[:, a:a + 2] += np.asarray(away)
    q, v = settle(xml, q, v, U[0], substeps, seconds=0.6)
    return Scene(name, stage, what, xml, viz(xml), q.astype(np.float32), v.astype(np.float32), U.astype(np.float32), substeps,
                 obj_bodies=("obj",) + tuple(extra_bodies), meta=dict(meta, hand=hand, obj=obj, kind=kind, notes=notes, excluded_rest_contacts=excluded))


def _lowest(m, pitch=0.0):
    """Height of the hand's lowest point with the base at zero (and pitched about y), fingers straight: from the
    bounding boxes of its collision shapes."""
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_ry")]] = pitch
    mujoco.mj_forward(m, d)
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    lo = np.inf
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in (0, ob) or m.geom_group[g] == 2:
            continue
        R = d.geom_xmat[g].reshape(3, 3)
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        lo = min(lo, float(d.geom_xpos[g, 2] + R[2] @ c - np.abs(R[2]) @ h))
    return lo


def _fingertip(m, ctrl_pose, pitch=0.0, body="rh_ffdistal"):
    """The index fingertip (the point of its last body that reaches furthest along x) with the base at zero but
    pitched about y and the fingers at the joint angles a servo pose asks for: the joints of a tendon servo share its
    target equally, coupled joints follow their joint equality."""
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "base_ry")]] = pitch
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] = ctrl_pose[i]
        elif m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON:
            t = m.actuator_trnid[i, 0]
            js = [int(m.wrap_objid[w]) for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])]
            for j in js:
                d.qpos[m.jnt_qposadr[j]] = ctrl_pose[i] / len(js)
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT and m.eq_obj2id[e] >= 0:
            x = d.qpos[m.jnt_qposadr[m.eq_obj2id[e]]] - m.qpos0[m.jnt_qposadr[m.eq_obj2id[e]]]
            a = m.jnt_qposadr[m.eq_obj1id[e]]
            d.qpos[a] = m.qpos0[a] + sum(float(m.eq_data[e, k]) * x ** k for k in range(5))
    mujoco.mj_forward(m, d)
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
    best = None
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_group[g] == 2:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R, x0 = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pt = x0 + R @ (c + h * np.array([sx, sy, sz]))
                    if best is None or pt[0] > best[0]:
                        best = pt
        ctr = x0 + R @ c
    return np.array([best[0], ctr[1], ctr[2]])


def stage3():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: hand_scene(name, *a, **kw)

    for h, hn in (("shadow", "Shadow hand"), ("inspire", "Inspire hand")):
        for o, label in (("cube", "a 6 cm cube"), ("can", "a standing can"), ("ball", "a ball")):
            add(f"s3_{h}_poke_{o}", h, o, kind="poke", what=f"{hn}, the index finger pushes {label}")
        for o, label in (("box", "a tall box"), ("pill", "a capsule"), ("can", "a can"), ("thincan", "a thin can"),
                         ("prism", "an 8-sided prism mesh")):
            add(f"s3_{h}_wrap_{o}", h, o, what=f"{hn} grasps {label} from the side, lifts, carries, puts down")
        for o, label in (("box", "a tall box"), ("pill", "a capsule"), ("can", "a can")):
            add(f"s3_{h}_fist_{o}", h, o, kind="fist", what=f"{hn} closes on {label} twice without lifting")
    for o, label in (("box", "a tall box"), ("pill", "a capsule")):
        add(f"s3_shadow_wrap_{o}_pyramidal", "shadow", o, cone="pyramidal", impratio=1,
            what=f"Shadow hand grasps {label}; pyramidal friction cone (the hand model's own setting is elliptic with "
                 "impratio 10)")
        add(f"s3_shadow_wrap_{o}_torsion", "shadow", o, obj_condim=4,
            what=f"Shadow hand grasps {label}; torsional friction on the object's contacts")
        add(f"s3_shadow_wrap_{o}_heavy", "shadow", o, mass=0.5, what=f"Shadow hand grasps {label} of 0.5 kg")
    # the Shadow model's own joint settings taken away one at a time, to see which of them a difference comes from
    add("s3_shadow_poke_ball_nofl", "shadow", "ball", kind="poke", frictionloss=0,
        what="Shadow hand, the index finger pushes a ball; the hand's dry joint friction (0.01 N m) set to zero")
    for h, hn in (("shadow", "Shadow hand"), ("inspire", "Inspire hand")):
        add(f"s3_{h}_wrap_box_single", h, "box", multiccd=False,
            what=f"{hn} grasps a tall box; one contact point per mesh pair (MuJoCo's multiccd switched off)")
    for d in (2, 8):   # single precision resolves positions to 6e-8 of their size: farther out, coarser contacts
        add(f"s3_shadow_poke_ball_far{d}", "shadow", "ball", kind="poke", away=(float(d), 0.0),
            what=f"Shadow hand, the index finger pushes a ball; the whole scene {d} m from the world origin")
    add("s3_shadow_poke_ball_pyramidal", "shadow", "ball", kind="poke", cone="pyramidal", impratio=1,
        what="Shadow hand, the index finger pushes a ball; pyramidal friction cone, impratio 1")
    return S
