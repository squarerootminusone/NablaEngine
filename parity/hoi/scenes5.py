"""Stage 5 scenes: the floating Shadow hand replays windows of the GRAB clips retargeted to it (ew/dexhand) next to the
clip's object on GRAB's table.

The hand is the set's own model (hand_xml below repeats ew/dexhand's edits of the Menagerie right hand: no wrist
joints, no forearm shapes, capsule fingertips, gravity compensation, finger servos 10 times stiffer and stronger).
The set drives the forearm through a mocap weld; here it sits on the six-joint servo base of step 3, which follows
the clip's forearm pose. The fingers follow the clip's servo targets. The object is GRAB's mesh as CoACD pieces with
the set's mass and inertia, on GRAB's 0.45 x 0.54 m table plate (top at z = 0); a floor 0.75 m below catches what
falls off. Each of the 64 worlds is another 3 s window (hoi.pick5): half start before the grasp, half in contact.
"""
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from .scenes import CONTROL_DT, Scene, settle
from .scenes3 import ASSET, ASSETS, VISUAL, _base, convert, viz

DATA = Path(os.environ.get("HOI_DATA5", (os.environ.get("SCRATCH") or os.path.expandvars("/iopsstor/scratch/cscs/$USER")) + "/nabla-hoi-20261209/data5"))
TABLE_HALF = (0.225, 0.27, 0.05)
FLOOR_Z = -0.75


def hand_xml(force_scale=10.0, hand_friction=1.0, gravcomp=True, tip_condim=4, capsule_tips=True,
             menagerie=False, self_collide=True):  # hand_friction None: Menagerie's
    """menagerie=True: the Menagerie hand as step 3 uses it (wrist joints, forearm shapes, mesh tips, own gains), only
    its keyframe removed. ew/dexhand's Shadow hand (supermimic.dexhand.hand.build_hand_xml + build_scene_spec's actuator and friction
    settings), without the free joint: MJCF text with absolute mesh paths."""
    path = ASSETS / "mujoco_menagerie/shadow_hand/right_hand.xml"
    xml = path.read_text()
    if menagerie:
        root = ET.fromstring(re.sub(r"\s*<keyframe>.*?</keyframe>", "", xml, flags=re.S))
        comp = root.find("compiler")
        comp.set("meshdir", str((path.parent / comp.get("meshdir", ".")).resolve()))
        return ET.tostring(root, encoding="unicode")
    xml = re.sub(r'\s*<joint class="wrist_[xy]" name="rh_WRJ[12]"/>', "", xml)
    xml = re.sub(r'\s*<position name="rh_A_WRJ[12]"[^>]*/>', "", xml)
    head = '<body name="rh_forearm" childclass="right_hand" quat="0 1 0 1">'
    assert head in xml
    xml = re.sub(r'(<body name="rh_forearm"[^>]*>\s*)<inertial mass="3"[^>]*/>',
                 r'\1<inertial mass="0.05" pos="0 0 0.15" diaginertia="1e-4 1e-4 1e-4"/>', xml)
    fore = re.search(r'<body name="rh_forearm".*?<body name="rh_wrist"', xml, re.S)
    xml = xml.replace(fore.group(0), re.sub(r"\s*<geom[^>]*?/>", "", fore.group(0), flags=re.S))
    if not capsule_tips:   # diagnostic: keep the Menagerie's mesh fingertips
        xml = xml.replace('mesh="f_distal_pst"/>', 'mesh="f_distal_pst" keep="1"/>').replace('mesh="th_distal_pst"/>', 'mesh="th_distal_pst" keep="1"/>')
    xml = xml.replace('<geom class="plastic_collision" type="mesh" mesh="f_distal_pst"/>',
                      '<geom class="plastic_collision" type="capsule" size="0.0085 0.0065" pos="0 0 0.0115" condim="4"/>')
    xml = xml.replace('<geom class="plastic_collision" type="mesh" mesh="th_distal_pst"/>',
                      '<geom class="plastic_collision" type="capsule" size="0.0095 0.0075" pos="0 0 0.0115" condim="4"/>')
    xml = xml.replace('pos="0 0 0.0115" condim="4"/>', f'pos="0 0 0.0115" condim="{tip_condim}"/>')
    xml = xml.replace(' keep="1"/>', '/>')
    xml = re.sub(r'\s*<exclude body1="rh_wrist" body2="rh_forearm"/>', "", xml)
    if gravcomp:
        xml = xml.replace("<body ", '<body gravcomp="1" ')
    xml = re.sub(r"\s*<keyframe>.*?</keyframe>", "", xml, flags=re.S)
    root = ET.fromstring(xml)
    comp = root.find("compiler")
    comp.set("meshdir", str((path.parent / comp.get("meshdir", ".")).resolve()))
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    for g in spec.geoms if hand_friction is not None else ():
        if g.contype or g.conaffinity:
            g.friction = (hand_friction, 0.005, 0.0001)
    if not self_collide:   # diagnostic: hand parts do not touch each other (they still touch the object and the table)
        for g in spec.geoms:
            if g.contype or g.conaffinity:
                g.conaffinity = 0
    for a in spec.actuators:
        lo, hi = a.forcerange
        a.forcerange = (lo * force_scale, hi * force_scale)
        a.gainprm[0] *= force_scale
        a.biasprm[1] *= force_scale
    spec.compile()
    return spec.to_xml()


def compose5(obj, mount_quat, timestep=0.002, iterations=50, cone="elliptic", impratio=10.0, mu_table=0.6, mass=None,
             table_xy=(0.0, 0.0), gravcomp=True, force_scale=10.0, density=1.0,
             tip_condim=4, hand_friction=1.0, table="box", base_gain=1.0, capsule_tips=True, menagerie=False,
             obj_box=False, self_collide=True, base_pos=(0.0, 0.0, 0.0), table_tilt=0.0, plank=None, pebbles=None):
    """The MJCF text of hand on its servo base + table + floor + object, before conversion."""
    root = ET.fromstring(hand_xml(force_scale=force_scale, gravcomp=gravcomp, tip_condim=tip_condim, hand_friction=hand_friction,
                                  capsule_tips=capsule_tips, menagerie=menagerie, self_collide=self_collide))
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    for k, v in (("timestep", timestep), ("integrator", "implicitfast"), ("iterations", iterations),
                 ("ls_iterations", 20), ("cone", cone), ("impratio", impratio)):
        opt.set(k, str(v))
    for el in root.findall("visual"):
        root.remove(el)
    root.append(ET.fromstring(VISUAL))
    asset = root.find("asset")
    for el in ET.fromstring(f"<a>{ASSET}</a>"):
        asset.append(el)
    wb = root.find("worldbody")
    fore = next(b for b in wb.findall("body") if b.get("name") == "rh_forearm")
    wb.remove(fore)
    fore.set("pos", "0 0 0")
    fore.set("quat", " ".join(f"{x:.9g}" for x in mount_quat))
    g = base_gain
    base, acts = _base("", fore, 20000.0 * g, 800.0 * g, 400.0 * g, 20.0 * g)
    base.set("pos", " ".join(f"{x:.9g}" for x in base_pos))   # the hand tree's root: the engine's Jacobian origin
    if gravcomp:
        # The forearm, wrist and palm have no joints here, so the converter fuses them into the base's last body. With
        # different gravcomp in one fused group it writes an offset (custom numeric nablaengine_gravcomp_offset) that
        # only the engine reads; MuJoCo applies the force at the COM. The same gravcomp on the base keeps the group
        # uniform, and both simulate one model.
        for b in base.iter("body"):
            b.set("gravcomp", "1")
    wb.append(ET.fromstring('<light pos="0.5 -0.5 2.5" dir="-0.2 0.2 -1" diffuse="0.28 0.28 0.28" specular="0 0 0"/>'))
    tx, ty, tz = TABLE_HALF
    if table == "plane":   # diagnostic: an endless plane at the table top instead of the plate
        wb.append(ET.fromstring(f'<geom name="table" type="plane" size="3 3 0.05" pos="{table_xy[0]} {table_xy[1]} 0" '
                                f'friction="{mu_table} 0.005 0.0001" rgba="0.6 0.55 0.5 1"/>'))
    elif table_tilt:   # (step 9) the plate turned by table_tilt degrees about y through its top centre: top z = -x tan
      th = np.radians(table_tilt)
      wb.append(ET.fromstring(f'<geom name="table" type="box" size="{tx} {ty} {tz}" '
                              f'pos="{table_xy[0] - tz * np.sin(th):.9g} {table_xy[1]} {-tz * np.cos(th):.9g}" '
                              f'quat="{np.cos(th / 2):.9g} 0 {np.sin(th / 2):.9g} 0" '
                              f'friction="{mu_table} 0.005 0.0001" rgba="0.6 0.55 0.5 1"/>'))
    else:
      wb.append(ET.fromstring(f'<geom name="table" type="box" size="{tx} {ty} {tz}" pos="{table_xy[0]} {table_xy[1]} {-tz}" '
                            f'friction="{mu_table} 0.005 0.0001" rgba="0.6 0.55 0.5 1"/>'))
    if plank:   # (step 9) a board lying on the table: x0 x1 y0 y1 (m) and thickness h
      x0, x1, y0, y1, h = plank
      wb.append(ET.fromstring(f'<geom name="plank" type="box" size="{(x1 - x0) / 2:.9g} {(y1 - y0) / 2:.9g} {h / 2:.9g}" '
                              f'pos="{(x0 + x1) / 2:.9g} {(y0 + y1) / 2:.9g} {h / 2:.9g}" '
                              f'friction="{mu_table} 0.005 0.0001" rgba="0.45 0.38 0.3 1"/>'))
    if pebbles:   # (step 17) pebbles half sunk into the flat table: a jittered grid of spheres
      for i, (px, py, pr) in enumerate(pebble_layout(table_xy, pebbles)):
        wb.append(ET.fromstring(f'<geom name="pebble_{i}" type="sphere" size="{pr:.6g}" pos="{px:.9g} {py:.9g} {-0.5 * pr:.9g}" '
                                f'friction="{mu_table} 0.005 0.0001" rgba="0.52 0.48 0.44 1"/>'))
    wb.append(ET.fromstring(f'<geom name="floor" type="plane" size="3 3 0.05" pos="0 0 {FLOOR_Z}" material="hoi_grid" '
                            'contype="4" conaffinity="2"/>'))
    wb.append(base)
    info = json.loads((DATA / obj / "asset.json").read_text())
    parts = sorted((DATA / obj).glob("part_*.obj"))
    for i, f in enumerate(parts):
        ET.SubElement(asset, "mesh", name=f"obj_part_{i}", file=str(f.resolve()))
    body = ET.SubElement(wb, "body", name="obj")
    ET.SubElement(body, "freejoint", name="obj")
    if obj_box:   # diagnostic: one box of the object's bounds in place of its pieces, the object's mass
        lo, hi = np.array(info["bounds"])
        ET.SubElement(body, "geom", name="obj_0", type="box", size=" ".join(f"{x:.6g}" for x in (hi - lo) / 2),
                      pos=" ".join(f"{x:.6g}" for x in (hi + lo) / 2), mass=str(mass or density * info["mass"]),
                      contype="2", conaffinity="1", condim="3", friction="1 0.01 0.0001", rgba="0.2 0.5 0.85 1")
        parts = []
    if not obj_box:
      ET.SubElement(body, "inertial", pos=" ".join(f"{x:.9g}" for x in info["com"]),
                  quat=" ".join(f"{x:.9g}" for x in info["inertia_quat"]), mass=str(mass or density * info["mass"]),
                  diaginertia=" ".join(f"{density * x:.9g}" for x in info["inertia_principal"]))
    for i in range(len(parts)):
        ET.SubElement(body, "geom", name=f"obj_{i}", type="mesh", mesh=f"obj_part_{i}", contype="2", conaffinity="1",
                      condim="3", friction="1 0.01 0.0001", rgba="0.2 0.5 0.85 1")
    act = root.find("actuator")
    for a in acts:
        act.append(a)
    # hand parts already in contact with the fingers straight stay out (as in scenes3.compose)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ob = m.body("obj").id
    rest = sorted({tuple(sorted((int(m.geom_bodyid[c.geom[0]]), int(m.geom_bodyid[c.geom[1]])))) for c in d.contact[:d.ncon]})
    rest = [(a, b) for a, b in rest if a != 0 and ob not in (a, b)]
    if rest:
        con = root.find("contact")
        if con is None:
            con = ET.SubElement(root, "contact")
        for a, b in rest:
            ET.SubElement(con, "exclude", body1=m.body(a).name, body2=m.body(b).name)
    return ET.tostring(root, encoding="unicode")


def _mat(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def _quat(R):
    """Rotation matrix (3, 3) to a unit quaternion (w x y z)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).ravel())
    return q


def mean_rotation(R):
    """Chordal mean of rotation matrices (..., 3, 3)."""
    U, _, Vt = np.linalg.svd(R.reshape(-1, 3, 3).sum(0))
    M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1
        M = U @ Vt
    return M


def xyz_angles(R):
    """Angles (a, b, c) with R = Rx(a) Ry(b) Rz(c): the base's hinge chain rx, ry, rz (scenes3._base)."""
    b = np.arcsin(np.clip(R[..., 0, 2], -1, 1))
    a = np.arctan2(-R[..., 1, 2], R[..., 2, 2])
    c = np.arctan2(-R[..., 0, 1], R[..., 0, 0])
    return np.stack([a, b, c], -1)


def _add_clutter(xml, clutter):
    """(step 8) more GRAB objects on the table as free bodies objc0, objc1, ... with their CoACD pieces. Collision bits 3 / 3:
    like the clip's object (2 / 1) they touch the hand, the table and the floor, and also the object and each other."""
    root = ET.fromstring(xml)
    asset, wb = root.find("asset"), root.find("worldbody")
    for k, o in enumerate(clutter):
        info = json.loads((DATA / o / "asset.json").read_text())
        parts = sorted((DATA / o).glob("part_*.obj"))
        body = ET.SubElement(wb, "body", name=f"objc{k}")
        ET.SubElement(body, "freejoint", name=f"objc{k}")
        ET.SubElement(body, "inertial", pos=" ".join(f"{x:.9g}" for x in info["com"]),
                      quat=" ".join(f"{x:.9g}" for x in info["inertia_quat"]), mass=str(info["mass"]),
                      diaginertia=" ".join(f"{x:.9g}" for x in info["inertia_principal"]))
        for i, f in enumerate(parts):
            ET.SubElement(asset, "mesh", name=f"objc{k}_part_{i}", file=str(f.resolve()))
            ET.SubElement(body, "geom", name=f"objc{k}_{i}", type="mesh", mesh=f"objc{k}_part_{i}", contype="3", conaffinity="3",
                          condim="3", friction="1 0.01 0.0001", rgba="0.2 0.5 0.85 1")
    return ET.tostring(root, encoding="unicode")


def pebble_layout(table_xy, pebbles):
    """(step 17) pebbles = (spacing, smallest radius, largest radius, seed): one sphere per cell of a grid over the
    table top, jittered by a quarter of the spacing, radii uniform; each sticks out by half its radius."""
    sp, r0, r1, seed = pebbles
    rng = np.random.default_rng(seed)
    tx, ty, _ = TABLE_HALF
    out = []
    for x in np.arange(-tx + sp / 2, tx, sp):
        for y in np.arange(-ty + sp / 2, ty, sp):
            jx, jy = rng.uniform(-sp / 4, sp / 4, 2)
            out.append((table_xy[0] + x + jx, table_xy[1] + y + jy, rng.uniform(r0, r1)))
    return out


def table_top(xy, r, table_tilt=0.0, plank=None, pebbles=None):
    """(step 9) the highest point of the table's surface under a circle of radius r at xy (tilted plate, plank;
    step 17: pebbles, their highest top)."""
    z = 0.0
    if pebbles:
        z = 0.5 * pebbles[2]
    if table_tilt:
        z = -(xy[0] - r) * np.tan(np.radians(table_tilt))
    if plank:
        x0, x1, y0, y1, h = plank
        if x0 - r < xy[0] < x1 + r and y0 - r < xy[1] < y1 + r:
            z = max(z, h)
    return z


def _place_clutter(q, m, obj, clutter, op, rng, wrist=None, keep=0.03, hand_r=0.11, hand_z=0.15, terrain=None, nest=()):
    """Each clutter object upright at a random heading on the table. Its bounding circle in the table plane (radius
    about the mesh origin) stays keep (m) clear of the clip object's circle and of the others', and hand_r clear of the
    clip's wrist path wherever the wrist is below hand_z (wrist: (B, T, 3); the base follows the clip stiffly, so an
    object in that path would be ploughed through). Of 4000 random spots the first that clears both; if none does, the
    one with the most clearance. (step 40) nest: pairs (k, j): clutter object k starts centred over clutter object j
    (j < k), its lowest point 2 mm above j's highest, so the settling drops it into j (a bowl, a cup) or onto it (a
    stack)."""
    host = dict(nest)
    B = len(q)
    infos = [json.loads((DATA / o / "asset.json").read_text()) for o in clutter]
    rad = [float(np.linalg.norm(np.abs(np.array(i["bounds"])[:, :2]).max(0))) for i in infos]
    ob = np.array(json.loads((DATA / obj / "asset.json").read_text())["bounds"])
    orad = float(np.linalg.norm(np.abs(ob[:, :2]).max(0)))   # (the clip object's pose varies: its circle about the origin)
    tx, ty, _ = TABLE_HALF
    for b in range(B):
        placed = [(op[b, :2], orad)]
        path = wrist[b][wrist[b][:, 2] < hand_z, :2] if wrist is not None else np.zeros((0, 2))
        for k, info in enumerate(infos):
            if k in host:
                j = host[k]
                aj = m.jnt_qposadr[m.joint(f"objc{j}").id]
                xy = q[b, aj:aj + 2] + rng.uniform(-0.004, 0.004, 2)
                a = m.jnt_qposadr[m.joint(f"objc{k}").id]
                yaw = rng.uniform(0, 2 * np.pi)
                q[b, a:a + 2] = xy
                q[b, a + 2] = q[b, aj + 2] + np.array(infos[j]["bounds"])[1, 2] - np.array(info["bounds"])[0, 2] + 0.002
                q[b, a + 3:a + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
                continue
            cand = rng.uniform([-tx + rad[k], -ty + rad[k]], [tx - rad[k], ty - rad[k]], size=(4000, 2))
            clear = np.full(len(cand), np.inf)
            for p, r in placed:
                clear = np.minimum(clear, np.linalg.norm(cand - p, axis=1) - (keep + rad[k] + r))
            if len(path):
                dp = np.linalg.norm(cand[:, None] - path[None], axis=2).min(1) - (hand_r + rad[k])
                clear = np.minimum(clear, dp)
            ok = np.nonzero(clear > 0)[0]
            xy = cand[ok[0]] if len(ok) else cand[clear.argmax()]
            placed.append((xy, rad[k]))
            a = m.jnt_qposadr[m.joint(f"objc{k}").id]
            yaw = rng.uniform(0, 2 * np.pi)
            q[b, a:a + 2] = xy
            q[b, a + 2] = -np.array(info["bounds"])[0, 2] + 0.002 + table_top(xy, rad[k], **(terrain or {}))
            q[b, a + 3:a + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))


def grab_scene(name, obj, what="", B=64, seconds=3.0, away=(0.0, 0.0), max_contacts=None, freeze=False, anchor=False,
               self_condim=None, clutter=(), stage=5, nest=(), **kw):
    W = np.load(DATA / obj / "windows.npz")
    T = int(round(seconds / CONTROL_DT))
    rp = W["root_pos"][:B, :T + 1].astype(np.float64)
    R = _mat(W["root_quat"][:B, :T + 1].astype(np.float64))         # (B, T + 1, 3, 3)
    M = mean_rotation(R)
    ang = xyz_angles(R @ M.T)
    ang[..., 0] = np.unwrap(ang[..., 0], axis=1)
    ang[..., 2] = np.unwrap(ang[..., 2], axis=1)
    B = len(rp)
    rp[..., :2] += np.asarray(away)
    op, oq = W["obj_pos"][:B, 0].astype(np.float64), W["obj_quat"][:B, 0].astype(np.float64)
    op[:, :2] += np.asarray(away)
    timestep = kw.get("timestep", 0.002)
    c = rp.reshape(-1, 3).mean(0) if anchor else np.zeros(3)   # anchor: the base's slides start at the clips' mean wrist
    xml0 = compose5(obj, _quat(M), table_xy=tuple(away), base_pos=tuple(c), **kw)
    if clutter:
        xml0 = _add_clutter(xml0, clutter)
    xml, notes = convert(xml0)
    assert "nablaengine_gravcomp_offset" not in xml, "an engine-only gravcomp offset in the converted model"
    if self_condim is not None:   # the contacts between the hand's own parts get another condim (1: frictionless)
        r = ET.fromstring(xml)
        n = 0
        for pr in r.iter("pair"):
            if pr.get("geom1", "").startswith("rh_") and pr.get("geom2", "").startswith("rh_"):
                pr.set("condim", str(self_condim))
                n += 1
        assert n, "no hand-hand pairs"
        xml = ET.tostring(r, encoding="unicode")
    m = mujoco.MjModel.from_xml_string(xml)
    aid = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}
    hand_act = [i for i in range(m.nu) if m.actuator(i).name.startswith("rh_A_") and "WRJ" not in m.actuator(i).name]
    hand_jnt = [j for j in range(m.njnt) if m.joint(j).name.startswith("rh_") and "WRJ" not in m.joint(j).name
                and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    assert len(hand_act) == W["ctrl"].shape[-1] and len(hand_jnt) == W["q"].shape[-1], (len(hand_act), len(hand_jnt))
    tgt = np.zeros((B, T + 1, m.nu))
    lo, hi = m.actuator_ctrlrange[hand_act].T
    tgt[:, :, hand_act] = np.clip(W["ctrl"][:B, :T + 1], lo, hi)
    base = np.concatenate([rp - c, ang], -1)                            # x y z (from the base's origin) rx ry rz
    for k, n in enumerate(("x", "y", "z", "rx", "ry", "rz")):
        tgt[:, :, aid[f"base_a{n}"]] = base[:, :, k]
    q = np.tile(m.qpos0, (B, 1))
    for k, j in enumerate(hand_jnt):
        lo, hi = m.jnt_range[j]
        q[:, m.jnt_qposadr[j]] = np.clip(W["q"][:B, 0, k], lo, hi)
    for k, n in enumerate(("x", "y", "z", "rx", "ry", "rz")):
        q[:, m.jnt_qposadr[m.joint(f"base_{n}").id]] = base[:, 0, k]
    a = m.jnt_qposadr[m.joint("obj").id]
    q[:, a:a + 3] = op
    q[:, a + 3:a + 7] = oq / np.linalg.norm(oq, axis=1, keepdims=True)
    terrain = {k: kw[k] for k in ("table_tilt", "plank", "pebbles") if kw.get(k)}
    if terrain:   # the clip object stands on the surface under it (it starts on the flat table in the clip)
        ob = np.array(json.loads((DATA / obj / "asset.json").read_text())["bounds"])
        orad = float(np.linalg.norm(np.abs(ob[:, :2]).max(0)))
        for b in range(B):
            q[b, a + 2] += table_top(q[b, a:a + 2], orad, **terrain)
    if clutter:
        import zlib
        _place_clutter(q, m, obj, clutter, op, np.random.default_rng(zlib.crc32(name.encode())), wrist=rp,
                       terrain=terrain, nest=nest)
    v = np.zeros((B, m.nv))
    substeps = int(round(CONTROL_DT / timestep))
    placed = (q[:, a:a + 3] - W["obj_pos"][:B, 0]).tolist()   # the scene's move of GRAB's object (away, terrain)
    q, v = settle(xml, q, v, tgt[:, 0], substeps, seconds=0.4)
    if freeze:   # diagnostic: every control step holds the window's first targets (the scene without the clip's motion)
        tgt[:, 1:] = tgt[:, :1]
    U = np.transpose(tgt[:, 1:], (1, 0, 2))
    meta = dict(obj=obj, obj_shift=placed, notes=notes, clips=[str(c) for c in W["clip"][:B]], starts=[int(s) for s in W["start"][:B]],
                contact=float(W["contact"][:B].mean()), lifted=float(W["lifted"][:B].mean()),
                approach=int(W["approach"][:B].sum()), nv=int(m.nv), npair=int(m.npair),
                parts=int(m.body("obj").geomnum[0]), middle_angle_max_deg=float(np.degrees(np.abs(ang[..., 1]).max())))
    if max_contacts:
        meta["max_contacts"] = int(max_contacts)
    if clutter:
        meta["clutter"] = list(clutter)
    if terrain:
        meta["terrain"] = {k: list(v) if isinstance(v, tuple) else v for k, v in terrain.items()}
    return Scene(name, stage, what, xml, viz(xml), q.astype(np.float32), v.astype(np.float32), U.astype(np.float32), substeps,
                 obj_bodies=("obj",) + tuple(f"objc{k}" for k in range(len(clutter))), meta=meta)


LABEL = {"phone": "a phone", "mug": "a mug", "wineglass": "a wine glass", "cup": "a cup", "hammer": "a hammer",
         "apple": "an apple", "stapler": "a stapler", "cubesmall": "a small cube", "spherelarge": "a large sphere",
         "toruslarge": "a large torus", "teapot": "a teapot", "binoculars": "binoculars", "flashlight": "a flashlight",
         "banana": "a banana", "knife": "a knife", "bowl": "a bowl", "waterbottle": "a water bottle",
         "eyeglasses": "eyeglasses"}
MAXCON = {}


def stage5():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: grab_scene(name, *a, **kw)

    for o, label in LABEL.items():
        add(f"s5_grab_{o}", o, max_contacts=MAXCON.get(o, 128),
            what=f"Shadow hand replays GRAB clips with {label} on GRAB's table; the forearm follows the clip on a servo base")
    for o, label in LABEL.items():   # the same without collisions between the hand's own parts (fingers pressed together)
        add(f"s5_grabns_{o}", o, self_collide=False, max_contacts=MAXCON.get(o, 128),
            what=f"Shadow hand replays GRAB clips with {label}; the hand's parts do not collide with each other")
    add("s5_grab_phone_pyramidal", "phone", cone="pyramidal", impratio=1.0, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; pyramidal friction cone, impratio 1")
    add("s5_grab_mug_dt5ms", "mug", timestep=0.005, max_contacts=128,
        what="Shadow hand replays GRAB clips with a mug; 5 ms timestep (four substeps per control step)")
    add("s5_grab_mug_far5", "mug", away=(5.0, 0.0), max_contacts=128,
        what="Shadow hand replays GRAB clips with a mug; the whole scene 5 m from the world origin")
    # diagnostics: which of the set's changes to the Menagerie hand the engine follows differently
    add("s5_grab_phone_nogc", "phone", gravcomp=False, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; no gravity compensation on the hand")
    add("s5_grab_phone_f1", "phone", force_scale=1.0, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; the Menagerie finger servos (not 10 times stiffer)")
    add("s5_grab_phone_nogc_f1", "phone", gravcomp=False, force_scale=1.0, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; Menagerie finger servos and no gravity compensation")
    add("s5_grab_phone_heavy", "phone", mass=0.3, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone of 300 g instead of 74 g")
    add("s5_grab_phone_imp1", "phone", impratio=1.0, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; elliptic cone with impratio 1 instead of 10")
    add("s5_grab_phone_tplane", "phone", table="plane", max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; an endless plane at the table top instead of the box plate")
    add("s5_grab_phone_menfric", "phone", hand_friction=None, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; the Menagerie hand's own friction")
    add("s5_grab_phone_softbase", "phone", base_gain=0.1, max_contacts=128,
        what="Shadow hand replays GRAB clips with a phone; wrist servo base 10 times softer")
    for o in ("phone", "mug", "hammer", "cup"):
        add(f"s5_grab_{o}_selfc1", o, self_condim=1, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; contacts between the hand's own parts are frictionless")
    for o in ("phone", "mug", "hammer"):
        add(f"s5_grab_{o}_anchor", o, anchor=True, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; the servo base starts at the clips' mean wrist position")
    for o in ("phone", "mug"):
        add(f"s5_grab_{o}_noself", o, self_collide=False, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; the hand's parts do not collide with each other")
    for o in ("phone", "mug"):
        add(f"s5_grab_{o}_frozen", o, freeze=True, max_contacts=128,
            what=f"Shadow hand with {LABEL[o]} at the first frame of each GRAB window, targets held (no motion)")
    # diagnostics of the double-precision velocity-gradient failures, which sit in states with the object on the table
    for o in ("binoculars", "bowl"):
        add(f"s5_grab_{o}_tplane", o, table="plane", max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; an endless plane at the table top instead of the box plate")
        add(f"s5_grabns_{o}_tplane", o, table="plane", self_collide=False, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; no hand self-collision, a plane in place of the box plate")
        add(f"s5_grab_{o}_imp1", o, impratio=1.0, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; elliptic cone with impratio 1 instead of 10")
        add(f"s5_grab_{o}_pyramidal", o, cone="pyramidal", impratio=1.0, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; pyramidal friction cone, impratio 1")
    for o in ("phone", "mug", "binoculars"):
        add(f"s5_grab_{o}_box", o, obj_box=True, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with a box the size of {LABEL[o]} in its place")
    for o in ("phone", "mug"):
        add(f"s5_grab_{o}_menhand", o, menagerie=True, gravcomp=False, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; the unmodified Menagerie hand of step 3 (wrist joints "
                 "held at 0, mesh tips, own gains, no gravity compensation)")
    for o in ("phone", "mug"):
        add(f"s5_grab_{o}_meshtips", o, capsule_tips=False, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; the Menagerie's mesh fingertips instead of the set's capsules")
    for o in ("phone", "mug"):
        add(f"s5_grab_{o}_c3", o, tip_condim=3, max_contacts=128,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; fingertip capsules without torsional friction (condim 3)")
    for k in (4, 16):
        add(f"s5_grab_phone_dense{k}", "phone", density=float(k), max_contacts=128,
            what=f"Shadow hand replays GRAB clips with a phone {k} times as dense (mass and inertia)")
    return S
