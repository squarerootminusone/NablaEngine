"""Stage 15 scenes: two hands. Two Shadow hands on their servo bases at one table, each replaying a GRAB clip with its
own object: hand A as in stage 5 (names unchanged), hand B a second copy of a whole stage 5 scene (hand, base,
actuators, tendons, object; names prefixed h2_, attached with MjSpec.attach) placed through a frame turned by 180
degrees about z, so it replays its clip unchanged in its own coordinates and reaches from the opposite side. The table
is widened along y; the frame puts the mean start of hand B's objects `gap` across the table from hand A's (same x), and
the table's centre line between them: two articulated hands, two free objects, and the hands' parts free to touch each
other. Window b of hand A plays beside window b of hand B."""
import json

import mujoco
import numpy as np

from .scenes import CONTROL_DT, Scene, settle
from .scenes3 import convert, viz
from .scenes5 import DATA, LABEL, TABLE_HALF, _add_clutter, _mat, _quat, compose5, mean_rotation, table_top, xyz_angles
from .scenes12 import _shared

NOINL = ("-DDK_INL_MATVEC=__noinline__",)
QZ180 = np.array([0.0, 0.0, 0.0, 1.0])   # 180 degrees about z (w x y z)


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _clip(obj, B, T):
    """One hand's clip as stage 5 uses it: wrist targets (base slides and angles about the mean wrist rotation M)."""
    W = np.load(DATA / obj / "windows.npz")
    rp = W["root_pos"][:B, :T + 1].astype(np.float64)
    R = _mat(W["root_quat"][:B, :T + 1].astype(np.float64))
    M = mean_rotation(R)
    ang = xyz_angles(R @ M.T)
    ang[..., 0] = np.unwrap(ang[..., 0], axis=1)
    ang[..., 2] = np.unwrap(ang[..., 2], axis=1)
    op = W["obj_pos"][:B, 0].astype(np.float64)
    oq = W["obj_quat"][:B, 0].astype(np.float64)
    return dict(W=W, base=np.concatenate([rp, ang], -1), M=M, op=op, oq=oq / np.linalg.norm(oq, axis=1, keepdims=True))


def two_hand_scene(name, objA, objB, B=16, seconds=3.0, gap=0.3, table_tilt=0.0, plank=None, clutter=(), max_contacts=160,
                   what="", stage=15, pebbles=None, artic=()):
    """plank (stage 16): a board on the table (x0 x1 y0 y1 h, in hand A's coordinates, as stage 9). clutter (stage 16):
    more GRAB objects standing on the table's centre line between the two clips, 0.12 m apart along x. artic (stage
    22): articulated free objects (dict(xml, root, z, radius, bodies, init) as stage 21's), on the same line after the
    clutter."""
    T = int(round(seconds / CONTROL_DT))
    A, Bc = _clip(objA, B, T), _clip(objB, B, T)
    B = min(len(A["op"]), len(Bc["op"]))
    sA = mujoco.MjSpec.from_string(compose5(objA, _quat(A["M"]), table_tilt=table_tilt, plank=plank, pebbles=pebbles))
    sB = mujoco.MjSpec.from_string(compose5(objB, _quat(Bc["M"])))
    for g in list(sB.geoms):   # hand B brings its hand, base and object only
        if g.name in ("table", "floor", "plank"):
            sB.delete(g)
    for li in list(sB.lights):
        sB.delete(li)
    cA, cB = A["op"][:B, :2].mean(0), Bc["op"][:B, :2].mean(0)
    px, py = cA[0] + cB[0], cA[1] + cB[1] + gap          # B's point x maps to (px - x, py - y): its mean to cA + (0, gap)
    tab = sA.geom("table")
    tab.pos = [tab.pos[0], cA[1] + gap / 2, tab.pos[2]]
    tab.size = [tab.size[0], TABLE_HALF[1] + gap / 2, tab.size[2]]
    frame = sA.worldbody.add_frame(pos=[px, py, 0.0], quat=QZ180.tolist())
    sA.attach(sB, prefix="h2_", frame=frame)
    xml0 = sA.to_xml()
    if clutter:
        xml0 = _add_clutter(xml0, clutter)
    if artic:
        import xml.etree.ElementTree as ET
        r0 = ET.fromstring(xml0)
        for art in artic:
            r0.find("worldbody").append(ET.fromstring(art["xml"]))
            if art.get("pairs"):   # (stage 23) contacts MuJoCo skips by default: a body against its parent
                ct = r0.find("contact")
                if ct is None:
                    ct = ET.SubElement(r0, "contact")
                for g1, g2 in art["pairs"]:
                    ET.SubElement(ct, "pair", geom1=g1, geom2=g2, condim="3", friction="0.4 0.4 0.005 0.0001 0.0001")
        xml0 = ET.tostring(r0, encoding="unicode")
    xml, notes = convert(xml0)
    assert "nablaengine_gravcomp_offset" not in xml, "an engine-only gravcomp offset in the converted model"
    m = mujoco.MjModel.from_xml_string(xml)
    aid = {m.actuator(i).name: i for i in range(m.nu)}
    tgt = np.zeros((B, T + 1, m.nu))
    q = np.tile(m.qpos0, (B, 1))
    orad = {}
    for pre, c, obj in (("", A, objA), ("h2_", Bc, objB)):
        W = c["W"]
        hand_act = [i for i in range(m.nu) if m.actuator(i).name.startswith(pre + "rh_A_") and "WRJ" not in m.actuator(i).name]
        hand_jnt = [j for j in range(m.njnt) if m.joint(j).name.startswith(pre + "rh_") and "WRJ" not in m.joint(j).name
                    and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        assert len(hand_act) == W["ctrl"].shape[-1] and len(hand_jnt) == W["q"].shape[-1], (pre, len(hand_act), len(hand_jnt))
        lo, hi = m.actuator_ctrlrange[hand_act].T
        tgt[:, :, hand_act] = np.clip(W["ctrl"][:B, :T + 1], lo, hi)
        for k, n in enumerate(("x", "y", "z", "rx", "ry", "rz")):
            tgt[:, :, aid[f"{pre}base_a{n}"]] = c["base"][:B, :, k]
            q[:, m.jnt_qposadr[m.joint(f"{pre}base_{n}").id]] = c["base"][:B, 0, k]
        for k, j in enumerate(hand_jnt):
            jl, jh = m.jnt_range[j]
            q[:, m.jnt_qposadr[j]] = np.clip(W["q"][:B, 0, k], jl, jh)
        a = m.jnt_qposadr[m.joint(f"{pre}obj").id]
        if pre:   # hand B's object in world coordinates: through the frame
            p = np.stack([px - c["op"][:B, 0], py - c["op"][:B, 1], c["op"][:B, 2]], -1)
            qq = _qmul(np.broadcast_to(QZ180, (B, 4)), c["oq"][:B])
        else:
            p, qq = c["op"][:B].copy(), c["oq"][:B]
        ob = np.array(json.loads((DATA / obj / "asset.json").read_text())["bounds"])
        orad[pre] = float(np.linalg.norm(np.abs(ob[:, :2]).max(0)))
        if table_tilt or plank or pebbles:   # the clip's object stands on the surface under it
            for b in range(B):
                p[b, 2] += table_top(p[b, :2], orad[pre], table_tilt=table_tilt, plank=plank, pebbles=pebbles)
        q[:, a:a + 3] = p
        q[:, a + 3:a + 7] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
    for k, o in enumerate(clutter):   # on the centre line between the clips
        info = json.loads((DATA / o / "asset.json").read_text())
        bd = np.array(info["bounds"])
        rad = float(np.linalg.norm(np.abs(bd[:, :2]).max(0)))
        xy = np.array([cA[0] + 0.12 * (k - (len(clutter) - 1) / 2), cA[1] + gap / 2])
        a = m.jnt_qposadr[m.joint(f"objc{k}").id]
        q[:, a:a + 2] = xy
        q[:, a + 2] = -bd[0, 2] + 0.002 + table_top(xy, rad, table_tilt=table_tilt, plank=plank, pebbles=pebbles)
        q[:, a + 3:a + 7] = [1.0, 0.0, 0.0, 0.0]
    rng = np.random.default_rng(22)
    if artic:   # (stage 22) each object on the table near its centre line, at a random heading, wherever MuJoCo finds
        # it 3 mm clear of the hands, the clips' objects, the clutter and the objects placed before it (300 tries; the
        # clearest one otherwise)
        mc = mujoco.MjModel.from_xml_string(xml)   # (a copy with a 3 mm margin: contacts report gaps below it)
        mc.geom_margin[:] = 0.003
        mc.pair_margin[:] = 0.003
        dm = mujoco.MjData(mc)
        mine = {}
        for art in artic:
            ids = {m.body(bn).id for bn in art["bodies"]} | {i for i in range(m.nbody) if m.body_rootid[i] == m.body(art["root"]).id}
            mine[art["root"]] = ids
        for k, art in enumerate(artic):
            a = m.jnt_qposadr[m.joint(art["root"]).id]
            ids = mine[art["root"]]
            for kk, other in enumerate(artic[k + 1:], k + 1):
                ao = m.jnt_qposadr[m.joint(other["root"]).id]
                q[:, ao:ao + 3] = (cA[0] + 0.5, cA[1] + 3.0 + kk, 1.0)
            for b in range(B):
                best, bc = None, -np.inf
                for _ in range(300):
                    yaw = rng.uniform(0, 2 * np.pi)
                    tx = tab.pos[0] + rng.uniform(-1, 1) * (tab.size[0] - art["radius"] - 0.01)   # (on the table top)
                    ty = cA[1] + gap / 2 + rng.uniform(-1, 1) * art.get("spread_y", 0.07)
                    xy = np.array([tx, ty])
                    q[b, a:a + 2] = xy
                    q[b, a + 2] = art["z"] + 0.002 + table_top(xy, art["radius"], table_tilt=table_tilt, plank=plank, pebbles=pebbles)
                    q[b, a + 3:a + 7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
                    for jn, (lo, hi) in art.get("init", {}).items():
                        q[b, m.jnt_qposadr[m.joint(jn).id]] = rng.uniform(lo, hi)
                    dm.qpos[:] = q[b]
                    mujoco.mj_forward(mc, dm)
                    c = 1.0
                    for ci in range(dm.ncon):
                        con = dm.contact[ci]
                        b1, b2 = m.geom_bodyid[con.geom[0]], m.geom_bodyid[con.geom[1]]
                        if (b1 in ids) == (b2 in ids) or 0 in (b1, b2):
                            continue
                        c = min(c, con.dist - 0.003)
                    if c > bc:
                        best, bc = q[b].copy(), c
                    if c >= 0:
                        break
                q[b] = best
    v = np.zeros((B, m.nv))
    substeps = int(round(CONTROL_DT / 0.002))
    q, v = settle(xml, q, v, tgt[:, 0], substeps, seconds=0.4)
    U = np.transpose(tgt[:, 1:], (1, 0, 2))
    meta = dict(obj=objA, obj2=objB, notes=notes, gap=gap, nv=int(m.nv), npair=int(m.npair), max_contacts=int(max_contacts),
                clips=[str(x) for x in A["W"]["clip"][:B]], clips2=[str(x) for x in Bc["W"]["clip"][:B]])
    if table_tilt or plank or pebbles:
        meta["terrain"] = {k: (list(v_) if isinstance(v_, tuple) else v_) for k, v_ in (("table_tilt", table_tilt), ("plank", plank),
                                                                                       ("pebbles", pebbles)) if v_}
    if clutter:
        meta["clutter"] = list(clutter)
    return Scene(name, stage, what, xml, viz(xml), q.astype(np.float32), v.astype(np.float32), U.astype(np.float32), substeps,
                 obj_bodies=("obj", "h2_obj") + tuple(f"objc{k}" for k in range(len(clutter)))
                 + tuple(b for a in artic for b in a["bodies"]), meta=meta)


PAIRS = (("phone", "mug", 0.0), ("hammer", "stapler", 0.0), ("wineglass", "cubesmall", 0.0), ("phone", "mug", 5.0))


def stage15():
    S = {}
    for a, b, tilt in PAIRS:
        n = f"s15_twohands_{a}_{b}" + (f"_tilt{tilt:g}" if tilt else "")
        where = f" on the table tilted by {tilt:g} degrees" if tilt else ""
        S[n] = (lambda n=n, a=a, b=b, tilt=tilt, where=where: _shared(lambda: two_hand_scene(
            n, a, b, table_tilt=tilt,
            what=f"Two Shadow hands at one table{where}, from opposite sides, each replaying a GRAB clip: {LABEL[a]} and "
                 f"{LABEL[b]} (two hands, two objects, the hands free to touch each other; 16 windows)"), ncand=4096, cvq=256, shared=32,
            f32_flags=NOINL))
    return S


def stage16():
    """Stage 16: two hands on uneven tables among more objects, with GRAB's objects of many convex pieces."""
    from .scenes9 import PLANK
    S = {}
    spec = (
        ("s16_twohands_teapot_toruslarge_plank", "teapot", "toruslarge", dict(plank=PLANK), "on the half-boarded table"),
        ("s16_twohands_binoculars_bowl_clutter2", "binoculars", "bowl", dict(clutter=("apple", "cup")), "with an apple and a cup between them"),
        ("s16_twohands_phone_mug_tilt5_clutter3", "phone", "mug", dict(table_tilt=5.0, clutter=("apple", "banana", "cubesmall")),
         "on the table tilted by 5 degrees, with an apple, a banana and a small cube between them"),
        ("s16_twohands_hammer_stapler_plank_clutter2", "hammer", "stapler", dict(plank=PLANK, clutter=("cup", "banana")),
         "on the half-boarded table, with a cup and a banana between them"),
    )
    for n, a, b, kw, where in spec:
        S[n] = (lambda n=n, a=a, b=b, kw=kw, where=where: _shared(lambda: two_hand_scene(
            n, a, b, stage=16, max_contacts=192, **kw,
            what=f"Two Shadow hands from opposite sides, each replaying a GRAB clip, {LABEL[a]} and {LABEL[b]}, {where} "
                 "(16 windows)"), ncand=4096, cvq=256, shared=32, f32_flags=NOINL))
    return S
