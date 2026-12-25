"""Step 35: two hands on a bumpy table (candidate patches 0005 to 0024).

Step 15's and step 22's two Shadow hands at one table, each replaying a GRAB clip from its side, with the table's top
covered by a heightfield of bumps up to 8 mm (its base 4 mm under the top, so the top carries what is flat): every
shape that has a pair with the table (the hands' fingers and palms, the clips' objects of many convex pieces, step
22's toolbox, folding screen and book with their hinged parts) gets the same pair with the heightfield. Every free
body starts lifted by the highest bump under its footprint and the worlds are settled before the clip starts.
"""
import re

import mujoco
import numpy as np

from .. import settle
from .scenes27 import N, add_hfield, heights
from ..hands.scenes3 import viz

LO, HI = -0.004, 0.008


def table_hf(name, base, seed=35, what="", stage=35, max_contacts=None):
    from ... import scenes
    sc = scenes.get(base)
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    t = m0.geom("table")
    cx, cy = float(m0.geom_pos[t.id][0]), float(m0.geom_pos[t.id][1])
    hx, hy = float(m0.geom_size[t.id][0]), float(m0.geom_size[t.id][1])
    # (the heightfield covers the table top exactly, x and y half-sizes apart: a square one stuck out past the long
    # edges as an invisible flat ledge at the table's height, which objects rolling off the table landed on)
    # (rows along y, N of them; columns along x as many as keep the cells about square, as wide as on the square
    # field: finer cells put more of them under an object, each a contact, and overflowed the contact capacity)
    nc = max(2, int(round(N * hx / hy)))
    h = heights(seed, 0.0, 1.0, (0.02, 0.06), 64) * (HI - LO) + LO
    h = h[:, np.round(np.linspace(0, N - 1, nc)).astype(int)]
    X, Y = np.meshgrid(np.linspace(-hx, hx, nc) + cx, np.linspace(-hy, hy, N) + cy)
    h = np.where((np.abs(X - cx) < hx - 0.005) & (np.abs(Y - cy) < hy - 0.005), h, LO)   # (bumps on the table only)
    # (the engine's terrain takes a shape's contact parameters from its pair with the floor plane, and these scenes
    # pair most shapes with the table box: every table partner without a floor pair gets one with the table pair's
    # parameters, harmless, the floor lies under the table; the heightfield's pairs copy the floor pairs)
    xml0, partners, have = sc.xml, [], set()
    for p in re.findall(r"<pair [^>]*/>", xml0):
        g1 = re.search(r'geom1="([^"]+)"', p).group(1)
        g2 = re.search(r'geom2="([^"]+)"', p).group(1)
        if "floor" in (g1, g2):
            have.add(g2 if g1 == "floor" else g1)
    extra = []
    for p in re.findall(r"<pair [^>]*/>", xml0):
        g1 = re.search(r'geom1="([^"]+)"', p).group(1)
        g2 = re.search(r'geom2="([^"]+)"', p).group(1)
        if "table" in (g1, g2):
            other = g2 if g1 == "table" else g1
            partners.append(other)
            if other not in have:
                q = p.replace(f'"{other}"', "\0").replace('"table"', '"floor"').replace("\0", f'"{other}"')
                extra.append(re.sub(r'\sname="[^"]*"', "", q))
    assert xml0.count("</contact>") == 1
    xml0 = xml0.replace("</contact>", "".join(extra) + "</contact>", 1)
    xml, shapes = add_hfield(xml0, h, LO, float(h.max()), centre=(cx, cy), size=(hx, hy), only=set(partners))
    m = mujoco.MjModel.from_xml_string(xml)
    q, v = sc.qpos0.astype(np.float64).copy(), sc.qvel0.astype(np.float64).copy()
    d = mujoco.MjData(m)
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    for w in range(len(q)):   # each free body up by the highest bump under its footprint (its geoms' bounding radius)
        d.qpos[:] = q[w]
        mujoco.mj_kinematics(m, d)
        for j in free:
            b, a = int(m.jnt_bodyid[j]), int(m.jnt_qposadr[j])
            sub = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b or m.body_rootid[m.geom_bodyid[g]] == b]
            rad = max(float(np.hypot(*(d.geom_xpos[g][:2] - d.xpos[b][:2])) + m.geom_rbound[g]) for g in sub)
            under = np.hypot(X - q[w, a], Y - q[w, a + 1]) < rad
            q[w, a + 2] += max(0.0, float(h[under].max(initial=0.0))) + 0.001
    q, v = settle(xml, q, v, sc.ctrl[0].astype(np.float64), sc.substeps, seconds=0.3)
    sc.xml, sc.viz_xml = xml, viz(xml)
    sc.qpos0, sc.qvel0 = q.astype(np.float32), v.astype(np.float32)
    sc.meta = dict(sc.meta, hfield=dict(geom="hf", geoms=shapes, mode="native"),
                   terrain=dict(sc.meta.get("terrain") or {}, heightfield=f"{nc} x {N} on the table, up to {1000 * HI:g} mm"))
    sc.name, sc.stage, sc.what = name, stage, what
    if max_contacts:   # (steps 35, 36: objects on the bumps pass the base scene's cap; MuJoCo C reaches 181 of 160)
        sc.meta["max_contacts"] = int(max_contacts)
    return sc


def stage35():
    S = {}
    spec = [
        ("s35_twohands_phone_mug_hf", "s15_twohands_phone_mug",
         "Two Shadow hands at one table covered with bumps up to 8 mm, from opposite sides, each replaying a GRAB clip: "
         "a phone and a mug"),
        ("s35_twohands_phone_mug_artic_hf", "s22_twohands_phone_mug_artic",
         "Two Shadow hands at one table covered with bumps up to 8 mm, each replaying a GRAB clip (a phone and a mug), "
         "with a toolbox with a hinged lid, a folding screen and a book with a hinged cover between them"),
        # (step 16's binoculars and bowl among an apple and a cup left out: on the bumps objects fell off the table)
    ]
    for n, base, w in spec:
        S[n] = (lambda n=n, base=base, w=w: table_hf(n, base, what=w, max_contacts=255))
    return S
