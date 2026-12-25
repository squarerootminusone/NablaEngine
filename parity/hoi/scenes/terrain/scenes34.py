"""Step 34: jointed objects on heightfields (candidate patches 0005 to 0023).

  G1      step 30's free G1 falling onto 4 x 4 m of bumps up to 4 cm with its 16-piece box among step 21's jointed
          objects where the box passes: a cart on four hinged wheels (cylinders), a toolbox with a hinged lid and a
          folding screen; every shape type of robot and objects meets the bumps.
  drag    step 25's Shadow and Inspire hands pull a drawer to its stop and drag the free cabinet on, over bumps up to
          6 mm under the cabinet and where it is dragged: the cabinet's boxes, the cube inside and the hand meet the
          bumps; the cabinet starts resting on them (lifted by the highest point under its footprint, then settled).
"""
import mujoco
import numpy as np

from .. import settle
from ..clutter.scenes21 import ART
from .scenes27 import N, add_hfield, g1_hf, heights
from ..hands.scenes3 import viz

G = mujoco.mjtGeom
ALL = (G.mjGEOM_BOX, G.mjGEOM_CYLINDER, G.mjGEOM_ELLIPSOID)
SIZE, LO, HI = 0.3, -0.004, 0.006
CENTRE = (0.0, 0.12)   # (the cabinet stands at y 0.05 to 0.31 and is dragged 2 to 4.5 cm towards -y)


def drag_hf(name, hand, seed=34):
    from ..hands.scenes25 import stage25
    sc = stage25()[f"s25_{hand}_drawer_drag"]()
    h = heights(seed, 0.0, 1.0, (0.03, 0.08), 32) * (HI - LO) + LO
    xs = np.linspace(-SIZE, SIZE, N)
    X, Y = np.meshgrid(xs + CENTRE[0], xs + CENTRE[1])
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    P = {int(G.mjGEOM_SPHERE), int(G.mjGEOM_CAPSULE), int(G.mjGEOM_MESH)} | {int(t) for t in ALL}
    shapes = {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_type[g]) in P and m0.geom_bodyid[g] != 0}
    xml, hshapes = add_hfield(sc.xml, h, LO, float(h.max()), centre=CENTRE, size=SIZE, only=shapes)
    m = mujoco.MjModel.from_xml_string(xml)
    q, v = sc.qpos0.astype(np.float64).copy(), sc.qvel0.astype(np.float64).copy()
    U = sc.ctrl.astype(np.float64)
    ac, ao = int(m.jnt_qposadr[m.joint("cabinet").id]), int(m.jnt_qposadr[m.joint("obj").id])
    for w in range(len(q)):   # the cabinet (and the cube in its drawer) up by the highest bump under its floor
        x0, y0 = q[w, ac], q[w, ac + 1]
        under = (np.abs(X - x0) < 0.105) & (np.abs(Y - (y0 + 0.18)) < 0.135)
        dz = max(0.0, float(h[under].max(initial=0.0))) + 0.001
        q[w, ac + 2] += dz
        q[w, ao + 2] += dz
    q, v = settle(xml, q, v, U[0], sc.substeps, seconds=0.3)
    sc.xml, sc.viz_xml = xml, viz(xml)
    sc.qpos0, sc.qvel0 = q.astype(np.float32), v.astype(np.float32)
    sc.meta = dict(sc.meta, hfield=dict(geom="hf", geoms=hshapes, mode="native"), max_contacts=128,
                   terrain=dict(heightfield=f"{N} x {N}, {2 * SIZE:g} x {2 * SIZE:g} m, up to {100 * HI:g} mm"))
    sc.stage = 34
    sc.name = name
    return sc


def stage34():
    S = {}
    for o, lab in (("smallbox", "the small box"), ("largebox", "the large box")):
        n = f"s34_g1_{o}_hf_artic"
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(
            n, o, meshes=True, types=ALL, artic=ART, stage=34, seed=34,
            what=f"G1 with {lab} and its pelvis free (it falls) onto bumps up to 4 cm among a cart on hinged wheels, a "
                 "toolbox with a hinged lid and a folding screen where the box passes; every shape meets the bumps"))
    for h, lab in (("shadow", "Shadow"), ("inspire", "Inspire")):
        n = f"s34_{h}_drawer_drag_hf"
        S[n] = (lambda n=n, h=h, lab=lab: _what(drag_hf(n, h), f"{lab} hand pulls a drawer to its stop and drags the free "
                "cabinet on over bumps up to 6 mm; the cabinet, the cube inside and the hand meet the bumps"))
    return S


def _what(sc, w):
    sc.what = w
    return sc
