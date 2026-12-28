"""Deformable objects as a smooth rigid shape, whole-body modes and a soft law per contact (forest engine).

An object that deforms under a grasp (a squash ball, a toilet roll) splits into two parts (P2P branch soft-objects,
bptt/deform: a harmonic finite-element reference of both objects):
- Whole-body modes: the shape's outward normal displacement u(P) = sum_k q_k phi_k(P), P a surface point in the geom's
  frame. Kind 1 (a sphere): phi_k = Y_k(P / |P|), the breathing harmonic and the five real degree-2 ones, all
  orthonormal on the unit sphere (Y00, xy, yz, Y20, xz, x^2 - y^2). Kind 2 (a dent_tube cylinder): the ring's two
  n = 2 shapes along the whole length, phi = W (cos 2 theta, sin 2 theta), theta about the axis, W the radial part of
  the outward normal (1 on the outer side, -b on the bore, 0 on the end faces): a squeeze across flattens the roll
  along it and widens it across (P2P bptt/deform/roll_modes.py: the FE roll widens 2 x 2.56 mm under 12 mm of plates,
  its bore 0.86 of that). Each mode is a slide joint of the model with its stiffness, damping, armature (at least
  6 / (4 pi) x the object's mass on a sphere, the mass on a tube: check()), frictionloss and DK_SOFT_JOINT's
  k3 / eta; the joints form a chain from the object's free root or a fixed body (root -> m_0 -> ... -> m_{K-1}, one slide each,
  body_pos 0) and the object's collision geom sits on the last body. prepare(m) sets their axes to 0, so they move nothing: the kinematics, the mass matrix (armature
  only) and every other part of the engine see a rigid object, and the invweights are the root's.
- This module adds the rest: a contact on the geom has the distance d - u(P) (P at the contact point; a contact the
  modes open, d - u >= 0, is dropped), its normal row the entry -phi_k(P) on mode k (the surface's outward motion
  closes the gap whichever side the geom is on), and the modes take -sum f phi_k from the contact forces.
- A soft law per contact, F = a delta^p with delta the depth (custom numeric "dent_law:<geom>": partner radius, a, p
  triples; radius 0 a flat partner; a pair's (a, p) by the partner geom's radius, interpolated in log radius): the
  rows keep the pair's solref reference dynamics (k, b, imp of its solref and solimp, refsafe timeconst >= 2 h, so
  stable at the step) and take D = a |d|^(p - 1) / (nrow k imp), so that the static normal force, nrow D k imp |d|,
  is the law's. (The law's own stiffness in the rows, D from the solimp, was too fast for P2P's 6.67 ms step: the
  rows' dynamics run at sqrt(k imp) ~ sqrt(law slope x R), about 1.5 / h there.) In the adjoint D(d) and its
  derivative replace the solimp's.
  A flat partner's law may bend over (numeric "dent_bend:<geom>" = d1, qx): F = a x^p / (1 + (x / d1)^(p - qx)),
  the power law turning to x^qx past d1, a shell flattening and turning in under a plate (pair_bend).
Detection: a pair's margin (MuJoCo's, the sum of the geoms' margins) is the reach within which the narrow phase reports
a contact the modes may close (forest_engine.margin's culls and tests); a dent pair's distance is d - u, not d - margin.

The model: custom numeric "dent_modes:<geom>" = [kind] (1: sphere, 6 modes) or [2, b] (a tube's ring, 2 modes; b the
bore's ring amplitude over the outer side's). Off (the text and constants unchanged)
without such numerics. Not with terrain, contact_surrogate, noslip, rolling friction (condim 6), or contact_vjp's
contact_grad.
Both cones take the laws. On the elliptic one a contact has one normal row (nrow = 1 above), and friction anchors
(DK_ANCHOR, contact.friction.anchor) hold a law contact without creep, their spring k x impratio x the law's F / delta.
Models with a law on a capsule-box pair also take firm_ties: a capsule across a box's edge keeps both its contacts.
"""
import re

import mujoco
import numpy as np
from nablaengine.codegen.text import patch as _patch
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

MODES = "dent_modes:"
LAW = "dent_law:"
LAW_END = "dent_law_end:"
TUBE = "dent_tube:"
BEND = "dent_bend:"
CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
KIND_MODES = {1: 6, 2: 2}
SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
FREE = int(mujoco.mjtJoint.mjJNT_FREE)
SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)


def _numerics(m, prefix):
    out = {}
    for i in range(m.nnumeric):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_NUMERIC, i) or ""
        if name.startswith(prefix):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name[len(prefix):])
            if g < 0:
                raise ValueError(f"forest_engine.dent: numeric {name!r} names no geom")
            a, n = int(m.numeric_adr[i]), int(m.numeric_size[i])
            out[g] = np.asarray(m.numeric_data[a:a + n], np.float64)
    return out


def mode_geoms(m):
    """{geom: (kind, [mode joint ids, root first])} of the model's dent geoms (checked: a chain of slide-joint bodies
    without collision geoms from a free root, or a fixed body, down to the geom's body)."""
    out = {}
    for g, data in _numerics(m, MODES).items():
        kind = int(round(float(data[0]))) if len(data) else 0
        if kind not in KIND_MODES:
            raise ValueError(f"forest_engine.dent: geom {g}: kind {kind} (kinds: {sorted(KIND_MODES)})")
        if kind == 1 and int(m.geom_type[g]) != SPHERE:
            raise ValueError(f"forest_engine.dent: geom {g}: kind 1 needs a sphere")
        if kind == 2 and int(m.geom_type[g]) != CYLINDER:
            raise ValueError(f"forest_engine.dent: geom {g}: kind 2 needs a cylinder (a dent_tube geom)")
        joints, b = [], int(m.geom_bodyid[g])
        while b >= 1 and m.body_jntnum[b] != 0 and not (m.body_jntnum[b] == 1 and
                                                         int(m.jnt_type[m.body_jntadr[b]]) == FREE):
            if m.body_jntnum[b] != 1 or int(m.jnt_type[m.body_jntadr[b]]) != SLIDE:
                raise ValueError(f"forest_engine.dent: geom {g}: body {b} between it and its free root is not one slide")
            if np.any(m.body_pos[b] != 0) or np.any(m.body_quat[b] != [1, 0, 0, 0]):
                raise ValueError(f"forest_engine.dent: geom {g}: mode body {b} not at its parent's frame")
            joints.append(int(m.body_jntadr[b]))
            b = int(m.body_parentid[b])
        joints = joints[::-1]   # (the root: a free body, or a fixed one: a body without joints or the world)
        if len(joints) != KIND_MODES[kind]:
            raise ValueError(f"forest_engine.dent: geom {g}: {len(joints)} mode joints, kind {kind} has "
                             f"{KIND_MODES[kind]}")
        out[g] = (kind, joints)
    return out


def mode_bore(m):
    """{geom: b} of the kind-2 geoms: the bore's ring amplitude over the outer side's (numeric dent_modes:<geom> =
    [2, b]; 1 when not given)."""
    out = {}
    for g, data in _numerics(m, MODES).items():
        if len(data) and int(round(float(data[0]))) == 2:
            out[g] = float(data[1]) if len(data) > 1 else 1.0
    return out


def active(m):
    """Whether model m has a dent geom or a law (the build's edits)."""
    return bool(_numerics(m, MODES) or _numerics(m, LAW) or _numerics(m, LAW_END) or _numerics(m, TUBE))


def prepare(m):
    """Model m in place: its mode joints' axes 0, their bodies' and dofs' invweights those of the zero axes (MuJoCo's
    own, by mj_setConst on a copy); nothing without dent geoms. Call it on the model the engine builds from (envs.env
    Task does after spec.adjust_model)."""
    mg = mode_geoms(m)
    if not mg:
        return m
    import copy
    joints = [j for _, js in mg.values() for j in js]
    m.jnt_axis[joints] = 0.0
    mc = copy.deepcopy(m)
    mujoco.mj_setConst(mc, mujoco.MjData(mc))
    m.body_invweight0[:] = mc.body_invweight0
    m.dof_invweight0[:] = mc.dof_invweight0
    return m


def _partner_radius(m, g):
    t = int(m.geom_type[g])
    G = mujoco.mjtGeom
    if t in (int(G.mjGEOM_SPHERE), int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER)):
        return float(m.geom_size[g, 0])
    return 0.0          # plane, box, mesh, ellipsoid: a flat partner


def law_of(table, r):
    """(a, p) of a law table (rows radius, a, p; radius 0: flat) for a partner of radius r (0: flat): the flat row, or
    the curved rows interpolated in log radius (clamped at the ends; a flat partner without a flat row takes the
    largest radius)."""
    t = np.asarray(table, np.float64).reshape(-1, 3)
    flat, cur = t[t[:, 0] <= 0], t[t[:, 0] > 0]
    cur = cur[np.argsort(cur[:, 0])]
    if r <= 0:
        return tuple(flat[0, 1:]) if len(flat) else tuple(cur[-1, 1:])
    if not len(cur):
        return tuple(flat[0, 1:])
    x = np.log(cur[:, 0])
    la = np.interp(np.log(r), x, np.log(cur[:, 1]))
    p = np.interp(np.log(r), x, cur[:, 2])
    return float(np.exp(la)), float(p)


def pair_laws(m):
    """(npair, 2) float array: each pair's (a, p) (a = 0: no law)."""
    laws = _numerics(m, LAW)
    out = np.zeros((max(m.npair, 1), 2))
    for p in range(m.npair):
        g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        if g1 in laws and g2 in laws:
            raise ValueError(f"forest_engine.dent: pair {p}: both geoms have a contact law")
        for g, o in ((g1, g2), (g2, g1)):
            if g in laws:
                if len(laws[g]) % 3 or not len(laws[g]):
                    raise ValueError(f"forest_engine.dent: dent_law of geom {g}: radius, a, p triples")
                out[p] = law_of(laws[g], _partner_radius(m, o))
    return out


def pair_bend(m):
    """(npair, 2) float array: each pair's bend over of its flat-partner law (d1, qx; d1 = 0: none), from the law
    geom's numeric dent_bend:<geom> = [d1, qx]: F = a x^p / (1 + (x / d1)^(p - qx)), the power law turning to x^qx past
    d1 (a shell flattening and turning in under a plate). Only for a flat partner (box, plane, mesh) and the side law."""
    bend = _numerics(m, BEND)
    laws = _numerics(m, LAW)
    out = np.zeros((max(m.npair, 1), 2))
    for g, v in bend.items():
        if g not in laws:
            raise ValueError(f"forest_engine.dent: dent_bend on geom {g} without a dent_law")
        if len(v) != 2 or not (v[0] > 0 and v[1] > 0):
            raise ValueError(f"forest_engine.dent: dent_bend of geom {g}: d1 > 0, qx > 0")
    for p in range(m.npair):
        g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        for g, o in ((g1, g2), (g2, g1)):
            if g in bend and _partner_radius(m, o) == 0.0:
                out[p] = bend[g][0], bend[g][1]
    return out


def tube_geoms(m):
    """{geom: bore radius} of the model's tube geoms (numeric dent_tube:<geom> = [bore radius]; 0: solid): cylinders
    whose sphere and capsule pairs take dent_tube_geom (their exact distance field) instead of MuJoCo's CCD."""
    out = {}
    for g, data in _numerics(m, TUBE).items():
        if int(m.geom_type[g]) != CYLINDER:
            raise ValueError(f"forest_engine.dent: dent_tube geom {g} is not a cylinder")
        rin = float(data[0]) if len(data) else 0.0
        if not 0.0 <= rin < float(m.geom_size[g, 0]):
            raise ValueError(f"forest_engine.dent: dent_tube geom {g}: bore {rin} not in [0, radius)")
        out[g] = rin
    return out


def pair_laws_end(m):
    """(npair, 2) float array and (npair,) int array: each pair's end-face law (a, p) (a = 0: none) and the geom
    (MuJoCo id, -1: none) whose axis tells an end-face contact (|n . axis| > 1 / sqrt 2) from a side one."""
    laws = _numerics(m, LAW_END)
    out, gax = np.zeros((max(m.npair, 1), 2)), np.full(max(m.npair, 1), -1)
    for p in range(m.npair):
        g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        if g1 in laws and g2 in laws:
            raise ValueError(f"forest_engine.dent: pair {p}: both geoms have an end-face law")
        for g, o in ((g1, g2), (g2, g1)):
            if g in laws:
                if int(m.geom_type[g]) != CYLINDER:
                    raise ValueError(f"forest_engine.dent: dent_law_end geom {g} is not a cylinder")
                if len(laws[g]) % 3 or not len(laws[g]):
                    raise ValueError(f"forest_engine.dent: dent_law_end of geom {g}: radius, a, p triples")
                out[p], gax[p] = law_of(laws[g], _partner_radius(m, o)), g
    return out, gax


def check(m, terrain=None, surrogate=False, noslip=False):
    """ValueError where the dent geoms or laws do not fit the build (none: nothing)."""
    if not active(m):
        return
    mg = mode_geoms(m)
    opts = [k for k, v in (("a terrain build", terrain is not None), ("contact_surrogate", surrogate),
                           ("noslip", noslip)) if v]
    if opts:
        raise ValueError(f"forest_engine.dent: not with {', '.join(opts)}")
    tubes = tube_geoms(m)
    for g, (kind, js) in mg.items():
        if kind == 2 and g not in tubes:
            raise ValueError(f"forest_engine.dent: geom {g}: kind 2 (ring modes) needs dent_tube:<geom>")
        if np.any(m.jnt_axis[js] != 0):
            raise ValueError(f"forest_engine.dent: geom {g}'s mode joints have axes: call forest_engine.dent.prepare(m)"
                             " on the model first")
        b = int(m.geom_bodyid[g])
        others = [h for h in range(m.ngeom) if h != g and m.geom_bodyid[h] in [m.jnt_bodyid[j] for j in js]
                  and (m.geom_contype[h] or m.geom_conaffinity[h] or h in set(m.pair_geom1) | set(m.pair_geom2))]
        if others or any(m.body_parentid[c] == b for c in range(m.nbody)):
            raise ValueError(f"forest_engine.dent: geom {g}: its mode bodies carry other collision geoms or children")
        # the contact solve sees each mode's armature only, the step's implicit damping and spring come after it: modes
        # lighter than the object (inverse mass along a normal sum_k phi_k^2 / armature, at most 6 / (4 pi armature)
        # on a sphere, 1 / armature on a tube) take the contact's impulse, the step then holds them, and the object
        # sinks into its supports and bounces off (P2P's squash ball at 1.9 g: 4 mm on the table at rest; 60 g and up:
        # at rest at the law's depth)
        mass = float(m.body_subtreemass[m.body_rootid[b]])
        arm = m.dof_armature[[int(m.jnt_dofadr[j]) for j in js]]
        fl = 6 / (4 * np.pi) if kind == 1 else max(1.0, mode_bore(m).get(g, 1.0) ** 2)
        if np.any(arm < fl * mass):
            raise ValueError(f"forest_engine.dent: geom {g}: mode armature {float(arm.min()):.3g} kg is below "
                             f"{fl:.3g} x the object's mass ({fl * mass:.3g} kg): the modes would take the "
                             "contacts' impulse and the object bounce on its supports; use about 5x that (the modes' "
                             "inertia c / armature times stay far below the step at any such value)")
    if mg:   # the modes' springs are stiff against their armature: implicit (DK_SOFT_JOINT's soft dofs) or they blow up
        from nablaengine.model import topology
        js = [j for _, j_ in mg.values() for j in j_]
        k3, eta = topology.soft_joint_constants(m)
        dofs = [int(m.jnt_dofadr[j]) for j in js]
        if not topology.soft_joint(m) or any(k3[d] == 0 and eta[d] == 0 for d in dofs):
            raise ValueError("forest_engine.dent: the mode joints need implicit springs: DK_SOFT_JOINT=1 and user words "
                             "k3 or eta > 0 on each (k3 = 1e-6 is enough)")
    laws = pair_laws(m)
    lend, _ = pair_laws_end(m)
    if np.any((lend[:, 0] > 0) & (laws[:, 0] <= 0)):
        raise ValueError("forest_engine.dent: an end-face law (dent_law_end) needs the geom's side law (dent_law)")
    for p in range(m.npair):
        g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        if g1 in tubes and g2 in tubes:
            raise ValueError(f"forest_engine.dent: pair {p}: two tube geoms")
    for p in range(m.npair):
        if laws[p, 0] > 0 and m.pair_solref[p, 0] <= 0:
            raise ValueError(f"forest_engine.dent: pair {p}: a contact law needs solref's (time constant, damping ratio) "
                             "form (its damping ratio sets the law's damping)")


def constants(m):
    """([c_gdent, c_gdentn, c_bdent, c_dentk, c_dentg, c_plaw] as float32, their layout entries), None when off."""
    if not active(m):
        return None
    from nablaengine.model import topology
    geoms = topology.collision_geoms(m)
    gid = {g: i for i, g in enumerate(geoms)}
    ng = max(len(geoms), 1)
    gdent, gdentn, gdentb = np.full(ng, -1.0), np.zeros(ng), np.zeros(ng)
    bdent = np.zeros(m.nbody)
    dentk, dentg = np.full(m.nv, -1.0), np.full(m.nv, -1.0)
    for g, (kind, js) in mode_geoms(m).items():
        if g not in gid:
            continue
        d0 = int(m.jnt_dofadr[js[0]])
        if [int(m.jnt_dofadr[j]) for j in js] != list(range(d0, d0 + len(js))):
            raise ValueError(f"forest_engine.dent: geom {g}: mode dofs not consecutive")
        gdent[gid[g]], gdentn[gid[g]] = d0, len(js)
        gdentb[gid[g]] = mode_bore(m).get(g, 0.0)
        bdent[int(m.geom_bodyid[g])] = 1
        for k, j in enumerate(js):
            dentk[m.jnt_dofadr[j]], dentg[m.jnt_dofadr[j]] = k, gid[g]
    law = pair_laws(m)
    lend, gax = pair_laws_end(m)
    plawe = np.zeros((max(m.npair, 1), 3))
    for p in range(m.npair):
        if lend[p, 0] > 0:
            plawe[p] = lend[p, 0], lend[p, 1], gid[int(gax[p])]
    tube = np.full(ng, -1.0)
    for g, rin in tube_geoms(m).items():
        if g in gid:
            tube[gid[g]] = rin
    arrs = [gdent, gdentn, bdent, dentk, dentg, law.ravel(), plawe.ravel(), tube, pair_bend(m).ravel(), gdentb]
    lays = [("c_gdent", "i", ng, 1), ("c_gdentn", "i", ng, 1), ("c_bdent", "i", "nb", 1), ("c_dentk", "i", "nv", 1),
            ("c_dentg", "i", "nv", 1), ("c_plaw", "f", 2 * max(m.npair, 1), 1),
            ("c_plawe", "f", 3 * max(m.npair, 1), 1), ("c_tube", "f", ng, 1), ("c_pbend", "f", 2 * max(m.npair, 1), 1),
            ("c_gdentb", "f", ng, 1)]
    return np.concatenate([np.asarray(a, np.float64).ravel() for a in arrs]).astype(np.float32), lays


DECL = _cu.section("deformable.cuh", "decl")

FUNCS = _cu.section("deformable.cuh", "funcs")

TUBE_ADJ = _cu.section("deformable.cuh", "tube_adj")
_TUBE_ADJ_AT = "// adj_contact_geom for contact (pair, slot) of the engine's pair table, from the collision geoms' world poses\n"
_PAIR_GEOM_RE = re.compile(r"(\n  int g1 = PG1\(pair\), g2 = PG2\(pair\);\n)(  return adj_contact_geom\(c_gtype\[g1\])")
_PAIR_GEOM_ADD = ("  if (DENT_TUBE(pair))  // (forest_engine.dent: the tube primitive)\n"
                  "    return dent_tube_geom(c_gtype[g1], slot, gx[g1], gq[g1], c_gsize + 3 * g1, gx[g2], gq[g2], "
                  "c_gsize + 3 * g2, c_tube[g2],\n                          dist, pos, fr, nu, cot, gb);\n"
                  "  if (DENT_TUBE_BOX(pair))  // (forest_engine.dent: a tube against a box)\n"
                  "    return dent_tbox_geom(slot, gx[g1], gq[g1], c_gsize + 3 * g1, c_tube[g1], gx[g2], gq[g2], "
                  "c_gsize + 3 * g2,\n                          c_gbody[g2] == 0, dist, pos, fr, nu, cot, gb);\n")
_CY_COOP = "#define CY_COOP_PAIR(pair) ((pair) < NPAIR && CY_COOP_T(c_gtype[PG1(pair)], c_gtype[PG2(pair)]))\n"
_CY_COOP_NEW = ("#define CY_COOP_PAIR(pair) ((pair) < NPAIR && CY_COOP_T(c_gtype[PG1(pair)], c_gtype[PG2(pair)]) && "
                "!DENT_TUBE(pair) && !DENT_TUBE_BOX(pair))  // (forest_engine.dent: no tube pair)\n")
_COLLIDE_AT = "  if (t1 == 1 && t2 == 1) {  // sphere-sphere\n"
_COLLIDE_TUBE = _cu.section("deformable.cuh", "collide_tube")

_DECL_AT = "DKC int c_gbody["

_ADD_HEAD = ("__device__ __forceinline__ bool add_contact(S& s, int pair, int slot, float dist, const float* pos,\n"
             "                                            const float* frame) {\n")
_ADD_IN = ("  if (DENT_PAIR(pair)) {  // (forest_engine.dent: the modes' displacement; a contact they open is none)\n"
           "    dist = RSUB(dist, dent_offset(s.gx, s.gq, s.qpos, pair, pos, frame));\n"
           "    if (!(dist < 0.f)) return false;\n  }\n")
_MARGIN_ADD = "  s.con_dist[c] = RSUB(dist, PMARGIN(pair));  // (forest_engine.margin: d - includemargin)\n"
_MARGIN_ADD_NEW = ("  s.con_dist[c] = DENT_PAIR(pair) ? dist : RSUB(dist, PMARGIN(pair));  // (forest_engine.margin, "
                   "dent: a dent pair's distance is d - u)\n")

# the rows that share a contact's normal force: the pyramid's 4 (condim 3) or 6 (condim 4) edges; one normal row on the
# elliptic cone, whose friction rows (D x impratio) and anchors (k K I s) then follow the law's D like the normal row
_NROW = "tri ? (HAS_CONDIM4 && s.con_dim[c] == 4 ? 6 : 4) : 1"
_NROW_ADJ = "dim >= 3 ? (dim == 4 ? 6 : 4) : 1"


def _nrow(text, pyr, m):
    """text (_ROWS_NEW, _IMP_NEW) with its normal row count pyr as it is, or 1 where m has the elliptic cone."""
    if int(m.opt.cone) != int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        return text
    if text.count(pyr) != 1:
        raise RuntimeError("forest_engine.dent: the law's row count not found once")
    return text.replace(pyr, "1")


_JAC = "\n          for (int dd = 0; dd < 3; dd++) s.con_J[c][dd][k] = dot3(fr + 3 * dd, jp);\n"
_JAC_NEW = _JAC + ("          if (c_dentk[i] >= 0) s.con_J[c][0][k] = -dent_phi(s.gx, s.gq, c_dentg[i], c_dentk[i], pos, fr, -sg);"
                   "  // (forest_engine.dent)\n")

_ROWS = "\n        s.con_row[c] = r0; s.con_nrow[c] = nr;\n"
_ROWS_NEW = _ROWS + ("        if (DENT_LAW(s.con_pair[c])) {  // (forest_engine.dent: the law's static compliance)\n"
                     "          const int pr = s.con_pair[c], ga = (int)c_plawe[3 * pr + 2];\n"
                     "          float ax[3] = {0.f, 0.f, 1.f}, la, lp;\n"
                     "          if (c_plawe[3 * pr] > 0.f) {  // the axis geom's z axis, as geom_pose makes its pose\n"
                     "            float gq[4];\n"
                     "            qmul_rn(s.Q[c_gbody[ga]], c_gquat + 4 * ga, gq);\n"
                     "            zaxis_rn(gq, ax);\n          }\n"
                     "          const bool end = dent_ap(pr, s.con_frame[c], ax, &la, &lp);\n"
                     "          float br;\n"
                     "          D = dent_D(la, lp, pos, k * imp, " + _NROW + ")\n"
                     "              / dent_g(pr, end, lp, pos, &br);\n"
                     "        }\n")

# (contact.passes.adj_geom_pool, on models with box contacts: both calls stand in braces, beside the pool's values)
_REPLAY_RE = re.compile(r"\n  (?:const int br = |\{ br = )adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d, p, fr, &nu, nullptr, "
                        r"nullptr[^\n]*\);(?: \})?\n")
_REPLAY_MARGIN = "\n  d = RSUB(d, PMARGIN(pair));  // (forest_engine.margin: the forward's d - includemargin)\n"
_REPLAY_DENT = "  if (DENT_PAIR(pair)) d = RSUB(d, dent_offset(s.gx, s.gq, s.q, pair, p, fr));  // (forest_engine.dent)\n"
_REPLAY_BOTH = ("\n  d = DENT_PAIR(pair) ? RSUB(d, dent_offset(s.gx, s.gq, s.q, pair, p, fr)) : RSUB(d, PMARGIN(pair));"
                "  // (forest_engine.margin, dent)\n")

_IMP = "\n  const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];\n"
_IMP_NEW = ("\n  const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3];\n  float D = ri[4], dD = ri[5];\n"
            "  if (DENT_LAW(pair)) {  // (forest_engine.dent) the law's D(d) = a x^(p - 1) / (nr k imp), x = -d:\n"
            "    // dD/dd = D ((p - 1) / d - dimp / imp) (the first term 0 on the floor of x)\n"
            "    float ax[3] = {0.f, 0.f, 1.f}, la, lp;\n"
            "    if (c_plawe[3 * pair] > 0.f) zaxis_rn(s.gq[(int)c_plawe[3 * pair + 2]], ax);\n"
            "    const bool end = dent_ap(pair, fr, ax, &la, &lp);\n"
            "    float br;\n"
            "    const float g = dent_g(pair, end, lp, d, &br), qx = c_pbend[2 * pair + 1];\n"
            "    D = dent_D(la, lp, d, k * imp, " + _NROW_ADJ + ") / g;\n"
            "    // with the bend: d ln D / dx = (p - 1) / x - (p - qx) r / (x g)\n"
            "    dD = D * ((-d > DENT_XMIN ? (RSUB(lp, 1.f) - (lp - qx) * br / g) / d : 0.f) - dimp / imp);\n  }\n")

_SLIDE = ("\n      const float vi = sg * s.v[d0], ai = sg * s.a[d0], li = sg * s.lam[d0], *z = s.z[bi];\n"
          "      for (int t = 0; t < 3; t++) { Vv[t] += vi * z[t]; Va[t] += ai * z[t]; Vl[t] += li * z[t]; }\n")
_SLIDE_NEW = _SLIDE + ("      if (c_dentk[d0] >= 0) {  // (forest_engine.dent) a mode: column -sg Y_k(e) n (its normal row -Y_k)\n"
                       "        const float ph = -sg * dent_phi(s.gx, s.gq, c_dentg[d0], c_dentk[d0], p, fr, -sg);\n"
                       "        for (int t = 0; t < 3; t++) { Vv[t] += vi * ph * fr[t]; Va[t] += ai * ph * fr[t]; "
                       "Vl[t] += li * ph * fr[t]; }\n      }\n")

_PBAR = "\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
_PBAR_NEW = _PBAR + r"""  // (forest_engine.dent) the modes' terms: their columns -phi_k n give n bar -(S_v W_v + S_a W_a + S_l W_l),
  // S_* = sum_k phi_k (v_k, a_k, lam_k); phi_k(P), P = R_g^T (p - x_g), in the columns and in d - sum q_k phi_k gives
  // the weights w_k = -(q_k d bar + v_k n.W_v + a_k n.W_a + lam_k n.W_l) on grad phi_k: G = R_g sum_k w_k grad_P phi_k,
  // p bar += G, x_g bar -= G, t_g bar += G x u; a tube's phi_k also reads the outward normal (sgo n, local
  // R_g^T sgo n): GN = R_g sum_k w_k grad_N phi_k, n bar += sgo GN, t_g bar += GN x sgo n
  float dent_xb[3] = {0.f, 0.f, 0.f}, dent_tb[3] = {0.f, 0.f, 0.f};
  int dent_side = -1;
  if (DENT_PAIR(pair)) {
    const int gd = c_gdent[g1] >= 0 ? g1 : g2, d0 = c_gdent[gd];
    dent_side = gd == g1 ? 0 : 1;
    const float sgo = dent_side == 0 ? 1.f : -1.f;  // the dent geom's outward normal sgo n
    float u[3], P[3], ng[3], gP[3], gN[3], gl[3] = {0.f, 0.f, 0.f}, gn[3] = {0.f, 0.f, 0.f};
    float Sv = 0.f, Sa = 0.f, Sl = 0.f;
    dent_local(s.gx, s.gq, gd, p, u, P);
    dent_nlocal(s.gq, gd, fr, sgo, ng);
    const float nWv = dot3(fr, Wv), nWa = dot3(fr, Wa), nWl = dot3(fr, Wl), db = cot[0];
    for (int k = 0; k < c_gdentn[gd]; k++) {
      const int i = d0 + k;
      const float ph = dent_basis(gd, k, P, ng, gP, gN);
      Sv += ph * s.v[i]; Sa += ph * s.a[i]; Sl += ph * s.lam[i];
      const float wk = -(s.q[DQADR(i)] * db + s.v[i] * nWv + s.a[i] * nWa + s.lam[i] * nWl);
      for (int t = 0; t < 3; t++) { gl[t] += wk * gP[t]; gn[t] += wk * gN[t]; }  // in the geom's frame
    }
    float G[3], GN[3], nw[3], tn[3];
    qrot(s.gq[gd], gl, G);                                            // in the world
    qrot(s.gq[gd], gn, GN);
    for (int t = 0; t < 3; t++) {
      cot[4 + t] += sgo * GN[t] - (Sv * Wv[t] + Sa * Wa[t] + Sl * Wl[t]);
      cot[1 + t] += G[t]; dent_xb[t] = -G[t]; nw[t] = sgo * fr[t];
    }
    cross(G, u, dent_tb);
    cross(GN, nw, tn);  // the local normal R_g^T (sgo n) turns with the geom too
    for (int t = 0; t < 3; t++) dent_tb[t] += tn[t];
  }
"""

_GB_RE = re.compile(r"\n    (?:  )?adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d2, p2, fr2, &nu2, cot, gb[^\n]*\);\n(?:    \}\n)?")
_GB_ADD = ("    if (dent_side >= 0)  // (forest_engine.dent) the modes' pose terms on the dent geom\n"
                 "      for (int t = 0; t < 3; t++) { gb[6 * dent_side + t] += dent_xb[t]; "
                 "gb[6 * dent_side + 3 + t] += dent_tb[t]; }\n")

_CS_OUT = "\n  for (int t = 0; t < 12; t++) cs[12 + t] = fg[t];\n"
_CS_OUT_NEW = _CS_OUT + ("  for (int t = 0; t < 3; t++) cs[CS_DENT + t] = fr[t];  // (forest_engine.dent)\n"
                         "  cs[CS_DENT + 3] = cot[0];\n")

_CS_N = "#define CS_N (HAS_CONDIM4 ? 33 : 24)"
_CS_N_NEW = "#define CS_N (HAS_CONDIM4 ? 37 : 28)  // (forest_engine.dent: + the normal and d bar)"

_SHFL_RE = re.compile(r"\n( *)for \(int k = 0; k < 12; k\+\+\) w\[k\] = __shfl_sync\(0xffffffffu, cw\[k\], j\);\n")
_SHFL_ADD = ("{i}if (UNIFORM(c_bdent[c1] || c_bdent[c2]))  // (forest_engine.dent)\n"
             "{i}  for (int k = CS_DENT; k < CS_DENT + 4; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n")
_LANE_SLIDE_RE = re.compile(r"\n( *)if \(jt == JSLIDE\) \{  // column z: P_v, and z rotates with the body\n"
                            r"( *)pv\[0\] \+= sg \* dot3\(z, wv\);\n")
_LANE_SLIDE_ADD = ("{i}if (c_dentk[di] >= 0) {{  // (forest_engine.dent) a mode: P_v -Y_k n.W_v, P_q -Y_k d bar\n"
                   "{i}  const float ph = dent_phi(s.gx, s.gq, c_dentg[di], c_dentk[di], w + 9, w + CS_DENT, -sg);\n"
                   "{i}  pv[0] -= ph * dot3(w + CS_DENT, wv);\n"
                   "{i}  s.Pq[di] -= ph * w[CS_DENT + 3];\n{i}}}\n")


def _re_indent(src, rx, add, what, group=1):
    """src with add (formatted with the match's indentation of group, as {i}) after rx's only match."""
    hits = list(rx.finditer(src))
    if len(hits) != 1:
        raise RuntimeError(f"forest_engine.dent: {what}: found {len(hits)} times")
    h = hits[0]
    return src[:h.end()] + add.format(i=h.group(group)) + src[h.end():]


# the split forward's second pre kernel (substep_pre<2>: k_pre after k_pre_a and k_ccd) skips the collision and with it
# geom_poses, so s.gx / s.gq held whatever its shared memory last held; the modes' Jacobian columns read them (the
# forward's offsets ran in k_pre_a, the adjoint replays the poses): compute them there too (after qacc_smooth's
# factor, as the collision does in the other phases)
_PHASE2 = ("  if constexpr (PHASE == 2) {  // the contacts of k_pre_a and k_ccd, in canonical order\n"
           "    __syncwarp();\n")
_PHASE2_NEW = _PHASE2 + ("    geom_poses(s, lane);  // (forest_engine.dent: the modes' Jacobian columns read the geom poses)\n"
                         "    __syncwarp();\n")

_CCD_SIG = "__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric) {\n"
_CCD_SIG_NEW = ("__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric,\n"
                "                      const float* qpos) {  // (forest_engine.dent: qpos for the modes)\n")
_CCD_N = "  if (!o.n) CCD_NEXT;\n  const int c0 = atomicAdd(&g.ncon, o.n);\n"
_CCD_N_NEW = ("  if (DENT_PAIR(pair)) {  // (forest_engine.dent) the modes' displacement; contacts they open dropped\n"
              "    const float* qw = qpos + (size_t)w * NQ;\n    int n = 0;\n"
              "    for (int j = 0; j < o.n; j++) {\n"
              "      const float dj = RSUB(o.dist[j], dent_offset(g.gx, g.gq, qw, pair, o.pos[j], o.fr[j]));\n"
              "      if (!(dj < 0.f)) continue;\n"
              "      o.slot[n] = o.slot[j]; o.dist[n] = dj;\n"
              "      for (int t = 0; t < 3; t++) o.pos[n][t] = o.pos[j][t];\n"
              "      for (int t = 0; t < 9; t++) o.fr[n][t] = o.fr[j][t];\n"
              "      n++;\n    }\n    o.n = n;\n  }\n" + _CCD_N)
_CCD_DIST_MARGIN = ("    g.con_dist[c] = RSUB(o.dist[j], PMARGIN(pair));  // (forest_engine.margin_convex: "
                    "d - includemargin)\n")
_CCD_DIST_MARGIN_NEW = ("    g.con_dist[c] = DENT_PAIR(pair) ? o.dist[j] : RSUB(o.dist[j], PMARGIN(pair));  "
                        "// (forest_engine.margin_convex, dent)\n")
_CCD_CALL = ", 0, st, cvq, cvn, cvcap, hand, fric);"
_CCD_CALL_NEW = ", 0, st, cvq, cvn, cvcap, hand, fric, k ? oqpos : qpos);"


def _re_once(src, rx, add, what):
    """src with add after rx's only match."""
    hits = list(rx.finditer(src))
    if len(hits) != 1:
        raise RuntimeError(f"forest_engine.dent: {what}: found {len(hits)} times")
    return src[:hits[0].end()] + add + src[hits[0].end():]


def _sub_all(src, old, new, what, at_least=1):
    n = src.count(old)
    if n < at_least:
        raise RuntimeError(f"forest_engine.dent: {what}: found {n} times")
    return src.replace(old, new)


# capsule_box and its replays (contact_hooks.capbox_source): the edge test's result, and the two contacts' parameters
_TIE = "      if (take) {\n"
_TIE_NEW = "      if (cltype < 0 && !(dsq < 0.9999f * bestdist)) take = false;  // (dent.firm_ties)\n" + _TIE
_ENDS = ("  for (int e = 0; e < 2; e++) {\n    if (e == 1 && !(second > -3.f)) break;\n", "  segs[0] = bestseg;\n")
_ENDS_NEW = "  if (second > -3.f && second < 0.f) { bestseg += second; second = -second; }  // (dent.firm_ties)\n"


def capsule_box_laws(m):
    """True with a contact law on a capsule-box pair."""
    a = pair_laws(m)[:, 0]
    return any(a[p] > 0 and {int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]])} == {CAPSULE, BOX}
               for p in range(m.npair))


def firm_ties(src):
    """capsule_box, in the forward and in the adjoint's replay, for a capsule that lies along a box's face across its
    edge. The face under one end and the edge are then equally near, and where float32 rounding picked the edge, the
    sign of a tilt that is itself rounding decided whether the second contact was found: a contact, and its anchor, lost
    for a step at a time (float64 finds both). Now the face wins within 5e-5 of the distance. The contacts' slots go by
    their place along the capsule, not by which end is nearer, so that an anchor stays with its end."""
    src = _sub_all(src, _TIE, _TIE_NEW, "capsule_box's edge test")
    for at in _ENDS:
        src = src.replace(at, _ENDS_NEW + at)
    if src.count(_ENDS_NEW) != src.count(_TIE_NEW):
        raise RuntimeError("forest_engine.dent: capsule_box's contacts: not found once per edge test")
    return src


def engine(src, m):
    """The final engine text (adjoint.cuda_source, after forest_engine.margin) with the dent edits; unchanged when
    off."""
    if not active(m):
        return src
    from nablaengine.contact.margin import margin as _margin
    src = _patch.sub(src, _DECL_AT, DECL + _DECL_AT, what="declarations")
    i = src.index(_ADD_HEAD) if src.count(_ADD_HEAD) == 1 else -1
    if i < 0:
        raise RuntimeError("forest_engine.dent: add_contact's head")
    t = src.rindex("template <class S>\n", 0, i)       # the functions before add_contact (after source.DEVICE's math)
    src = src[:t] + FUNCS + src[t:i + len(_ADD_HEAD)] + _ADD_IN + src[i + len(_ADD_HEAD):]
    if _margin.active(m):
        src = _patch.sub(src, _MARGIN_ADD, _MARGIN_ADD_NEW, what="add_contact's margin")
    if capsule_box_laws(m):
        src = firm_ties(src)
    src = _sub_all(src, _JAC, _JAC_NEW, "the contact Jacobian")
    src = _patch.sub(src, _PHASE2, _PHASE2_NEW, what="the split forward's second pre kernel's geom poses")
    src = _patch.sub(src, _ROWS, _nrow(_ROWS_NEW, _NROW, m), what="the contact rows")
    if "adj_contact_one(" in src:
        if _margin.active(m):
            src = _patch.sub(src, _REPLAY_MARGIN, _REPLAY_BOTH, what="adj_contact_one's margin replay")
        else:
            src = _re_once(src, _REPLAY_RE, _REPLAY_DENT, "adj_contact_one's replay")
        src = _patch.sub(src, _IMP, _nrow(_IMP_NEW, _NROW_ADJ, m), what="adj_contact_one's impedance")
        src = _patch.sub(src, _SLIDE, _SLIDE_NEW, what="adj_contact_one's slide columns")
        src = _patch.sub(src, _PBAR, _PBAR_NEW, what="adj_contact_one's p bar")
        src = _re_once(src, _GB_RE, _GB_ADD, "adj_contact_one's geom cotangents")
        src = _patch.sub(src, _CS_OUT, _CS_OUT_NEW, what="adj_contact_one's words")
        src = _patch.sub(src, _CS_N, _CS_N_NEW, what="CS_N")
        src = _re_indent(src, _SHFL_RE, _SHFL_ADD, "the body lanes' shuffles")
        src = _re_indent(src, _LANE_SLIDE_RE, _LANE_SLIDE_ADD, "the body lanes' slide", group=2)
    if tube_geoms(m):
        src = _patch.sub(src, _COLLIDE_AT, _COLLIDE_TUBE + _COLLIDE_AT, what="collide_pair's tube branch")
        if "adj_contact_one(" in src:
            src = _patch.sub(src, _TUBE_ADJ_AT, TUBE_ADJ + _TUBE_ADJ_AT, what="the tube's VJP")
            hits = list(_PAIR_GEOM_RE.finditer(src))
            if len(hits) != 1:
                raise RuntimeError(f"forest_engine.dent: adj_pair_geom's body found {len(hits)} times")
            src = src[:hits[0].end(1)] + _PAIR_GEOM_ADD + src[hits[0].end(1):]
            if _CY_COOP in src:  # forest_engine.contact_coop: a tube pair is no cylinder CCD pair
                src = _patch.sub(src, _CY_COOP, _CY_COOP_NEW, what="contact_coop's cylinder pairs")
    return src


def host(text, m):
    """The host kernels' text (host.KERNEL, after margin_convex.host and defer_cyl.host) with k_ccd's mode offsets;
    unchanged when off."""
    if not active(m) or _CCD_SIG not in text:
        return text
    from nablaengine.contact.margin import margin_convex as _mc
    text = _patch.sub(text, _CCD_SIG, _CCD_SIG_NEW, what="k_ccd's signature")
    text = _patch.sub(text, _CCD_N, _CCD_N_NEW, what="k_ccd's contacts")
    if _mc.active(m):
        text = _patch.sub(text, _CCD_DIST_MARGIN, _CCD_DIST_MARGIN_NEW, what="k_ccd's margin")
    return _patch.sub(text, _CCD_CALL, _CCD_CALL_NEW, what="k_ccd's launch")
