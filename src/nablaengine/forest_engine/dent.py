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
without such numerics. Not with terrain, contact_surrogate, noslip, the mid-phase, elliptic cones on a law pair, or
contact_vjp's contact_grad.
"""
import re

import mujoco
import numpy as np
from nablaengine import _patch

MODES = "dent_modes:"
LAW = "dent_law:"
LAW_END = "dent_law_end:"
TUBE = "dent_tube:"
BEND = "dent_bend:"
CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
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


def check(m, terrain=None, surrogate=False, noslip=False, midphase=False):
    """ValueError where the dent geoms or laws do not fit the build (none: nothing)."""
    if not active(m):
        return
    mg = mode_geoms(m)
    opts = [k for k, v in (("a terrain build", terrain is not None), ("contact_surrogate", surrogate),
                           ("noslip", noslip), ("the collision mid-phase", midphase)) if v]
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
        from nablaengine.forest_engine import model_hooks
        js = [j for _, j_ in mg.values() for j in j_]
        k3, eta = model_hooks.soft_joint_constants(m)
        dofs = [int(m.jnt_dofadr[j]) for j in js]
        if not model_hooks.soft_joint(m) or any(k3[d] == 0 and eta[d] == 0 for d in dofs):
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
    if (laws[:, 0] > 0).any() and m.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
        raise ValueError("forest_engine.dent: contact laws need the pyramidal cone")


def constants(m):
    """([c_gdent, c_gdentn, c_bdent, c_dentk, c_dentg, c_plaw] as float32, their layout entries), None when off."""
    if not active(m):
        return None
    from nablaengine.forest_engine import step
    geoms = step.collision_geoms(m)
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


DECL = r"""
// (forest_engine.dent) deformable objects: whole-body modes (zero-axis slide dofs) and a soft law per contact
DKC int c_gdent[NGEOMC > 0 ? NGEOMC : 1], c_gdentn[NGEOMC > 0 ? NGEOMC : 1];  // geom: first mode dof (-1), count
DKC int c_bdent[NB];  // body: carries a dent geom
DKC int c_dentk[NV], c_dentg[NV];  // dof: its mode (-1: none) and that mode's geom
DKC float c_plaw[2 * (NPAIR > 0 ? NPAIR : 1)];  // pair: a, p of F = a delta^p (a = 0: none)
DKC float c_plawe[3 * (NPAIR > 0 ? NPAIR : 1)];  // pair: a, p of its end-face law (a = 0: none), the axis geom
DKC float c_tube[NGEOMC > 0 ? NGEOMC : 1];  // geom: a tube's bore radius (-1: not a tube)
DKC float c_pbend[2 * (NPAIR > 0 ? NPAIR : 1)];  // pair: d1, qx of its flat law's bend over (d1 = 0: none)
DKC float c_gdentb[NGEOMC > 0 ? NGEOMC : 1];  // geom: a kind-2 (tube) geom's bore ring amplitude b
#define DENT_LAW(pr) (c_plaw[2 * (pr)] > 0.f)
#define DENT_TUBE(pr) (c_tube[PG2(pr)] >= 0.f && (c_gtype[PG1(pr)] == 1 || c_gtype[PG1(pr)] == 2))
#define DENT_TUBE_BOX(pr) (c_tube[PG1(pr)] >= 0.f && c_gtype[PG2(pr)] == 3)  // a tube against a box
#define DENT_PAIR(pr) (c_gdent[PG1(pr)] >= 0 || c_gdent[PG2(pr)] >= 0)
#define CS_DENT (HAS_CONDIM4 ? 33 : 24)  // adj_contact_one's words: the normal (3) and d bar (1) for the mode dofs
"""

FUNCS = r"""
// (forest_engine.dent) the modes' device functions
// the real orthonormal harmonic k (0: Y00, 1: xy, 2: yz, 3: Y20, 4: xz, 5: x^2 - y^2) at the unit vector e, and its
// polynomial's gradient gr (explicit roundings: the forward and the adjoint's replay give the same bits)
__device__ __forceinline__ float dent_sh(int k, const float* e, float* gr) {
  const float c = 1.0925484305920792f, c20 = 0.31539156525252005f, y00 = 0.28209479177387814f;
  const float x = e[0], y = e[1], z = e[2];
  if (k == 0) { gr[0] = gr[1] = gr[2] = 0.f; return y00; }
  if (k == 1) { gr[0] = RMUL(c, y); gr[1] = RMUL(c, x); gr[2] = 0.f; return RMUL(RMUL(c, x), y); }
  if (k == 2) { gr[0] = 0.f; gr[1] = RMUL(c, z); gr[2] = RMUL(c, y); return RMUL(RMUL(c, y), z); }
  if (k == 3) { gr[0] = gr[1] = 0.f; gr[2] = RMUL(RMUL(6.f, c20), z); return RMUL(c20, RFMA(RMUL(3.f, z), z, -1.f)); }
  if (k == 4) { gr[0] = RMUL(c, z); gr[1] = 0.f; gr[2] = RMUL(c, x); return RMUL(RMUL(c, x), z); }
  gr[0] = RMUL(c, x); gr[1] = -RMUL(c, y); gr[2] = 0.f;
  return RMUL(RMUL(0.5f, c), RSUB(RMUL(x, x), RMUL(y, y)));
}
// a law pair's row D at distance d < 0: the rows keep the pair's solref reference dynamics (k imp, b; refsafe
// timeconst >= 2 h: stable at the step), D sets their static compliance, so that the contact's force at rest is the
// law's a x^p, x = -d (at rest R f = aref per row: nr rows of f = k imp x D); x floored at DENT_XMIN
#define DENT_XMIN 1e-6f
__device__ __forceinline__ float dent_D(float a, float p, float d, float kimp, int nr) {
  return RMUL(a, powf(fmaxf(-d, DENT_XMIN), RSUB(p, 1.f))) / RMUL((float)nr, kimp);
}
// the law (a, p) of a contact of pair pr with normal n: the end-face law where the pair has one and n is within 45 deg
// of the axis geom's z axis (ax: that axis, computed by the caller from the geom's pose), else the side law
__device__ __forceinline__ bool dent_ap(int pr, const float* n, const float* ax, float* a, float* p) {
  const bool end = c_plawe[3 * pr] > 0.f && fabsf(dot3_rn(n, ax)) > 0.70710678f;
  *a = end ? c_plawe[3 * pr] : c_plaw[2 * pr];
  *p = end ? c_plawe[3 * pr + 1] : c_plaw[2 * pr + 1];
  return end;
}
// the side law's bend over (dent_bend, a flat partner): g = 1 + r, r = (x / d1)^(p - qx), F = a x^p / g (g = 1, r = 0
// without one); x = -d floored at DENT_XMIN
__device__ __forceinline__ float dent_g(int pr, bool end, float p, float d, float* r) {
  const float d1 = end ? 0.f : c_pbend[2 * pr];
  *r = 0.f;
  if (!(d1 > 0.f)) return 1.f;
  *r = powf(fmaxf(-d, DENT_XMIN) / d1, RSUB(p, c_pbend[2 * pr + 1]));
  return RADD(1.f, *r);
}

// The tube primitive: a cylinder geom 2 (radius R = sz2[0], half-height h = sz2[1]) with a bore of radius rin (0: solid)
// against a sphere (t1 1, radius sz1[0]) or a capsule (t1 2, radius sz1[0], half-length sz1[1], axis q1 e_z): a body of
// revolution, so its distance field is its (rho, z) cross-section's, the rectangle [rc - w, rc + w] x [-h, h] (rc, w =
// (R + rin) / 2, (R - rin) / 2; 0, R when solid): exact on the outer side, the end faces, the bore and the rims
// (MuJoCo's CCD gives the same for a solid cylinder, through GJK / EPA and, in the adjoint, a dual-number replay).
// A sphere at P: dist = sdf(P) - r, the normal from geom 1 to 2 = -grad sdf, pos = P + n (r + dist / 2). A capsule's
// candidates: its two ends and, when its axis is not along the tube's, its point nearest the axis (the outer side's
// least distance); slot 0 takes the candidate of least sdf, slot 1 the other end when slot 0 is an end (a finger
// lying along the side, on an end face or in the bore touches with both ends), none when slot 0 is the free point
// (a finger across the side touches once). Explicit roundings: the adjoint's replay gives the same bits.
// sdf at local point P (tube frame), the outward normal nl (local), reg 0: a side (outer or bore), 1: an end face, 2: a rim
__device__ __forceinline__ float dent_tube_sdf(const float* P, float R, float h, float rin, float* nl, int* reg) {
  const float rho = sqrtf(RFMA(P[0], P[0], RMUL(P[1], P[1])));
  float ex = 1.f, ey = 0.f;
  if (rho > 1e-12f) { ex = P[0] / rho; ey = P[1] / rho; }
  const float rc = rin > 0.f ? RMUL(0.5f, RADD(R, rin)) : 0.f, w = rin > 0.f ? RMUL(0.5f, RSUB(R, rin)) : R;
  const float dr = RSUB(rho, rc), sr = dr >= 0.f ? 1.f : -1.f, sz = P[2] >= 0.f ? 1.f : -1.f;
  const float qx = RSUB(fabsf(dr), w), qy = RSUB(fabsf(P[2]), h);
  float gr, gz, sd;
  if (qx > 0.f && qy > 0.f) {
    sd = sqrtf(RFMA(qx, qx, RMUL(qy, qy)));
    gr = sr * (qx / sd); gz = sz * (qy / sd); *reg = 2;
  } else if (qx >= qy) { sd = qx; gr = sr; gz = 0.f; *reg = 0; }
  else { sd = qy; gr = 0.f; gz = sz; *reg = 1; }
  nl[0] = RMUL(gr, ex); nl[1] = RMUL(gr, ey); nl[2] = gz;
  return sd;
}
// point p in geom g's frame: u = p - x_g (world), P = R_g^T u (local, not normalised)
__device__ __forceinline__ void dent_local(const float (*gx)[3], const float (*gq)[4], int g, const float* p, float* u,
                                           float* P) {
  for (int t = 0; t < 3; t++) u[t] = RSUB(p[t], gx[g][t]);
  const float qc[4] = {gq[g][0], -gq[g][1], -gq[g][2], -gq[g][3]};
  qrot_rn(qc, u, P);
}
// mode k of geom g at local point P with the geom's outward normal ng there (local; only kind 2 reads it), and (gP,
// gN not null) its gradients in P and ng (local):
// kind 1 (a sphere): Y_k(e), e = P / |P|; gP = (gr - (gr . e) e) / |P|, gN = 0
// kind 2 (a tube, the ring's two n = 2 shapes along the whole length): W (cos 2 theta, sin 2 theta)_k, theta about the
// axis, W = f n_rho, n_rho = ng . e_rho the radial part of the contact's outward normal (1 on the outer side, -1 on the
// bore, 0 on the end faces, between on the rims and for tilted partners: continuous, unlike the distance field's
// region inside the body), f = 1 (n_rho >= 0) or b = c_gdentb (the bore's ring amplitude): the outward normal
// displacement of a ring mode whose radial motion is cos 2 theta outside and b cos 2 theta at the bore
// (explicit roundings in the value: the forward and the adjoint's replay give the same bits)
__device__ __forceinline__ float dent_basis(int g, int k, const float* P, const float* ng, float* gP, float* gN) {
  if (c_tube[g] < 0.f) {
    const float n = sqrtf(dot3_rn(P, P)), inv = n > 1e-12f ? 1.f / n : 0.f;
    float e[3], gr[3];
    for (int t = 0; t < 3; t++) e[t] = RMUL(P[t], inv);
    const float ph = dent_sh(k, e, gr);
    if (gP) {
      const float ge = dot3(gr, e);
      for (int t = 0; t < 3; t++) { gP[t] = (gr[t] - ge * e[t]) * inv; gN[t] = 0.f; }
    }
    return ph;
  }
  const float rho2 = RFMA(P[0], P[0], RMUL(P[1], P[1]));
  if (!(rho2 > 1e-24f)) {
    if (gP) for (int t = 0; t < 3; t++) gP[t] = gN[t] = 0.f;
    return 0.f;
  }
  const float rho = sqrtf(rho2);
  const float c2 = RSUB(RMUL(P[0], P[0]), RMUL(P[1], P[1])) / rho2, s2 = RMUL(2.f, RMUL(P[0], P[1])) / rho2;
  const float nr = RFMA(ng[0], P[0], RMUL(ng[1], P[1])) / rho, f = nr >= 0.f ? 1.f : c_gdentb[g];
  const float W = RMUL(f, nr), tr = k == 0 ? c2 : s2;
  if (gP) {
    const float er0 = P[0] / rho, er1 = P[1] / rho;
    float gt0, gt1;
    if (k == 0) { gt0 = 2.f * P[0] * (1.f - c2) / rho2; gt1 = -2.f * P[1] * (1.f + c2) / rho2; }
    else { gt0 = 2.f * (P[1] - P[0] * s2) / rho2; gt1 = 2.f * (P[0] - P[1] * s2) / rho2; }
    const float tf = tr * f;
    gP[0] = W * gt0 + tf * (ng[0] - nr * er0) / rho;   // d n_rho / dP = (ng_perp - n_rho e_rho) / rho
    gP[1] = W * gt1 + tf * (ng[1] - nr * er1) / rho;
    gP[2] = 0.f;
    gN[0] = tf * er0; gN[1] = tf * er1; gN[2] = 0.f;
  }
  return RMUL(W, tr);
}
// geom g's outward normal sg n (world) in its frame, for kind 2 (kind 1: unused)
__device__ __forceinline__ void dent_nlocal(const float (*gq)[4], int g, const float* n, float sg, float* ng) {
  if (c_tube[g] < 0.f) { ng[0] = ng[1] = ng[2] = 0.f; return; }
  const float qc[4] = {gq[g][0], -gq[g][1], -gq[g][2], -gq[g][3]}, nw[3] = {sg * n[0], sg * n[1], sg * n[2]};
  qrot_rn(qc, nw, ng);
}
// mode k of geom g at point p, the geom's outward normal sg n (n the contact's normal, world)
__device__ __forceinline__ float dent_phi(const float (*gx)[3], const float (*gq)[4], int g, int k, const float* p,
                                          const float* n, float sg) {
  float u[3], P[3], ng[3];
  dent_local(gx, gq, g, p, u, P);
  dent_nlocal(gq, g, n, sg, ng);
  return dent_basis(g, k, P, ng, nullptr, nullptr);
}
// the modes' outward displacement at p on geom g (0: a rigid geom), sum_k phi_k q_k, its outward normal sg n
__device__ __forceinline__ float dent_offset_g(const float (*gx)[3], const float (*gq)[4], const float* qpos, int g,
                                               const float* p, const float* n, float sg) {
  const int d0 = c_gdent[g];
  if (d0 < 0) return 0.f;
  float u[3], P[3], ng[3], off = 0.f;
  dent_local(gx, gq, g, p, u, P);
  dent_nlocal(gq, g, n, sg, ng);
  for (int k = 0; k < c_gdentn[g]; k++) off = RFMA(dent_basis(g, k, P, ng, nullptr, nullptr), qpos[DQADR(d0 + k)], off);
  return off;
}
// a contact of pair at p with normal n (geom 1 to 2: geom 1's outward normal, geom 2's inward)
__device__ __forceinline__ float dent_offset(const float (*gx)[3], const float (*gq)[4], const float* qpos, int pair,
                                             const float* p, const float* n) {
  return RADD(dent_offset_g(gx, gq, qpos, PG1(pair), p, n, 1.f), dent_offset_g(gx, gq, qpos, PG2(pair), p, n, -1.f));
}
struct DentTube {  // a tube contact's replay state for the VJP
  float u, x1l[3], a1l[3], Pl[3], P[3], nl[3], nw[3], sd;
  int cand, reg;  // cand 0, 1: the capsule's end -1, +1 (a sphere: 0), 2: the free point
};
// the contact of `slot` (false: none) into dist, pos, fr, and T
__device__ __forceinline__ bool dent_tube_fwd(int t1, int slot, const float* p1, const float* q1, const float* sz1,
                                              const float* p2, const float* q2, const float* sz2, float rin,
                                              float* dist, float* pos, float* fr, DentTube& T) {
  const float qc[4] = {q2[0], -q2[1], -q2[2], -q2[3]}, r1 = sz1[0], R = sz2[0], h = sz2[1];
  const float d1[3] = {RSUB(p1[0], p2[0]), RSUB(p1[1], p2[1]), RSUB(p1[2], p2[2])};
  qrot_rn(qc, d1, T.x1l);
  int cand = 0, rt;
  float u = 0.f, nt[3];
  if (t1 != 2) {
    if (slot != 0) return false;
    for (int k = 0; k < 3; k++) { T.a1l[k] = 0.f; T.Pl[k] = T.x1l[k]; T.P[k] = p1[k]; }
  } else {
    float a1[3], la[3], Pm[3], Pp[3];
    zaxis_rn(q1, a1);
    qrot_rn(qc, a1, T.a1l);
    const float l = sz1[1];
    for (int k = 0; k < 3; k++) {
      la[k] = RMUL(l, T.a1l[k]);
      Pm[k] = RSUB(T.x1l[k], la[k]);
      Pp[k] = RADD(T.x1l[k], la[k]);
    }
    const float sm = dent_tube_sdf(Pm, R, h, rin, nt, &rt), sp = dent_tube_sdf(Pp, R, h, rin, nt, &rt);
    int best = sp < sm ? 1 : 0;
    float sb = fminf(sm, sp), ui = 0.f;
    const float D2 = RFMA(T.a1l[0], T.a1l[0], RMUL(T.a1l[1], T.a1l[1]));
    if (D2 > 1e-6f) {
      ui = -RFMA(T.x1l[0], T.a1l[0], RMUL(T.x1l[1], T.a1l[1])) / RMUL(l, D2);
      if (ui > -1.f && ui < 1.f) {
        float Pi[3];
        for (int k = 0; k < 3; k++) Pi[k] = RFMA(ui, la[k], T.x1l[k]);
        if (dent_tube_sdf(Pi, R, h, rin, nt, &rt) < sb) best = 2;
      }
    }
    if (slot == 0) cand = best;
    else if (slot == 1 && best != 2) cand = 1 - best;
    else return false;
    u = cand == 0 ? -1.f : cand == 1 ? 1.f : ui;
    for (int k = 0; k < 3; k++) {
      const float lw = RMUL(l, a1[k]);
      T.Pl[k] = cand == 0 ? Pm[k] : cand == 1 ? Pp[k] : RFMA(u, la[k], T.x1l[k]);
      T.P[k] = cand == 0 ? RSUB(p1[k], lw) : cand == 1 ? RADD(p1[k], lw) : RFMA(u, lw, p1[k]);
    }
  }
  T.u = u; T.cand = cand;
  T.sd = dent_tube_sdf(T.Pl, R, h, rin, T.nl, &T.reg);
  qrot_rn(q2, T.nl, T.nw);
  const float n[3] = {-T.nw[0], -T.nw[1], -T.nw[2]};
  *dist = RSUB(T.sd, r1);
  const float hp = RFMA(0.5f, *dist, r1);
  for (int k = 0; k < 3; k++) pos[k] = RFMA(n[k], hp, T.P[k]);
  make_frame(n, fr);
  return true;
}
// A tube (geom 1: R = sz1[0], half-height h = sz1[1], bore rin) against a box (geom 2, half sizes sz2): 19 slots.
// Slots 0..9, the tube's points against the box's exact distance field, five per end face e (slot / 5; 0: -h): four
// fixed in the tube at azimuths 0, 90, 180, 270 deg and the annulus' mid radius (they carry a tube standing on a face
// and lift off once it tilts past ~0.1 deg) and the rim point nearest the box face f the tube's centre lies beyond,
// along f's normal's part across the axis normalised softly (n_perp / sqrt(|n_perp|^2 + eps^2)): the rim's lowest point
// once tilted or lying, the face's centre upright, where MuJoCo's lowest-rim-point direction is undefined (its points
// spin with the tilt's direction). Slot 10, the side's point nearest f the same way at the height of the box's centre
// along the axis, clamped to +-h / 2 (a face pressed on the side touches along a line). Slots 11..18, the box's corners
// against the tube's distance field (a small box, a palm, pressed on the tube). The normal from geom 1 to 2, pos the overlap's midpoint. For the VJP: P (the point),
// lp (a fixed point in the tube frame), nf (f's normal), the side's normal nl (local to the field's geom), its region
#define DENT_SLAB_EPS 0.01f
// the box's distance field at local point P, outside exact; inside, the depth below face kf (sign sf), the face the
// tube's centre lies beyond: the nearest face would flip the normal once a point is past half a thin box's thickness
// (a plate pressed 4 mm into the roll pushed it through)
__device__ __forceinline__ float dent_box_sdf(const float* P, const float* sz, int kf, float sf, float* nl, int* np) {
  float q[3], m[3];
  int n = 0;
  for (int k = 0; k < 3; k++) q[k] = RSUB(fabsf(P[k]), sz[k]);
  for (int k = 0; k < 3; k++) {
    m[k] = q[k] > 0.f ? (P[k] >= 0.f ? q[k] : -q[k]) : 0.f;
    n += q[k] > 0.f;
  }
  *np = n;
  if (n == 0) {
    for (int k = 0; k < 3; k++) nl[k] = k == kf ? sf : 0.f;
    return RSUB(RMUL(sf, P[kf]), sz[kf]);
  }
  const float L = sqrtf(dot3_rn(m, m));
  for (int k = 0; k < 3; k++) nl[k] = m[k] / L;
  return L;
}
struct DentTBox { float P[3], lp[3], nf[3], nl[3], nw[3], Pl[3]; int reg, kf; };
__device__ __forceinline__ void dent_tbox_fwd(int slot, const float* p1, const float* q1, const float* sz1, float rin,
                                              const float* p2, const float* q2, const float* sz2, float* dist, float* pos,
                                              float* fr, DentTBox& T) {
  const float R = sz1[0];
  float m[3];
  if (slot < 11) {
    const float qc[4] = {q2[0], -q2[1], -q2[2], -q2[3]};
    const float d1[3] = {RSUB(p1[0], p2[0]), RSUB(p1[1], p2[1]), RSUB(p1[2], p2[2])};
    float dl[3], nfl[3] = {0.f, 0.f, 0.f}, a[3], dp[3];
    qrot_rn(qc, d1, dl);
    int k = 0;
    float best = fabsf(dl[0]) / sz2[0];
    for (int j = 1; j < 3; j++) {
      const float r = fabsf(dl[j]) / sz2[j];
      if (r > best) { best = r; k = j; }
    }
    nfl[k] = dl[k] >= 0.f ? 1.f : -1.f;
    T.kf = k;
    qrot_rn(q2, nfl, T.nf);
    const int e = slot / 5, j = slot < 10 ? slot % 5 : 4;
    zaxis_rn(q1, a);
    const float hh = RMUL(0.5f, sz1[1]), zb = fminf(fmaxf(-dot3_rn(d1, a), -hh), hh);
    const float zz = slot == 10 ? zb : e ? sz1[1] : -sz1[1];
    if (j < 4) {
      const float rf = RMUL(0.5f, RADD(R, rin)), c4[4] = {1.f, 0.f, -1.f, 0.f}, s4[4] = {0.f, 1.f, 0.f, -1.f};
      float w[3];
      T.lp[0] = RMUL(rf, c4[j]); T.lp[1] = RMUL(rf, s4[j]); T.lp[2] = zz;
      qrot_rn(q1, T.lp, w);
      for (int t = 0; t < 3; t++) T.P[t] = RADD(p1[t], w[t]);
    } else {
      const float na = dot3_rn(T.nf, a);
      float np[3];
      for (int t = 0; t < 3; t++) np[t] = RFMS(na, a[t], T.nf[t]);
      const float sq = sqrtf(RFMA(DENT_SLAB_EPS, DENT_SLAB_EPS, dot3_rn(np, np)));
      for (int t = 0; t < 3; t++) T.P[t] = RSUB(RFMA(zz, a[t], p1[t]), RMUL(R, np[t] / sq));
    }
    for (int t = 0; t < 3; t++) dp[t] = RSUB(T.P[t], p2[t]);
    qrot_rn(qc, dp, T.Pl);
    *dist = dent_box_sdf(T.Pl, sz2, T.kf, nfl[T.kf], T.nl, &T.reg);
    qrot_rn(q2, T.nl, T.nw);  // the box's outward normal at P; the tube's points: normal -nw
    for (int t = 0; t < 3; t++) m[t] = -T.nw[t];
  } else {
    const int k = slot - 11;
    const float v[3] = {(k & 1) ? sz2[0] : -sz2[0], (k & 2) ? sz2[1] : -sz2[1], (k & 4) ? sz2[2] : -sz2[2]};
    const float qc[4] = {q1[0], -q1[1], -q1[2], -q1[3]};
    float w[3], dp[3];
    for (int t = 0; t < 3; t++) T.lp[t] = v[t];
    qrot_rn(q2, v, w);
    for (int t = 0; t < 3; t++) { T.P[t] = RADD(p2[t], w[t]); dp[t] = RSUB(T.P[t], p1[t]); }
    qrot_rn(qc, dp, T.Pl);
    *dist = dent_tube_sdf(T.Pl, R, sz1[1], rin, T.nl, &T.reg);
    qrot_rn(q1, T.nl, T.nw);  // the tube's outward normal at the corner: the normal
    for (int t = 0; t < 3; t++) m[t] = T.nw[t];
  }
  const float hd = RMUL(0.5f, *dist);
  for (int t = 0; t < 3; t++) pos[t] = RFMS(hd, m[t], T.P[t]);
  make_frame(m, fr);
}
"""

TUBE_ADJ = r"""
// (forest_engine.dent) the tube primitive's replay and VJP (adj_contact_geom's contract: cot = (d bar, p bar, frame
// bar), gb = (x bar 1, tau bar 1, x bar 2, tau bar 2), world, torque form); -1 when the slot has no contact
// nl's Jacobian at local point P transposed onto nlb, added to Pb (side: nl = s e_rho; rim: nl = v / |v|, v = P - Q,
// Q = (rr e_rho, s_z h) on the rim's circle; an end face: constant)
__device__ __forceinline__ void dent_tube_nl_vjp(const float* P, float R, float h, float rin, int reg, const float* nlb,
                                                 float* Pb) {
  const float rho = sqrtf(P[0] * P[0] + P[1] * P[1]);
  if (reg == 1 || !(rho > 1e-12f)) return;
  const float ex = P[0] / rho, ey = P[1] / rho;
  const float rc = rin > 0.f ? 0.5f * (R + rin) : 0.f, w = rin > 0.f ? 0.5f * (R - rin) : R;
  const float sr = rho - rc >= 0.f ? 1.f : -1.f;
  if (reg == 0) {
    const float b0 = sr * nlb[0], b1 = sr * nlb[1], be = b0 * ex + b1 * ey;
    Pb[0] += (b0 - be * ex) / rho;
    Pb[1] += (b1 - be * ey) / rho;
    return;
  }
  const float rr = rc + sr * w, sz = P[2] >= 0.f ? 1.f : -1.f;
  const float v[3] = {(rho - rr) * ex, (rho - rr) * ey, P[2] - sz * h};
  const float L = sqrtf(dot3(v, v)), nl[3] = {v[0] / L, v[1] / L, v[2] / L}, nn = dot3(nl, nlb);
  float vb[3];
  for (int k = 0; k < 3; k++) vb[k] = (nlb[k] - nl[k] * nn) / L;
  const float ve = vb[0] * ex + vb[1] * ey, f = (rho - rr) / rho;
  Pb[0] += ve * ex + f * (vb[0] - ve * ex);
  Pb[1] += ve * ey + f * (vb[1] - ve * ey);
  Pb[2] += vb[2];
}
__device__ __noinline__ int dent_tube_geom(int t1, int slot, const float* p1, const float* q1, const float* sz1,
                                           const float* p2, const float* q2, const float* sz2, float rin, float* dist,
                                           float* pos, float* fr, float* nu, const float* cot, float* gb) {
  DentTube T;
  *nu = __int_as_float(0x7f800000);
  if (cot)
    for (int k = 0; k < 12; k++) gb[k] = 0.f;
  if (!dent_tube_fwd(t1, slot, p1, q1, sz1, p2, q2, sz2, rin, dist, pos, fr, T)) {
    *dist = __int_as_float(0x7f800000);
    return -1;
  }
  const int br = (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  if (!cot) return br;
  const float r1 = sz1[0], *pb = cot + 1, hp = r1 + 0.5f * (*dist);
  const float n[3] = {-T.nw[0], -T.nw[1], -T.nw[2]};
  float nb[3], nwb[3], nlb[3], Plb[3], t[3], w[3];
  make_frame_vjp(fr, cot + 4, nb);
  const float sdb = cot[0] + 0.5f * dot3(n, pb);  // pos = P + n (r1 + dist / 2), dist = sdf - r1
  for (int k = 0; k < 3; k++) nwb[k] = -(nb[k] + hp * pb[k]);  // n = -nw
  qrot_inv(q2, nwb, nlb);  // nw = R2 nl: tau bar 2 += nw x nw bar
  cross(T.nw, nwb, t);
  for (int k = 0; k < 3; k++) { gb[9 + k] += t[k]; Plb[k] = sdb * T.nl[k]; }  // grad sdf = nl
  dent_tube_nl_vjp(T.Pl, sz2[0], sz2[1], rin, T.reg, nlb, Plb);
  float x1lb[3], a1lb[3], a1b[3] = {0.f, 0.f, 0.f};
  for (int k = 0; k < 3; k++) gb[k] += pb[k];  // pos's P = p1 + u l a1 (world)
  if (t1 == 2) {  // Pl = x1l + u l a1l
    const float l = sz1[1];
    float a1[3];
    zaxis_rn(q1, a1);
    float ub = l * (dot3(T.a1l, Plb) + dot3(a1, pb));
    for (int k = 0; k < 3; k++) { x1lb[k] = Plb[k]; a1lb[k] = T.u * l * Plb[k]; a1b[k] = T.u * l * pb[k]; }
    if (T.cand == 2) {  // the free point u = -N / (l D2), N = x1l_xy . a1l_xy, D2 = |a1l_xy|^2
      const float D2 = T.a1l[0] * T.a1l[0] + T.a1l[1] * T.a1l[1], N = T.x1l[0] * T.a1l[0] + T.x1l[1] * T.a1l[1];
      const float Nb = -ub / (l * D2), D2b = ub * N / (l * D2 * D2);
      for (int k = 0; k < 2; k++) { x1lb[k] += Nb * T.a1l[k]; a1lb[k] += Nb * T.x1l[k] + 2.f * D2b * T.a1l[k]; }
    }
    qrot(q2, a1lb, w);  // a1l = R2' a1: a1 bar += R2 a1l bar, tau bar 2 += (R2 a1l bar) x a1
    cross(w, a1, t);
    for (int k = 0; k < 3; k++) { a1b[k] += w[k]; gb[9 + k] += t[k]; }
    cross(a1, a1b, t);  // a1 = R1 e_z: tau bar 1 += a1 x a1 bar
    for (int k = 0; k < 3; k++) gb[3 + k] += t[k];
  } else {
    for (int k = 0; k < 3; k++) x1lb[k] = Plb[k];
  }
  float r[3];  // x1l = R2' (p1 - p2): w = R2 x1l bar; x bar 1 += w, x bar 2 -= w, tau bar 2 += w x (p1 - p2)
  qrot(q2, x1lb, w);
  for (int k = 0; k < 3; k++) { gb[k] += w[k]; gb[6 + k] -= w[k]; r[k] = p1[k] - p2[k]; }
  cross(w, r, t);
  for (int k = 0; k < 3; k++) gb[9 + k] += t[k];
  return br;
}
// the tube-box replay and VJP (dent_tbox_fwd); stat: the box is static (its cotangent 0)
__device__ __forceinline__ void dent_box_nl_vjp(const float* P, const float* sz, int np, const float* nl,
                                                const float* nlb, float* Pb) {
  if (np < 2) return;  // inside or a face: constant
  float m[3], L = 0.f;
  for (int k = 0; k < 3; k++) { const float q = fabsf(P[k]) - sz[k]; m[k] = q > 0.f ? q : 0.f; L += m[k] * m[k]; }
  L = sqrtf(L);
  const float nn = dot3(nl, nlb);
  for (int k = 0; k < 3; k++) if (m[k] > 0.f) Pb[k] += (nlb[k] - nl[k] * nn) / L;
}
__device__ __noinline__ int dent_tbox_geom(int slot, const float* p1, const float* q1, const float* sz1, float rin,
                                           const float* p2, const float* q2, const float* sz2, bool stat, float* dist,
                                           float* pos, float* fr, float* nu, const float* cot, float* gb) {
  DentTBox T;
  *nu = __int_as_float(0x7f800000);
  dent_tbox_fwd(slot, p1, q1, sz1, rin, p2, q2, sz2, dist, pos, fr, T);
  const int br = (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  if (!cot) return br;
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
  const bool tp = slot < 11;
  const float sg = tp ? -1.f : 1.f, *pb = cot + 1, sd = *dist;  // the normal m = sg nw
  float m[3], nb[3], mb[3], nwb[3], nlb[3], Plb[3], Pb[3], w[3], t[3], r[3];
  for (int k = 0; k < 3; k++) m[k] = sg * T.nw[k];
  make_frame_vjp(fr, cot + 4, nb);
  const float sdb = cot[0] - 0.5f * dot3(m, pb);  // pos = P - m sd / 2
  for (int k = 0; k < 3; k++) { mb[k] = nb[k] - 0.5f * sd * pb[k]; nwb[k] = sg * mb[k]; Pb[k] = pb[k]; }
  // the field's geom G (the box for the tube's points, the tube for the box's corners): nw = R_G nl, Pl = R_G' (P - p_G)
  const float *pG = tp ? p2 : p1, *qG = tp ? q2 : q1;
  float* gG = tp ? gb + 6 : gb;
  qrot_inv(qG, nwb, nlb);
  cross(T.nw, nwb, t);
  for (int k = 0; k < 3; k++) { gG[3 + k] += t[k]; Plb[k] = sdb * T.nl[k]; }
  if (tp) dent_box_nl_vjp(T.Pl, sz2, T.reg, T.nl, nlb, Plb);
  else dent_tube_nl_vjp(T.Pl, sz1[0], sz1[1], rin, T.reg, nlb, Plb);
  qrot(qG, Plb, w);
  for (int k = 0; k < 3; k++) { Pb[k] += w[k]; gG[k] -= w[k]; r[k] = T.P[k] - pG[k]; }
  cross(w, r, t);
  for (int k = 0; k < 3; k++) gG[3 + k] += t[k];
  if (!tp) {  // the corner P = p2 + R2 v
    qrot(q2, T.lp, w);
    cross(w, Pb, t);
    for (int k = 0; k < 3; k++) { gb[6 + k] += Pb[k]; gb[9 + k] += t[k]; }
  } else if (slot < 10 && slot % 5 < 4) {  // a fixed point P = p1 + R1 lp
    qrot(q1, T.lp, w);
    cross(w, Pb, t);
    for (int k = 0; k < 3; k++) { gb[k] += Pb[k]; gb[3 + k] += t[k]; }
  } else {  // the soft rim point P = p1 + zz a - R np / s, np = nf - (nf . a) a
    float a[3], np[3], npb[3], eb[3], ab[3], nfb[3];
    zaxis_rn(q1, a);
    const float d12[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]}, hh = 0.5f * sz1[1], z0 = dot3(d12, a);
    const float zz = slot == 10 ? fminf(fmaxf(z0, -hh), hh) : slot / 5 ? sz1[1] : -sz1[1];
    const float R = sz1[0], na = dot3(T.nf, a);
    for (int k = 0; k < 3; k++) np[k] = T.nf[k] - na * a[k];
    const float sq = sqrtf(DENT_SLAB_EPS * DENT_SLAB_EPS + dot3(np, np));
    for (int k = 0; k < 3; k++) eb[k] = -R * Pb[k];
    const float ne = dot3(np, eb);
    for (int k = 0; k < 3; k++) npb[k] = eb[k] / sq - np[k] * ne / (sq * sq * sq);
    const float pa = dot3(npb, a);
    for (int k = 0; k < 3; k++) {
      ab[k] = zz * Pb[k] - pa * T.nf[k] - na * npb[k];
      nfb[k] = npb[k] - a[k] * pa;  // nf = R2 nf_l
      gb[k] += Pb[k];
    }
    if (slot == 10 && z0 > -hh && z0 < hh) {  // zz = (p2 - p1) . a, free
      const float zb = dot3(a, Pb);
      for (int k = 0; k < 3; k++) { gb[6 + k] += zb * a[k]; gb[k] -= zb * a[k]; ab[k] += zb * d12[k]; }
    }
    cross(a, ab, t);
    for (int k = 0; k < 3; k++) gb[3 + k] += t[k];
    cross(T.nf, nfb, t);
    for (int k = 0; k < 3; k++) gb[9 + k] += t[k];
  }
  if (stat)
    for (int k = 6; k < 12; k++) gb[k] = 0.f;
  return br;
}
"""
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
_COLLIDE_TUBE = ("  if (DENT_TUBE(pair)) {  // (forest_engine.dent) a sphere or capsule against a tube: dent_tube_fwd\n"
                 "    for (int sl = 0; sl < 2; sl++) {\n"
                 "      float dist, pos[3], fr[9];\n"
                 "      DentTube T;\n"
                 "      if (!dent_tube_fwd(t1, sl, p1, q1, sz1, p2, q2, sz2, c_tube[g2], &dist, pos, fr, T)) continue;\n"
                 "#ifdef PMARGIN\n"
                 "      if (dist < PMARGIN(pair)) add_contact(s, pair, sl, dist, pos, fr);\n"
                 "#else\n"
                 "      if (dist < 0.f) add_contact(s, pair, sl, dist, pos, fr);\n"
                 "#endif\n"
                 "    }\n    return;\n  }\n"
                 "  if (DENT_TUBE_BOX(pair)) {  // (forest_engine.dent) a tube against a box: dent_tbox_fwd\n"
                 "    for (int sl = 0; sl < 19; sl++) {\n"
                 "      float dist, pos[3], fr[9];\n"
                 "      DentTBox T;\n"
                 "      dent_tbox_fwd(sl, p1, q1, sz1, c_tube[g1], p2, q2, sz2, &dist, pos, fr, T);\n"
                 "#ifdef PMARGIN\n"
                 "      if (dist < PMARGIN(pair)) add_contact(s, pair, sl, dist, pos, fr);\n"
                 "#else\n"
                 "      if (dist < 0.f) add_contact(s, pair, sl, dist, pos, fr);\n"
                 "#endif\n"
                 "    }\n    return;\n  }\n")

_DECL_AT = "DKC int c_gbody["

_ADD_HEAD = ("__device__ __forceinline__ bool add_contact(S& s, int pair, int slot, float dist, const float* pos,\n"
             "                                            const float* frame) {\n")
_ADD_IN = ("  if (DENT_PAIR(pair)) {  // (forest_engine.dent: the modes' displacement; a contact they open is none)\n"
           "    dist = RSUB(dist, dent_offset(s.gx, s.gq, s.qpos, pair, pos, frame));\n"
           "    if (!(dist < 0.f)) return false;\n  }\n")
_MARGIN_ADD = "  s.con_dist[c] = RSUB(dist, PMARGIN(pair));  // (forest_engine.margin: d - includemargin)\n"
_MARGIN_ADD_NEW = ("  s.con_dist[c] = DENT_PAIR(pair) ? dist : RSUB(dist, PMARGIN(pair));  // (forest_engine.margin, "
                   "dent: a dent pair's distance is d - u)\n")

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
                     "          D = dent_D(la, lp, pos, k * imp, tri ? (HAS_CONDIM4 && s.con_dim[c] == 4 ? 6 : 4) : 1)\n"
                     "              / dent_g(pr, end, lp, pos, &br);\n"
                     "        }\n")

_REPLAY_RE = re.compile(r"\n  const int br = adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d, p, fr, &nu, nullptr, nullptr"
                        r"[^\n]*\);\n")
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
            "    D = dent_D(la, lp, d, k * imp, dim >= 3 ? (dim == 4 ? 6 : 4) : 1) / g;\n"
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

_GB_RE = re.compile(r"\n    adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d2, p2, fr2, &nu2, cot, gb[^\n]*\);\n")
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
_PHASE2 = ("  if constexpr (PHASE == 2) {  // the contacts of k_pre_a and k_ccd (the caller loaded them), in canonical order\n"
           "    __syncwarp();\n")
_PHASE2_NEW = _PHASE2 + ("    geom_poses(s, lane);  // (forest_engine.dent: the modes' Jacobian columns read the geom poses)\n"
                         "    __syncwarp();\n")

_CCD_SIG = "__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric) {\n"
_CCD_SIG_NEW = ("__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric,\n"
                "                      const float* qpos) {  // (forest_engine.dent: qpos for the modes)\n")
_CCD_N = "  if (!o.n) return;\n  const int c0 = atomicAdd(&g.ncon, o.n);\n"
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
_CCD_CALL = ", 64, 0, st>>>(cvq, cvn, cvcap, hand, fric);"
_CCD_CALL_NEW = ", 64, 0, st>>>(cvq, cvn, cvcap, hand, fric, k ? oqpos : qpos);"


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


def engine(src, m):
    """The final engine text (adjoint.cuda_source, after forest_engine.margin) with the dent edits; unchanged when
    off."""
    if not active(m):
        return src
    from nablaengine.forest_engine import margin as _margin
    src = _patch.sub(src, _DECL_AT, DECL + _DECL_AT, what="declarations")
    i = src.index(_ADD_HEAD) if src.count(_ADD_HEAD) == 1 else -1
    if i < 0:
        raise RuntimeError("forest_engine.dent: add_contact's head")
    t = src.rindex("template <class S>\n", 0, i)       # the functions before add_contact (after source.DEVICE's math)
    src = src[:t] + FUNCS + src[t:i + len(_ADD_HEAD)] + _ADD_IN + src[i + len(_ADD_HEAD):]
    if _margin.active(m):
        src = _patch.sub(src, _MARGIN_ADD, _MARGIN_ADD_NEW, what="add_contact's margin")
    src = _sub_all(src, _JAC, _JAC_NEW, "the contact Jacobian")
    src = _patch.sub(src, _PHASE2, _PHASE2_NEW, what="the split forward's second pre kernel's geom poses")
    src = _patch.sub(src, _ROWS, _ROWS_NEW, what="the contact rows")
    if "adj_contact_one(" in src:
        if _margin.active(m):
            src = _patch.sub(src, _REPLAY_MARGIN, _REPLAY_BOTH, what="adj_contact_one's margin replay")
        else:
            src = _re_once(src, _REPLAY_RE, _REPLAY_DENT, "adj_contact_one's replay")
        src = _patch.sub(src, _IMP, _IMP_NEW, what="adj_contact_one's impedance")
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
    from nablaengine.forest_engine import margin_convex as _mc
    text = _patch.sub(text, _CCD_SIG, _CCD_SIG_NEW, what="k_ccd's signature")
    text = _patch.sub(text, _CCD_N, _CCD_N_NEW, what="k_ccd's contacts")
    if _mc.active(m):
        text = _patch.sub(text, _CCD_DIST_MARGIN, _CCD_DIST_MARGIN_NEW, what="k_ccd's margin")
    return _patch.sub(text, _CCD_CALL, _CCD_CALL_NEW, what="k_ccd's launch")
