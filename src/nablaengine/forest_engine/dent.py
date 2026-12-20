"""Deformable objects as a smooth rigid shape, whole-body modes and a soft law per contact (forest engine).

An object that deforms under a grasp (a squash ball, a toilet roll) splits into two parts (P2P branch soft-objects,
bptt/deform: a harmonic finite-element reference of both objects):
- Whole-body modes: the shape's outward normal displacement u(e) = sum_k q_k Y_k(e), e the unit direction of a
  surface point in the geom's frame; kind 1 (a sphere): Y_0 the breathing harmonic and the five real degree-2 ones,
  all orthonormal on the unit sphere (Y00, xy, yz, Y20, xz, x^2 - y^2). Each mode is a slide joint of the model with
  its stiffness, damping, armature, frictionloss and DK_SOFT_JOINT's k3 / eta; the joints form a chain from the
  object's free root (root -> m_0 -> ... -> m_{K-1}, one slide each, body_pos 0) and the object's collision geom sits
  on the last body. prepare(m) sets their axes to 0, so they move nothing: the kinematics, the mass matrix (armature
  only) and every other part of the engine see a rigid object, and the invweights are the root's.
- This module adds the rest: a contact on the geom has the distance d - u(e) (e at the contact point; a contact the
  modes open, d - u >= 0, is dropped), its normal row the entry -Y_k(e) on mode k (the surface's outward motion
  closes the gap whichever side the geom is on), and the modes take -sum f Y_k(e) from the contact forces.
- A soft law per contact, F = a delta^p with delta the depth (custom numeric "dent_law:<geom>": partner radius, a, p
  triples; radius 0 a flat partner; a pair's (a, p) by the partner geom's radius, interpolated in log radius): the
  rows' stiffness k = a |d|^(p - 1) / (nrow D imp), so that the static normal force, nrow D k imp |d|, is the law's
  (D, imp: the pair's solimp and invweight), and the damping b = 2 zeta sqrt(k imp) (zeta the pair's solref damping
  ratio): the rows' reference dynamics critically damped, as MuJoCo's b = 2 dr sqrt(k), now with the law's k (a
  pyramid contact is nearly hard, R = 1 / D far below its mobility, so it follows aref). In the adjoint k's derivative enters as an effective dimp
  (contact_psi_vjp's only use of dimp is the position term's derivative), b's through contact_psi_vjp's bd.
Detection: a pair's margin (MuJoCo's, the sum of the geoms' margins) is the reach within which the narrow phase reports
a contact the modes may close (forest_engine.margin's culls and tests); a dent pair's distance is d - u, not d - margin.

The model: custom numeric "dent_modes:<geom>" = [kind] (1: sphere, 6 modes). Off (the text and constants unchanged)
without such numerics. Not with terrain, contact_surrogate, noslip, the mid-phase, elliptic cones on a law pair, or
contact_vjp's contact_grad.
"""
import re

import mujoco
import numpy as np
from nablaengine import _patch

MODES = "dent_modes:"
LAW = "dent_law:"
KIND_MODES = {1: 6}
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
    without collision geoms from a free root down to the geom's body)."""
    out = {}
    for g, data in _numerics(m, MODES).items():
        kind = int(round(float(data[0]))) if len(data) else 0
        if kind not in KIND_MODES:
            raise ValueError(f"forest_engine.dent: geom {g}: kind {kind} (kinds: {sorted(KIND_MODES)})")
        if kind == 1 and int(m.geom_type[g]) != SPHERE:
            raise ValueError(f"forest_engine.dent: geom {g}: kind 1 needs a sphere")
        joints, b = [], int(m.geom_bodyid[g])
        while b >= 1 and not (m.body_jntnum[b] == 1 and int(m.jnt_type[m.body_jntadr[b]]) == FREE):
            if m.body_jntnum[b] != 1 or int(m.jnt_type[m.body_jntadr[b]]) != SLIDE:
                raise ValueError(f"forest_engine.dent: geom {g}: body {b} between it and its free root is not one slide")
            if np.any(m.body_pos[b] != 0) or np.any(m.body_quat[b] != [1, 0, 0, 0]):
                raise ValueError(f"forest_engine.dent: geom {g}: mode body {b} not at its parent's frame")
            joints.append(int(m.body_jntadr[b]))
            b = int(m.body_parentid[b])
        if b < 1:
            raise ValueError(f"forest_engine.dent: geom {g}: no free root above it")
        joints = joints[::-1]
        if len(joints) != KIND_MODES[kind]:
            raise ValueError(f"forest_engine.dent: geom {g}: {len(joints)} mode joints, kind {kind} has "
                             f"{KIND_MODES[kind]}")
        out[g] = (kind, joints)
    return out


def active(m):
    """Whether model m has a dent geom or a law (the build's edits)."""
    return bool(_numerics(m, MODES) or _numerics(m, LAW))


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


def check(m, terrain=None, surrogate=False, noslip=False, midphase=False):
    """ValueError where the dent geoms or laws do not fit the build (none: nothing)."""
    if not active(m):
        return
    mg = mode_geoms(m)
    opts = [k for k, v in (("a terrain build", terrain is not None), ("contact_surrogate", surrogate),
                           ("noslip", noslip), ("the collision mid-phase", midphase)) if v]
    if opts:
        raise ValueError(f"forest_engine.dent: not with {', '.join(opts)}")
    for g, (_, js) in mg.items():
        if np.any(m.jnt_axis[js] != 0):
            raise ValueError(f"forest_engine.dent: geom {g}'s mode joints have axes: call forest_engine.dent.prepare(m)"
                             " on the model first")
        b = int(m.geom_bodyid[g])
        others = [h for h in range(m.ngeom) if h != g and m.geom_bodyid[h] in [m.jnt_bodyid[j] for j in js]
                  and (m.geom_contype[h] or m.geom_conaffinity[h] or h in set(m.pair_geom1) | set(m.pair_geom2))]
        if others or any(m.body_parentid[c] == b for c in range(m.nbody)):
            raise ValueError(f"forest_engine.dent: geom {g}: its mode bodies carry other collision geoms or children")
    if mg:   # the modes' springs are stiff against their armature: implicit (DK_SOFT_JOINT's soft dofs) or they blow up
        from nablaengine.forest_engine import model_hooks
        js = [j for _, j_ in mg.values() for j in j_]
        k3, eta = model_hooks.soft_joint_constants(m)
        dofs = [int(m.jnt_dofadr[j]) for j in js]
        if not model_hooks.soft_joint(m) or any(k3[d] == 0 and eta[d] == 0 for d in dofs):
            raise ValueError("forest_engine.dent: the mode joints need implicit springs: DK_SOFT_JOINT=1 and user words "
                             "k3 or eta > 0 on each (k3 = 1e-6 is enough)")
    laws = pair_laws(m)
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
    gdent, gdentn = np.full(ng, -1.0), np.zeros(ng)
    bdent = np.zeros(m.nbody)
    dentk, dentg = np.full(m.nv, -1.0), np.full(m.nv, -1.0)
    for g, (kind, js) in mode_geoms(m).items():
        if g not in gid:
            continue
        d0 = int(m.jnt_dofadr[js[0]])
        if [int(m.jnt_dofadr[j]) for j in js] != list(range(d0, d0 + len(js))):
            raise ValueError(f"forest_engine.dent: geom {g}: mode dofs not consecutive")
        gdent[gid[g]], gdentn[gid[g]] = d0, len(js)
        bdent[int(m.geom_bodyid[g])] = 1
        for k, j in enumerate(js):
            dentk[m.jnt_dofadr[j]], dentg[m.jnt_dofadr[j]] = k, gid[g]
    law = pair_laws(m)
    arrs = [gdent, gdentn, bdent, dentk, dentg, law.ravel()]
    lays = [("c_gdent", "i", ng, 1), ("c_gdentn", "i", ng, 1), ("c_bdent", "i", "nb", 1), ("c_dentk", "i", "nv", 1),
            ("c_dentg", "i", "nv", 1), ("c_plaw", "f", 2 * max(m.npair, 1), 1)]
    return np.concatenate([np.asarray(a, np.float64).ravel() for a in arrs]).astype(np.float32), lays


DECL = r"""
// (forest_engine.dent) deformable objects: whole-body modes (zero-axis slide dofs) and a soft law per contact
DKC int c_gdent[NGEOMC > 0 ? NGEOMC : 1], c_gdentn[NGEOMC > 0 ? NGEOMC : 1];  // geom: first mode dof (-1), count
DKC int c_bdent[NB];  // body: carries a dent geom
DKC int c_dentk[NV], c_dentg[NV];  // dof: its mode (-1: none) and that mode's geom
DKC float c_plaw[2 * (NPAIR > 0 ? NPAIR : 1)];  // pair: a, p of F = a delta^p (a = 0: none)
#define DENT_LAW(pr) (c_plaw[2 * (pr)] > 0.f)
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
// point p seen from geom g: u = p - x_g (world), e = R_g^T u / |u| (the geom's frame); returns |u|
__device__ __forceinline__ float dent_dir(const float (*gx)[3], const float (*gq)[4], int g, const float* p, float* u,
                                          float* e) {
  for (int t = 0; t < 3; t++) u[t] = RSUB(p[t], gx[g][t]);
  const float qc[4] = {gq[g][0], -gq[g][1], -gq[g][2], -gq[g][3]};
  float ul[3];
  qrot_rn(qc, u, ul);
  const float n = sqrtf(dot3_rn(ul, ul)), inv = n > 1e-12f ? 1.f / n : 0.f;
  for (int t = 0; t < 3; t++) e[t] = RMUL(ul[t], inv);
  return n;
}
// mode k of geom g at point p: Y_k(e)
__device__ __forceinline__ float dent_phi(const float (*gx)[3], const float (*gq)[4], int g, int k, const float* p) {
  float u[3], e[3], gr[3];
  dent_dir(gx, gq, g, p, u, e);
  return dent_sh(k, e, gr);
}
// the modes' outward displacement at p on geom g (0: a rigid geom), sum_k Y_k(e) q_k
__device__ __forceinline__ float dent_offset_g(const float (*gx)[3], const float (*gq)[4], const float* qpos, int g,
                                               const float* p) {
  const int d0 = c_gdent[g];
  if (d0 < 0) return 0.f;
  float u[3], e[3], gr[3], off = 0.f;
  dent_dir(gx, gq, g, p, u, e);
  for (int k = 0; k < c_gdentn[g]; k++) off = RFMA(dent_sh(k, e, gr), qpos[DQADR(d0 + k)], off);
  return off;
}
__device__ __forceinline__ float dent_offset(const float (*gx)[3], const float (*gq)[4], const float* qpos, int pair,
                                             const float* p) {
  return RADD(dent_offset_g(gx, gq, qpos, PG1(pair), p), dent_offset_g(gx, gq, qpos, PG2(pair), p));
}
// a law pair's row stiffness at distance d < 0: a |d|^(p - 1) / (nr D imp) (the static normal force a |d|^p)
__device__ __forceinline__ float dent_k(int pr, float d, float D, float imp, int nr) {
  const float a = c_plaw[2 * pr], p = c_plaw[2 * pr + 1], x = fmaxf(-d, 0.f);
  return RMUL(a, powf(x, RSUB(p, 1.f))) / RMUL(RMUL((float)nr, D), imp);
}
// a law pair's row damping: critical (the pair's solref damping ratio zeta) for the rows' reference dynamics,
// b = 2 zeta sqrt(k imp) = 2 zeta sqrt(a x^(p - 1) / (nr D)), x = max(|d|, 0.1 mm) (MuJoCo's b = 2 dr sqrt(k) with
// the law's k). A pyramid contact is nearly hard (its R = 1 / D far below the contact's mobility), so it follows
// aref = -k imp d - b v: a damping set against the physical mass instead rang (zeta ~ 0.1 at mu 0.5)
__device__ __forceinline__ float dent_b(int pr, float d, float D, int nr) {
  const float a = c_plaw[2 * pr], p = c_plaw[2 * pr + 1], x = fmaxf(-d, 1e-4f);
  return RMUL(RMUL(2.f, PSOLREF(pr)[1]), sqrtf(RMUL(a, powf(x, RSUB(p, 1.f))) / RMUL((float)nr, D)));
}
"""

_DECL_AT = "DKC int c_gbody["

_ADD_HEAD = ("__device__ __forceinline__ bool add_contact(S& s, int pair, int slot, float dist, const float* pos,\n"
             "                                            const float* frame) {\n")
_ADD_IN = ("  if (DENT_PAIR(pair)) {  // (forest_engine.dent: the modes' displacement; a contact they open is none)\n"
           "    dist = RSUB(dist, dent_offset(s.gx, s.gq, s.qpos, pair, pos));\n"
           "    if (!(dist < 0.f)) return false;\n  }\n")
_MARGIN_ADD = "  s.con_dist[c] = RSUB(dist, PMARGIN(pair));  // (forest_engine.margin: d - includemargin)\n"
_MARGIN_ADD_NEW = ("  s.con_dist[c] = DENT_PAIR(pair) ? dist : RSUB(dist, PMARGIN(pair));  // (forest_engine.margin, "
                   "dent: a dent pair's distance is d - u)\n")

_JAC = "\n          for (int dd = 0; dd < 3; dd++) s.con_J[c][dd][k] = dot3(fr + 3 * dd, jp);\n"
_JAC_NEW = _JAC + ("          if (c_dentk[i] >= 0) s.con_J[c][0][k] = -dent_phi(s.gx, s.gq, c_dentg[i], c_dentk[i], pos);"
                   "  // (forest_engine.dent)\n")

_ROWS = "\n        s.con_row[c] = r0; s.con_nrow[c] = nr;\n"
_ROWS_NEW = _ROWS + ("        if (DENT_LAW(s.con_pair[c])) {  // (forest_engine.dent: the contact's soft law and its damping)\n"
                     "          const int dnr = tri ? (HAS_CONDIM4 && s.con_dim[c] == 4 ? 6 : 4) : 1;\n"
                     "          k = dent_k(s.con_pair[c], pos, D, imp, dnr);\n"
                     "          bb = dent_b(s.con_pair[c], pos, D, dnr);\n        }\n")

_REPLAY_RE = re.compile(r"\n  const int br = adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d, p, fr, &nu, nullptr, nullptr"
                        r"[^\n]*\);\n")
_REPLAY_MARGIN = "\n  d = RSUB(d, PMARGIN(pair));  // (forest_engine.margin: the forward's d - includemargin)\n"
_REPLAY_DENT = "  if (DENT_PAIR(pair)) d = RSUB(d, dent_offset(s.gx, s.gq, s.q, pair, p));  // (forest_engine.dent)\n"
_REPLAY_BOTH = ("\n  d = DENT_PAIR(pair) ? RSUB(d, dent_offset(s.gx, s.gq, s.q, pair, p)) : RSUB(d, PMARGIN(pair));"
                "  // (forest_engine.margin, dent)\n")

_IMP = "\n  const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];\n"
_IMP_NEW = ("\n  float k = ri[0], dimp = ri[3], b = ri[1], dent_bd = 0.f;\n  const float imp = ri[2], D = ri[4], dD = ri[5];\n"
            "  if (DENT_LAW(pair)) {  // (forest_engine.dent) the law's k(d); its derivative as an effective dimp:\n"
            "    // k imp d = -a |d|^p / (nr D), d/dd = k (imp + dimp' d), dimp' = imp (p - 1) / d - imp dD / D;\n"
            "    // its damping b(d) (dent_b), db/dd = b ((p - 1) / d - dD / D) / 2 (the first term 0 on the floor of |d|)\n"
            "    const int nr = dim >= 3 ? (dim == 4 ? 6 : 4) : 1;\n"
            "    const float pm = RSUB(c_plaw[2 * pair + 1], 1.f);\n"
            "    k = dent_k(pair, d, D, imp, nr);\n"
            "    dimp = imp * pm / d - imp * dD / D;\n"
            "    b = dent_b(pair, d, D, nr);\n"
            "    dent_bd = 0.5f * b * ((-d > 1e-4f ? pm / d : 0.f) - dD / D);\n  }\n")

_SLIDE = ("\n      const float vi = sg * s.v[d0], ai = sg * s.a[d0], li = sg * s.lam[d0], *z = s.z[bi];\n"
          "      for (int t = 0; t < 3; t++) { Vv[t] += vi * z[t]; Va[t] += ai * z[t]; Vl[t] += li * z[t]; }\n")
_SLIDE_NEW = _SLIDE + ("      if (c_dentk[d0] >= 0) {  // (forest_engine.dent) a mode: column -sg Y_k(e) n (its normal row -Y_k)\n"
                       "        const float ph = -sg * dent_phi(s.gx, s.gq, c_dentg[d0], c_dentk[d0], p);\n"
                       "        for (int t = 0; t < 3; t++) { Vv[t] += vi * ph * fr[t]; Va[t] += ai * ph * fr[t]; "
                       "Vl[t] += li * ph * fr[t]; }\n      }\n")

_PBAR = "\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
_PBAR_NEW = _PBAR + r"""  // (forest_engine.dent) the modes' terms: their columns -Y_k(e) n give n bar -(S_v W_v + S_a W_a + S_l W_l),
  // S_* = sum_k Y_k (v_k, a_k, lam_k); Y_k(e(p, x_g, R_g)) in the columns and in d - sum q_k Y_k gives the weights
  // w_k = -(q_k d bar + v_k n.W_v + a_k n.W_a + lam_k n.W_l) on grad Y_k: p bar += G, x_g bar -= G, t_g bar += G x u
  float dent_xb[3] = {0.f, 0.f, 0.f}, dent_tb[3] = {0.f, 0.f, 0.f};
  int dent_side = -1;
  if (DENT_PAIR(pair)) {
    const int gd = c_gdent[g1] >= 0 ? g1 : g2, d0 = c_gdent[gd];
    dent_side = gd == g1 ? 0 : 1;
    float u[3], e[3], gr[3], gb_[3] = {0.f, 0.f, 0.f}, Sv = 0.f, Sa = 0.f, Sl = 0.f;
    const float un = dent_dir(s.gx, s.gq, gd, p, u, e);
    const float nWv = dot3(fr, Wv), nWa = dot3(fr, Wa), nWl = dot3(fr, Wl), db = cot[0];
    for (int k = 0; k < c_gdentn[gd]; k++) {
      const int i = d0 + k;
      const float ph = dent_sh(k, e, gr);
      Sv += ph * s.v[i]; Sa += ph * s.a[i]; Sl += ph * s.lam[i];
      const float wk = -(s.q[DQADR(i)] * db + s.v[i] * nWv + s.a[i] * nWa + s.lam[i] * nWl);
      for (int t = 0; t < 3; t++) gb_[t] += wk * gr[t];
    }
    for (int t = 0; t < 3; t++) cot[4 + t] -= Sv * Wv[t] + Sa * Wa[t] + Sl * Wl[t];
    const float ge = dot3(gb_, e), inv = un > 1e-12f ? 1.f / un : 0.f;
    float gl[3], G[3];
    for (int t = 0; t < 3; t++) gl[t] = (gb_[t] - ge * e[t]) * inv;  // the gradient in the geom's frame
    qrot(s.gq[gd], gl, G);                                            // in the world
    for (int t = 0; t < 3; t++) { cot[1 + t] += G[t]; dent_xb[t] = -G[t]; }
    cross(G, u, dent_tb);
  }
"""

_GB_RE = re.compile(r"\n    adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d2, p2, fr2, &nu2, cot, gb[^\n]*\);\n")
_GB_ADD = ("    if (dent_side >= 0)  // (forest_engine.dent) the modes' pose terms on the dent geom\n"
                 "      for (int t = 0; t < 3; t++) { gb[6 * dent_side + t] += dent_xb[t]; "
                 "gb[6 * dent_side + 3 + t] += dent_tb[t]; }\n")

_CS_OUT = "\n  for (int t = 0; t < 12; t++) cs[12 + t] = fg[t];\n"
_CS_OUT_NEW = _CS_OUT + ("  for (int t = 0; t < 3; t++) cs[CS_DENT + t] = fr[t];  // (forest_engine.dent)\n"
                         "  cs[CS_DENT + 3] = cot[0];\n")

_PSI_SIG = "                                                ) {\n  float vf[3], af[3], lf[3];  // frame components\n"
_PSI_SIG_NEW = ("                                                , float bd = 0.f) {  // bd: d b / dd (forest_engine.dent)\n"
                "  float vf[3], af[3], lf[3];  // frame components\n")
_PSI_DB = "db += ul * (dD * x + D * gd);"
_PSI_DB_NEW = "db += ul * (dD * x + D * (gd + bd * uv));"
_PSI_CALL4 = "dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n"
_PSI_CALL4_NEW = "dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl, dent_bd);\n"
_PSI_CALL = "Wv, Wa, Wl, cot, cot + 4);\n#endif\n"
_PSI_CALL_NEW = "Wv, Wa, Wl, cot, cot + 4, dent_bd);\n#endif\n"

_CS_N = "#define CS_N (HAS_CONDIM4 ? 33 : 24)"
_CS_N_NEW = "#define CS_N (HAS_CONDIM4 ? 37 : 28)  // (forest_engine.dent: + the normal and d bar)"

_SHFL_RE = re.compile(r"\n( *)for \(int k = 0; k < 12; k\+\+\) w\[k\] = __shfl_sync\(0xffffffffu, cw\[k\], j\);\n")
_SHFL_ADD = ("{i}if (UNIFORM(c_bdent[c1] || c_bdent[c2]))  // (forest_engine.dent)\n"
             "{i}  for (int k = CS_DENT; k < CS_DENT + 4; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);\n")
_LANE_SLIDE_RE = re.compile(r"\n( *)if \(jt == JSLIDE\) \{  // column z: P_v, and z rotates with the body\n"
                            r"( *)pv\[0\] \+= sg \* dot3\(z, wv\);\n")
_LANE_SLIDE_ADD = ("{i}if (c_dentk[di] >= 0) {{  // (forest_engine.dent) a mode: P_v -Y_k n.W_v, P_q -Y_k d bar\n"
                   "{i}  const float ph = dent_phi(s.gx, s.gq, c_dentg[di], c_dentk[di], w + 9);\n"
                   "{i}  pv[0] -= ph * dot3(w + CS_DENT, wv);\n"
                   "{i}  s.Pq[di] -= ph * w[CS_DENT + 3];\n{i}}}\n")


def _re_indent(src, rx, add, what, group=1):
    """src with add (formatted with the match's indentation of group, as {i}) after rx's only match."""
    hits = list(rx.finditer(src))
    if len(hits) != 1:
        raise RuntimeError(f"forest_engine.dent: {what}: found {len(hits)} times")
    h = hits[0]
    return src[:h.end()] + add.format(i=h.group(group)) + src[h.end():]


_CCD_SIG = "__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric) {\n"
_CCD_SIG_NEW = ("__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric,\n"
                "                      const float* qpos) {  // (forest_engine.dent: qpos for the modes)\n")
_CCD_N = "  if (!o.n) return;\n  const int c0 = atomicAdd(&g.ncon, o.n);\n"
_CCD_N_NEW = ("  if (DENT_PAIR(pair)) {  // (forest_engine.dent) the modes' displacement; contacts they open dropped\n"
              "    const float* qw = qpos + (size_t)w * NQ;\n    int n = 0;\n"
              "    for (int j = 0; j < o.n; j++) {\n"
              "      const float dj = RSUB(o.dist[j], dent_offset(g.gx, g.gq, qw, pair, o.pos[j]));\n"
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
    src = _patch.sub(src, _ROWS, _ROWS_NEW, what="the contact rows")
    if "adj_contact_one(" in src:
        if _margin.active(m):
            src = _patch.sub(src, _REPLAY_MARGIN, _REPLAY_BOTH, what="adj_contact_one's margin replay")
        else:
            src = _re_once(src, _REPLAY_RE, _REPLAY_DENT, "adj_contact_one's replay")
        src = _patch.sub(src, _IMP, _IMP_NEW, what="adj_contact_one's impedance")
        src = _patch.sub(src, _PSI_SIG, _PSI_SIG_NEW, what="contact_psi_vjp's signature")
        src = _sub_all(src, _PSI_DB, _PSI_DB_NEW, "contact_psi_vjp's d bar", at_least=2)
        src = _patch.sub(src, _PSI_CALL4, _PSI_CALL4_NEW, what="adj_contact_one's contact_psi_vjp call (condim 4)")
        src = _patch.sub(src, _PSI_CALL, _PSI_CALL_NEW, what="adj_contact_one's contact_psi_vjp call")
        src = _patch.sub(src, _SLIDE, _SLIDE_NEW, what="adj_contact_one's slide columns")
        src = _patch.sub(src, _PBAR, _PBAR_NEW, what="adj_contact_one's p bar")
        src = _re_once(src, _GB_RE, _GB_ADD, "adj_contact_one's geom cotangents")
        src = _patch.sub(src, _CS_OUT, _CS_OUT_NEW, what="adj_contact_one's words")
        src = _patch.sub(src, _CS_N, _CS_N_NEW, what="CS_N")
        src = _re_indent(src, _SHFL_RE, _SHFL_ADD, "the body lanes' shuffles")
        src = _re_indent(src, _LANE_SLIDE_RE, _LANE_SLIDE_ADD, "the body lanes' slide", group=2)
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
