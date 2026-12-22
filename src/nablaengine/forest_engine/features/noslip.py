"""MuJoCo's noslip post-pass on the forest engine (opt.noslip_iterations > 0, opt.noslip_tolerance): forward and adjoint.

The pass follows MuJoCo 3.17's mj_solNoSlip and its use in mj_fwdConstraint (engine_solver.c, engine_forward.c;
github.com/google-deepmind/mujoco, Apache License 2.0; the algorithm is reimplemented here in float32, no code is
copied). After the Newton solve, with the Newton forces f* of every row:"""

import mujoco
import numpy as np
from nablaengine import _patch
from nablaengine.engine_common.elliptic import cone_hessian_c as _cone_hessian_c
from nablaengine import cuda_src as _cu

NS_FLAG_NONCONV = 1 << 8
NS_FLAG_OVERFLOW = 1 << 9
NS_FLAG_SKIPPED = 1 << 10
ADJ_NOSLIP = 1 << 14
ADJ_NOSLIP_DEPENDENT = 1 << 20  # the adjoint's QR met a dependent free direction: the gradient is not valid
NS_STATUS = dict(free=0, upper=1, lower=2, newton=3)
CON_WORDS = 13


def enabled(m):
    """True when model m asks for the noslip pass."""
    return int(m.opt.noslip_iterations) > 0


def ns_cap(m, max_contacts=None):
    """Friction-direction capacity per world: the frictionloss rows plus (2 or, with condim-4 pairs, 3) per contact,
    at most 128."""
    from nablaengine.forest_engine import step
    nc = max_contacts or step.maxcon(m)
    per = 3 if bool((m.pair_dim == 4).any()) else 2
    return int(min(int((m.dof_frictionloss > 0).sum()) + per * nc, 128))


def problems(m):
    """Reasons the forest engine's noslip pass does not take model m (empty: supported, or noslip off)."""
    if not enabled(m):
        return []
    out = []
    if elliptic(m):
        if any(int(d) == 6 for d in m.pair_dim):
            out.append("elliptic cone with condim 6 (the pass solves condim 3 and 4 contacts)")
    for e in range(m.neq):
        t = int(m.eq_type[e])
        if t not in (int(mujoco.mjtEq.mjEQ_JOINT), int(mujoco.mjtEq.mjEQ_CONNECT)):
            out.append(f"equality {e}: type {t} (joint and connect equalities only)")
        elif len(eq_trees(m, e)) > 1:
            out.append(f"equality {e} across two kinematic trees (its rows would join islands; not implemented)")
    if any(bool(m.tendon_limited[t]) or float(m.tendon_frictionloss[t]) > 0 for t in range(m.ntendon)) or any(
            int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_TENDON) for e in range(m.neq)):
        out.append("tendon constraint rows (a limited tendon, tendon frictionloss or a tendon equality; not implemented)")
    if m.nbody > 64:
        out.append("more than 63 bodies (the pass's island masks are 64 bits)")
    if m.nv > 128:
        out.append("more than 128 dofs")
    if mujoco.mjtDisableBit.mjDSBL_ISLAND & int(m.opt.disableflags):
        out.append("islands disabled (the pass runs per island, MuJoCo's default)")
    return out


def elliptic(m):
    return int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)


def eq_trees(m, e):
    """The kinematic trees (root bodies) the rows of equality e act on (joint: its joints' bodies; connect: its bodies;
    the world excluded)."""
    if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
        js = [int(m.eq_obj1id[e])] + ([int(m.eq_obj2id[e])] if int(m.eq_obj2id[e]) >= 0 else [])
        bs = [int(m.jnt_bodyid[j]) for j in js]
    else:
        bs = [int(m.eq_obj1id[e]), int(m.eq_obj2id[e])]
    return sorted({int(m.body_rootid[b]) for b in bs if b > 0})


def con_words(m):
    """Tape words per contact: position, frame, D (and, elliptic, the QCQP multiplier of a contact on its ellipse)."""
    return CON_WORDS + (1 if elliptic(m) else 0)


def eq_text(m):
    """The equality rows' trees for the islands (kind 5: joint equality e, kind 6: connect c)."""
    if not m.neq:
        return ""
    J = [e for e in range(m.neq) if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT)]
    C = [e for e in range(m.neq) if int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_CONNECT)]
    t5 = [(eq_trees(m, e) or [0])[0] for e in J] or [0]
    t6 = [(eq_trees(m, e) or [0])[0] for e in C] or [0]
    return (f"__device__ const int c_ns_eqt5[{len(t5)}] = {{{', '.join(map(str, t5))}}};  // (noslip) joint equality -> tree\n"
            f"__device__ const int c_ns_eqt6[{len(t6)}] = {{{', '.join(map(str, t6))}}};  // (noslip) connect -> tree\n")


def check(m):
    p = problems(m)
    if p:
        raise ValueError("noslip (opt.noslip_iterations > 0) on the forest engine: not supported for this model: "
                         + "; ".join(p))


PARAM_FIELDS = ("object_size", "torso_mass", "torso_inertia", "dof_damping", "foot_solref", "foot_solimp",
                "foot_torsional")


def resolve_pairs(m, spec):
    """noslip_pairs to a sorted tuple of pair indices, or None when it selects every pair (the unrestricted text).
    spec: "objects" (the pairs with a geom on an unactuated tree rooted in a free joint and the other geom on another
    body that is not the world: robot / object and object / object contacts, not object / floor), or an iterable of
    pair indices, pair names, or (name, name) of two bodies or two geoms."""
    import mujoco
    if spec is None:
        return None
    O = mujoco.mjtObj
    if isinstance(spec, str):
        if spec != "objects":
            raise ValueError(f"noslip_pairs={spec!r}: a rule is 'objects', else a list of pairs")
        act_trees = {int(m.body_rootid[m.jnt_bodyid[m.actuator_trnid[a, 0]]]) for a in range(m.nu)
                     if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}

        def obj(b):
            r = int(m.body_rootid[b])
            return (b > 0 and r not in act_trees and m.body_jntnum[r] == 1
                    and m.jnt_type[m.body_jntadr[r]] == mujoco.mjtJoint.mjJNT_FREE)
        sel = []
        for p in range(m.npair):
            b1, b2 = int(m.geom_bodyid[m.pair_geom1[p]]), int(m.geom_bodyid[m.pair_geom2[p]])
            if b1 > 0 and b2 > 0 and (obj(b1) or obj(b2)) and m.body_rootid[b1] != m.body_rootid[b2]:
                sel.append(p)
    else:
        sel = set()
        for e in spec:
            if isinstance(e, (int, np.integer)):
                if not 0 <= int(e) < m.npair:
                    raise ValueError(f"noslip_pairs: pair index {e} outside 0 .. {m.npair - 1}")
                sel.add(int(e))
            elif isinstance(e, str):
                p = mujoco.mj_name2id(m, O.mjOBJ_PAIR, e)
                if p < 0:
                    raise ValueError(f"noslip_pairs: no pair named {e!r}")
                sel.add(p)
            else:
                a, b = e
                ga, gb = mujoco.mj_name2id(m, O.mjOBJ_GEOM, a), mujoco.mj_name2id(m, O.mjOBJ_GEOM, b)
                if ga >= 0 and gb >= 0:
                    hit = [p for p in range(m.npair) if {int(m.pair_geom1[p]), int(m.pair_geom2[p])} == {ga, gb}]
                else:
                    ba, bb = mujoco.mj_name2id(m, O.mjOBJ_BODY, a), mujoco.mj_name2id(m, O.mjOBJ_BODY, b)
                    if ba < 0 or bb < 0:
                        raise ValueError(f"noslip_pairs: {e!r} names neither two geoms nor two bodies")
                    hit = [p for p in range(m.npair) if {int(m.geom_bodyid[m.pair_geom1[p]]),
                                                         int(m.geom_bodyid[m.pair_geom2[p]])} == {ba, bb}]
                if not hit:
                    raise ValueError(f"noslip_pairs: no contact pair between {a!r} and {b!r}")
                sel.update(hit)
    sel = tuple(sorted(sel))
    if not sel:
        raise ValueError("noslip_pairs selects no contact pair")
    return None if len(sel) == m.npair else sel


def mask_text(m, pairs):
    """The pair mask of a restricted build (c_nsmask, NS_PAIR) or, for None, NS_PAIR true."""
    if pairs is None:
        return "#define NS_PAIR(pr) true  // (every pair: MuJoCo's noslip)\n"
    w = [0] * ((m.npair + 31) // 32)
    for p in pairs:
        w[p >> 5] |= 1 << (p & 31)
    return (f"__device__ const unsigned c_nsmask[{len(w)}] = {{{', '.join(f'{x}u' for x in w)}}};  // noslip_pairs\n"
            "#define NS_PAIR(pr) ((c_nsmask[(pr) >> 5] >> ((pr) & 31)) & 1u)\n")


def check_foot(m, params, foot_pairs, pairs):
    """ValueError for foot parameters (PhysicsParams foot_*) with foot pairs in the noslip rows."""
    if not params or not any(f.startswith("foot_") for f in params.fields):
        return
    fp = {int(p) for p in np.asarray(foot_pairs if foot_pairs is not None else [], int).ravel()}
    sel = set(range(m.npair)) if pairs is None else set(pairs)
    both = sorted(fp & {p for p in sel if int(m.pair_dim[p]) >= 3})
    if both:
        raise ValueError(f"noslip: the foot parameters ({[f for f in params.fields if f.startswith('foot_')]}) need the"
                         f" foot pairs outside the noslip rows (noslip_pairs); in them: {both[:8]}")


def check_params(m, params, pairs=None):
    """ValueError for PhysicsParams fields the noslip build does not take (params: a PhysicsParams or None)."""
    if not params:
        return
    bad = [f for f in params.fields if f not in PARAM_FIELDS]
    if bad:
        raise ValueError(f"noslip (opt.noslip_iterations > 0): PhysicsParams {bad} not supported (it takes "
                         f"{PARAM_FIELDS}; dof_armature, gravity, xfrc: their lam1 terms of the second pass are missing)")


PFOOT_PARTIALS = "  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"


def params_hooks(src):
    """The world_params text with noslip: the foot pairs' parameter partials in pass A only."""
    return _patch.sub(src, PFOOT_PARTIALS, "  if (PFOOT(pair) && zone && !s.ns_pass) {  // the foot pair's parameters "
                "(world_params; noslip: pass A only)\n")


def defines(m, max_contacts=None):
    tol = float(np.float32(m.opt.noslip_tolerance))
    return (f"#define NOSLIP 1  // forest_engine.noslip: MuJoCo's noslip post-pass\n"
            f"#define NS_ITER {int(m.opt.noslip_iterations)}  // opt.noslip_iterations\n"
            f"#define NS_TOL {tol!r}f  // opt.noslip_tolerance\n"
            f"#define NS_CAP {ns_cap(m, max_contacts)}  // friction directions per world\n"
            f"#define NS_NSR ((NS_CAP + 31) / 32)\n"
            f"#define NS_FLAG_NONCONV {NS_FLAG_NONCONV}u\n#define NS_FLAG_OVERFLOW {NS_FLAG_OVERFLOW}u\n"
            f"#define NS_FLAG_SKIPPED {NS_FLAG_SKIPPED}u\n#define NS_CON_WORDS {con_words(m)}\n"
            f"#ifndef ADJ_NOSLIP_DEPENDENT\n#define ADJ_NOSLIP_DEPENDENT {ADJ_NOSLIP_DEPENDENT}u\n#endif\n" + eq_text(m))



HAND = """  // forest_engine.noslip: the pass's scratch (k_post)
  float ns_f[NEFC];  // the rows' forces (Newton, then noslip)
  float ns_f0[NEFC];  // the Newton forces f*
  float ns_Z[NS_CAP][NV];  // L^-1 g_k of direction k
  float ns_A[NS_CAP][NS_CAP];  // A = Z' Z = G M^-1 G'
  int ns_dir[NS_CAP];  // direction k: its first row | pair t << 10 (3: a frictionloss row) | contact << 12
  int ns_dst[NS_CAP];  // its final status (noslip.NS_STATUS)
  int ns_k0[MAXCON];  // contact c's first direction
  int ns_isl[NB];  // tree (root body) -> island representative, -1: no rows
  float ns_scale[NB];  // island representative -> 1 / trace(M) over its dofs
"""

FWD_DECL = """
#if NOSLIP
template <class S> __device__ void noslip_pass(S& s, int lane, float* rec);  // (forest_engine.noslip)
#endif
"""

FWD_DEVICE = _cu.section("noslip.cuh", "fwd")

ELL_FWD_DEVICE = _cu.section("noslip.cuh", "ell_fwd")


def _fwd_text(m):
    """FWD_DEVICE for model m: the pyramidal text as is; elliptic: one direction per friction row (g = J_t), the
    contact's directions solved together (ns_ell_block), the QCQP multipliers on the tape; equality rows' trees."""
    t = FWD_DEVICE
    def sub(a, b, n=1):
        nonlocal t
        assert t.count(a) == n, f"noslip forward edit: found {t.count(a)} times: {a[:80]!r}"
        t = t.replace(a, b)
    if m.neq:
        sub("      if (kind <= 1) { used |= 1ull << ns_tree(c_dofbody[a]); continue; }\n",
            "      if (kind <= 1) { used |= 1ull << ns_tree(c_dofbody[a]); continue; }\n"
            "      if (kind == 5 || kind == 6) { used |= 1ull << (kind == 5 ? c_ns_eqt5[a] : c_ns_eqt6[a]); continue; }"
            "  // (equality rows: one tree each)\n")
        sub("    if (kind <= 1) tr = ns_tree(c_dofbody[a]);\n    else {",
            "    if (kind <= 1) tr = ns_tree(c_dofbody[a]);\n    else if (kind == 5 || kind == 6) tr = kind == 5 ? c_ns_eqt5[a] : c_ns_eqt6[a];\n    else {")
        sub("          if (kind <= 1) tr = ns_tree(c_dofbody[a]);\n          else {",
            "          if (kind <= 1) tr = ns_tree(c_dofbody[a]);\n"
            "          else if (kind == 5 || kind == 6) tr = kind == 5 ? c_ns_eqt5[a] : c_ns_eqt6[a];\n          else {")
    if not elliptic(m):
        return t
    sub("  return 2.f * mt * acc;\n}\n", "  (void)mt;\n  return acc;  // (elliptic: the frame row itself)\n}\n")
    sub("NS_PAIR(s.con_pair[c]) ? min(s.con_dim[c] - 1, s.con_nrow[c] / 2) : 0;",
        "NS_PAIR(s.con_pair[c]) ? min(s.con_dim[c] - 1, s.con_nrow[c] - 1) : 0;  // (elliptic: a direction per friction row)")
    sub("g.ns_dir[k0 + t] = (s.con_row[c] + 2 * t) | t << 10 | c << 12;",
        "g.ns_dir[k0 + t] = (s.con_row[c] + 1 + t) | t << 10 | c << 12;")
    sub("      for (int q = 0; q < ndc; q++) z[s.con_dof[c][q]] = 2.f * mt * s.con_J[c][1 + tt][q];\n",
        "      (void)mt;\n      for (int q = 0; q < ndc; q++) z[s.con_dof[c][q]] = s.con_J[c][1 + tt][q];\n")
    sub("      rr[t] = ns_gdot(s, dir, s.tmp) - (s.efc_aref[r0] - s.efc_aref[r0 + 1]);\n"
        "      mm[t] = 0.5f * (F[r0] + F[r0 + 1]); yy[t] = 0.5f * (F[r0] - F[r0 + 1]);\n",
        "      rr[t] = ns_gdot(s, dir, s.tmp) - s.efc_aref[r0];  // (elliptic: the friction row's residual)\n"
        "      mm[t] = F[s.con_row[c]]; yy[t] = F[r0];  // (the normal force, the row's force)\n")
    sub("      const float akk = g.ns_A[k][k];\n",
        "      if (k >= NFLOSS) {  // (elliptic: the contact's directions as one block)\n"
        "        k += ns_ell_block(s, g, k, ndir, rr, yy, st, m, imp, ik, lane) - 1;\n"
        "        continue;\n      }\n"
        "      const float akk = g.ns_A[k][k];\n")
    sub("    else { F[r0] = mm[t] + yy[t]; F[r0 + 1] = mm[t] - yy[t]; }\n    g.ns_dst[k] = st[t];\n",
        "    else F[r0] = yy[t];  // (elliptic: the friction row)\n    g.ns_dst[k] = st[t];\n"
        "    g.ns_Z[k][0] = rr[t];  // (the final residual, for the multipliers below)\n")
    sub("        const int np = min(s.con_dim[c] - 1, s.con_nrow[c] / 2), k0 = g.ns_k0[c];\n",
        "        const int np = min(s.con_dim[c] - 1, s.con_nrow[c] - 1), k0 = g.ns_k0[c];\n")
    sub("      __stcs(rec + OFF_NSST + c, __uint_as_float(w));\n",
        "      __stcs(rec + OFF_NSST + c, __uint_as_float(w));\n"
        "      float la = 0.f;  // (elliptic) on the ellipse: r + la W x = 0, la = -x.r / x'Wx (W = diag 1 / mu^2)\n"
        "      if (c < ncon && s.con_dim[c] >= 3 && NS_PAIR(s.con_pair[c]) && (w & 3u) == 1u) {\n"
        "        const int np = min(s.con_dim[c] - 1, s.con_nrow[c] - 1), k0 = g.ns_k0[c];\n"
        "        float xr = 0.f, xw = 0.f;\n"
        "        for (int t = 0; t < np && k0 + t < ndir; t++) {\n"
        "#if HAS_CONDIM4\n"
        "          const float mt = t == 2 ? PMUS(s.con_pair[c]) : s.con_mu[c];\n"
        "#else\n"
        "          const float mt = s.con_mu[c];\n"
        "#endif\n"
        "          const float xt = F[s.con_row[c] + 1 + t];\n"
        "          xr += xt * g.ns_Z[k0 + t][0]; xw += xt * xt / (mt * mt);\n"
        "        }\n"
        "        la = xw > 0.f ? fmaxf(0.f, -xr / xw) : 0.f;\n"
        "      }\n"
        "      __stcs(rec + OFF_NSCON + NS_CON_WORDS * c + 13, la);\n")
    return ELL_FWD_DEVICE + t


PRE_ANCHOR = ("      __stcs(rec + OFF_CON + i, __uint_as_float(e));\n    }\n}\n")
PRE_ADD = ("      __stcs(rec + OFF_CON + i, __uint_as_float(e));\n    }\n"
           "  if (rec) {  // tape (forest_engine.noslip): each contact's position, frame and its rows' D\n"
           "    __syncwarp();\n"
           "    for (int i = lane; i < MAXCON; i += 32) {\n"
           "      float* o = rec + OFF_NSCON + NS_CON_WORDS * i;\n"
           "      const bool v = i < ncon;\n"
           "      for (int t = 0; t < 3; t++) __stcs(o + t, v ? s.con_pos[i][t] : 0.f);\n"
           "      for (int t = 0; t < 9; t++) __stcs(o + 3 + t, v ? s.con_frame[i][t] : 0.f);\n"
           "      __stcs(o + 12, v && s.con_nrow[i] > 0 ? s.efc_D[s.con_row[i]] : 0.f);\n"
           "    }\n"
           "  }\n}\n")

PRE_ANCHOR_W1 = ("      __stcs(rec + OFF_CON + i, __uint_as_float(e));\n    }\n  }  // warp 1 (or the only warp)\n")

ZONE_BLOCK = ("  if (rec) {  // tape: the final zones and their Hessian factor, before the implicitfast solve overwrites L\n"
              "    unsigned z = zone_word(s, lane);\n"
              "    if (lane < (NEFC + 31) / 32) __stcs(rec + OFF_ZONE + lane, __uint_as_float(z));\n"
              "    tape_put(rec + OFF_LH, s.L, NTRI, OFF_LQ - OFF_LH, lane);\n"
              "  }\n")
NITER = "  if (niter_out && lane == 0) *niter_out = it;\n"
OFORCE_EVAL = ("    for (int r = lane; r < s.nefc; r += 32) {\n"
               "      float ds, dd, cst;\n"
               "      row_eval(s, r, s.efc_jar[r], &ds, &dd, &cst);\n"
               "      s.efc_jv[r] = -ds;\n"
               "    }\n"
               "    __syncwarp();\n"
               "    const int nc = min(s.ncon, MAXCON);\n")
LQ_PUT = "    tape_put(rec + OFF_LQ, s.L, NTRI, REC_WORDS - OFF_LQ, lane);\n"
POST_ANCHOR = "template <class S>\n__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {\n"
HAND_ANCHOR = "  SimNfull big;  // k_post's state of a world whose contacts or rows exceed SimN's capacity\n"


def apply_forward(src, m, max_contacts=None, pairs=None):
    """The engine text (adjoint.cuda_source's) with the forward pass; asserts every anchor."""
    src = _patch.sub(src, "#define REC_WORDS", defines(m, max_contacts) + mask_text(m, pairs) + "#define REC_WORDS")
    src = _patch.sub(src, HAND_ANCHOR, HAND_ANCHOR + HAND)
    if src.count(PRE_ANCHOR) == 0 and src.count(PRE_ANCHOR_W1) == 1:
        src = _patch.sub(src, PRE_ANCHOR_W1, PRE_ADD[:-len("}\n")] + "  }  // warp 1 (or the only warp)\n")
    else:
        src = _patch.sub(src, PRE_ANCHOR, PRE_ADD)
    src = _patch.sub(src, ZONE_BLOCK, "")
    src = _patch.sub(src, NITER, NITER + ZONE_BLOCK + "  noslip_pass(s, lane, rec);  // (forest_engine.noslip)\n")
    src = _patch.sub(src, OFORCE_EVAL, "    const int nc = min(s.ncon, MAXCON);  // (noslip_pass left the rows' forces)\n")
    src = _patch.sub(src, LQ_PUT, "    tape_put(rec + OFF_LQ, s.L, NTRI, OFF_NSQN - OFF_LQ, lane);\n")
    src = _patch.sub(src, POST_ANCHOR, FWD_DECL + POST_ANCHOR)
    i = src.index("struct SimP {")
    j = src.index("\n};\n", i) + 4
    src = src[:j] + _fwd_text(m) + src[j:]
    return src


ELL_ADJ_DEVICE = r"""
// ---------------------------------------------------------------- noslip adjoint, elliptic cone (forest_engine.noslip)
// a contact's status for the adjoint: the tape's (0 interior, 1 on the ellipse, 2 zero, 3 untouched); on the ellipse
// with no positive multiplier: as interior
__device__ __forceinline__ int ns_ell_status(unsigned st, float la) {
  const int s0 = (int)(st & 3u);
  return s0 == 1 && !(la > 0.f) ? 0 : s0;
}

// the contact's Hessian block C (g1_engine.elliptic ell_coef's order) at the Newton rows' jar (ELL_NT rows of D0 the
// normal row's D, friction f, torsional f3)
__device__ __forceinline__ void ns_ell_C(const float* jar, int nr, int dim, float D0, float f, float f3, float* C) {
  for (int q = 0; q < 10; q++) C[q] = 0.f;
  if (nr <= 0) return;
  if (dim < 3) { C[0] = jar[0] < 0.f ? D0 : 0.f; return; }
  const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D0 / s2;
  const float mu = f * ELL_ISQ, N = jar[0] * mu;
  const float u1 = nr > 1 ? jar[1] * f : 0.f, u2 = nr > 2 ? jar[2] * f : 0.f, u3 = nr > 3 ? jar[3] * f3 : 0.f;
  const float TT = u1 * u1 + u2 * u2 + u3 * u3, T = TT <= 0.f ? 0.f : sqrtf(TT);
  if (N >= mu * T || (T <= 0.f && N >= 0.f)) return;  // top zone
  if (mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) {  // bottom zone: the rows' D
    C[0] = D0; C[2] = nr > 1 ? Dt : 0.f; C[4] = nr > 2 ? Dt : 0.f;
    if (nr > 3) C[7] = D0 / RMUL(s2, RMUL(f, f) / RMUL(f3, f3));
    return;
  }
  const float mu2 = mu * mu, dm = D0 / (mu2 * (1.f + mu2));
  if (dm == 0.f) return;
  const float t = fmaxf(T, 1e-15f), it = 1.f / t, w1 = u1 * it, w2 = u2 * it, w3 = u3 * it;
""" + _cone_hessian_c(n_expr="N", guard_ell_nt=False) + r"""}

// M~ = M + sum over the contacts on their ellipse of J_c' P_c J_c, factored into s.L (s.L holds chol(M) on entry, and
// keeps it when no contact is on its ellipse)
__device__ __noinline__ void ns_ell_metric(Adj& s, const float* rec, int lane) {
  const int ncon = s.hdr & 255, nlim = ((unsigned)s.hdr >> 18) & 63;
  bool any = false;
  for (int c = 0; c < ncon; c++) {
    const int dim = PDIM(s.con[c] & 0xFFFFu);
    if (dim < 3) continue;
    const unsigned st = __float_as_uint(__ldcs(rec + OFF_NSST + c));
    if (ns_ell_status(st, __ldcs(rec + OFF_NSCON + NS_CON_WORDS * c + 13)) == 1) { any = true; break; }
  }
  if (!any) return;
  for (int i = lane; i < NV; i += 32)
    for (int j = 0; j <= i; j++) {
      float acc = 0.f;
      for (int k = 0; k <= j; k++) acc += s.L[TRI(i, k)] * s.L[TRI(j, k)];
      s.ns_Mt[TRI(i, j)] = acc;
    }
  __syncwarp();
  int r0 = NFLOSS + nlim + NS_NEQR;
  for (int c = 0; c < ncon; c++) {
    const unsigned e = s.con[c];
    const int pair = e & 0xFFFFu, dim = PDIM(pair);
    const int nr = max(0, min(dim >= 3 ? (dim == 4 ? 4 : 3) : 1, NEFC - r0)), rc = r0;
    r0 += dim >= 3 ? (dim == 4 ? 4 : 3) : 1;
    if (dim < 3 || nr < 2) continue;
    const float* cw = rec + OFF_NSCON + NS_CON_WORDS * c;
    const unsigned st = __float_as_uint(__ldcs(rec + OFF_NSST + c));
    const float la = __ldcs(cw + 13);
    if (ns_ell_status(st, la) != 1) continue;
    const int nb = nr - 1;
    float p[3], fr[9], x[3] = {0.f, 0.f, 0.f}, mt[3];
    for (int t = 0; t < 3; t++) p[t] = __ldcs(cw + t);
    for (int t = 0; t < 9; t++) fr[t] = __ldcs(cw + 3 + t);
    const float mu = PFOOT(pair) ? s.fric : PMU(pair);
    mt[0] = mt[1] = mu;
#if HAS_CONDIM4
    mt[2] = dim == 4 ? PMUS(pair) : 0.f;
#else
    mt[2] = 0.f;
#endif
    const float fN = __ldcs(rec + OFF_NSF + rc);
    for (int t = 0; t < nb; t++) x[t] = __ldcs(rec + OFF_NSF + rc + 1 + t);
    float P[3][3];
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
        P[a][b] = a < nb && b < nb ? ((a == b ? mt[a] * mt[a] : 0.f) - x[a] * x[b] / (fN * fN)) / la : 0.f;
    for (int i = lane; i < NV; i += 32) {  // J_c's columns (the friction rows) into ns_B[0 .. 2]
      float col[3], ang[3];
      ns_dof_col(s, pair, p, i, col, ang);
      s.ns_B[0][i] = dot3(fr + 3, col); s.ns_B[1][i] = dot3(fr + 6, col); s.ns_B[2][i] = nb > 2 ? dot3(fr, ang) : 0.f;
    }
    __syncwarp();
    for (int i = lane; i < NV; i += 32) {
      float u[3];
      for (int a = 0; a < 3; a++) u[a] = P[a][0] * s.ns_B[0][i] + P[a][1] * s.ns_B[1][i] + P[a][2] * s.ns_B[2][i];
      if (u[0] == 0.f && u[1] == 0.f && u[2] == 0.f) continue;
      for (int j = 0; j <= i; j++) s.ns_Mt[TRI(i, j)] += u[0] * s.ns_B[0][j] + u[1] * s.ns_B[1][j] + u[2] * s.ns_B[2][j];
    }
    __syncwarp();
  }
#if NV > 64
  chol_solve_dense(s.ns_Mt, s.L, s.ns_g, lane);
#else
  chol_solve_compact(s.ns_Mt, s.L, s.ns_g, lane);
#endif
  __syncwarp();
}

"""

ELL_PSI_DEVICE = _cu.section("noslip.cuh", "ell_psi")

ELL_PSI_OLD4 = ("  contact_psi_vjp_ell4(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,"
                " Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n")
ELL_PSI_NEW4 = ("  if (s.ns_pass)  // (forest_engine.noslip, elliptic: the two passes' contact terms)\n"
                "    contact_psi_ns_ell(Vv, Va, Vl, fr, mu, dim, b, s.ns_fns[c], s.ns_kap[c], Wv, Wa, Wl, cot, cot + 4, Ov, Oa,"
                " Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n"
                "  else\n"
                "    contact_psi_phi_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, s.ns_phi[c], Wv, Wa, Wl,"
                " cot, cot + 4, Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n")
ELL_PSI_OLD3 = "  contact_psi_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
ELL_PSI_NEW3 = ("  if (s.ns_pass)  // (forest_engine.noslip, elliptic: the two passes' contact terms)\n"
                "    contact_psi_ns_ell(Vv, Va, Vl, fr, mu, dim, b, s.ns_fns[c], s.ns_kap[c], Wv, Wa, Wl, cot, cot + 4);\n"
                "  else\n"
                "    contact_psi_phi_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, s.ns_phi[c], Wv, Wa, Wl,"
                " cot, cot + 4);\n")

# the elliptic psi / kappa / g block of adj_noslip's second contact loop (replaces the pyramidal one)
ELL_PHI_BLOCK = _cu.section("noslip.cuh", "ell_phi")

FLOSS_DIRS = r"""    for (int i = 0, rf = 0; i < NV && NFLOSS > 0; i++) {  // (frictionloss rows: free ones are directions e_i)
      if (!(c_floss[i] > 0.f)) continue;
      const float fv = __ldcs(rec + OFF_NSF + rf);
      rf++;
      if (b0 == 0 && lane == 0) { s.ns_colf[i] = -1; s.ns_kf[i] = 0.f; }
      if (!(fabsf(fv) < c_floss[i])) continue;
      if (nS >= b0 && nS < b0 + 32) {
        if (lane == 0) s.ns_dk[nS - b0] = 0x10000 | i;
        for (int q = lane; q < NV; q += 32) s.ns_B[nS - b0][q] = q == i ? 1.f : 0.f;
      }
      nS++;
    }
"""


def _adj_text(m):
    """ADJ_DEVICE for model m (the pyramidal text as is without frictionloss rows, equality rows or the elliptic
    cone)."""
    t = ADJ_DEVICE
    def sub(a, b, n=1):
        nonlocal t
        assert t.count(a) == n, f"noslip adjoint edit: found {t.count(a)} times: {a[:80]!r}"
        t = t.replace(a, b)
    ell, fl = elliptic(m), bool((m.dof_frictionloss > 0).any())
    if m.nbody > 32:
        sub("  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2];\n  const int bi = c_dofbody[i];\n",
            "  const unsigned long long m1 = c_ancmask[b1], m2 = c_ancmask[b2];  // (nb64)\n  const int bi = c_dofbody[i];\n")
    if fl or m.neq:
        sub("    int nS = 0, r0 = nlim;\n", "    int nS = 0, r0 = NFLOSS + nlim + NS_NEQR;\n")
        sub("  int r0 = nlim;\n", "  int r0 = NFLOSS + nlim + NS_NEQR;\n")
    if fl:
        sub("    __syncwarp();\n    for (int c = 0; c < ncon; c++) {\n      const unsigned e = s.con[c];\n",
            "    __syncwarp();\n" + FLOSS_DIRS + "    for (int c = 0; c < ncon; c++) {\n      const unsigned e = s.con[c];\n")
        sub("        s.ns_col[s.ns_dk[k] & 255][s.ns_dk[k] >> 8] = rank;\n",
            "        if (s.ns_dk[k] & 0x10000) s.ns_colf[s.ns_dk[k] & 0xFFFF] = rank;  // (a frictionloss row)\n"
            "        else s.ns_col[s.ns_dk[k] & 255][s.ns_dk[k] >> 8] = rank;\n")
        sub("  for (int i = lane; i < NV; i += 32) s.ns_g[i] = 0.f;\n  __syncwarp();\n",
            "  for (int i = lane; i < NV; i += 32) {  // (frictionloss: kappa = lam2 of a free row; psi = -lam1_i on the\n"
            "    s.ns_g[i] = 0.f;  // quadratic zone into g)\n"
            "    if (NFLOSS > 0 && c_floss[i] > 0.f) s.ns_kf[i] = s.ns_colf[i] >= 0 ? s.ns_w[s.ns_colf[i]] : 0.f;\n"
            "  }\n  __syncwarp();\n"
            "  for (int i = 0, rf = 0; i < NV && NFLOSS > 0; i++) {\n"
            "    if (!(c_floss[i] > 0.f)) continue;\n"
            "    const int r = rf++;\n"
            "    const unsigned z = (s.zone[r >> 5] >> (r & 31)) & 1u;\n"
            "    const float wq = NS_ROW_W(r, z, z);\n"
            "    if (wq != 0.f && lane == (i & 31)) {\n"
            "      float ri[6];\n"
            "      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);\n"
            "      s.ns_g[i] += wq * ri[4] * -s.ns_l1[i];\n"
            "    }\n"
            "  }\n  __syncwarp();\n")
    if not ell:
        return t
    sub("min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0)", "min(dim >= 3 ? (dim == 4 ? 4 : 3) : 1, NEFC - r0)", 2)
    sub("r0 += dim >= 3 ? (dim == 4 ? 6 : 4) : 1;", "r0 += dim >= 3 ? (dim == 4 ? 4 : 3) : 1;  // (elliptic rows)", 2)
    sub("      const int np = min(dim - 1, nr / 2);\n      unsigned fm = 0u;  // the free pairs\n"
        "      for (int t = 0; t < np; t++)\n        if (((st >> (2 * t)) & 3u) == 0u) fm |= 1u << t;\n",
        "      const int np = min(dim - 1, nr - 1);  // (elliptic: an interior contact's friction rows are free)\n"
        "      const unsigned fm = ns_ell_status(st, __ldcs(rec + OFF_NSCON + NS_CON_WORDS * c + 13)) == 0 ? (1u << np) - 1u : 0u;\n")
    sub("                s.ns_B[k - b0][i] = t == 2 ? 2.f * mus * dot3(fr, ang) : 2.f * mu * dot3(fr + 3 * (1 + t), col);\n",
        "                s.ns_B[k - b0][i] = t == 2 ? dot3(fr, ang) : dot3(fr + 3 * (1 + t), col);  // (elliptic: g = J_t)\n")
    sub("      s.ns_kap[c][lane] = 2.f * mt * s.ns_w[s.ns_col[c][lane]];\n",
        "      (void)mt;\n      s.ns_kap[c][lane] = s.ns_w[s.ns_col[c][lane]];  // (elliptic: g = J_t)\n")
    i = t.index("    float phi[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, psi[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n")
    j = t.index("  // w = M lam1 - g (M = L L'), lam_tot = H^-1 w, lamN = lam_tot - lam1\n")
    t = t[:i] + ELL_PHI_BLOCK + "  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LM + e);  // (chol M again)\n" \
        "  __syncwarp();\n" + t[j:]
    sub("  __syncwarp();\n  ns_fwd_solve(s.L, s.ns_u, lane);\n",
        "  __syncwarp();\n  ns_ell_metric(s, rec, lane);  // (elliptic: M~ for the contacts on their ellipse)\n"
        "  ns_fwd_solve(s.L, s.ns_u, lane);\n")
    k = t.index("// the noslip stage after adj_solves")
    return t[:k] + ELL_ADJ_DEVICE.lstrip("\n") + "\n" + t[k:]


ADJ_STRUCT_ANCHOR = "#if DK_ADJ_CLAMP_KV == 2\n  float u[NU], soft;"
ADJ_STRUCT = ("  // forest_engine.noslip: a*, a_ns, lam1, lam_tot, scratch, the free directions' QR in L^-1 space, per contact\n"
              "  // the rows' f_ns - f*, psi and kappa (2 mu lam2), and the pass (1: B, 0: A)\n"
              "  float ns_qn[NV], ns_an[NV], ns_l1[NV], ns_lN[NV], ns_u[NV], ns_w[NV], ns_g[NV], ns_zero[NV], ns_h[NS_QC];\n"
              "  float ns_B[32][NV], ns_Q[NS_QC][NV], ns_R[NS_QC * (NS_QC + 1) / 2];  // a batch of L^-1 g, Q, R\n"
              "  float ns_Hb[32][NS_QC], ns_n0[32];  // the batch's Gram-Schmidt coefficients, squared norms\n  int ns_dk[32];  // Q column -> its direction; direction -> contact | pair << 8\n"
              "  float ns_fns[MAXCON][6], ns_phi[MAXCON][6], ns_kap[MAXCON][3];\n"
              "  int ns_col[MAXCON][3], ns_pass;\n" + ADJ_STRUCT_ANCHOR)

ADJ_DEVICE = _cu.section("noslip.cuh", "adj")

PSI_DEVICE = r"""
// pass A: contact_psi_vjp with the offset psi_e of each row added to u_e . V_lam in the force-value terms
__device__ __forceinline__ void contact_psi_phi(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                float mu, int dim, unsigned zone, float d, float D, float dD, float k,
                                                float b, float imp, float dimp, const float* phi, float* Wv, float* Wa,
                                                float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                , const float* Ov, const float* Oa, const float* Ol, float mus,
                                                float* AWv, float* AWa, float* AWl
#endif
                                                ) {
  float vf[3], af[3], lf[3];
#pragma unroll
  for (int j = 0; j < 3; j++) {
    vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl);
  }
  float g = k * imp * d, gd = k * (imp + dimp * d);
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f}, db = 0.f;
#pragma unroll
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    float sm = (e & 1) ? -mu : mu;
    float uv = vf[0], ua = af[0], ul = lf[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; ul += sm * lf[t]; }
    const float uw = ul + phi[e];
    float x = ua + g + b * uv, Dx = D * x, Dl = D * uw;
    cl[0] += Dx; ca[0] += Dl;
    if (dim >= 3) { cl[t] += sm * Dx; ca[t] += sm * Dl; }
    db += uw * (dD * x + D * gd);
  }
#if HAS_CONDIM4
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
#pragma unroll
    for (int e = 4; e < 6; e++) {
      if (!((zone >> e) & 1u)) continue;
      const float sm = (e & 1) ? -mus : mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl, uw = ul + phi[e];
      const float x = ua + g + b * uv, Dx = D * x, Dl = D * uw;
      cl[0] += Dx; ca[0] += Dl;
      awl += sm * Dx; awa += sm * Dl;
      db += uw * (dD * x + D * gd);
    }
  }
#pragma unroll
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
#pragma unroll
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = db;
}

// pass B: Psi = -sum_e f_e (u_e . V_lam) + sum_t kappa_t T_t . (V_a + b V_v) (f: f_ns - f* of the rows, V_lam of
// lam1, V_a of the noslip acceleration); no distance term
__device__ __forceinline__ void contact_psi_ns(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                               float mu, int dim, float b, const float* fns, const float* kap,
                                               float* Wv, float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                               , const float* Ov, const float* Oa, const float* Ol, float mus,
                                               float* AWv, float* AWa, float* AWl
#endif
                                               ) {
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 4; e++) {
    if (e > 0 && dim < 3) continue;
    const int t = 1 + (e >> 1);
    const float sm = (e & 1) ? -mu : mu, f = fns[e];
    cl[0] -= f;
    if (dim >= 3) cl[t] -= sm * f;
  }
  if (dim >= 3) { ca[1] = kap[0]; ca[2] = kap[1]; }
#if HAS_CONDIM4
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
#pragma unroll
    for (int e = 4; e < 6; e++) {
      const float sm = (e & 1) ? -mus : mus, f = fns[e];
      cl[0] -= f;
      awl -= sm * f;
    }
    awa = kap[2];
  }
#pragma unroll
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
#pragma unroll
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = 0.f;
}
"""

PSI_CALL4 = ("  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4, Ov, Oa, Ol,\n"
             "                  dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n")
PSI_CALL3 = "  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
PSI_NEW4 = ("  if (s.ns_pass)  // (forest_engine.noslip: the two passes' contact terms)\n"
            "    contact_psi_ns(Vv, Va, Vl, fr, mu, dim, b, s.ns_fns[c], s.ns_kap[c], Wv, Wa, Wl, cot, cot + 4, Ov, Oa,\n"
            "                   Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n"
            "  else\n"
            "    contact_psi_phi(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, s.ns_phi[c], Wv, Wa, Wl, cot,\n"
            "                    cot + 4, Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n")
PSI_NEW3 = ("  if (s.ns_pass)  // (forest_engine.noslip: the two passes' contact terms)\n"
            "    contact_psi_ns(Vv, Va, Vl, fr, mu, dim, b, s.ns_fns[c], s.ns_kap[c], Wv, Wa, Wl, cot, cot + 4);\n"
            "  else\n"
            "    contact_psi_phi(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, s.ns_phi[c], Wv, Wa, Wl, cot,\n"
            "                    cot + 4);\n")

FLAGS_ANCHOR = "    s.flags |= (int)__float_as_uint(__ldcs(rec + OFF_FLAGS));\n"
FLAGS_ADD = FLAGS_ANCHOR + ("    if (__float_as_uint(__ldcs(rec + OFF_NSHDR)) & (NS_FLAG_NONCONV | NS_FLAG_OVERFLOW | NS_FLAG_SKIPPED))\n"
                            f"      s.flags |= {ADJ_NOSLIP};  // (noslip.ADJ_NOSLIP)\n")
A0_ANCHOR = "  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));\n"
A0_ADD = A0_ANCHOR + ("  for (int i = lane; i < NV; i += 32) {  // (noslip: a_ns kept, the main pass at the Newton a*; at =\n"
                      "    s.ns_an[i] = s.a[i]; s.ns_qn[i] = __ldcs(rec + OFF_NSQN + i); s.a[i] = s.ns_qn[i];  // a_ns - a_adv)\n"
                      "  }\n")
PASSES_OLD = "  adj_tree_down(s, s.lam, s.ny, lane);  // A3 (channel 2, twists), A4\n"
PASSES_NEW = """  // forest_engine.noslip: lam1, lam_tot = lamN + lam1, psi, kappa, f_ns - f*; pass A: the Newton residual's VJP at a*
  // with lam_tot (contacts: psi offsets) and the integrator's -y at a_ns - a_adv; pass B (after A8): lam1's terms
  adj_noslip(s, rec, lane);
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.ns_lN[i];
  if (lane == 0) s.ns_pass = 0;
  __syncwarp();
  adj_tree_down(s, s.lam, s.ny, lane);  // A3 (channel 2, twists), A4
"""
COMPOSE_OLD = "  adj_compose(s, lane);  // A8\n  APROF(APROF_COMPOSE);\n"
COMPOSE_NEW = COMPOSE_OLD + """  // pass B (forest_engine.noslip): lam1' M(q) (a_ns - a*) as channel 2 (seed lam1, accelerations a_ns - a*), the
  // contacts' -lam1' J' (f_ns - f*) and lam2' G (a_ns + b v) (geometry only); no channel 1, actuator or limit terms
  for (int i = lane; i < NV; i += 32) {
    s.at[i] = s.ns_an[i] - s.ns_qn[i]; s.a[i] = s.ns_an[i]; s.lam[i] = s.ns_l1[i]; s.ny[i] = 0.f; s.ns_zero[i] = 0.f;
  }
  if (lane == 0) s.ns_pass = 1;
  __syncwarp();
  adj_poses(s, lane);
  adj_tree_down(s, s.ns_zero, s.ns_l1, lane);
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
  adj_contacts<false>(s, lane, nullptr);
#endif
  adj_tree_up(s, s.ns_zero, s.ns_l1, lane);
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
  adj_compose(s, lane);
"""
SUBSTEP_ANCHOR = "// one substep's VJP (A0-A8)"

# contact_coop's cy_pool pre pass (cyp_pre, with cylinder pairs and CY_NT >= 2) repeats adj_substep's A0 loads, the
# zone line A0_ANCHOR among them; it replays the substep's geometry only, so noslip's a_ns / a* swap stays in adj_substep
def _a0(src):
    """A0_ANCHOR -> A0_ADD in adj_substep, not in cy_pool's pre pass."""
    from nablaengine.forest_engine import contact_coop
    src, pre = contact_coop.pre_aside(src)
    return contact_coop.pre_back(_patch.sub(src, A0_ANCHOR, A0_ADD), pre)


def apply_adjoint(src, m, surrogate=False):
    ell, fl = elliptic(m), bool((m.dof_frictionloss > 0).any())
    if ell and surrogate:
        raise ValueError("noslip with the elliptic cone: not with the contact-gradient surrogates (not implemented)")
    if fl and surrogate:
        raise ValueError("noslip with frictionloss rows: not with the contact-gradient surrogates (not implemented)")
    if ell or fl or m.neq:
        src = _patch.sub(src, "#define REC_WORDS", f"#define NS_NEQR {'NEQR' if m.neq else '0'}  // (noslip adjoint) the "
                   "equality rows before the contacts\n#define REC_WORDS")
    src = _patch.sub(src, "#define REC_WORDS", "#define NS_QC (NV < NS_CAP ? NV : NS_CAP)  // (noslip adjoint) QR columns\n"
               "#define NS_ROW_W(r, z, zp) ((z) ? 1.f : 0.f)  // a contact row's weight in lam_tot's psi term: its zone\n"
               "#define NS_TOT_SOLVE(L, w, lane) tri_solve_packed(L, w, lane)\n#define NS_ALL_ROWS 0\n"
               "#ifdef DK_ADJ_DEBUG\n#error \"forest_engine.noslip: no -DDK_ADJ_DEBUG build\"\n#endif\n"
               "#define REC_WORDS")
    extra = (("  float ns_Mt[NTRI];  // (elliptic) M~, packed\n" if ell else "")
             + ("  float ns_kf[NV];  int ns_colf[NV];  // (frictionloss rows) kappa, Q column\n" if fl else ""))
    src = _patch.sub(src, ADJ_STRUCT_ANCHOR, ADJ_STRUCT.replace(ADJ_STRUCT_ANCHOR, extra + ADJ_STRUCT_ANCHOR))
    src = _patch.sub(src, "__device__ __forceinline__ float adj_contact_one(", PSI_DEVICE + (ELL_PSI_DEVICE if ell else "")
               + "__device__ __forceinline__ float adj_contact_one(")
    if ell:
        if src.count(ELL_PSI_OLD4):
            src = _patch.sub(src, ELL_PSI_OLD4, ELL_PSI_NEW4)
        src = _patch.sub(src, ELL_PSI_OLD3, ELL_PSI_NEW3)
    elif not surrogate:
        if src.count(PSI_CALL4):
            src = _patch.sub(src, PSI_CALL4, PSI_NEW4)
        src = _patch.sub(src, PSI_CALL3, PSI_NEW3)
    if fl:
        src = _patch.sub(src, "        s.Pv[i] += ri[4] * ri[1] * s.lam[i];\n", "        s.Pv[i] += ri[4] * ri[1] * (s.lam[i] - s.ns_l1[i]);  // (noslip: the row's Newton force"
                   " is replaced; pass A only)\n")
    src = _a0(src)
    src = _patch.sub(src, FLAGS_ANCHOR, FLAGS_ADD)
    src = _patch.sub(src, PASSES_OLD, PASSES_NEW)
    compose = COMPOSE_NEW
    if fl:
        compose = compose.replace("  adj_tree_up(s, s.ns_zero, s.ns_l1, lane);\n",
                                  "  adj_tree_up(s, s.ns_zero, s.ns_l1, lane);\n"
                                  "  for (int i = lane; i < NV; i += 32)  // (a free frictionloss row: lam2 (a_i + b v_i))\n"
                                  "    if (c_floss[i] > 0.f && s.ns_kf[i] != 0.f) {\n"
                                  "      float ri[6];\n"
                                  "      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);\n"
                                  "      s.Pv[i] += s.ns_kf[i] * ri[1];\n"
                                  "    }\n  __syncwarp();\n", 1)
        assert compose != COMPOSE_NEW
    src = _patch.sub(src, COMPOSE_OLD, compose)
    src = _patch.sub(src, SUBSTEP_ANCHOR, _adj_text(m) + SUBSTEP_ANCHOR)
    return src


def apply(src, m, max_contacts=None, pairs=None, surrogate=False):
    """The engine text with the noslip pass, forward and adjoint (adjoint.cuda_source); pairs: resolve_pairs'.
    surrogate: a contact_surrogate build (surrogate_hooks follows surrogate.apply)."""
    src = apply_forward(src, m, max_contacts, pairs)
    return apply_adjoint(src, m, surrogate)


SUR_DOC = """
noslip with the contact-gradient surrogates (init(contact_surrogate=True), backward cone_mu > 0): the main (Newton)
solve's contact rows take the surrogate's central-path relaxation exactly as without noslip (surrogate.py): pass A's
contact partials weight the slope terms by w_e and the force-value terms by the zone bit, and lam_tot = H_mu^-1 (M lam1
- sum_e w_e D_e J_e' psi_e) with the surrogate's relaxed Hessian H_mu (every row of a contact with a quadratic row;
psi_e = phi_e - J_e lam1 on every row, also of the contacts without a quadratic row: as the main solve's linearized
law, the noslip pass sees their forces move). The noslip pass's own discrete state
(the pairs at the cone's bound or free) stays exact. impulse_clip scales pass A's contact partials by the Newton
forces' impulse; pass B is not clipped. cone_mu = 0 and no clip: the exact noslip adjoint's arithmetic.
Not with per-world parameters (not verified).
"""


def surrogate_hooks(src):
    """A noslip build's text after surrogate.apply (SUR_DOC): the two passes' dispatch inside the surrogate's wrapper,
    contact_psi_vjp_sur_phi, the relaxed weights and Hessian of lam_tot."""
    import re
    i = src.index("__device__ __forceinline__ float contact_psi_vjp_sur(")
    j = src.index("\n}\n", i) + 3
    f = src[i:j].replace("contact_psi_vjp_sur(", "contact_psi_vjp_sur_phi(", 1)
    f = f.replace("float* Wl, float* dbar, float* frbar, float smu", "float* Wl, float* dbar, float* frbar, float smu,\n"
                  "                                                     const float* phi", 1)
    assert f.count("const float Dx = D * x, Dl = D * ul;") == 2 and f.count("db += ul * (") == 2
    f = f.replace("const float Dx = D * x, Dl = D * ul;", "const float Dx = D * x, Dl = D * (ul + phi[e]);")
    f = f.replace("db += ul * (", "db += (ul + phi[e]) * (")
    src = src[:j] + "// pass A with the surrogates (forest_engine.noslip.SUR_DOC): psi offsets as contact_psi_phi\n" + f + src[j:]
    for call, new, a4 in ((PSI_CALL4, PSI_NEW4, True), (PSI_CALL3, PSI_NEW3, False)):
        inner = "".join("  " + line + "\n" for line in call.rstrip("\n").split("\n"))
        if not src.count(inner):
            continue
        src = _patch.sub(src, inner, "".join("  " + line + "\n" for line in new.rstrip("\n").split("\n")))
    pat = re.compile(r"    const float fm = contact_psi_vjp_sur\(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot,\n"
                     r"\s+cot \+ 4, s\.sur_mu(?P<a4>[^;]*)\);\n")
    def sub(mt):
        a4 = mt.group("a4")
        ns4 = ", Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl" if a4 else ""
        return ("    float fm = 0.f;  // (noslip: pass B's contact terms unclipped, fm 0)\n"
                "    if (s.ns_pass)\n"
                f"      contact_psi_ns(Vv, Va, Vl, fr, mu, dim, b, s.ns_fns[c], s.ns_kap[c], Wv, Wa, Wl, cot, cot + 4{ns4});\n"
                "    else\n"
                "      fm = contact_psi_vjp_sur_phi(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot,\n"
                f"                                   cot + 4, s.sur_mu, s.ns_phi[c]{a4});\n")
    src, n = pat.subn(sub, src)
    assert n >= 1, "noslip.surrogate_hooks: the surrogate's psi call"
    src = _patch.sub(src, "#define NS_ROW_W(r, z, zp) ((z) ? 1.f : 0.f)  // a contact row's weight in lam_tot's psi term: its zone\n", "#define NS_ROW_W(r, z, zp) (s.sur_mu > 0.f ? sur_weight(__ldcs(rec + OFF_NSJAR + (r)), s.sur_mu) "
               ": ((z) ? 1.f : 0.f))  // (cone_mu: the central-path weight)\n")
    src = _patch.sub(src, "#define NS_ALL_ROWS 0\n", "#define NS_ALL_ROWS (s.sur_mu > 0.f)\n")
    src = _patch.sub(src, "#define NS_TOT_SOLVE(L, w, lane) tri_solve_packed(L, w, lane)\n", "#define NS_TOT_SOLVE(L, w, lane) do { if (s.sur_mu > 0.f) { __syncwarp(); adj_sur_hessian(s, lane); "
               "chol_solve_compact(L, L, w, lane); } else tri_solve_packed(L, w, lane); } while (0)\n")
    return src
