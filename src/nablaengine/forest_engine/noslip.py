"""MuJoCo's noslip post-pass on the forest engine (opt.noslip_iterations > 0, opt.noslip_tolerance): forward and adjoint.

The pass follows MuJoCo 3.17's mj_solNoSlip and its use in mj_fwdConstraint (engine_solver.c, engine_forward.c;
github.com/google-deepmind/mujoco, Apache License 2.0; the algorithm is reimplemented here in float32, no code is
copied). After the Newton solve, with the Newton forces f* of every row:"""

import mujoco
import numpy as np
from nablaengine import _patch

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

FWD_DEVICE = r"""
// ---------------------------------------------------------------- noslip (forest_engine.noslip)
__device__ __forceinline__ int ns_tree(int b) { return b > 0 ? c_root[b] : -1; }
__device__ __forceinline__ int ns_find(int* par, int x) { while (par[x] != x) x = par[x]; return x; }

// L x = b, then L' x = x (in place; packed lower L, shared vector b)
__device__ __noinline__ void ns_llt_solve(const float* L, float* b, int lane) {
  for (int k = 0; k < NV; k++) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = k + 1 + lane; i < NV; i += 32) b[i] -= L[TRI(i, k)] * bk;
    __syncwarp();
  }
  for (int k = NV - 1; k >= 0; k--) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = lane; i < k; i += 32) b[i] -= L[TRI(k, i)] * bk;
    __syncwarp();
  }
}

// direction k's row g (pair t of contact c: g = J_{2t} - J_{2t+1} = 2 mu_t T_t; a frictionloss row: e_dof) dotted with
// the shared vector v
template <class S>
__device__ __forceinline__ float ns_gdot(const S& s, int dir, const float* v) {
  const int r0 = dir & 1023, t = (dir >> 10) & 3, c = dir >> 12;
  if (t == 3) return v[s.efc_a[r0]];
  const float mu = t == 2 ? 0.f : s.con_mu[c];
  float mt = mu;
#if HAS_CONDIM4
  if (t == 2) mt = PMUS(s.con_pair[c]);
#endif
  float acc = 0.f;
  const int nd = s.con_nd[c];
  for (int k = 0; k < nd; k++) acc += s.con_J[c][1 + t][k] * v[s.con_dof[c][k]];
  return 2.f * mt * acc;
}

template <class S>
__device__ void noslip_pass(S& s, int lane, float* rec) {
  if constexpr (!dk_is_ptr<decltype(s.qsm)>::value) {  // the fused forward: no scratch, no pass (flagged)
    if (rec && lane == 0) __stcs(rec + OFF_NSHDR, __uint_as_float(NS_FLAG_SKIPPED));
    return;
  } else {
  // the world's struct Hand from k_post's pointer into it (post_world_on: s.qsm = g.qsm, also for Hand::big)
  Hand& g = *reinterpret_cast<Hand*>(reinterpret_cast<char*>(const_cast<float*>(s.qsm)) - offsetof(Hand, qsm));
  const unsigned FULL = 0xffffffffu, below = (1u << lane) - 1u;
  const int nefc = s.nefc, ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  float* F = g.ns_f;
  // the Newton forces f* (the rows' -s'(jar)), the tape's a*
  for (int r = lane; r < nefc; r += 32) {
    float ds, dd, c;
    row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
    F[r] = -ds;
    g.ns_f0[r] = -ds;
  }
  if (rec) tape_put(rec + OFF_NSQN, s.qacc, NV, OFF_NSHDR - OFF_NSQN, lane);
  __syncwarp();
  // L = chol(M); tmp = qacc of the dual (MuJoCo's AR f + b): M^-1 (qfrc_smooth + J' f*)
  rows_jtf(s, F, s.tmp, lane);
  for (int i = lane; i < NV; i += 32) s.tmp[i] += s.qsm[i];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];
  __syncwarp();
  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);
  if (rec) tape_put(rec + OFF_LM, s.L, NTRI, REC_WORDS - OFF_LM, lane);
  // directions: the frictionloss rows (the first NFLOSS rows), then per contact of condim >= 3 its row pairs
  int nd = NFLOSS;
  for (int k = lane; k < NFLOSS && k < NS_CAP; k += 32) g.ns_dir[k] = k | 3 << 10;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const int np = c < ncon && s.con_dim[c] >= 3 && NS_PAIR(s.con_pair[c]) ? min(s.con_dim[c] - 1, s.con_nrow[c] / 2) : 0;
    int inc = np;
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(FULL, inc, o);
      if (lane >= o) inc += t;
    }
    const int k0 = nd + inc - np;
    if (c < ncon) g.ns_k0[c] = k0;
    for (int t = 0; t < np; t++)
      if (k0 + t < NS_CAP) g.ns_dir[k0 + t] = (s.con_row[c] + 2 * t) | t << 10 | c << 12;
    nd += __shfl_sync(FULL, inc, 31);
  }
  const int ndir = min(nd, NS_CAP);
  unsigned hdr = nd > NS_CAP ? NS_FLAG_OVERFLOW : 0u;
  // islands (lane 0): trees joined by the contacts; a tree with a row is constrained; scale = 1 / trace(M) per island
  if (lane == 0) {
    int* par = g.ns_isl;
    unsigned long long used = 0ull;
    for (int b = 0; b < NB; b++) par[b] = b;
    for (int r = 0; r < nefc; r++) {
      const int kind = s.efc_kind[r], a = s.efc_a[r];
      if (kind <= 1) { used |= 1ull << ns_tree(c_dofbody[a]); continue; }
      const int pr = s.con_pair[a], t1 = ns_tree(c_gbody[PG1(pr)]), t2 = ns_tree(c_gbody[PG2(pr)]);
      if (t1 >= 0) used |= 1ull << t1;
      if (t2 >= 0) used |= 1ull << t2;
      if (t1 >= 0 && t2 >= 0) {
        const int x = ns_find(par, t1), y = ns_find(par, t2);
        if (x != y) par[max(x, y)] = min(x, y);
      }
    }
    for (int b = 0; b < NB; b++) g.ns_scale[b] = 0.f;
    for (int i = 0; i < NV; i++) {
      const int t = ns_tree(c_dofbody[i]);
      if ((used >> t) & 1ull) g.ns_scale[ns_find(par, t)] += s.M[TRI(i, i)];
    }
    for (int b = 0; b < NB; b++) {
      g.ns_scale[b] = 1.f / fmaxf(1e-15f, g.ns_scale[b]);
      par[b] = (used >> b) & 1ull ? ns_find(par, b) : -1;  // (ascending b: a parent is below its child)
    }
  }
  __syncwarp();
  // per direction (lane k & 31, register k >> 5): Z = L^-1 g in global scratch, residual, mid / bound, island
  float rr[NS_NSR], yy[NS_NSR], mm[NS_NSR];
  int isl[NS_NSR], st[NS_NSR];
#pragma unroll
  for (int t = 0; t < NS_NSR; t++) {
    const int k = lane + 32 * t;
    rr[t] = yy[t] = mm[t] = 0.f; isl[t] = -1; st[t] = 0;
    if (k >= ndir) continue;
    const int dir = g.ns_dir[k], r0 = dir & 1023, tt = (dir >> 10) & 3, c = dir >> 12;
    float* z = g.ns_Z[k];
    for (int i = 0; i < NV; i++) z[i] = 0.f;
    if (tt == 3) {
      z[s.efc_a[r0]] = 1.f;
      isl[t] = g.ns_isl[ns_tree(c_dofbody[s.efc_a[r0]])];
      rr[t] = s.tmp[s.efc_a[r0]] - s.efc_aref[r0];
      yy[t] = F[r0]; mm[t] = c_floss[s.efc_a[r0]];
    } else {
      float mt = s.con_mu[c];
#if HAS_CONDIM4
      if (tt == 2) mt = PMUS(s.con_pair[c]);
#endif
      const int ndc = s.con_nd[c];
      for (int q = 0; q < ndc; q++) z[s.con_dof[c][q]] = 2.f * mt * s.con_J[c][1 + tt][q];
      const int pr = s.con_pair[c], t1 = ns_tree(c_gbody[PG1(pr)]);
      isl[t] = g.ns_isl[t1 >= 0 ? t1 : ns_tree(c_gbody[PG2(pr)])];
      rr[t] = ns_gdot(s, dir, s.tmp) - (s.efc_aref[r0] - s.efc_aref[r0 + 1]);
      mm[t] = 0.5f * (F[r0] + F[r0 + 1]); yy[t] = 0.5f * (F[r0] - F[r0 + 1]);
    }
    for (int i = 0; i < NV; i++) {  // forward substitution in place
      float x = z[i];
      for (int j = 0; j < i; j++) x -= s.L[TRI(i, j)] * z[j];
      z[i] = x / s.L[TRI(i, i)];
    }
  }
  __syncwarp();
  for (int q = lane; q < ndir * ndir; q += 32) {  // A = Z' Z (each pair once, both halves: symmetric)
    const int a = q / ndir, b = q - a * ndir;
    if (b < a) continue;
    float acc = 0.f;
    for (int i = 0; i < NV; i++) acc += g.ns_Z[a][i] * g.ns_Z[b][i];
    g.ns_A[a][b] = acc;
    g.ns_A[b][a] = acc;
  }
  __syncwarp();
  // the sweeps; islands (representative body ids < 64) by bits; the improvement of island j on lane j & 31
  unsigned long long live = 0ull;
#pragma unroll
  for (int t = 0; t < NS_NSR; t++) if (isl[t] >= 0) live |= 1ull << isl[t];
  for (int o = 16; o > 0; o >>= 1) live |= __shfl_xor_sync(FULL, live, o);
  // every island with rows takes part (MuJoCo: also the ones without friction directions; they stop after 2 sweeps)
  unsigned long long all = 0ull;
  for (int r = lane; r < nefc; r += 32) {
    const int kind = s.efc_kind[r], a = s.efc_a[r];
    int tr;
    if (kind <= 1) tr = ns_tree(c_dofbody[a]);
    else { const int pr = s.con_pair[a]; tr = ns_tree(c_gbody[PG1(pr)]); if (tr < 0) tr = ns_tree(c_gbody[PG2(pr)]); }
    all |= 1ull << g.ns_isl[tr];
  }
  for (int o = 16; o > 0; o >>= 1) all |= __shfl_xor_sync(FULL, all, o);
  unsigned long long done = 0ull;
  int niter = 0;
  for (int it = 0; it < NS_ITER; it++) {
    if ((all & ~done) == 0ull) break;
    float imp[2] = {0.f, 0.f};
    if (it == 0)  // 0.5 sum f^2 R over the island's rows
      for (int r0 = 0; r0 < nefc; r0 += 32) {
        const int r = r0 + lane;
        float term = 0.f;
        int j = -1;
        if (r < nefc) {
          const int kind = s.efc_kind[r], a = s.efc_a[r];
          int tr;
          if (kind <= 1) tr = ns_tree(c_dofbody[a]);
          else { const int pr = s.con_pair[a]; tr = ns_tree(c_gbody[PG1(pr)]); if (tr < 0) tr = ns_tree(c_gbody[PG2(pr)]); }
          j = g.ns_isl[tr];
          term = 0.5f * F[r] * F[r] / s.efc_D[r];
        }
        for (int q = 0; q < 32; q++) {
          const float tq = __shfl_sync(FULL, term, q);
          const int jq = __shfl_sync(FULL, j, q);
          if (jq >= 0 && (jq & 31) == lane) imp[jq >> 5] += tq;
        }
      }
#pragma unroll 1
    for (int k = 0; k < ndir; k++) {
      const int ow = k & 31, tk = k >> 5;
      float r = rr[0], y = yy[0], m = mm[0];
      int ik = isl[0];
#pragma unroll
      for (int t = 1; t < NS_NSR; t++)
        if (tk == t) { r = rr[t]; y = yy[t]; m = mm[t]; ik = isl[t]; }
      r = __shfl_sync(FULL, r, ow); y = __shfl_sync(FULL, y, ow); m = __shfl_sync(FULL, m, ow);
      ik = __shfl_sync(FULL, ik, ow);
      if ((done >> ik) & 1ull) continue;
      const float akk = g.ns_A[k][k];
      const bool fl = k < NFLOSS;
      float yn, chg;
      int bnd = 0;
      if (fl) {
        const float ainv = 1.f / fmaxf(1e-15f, akk);
        yn = y - r * ainv;
        if (yn < -m) yn = -m; else if (yn > m) yn = m;
        const float d = yn - y;
        chg = 0.5f * d * d / ainv + d * r;
      } else {
        if (akk < 1e-15f) yn = 0.f;
        else {
          yn = y - r / akk;
          if (yn < -m) { yn = -m; bnd = 2; } else if (yn > m) { yn = m; bnd = 1; }
        }
        const float d = yn - y;
        chg = 0.5f * akk * d * d + d * r;
        if (chg > 1e-10f) { yn = y; chg = 0.f; bnd = -1; }  // (the cost went up: restored, status kept)
      }
      if ((ik & 31) == lane) imp[ik >> 5] -= chg;
      const float d = yn - y;
      if (d != 0.f) {
        const float* Ak = g.ns_A[k];
#pragma unroll
        for (int t = 0; t < NS_NSR; t++) {
          const int kp = lane + 32 * t;
          if (kp < ndir) rr[t] += Ak[kp] * d;
        }
      }
      if (lane == ow)
#pragma unroll
        for (int t = 0; t < NS_NSR; t++)
          if (tk == t) { yy[t] = yn; if (bnd >= 0) st[t] = bnd; }
    }
    niter = it + 1;
    // per island: stop when the scaled improvement is below the tolerance
    unsigned long long stop = 0ull;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int j = lane + 32 * h;
      if (j < NB && ((all & ~done) >> j) & 1ull && imp[h] * g.ns_scale[j] < NS_TOL) stop |= 1ull << j;
    }
    for (int o = 16; o > 0; o >>= 1) stop |= __shfl_xor_sync(FULL, stop, o);
    done |= stop;
  }
  if ((all & ~done) != 0ull) hdr |= NS_FLAG_NONCONV;
  // the final forces and statuses
#pragma unroll
  for (int t = 0; t < NS_NSR; t++) {
    const int k = lane + 32 * t;
    if (k >= ndir) continue;
    const int dir = g.ns_dir[k], r0 = dir & 1023;
    if (((dir >> 10) & 3) == 3) F[r0] = yy[t];
    else { F[r0] = mm[t] + yy[t]; F[r0 + 1] = mm[t] - yy[t]; }
    g.ns_dst[k] = st[t];
  }
  __syncwarp();
  if (rec) {
    for (int c = lane; c < MAXCON; c += 32) {
      unsigned w = 0u;
      if (c < ncon && s.con_dim[c] >= 3) {
        const int np = min(s.con_dim[c] - 1, s.con_nrow[c] / 2), k0 = g.ns_k0[c];
        const bool sel = NS_PAIR(s.con_pair[c]);  // (a pair outside noslip_pairs: its rows keep the Newton forces)
        for (int t = 0; t < np; t++) w |= (unsigned)(sel && k0 + t < ndir ? g.ns_dst[k0 + t] : 3) << (2 * t);
      }
      __stcs(rec + OFF_NSST + c, __uint_as_float(w));
    }
    tape_put(rec + OFF_NSF, F, nefc, OFF_NSDF - OFF_NSF, lane);
    tape_put(rec + OFF_NSJAR, s.efc_jar, nefc, OFF_LM - OFF_NSJAR, lane);  // (the Newton x = J a* - aref of the rows)
    for (int r = lane; r < OFF_NSJAR - OFF_NSDF; r += 32) __stcs(rec + OFF_NSDF + r, r < nefc ? F[r] - g.ns_f0[r] : 0.f);
    if (lane == 0) __stcs(rec + OFF_NSHDR, __uint_as_float(hdr | (unsigned)min(niter, 255)));
  }
  // qacc = M^-1 (qfrc_smooth + J' f), M qacc, and the rows' forces for the contact forces
  rows_jtf(s, F, s.tmp, lane);
  for (int i = lane; i < NV; i += 32) s.tmp[i] += s.qsm[i];
  __syncwarp();
  ns_llt_solve(s.L, s.tmp, lane);
  for (int i = lane; i < NV; i += 32) s.qacc[i] = s.tmp[i];
  __syncwarp();
  matvec(s.M, s.qacc, s.Ma, lane);
  for (int r = lane; r < nefc; r += 32) s.efc_jv[r] = F[r];
  __syncwarp();
  }
}
"""

ELL_FWD_DEVICE = r"""
// ---------------------------------------------------------------- noslip, elliptic cone (forest_engine.noslip)
// lane k & 31's register k >> 5 of a per-direction array, on every lane
__device__ __forceinline__ float ns_pick(const float (&a)[NS_NSR], int k) {
  float v = a[0];
#pragma unroll
  for (int t = 1; t < NS_NSR; t++) if ((k >> 5) == t) v = a[t];
  return __shfl_sync(0xffffffffu, v, k & 31);
}

// MuJoCo's QCQP (mju_QCQP2 / 3 and their 1-d analogue): min 0.5 x' A x + x' b over sum (x_j / mu_j)^2 <= r^2 by
// Newton on the multiplier la of the scaled problem (v = x / mu: (A~ + la) v = -b~); returns 0: inside (la 0),
// 1: on the constraint (la > 0), 2: A~ + la not positive definite (x = 0)
__device__ __forceinline__ int ns_qcqp(int n, const float (&A)[3][3], const float* b, const float* mu, float r,
                                       float* x, float* la_out) {
  float a11 = A[0][0] * mu[0] * mu[0], b1 = b[0] * mu[0];
  float a22 = n > 1 ? A[1][1] * mu[1] * mu[1] : 0.f, a12 = n > 1 ? A[0][1] * mu[0] * mu[1] : 0.f, b2 = n > 1 ? b[1] * mu[1] : 0.f;
  float a33 = n > 2 ? A[2][2] * mu[2] * mu[2] : 0.f, a13 = n > 2 ? A[0][2] * mu[0] * mu[2] : 0.f;
  float a23 = n > 2 ? A[1][2] * mu[1] * mu[2] : 0.f, b3 = n > 2 ? b[2] * mu[2] : 0.f;
  float la = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
  for (int it = 0; it < 20; it++) {
    float p11, p22, p33 = 0.f, p12 = 0.f, p13 = 0.f, p23 = 0.f, det;
    if (n == 1) {
      det = a11 + la;
      if (det < 1e-10f) { x[0] = 0.f; *la_out = 0.f; return 2; }
      p11 = 1.f / det; p22 = 0.f;
    } else if (n == 2) {
      det = (a11 + la) * (a22 + la) - a12 * a12;
      if (det < 1e-10f) { x[0] = x[1] = 0.f; *la_out = 0.f; return 2; }
      const float di = 1.f / det;
      p11 = (a22 + la) * di; p22 = (a11 + la) * di; p12 = -a12 * di;
    } else {
      p11 = (a22 + la) * (a33 + la) - a23 * a23;
      p22 = (a11 + la) * (a33 + la) - a13 * a13;
      p33 = (a11 + la) * (a22 + la) - a12 * a12;
      p12 = a13 * a23 - a12 * (a33 + la);
      p13 = a12 * a23 - a13 * (a22 + la);
      p23 = a12 * a13 - a23 * (a11 + la);
      det = (a11 + la) * p11 + a12 * p12 + a13 * p13;
      if (det < 1e-10f) { x[0] = x[1] = x[2] = 0.f; *la_out = 0.f; return 2; }
      const float di = 1.f / det;
      p11 *= di; p22 *= di; p33 *= di; p12 *= di; p13 *= di; p23 *= di;
    }
    v1 = -p11 * b1 - p12 * b2 - p13 * b3;
    v2 = -p12 * b1 - p22 * b2 - p23 * b3;
    v3 = -p13 * b1 - p23 * b2 - p33 * b3;
    const float val = v1 * v1 + v2 * v2 + v3 * v3 - r * r;
    if (val < 1e-10f) break;
    const float deriv = -2.f * (p11 * v1 * v1 + p22 * v2 * v2 + p33 * v3 * v3)
                        - 4.f * (p12 * v1 * v2 + p13 * v1 * v3 + p23 * v2 * v3);
    const float delta = -val / deriv;
    if (delta < 1e-10f) break;
    la += delta;
  }
  x[0] = v1 * mu[0];
  if (n > 1) x[1] = v2 * mu[1];
  if (n > 2) x[2] = v3 * mu[2];
  *la_out = la;
  return la != 0.f ? 1 : 0;
}

// one elliptic contact in a sweep: its nb friction directions k .. k + nb - 1 (MuJoCo's solNoSlip elliptic branch:
// the block of A without R, diagonal at least 1e-10, b = res - A f_old, the normal force fN fixed; fN < 1e-15: zero;
// else the QCQP, onto the ellipse when active; the cost change restores a step that went up). Returns nb.
template <class S, class G>
__device__ __forceinline__ int ns_ell_block(const S& s, G& g, int k, int ndir, float (&rr)[NS_NSR], float (&yy)[NS_NSR],
                                            int (&st)[NS_NSR], float fN, float* imp, int ik, int lane) {
  const int c = g.ns_dir[k] >> 12;
  int nb = 1;
  while (nb < 3 && k + nb < ndir && (g.ns_dir[k + nb] >> 12) == c) nb++;
  float r[3] = {0.f, 0.f, 0.f}, y[3] = {0.f, 0.f, 0.f}, bc[3], x[3] = {0.f, 0.f, 0.f}, mu[3], A[3][3];
  for (int j = 0; j < nb; j++) { r[j] = ns_pick(rr, k + j); y[j] = ns_pick(yy, k + j); }
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) A[i][j] = i < nb && j < nb ? g.ns_A[k + i][k + j] : 0.f;
  for (int i = 0; i < nb; i++) A[i][i] = fmaxf(1e-10f, A[i][i]);
  for (int i = 0; i < 3; i++) {
    bc[i] = r[i];
    for (int j = 0; j < nb; j++) bc[i] -= A[i][j] * y[j];
  }
  mu[0] = mu[1] = s.con_mu[c];
#if HAS_CONDIM4
  mu[2] = PMUS(s.con_pair[c]);
#else
  mu[2] = 0.f;
#endif
  int stc;
  float la = 0.f;
  if (fN < 1e-15f) stc = 2;
  else {
    stc = ns_qcqp(nb, A, bc, mu, fN, x, &la);
    if (stc == 1) {  // onto the ellipse (projectEllipsoid, not feasible)
      float q = 0.f;
      for (int j = 0; j < nb; j++) q += x[j] * x[j] / (mu[j] * mu[j]);
      const float scl = sqrtf(fN * fN / fmaxf(1e-15f, q));
      for (int j = 0; j < nb; j++) x[j] *= scl;
    }
  }
  float d[3] = {0.f, 0.f, 0.f}, chg = 0.f;
  for (int j = 0; j < nb; j++) d[j] = x[j] - y[j];
  for (int i = 0; i < nb; i++) {
    float ad = 0.f;
    for (int j = 0; j < nb; j++) ad += A[i][j] * d[j];
    chg += 0.5f * d[i] * ad + d[i] * r[i];
  }
  if (chg > 1e-10f) {  // (the cost went up: restored, status kept)
    for (int j = 0; j < nb; j++) { x[j] = y[j]; d[j] = 0.f; }
    chg = 0.f; stc = -1;
  }
  if ((ik & 31) == lane) imp[ik >> 5] -= chg;
  for (int j = 0; j < nb; j++) {
    if (d[j] == 0.f) continue;
    const float* Ak = g.ns_A[k + j];
#pragma unroll
    for (int t = 0; t < NS_NSR; t++) {
      const int kp = lane + 32 * t;
      if (kp < ndir) rr[t] += Ak[kp] * d[j];
    }
  }
  for (int j = 0; j < nb; j++)
    if (lane == ((k + j) & 31))
#pragma unroll
      for (int t = 0; t < NS_NSR; t++)
        if (((k + j) >> 5) == t) { yy[t] = x[j]; if (stc >= 0) st[t] = stc; }
  return nb;
}
"""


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



ADJ_DOC = """
The adjoint of a noslip substep (implicit function theorem at the converged point, the active set frozen: the Newton
rows' zones as the engine's adjoint, and the pyramid pairs' statuses of the noslip pass: free, at +m, at -m).

Unknowns: the Newton acceleration a* (Newton's stationarity r_N(a*) = M a* - tau - J' f*(a*) = 0, f* = -D x on the
quadratic zones) and the noslip acceleration a with the free pairs' y_S:
  R1 = M a - tau - J' f_ns = 0,   f_ns = f* on the other rows, (m + y, m - y) on the pairs (m = (f*_0 + f*_1) / 2,
       y = y_S free, y = +-m bound),
  R2 = g_k . (a + b v) = 0 for the free pairs (g_k = J_0 - J_1 = 2 mu T_k; aref_0 - aref_1 = -b g_k v).
Given a bar (from the integrator: a enters implicitfast), the KKT adjoint [M G_S'; G_S 0] [lam1; lam2] = [a bar; 0]
gives lam1 = L^-T (I - Q Q') L^-1 a bar and lam2 = R^-1 Q' L^-1 a bar from the CGS2 QR Z = Q R of the free directions
Z = L^-1 G_S' (L = chol(M) from the tape; directions with |z| <= 1e-3 |z0| after the projection are dependent and get
lam2 = 0: the step is consistent for any lam2 of the redundant set). A dependent direction (or the Q capacity) sets the world's info bit
ADJ_NOSLIP_DEPENDENT (counted as jax_ffi DIAG noslip_dependent_worlds): lam2 is then not unique, the pass-B terms
weighted by kappa differ with the choice, and MuJoCo's Gauss-Seidel sweeps settle on a split that depends on their
path, so that world's gradient is not the noslip map's (step 42: free noslip rows > rank J in grasps). The gradient is
returned unchanged; callers drop or mask the flagged worlds. f* enters R1 through the mids and the fixed rows:
f*_bar_e = phi_e = l_n + sigma_t mu_t l_t on the rows of pair t (sigma 0 free, +-1 bound, l = J lam1), J_e lam1 on
every other row (limits, frictionless contacts, untouched pairs). With psi_e = phi_e - J_e lam1 (nonzero on pyramid
rows only), lam_N = H^-1 a*_bar, a*_bar = -sum_zone D_e J_e' phi_e, so lam_N + lam1 = H^-1 (M lam1 - sum_zone D_e J_e'
psi_e) (L_H, L_M from the tape).

The explicit partials, without the cancellation of two large terms (with pairs at the cone's bound lam1 and lamN
can be 100x the gradient and opposite): lam1 (R1 at a_ns) + lamN (r_N at a*) = lam_tot (r_N at a*) + lam1 (R1 at a_ns
minus r_N at a*), the latter's bias, actuator and Jacobian-value terms cancelling exactly:
  pass A  the engine's residual VJP at (a*, lam_tot, -y): RNE and actuator terms, the integrator's M(q) term at
          a_ns - a_adv (channel 2), the limit rows with lam_tot, the contacts' Psi = sum_zone D x_e (u_e . V_lam_tot +
          psi_e) (psi_e = phi_e - J_e lam1: the noslip cotangent beyond lam1's own);
  pass B  lam1' M(q) (a_ns - a*) (channel 2 with seed lam1, no channel 1), the contacts' geometry terms
          Psi = -sum_e (f_ns,e - f*_e) (u_e . V_lam1) + sum_t kappa_t T_t . (V_a + b V_v) (V_a of a_ns; kappa_t = 2 mu_t
          lam2_t); no actuator, damping or limit terms.
The elliptic cone and frictionloss rows: ELL_ADJ_DOC. Equality rows (joint, connect; within one kinematic tree each)
keep their Newton forces: psi 0, pass A's lam_tot. Refused (forest_engine.noslip.problems / adjoint.cuda_source):
condim 6 with the elliptic cone, equalities across trees, tendon constraint rows, per-world parameters, the surrogates
with the elliptic cone or frictionloss rows, terrain.
"""

ELL_ADJ_DOC = """
The elliptic cone (adjoint of the elliptic pass, frozen statuses; W = diag(1 / mu_t^2), x a contact's friction forces,
fN its normal force, fixed at the Newton value): an interior contact's friction rows are free directions g = J_t (the
residual J_t (a + b v) = 0, multiplier lam2, kappa_t = lam2_t); a contact on its ellipse satisfies r + la W x = 0 and
x' W x = fN^2 (la the QCQP multiplier, taped). Eliminating x and la gives the KKT system with the metric
M~ = M + sum J_c' P_c J_c, P_c = (W^-1 - x x' / fN^2) / la (positive semidefinite, rank dim - 2), and per such contact
kappa = P_c J_c lam1 on its residual and (x . J_c lam1) / fN on its normal force; a zero contact (fN = 0) is constant.
The Newton forces' cotangents: the normal row phi = J_n lam1 (+ the term above), the friction rows 0 (the pass replaces
them): psi = phi - J lam1, and H lam_tot = M lam1 - sum J_c' C_c psi_c with C_c the contact's Hessian block at the
Newton point. Frictionloss rows (both cones): free (|f| < its bound) a direction g = e_i (kappa lam2: P_v += b kappa),
bound constant; psi = -lam1_i (pass A's P_v += D b (lam_tot - lam1) on the quadratic zone).
"""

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
  const float mnt = mu * N * it, td = mu2 - mnt, ff = f * f;
  C[0] = dm * mu2; C[1] = -dm * mu2 * f * w1; C[3] = -dm * mu2 * f * w2;
  C[2] = dm * ff * (mnt * w1 * w1 + td); C[4] = dm * ff * (mnt * w2 * w2 + td); C[5] = dm * ff * mnt * w1 * w2;
  if (nr > 3) {
    C[6] = -dm * mu2 * f3 * w3; C[7] = dm * f3 * f3 * (mnt * w3 * w3 + td);
    C[8] = dm * f * f3 * mnt * w1 * w3; C[9] = dm * f * f3 * mnt * w2 * w3;
  }
}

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

ELL_PSI_DEVICE = r"""
// pass A for an elliptic contact (g1_engine.elliptic contact_psi_vjp_ell / _ell4 with the offset phi_k of each frame
// row added to l_k = fr_k . V_lam in the force-value terms)
__device__ __forceinline__ void contact_psi_phi_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                    float fric, int dim, unsigned zone, float d, float D, float dD,
                                                    float k, float b, float imp, float dimp, const float* phi, float* Wv,
                                                    float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                    , const float* Ov, const float* Oa, const float* Ol, float f3,
                                                    float* AWv, float* AWa, float* AWl
#endif
                                                    ) {
  float vf[4] = {0.f, 0.f, 0.f, 0.f}, af[4] = {0.f, 0.f, 0.f, 0.f}, lf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
#if HAS_CONDIM4
  vf[3] = dot3(fr, Ov); af[3] = dot3(fr, Oa); lf[3] = dot3(fr, Ol);
  const bool tor = dim == 4;
#else
  const bool tor = false;
  const float f3 = 0.f;
#endif
  const float lw[4] = {lf[0] + phi[0], lf[1] + phi[1], lf[2] + phi[2], lf[3] + phi[3]};
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2], af[3] + b * vf[3]};
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, db = 0.f;
  if (dim < 3) {
    if (zone & 1u) { cl[0] = D * x[0]; ca[0] = D * lw[0]; db = lw[0] * (dD * x[0] + D * gd); }
  } else if (zone & 1u) {
    const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D / s2, dDt = dD / s2;
    cl[0] = D * x[0]; cl[1] = Dt * x[1]; cl[2] = Dt * x[2];
    ca[0] = D * lw[0]; ca[1] = Dt * lw[1]; ca[2] = Dt * lw[2];
    db = lw[0] * (dD * x[0] + D * gd) + dDt * (lw[1] * x[1] + lw[2] * x[2]);
    if (tor) {
      const float sr = RMUL(s2, RMUL(fric, fric) / RMUL(f3, f3)), Dr = D / sr, dDr = dD / sr;
      cl[3] = Dr * x[3]; ca[3] = Dr * lw[3];
      db += dDr * lw[3] * x[3];
    }
  } else if (zone & 2u) {
    const float mu = fric * ELL_ISQ, mu2 = mu * mu, dm = D / (mu2 * (1.f + mu2));
    const float N = x[0] * mu, u1 = x[1] * fric, u2 = x[2] * fric, u3 = tor ? x[3] * f3 : 0.f;
    const float T = sqrtf(u1 * u1 + u2 * u2 + u3 * u3);
    if (T > 0.f && dm != 0.f) {
      const float r = N - mu * T, sv = dm * r * mu, w1 = u1 / T, w2 = u2 / T, w3 = u3 / T;
      cl[0] = sv; cl[1] = -sv * fric * w1; cl[2] = -sv * fric * w2; cl[3] = tor ? -sv * f3 * w3 : 0.f;
      const float tt = fmaxf(T, 1e-15f), v1 = u1 / tt, v2 = u2 / tt, v3 = u3 / tt, mnt = mu * N / tt, td = mu2 - mnt;
      const float ff = fric * fric;
      const float C00 = dm * mu2, C01 = -dm * mu2 * fric * v1, C02 = -dm * mu2 * fric * v2, C03 = -dm * mu2 * f3 * v3;
      const float C11 = dm * ff * (mnt * v1 * v1 + td), C22 = dm * ff * (mnt * v2 * v2 + td), C12 = dm * ff * mnt * v1 * v2;
      const float C33 = tor ? dm * f3 * f3 * (mnt * v3 * v3 + td) : 0.f, C13 = dm * fric * f3 * mnt * v1 * v3,
                  C23 = dm * fric * f3 * mnt * v2 * v3;
      ca[0] = C00 * lw[0] + C01 * lw[1] + C02 * lw[2] + C03 * lw[3];
      ca[1] = C01 * lw[0] + C11 * lw[1] + C12 * lw[2] + C13 * lw[3];
      ca[2] = C02 * lw[0] + C12 * lw[1] + C22 * lw[2] + C23 * lw[3];
      ca[3] = C03 * lw[0] + C13 * lw[1] + C23 * lw[2] + C33 * lw[3];
      const float psi = cl[0] * lw[0] + cl[1] * lw[1] + cl[2] * lw[2] + cl[3] * lw[3];
      db = ca[0] * gd + psi * dD / D;
    }
  }
  if (!tor) { cl[3] = 0.f; ca[3] = 0.f; }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
#pragma unroll
  for (int i = 0; i < 3; i++) {
    AWl[i] = cl[3] * fr[i]; AWa[i] = ca[3] * fr[i]; AWv[i] = b * AWa[i];
    frbar[i] += cl[3] * Ol[i] + ca[3] * (Oa[i] + b * Ov[i]);
  }
#endif
  *dbar = db;
}

// pass B for an elliptic contact: Psi = -sum_k (f_ns - f*)_k (fr_k . V_lam) + sum_t kappa_t fr_t . (V_a + b V_v)
// (the frame rows; condim 4's torsional row on the angular motions)
__device__ __forceinline__ void contact_psi_ns_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                   float fric, int dim, float b, const float* fns, const float* kap,
                                                   float* Wv, float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                   , const float* Ov, const float* Oa, const float* Ol, float f3,
                                                   float* AWv, float* AWa, float* AWl
#endif
                                                   ) {
  float cl[3] = {-fns[0], dim >= 3 ? -fns[1] : 0.f, dim >= 3 ? -fns[2] : 0.f};
  float ca[3] = {0.f, dim >= 3 ? kap[0] : 0.f, dim >= 3 ? kap[1] : 0.f};
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
  const float awl = dim == 4 ? -fns[3] : 0.f, awa = dim == 4 ? kap[2] : 0.f;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i];
    frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
  }
#endif
  (void)fric;
  *dbar = 0.f;
}
"""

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
ELL_PHI_BLOCK = r"""    const int sx = dim >= 3 ? ns_ell_status(st, __ldcs(cw + 13)) : 3;
    float psi[4] = {0.f, 0.f, 0.f, 0.f};
    if (dim >= 3 && sx != 3) {
      const int nb = nr - 1;
      const float lt[3] = {l[1], l[2], l[3]};
      for (int t = 0; t < nb; t++) psi[1 + t] = -lt[t];  // (the pass replaced the Newton friction forces)
      if (sx == 1) {  // on the ellipse: (x . J lam1) / fN on the normal force, kappa = P J lam1
        float x[3] = {0.f, 0.f, 0.f}, xl = 0.f;
        const float fN = __ldcs(rec + OFF_NSF + rc), la = __ldcs(cw + 13);
        for (int t = 0; t < nb; t++) { x[t] = __ldcs(rec + OFF_NSF + rc + 1 + t); xl += x[t] * lt[t]; }
        psi[0] = xl / fN;
        if (lane < nb) {
          const float mt = lane == 2 ? mus : mu;
          s.ns_kap[c][lane] = (mt * mt * lt[lane] - x[lane] * xl / (fN * fN)) / la;
        }
      }
    }
    if (lane < 6) s.ns_phi[c][lane] = lane < 4 ? psi[lane] : 0.f;  // (pass A's offsets: psi = phi - J lam1)
    if (zone) {
      float jr[4] = {0.f, 0.f, 0.f, 0.f}, C[10];
      for (int q = 0; q < nr && q < 4; q++) jr[q] = __ldcs(rec + OFF_NSJAR + rc + q);
      ns_ell_C(jr, nr, dim, D, mu, mus, C);
      const float c0 = C[0] * psi[0] + C[1] * psi[1] + C[3] * psi[2] + C[6] * psi[3];
      const float c1 = C[1] * psi[0] + C[2] * psi[1] + C[5] * psi[2] + C[8] * psi[3];
      const float c2 = C[3] * psi[0] + C[5] * psi[1] + C[4] * psi[2] + C[9] * psi[3];
      const float c3 = C[6] * psi[0] + C[8] * psi[1] + C[9] * psi[2] + C[7] * psi[3];
      if (c0 != 0.f || c1 != 0.f || c2 != 0.f || c3 != 0.f)
        for (int i = lane; i < NV; i += 32) {
          float col[3], ang[3];
          ns_dof_col(s, pair, p, i, col, ang);
          s.ns_g[i] += c0 * dot3(fr, col) + c1 * dot3(fr + 3, col) + c2 * dot3(fr + 6, col) + c3 * dot3(fr, ang);
        }
    }
    __syncwarp();
  }
"""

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

ADJ_DEVICE = r"""
// ---------------------------------------------------------------- noslip adjoint (forest_engine.noslip)
// contact rows on dof i: J_u,i = s_i u . col_i, and the angular one s_i u . z_i (0 for translations and slides)
__device__ __forceinline__ void ns_dof_col(const Adj& s, int pair, const float* p, int i, float* col, float* ang) {
  const int b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  const int bi = c_dofbody[i];
  for (int t = 0; t < 3; t++) col[t] = ang[t] = 0.f;
  if (!(((m1 ^ m2) >> bi) & 1u)) return;
  const float sg = (m2 >> bi) & 1u ? 1.f : -1.f;
  const int jt = JT_OF(bi), k = i - c_dadr[bi];
  if (jt == JFREE && k < 3) { col[k] = sg; return; }
  float z[3], r[3];
  if (jt == JFREE) {
    const float ek[3] = {k == 3 ? 1.f : 0.f, k == 4 ? 1.f : 0.f, k == 5 ? 1.f : 0.f};
    qrot(s.Q[bi], ek, z);
  } else qrot(s.Q[bi], c_axis + 3 * bi, z);
  if (jt == JSLIDE) { for (int t = 0; t < 3; t++) col[t] = sg * z[t]; return; }
  for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
  cross(z, r, col);
  for (int t = 0; t < 3; t++) { col[t] *= sg; ang[t] = sg * z[t]; }
}

// b = L^-1 b in place (packed lower L, shared b)
__device__ __noinline__ void ns_fwd_solve(const float* L, float* b, int lane) {
  for (int k = 0; k < NV; k++) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = k + 1 + lane; i < NV; i += 32) b[i] -= L[TRI(i, k)] * bk;
    __syncwarp();
  }
}
__device__ __noinline__ void ns_bwd_solve(const float* L, float* b, int lane) {
  for (int k = NV - 1; k >= 0; k--) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = lane; i < k; i += 32) b[i] -= L[TRI(k, i)] * bk;
    __syncwarp();
  }
}

// the noslip stage after adj_solves (s.abar = a bar of the noslip acceleration): lam1 (s.ns_l1), lamN (s.ns_lN), and
// per contact ns_fns, ns_phi, ns_kap (noslip.ADJ_DOC)
__device__ __noinline__ void adj_noslip(Adj& s, const float* rec, int lane) {
  LANE_BOUND(lane);
  const int ncon = s.hdr & 255, nlim = ((unsigned)s.hdr >> 18) & 63;
  for (int i = lane; i < NV; i += 32) s.ns_u[i] = s.abar[i];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LM + e);
  __syncwarp();
  ns_fwd_solve(s.L, s.ns_u, lane);
  // the free directions (contact by contact, pair by pair) in batches of 32, one lane per direction: their rows g
  // (ns_B), Z = L^-1 g, classical Gram-Schmidt twice against the columns so far (Q in ns_Q, coefficients in ns_Hb),
  // then right-looking modified Gram-Schmidt within the batch. A direction whose residual norm is above 1e-3 of its
  // own norm becomes the next unit column (R in ns_R); dependent directions get lam2 = 0. (Was: one direction at a time
  // on the whole warp, 16 of the backward's 42 ms on the G1.)
  int rank = 0;
  for (int b0 = 0;; b0 += 32) {
    int nS = 0, r0 = nlim;
    for (int i = lane; i < 32 * NV; i += 32) (&s.ns_B[0][0])[i] = 0.f;
    __syncwarp();
    for (int c = 0; c < ncon; c++) {
      const unsigned e = s.con[c];
      const int pair = e & 0xFFFFu, dim = PDIM(pair);
      const int nr = max(0, min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0));
      const int rc = r0;
      r0 += dim >= 3 ? (dim == 4 ? 6 : 4) : 1;
      unsigned zone = 0u;
      if (nr > 0) {
        const int w = rc >> 5;
        unsigned long long zz = s.zone[w];
        if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
        zone = (unsigned)(zz >> (rc & 31)) & ((1u << nr) - 1u);
      }
      if (b0 == 0) {
        if (lane < 6) s.ns_fns[c][lane] = lane < nr ? __ldcs(rec + OFF_NSDF + rc + lane) : 0.f;  // (f_ns - f*)
        if (lane < 3) { s.ns_col[c][lane] = -1; s.ns_kap[c][lane] = 0.f; }
        if (lane < 6) s.ns_phi[c][lane] = 0.f;
      }
      if (!zone || dim < 3) continue;
      const unsigned st = __float_as_uint(__ldcs(rec + OFF_NSST + c));
      const int np = min(dim - 1, nr / 2);
      unsigned fm = 0u;  // the free pairs
      for (int t = 0; t < np; t++)
        if (((st >> (2 * t)) & 3u) == 0u) fm |= 1u << t;
      if (!fm) continue;
      const int n = __popc(fm);
      if (nS + n > b0 && nS < b0 + 32) {  // a direction of this batch
        const float* cw = rec + OFF_NSCON + NS_CON_WORDS * c;
        float p[3], fr[9];
        for (int t = 0; t < 3; t++) p[t] = __ldcs(cw + t);
        for (int t = 0; t < 9; t++) fr[t] = __ldcs(cw + 3 + t);
        const float mu = PFOOT(pair) ? s.fric : PMU(pair);
#if HAS_CONDIM4
        const float mus = dim == 4 ? PMUS(pair) : 0.f;
#else
        const float mus = 0.f;
#endif
        for (int i = lane; i < NV; i += 32) {
          float col[3], ang[3];
          ns_dof_col(s, pair, p, i, col, ang);
          int k = nS;
          for (int t = 0; t < 3; t++)
            if ((fm >> t) & 1u) {
              if (k >= b0 && k < b0 + 32)
                s.ns_B[k - b0][i] = t == 2 ? 2.f * mus * dot3(fr, ang) : 2.f * mu * dot3(fr + 3 * (1 + t), col);
              k++;
            }
        }
        if (lane == 0)
          for (int t = 0, k = nS; t < 3; t++)
            if ((fm >> t) & 1u) { if (k >= b0 && k < b0 + 32) s.ns_dk[k - b0] = c | t << 8; k++; }
      }
      nS += n;
    }
    const int nb = min(32, nS - b0);
    if (nb <= 0) break;
    __syncwarp();
    if (lane < nb) {  // this lane's direction: Z = L^-1 g, |z|^2, CGS2 against the columns so far
      float* z = s.ns_B[lane];
      for (int i = 0; i < NV; i++) {
        float x = z[i];
        for (int j = 0; j < i; j++) x -= s.L[TRI(i, j)] * z[j];
        z[i] = x / s.L[TRI(i, i)];
      }
      float n0 = 0.f;
      for (int i = 0; i < NV; i++) n0 += z[i] * z[i];
      s.ns_n0[lane] = n0;
      for (int j = 0; j < rank; j++) s.ns_Hb[lane][j] = 0.f;
      for (int pass = 0; pass < 2; pass++)
        for (int j = 0; j < rank; j++) {
          const float* q = s.ns_Q[j];
          float h = 0.f;
          for (int i = 0; i < NV; i++) h += q[i] * z[i];
          for (int i = 0; i < NV; i++) z[i] -= h * q[i];
          s.ns_Hb[lane][j] += h;
        }
    }
    __syncwarp();
    for (int k = 0; k < nb; k++) {  // within the batch: right-looking MGS
      const float* z = s.ns_B[k];
      float n1 = 0.f;
      for (int i = lane; i < NV; i += 32) n1 += z[i] * z[i];
      n1 = sqrtf(warp_sum(n1));
      if (!(rank < NS_QC && n1 > 1e-3f * sqrtf(s.ns_n0[k]))) {  // (uniform: warp_sum) a dependent direction, or the
        if (lane == 0) s.flags |= (int)ADJ_NOSLIP_DEPENDENT;  // Q cap: lam2 is not unique there and the gradient is
        continue;  // not the noslip map's (noslip.ADJ_NOSLIP_DEPENDENT; jax_ffi DIAG noslip_dependent_worlds)
      }
      for (int i = lane; i < NV; i += 32) s.ns_Q[rank][i] = z[i] / n1;
      for (int j = lane; j < rank; j += 32) s.ns_R[TRI(rank, j)] = s.ns_Hb[k][j];
      if (lane == 0) {
        s.ns_R[TRI(rank, rank)] = n1;
        s.ns_col[s.ns_dk[k] & 255][s.ns_dk[k] >> 8] = rank;
      }
      __syncwarp();
      const int k2 = k + 1 + lane;
      if (k2 < nb) {  // the later directions of the batch against q
        float* z2 = s.ns_B[k2];
        const float* q = s.ns_Q[rank];
        float h = 0.f;
        for (int i = 0; i < NV; i++) h += q[i] * z2[i];
        for (int i = 0; i < NV; i++) z2[i] -= h * q[i];
        s.ns_Hb[k2][rank] = h;
      }
      rank++;
      __syncwarp();
    }
    if (nb < 32) break;
  }
  // lam2 (on the independent columns) = R^-1 Q' u; w = u - Q Q' u; lam1 = L^-T w
  for (int q = 0; q < 2; q++) {
    const int j = lane + 32 * q;
    if (j < rank) { const float* qj = s.ns_Q[j]; float acc = 0.f; for (int i = 0; i < NV; i++) acc += qj[i] * s.ns_u[i]; s.ns_h[j] = acc; }
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    float acc = s.ns_u[i];
    for (int j = 0; j < rank; j++) acc -= s.ns_h[j] * s.ns_Q[j][i];
    s.ns_l1[i] = acc;
  }
  if (lane == 0)
    for (int j = rank - 1; j >= 0; j--) {
      float x = s.ns_h[j];
      for (int k = j + 1; k < rank; k++) x -= s.ns_R[TRI(k, j)] * s.ns_w[k];
      s.ns_w[j] = x / s.ns_R[TRI(j, j)];
    }
  __syncwarp();
  ns_bwd_solve(s.L, s.ns_l1, lane);
  // kappa, phi, and g = M lam1 - sum_zone D_e J_e' psi_e
  for (int c = 0; c < ncon; c++) {
    const unsigned e = s.con[c];
    const int pair = e & 0xFFFFu, dim = PDIM(pair);
    if (lane < 3 && s.ns_col[c][lane] >= 0) {
      const float mu = PFOOT(pair) ? s.fric : PMU(pair);
#if HAS_CONDIM4
      const float mt = lane == 2 ? PMUS(pair) : mu;
#else
      const float mt = mu;
#endif
      s.ns_kap[c][lane] = 2.f * mt * s.ns_w[s.ns_col[c][lane]];
    }
  }
  for (int i = lane; i < NV; i += 32) s.ns_g[i] = 0.f;
  __syncwarp();
  int r0 = nlim;
  for (int c = 0; c < ncon; c++) {
    const unsigned e = s.con[c];
    const int pair = e & 0xFFFFu, dim = PDIM(pair);
    const int nr = max(0, min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0));
    const int rc = r0;
    r0 += dim >= 3 ? (dim == 4 ? 6 : 4) : 1;
    unsigned zone = 0u;
    if (nr > 0) {
      const int w = rc >> 5;
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
      zone = (unsigned)(zz >> (rc & 31)) & ((1u << nr) - 1u);
    }
    if (!zone && !NS_ALL_ROWS) continue;  // (cone_mu: every contact's rows have a slope weight)
    const unsigned st = dim >= 3 ? __float_as_uint(__ldcs(rec + OFF_NSST + c)) : 0u;
    const float* cw = rec + OFF_NSCON + NS_CON_WORDS * c;
    float p[3], fr[9];
    for (int t = 0; t < 3; t++) p[t] = __ldcs(cw + t);
    for (int t = 0; t < 9; t++) fr[t] = __ldcs(cw + 3 + t);
    const float D = __ldcs(cw + 12), mu = PFOOT(pair) ? s.fric : PMU(pair);
#if HAS_CONDIM4
    const float mus = dim == 4 ? PMUS(pair) : 0.f;
#else
    const float mus = 0.f;
#endif
    float l[4] = {0.f, 0.f, 0.f, 0.f};  // n, t1, t2, r rows times lam1
    for (int i = lane; i < NV; i += 32) {
      float col[3], ang[3];
      ns_dof_col(s, pair, p, i, col, ang);
      const float li = s.ns_l1[i];
      l[0] += dot3(fr, col) * li; l[1] += dot3(fr + 3, col) * li; l[2] += dot3(fr + 6, col) * li;
      l[3] += dot3(fr, ang) * li;
    }
    for (int q = 0; q < 4; q++) l[q] = warp_sum(l[q]);
    float phi[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, psi[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (dim < 3) phi[0] = l[0];
    else
      for (int t = 0; t < nr / 2; t++) {
        const float mt = t == 2 ? mus : mu, lt = t == 2 ? l[3] : l[1 + t];
        const float le0 = l[0] + mt * lt, le1 = l[0] - mt * lt;
        const unsigned sx = (st >> (2 * t)) & 3u;
        const float ph = sx == 0u ? l[0] : sx == 1u ? le0 : le1;
        phi[2 * t] = sx == 3u ? le0 : ph;
        phi[2 * t + 1] = sx == 3u ? le1 : ph;
        psi[2 * t] = phi[2 * t] - le0;
        psi[2 * t + 1] = phi[2 * t + 1] - le1;
      }
    if (lane < 6) s.ns_phi[c][lane] = psi[lane];  // (pass A's offsets: psi = phi - J lam1)
    float cn = 0.f, ct[3] = {0.f, 0.f, 0.f};
    for (int q = 0; q < nr; q++) {
      const float wq = NS_ROW_W(rc + q, (zone >> q) & 1u, (zone >> (q & ~1)) & 3u);  // (a row's slope weight)
      if (wq == 0.f) continue;
      cn += wq * psi[q];
      const int t = q >> 1;
      if (dim >= 3) ct[t] += wq * ((q & 1) ? -1.f : 1.f) * (t == 2 ? mus : mu) * psi[q];
    }
    if (cn != 0.f || ct[0] != 0.f || ct[1] != 0.f || ct[2] != 0.f)
      for (int i = lane; i < NV; i += 32) {
        float col[3], ang[3];
        ns_dof_col(s, pair, p, i, col, ang);
        s.ns_g[i] += D * (cn * dot3(fr, col) + ct[0] * dot3(fr + 3, col) + ct[1] * dot3(fr + 6, col)
                          + ct[2] * dot3(fr, ang));
      }
    __syncwarp();
  }
  // w = M lam1 - g (M = L L'), lam_tot = H^-1 w, lamN = lam_tot - lam1
  for (int i = lane; i < NV; i += 32) {
    float acc = 0.f;
    for (int k = i; k < NV; k++) acc += s.L[TRI(k, i)] * s.ns_l1[k];
    s.ns_u[i] = acc;
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    float acc = 0.f;
    for (int k = 0; k <= i; k++) acc += s.L[TRI(i, k)] * s.ns_u[k];
    s.ns_w[i] = acc - s.ns_g[i];
  }
  __syncwarp();
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);
  __syncwarp();
  NS_TOT_SOLVE(s.L, s.ns_w, lane);  // (lam_tot = H^-1 w; the surrogate's cone_mu: H_mu, surrogate_hooks)
  for (int i = lane; i < NV; i += 32) s.ns_lN[i] = s.ns_w[i];  // lam_tot = lamN + lam1
  __syncwarp();
}
"""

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
PRE_HDR = "__device__ __noinline__ void cyp_pre(Adj& s, const float* rec, int lane, int wk) {"
PRE_MARK = "// (forest_engine.noslip: the cy_pool pre pass goes back here)\n"


def _a0(src):
    """A0_ANCHOR -> A0_ADD in adj_substep, with cy_pool's pre pass (if any) set aside meanwhile."""
    if PRE_HDR not in src:
        return _patch.sub(src, A0_ANCHOR, A0_ADD)
    assert src.count(PRE_HDR) == 1 and PRE_MARK not in src, "cy_pool's pre pass"
    i = src.index(PRE_HDR)
    j = src.index("\n}\n", i) + len("\n}\n")
    pre, src = src[i:j], src[:i] + PRE_MARK + src[j:]
    return _patch.sub(src, A0_ANCHOR, A0_ADD).replace(PRE_MARK, pre)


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
