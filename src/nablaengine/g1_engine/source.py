"""CUDA source of the G1-specific physics engine (block per world), generated from the MuJoCo model."""


import mujoco
import numpy as np
from nablaengine._shared import children_of, max_depth  # noqa: F401 (also this module's API)
from nablaengine import config
from nablaengine.engine_common import linalg as _linalg, rigid_body as _rb
from nablaengine.engine_common.linalg import tri  # noqa: F401 (re-exported API)

CONST_LAYOUT = (
    ("c_parent", "i", "nb", 1), ("c_depth", "i", "nb", 1), ("c_qadr", "i", "nb", 1), ("c_dadr", "i", "nb", 1),
    ("c_nchild", "i", "nb", 1), ("c_child", "i", "nb", 3), ("c_pos", "f", "nb", 3), ("c_quat", "f", "nb", 4),
    ("c_axis", "f", "nb", 3), ("c_ipos", "f", "nb", 3), ("c_iquat", "f", "nb", 4), ("c_mass", "f", "nb", 1),
    ("c_inert", "f", "nb", 3), ("c_grav", "f", "one", 3), ("c_armature", "f", "nv", 1), ("c_nanc", "i", "nb", 1),
    ("c_anc", "i", "nb", 12), ("c_kp", "f", "nv", 1), ("c_kv", "f", "nv", 1), ("c_frclim", "f", "nv", 1),
    ("c_misc", "f", "one", 2),
)


MAX_CHILDREN = 8
MIN_NV = 7


def child_width(m):
    """c_child's entries per body: 3 (the G1's layout), or the model's most children per body."""
    return max(3, max(len(c) for c in children_of(m)[1:]))


from nablaengine.engine_common.helpers import has_damping  # noqa: F401


def const_layout(m):
    """CONST_LAYOUT with c_child's width for model m, and c_damp for joint damping (CONST_LAYOUT itself for the G1)."""
    w = child_width(m)
    lay = tuple((sym, kind, n, w if sym == "c_child" else width) for sym, kind, n, width in CONST_LAYOUT)
    return lay + ((("c_damp", "f", "nv", 1),) if has_damping(m) else ())


COM_BODY = "torso_link"


def constants(m, com_body=None):
    """Model arrays in const_layout(m) order (float32), and the tree's maximum depth; com_body: the name of the body
    that takes the per-world COM offset (default COM_BODY)."""
    nb = m.nbody
    depth, children = [0] * nb, children_of(m)
    for b in range(1, nb):
        depth[b] = depth[m.body_parentid[b]] + 1
    assert nb <= 63 and max(len(c) for c in children[1:]) <= MAX_CHILDREN
    assert m.jnt_type[m.body_jntadr[1]] == mujoco.mjtJoint.mjJNT_FREE and m.body_jntnum[1] == 1
    qadr, dadr, axis = np.zeros(nb), np.zeros(nb), np.zeros((nb, 3))
    for b in range(2, nb):
        j = m.body_jntadr[b]
        assert m.body_jntnum[b] == 1 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not m.jnt_pos[j].any()
        qadr[b], dadr[b], axis[b] = m.jnt_qposadr[j], m.jnt_dofadr[j], m.jnt_axis[j]
    assert m.nv >= MIN_NV, f"nv = {m.nv}: a free root and at least one hinge"
    child = np.zeros((nb, child_width(m)))
    for b in range(1, nb):
        child[b, :len(children[b])] = children[b]
    nchild = np.array([len(children[b]) if b else 0 for b in range(nb)])
    anc, nanc = np.zeros((nb, 12)), np.zeros(nb)
    for b in range(2, nb):
        k, lst = m.body_parentid[b], []
        while k >= 2:
            lst.append(k)
            k = m.body_parentid[k]
        assert len(lst) <= 12
        anc[b, :len(lst)], nanc[b] = lst, len(lst)
    kp, kv, frclim = np.zeros(m.nv), np.zeros(m.nv), np.full(m.nv, 1e30)
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        assert m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT, f"actuator {a}: joint transmissions only"
        assert m.jnt_dofadr[j] == 6 + a, (
            f"actuator {a} drives dof {m.jnt_dofadr[j]}: the kernels read the setpoint of hinge dof i from "
            "ctrl[i - 6], so actuator a must drive dof 6 + a (actuators in joint order)")
        assert m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and m.actuator_gear[a, 0] == 1.0
        assert m.actuator_gainprm[a, 0] == -m.actuator_biasprm[a, 1] and not m.actuator_forcelimited[a]
        dof = m.jnt_dofadr[j]
        kp[dof], kv[dof] = m.actuator_gainprm[a, 0], -m.actuator_biasprm[a, 2]
        if m.jnt_actfrclimited[j]:
            frclim[dof] = m.jnt_actfrcrange[j, 1]
            assert m.jnt_actfrcrange[j, 0] == -m.jnt_actfrcrange[j, 1]
    com_body = com_body or COM_BODY
    torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body)
    assert torso >= 1, f'no body named "{com_body}": the per-world COM offset (com) is applied to that body'
    parts = [m.body_parentid, depth, qadr, dadr, nchild, child, m.body_pos, m.body_quat, axis, m.body_ipos,
             m.body_iquat, m.body_mass, m.body_inertia, m.opt.gravity, m.dof_armature, nanc, anc, kp, kv, frclim,
             [m.opt.timestep, torso]]
    if has_damping(m):
        parts.append(m.dof_damping)
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in parts]).astype(np.float32), max(depth)


def header(m, maxd, wpb):
    return f"""
#include <cuda_runtime.h>
#define NB {m.nbody}
#define NQ {m.nq}
#define NV {m.nv}
#define MAXD {maxd}
#define WPB {wpb}
#define NTRI (NV * (NV + 1) / 2)
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))  // packed lower triangle, j <= i
""" + r"""
#ifndef DKC
#define DKC __device__  // where the model arrays live: global memory (L1-cached), as lanes index them by pair, body or
                       // dof (divergent addresses serialize in __constant__ memory); -DDKC=__constant__ for comparison
#endif
DKC int c_parent[NB], c_depth[NB], c_qadr[NB], c_dadr[NB], c_nchild[NB], c_child[NB * 3], c_nanc[NB],
    c_anc[NB * 12];
DKC float c_pos[NB * 3], c_quat[NB * 4], c_axis[NB * 3], c_ipos[NB * 3], c_iquat[NB * 4], c_mass[NB],
    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];
"""


from nablaengine._cuda_shared import MATH_DEVICE as _MATH_DEVICE

DEVICE = _MATH_DEVICE + r"""
// forward kinematics and velocity / acceleration propagation of body b from its parent's state. Explicit roundings
// (RMUL ...): the forward (substep_pre, with qacc = 0) and the adjoint (adj_poses, at a*) compute the same bits
__device__ __forceinline__ void fwd_body(int b, const float* Qp, const float* Xp, const float* Wp, const float* Vp,
                                         const float* ALp, const float* Ap, const float* qpos, const float* qvel,
                                         const float* qacc, float* Q, float* X, float* W, float* V, float* AL,
                                         float* A) {
  if (b == 1) {  // free root: world position, quaternion, world linear / local angular velocity
    float n = rsqrtf(RFMA(qpos[6], qpos[6], RFMA(qpos[5], qpos[5], RFMA(qpos[3], qpos[3], RMUL(qpos[4], qpos[4])))));
    for (int k = 0; k < 4; k++) Q[k] = RMUL(qpos[3 + k], n);
    for (int k = 0; k < 3; k++) { X[k] = qpos[k]; V[k] = qvel[k]; A[k] = RSUB(qacc[k], c_grav[k]); }
    qrot_rn(Q, qvel + 3, W);
    qrot_rn(Q, qacc + 3, AL);
    return;
  }
  float q0[4], ha[4];
  fwd_hinge_pos(Qp, Xp, c_quat + 4 * b, c_pos + 3 * b, q0, X);
  float ang = qpos[c_qadr[b]], qd = qvel[c_dadr[b]], qdd = qacc[c_dadr[b]];
  fwd_hinge_rot(ang, c_axis + 3 * b, ha);
  fwd_hinge_rest(q0, ha, c_axis + 3 * b, qd, qdd, Xp, Wp, Vp, ALp, Ap, Q, X, W, V, AL, A);
}

""" + _rb.body_force_device(gravcomp=False) + "\n" + _rb.ACCUMULATE_DEVICE + r"""
__device__ __forceinline__ void torques(int b, const float* Q, const float* F, const float* N, float* qfrc) {
  if (b == 1) {
    float l[3];
    qrot_inv(Q, N, l);
    for (int k = 0; k < 3; k++) { qfrc[k] = F[k]; qfrc[3 + k] = l[k]; }
  } else {
    float aw[3];
    qrot(Q, c_axis + 3 * b, aw);
    qfrc[c_dadr[b]] = dot3(aw, N);
  }
}

""" + _rb.BODY_INERTIA_DEVICE + r"""
// motion subspace of dof t of body k about O: w (angular), v (velocity of the point O)
__device__ __forceinline__ void dof_motion(int k, int t, const float* Q, const float* X, const float* O, float* w,
                                           float* v) {
  if (k == 1) {
    float e[3] = {0.f, 0.f, 0.f};
    if (t < 3) { e[t] = 1.f; w[0] = w[1] = w[2] = 0.f; v[0] = e[0]; v[1] = e[1]; v[2] = e[2]; return; }
    e[t - 3] = 1.f;
    qrot(Q, e, w);  // local angular axes about the root origin = O
    v[0] = v[1] = v[2] = 0.f;
    return;
  }
  float r[3] = {O[0] - X[0], O[1] - X[1], O[2] - X[2]};
  qrot(Q, c_axis + 3 * k, w);
  cross(w, r, v);
}

""" + _rb.BODY_IPOS_DEVICE + "\n" + _linalg.CHOL_WARP_REG_COMPACT + "\n" + _linalg.chol_bcast_device(forest=False) + r"""
// which Cholesky the engine uses: CHOL_SOLVE(A, L, b, lane, cb) (cb: scratch for chol_solve_bcast). -DCHOL_BCAST=1
// (the default where NV allows it) selects chol_solve_bcast (V100 20.5 -> 12.4 ms per mjlab control step at 10
// iterations, RTX 3090 11.1 -> 7.5 ms, with NEWTON_REUSE); with -DCHOL_BCAST=0, -DCHOL_COMPACT=1 / =0 forces one of the
// others, by default the compact one on Volta (V100: 26 vs 34 ms) and the unrolled one from Ampere on (RTX 3090: 14.7
// vs 17.9 ms)
#ifndef CHOL_BCAST
#define CHOL_BCAST (NV > 32 && NV <= 35)
#endif
#ifndef CHOL_COMPACT
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define CHOL_COMPACT 1
#else
#define CHOL_COMPACT 0
#endif
#endif
#if CHOL_BCAST
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_bcast(A, L, b, lane, cb)
#elif CHOL_COMPACT
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_compact(A, L, b, lane)
#else
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_reg(A, L, b, lane)
#endif

""" + _linalg.CHOL_SOLVE_WARP



TREE_RTR = r"""// out = R' (R x) (-DDK_ADJ_DEBUG's |M a*| with L_Q = R); tmp: an NV scratch vector; all shared
__device__ void tri_mul_rtr(const float* L, const float* x, float* tmp, float* out, int lane) {
  for (int i = lane; i < NV; i += 32) {  // tmp = R x, row i
    float acc = 0.f;
    for (int j = 0; j <= i; j++) acc += L[TRI(i, j)] * x[j];
    tmp[i] = acc;
  }
  __syncwarp();
  for (int j = lane; j < NV; j += 32) {  // out = R' tmp, column j
    float acc = 0.f;
    for (int i = j; i < NV; i++) acc += L[TRI(i, j)] * tmp[i];
    out[j] = acc;
  }
  __syncwarp();
}

"""


def tree_chol_device(m):
    """The tree-sparse factorization's device code for model m: chol_tree_factor, chol_tree_solve (tree_chol_device_straight)
    and tri_mul_rtr (placed before CHOL_SOLVE's definition: step.tree_chol_hooks)."""
    return tree_chol_device_straight(m, recip=tree_chol_emit() == "recip")


def tree_chol_device_straight(m, recip=False):
    """chol_tree_factor and chol_tree_solve for model m as straight-line code (DK_TREE_CHOL_EMIT=straight, the
    default): lane c holds column c of the factor (and c + 32 for NV > 32) in registers, the pivots run one after the
    other by height, then index, each ancestor lane divides its own entry of the pivot row, the
    pivot row's entries go to the lanes by shuffles, and every index is a compile-time constant (no table reads, no shared-memory traffic inside the factorization). Only the tree
    pattern's entries are computed.
    recip (DK_TREE_CHOL_EMIT=recip): reciprocals in place of the divisions, which are on the critical path (every pivot's
    square root and division one after the other, and in the solve one division per pivot): the factor takes one
    reciprocal square root per pivot (TC_RSQRT, refined by one Newton step) and multiplies, the solve computes the
    reciprocals of the diagonal once, all lanes in parallel, and broadcasts y_k / R_kk as one product. Not bitwise the
    divisions' results (rounding)."""
    nv, par = m.nv, [int(p) for p in m.dof_parentid]
    assert nv <= 64, "tree_chol_device_straight: two rows per lane"
    two = nv > 32
    anc = []
    for i in range(nv):
        a, j = [], par[i]
        while j >= 0:
            a.append(j)
            j = par[j]
        anc.append(a)
    children = [[] for _ in range(nv)]
    for i in range(nv):
        if par[i] >= 0:
            children[par[i]].append(i)
    height = [0] * nv
    for i in reversed(range(nv)):
        height[i] = 1 + max((height[c] for c in children[i]), default=-1)
    order = sorted(range(nv), key=lambda k: (height[k], k))
    depth = [len(a) for a in anc]
    desc = [[j for j in range(nv) if i in anc[j]] for i in range(nv)]

    def mask(rows, slot):
        return sum(1 << (r - 32 * slot) for r in rows if 32 * slot <= r < 32 * slot + 32)

    slots = (0, 1) if two else (0,)
    src = lambda k: k & 31
    o = ["#define TC_FMS(a, b, c) __fmaf_rn(-(a), (b), (c))"]
    if recip:
        o += ["#ifndef TC_RSQRT  // (a Metal prelude defines its own)", "#define TC_RSQRT(x) rsqrtf(x)", "#endif"]
    o += ["// R (packed lower triangle) from A (A may be L: copy 0), straight-line (source.tree_chol_device_straight):",
         "// lane c holds column c (and c + 32) of the factor, a<slot>[r] = entry (r, c); rows above c unused",
         "__device__ __noinline__ void chol_tree_factor(const float* A, float* L, int copy, int lane) {",
         "  __syncwarp();",
         "  (void)copy;",
         "  const unsigned bit = 1u << lane;"]
    for t in slots:
        o.append(f"  float a{t}[NV];")
    for r in range(nv):
        for t in slots:
            mk = mask([r] + anc[r], t)
            o.append(f"  a{t}[{r}] = (0x{mk:08x}u & bit) ? A[{tri(r, 0)} + lane + {32 * t}] : 0.f;" if mk else f"  a{t}[{r}] = 0.f;")
    o.append("  __syncwarp();")
    for k in order:
        a = anc[k]
        o.append(f"  {{  // pivot {k}")
        if recip:
            o.append(f"    const float x = fmaxf(__shfl_sync(0xffffffffu, a{k >> 5}[{k}], {src(k)}), 1e-30f);")
            o.append("    float inv = TC_RSQRT(x);")
            o.append("    inv = inv * (1.5f - 0.5f * x * inv * inv);")
            o.append("    const float d = x * inv;")
        else:
            o.append(f"    const float d = sqrtf(fmaxf(__shfl_sync(0xffffffffu, a{k >> 5}[{k}], {src(k)}), 1e-30f));")
        for t in slots:
            mk = mask(a, t)
            if mk:
                o.append(f"    if (0x{mk:08x}u & bit) a{t}[{k}] = a{t}[{k}] " + ("* inv;" if recip else "/ d;"))
        for i in a:
            o.append(f"    const float c{i} = __shfl_sync(0xffffffffu, a{i >> 5}[{k}], {src(i)});")
        for t in slots:
            mk = mask(a, t)
            if not mk:
                continue
            o.append(f"    if (0x{mk:08x}u & bit) {{")
            for i in reversed(a):
                o.append(f"      a{t}[{i}] = TC_FMS(c{i}, a{t}[{k}], a{t}[{i}]);")
            o.append("    }")
        o.append(f"    if (lane == {src(k)}) a{k >> 5}[{k}] = d;")
        o.append("  }")
    o.append("  __syncwarp();")
    for r in range(nv):
        for t in slots:
            if 32 * t <= r:
                o.append(f"  if (lane + {32 * t} <= {r}) L[{tri(r, 0)} + lane + {32 * t}] = a{t}[{r}];")
    o.append("  __syncwarp();")
    o.append("}")
    o.append("// b := (R' R)^-1 b in place (b: shared NV vector), straight-line")
    o.append("__device__ __noinline__ void chol_tree_solve(const float* L, float* b, int lane) {")
    o.append("  __syncwarp();")
    o.append("  const unsigned bit = 1u << lane;")
    for t in slots:
        o.append(f"  float y{t} = lane + {32 * t} < NV ? b[lane + {32 * t}] : 0.f;")
        if recip:
            o.append(f"  const float iv{t} = lane + {32 * t} < NV ? 1.f / L[TRI(lane + {32 * t}, lane + {32 * t})] : 0.f;")
    yreg = lambda k: f"y{k >> 5}"
    piv = lambda k: (f"__shfl_sync(0xffffffffu, {yreg(k)} * iv{k >> 5}, {src(k)})" if recip
                     else f"__shfl_sync(0xffffffffu, {yreg(k)}, {src(k)}) / L[{tri(k, k)}]")
    for k in order:
        o.append(f"  {{ const float z = {piv(k)};")
        o.append(f"    if (lane == {src(k)}) {yreg(k)} = z;")
        for t in slots:
            mk = mask(anc[k], t)
            if mk:
                o.append(f"    if (0x{mk:08x}u & bit) y{t} = TC_FMS(L[{tri(k, 0)} + lane + {32 * t}], z, y{t});")
        o.append("  }")
    for dd in range(max(depth) + 1):
        for i in [i for i in range(nv) if depth[i] == dd]:
            o.append(f"  {{ const float x = {piv(i)};")
            o.append(f"    if (lane == {src(i)}) {yreg(i)} = x;")
            for t in slots:
                mk = mask(desc[i], t)
                if mk:
                    o.append(f"    if (0x{mk:08x}u & bit) y{t} = TC_FMS(L[TRI(lane + {32 * t}, {i})], x, y{t});")
            o.append("  }")
    o.append("  __syncwarp();")
    for t in slots:
        o.append(f"  if (lane + {32 * t} < NV) b[lane + {32 * t}] = y{t};")
    o.append("  __syncwarp();")
    o.append("}")
    rtr = TREE_RTR
    return ("// tree-sparse Cholesky (DK_TREE_CHOL): A = R' R on the tree pattern, the\n"
            "// schedule from dof_parentid, as straight-line code (source.tree_chol_device_straight)\n"
            + "\n".join(o) + "\n" + rtr)


def tree_chol_emit():
    """$DK_TREE_CHOL_EMIT at source generation: straight (default; tree_chol_device_straight) or recip (straight
    with reciprocals in place of the divisions: rounding changes). Only with DK_TREE_CHOL."""
    raw = config.env.get("DK_TREE_CHOL_EMIT", "") or "straight"
    if raw not in ("straight", "recip"):
        raise ValueError(f"DK_TREE_CHOL_EMIT={raw!r}: straight or recip")
    return raw


