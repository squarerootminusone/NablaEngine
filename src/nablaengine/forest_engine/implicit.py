"""Implicit penalty contact solver and analytic adjoint for the forest engine (init(contact="implicit")).

Replaces MuJoCo's per-substep constraint solve with one smooth backward-Euler Newton step per substep / control step:

    M(q_pred) (v+ - v0) = h [ f_act + f_damp + f_spring - f_bias + f_limit + f_contact ](q0 + h v+, v+),
    q+ = q0 (+) h v+,   q_pred = q0 (+) h v0.

Geometry (kinematics, M, f_bias, collision, contact frames/Jacobians, m_eff = 1/(J_n M^-1 J_n^T)) is evaluated once
per step at q_pred with contact margins expanded by delta + dm (reusing forest_engine.margin / margin_convex across all
primitive, box, cylinder, and convex pairs, including deferred k_ccd). Penetrations linearize in v+ while actuators,
damping, springs, and joint limits remain exact.

Forward solver:
  - couple="lu" (default, matching Stage 1): exact coupled asymmetric H = M + h C + h^2 K solved via a fast
    warp-parallel row-major partial-pivoted LU (NV <= 64), with cached M*dv and J*dv Armijo backtracking.
  - couple="dc1": SPD Cholesky on H_sym + 1-step normal-tangent defect correction via chol_resolve (speed ablation).
  - couple="sym": SPD Cholesky on H_sym alone (speed ablation).
  - Friction anchors: carried across steps in the warm buffer (NWARM = NV + 7 * MAXCON) matched by (pair, pos < 2 mm).

Backward pass (k_adjoint):
  - bwd_mode="ift" (default): Implicit Function Theorem at v*. Uses one exact transposed LU solve of H_exact(v*)^T
    (including asymmetric normal-to-friction coupling H_couple and ramp curvature H_{s''}), one single-channel RNE pass
    at (q_pred, v0, (v* - v0)/h) + M(q_pred)*lam, exact contact_impl_vjp reusing adj_pair_geom / bb_coop / cy_coop /
    cy_pool, and exact q_pred pullback through quat_integrate_vjp.
  - bwd_mode="unroll": Exact reverse-mode differentiation through the frozen-geometry Newton iterations (up to 16
    iterations), reusing Stage A's single kinematics/collision replay, for Stage 3 phase-split gradient checks.
"""
import copy
import math

import mujoco
import numpy as np

from nablaengine import _patch

ANC_TW = 7  # per-contact anchor words: pair_plus_1, pos[3], S[3]
MAX_UNROLL = 16  # max taped Newton iterates for bwd_mode="unroll"
ALIGN = 32


def prepare_model(m, icfg):
    """Return a copy of MjModel m with pair_margin expanded by delta + dm so margin.py / margin_convex.py emit contacts
    up to +delta + dm outside the surface."""
    mb = copy.deepcopy(m)
    shift = icfg.margin_shift
    if shift > 0.0:
        if mb.npair:
            mb.pair_margin[:] = mb.pair_margin + shift
        if mb.ngeom:
            mb.geom_margin[:] = mb.geom_margin + shift
    return mb


def check(m, icfg, terrain=None, surrogate=False, noslip_pairs=None, bam=None, motor=None, contact_grad=False):
    """Validate model and build options for contact='implicit'."""
    from nablaengine.forest_engine import anchor as _anchor, equality as _eq, tendon as _ten
    if m.nv > 64:
        raise ValueError(f"contact='implicit': NV={m.nv} > 64 is not supported yet (warp-parallel LU supports NV <= 64)")
    bad = []
    if terrain is not None:
        bad.append("terrain")
    if surrogate:
        bad.append("contact_surrogate")
    if noslip_pairs is not None or int(m.opt.noslip_iterations) > 0:
        bad.append("noslip")
    if bam is not None:
        bad.append("actuator='bam'")
    if motor is not None:
        bad.append("motor_limits")
    if contact_grad:
        bad.append("contact_grad")
    if _anchor.enabled():
        bad.append("DK_ANCHOR (implicit contact carries its own friction anchors)")
    if _ten.applies(m):
        bad.append("tendons")
    if m.neq > 0 and not _eq.disabled(m):
        bad.append("equality constraints")
    if bad:
        raise ValueError(f"contact='implicit': not supported with {', '.join(bad)}")


def anchor_words(maxcon, icfg):
    """Words appended to warm per world for the implicit friction anchor table."""
    return ANC_TW * int(maxcon) if icfg.friction == "anchor" else 0


def tape_table(m, max_contacts, icfg):
    """Tape field table [(name, define, off, count), ...], total_words (multiple of ALIGN)."""
    from nablaengine.forest_engine import step
    nc = max_contacts or step.maxcon(m)
    nq, nv = int(m.nq), int(m.nv)
    piv_w = (nv + 3) // 4
    fields = [
        ("hdr", "OFF_HDR", 1),
        ("flags", "OFF_FLAGS", 1),
        ("min_nu", "OFF_MIN_NU", 1),
        ("reserved", "OFF_RESERVED", 1),
        ("clamp", "OFF_CLAMP", -(-nv // 32)),
        ("kvoff", "OFF_KVOFF", -(-nv // 32)),
        ("uclamp", "OFF_UCLAMP", -(-nv // 32)),
        ("con", "OFF_CON", nc),
        ("qpos", "OFF_QPOS", nq),
        ("qvel", "OFF_QVEL", nv),
        ("vstar", "OFF_VSTAR", nv),
        ("meff", "OFF_MEFF", nc),
        ("anc_S", "OFF_ANCS", 3 * nc),
        ("piv", "OFF_PIV", piv_w),
        (None, None, ALIGN),
        ("LU", "OFF_LU", nv * nv),
        (None, None, ALIGN),
    ]
    if icfg.bwd_mode == "unroll":
        fields += [
            ("nhist", "OFF_NHIST", 1),
            ("ahist", "OFF_AHIST", MAX_UNROLL),
            ("vhist", "OFF_VHIST", MAX_UNROLL * nv),
            (None, None, ALIGN),
        ]
    out, off = [], 0
    for name, define, n in fields:
        if name is None:
            off = -(-off // n) * n
            continue
        out.append((name, define, off, n))
        off += n
    return out, off


def tape_layout(m, max_contacts, icfg):
    return {name: (off, n) for name, _, off, n in tape_table(m, max_contacts, icfg)[0]}


def tape_words(m, max_contacts, icfg):
    return tape_table(m, max_contacts, icfg)[1]


def tape_header(m, max_contacts, icfg):
    from nablaengine.forest_engine import tape as _tape
    tab, total = tape_table(m, max_contacts, icfg)
    lines = [f"#define REC_WORDS {total}  // implicit contact tape record (forest_engine.implicit)"]
    lines += [f"#define {define} {off}  // {name}, {n} words" for name, define, off, n in tab]
    # Keep unused MuJoCo tape offsets defined so dead non-implicit helpers still parse if present
    lines += [
        f"#define OFF_ZONE {total}",
        f"#define OFF_QACC {total}",
        f"#define OFF_QADV {total}",
        f"#define OFF_LH {total}",
        f"#define OFF_LQ {total}",
        f"#define TAPE_REFACT {_tape.FLAG_REFACT}u",
        f"#define TAPE_NONCONV {_tape.FLAG_NONCONV}u",
        f"#define TAPE_SINGULAR {_tape.FLAG_SINGULAR}u",
        f"#define TAPE_VERIFY_DIFF {_tape.FLAG_VERIFY_DIFF}u",
        f"#define TAPE_SINGULAR_NU {_tape.SINGULAR_NU}f",
        f"#define TAPE_CON_NONE {_tape.CON_NONE}u",
    ]
    return "\n" + "\n".join(lines) + "\n"


def _f(x):
    s = repr(float(x))
    return (s if ("." in s or "e" in s or "E" in s) else s + ".0") + "f"


def _defines(m, maxcon, icfg):
    from nablaengine.forest_engine import model_hooks
    couple_code = {"sym": 0, "dc1": 1, "lu": 2}[icfg.couple]
    has_spring = 1 if model_hooks.has_spring(m) else 0
    aw = anchor_words(maxcon, icfg)
    return "\n".join([
        "#define FEAT_IMPLICIT_CONTACT 1",
        f"#define IMPL_K {_f(icfg.k)}",
        f"#define IMPL_DELTA {_f(icfg.delta)}",
        f"#define IMPL_ZETA {_f(icfg.zeta)}",
        f"#define IMPL_KT {_f(icfg.kt_ratio * icfg.k)}",
        f"#define IMPL_KLIM {_f(icfg.klim)}",
        f"#define IMPL_DLIM {_f(icfg.delta_lim)}",
        f"#define IMPL_MSHIFT {_f(icfg.margin_shift)}",
        f"#define IMPL_ANCHOR {1 if icfg.friction == 'anchor' else 0}",
        f"#define IMPL_EPS {_f(icfg.eps)}",
        f"#define IMPL_ATOL2 {_f(icfg.anchor_tol * icfg.anchor_tol)}",
        f"#define IMPL_COUPLE {couple_code}  // 0: sym Chol, 1: Chol + dc1, 2: coupled LU",
        f"#define IMPL_ARMIJO {_f(icfg.armijo)}",
        f"#define IMPL_MAX_LS {int(icfg.max_ls)}",
        f"#define IMPL_BWD_UNROLL {1 if icfg.bwd_mode == 'unroll' else 0}",
        f"#define IMPL_ADJ_MEFF {int(icfg.adj_meff)}",
        f"#define IMPL_MAX_UNROLL {MAX_UNROLL}",
        f"#define IMPL_ANC_TW {ANC_TW}",
        f"#define IMPL_ANC_W {aw}",
        f"#define IMPL_HAS_SPRING {has_spring}",
        f"#define NWARM (NV + {aw})",
        f"#define IMPL_PIV_W ((NV + 3) / 4)",
    ]) + "\n"


# --------------------------------------------------------------------------- CUDA device code

IMPL_DEVICE = r"""
// ===========================================================================
// Implicit penalty contact device routines (forest_engine.implicit)
// ===========================================================================

__device__ __forceinline__ void impl_ramp(float phi, float dl, float* s_out, float* ds_out) {
  if (phi <= -dl) {
    *s_out = 0.f; *ds_out = 0.f;
  } else if (phi < dl) {
    const float t = phi + dl;
    *s_out = (t * t) / (4.f * dl);
    *ds_out = t / (2.f * dl);
  } else {
    *s_out = phi; *ds_out = 1.f;
  }
}

__device__ __forceinline__ void impl_ramp2(float phi, float dl, float* s_out, float* ds_out, float* dds_out) {
  if (phi <= -dl) {
    *s_out = 0.f; *ds_out = 0.f; *dds_out = 0.f;
  } else if (phi < dl) {
    const float t = phi + dl;
    *s_out = (t * t) / (4.f * dl);
    *ds_out = t / (2.f * dl);
    *dds_out = 1.f / (2.f * dl);
  } else {
    *s_out = phi; *ds_out = 1.f; *dds_out = 0.f;
  }
}

// Integrate q_out = q_in (+) h * v (in-place allowed when q_out == q_in)
__device__ __forceinline__ void impl_integrate_pos(float* q_out, const float* q_in, const float* v, float h, int lane) {
  if (q_out != q_in) {
    for (int i = lane; i < NQ; i += 32) q_out[i] = q_in[i];
    __syncwarp();
  }
  for (int b = 1 + lane; b < NB; b += 32) {
    if (JT_OF(b) == JFREE) integrate_root(q_out + c_qadr[b], v + c_dadr[b], h);
    else q_out[c_qadr[b]] += h * v[c_dadr[b]];
  }
  __syncwarp();
}

// In-place per-tree block inversion of block-diagonal M (packed lower triangle) -> M^-1 in Minv (packed lower triangle).
// Step 1: Cholesky M_t = L_t L_t^T; Step 2: in-place L_t -> L_t^-1; Step 3: in-place M_t^-1 = L_t^-T L_t^-1.
__device__ __noinline__ void impl_tree_inv_m(const float* M, float* Minv, int lane) {
  for (int e = lane; e < NTRI; e += 32) Minv[e] = M[e];
  __syncwarp();
  for (int t = 0; t < NTREE; t++) {
    int o, n;
    TREE_OF(t, o, n);
    // 1. Cholesky factor L_t of block [o, o + n)
    for (int k = 0; k < n; k++) {
      const int gk = o + k, tkk = TRI(gk, gk);
      float inv = 0.f;
      if (lane == 0) {
        const float d = sqrtf(fmaxf(Minv[tkk], 1e-30f));
        Minv[tkk] = d;
        inv = 1.f / d;
      }
      inv = __shfl_sync(0xffffffffu, inv, 0);
      for (int i = k + 1 + lane; i < n; i += 32) Minv[TRI(o + i, gk)] *= inv;
      __syncwarp();
      for (int i = k + 1; i < n; i++) {
        const int gi = o + i, ri = TRI(gi, 0);
        const float lik = Minv[ri + gk];
        for (int j = k + 1 + lane; j <= i; j += 32)
          Minv[ri + o + j] = fmaf(-lik, Minv[TRI(o + j, gk)], Minv[ri + o + j]);
      }
      __syncwarp();
    }
    // 2. In-place lower-triangular inverse L_t -> L_t^-1 (rows 0..i-1 hold L^-1, rows i..n-1 hold L)
    for (int i = 0; i < n; i++) {
      const int gi = o + i, ri = TRI(gi, 0);
      const float inv_ii = 1.f / Minv[ri + gi];
      float v0 = 0.f, v1 = 0.f;
      const int j0 = lane, j1 = lane + 32;
      if (j0 < i) {
        float acc = 0.f;
        for (int k = j0; k < i; k++) acc = fmaf(Minv[ri + o + k], Minv[TRI(o + k, o + j0)], acc);
        v0 = -acc * inv_ii;
      }
      if (j1 < i) {
        float acc = 0.f;
        for (int k = j1; k < i; k++) acc = fmaf(Minv[ri + o + k], Minv[TRI(o + k, o + j1)], acc);
        v1 = -acc * inv_ii;
      }
      __syncwarp();
      if (j0 < i) Minv[ri + o + j0] = v0;
      if (j1 < i) Minv[ri + o + j1] = v1;
      if (lane == 0) Minv[ri + gi] = inv_ii;
      __syncwarp();
    }
    // 3. In-place M_t^-1 = (L_t^-1)^T (L_t^-1) (rows 0..i-1 hold M^-1, rows i..n-1 hold L^-1)
    for (int i = 0; i < n; i++) {
      const int gi = o + i, ri = TRI(gi, 0);
      float v0 = 0.f, v1 = 0.f;
      const int j0 = lane, j1 = lane + 32;
      if (j0 <= i) {
        float acc = 0.f;
        for (int k = i; k < n; k++) acc = fmaf(Minv[TRI(o + k, gi)], Minv[TRI(o + k, o + j0)], acc);
        v0 = acc;
      }
      if (j1 <= i) {
        float acc = 0.f;
        for (int k = i; k < n; k++) acc = fmaf(Minv[TRI(o + k, gi)], Minv[TRI(o + k, o + j1)], acc);
        v1 = acc;
      }
      __syncwarp();
      if (j0 <= i) Minv[ri + o + j0] = v0;
      if (j1 <= i) Minv[ri + o + j1] = v1;
      __syncwarp();
    }
  }
}

// Compute per-contact effective mass m_eff = 1 / max(J_n M^-1 J_n^T, 1e-12) using block-diagonal Minv in s.L
template <class S>
__device__ __forceinline__ void impl_contact_meff(S& s, int ncon, int lane) {
  for (int c = lane; c < ncon; c += 32) {
    const int nd = s.con_nd[c];
    const float* Jn = s.con_J[c][0];
    const unsigned char* dof = s.con_dof[c];
    float inv_m = 0.f;
    for (int a = 0; a < nd; a++) {
      const int da = dof[a], ta = TREE_ID(da);
      const float ja = Jn[a];
      inv_m = fmaf(ja * ja, s.L[TRI(da, da)], inv_m);
      float row = 0.f;
      for (int b = 0; b < a; b++) {
        const int db = dof[b];
        if (TREE_ID(db) == ta) row = fmaf(Jn[b], s.L[TRI(da, db)], row);
      }
      inv_m = fmaf(2.f * ja, row, inv_m);
    }
    s.con_meff[c] = 1.f / fmaxf(inv_m, 1e-12f);
  }
  __syncwarp();
}

// Lookup friction anchor in compact table anc_tab[MAXCON][7] by (pair, nearest body-local pos within IMPL_ATOL2).
// Anchors are stored in reference body b_ref = (b2 != 0 ? b2 : b1)'s local frame so rigid carry motion/rotation preserves them!
template <class S>
__device__ __forceinline__ void impl_anchor_lookup(S& s, int ncon, int lane) {
  for (int c = lane; c < ncon; c += 32) {
    float sw[3] = {0.f, 0.f, 0.f};
#if IMPL_ANCHOR
    const int pr = s.con_pair[c];
    const int b2 = c_gbody[PG2(pr)], b1 = c_gbody[PG1(pr)];
    const int bref = b2 != 0 ? b2 : b1;
    const float* p = s.con_pos[c];
    const float* Xb = s.X[bref];
    const float* Qb = s.Q[bref];
    float dp[3] = {p[0] - Xb[0], p[1] - Xb[1], p[2] - Xb[2]}, ploc[3];
    qrot_inv(Qb, dp, ploc);
    s.con_ploc[c][0] = ploc[0]; s.con_ploc[c][1] = ploc[1]; s.con_ploc[c][2] = ploc[2];
    for (int k = 0; k < 4; k++) s.con_qref[c][k] = Qb[k];
    const float key = (float)(pr + 1);
    float best_d2 = IMPL_ATOL2;
    int best = -1;
    for (int e = 0; e < MAXCON; e++) {
      const float ek = s.anc_tab[e][0];
      if (ek == 0.f) break;  // compactly packed table
      if (ek != key) continue;
      const float dx = s.anc_tab[e][1] - ploc[0], dy = s.anc_tab[e][2] - ploc[1], dz = s.anc_tab[e][3] - ploc[2];
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < best_d2) { best_d2 = d2; best = e; }
    }
    if (best >= 0) {
      const float sloc[3] = {s.anc_tab[best][4], s.anc_tab[best][5], s.anc_tab[best][6]};
      qrot(Qb, sloc, sw);
    }
#endif
    s.con_anc_S[c][0] = sw[0]; s.con_anc_S[c][1] = sw[1]; s.con_anc_S[c][2] = sw[2];
    const float* fr = s.con_frame[c];
    s.con_sproj[c][0] = sw[0] * fr[3] + sw[1] * fr[4] + sw[2] * fr[5];
    s.con_sproj[c][1] = sw[0] * fr[6] + sw[1] * fr[7] + sw[2] * fr[8];
  }
  __syncwarp();
}
"""

IMPL_POST_DEVICE = r"""
// ===========================================================================
// Warp-parallel row-major partial-pivoted LU (NV <= 64):
//   P H = L U, stored in-place in row-major H[NV * NV] (unit diagonal of L implicit), piv[k] = pivot row at step k.
//   Lane l owns columns c0 = l and c1 = l + 32: stride-1 conflict-free shared memory accesses, 2 registers for U[k, :].
// ===========================================================================
__device__ __noinline__ void impl_lu_factor(float* H, unsigned char* piv, int lane) {
  static_assert(NV <= 64, "impl_lu_factor supports NV <= 64");
  const int c0 = lane, c1 = lane + 32;
  const bool v0 = c0 < NV, v1 = c1 < NV;
  for (int k = 0; k < NV; k++) {
    // 1. Find pivot row p in [k, NV) maximizing |H[r, k]|
    float bval = -1.f;
    int brow = k;
    const int r0 = k + lane, r1 = k + lane + 32;
    if (r0 < NV) {
      const float av = fabsf(H[r0 * NV + k]);
      if (av > bval) { bval = av; brow = r0; }
    }
    if (r1 < NV) {
      const float av = fabsf(H[r1 * NV + k]);
      if (av > bval) { bval = av; brow = r1; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bval, off);
      const int orow = __shfl_xor_sync(0xffffffffu, brow, off);
      if (ov > bval || (ov == bval && orow < brow)) { bval = ov; brow = orow; }
    }
    const int p = brow;
    if (lane == 0) piv[k] = (unsigned char)p;
    // 2. Swap rows k and p (if p != k) and load pivot row U[k, :] into registers uk0, uk1
    float uk0 = v0 ? H[p * NV + c0] : 0.f;
    float uk1 = v1 ? H[p * NV + c1] : 0.f;
    if (p != k) {
      const float rk0 = v0 ? H[k * NV + c0] : 0.f;
      const float rk1 = v1 ? H[k * NV + c1] : 0.f;
      if (v0) { H[k * NV + c0] = uk0; H[p * NV + c0] = rk0; }
      if (v1) { H[k * NV + c1] = uk1; H[p * NV + c1] = rk1; }
    }
    __syncwarp();
    // 3. Broadcast pivot diagonal akk and eliminate rows r = k+1 .. NV-1
    const float akk = __shfl_sync(0xffffffffu, (k < 32 ? uk0 : uk1), k & 31);
    const float inv = fabsf(akk) > 1e-30f ? (1.f / akk) : 0.f;
    const bool m0 = v0 && c0 > k, m1 = v1 && c1 > k;
    int r = k + 1;
    for (; r + 3 < NV; r += 4) {
      float l0 = 0.f, l1 = 0.f, l2 = 0.f, l3 = 0.f;
      if (lane == 0) {
        l0 = H[(r + 0) * NV + k] * inv; H[(r + 0) * NV + k] = l0;
        l1 = H[(r + 1) * NV + k] * inv; H[(r + 1) * NV + k] = l1;
        l2 = H[(r + 2) * NV + k] * inv; H[(r + 2) * NV + k] = l2;
        l3 = H[(r + 3) * NV + k] * inv; H[(r + 3) * NV + k] = l3;
      }
      l0 = __shfl_sync(0xffffffffu, l0, 0);
      l1 = __shfl_sync(0xffffffffu, l1, 0);
      l2 = __shfl_sync(0xffffffffu, l2, 0);
      l3 = __shfl_sync(0xffffffffu, l3, 0);
      if (m0) {
        H[(r + 0) * NV + c0] = fmaf(-l0, uk0, H[(r + 0) * NV + c0]);
        H[(r + 1) * NV + c0] = fmaf(-l1, uk0, H[(r + 1) * NV + c0]);
        H[(r + 2) * NV + c0] = fmaf(-l2, uk0, H[(r + 2) * NV + c0]);
        H[(r + 3) * NV + c0] = fmaf(-l3, uk0, H[(r + 3) * NV + c0]);
      }
      if (m1) {
        H[(r + 0) * NV + c1] = fmaf(-l0, uk1, H[(r + 0) * NV + c1]);
        H[(r + 1) * NV + c1] = fmaf(-l1, uk1, H[(r + 1) * NV + c1]);
        H[(r + 2) * NV + c1] = fmaf(-l2, uk1, H[(r + 2) * NV + c1]);
        H[(r + 3) * NV + c1] = fmaf(-l3, uk1, H[(r + 3) * NV + c1]);
      }
    }
    for (; r < NV; r++) {
      float lr = 0.f;
      if (lane == 0) { lr = H[r * NV + k] * inv; H[r * NV + k] = lr; }
      lr = __shfl_sync(0xffffffffu, lr, 0);
      if (m0) H[r * NV + c0] = fmaf(-lr, uk0, H[r * NV + c0]);
      if (m1) H[r * NV + c1] = fmaf(-lr, uk1, H[r * NV + c1]);
    }
    __syncwarp();
  }
}

// Forward solve H x = b in-place in x[NV] given LU factor (P H = L U -> L U x = P b)
__device__ __noinline__ void impl_lu_solve(const float* H, const unsigned char* piv, float* x, int lane) {
  if (lane == 0) {
    for (int k = 0; k < NV; k++) {
      const int p = piv[k];
      if (p != k) { const float tmp = x[k]; x[k] = x[p]; x[p] = tmp; }
    }
  }
  __syncwarp();
  const int c0 = lane, c1 = lane + 32;
  float y0 = c0 < NV ? x[c0] : 0.f;
  float y1 = c1 < NV ? x[c1] : 0.f;
  // L y = P b (forward substitution, unit diagonal)
  for (int r = 1; r < NV; r++) {
    float s = 0.f;
    if (c0 < r) s = fmaf(H[r * NV + c0], y0, s);
    if (c1 < r) s = fmaf(H[r * NV + c1], y1, s);
    s = warp_sum(s);
    if (c0 == r) y0 -= s;
    if (c1 == r) y1 -= s;
  }
  // U x = y (backward substitution)
  for (int r = NV - 1; r >= 0; r--) {
    float s = 0.f;
    if (c0 > r && c0 < NV) s = fmaf(H[r * NV + c0], y0, s);
    if (c1 > r && c1 < NV) s = fmaf(H[r * NV + c1], y1, s);
    s = warp_sum(s);
    const float diag = H[r * NV + r];
    const float inv = fabsf(diag) > 1e-30f ? (1.f / diag) : 0.f;
    if (c0 == r) y0 = (y0 - s) * inv;
    if (c1 == r) y1 = (y1 - s) * inv;
  }
  if (c0 < NV) x[c0] = y0;
  if (c1 < NV) x[c1] = y1;
  __syncwarp();
}

// Transposed solve H^T x = b in-place in x[NV] given LU factor (H^T = U^T L^T P -> U^T z = b, L^T w = z, x = P^T w).
// Zero warp_sum, zero __syncwarp inside loops, 100% stride-1 conflict-free reads!
__device__ __noinline__ void impl_lu_solve_t(const float* H, const unsigned char* piv, float* x, int lane) {
  const int c0 = lane, c1 = lane + 32;
  const bool v0 = c0 < NV, v1 = c1 < NV;
  float x0 = v0 ? x[c0] : 0.f;
  float x1 = v1 ? x[c1] : 0.f;
  // 1. U^T z = b (k = 0 .. NV - 1)
  for (int k = 0; k < NV; k++) {
    const float diag = H[k * NV + k];
    const float inv = fabsf(diag) > 1e-30f ? (1.f / diag) : 0.f;
    float zk = __shfl_sync(0xffffffffu, (k < 32 ? x0 : x1), k & 31) * inv;
    if (c0 == k) x0 = zk;
    else if (v0 && c0 > k) x0 = fmaf(-H[k * NV + c0], zk, x0);
    if (c1 == k) x1 = zk;
    else if (v1 && c1 > k) x1 = fmaf(-H[k * NV + c1], zk, x1);
  }
  // 2. L^T w = z (k = NV - 1 .. 0, unit diagonal)
  for (int k = NV - 1; k >= 0; k--) {
    const float wk = __shfl_sync(0xffffffffu, (k < 32 ? x0 : x1), k & 31);
    if (v0 && c0 < k) x0 = fmaf(-H[k * NV + c0], wk, x0);
    if (v1 && c1 < k) x1 = fmaf(-H[k * NV + c1], wk, x1);
  }
  if (v0) x[c0] = x0;
  if (v1) x[c1] = x1;
  __syncwarp();
  // 3. Apply P^T (reverse swap order)
  if (lane == 0) {
    for (int k = NV - 1; k >= 0; k--) {
      const int p = piv[k];
      if (p != k) { const float tmp = x[k]; x[k] = x[p]; x[p] = tmp; }
    }
  }
  __syncwarp();
}

// Fast contact J^T f directly from per-contact frame forces fcon[c][0..2] (no efc rows), into out[NV]
template <class S>
__device__ void impl_con_jtf(S& s, const float (*fcon)[3], float* out, int lane) {
  const int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  float acc0 = 0.f, acc1 = 0.f;
  const unsigned below = (1u << lane) - 1u;
  const auto CJ = s.con_J;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    float g0 = 0.f, g1 = 0.f, g2 = 0.f;
    unsigned glo = 0u, ghi = 0u;
    if (c0 + lane < ncon) {
      g0 = fcon[c0 + lane][0]; g1 = fcon[c0 + lane][1]; g2 = fcon[c0 + lane][2];
      const unsigned long long m = s.con_mask[c0 + lane];
      glo = (unsigned)m; ghi = (unsigned)(m >> 32);
    }
    const int n = min(32, ncon - c0);
    for (int i = 0; i < n; i++) {
      const unsigned lo = __shfl_sync(0xffffffffu, glo, i);
      const unsigned hi = __shfl_sync(0xffffffffu, ghi, i);
      const float f0 = __shfl_sync(0xffffffffu, g0, i);
      const float f1 = __shfl_sync(0xffffffffu, g1, i);
      const float f2 = __shfl_sync(0xffffffffu, g2, i);
      const float* J = CJ[c0 + i][0];
      if ((lo >> lane) & 1u) {
        const int k = __popc(lo & below);
        acc0 = fmaf(J[2 * KDOF + k], f2, fmaf(J[KDOF + k], f1, fmaf(J[k], f0, acc0)));
      }
      if (lane + 32 < NV && ((hi >> lane) & 1u)) {
        const int k = __popc(lo) + __popc(hi & below);
        acc1 = fmaf(J[2 * KDOF + k], f2, fmaf(J[KDOF + k], f1, fmaf(J[k], f0, acc1)));
      }
    }
  }
  if (lane < NV) out[lane] = acc0;
  if (lane + 32 < NV) out[lane + 32] = acc1;
  __syncwarp();
}

// Assemble full coupled H[NV * NV] = M + diag(h_diag) + sum_c J_c^T C_c J_c, where C_c has 6 scalars:
//   C = [C0, 0, 0; C4, C1, C2; C5, C2, C3]  (C0=C_nn, C1=C_11, C2=C_12, C3=C_22, C4=C_1n, C5=C_2n).
// Also writes the strictly positive SPD diagonal h_spd[NV] (excluding indefinite C4, C5) when h_spd != nullptr.
// Visits only the lower triangle of each contact's support using c_hcol and writes BOTH H[da, db] and H[db, da] in one pass!
template <class S>
__device__ void impl_hessian_full(S& s, int ncon, const unsigned (&world)[CPL], const unsigned (&grp)[CPL],
                                  const float* h_diag, float* H, float* h_spd, int lane) {
  // 1. Copy symmetric M into full row-major H + add h_diag on diagonal
  for (int idx = lane; idx < NV * NV; idx += 32) {
    const int r = idx / NV, c = idx - r * NV;
    float v = r >= c ? s.M[TRI(r, c)] : s.M[TRI(c, r)];
    if (r == c) {
      v += h_diag[r];
      if (h_spd) h_spd[r] = v;
    }
    H[idx] = v;
  }
  int ha[HSETS][3], hb[HSETS], hthr[HSETS][3];
#pragma unroll
  for (int k = 0; k < HSETS; k++)
#pragma unroll
    for (int t = 0; t < 3; t++) {
      const unsigned e = c_hcol[(3 * k + t) * 32 + lane];
      ha[k][t] = e & 255; hb[k] = (e >> 8) & 255; hthr[k][t] = e >> 16;
    }
  unsigned act[CPL];
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    const int c = 32 * q + lane;
    const bool on = c < ncon && (s.con_C[c][0] != 0.f || s.con_C[c][1] != 0.f || s.con_C[c][3] != 0.f);
    act[q] = __ballot_sync(0xffffffffu, on);
  }
  __syncwarp();
  for (int pass = 0; pass < 2; pass++)
#pragma unroll
  for (int q = 0; q < CPL; q++)
  for (unsigned m = act[q] & (pass ? ~world[q] : world[q]); m;) {
    const bool w = pass == 0;
    const int c0 = 32 * q;
    const int c = __ffs(m) - 1;
    const unsigned gw = __ballot_sync(0xffffffffu, (grp[q] >> c) & 1u), gm = w ? m & gw : 1u << c;
    m &= ~gm;
    __syncwarp();
    const int nd = s.con_nd[c0 + c];
    const unsigned char* dof = s.con_dof[c0 + c];
    constexpr int hlo[HSETS] = HSET_LO;
#pragma unroll
    for (int k = 0; k < HSETS; k++) {
      if (nd <= hlo[k]) break;
      const int db = dof[hb[k]];
      int da_a[3];
      float hab[3], hba[3], hsd[3];
#pragma unroll
      for (int t = 0; t < 3; t++) {
        da_a[t] = dof[ha[k][t]];
        hab[t] = 0.f; hba[t] = 0.f; hsd[t] = 0.f;
      }
      for (unsigned mm = gm; mm;) {
        const int i = __ffs(mm) - 1;
        mm &= mm - 1u;
        const int cc = c0 + i, b = hb[k];
        const float *C = s.con_C[cc], *Jn = s.con_J[cc][0], *Ja = s.con_J[cc][1], *Jb = s.con_J[cc][2];
        const float j0b = Jn[b], j1b = Ja[b], j2b = Jb[b];
        // Column b of C * J_b: g_ab = C * J_b
        const float g0 = C[0] * j0b;
        const float g1 = fmaf(C[4], j0b, fmaf(C[1], j1b, C[2] * j2b));
        const float g2 = fmaf(C[5], j0b, fmaf(C[2], j1b, C[3] * j2b));
        // For transpose entry H[db, da] = J_b^T C J_a = (C^T J_b)^T J_a:
        const float t0 = fmaf(C[0], j0b, fmaf(C[4], j1b, C[5] * j2b));
        const float t1 = fmaf(C[1], j1b, C[2] * j2b);
        const float t2 = fmaf(C[2], j1b, C[3] * j2b);
#pragma unroll
        for (int t = 0; t < 3; t++) {
          const int a = ha[k][t];
          const float j0a = Jn[a], j1a = Ja[a], j2a = Jb[a];
          hab[t] = fmaf(j2a, g2, fmaf(j1a, g1, fmaf(j0a, g0, hab[t])));
          hba[t] = fmaf(j2a, t2, fmaf(j1a, t1, fmaf(j0a, t0, hba[t])));
          if (h_spd && a == b)
            hsd[t] = fmaf(j2a, t2, fmaf(j1a, t1, fmaf(j0a, g0, hsd[t])));
        }
      }
#pragma unroll
      for (int t = 0; t < 3; t++) {
        if (nd > hthr[k][t]) {
          const int da = da_a[t];
          H[da * NV + db] += hab[t];
          if (da != db) H[db * NV + da] += hba[t];
          else if (h_spd) h_spd[da] += hsd[t];
        }
      }
    }
  }
  __syncwarp();
}

// Assemble symmetric SPD H_sym into packed lower triangle L[NTRI] (used by couple="sym" and couple="dc1")
template <class S>
__device__ void impl_hessian_sym(S& s, int ncon, const unsigned (&world)[CPL], const unsigned (&grp)[CPL],
                                 const float* h_diag, float* L, int lane) {
  for (int e = lane; e < NTRI; e += 32) L[e] = s.M[e];
  __syncwarp();
  for (int i = lane; i < NV; i += 32) L[TRI(i, i)] += h_diag[i];
  int ha[HSETS][3], hb[HSETS], hthr[HSETS][3];
#pragma unroll
  for (int k = 0; k < HSETS; k++)
#pragma unroll
    for (int t = 0; t < 3; t++) {
      const unsigned e = c_hcol[(3 * k + t) * 32 + lane];
      ha[k][t] = e & 255; hb[k] = (e >> 8) & 255; hthr[k][t] = e >> 16;
    }
  unsigned act[CPL];
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    const int c = 32 * q + lane;
    const bool on = c < ncon && (s.con_C[c][0] != 0.f || s.con_C[c][1] != 0.f || s.con_C[c][3] != 0.f);
    act[q] = __ballot_sync(0xffffffffu, on);
  }
  __syncwarp();
  for (int pass = 0; pass < 2; pass++)
#pragma unroll
  for (int q = 0; q < CPL; q++)
  for (unsigned m = act[q] & (pass ? ~world[q] : world[q]); m;) {
    const bool w = pass == 0;
    const int c0 = 32 * q;
    const int c = __ffs(m) - 1;
    const unsigned gw = __ballot_sync(0xffffffffu, (grp[q] >> c) & 1u), gm = w ? m & gw : 1u << c;
    m &= ~gm;
    __syncwarp();
    const int nd = s.con_nd[c0 + c];
    const unsigned char* dof = s.con_dof[c0 + c];
    constexpr int hlo[HSETS] = HSET_LO;
#pragma unroll
    for (int k = 0; k < HSETS; k++) {
      if (nd <= hlo[k]) break;
      const int db = dof[hb[k]];
      int he[3];
      float hv[3], lv[3];
#pragma unroll
      for (int t = 0; t < 3; t++) {
        const int da = dof[ha[k][t]];
        he[t] = da * (da + 1) / 2 + db;
        hv[t] = 0.f;
        if (nd > hthr[k][t]) lv[t] = L[he[t]];
      }
      for (unsigned mm = gm; mm;) {
        const int i = __ffs(mm) - 1;
        mm &= mm - 1u;
        const int cc = c0 + i, b = hb[k];
        const float *C = s.con_C[cc], *Jn = s.con_J[cc][0], *Ja = s.con_J[cc][1], *Jb = s.con_J[cc][2];
        const float j0 = Jn[b], j1 = Ja[b], j2 = Jb[b];
        const float g0 = C[0] * j0, g1 = fmaf(C[1], j1, C[2] * j2), g2 = fmaf(C[2], j1, C[3] * j2);
#pragma unroll
        for (int t = 0; t < 3; t++) {
          const int a = ha[k][t];
          hv[t] = fmaf(Jb[a], g2, fmaf(Ja[a], g1, fmaf(Jn[a], g0, hv[t])));
        }
      }
#pragma unroll
      for (int t = 0; t < 3; t++) if (nd > hthr[k][t]) L[he[t]] = lv[t] + hv[t];
    }
  }
  __syncwarp();
}

// Add exact 6x3 free-body gyroscopic Jacobian h*G(v) into dense H[NV * NV]
#ifdef DK_FREE_GYRO
#if DK_FREE_GYRO
__device__ __forceinline__ void impl_hessian_fg(const float* fg_p, const float* fg_R, const float* v, float h,
                                                float* H, int lane) {
  if (lane < NFG) {
    const int d0 = c_fg_dof[lane];
    float G[18];
    fg_hg(fg_p, v + d0 + 3, fg_R, h, G);
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 3; j++) H[(d0 + i) * NV + (d0 + 3 + j)] += G[3 * i + j];
  }
  __syncwarp();
}
#endif
#endif

// Evaluate contact forces, optional 6-scalar contact Hessian C (if BUILD_H: EXACT_S2 adds s'' curvature for IFT H_exact),
// DOF forces (actuators, damping, springs, limits), implicit free-body gyroscopic torque, residual r = M(v - v0) - h*f,
// and optional h_diag[NV]. Inputs: v[NV], Mv_diff[NV] = M*(v - v0), jv_cur[c][3] = J_c * v.
template <bool BUILD_H, bool EXACT_S2, class S>
__device__ void impl_eval(S& s, int ncon, float h, const float* v, const float* Mv_diff,
                          const float (*jv_cur)[3], float* r_out, float* h_diag_out, float (*fcon)[3],
                          const float* fg_p, const float* fg_R, const float* fg_hg0, int lane) {
  (void)fg_p; (void)fg_R; (void)fg_hg0;
  // 1. Contacts (1 lane per contact)
  for (int c = lane; c < ncon; c += 32) {
    const float vn = jv_cur[c][0], vt1 = jv_cur[c][1], vt2 = jv_cur[c][2];
    const float phi = s.phi_tilde[c] - h * vn;
    float sv, dsv, ddsv = 0.f;
    if constexpr (EXACT_S2) impl_ramp2(phi, IMPL_DELTA, &sv, &dsv, &ddsv);
    else impl_ramp(phi, IMPL_DELTA, &sv, &dsv);
    const float cn = s.con_cn[c];
    const float fn_raw = IMPL_K * sv - cn * dsv * vn;
    const bool on = fn_raw > 0.f;
    const float fn = on ? fn_raw : 0.f;
    float ft1 = 0.f, ft2 = 0.f;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f, c4 = 0.f, c5 = 0.f;
    if (on) {
      const float alpha_n = EXACT_S2 ? (cn * dsv + h * IMPL_K * dsv - h * cn * ddsv * vn)
                                     : (cn * dsv + h * IMPL_K * dsv);
      c0 = h * alpha_n;
      const float mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f, Lc = mu * fn;
      if (Lc > 1e-9f) {
#if IMPL_ANCHOR
        const float u1 = s.con_sproj[c][0] + h * vt1;
        const float u2 = s.con_sproj[c][1] + h * vt2;
        const float ct = s.con_ct[c];
        const float ftr1 = -(IMPL_KT * u1 + ct * vt1);
        const float ftr2 = -(IMPL_KT * u2 + ct * vt2);
        // Overflow-free smooth friction cap: scale by max(Lc, |ftr1|, |ftr2|) so Lc^2 never underflows/overflows
        const float fm = fmaxf(Lc, fmaxf(fabsf(ftr1), fabsf(ftr2)));
        const float iscl = 1.f / fm;
        const float ls = Lc * iscl, f1s = ftr1 * iscl, f2s = ftr2 * iscl;
        const float invds = rsqrtf(ls * ls + f1s * f1s + f2s * f2s);
        const float gi = ls * invds;
        ft1 = gi * ftr1; ft2 = gi * ftr2;
        if constexpr (BUILD_H) {
          const float ux = f1s * invds, uy = f2s * invds, u2n = ux * ux + uy * uy;
          const float sc = h * (IMPL_KT * h + ct) * gi;
          c1 = sc * (1.f - ux * ux);
          c2 = -sc * (ux * uy);
          c3 = sc * (1.f - uy * uy);
          const float dL_sc = u2n * (h * mu * alpha_n);
          c4 = ux * dL_sc;
          c5 = uy * dL_sc;
        }
#else
        const float w = sqrtf(vt1 * vt1 + vt2 * vt2 + IMPL_EPS * IMPL_EPS);
        const float invw = 1.f / w, invw3 = invw * invw * invw;
        ft1 = -Lc * vt1 * invw; ft2 = -Lc * vt2 * invw;
        if constexpr (BUILD_H) {
          const float sc = h * Lc;
          c1 = sc * (invw - vt1 * vt1 * invw3);
          c2 = -sc * (vt1 * vt2 * invw3);
          c3 = sc * (invw - vt2 * vt2 * invw3);
          const float dL_sc = -invw * (h * mu * alpha_n);
          c4 = vt1 * dL_sc;
          c5 = vt2 * dL_sc;
        }
#endif
      }
    }
    fcon[c][0] = fn; fcon[c][1] = ft1; fcon[c][2] = ft2;
    if constexpr (BUILD_H) {
      s.con_C[c][0] = c0; s.con_C[c][1] = c1; s.con_C[c][2] = c2;
      s.con_C[c][3] = c3; s.con_C[c][4] = c4; s.con_C[c][5] = c5;
    }
  }
  __syncwarp();
  // 2. Contact generalized forces J^T f -> r_out temporarily
  impl_con_jtf(s, fcon, r_out, lane);
  // 3. Per-DOF forces: actuators, damping, springs, joint limits, bias, and residual r = M(v - v0) - h*f
  for (int i = lane; i < NV; i += 32) {
    float f = r_out[i] - s.qsm[i] - c_damp[i] * v[i];  // qsm holds f_bias
    float hd = h * c_damp[i];
    const float qi = s.q0_h[i] + h * v[i];  // exact q(v) for hinge/slide dofs
    if (ACT_OF(i) >= 0) {
      const float flim = fminf(c_afrc[i], c_frclim[i]);
      const float araw = s.qacc0[i] - c_kq[i] * qi - c_kv[i] * v[i];  // qacc0 holds kp * clamp(ctrl)
      const bool unclamped = (araw > -flim && araw < flim);
      f += fminf(fmaxf(araw, -flim), flim);
      if (unclamped) hd += h * c_kv[i] + h * h * c_kq[i];
    }
#if IMPL_HAS_SPRING
    if (c_stiff[i] > 0.f) {
      f -= c_stiff[i] * (qi - c_sref[i]);
      hd += h * h * c_stiff[i];
    }
#endif
    if (c_jlim[i] != 0.f) {
      float dmin, dmax;
      limit_dists(i, qi, &dmin, &dmax);
      const float cl = 2.f * sqrtf(IMPL_KLIM * fmaxf(s.M[TRI(i, i)], 1e-12f));
      // Lower limit (sgn = +1, phi = lo - qi = -dmin) and upper limit (sgn = -1, phi = qi - hi = -dmax)
      for (int side = 0; side < 2; side++) {
        const float sgn = side == 0 ? 1.f : -1.f;
        const float lphi = side == 0 ? -dmin : -dmax;
        float ls, lds, ldds = 0.f;
        if constexpr (EXACT_S2) impl_ramp2(lphi, IMPL_DLIM, &ls, &lds, &ldds);
        else impl_ramp(lphi, IMPL_DLIM, &ls, &lds);
        if (lds > 0.f) {
          const float lfn = IMPL_KLIM * ls + cl * lds * (-sgn * v[i]);
          if (lfn > 0.f) {
            f += sgn * lfn;
            hd += (h * cl + h * h * IMPL_KLIM) * lds;
            if constexpr (EXACT_S2) hd -= sgn * h * h * cl * ldds * v[i];
          }
        }
      }
    }
    r_out[i] = Mv_diff[i] - h * f;
    if constexpr (BUILD_H) h_diag_out[i] = hd;
  }
  __syncwarp();
#ifdef DK_FREE_GYRO
#if DK_FREE_GYRO
  // Implicit free-body gyroscopic torque: replace explicit h*g(v0) in s.qsm with implicit h*g(v)
  if (lane < NFG) {
    const int d0 = c_fg_dof[lane];
    const float* w = v + d0 + 3;
    float G[18];
    fg_hg(fg_p, w, fg_R, h, G);
    for (int i = 0; i < 6; i++) {
      const float hgv = 0.5f * (G[3 * i] * w[0] + G[3 * i + 1] * w[1] + G[3 * i + 2] * w[2]);
      r_out[d0 + i] += hgv - fg_hg0[i];
    }
  }
  __syncwarp();
#endif
#endif
}

// Preconditioned residual norm ||r / sqrt(max(diag(H), 1e-12))||_2
__device__ __forceinline__ float impl_res_norm(const float* r, const float* dn, int lane) {
  float acc = 0.f;
  for (int i = lane; i < NV; i += 32) {
    const float t = r[i] * dn[i];
    acc = fmaf(t, t, acc);
  }
  return sqrtf(warp_sum(acc));
}

// ===========================================================================
// substep_post_impl: Coupled Newton solve (fixed iterations) + cached Armijo backtracking
//                    + anchor update + ocon force write + q+ = q0 (+) h v+ + tape write
// ===========================================================================
#ifdef DK_FP64_UNIT
#define IMPL_CONV_TOL 1e-12f
#else
#define IMPL_CONV_TOL 1e-6f
#endif
template <class S>
__device__ void substep_post_impl(S& s, int iterations, int lane, int* niter_out, float* rec) {
  const float h = c_misc[0];
  const int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  PROF_START();
  // Initialize v = v0, Mv_diff = 0, q0_h (hinge/slide q0 per dof), jv_cur = J * v0
  for (int i = lane; i < NV; i += 32) {
    s.v0[i] = s.qvel[i];
    s.v[i] = s.qvel[i];
    s.Mv_diff[i] = 0.f;
#if IMPL_HAS_SPRING
    const bool has_h = (ACT_OF(i) >= 0 || c_jlim[i] != 0.f || c_stiff[i] > 0.f);
#else
    const bool has_h = (ACT_OF(i) >= 0 || c_jlim[i] != 0.f);
#endif
    s.q0_h[i] = has_h ? s.qpos[DQADR(i)] : 0.f;
  }
  for (int c = lane; c < ncon; c += 32) {
    s.con_cn[c] = 2.f * IMPL_ZETA * sqrtf(IMPL_K * s.con_meff[c]);
    s.con_ct[c] = 2.f * IMPL_ZETA * sqrtf(IMPL_KT * s.con_meff[c]);
  }
  __syncwarp();
  con_jv(s, s.v, lane);  // s.con_dot = J * v0
  for (int c = lane; c < ncon; c += 32) {
    s.jv_cur[c][0] = s.con_dot[c][0]; s.jv_cur[c][1] = s.con_dot[c][1]; s.jv_cur[c][2] = s.con_dot[c][2];
  }
  __syncwarp();
  // World-contact grouping masks for Hessian assembly (exact same pattern as MuJoCo substep_post)
  unsigned world[CPL], grp[CPL];
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    const int c = 32 * q + lane, pr = c < ncon ? s.con_pair[c] : 0, b1 = c_gbody[PG1(pr)], b2 = c_gbody[PG2(pr)];
    const bool w = c < ncon && (b1 == 0 || b2 == 0);
    world[q] = __ballot_sync(0xffffffffu, w);
    grp[q] = __match_any_sync(0xffffffffu, w ? b1 + b2 : -1 - lane);
  }
#ifdef DK_FREE_GYRO
#if DK_FREE_GYRO
  static_assert(NFG <= 32, "implicit free-body gyro supports NFG <= 32");
  float fg_p[10], fg_R[9], fg_hg0[6];
  if (lane < NFG) {
    const int d0 = c_fg_dof[lane], qa = c_fg_qadr[lane];
    float qp[7];
    for (int k = 0; k < 7; k++) qp[k] = s.qpos[qa + k];
    integrate_root(qp, s.v0 + d0, h);
    fg_rot(qp + 3, fg_R);
    fg_row(lane, FG_COM(s), fg_p);
    float G0[18];
    const float* w0 = s.v0 + d0 + 3;
    fg_hg(fg_p, w0, fg_R, h, G0);
    for (int i = 0; i < 6; i++)
      fg_hg0[i] = 0.5f * (G0[3 * i] * w0[0] + G0[3 * i + 1] * w0[1] + G0[3 * i + 2] * w0[2]);
  }
#else
  const float *fg_p = nullptr, *fg_R = nullptr, *fg_hg0 = nullptr;
#endif
#else
  const float *fg_p = nullptr, *fg_R = nullptr, *fg_hg0 = nullptr;
#endif
  // Initial residual + Hessian coefficients at v = v0
  impl_eval<true, false>(s, ncon, h, s.v, s.Mv_diff, s.jv_cur, s.r, s.h_diag, s.fcon, fg_p, fg_R, fg_hg0, lane);
  const int n_it = iterations > 0 ? iterations : 0;
  float lm = 0.f;
  bool any_reject = false;
  int conv_it = n_it;
#if IMPL_BWD_UNROLL
  int nhist = 0;
#endif
  for (int it = 0; it < n_it; it++) {
#if IMPL_BWD_UNROLL
    if (rec && it < IMPL_MAX_UNROLL) {
      tape_put(rec + OFF_VHIST + it * NV, s.v, NV, NV, lane);
      nhist = it + 1;
    }
#endif
#if IMPL_COUPLE == 2
    // Exact coupled asymmetric H solved by warp-parallel partial-pivoted LU;
    // merit scaling dn uses strictly positive SPD diagonal h_spd (immune to negative diag(H) from C4/C5/G!)
    impl_hessian_full(s, ncon, world, grp, s.h_diag, s.H, s.h_spd, lane);
#ifdef DK_FREE_GYRO
#if DK_FREE_GYRO
    impl_hessian_fg(fg_p, fg_R, s.v, h, s.H, lane);
#endif
#endif
    for (int i = lane; i < NV; i += 32) {
      s.dn[i] = rsqrtf(fmaxf(s.h_spd[i], 1e-12f));
      if (lm > 0.f) s.H[i * NV + i] += lm * s.h_spd[i];
      s.dv[i] = -s.r[i];
    }
    __syncwarp();
    const float n0 = impl_res_norm(s.r, s.dn, lane);
    if (UNIFORM(n0 <= IMPL_CONV_TOL)) {
      if (conv_it == n_it) conv_it = it;
      break;
    }
    impl_lu_factor(s.H, s.piv, lane);
    impl_lu_solve(s.H, s.piv, s.dv, lane);
#else
    // Symmetric SPD H_sym solved by Cholesky (+ optional 1-step normal-tangent defect correction for IMPL_COUPLE == 1)
    impl_hessian_sym(s, ncon, world, grp, s.h_diag, s.L, lane);
    for (int i = lane; i < NV; i += 32) {
      const float di = s.L[TRI(i, i)];
      s.dn[i] = rsqrtf(fmaxf(di, 1e-12f));
      if (lm > 0.f) s.L[TRI(i, i)] = di * (1.f + lm);
      s.dv[i] = -s.r[i];
    }
    __syncwarp();
    const float n0 = impl_res_norm(s.r, s.dn, lane);
    if (UNIFORM(n0 <= IMPL_CONV_TOL)) {
      if (conv_it == n_it) conv_it = it;
      break;
    }
#if IMPL_COUPLE == 1
    CHOL_SOLVE(s.L, s.L, s.dv, lane, s.cbuf);
#else
    CHOL_H_SOLVE(s.L, s.L, s.dv, lane, s.cbuf);
#endif
#if IMPL_COUPLE == 1
    if (ncon > 0) {
      // 1-step normal-to-tangent defect correction: delta_r = H_couple * dv0, resolve L L^T dv = -(r + delta_r)
      con_jv(s, s.dv, lane);
      for (int c = lane; c < ncon; c += 32) {
        const float dvn = s.con_dot[c][0];
        s.fcon_t[c][0] = 0.f;
        s.fcon_t[c][1] = s.con_C[c][4] * dvn;
        s.fcon_t[c][2] = s.con_C[c][5] * dvn;
      }
      __syncwarp();
      impl_con_jtf(s, s.fcon_t, s.tmp, lane);
      for (int i = lane; i < NV; i += 32) s.dv[i] = -(s.r[i] + s.tmp[i]);
      __syncwarp();
      // Resolve using the Cholesky factor already in s.L
      for (int i = 0; i < NV; i++) {
        float acc = 0.f;
        for (int j = lane; j < i; j += 32) acc = fmaf(s.L[TRI(i, j)], s.dv[j], acc);
        acc = warp_sum(acc);
        if (lane == 0) s.dv[i] = (s.dv[i] - acc) / s.L[TRI(i, i)];
        __syncwarp();
      }
      for (int i = NV - 1; i >= 0; i--) {
        float xk = 0.f;
        if (lane == 0) { xk = s.dv[i] / s.L[TRI(i, i)]; s.dv[i] = xk; }
        xk = __shfl_sync(0xffffffffu, xk, 0);
        for (int j = lane; j < i; j += 32) s.dv[j] = fmaf(-s.L[TRI(i, j)], xk, s.dv[j]);
        __syncwarp();
      }
    }
#endif
#endif
    // Cache M * dv and J * dv ONCE for backtracking!
    matvec(s.M, s.dv, s.Mdv, lane);
    con_jv(s, s.dv, lane);  // s.con_dot = J * dv
    float alpha = 1.f, n_best = 1e30f;
    bool accepted = false;
    for (int ls = 0; ls < IMPL_MAX_LS; ls++) {
      for (int i = lane; i < NV; i += 32) {
        s.v_t[i] = fmaf(alpha, s.dv[i], s.v[i]);
        s.Mv_t[i] = fmaf(alpha, s.Mdv[i], s.Mv_diff[i]);
      }
      for (int c = lane; c < ncon; c += 32) {
        s.jv_t[c][0] = fmaf(alpha, s.con_dot[c][0], s.jv_cur[c][0]);
        s.jv_t[c][1] = fmaf(alpha, s.con_dot[c][1], s.jv_cur[c][1]);
        s.jv_t[c][2] = fmaf(alpha, s.con_dot[c][2], s.jv_cur[c][2]);
      }
      __syncwarp();
      // Build Hessian coefficients right away on trial (when alpha=1 accepts, zero recomputation for next iter!)
      impl_eval<true, false>(s, ncon, h, s.v_t, s.Mv_t, s.jv_t, s.r_t, s.h_diag, s.fcon, fg_p, fg_R, fg_hg0, lane);
      const float n1 = impl_res_norm(s.r_t, s.dn, lane);
      n_best = n1;
      if (UNIFORM((n1 == n1) && (n1 <= (1.f - IMPL_ARMIJO * alpha) * n0 || (ls == IMPL_MAX_LS - 1 && n1 <= n0)))) {
        accepted = true;
        break;
      }
      alpha *= 0.5f;
    }
#if IMPL_BWD_UNROLL
    if (rec && it < IMPL_MAX_UNROLL && lane == 0) __stcs(rec + OFF_AHIST + it, alpha);
#endif
    // Accept trial state only if finite and non-worsening; on rejection, increase LM damping for next iteration
    if (UNIFORM(accepted || n0 == 0.f)) {
      for (int i = lane; i < NV; i += 32) {
        s.v[i] = s.v_t[i]; s.Mv_diff[i] = s.Mv_t[i]; s.r[i] = s.r_t[i];
      }
      for (int c = lane; c < ncon; c += 32) {
        s.jv_cur[c][0] = s.jv_t[c][0]; s.jv_cur[c][1] = s.jv_t[c][1]; s.jv_cur[c][2] = s.jv_t[c][2];
      }
      __syncwarp();
      lm = alpha >= 0.5f ? 0.f : lm * 0.5f;
      if (UNIFORM(n_best <= 1e-2f) && conv_it == n_it) conv_it = it;
    } else {
      any_reject = true;
      lm = lm == 0.f ? 1e-2f : fminf(lm * 10.f, 1e4f);
      impl_eval<true, false>(s, ncon, h, s.v, s.Mv_diff, s.jv_cur, s.r, s.h_diag, s.fcon, fg_p, fg_R, fg_hg0, lane);
    }
  }
  const float n_final = n_it > 0 ? impl_res_norm(s.r, s.dn, lane) : 0.f;
  const bool nonconv = n_it > 0 && (!(n_final <= 1e-2f) || !(n_final == n_final));
  if (niter_out && lane == 0) *niter_out = nonconv ? n_it : (conv_it < n_it ? conv_it : (n_it > 0 ? n_it - 1 : 0));
  // Write contact forces to oforce (Hand::con_force / Sim::con_fo)
  if (s.oforce) {
    for (int c = lane; c < ncon; c += 32) {
      s.oforce[c][0] = s.fcon[c][0]; s.oforce[c][1] = s.fcon[c][1]; s.oforce[c][2] = s.fcon[c][2];
    }
    __syncwarp();
  }
#if IMPL_ANCHOR
  // Update friction anchor table compactly for next step (active contacts with fn > 0)
  {
    int n_out = 0;
    const unsigned below = (1u << lane) - 1u;
    for (int c0 = 0; c0 < ncon; c0 += 32) {
      const int c = c0 + lane;
      const bool on = c < ncon && s.fcon[c][0] > 0.f;
      const unsigned bal = __ballot_sync(0xffffffffu, on);
      const int dst = n_out + __popc(bal & below);
      if (on && dst < MAXCON) {
        const float fn = s.fcon[c][0], Lc = (s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f) * fn;
        float un1 = 0.f, un2 = 0.f;
        if (Lc > 1e-9f) {
          const float vt1 = s.jv_cur[c][1], vt2 = s.jv_cur[c][2];
          const float u1 = s.con_sproj[c][0] + h * vt1, u2 = s.con_sproj[c][1] + h * vt2;
          const float ct = s.con_ct[c];
          const float ftr1 = -(IMPL_KT * u1 + ct * vt1), ftr2 = -(IMPL_KT * u2 + ct * vt2);
          const float fm = fmaxf(Lc, fmaxf(fabsf(ftr1), fabsf(ftr2)));
          const float iscl = 1.f / fm;
          const float ls = Lc * iscl, f1s = ftr1 * iscl, f2s = ftr2 * iscl;
          const float gi = ls * rsqrtf(ls * ls + f1s * f1s + f2s * f2s);
          un1 = gi * u1; un2 = gi * u2;
        }
        const float* fr = s.con_frame[c];
        float* tab = s.anc_tab[dst];
        const float sw_new[3] = {
          un1 * fr[3] + un2 * fr[6],
          un1 * fr[4] + un2 * fr[7],
          un1 * fr[5] + un2 * fr[8],
        };
        float sloc_new[3];
        qrot_inv(s.con_qref[c], sw_new, sloc_new);
        tab[0] = (float)(s.con_pair[c] + 1);
        tab[1] = s.con_ploc[c][0]; tab[2] = s.con_ploc[c][1]; tab[3] = s.con_ploc[c][2];
        tab[4] = sloc_new[0]; tab[5] = sloc_new[1]; tab[6] = sloc_new[2];
      }
      n_out += __popc(bal);
    }
    for (int e = n_out + lane; e < MAXCON; e += 32) {
      for (int j = 0; j < IMPL_ANC_TW; j++) s.anc_tab[e][j] = 0.f;
    }
    __syncwarp();
  }
#endif
  if (rec) {  // tape: assemble EXACT H_exact(v*) (including s'' curvature), LU-factor, stream to rec
    impl_eval<true, true>(s, ncon, h, s.v, s.Mv_diff, s.jv_cur, s.r_t, s.h_diag, s.fcon, fg_p, fg_R, fg_hg0, lane);
    impl_hessian_full(s, ncon, world, grp, s.h_diag, s.H, nullptr, lane);
#ifdef DK_FREE_GYRO
#if DK_FREE_GYRO
    impl_hessian_fg(fg_p, fg_R, s.v, h, s.H, lane);
#endif
#endif
    impl_lu_factor(s.H, s.piv, lane);
    // Actuator clamp mask at final v*
    for (int i0 = 0; i0 < NV; i0 += 32) {
      const int i = i0 + lane;
      bool cl = false;
      if (i < NV && ACT_OF(i) >= 0) {
        const float flim = fminf(c_afrc[i], c_frclim[i]);
        const float araw = s.qacc0[i] - c_kq[i] * (s.q0_h[i] + h * s.v[i]) - c_kv[i] * s.v[i];
        cl = !(araw > -flim && araw < flim);
      }
      const unsigned bal = __ballot_sync(0xffffffffu, cl);
      if (lane == 0) __stcs(rec + OFF_CLAMP + (i0 >> 5), __uint_as_float(bal));
    }
    tape_put(rec + OFF_VSTAR, s.v, NV, NV, lane);
    tape_put(rec + OFF_LU, s.H, NV * NV, NV * NV, lane);
    for (int p = lane; p < IMPL_PIV_W; p += 32) {
      unsigned w4 = 0u;
      for (int k = 0; k < 4; k++) {
        const int idx = 4 * p + k;
        if (idx < NV) w4 |= ((unsigned)s.piv[idx]) << (8 * k);
      }
      __stcs(rec + OFF_PIV + p, __uint_as_float(w4));
    }
#if IMPL_BWD_UNROLL
    if (lane == 0) __stcs(rec + OFF_NHIST, __uint_as_float((unsigned)nhist));
#endif
    if (lane == 0) {
      const float nu = __int_as_float(s.min_nu_bits);
      const unsigned fl = (unsigned)(s.unsupported & 31)
                        | (nu < TAPE_SINGULAR_NU ? TAPE_SINGULAR : 0u)
                        | (nonconv ? TAPE_NONCONV : 0u)
                        | (any_reject ? TAPE_REFACT : 0u);
      const unsigned hd = (unsigned)ncon | ((unsigned)min(n_it, 255) << 24);
      __stcs(rec + OFF_HDR, __uint_as_float(hd));
      __stcs(rec + OFF_FLAGS, __uint_as_float(fl));
      __stcs(rec + OFF_MIN_NU, nu);
      __stcs(rec + OFF_RESERVED, 0.f);
    }
  }
  // Write output velocity v+ and integrate q+ = q0 (+) h v+
  for (int i = lane; i < NV; i += 32) { s.qvel[i] = s.v[i]; s.qacc[i] = (s.v[i] - s.v0[i]) / h; }
  __syncwarp();
  impl_integrate_pos(s.qpos, s.qpos, s.v, h, lane);
  PROF(11);
}
"""

# --------------------------------------------------------------------------- Adjoint CUDA device code

IMPL_ADJ_CONTACT_VJP = r"""
// ===========================================================================
// Implicit penalty contact analytic adjoint — contact VJP (before adj_contact_one)
// ===========================================================================

// Exact contact-law VJP of Psi_c = -h ( (n . Vl) f_n + (t1 . Vl) f_t1 + (t2 . Vl) f_t2 )
// Inputs:
//   Vv = J_c v0, Va = J_c v*, Vl = J_c lam, fr = [n, t1, t2], mu, d (margin-shifted con_dist), meff, S_anc (world anchor)
// Outputs:
//   Wv = dPsi/dVv, Wa = dPsi/dVa, Wl = dPsi/dVl, dbar = dPsi/dd, frbar[9] = dPsi/dfr
__device__ __forceinline__ void contact_impl_vjp(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                 float mu, int dim, float d, float meff, const float* S_anc,
                                                 float* Wv, float* Wa, float* Wl, float* dbar, float* frbar) {
  const float h = c_misc[0];
  const float* n = fr;
  const float* t1 = fr + 3;
  const float* t2 = fr + 6;
  const float dvx = Va[0] - Vv[0], dvy = Va[1] - Vv[1], dvz = Va[2] - Vv[2];
  const float dvn = n[0] * dvx + n[1] * dvy + n[2] * dvz;
  const float phi = -(d + IMPL_MSHIFT) - h * dvn;
  const float vn = dot3(n, Va), vt1 = dot3(t1, Va), vt2 = dot3(t2, Va);
  float sv, dsv, ddsv;
  impl_ramp2(phi, IMPL_DELTA, &sv, &dsv, &ddsv);
  const float cn = 2.f * IMPL_ZETA * sqrtf(IMPL_K * meff);
  const float fn_raw = IMPL_K * sv - cn * dsv * vn;
  if (!(fn_raw > 0.f)) {
    for (int k = 0; k < 3; k++) { Wv[k] = 0.f; Wa[k] = 0.f; Wl[k] = 0.f; }
    *dbar = 0.f;
    for (int k = 0; k < 9; k++) frbar[k] = 0.f;
    return;
  }
  const float fn = fn_raw;
  const float al = dot3(n, Vl), bl1 = dot3(t1, Vl), bl2 = dot3(t2, Vl);
  float ft1 = 0.f, ft2 = 0.f, dL1 = 0.f, dL2 = 0.f;
  float gvt1 = 0.f, gvt2 = 0.f, gs1 = 0.f, gs2 = 0.f;
  const float Lc = (dim >= 3 ? mu : 0.f) * fn;
  if (Lc > 1e-9f) {
#if IMPL_ANCHOR
    const float sp1 = dot3(t1, S_anc), sp2 = dot3(t2, S_anc);
    const float u1 = sp1 + h * vt1, u2 = sp2 + h * vt2;
    const float ct = 2.f * IMPL_ZETA * sqrtf(IMPL_KT * meff);
    const float ftr1 = -(IMPL_KT * u1 + ct * vt1), ftr2 = -(IMPL_KT * u2 + ct * vt2);
    const float fm = fmaxf(Lc, fmaxf(fabsf(ftr1), fabsf(ftr2)));
    const float iscl = 1.f / fm;
    const float ls = Lc * iscl, f1s = ftr1 * iscl, f2s = ftr2 * iscl;
    const float invds = rsqrtf(ls * ls + f1s * f1s + f2s * f2s);
    const float gi = ls * invds;
    const float ux = f1s * invds, uy = f2s * invds, u2n = ux * ux + uy * uy;
    ft1 = gi * ftr1; ft2 = gi * ftr2;
    dL1 = ux * u2n; dL2 = uy * u2n;
    // M_f = gi * (I - u u^T), acting on b_lam
    const float fdotb = ux * bl1 + uy * bl2;
    const float m1 = gi * (bl1 - ux * fdotb);
    const float m2 = gi * (bl2 - uy * fdotb);
    gvt1 = h * (IMPL_KT * h + ct) * m1;
    gvt2 = h * (IMPL_KT * h + ct) * m2;
    gs1 = h * IMPL_KT * m1;
    gs2 = h * IMPL_KT * m2;
#else
    const float w = sqrtf(vt1 * vt1 + vt2 * vt2 + IMPL_EPS * IMPL_EPS);
    const float invw = 1.f / w, invw3 = invw * invw * invw;
    ft1 = -Lc * vt1 * invw; ft2 = -Lc * vt2 * invw;
    dL1 = -vt1 * invw; dL2 = -vt2 * invw;
    const float vdotb = vt1 * bl1 + vt2 * bl2;
    gvt1 = h * Lc * (bl1 * invw - vt1 * vdotb * invw3);
    gvt2 = h * Lc * (bl2 * invw - vt2 * vdotb * invw3);
#endif
  }
  const float g_fn = -h * (al + mu * (bl1 * dL1 + bl2 * dL2));
  const float g_phi = g_fn * (IMPL_K * dsv - cn * ddsv * vn);
  const float g_vn = g_fn * (-cn * dsv);
  *dbar = -g_phi;
  for (int k = 0; k < 3; k++) {
    Wv[k] = h * g_phi * n[k];
    Wa[k] = (g_vn - h * g_phi) * n[k] + gvt1 * t1[k] + gvt2 * t2[k];
    Wl[k] = -h * (fn * n[k] + ft1 * t1[k] + ft2 * t2[k]);
    frbar[k] = -h * fn * Vl[k] + g_vn * Va[k] - h * g_phi * (Va[k] - Vv[k]);
    frbar[3 + k] = -h * ft1 * Vl[k] + gvt1 * Va[k] + gs1 * S_anc[k];
    frbar[6 + k] = -h * ft2 * Vl[k] + gvt2 * Va[k] + gs2 * S_anc[k];
  }
}
"""

IMPL_ADJ_SUBSTEP = r"""
// ===========================================================================
// Implicit penalty contact analytic adjoint — substep & IFT (after adj_contacts)
// ===========================================================================

// Compute out[NV] = M(q_pred) * lam using body poses s.Q, s.X (from adj_poses) and joint axes s.z (from adj_tree_down),
// plus c_armature * lam. Computes twists of lam directly into s.mF/s.mN (avoiding union UB aliasing with s.Pq/s.Pv).
// Automatically honors body_inertial / torso_mass / torso_inertia!
__device__ __noinline__ void impl_m_mul_lam(Adj& s, float* out, int lane) {
  LANE_BOUND(lane);
  if (lane == 0) for (int k = 0; k < 3; k++) s.mF[0][k] = s.mN[0][k] = 0.f;
  __syncwarp();
  for (int L = 1; L <= MAXD; L++) {
    for (int b = 1 + lane; b < NB; b += 32) {
      if (c_depth[b] == L) {
        const int p = c_parent[b];
        float r[3], wb[3], vb[3];
        for (int k = 0; k < 3; k++) r[k] = s.X[b][k] - s.X[p][k];
        const float sb = JT_OF(b) == JFREE ? 0.f : s.lam[c_dadr[b]];
        adj_twist(b, s.Q[b], s.z[b], r, s.mF[p], s.mN[p], s.lam, sb, wb, vb);
        for (int k = 0; k < 3; k++) { s.mF[b][k] = wb[k]; s.mN[b][k] = vb[k]; }
      }
    }
    __syncwarp();
  }
  for (int b = 1 + lane; b < NB; b += 32) {
    float ip[7], Jb[10], wl[3], vl[3], nb[3], fb[3];
    body_ipos(b, s.com, ip);
    body_inertia(b, s.Q[b], s.X[b], s.X[b], ip, Jb);
    for (int k = 0; k < 3; k++) { wl[k] = s.mF[b][k]; vl[k] = s.mN[b][k]; }
    apply_inertia(Jb, wl, vl, nb, fb);
    for (int k = 0; k < 3; k++) { s.mF[b][k] = fb[k]; s.mN[b][k] = nb[k]; }
  }
  __syncwarp();
  for (int L = MAXD - 1; L >= 1; L--) {
    for (int b = 1 + lane; b < NB; b += 32) {
      if (c_depth[b] == L && c_nchild[b] > 0) {
        const int nch = c_nchild[b];
        float fb[3], nb[3];
        for (int k = 0; k < 3; k++) { fb[k] = s.mF[b][k]; nb[k] = s.mN[b][k]; }
        for (int i = 0; i < nch; i++) {
          const int c = c_child[NCH * b + i];
          accumulate(s.X[b], s.X[c], s.mF[c], s.mN[c], fb, nb);
        }
        for (int k = 0; k < 3; k++) { s.mF[b][k] = fb[k]; s.mN[b][k] = nb[k]; }
      }
    }
    __syncwarp();
  }
  for (int b = 1 + lane; b < NB; b += 32) torques(b, s.Q[b], s.mF[b], s.mN[b], out);
  __syncwarp();
  for (int i = lane; i < NV; i += 32) out[i] += c_armature[i] * s.lam[i];
  __syncwarp();
}

// Stage C integrator VJP: q+ = q0 (+) h * v* -> direct cotangent q0_dir (added to final qbar) and vstar_bar
__device__ __forceinline__ void adj_integrator_impl(Adj& s, int lane) {
  const float h = c_misc[0];
  for (int i = lane; i < NQ; i += 32) s.q0_bar_dir[i] = s.qbar[i];
  for (int i = lane; i < NV; i += 32) s.vstar_bar[i] = s.vbar[i];
  __syncwarp();
  for (int b = 1 + lane; b < NB; b += 32) {
    const int qa = c_qadr[b], d0 = c_dadr[b];
    if (JT_OF(b) == JFREE) {
      for (int k = 0; k < 3; k++) s.vstar_bar[d0 + k] += h * s.qbar[qa + k];
      float qb[4], wb[3];
      quat_integrate_vjp(s.q0_impl + qa + 3, s.vstar + d0 + 3, h, s.qbar + qa + 3, qb, wb);
      for (int k = 0; k < 4; k++) s.q0_bar_dir[qa + 3 + k] = qb[k];
      for (int k = 0; k < 3; k++) s.vstar_bar[d0 + 3 + k] += wb[k];
    } else {
      s.vstar_bar[d0] += h * s.qbar[qa];
    }
  }
  __syncwarp();
}

// Load taped LU factor + pivots and solve H_exact(v*)^T lam = vstar_bar
__device__ __noinline__ void adj_solves_impl(Adj& s, const float* rec, int lane) {
  LANE_BOUND(lane);
  for (int e = lane; e < NV * NV; e += 32) s.L_lu[e] = __ldcs(rec + OFF_LU + e);
  for (int p = lane; p < IMPL_PIV_W; p += 32) {
    const unsigned w4 = __float_as_uint(__ldcs(rec + OFF_PIV + p));
    for (int k = 0; k < 4; k++) {
      const int idx = 4 * p + k;
      if (idx < NV) s.piv[idx] = (unsigned char)((w4 >> (8 * k)) & 255u);
    }
  }
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.vstar_bar[i];
  __syncwarp();
  impl_lu_solve_t(s.L_lu, s.piv, s.lam, lane);
}

// Compute exact diagonal M_ii at q_pred for joint-limit c_lim = 2 sqrt(k_lim M_ii) in adj_compose_impl
__device__ __noinline__ void impl_diag_m(Adj& s, float* mdiag, int lane) {
  LANE_BOUND(lane);
  for (int b = 1 + lane; b < NB; b += 32) {
    const int rt = c_root[b];
    float ip[7], Jb[10];
    body_ipos(b, s.com, ip);
    body_inertia(b, s.Q[b], s.X[b], s.X[rt], ip, Jb);
    for (int k = 0; k < 10; k++) s.mJ[b][k] = Jb[k];
  }
  __syncwarp();
  for (int L = MAXD - 1; L >= 1; L--) {
    for (int b = 1 + lane; b < NB; b += 32) {
      if (c_depth[b] == L && c_nchild[b] > 0) {
        for (int i = 0; i < c_nchild[b]; i++) {
          const int c = c_child[NCH * b + i];
          for (int k = 0; k < 10; k++) s.mJ[b][k] += s.mJ[c][k];
        }
      }
    }
    __syncwarp();
  }
  for (int b = 1 + lane; b < NB; b += 32) {
    const int rt = c_root[b];
    if (JT_OF(b) != JFREE) {
      float sw[3], sv[3], n[3], f[3];
      const int j = c_dadr[b];
      dof_motion(b, 0, s.Q[b], s.X[b], s.X[rt], sw, sv);
      apply_inertia(s.mJ[b], sw, sv, n, f);
      mdiag[j] = dot3(sw, n) + dot3(sv, f) + c_armature[j];
    } else {
      const int r0 = c_dadr[b];
      for (int t = 0; t < 6; t++) {
        float sw[3], sv[3], n[3], f[3];
        dof_motion(b, t, s.Q[b], s.X[b], s.X[b], sw, sv);
        apply_inertia(s.mJ[b], sw, sv, n, f);
        mdiag[r0 + t] = dot3(sw, n) + dot3(sv, f) + c_armature[r0 + t];
      }
    }
  }
  __syncwarp();
}

// Stage A8 compose for implicit contact:
//   - Direct actuator/spring/limit cotangents at q0 + h*v* into ubar and q0_bar_dir
//   - Direct mass term M(q_pred)*lam - Pv into vbar
//   - Pullback of -Pq (tangent cotangent of q_pred) through q_pred = q0 (+) h*v0 into qbar and vbar
__device__ void adj_compose_impl(Adj& s, const float* mdiag, int lane) {
  const float h = c_misc[0];
  // 1. Direct terms on u, q0 (hinge/slide actuators, springs, limits)
  for (int i = lane; i < NV; i += 32) {
    const float hlam = h * s.lam[i];
    const int a = ACT_OF(i);
    if (a >= 0 && !((s.clamp[i >> 5] >> (i & 31)) & 1u)) {
      if (!((s.uclamp[i >> 5] >> (i & 31)) & 1u)) s.ubar[a] += c_kp[i] * hlam;
      s.q0_bar_dir[DQADR(i)] -= c_kq[i] * hlam;
    }
#if IMPL_HAS_SPRING
    if (c_stiff[i] > 0.f) s.q0_bar_dir[DQADR(i)] -= c_stiff[i] * hlam;
#endif
    if (c_jlim[i] != 0.f) {
      const int qa = DQADR(i);
      const float qi = s.q0_impl[qa] + h * s.vstar[i];
      float dmin, dmax;
      limit_dists(i, qi, &dmin, &dmax);
      const float cl = 2.f * sqrtf(IMPL_KLIM * fmaxf(mdiag[i], 1e-12f));
      for (int side = 0; side < 2; side++) {
        const float sgn = side == 0 ? 1.f : -1.f;
        const float lphi = side == 0 ? -dmin : -dmax;
        float ls, lds, ldds;
        impl_ramp2(lphi, IMPL_DLIM, &ls, &lds, &ldds);
        if (lds > 0.f) {
          const float lfn = IMPL_KLIM * ls + cl * lds * (-sgn * s.vstar[i]);
          if (lfn > 0.f) {
            // d(sgn * lfn)/dq0 = -k_lim * lds + sgn * cl * ldds * vstar
            s.q0_bar_dir[qa] += hlam * (-IMPL_KLIM * lds + sgn * cl * ldds * s.vstar[i]);
          }
        }
      }
    }
  }
  __syncwarp();
#ifdef DK_FREE_GYRO
#if DK_FREE_GYRO
  // Adjust RNE cotangents from explicit h*g(R_pred, v0) to implicit h*g(R_pred, v*)
  for (int f = lane; f < NFG; f += 32) {
    const int d0 = c_fg_dof[f], qa = c_fg_qadr[f];
    float p[10], R[9], G0[18];
    fg_row(f, FG_COM(s), p);
    fg_rot(s.q + qa + 3, R);
    fg_hg(p, s.v + d0 + 3, R, h, G0);
    for (int j = 0; j < 3; j++) {
      float acc = 0.f;
      for (int i = 0; i < 6; i++) acc += G0[3 * i + j] * s.lam[d0 + i];
      s.Pv[d0 + 3 + j] -= acc;
    }
    const float m = p[0], sv[3] = {p[1], p[2], p[3]};
    float u[3], ac0[3], acs[3], da[3], c1[3], dq[3];
    for (int k = 0; k < 3; k++) u[k] = R[k] * s.lam[d0] + R[3 + k] * s.lam[d0 + 1] + R[6 + k] * s.lam[d0 + 2];
    cross(s.v + d0 + 3, sv, c1); cross(s.v + d0 + 3, c1, ac0);
    cross(s.vstar + d0 + 3, sv, c1); cross(s.vstar + d0 + 3, c1, acs);
    for (int k = 0; k < 3; k++) da[k] = acs[k] - ac0[k];
    cross(da, u, dq);
    const float hm = h * m;
    for (int k = 0; k < 3; k++) s.Pq[d0 + 3 + k] += hm * dq[k];
  }
  __syncwarp();
#endif
#endif
  // 2. Direct v0 cotangent: M(q_pred)*lam - Pv
  for (int i = lane; i < NV; i += 32) s.vbar[i] = s.Mlam[i] - s.Pv[i];
  for (int i = lane; i < NQ; i += 32) s.qbar[i] = s.q0_bar_dir[i];
  __syncwarp();
  // 3. Pull back tangent cotangent (-s.Pq) of q_pred through q_pred = q0 (+) h*v0
  for (int b = 1 + lane; b < NB; b += 32) {
    const int qa = c_qadr[b], d0 = c_dadr[b];
    if (JT_OF(b) != JFREE) {
      const float gq = -s.Pq[d0];
      s.qbar[qa] += gq;
      s.vbar[d0] += h * gq;
    } else {
      for (int k = 0; k < 3; k++) {
        const float gq = -s.Pq[d0 + k];
        s.qbar[qa + k] += gq;
        s.vbar[d0 + k] += h * gq;
      }
      // Convert body-tangent cotangent (-Pq_rot) at q_pred into quaternion cotangent g_qp = 2 * q_pred * (0, -Pq_rot)
      float g[4] = {0.f, -s.Pq[d0 + 3], -s.Pq[d0 + 4], -s.Pq[d0 + 5]}, gqp[4], dq0[4], dv0[3];
      qmul(s.q + qa + 3, g, gqp);
      for (int k = 0; k < 4; k++) gqp[k] *= 2.f;
      quat_integrate_vjp(s.q0_impl + qa + 3, s.v + d0 + 3, h, gqp, dq0, dv0);
      for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] += dq0[k];
      for (int k = 0; k < 3; k++) s.vbar[d0 + 3 + k] += dv0[k];
    }
  }
  __syncwarp();
}

// One implicit substep's VJP (IFT): exact derivative of the fixed-point map at v*
__device__ void adj_substep_impl(Adj& s, const float* rec, int lane, float* dbg, const float* ctrl) {
  (void)dbg; (void)ctrl;
  const float h = c_misc[0], inv_h = 1.f / h;
  // A0: Load tape record
  for (int i = lane; i < NQ; i += 32) s.q0_impl[i] = __ldcs(rec + OFF_QPOS + i);
  for (int i = lane; i < NV; i += 32) {
    const float v0 = __ldcs(rec + OFF_QVEL + i);
    const float vs = __ldcs(rec + OFF_VSTAR + i);
    s.v[i] = v0; s.vstar[i] = vs;
    s.a[i] = (vs - v0) * inv_h;  // effective acceleration for single-channel RNE
    s.at[i] = 0.f; s.ny[i] = 0.f;
  }
  if (lane < (NV + 31) / 32) {
    s.clamp[lane] = __float_as_uint(__ldcs(rec + OFF_CLAMP + lane));
    s.kvoff[lane] = __float_as_uint(__ldcs(rec + OFF_KVOFF + lane));
    s.uclamp[lane] = __float_as_uint(__ldcs(rec + OFF_UCLAMP + lane));
  }
  for (int i = lane; i < MAXCON; i += 32) {
    s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
    s.con_meff[i] = __ldcs(rec + OFF_MEFF + i);
    s.con_anc_S[i][0] = __ldcs(rec + OFF_ANCS + 3 * i + 0);
    s.con_anc_S[i][1] = __ldcs(rec + OFF_ANCS + 3 * i + 1);
    s.con_anc_S[i][2] = __ldcs(rec + OFF_ANCS + 3 * i + 2);
  }
  if (lane == 0) {
    const unsigned hd = __float_as_uint(__ldcs(rec + OFF_HDR));
    s.hdr = (int)hd;
    s.flags |= (int)__float_as_uint(__ldcs(rec + OFF_FLAGS));
  }
  __syncwarp();
  APROF(APROF_RECORD);
  // Build q_pred = q0 (+) h * v0 into s.q for adj_poses & contact replay
  impl_integrate_pos(s.q, s.q0_impl, s.v, h, lane);
  // A1: Stage C integrator VJP (q+ = q0 (+) h * v*)
  adj_integrator_impl(s, lane);
  APROF(APROF_INTEGRATOR);
  // A2: Exact IFT transposed solve H_exact(v*)^T lam = vstar_bar
  adj_solves_impl(s, rec, lane);
  for (int i = lane; i < NV; i += 32) s.hlam[i] = h * s.lam[i];
  __syncwarp();
  APROF(APROF_SOLVE_H);
  // A3: Poses and channel-1 kinematics at (q_pred, v0, a = (v* - v0)/h)
  adj_poses(s, lane);
  APROF(APROF_POSES);
  // A4: Single-channel RNE tree_down with seed h*lam (ny = 0)
  adj_tree_down(s, s.hlam, s.ny, lane);
  APROF(APROF_TREE_DOWN);
  // Compute M(q_pred) * lam (reusing s.Wl, s.Vl) and diag(M) for joint limits
  impl_m_mul_lam(s, s.Mlam, lane);
  float mdiag_loc = 0.f;  // stored in s.mdiag
  (void)mdiag_loc;
  impl_diag_m(s, s.mdiag, lane);
  // A5/A6: Contacts (bind s.a = v* during adj_contacts so Vv = J v0, Va = J v*, Vl = J lam!)
  for (int i = lane; i < NV; i += 32) s.a[i] = s.vstar[i];
  __syncwarp();
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
  adj_contacts<false>(s, lane, nullptr);
#endif
  // Restore s.a = (v* - v0)/h for adj_tree_up!
  for (int i = lane; i < NV; i += 32) s.a[i] = (s.vstar[i] - s.v[i]) * inv_h;
  __syncwarp();
  // A7: Single-channel RNE tree_up (seed h*lam, ny = 0)
  adj_tree_up(s, s.hlam, s.ny, lane);
  APROF(APROF_TREE_UP);
  // A8: Compose direct actuator/limit/mass terms and pull back q_pred -> (q0, v0)
  adj_compose_impl(s, s.mdiag, lane);
  APROF(APROF_COMPOSE);
}
"""


# --------------------------------------------------------------------------- Source transformation helpers

def _replace_block(src, start_anchor, end_anchor, replacement, what):
    """Replace from start_anchor (inclusive) up to end_anchor (exclusive)."""
    if src.count(start_anchor) != 1:
        raise RuntimeError(f"forest_engine.implicit: start anchor for {what} found {src.count(start_anchor)} times")
    i = src.index(start_anchor)
    j = src.find(end_anchor, i)
    if j < 0:
        raise RuntimeError(f"forest_engine.implicit: end anchor for {what} not found after start")
    return src[:i] + replacement + src[j:]


SIM_EXTRA = (
    "  float q0_save[NQ];  // (implicit) save q0 across q_pred kinematics in fused k_substep\n"
    "  float anc_tab[MAXCON][IMPL_ANC_TW], con_anc_S[MAXCON][3], con_sproj[MAXCON][2];  // (implicit)\n"
    "  float con_ploc[MAXCON][3], con_qref[MAXCON][4];  // (implicit: body-local anchor coords & frame)\n"
    "  float con_meff[MAXCON], phi_tilde[MAXCON], con_cn[MAXCON], con_ct[MAXCON];\n"
    "  float H[NV * NV], v0[NV], v[NV], q0_h[NV], Mv_diff[NV], r[NV], h_diag[NV], h_spd[NV], dn[NV], dv[NV], Mdv[NV];\n"
    "  float v_t[NV], Mv_t[NV], r_t[NV];\n"
    "  float jv_cur[MAXCON][3], jv_t[MAXCON][3], fcon[MAXCON][3], fcon_t[MAXCON][3];\n"
    "  unsigned char piv[NV];\n"
)

HAND_EXTRA = (
    "  float anc_tab[MAXCON][IMPL_ANC_TW], con_anc_S[MAXCON][3], con_sproj[MAXCON][2];  // (implicit)\n"
    "  float con_ploc[MAXCON][3], con_qref[MAXCON][4];  // (implicit: body-local anchor coords & frame)\n"
    "  float con_meff[MAXCON], phi_tilde[MAXCON];\n"
)

SIMP_EXTRA = (
    "  float q0_save[NQ];  // (implicit)\n"
    "  float (*anc_tab)[IMPL_ANC_TW], (*con_anc_S)[3], (*con_sproj)[2];  // (implicit) in Hand\n"
    "  float (*con_ploc)[3], (*con_qref)[4];  // (implicit) in Hand\n"
    "  float *con_meff, *phi_tilde;\n"
)

SIMNT_REPL = r"""template <int NC, int NR>
struct SimNT {  // (implicit) compact substep_post state: no efc_* arrays!
  float M[NTRI];
#if IMPL_COUPLE == 2
  float H[NV * NV];
#else
  union { float H[NV * NV]; float L[NTRI]; };
#endif
  float qacc[NV], v0[NV], v[NV], q0_h[NV], Mv_diff[NV], r[NV], h_diag[NV], h_spd[NV], dn[NV], dv[NV], Mdv[NV];
  float v_t[NV], Mv_t[NV], r_t[NV], tmp[NV];
  float phi_tilde[NC], con_meff[NC], con_cn[NC], con_ct[NC], con_sproj[NC][2];
  float jv_cur[NC][3], jv_t[NC][3], fcon[NC][3];
#if IMPL_COUPLE == 1
  float fcon_t[NC][3];
#endif
  float con_C[NC][6];
  union {
    float con_dot[NC][CD];
    alignas(16) float cbuf[CHOL_CB];
  };
  unsigned char piv[NV];
  int ncon, nefc, unsupported, min_nu_bits, nefc_dof;
  unsigned char con_dim[NC], con_nd[NC];
  float *qpos, *qvel;
  const float *qsm, *qacc0, *con_mu, *dampw, *com;
  float musw;
  const int* con_pair;
  const float (*con_J)[CD][KDOF];
  const unsigned char (*con_dof)[KDOF];
  const unsigned long long* con_mask;
  const unsigned* kvoff;
  const float (*con_pos)[3], (*con_frame)[9], (*con_ploc)[3], (*con_qref)[4];
  float (*anc_tab)[IMPL_ANC_TW];
  float (*oforce)[3];
#ifdef DK_PROFILE
  long long prof[NPROF], prof_t, prof_u;
#endif
};
"""

ADJ_EXTRA = (
    "  float q0_impl[NQ], vstar[NV], q0_bar_dir[NQ], vstar_bar[NV], hlam[NV], Mlam[NV], mdiag[NV];  // (implicit)\n"
    "  float L_lu[NV * NV], mF[NB][3], mN[NB][3], mJ[NB][10];\n"
    "  float con_meff[MAXCON], con_anc_S[MAXCON][3];\n"
    "  unsigned char piv[NV];\n"
)


PRE_START_NEW = r"""  if (rec) {  // tape: the substep's input state (q0, v0 BEFORE integrating to q_pred)
    tape_put(rec + OFF_QPOS, s.qpos, NQ, NQ, lane);
    tape_put(rec + OFF_QVEL, s.qvel, NV, NV, lane);
  }
  for (int i = lane; i < NQ; i += 32) s.q0_save[i] = s.qpos[i];
  __syncwarp();
  impl_integrate_pos(s.qpos, s.qpos, s.qvel, h, lane);  // (implicit) kinematics, M, bias, collision at q_pred = q0 (+) h v0
"""

PRE_SMOOTH_NEW = r"""  for (int i0 = 0; i0 < NV; i0 += 32) {  // (implicit) qsm stays f_bias; qacc0 holds kp * clamp(ctrl)
    const int i = i0 + lane;
    bool uclamp = false;
    if (i < NV) {
      float ut = 0.f;
      const int a = ACT_OF(i);
      if (a >= 0) {
        const float u = fminf(fmaxf(ctrl[a], c_ctrlr[2 * i]), c_ctrlr[2 * i + 1]);
        uclamp = u != ctrl[a];
        ut = c_kp[i] * u;
      }
      s.qacc0[i] = ut;
    }
    const unsigned ubal = __ballot_sync(0xffffffffu, uclamp);
    if (lane == 0) s.kvoff[i0 >> 5] = ubal;
    if (rec && lane == 0) {
      __stcs(rec + OFF_KVOFF + (i0 >> 5), __uint_as_float(ubal));
      __stcs(rec + OFF_UCLAMP + (i0 >> 5), __uint_as_float(ubal));
    }
  }
  PROF(0);
  PROF(1);
  }

  }  // PHASE != 1
"""

PRE_ROWS_NEW = r"""  // (implicit) exact per-contact effective mass m_eff = 1/(J_n M^-1 J_n^T), linearized phi_tilde, friction anchors
  if (ncon > 0) {
    impl_tree_inv_m(s.M, s.L, lane);
    impl_contact_meff(s, ncon, lane);
    con_jv(s, s.qvel, lane);
    for (int c = lane; c < ncon; c += 32)
      s.phi_tilde[c] = -(s.con_dist[c] + IMPL_MSHIFT) + h * s.con_dot[c][0];
    impl_anchor_lookup(s, ncon, lane);
  }
  if (lane == 0) { s.nefc = 0; s.nefc_dof = 0; }
  __syncwarp();
  PROF(4);
  if (rec) {  // tape: contact table, m_eff, and world anchor vectors S
    for (int i = lane; i < MAXCON; i += 32) {
      const unsigned e = i < ncon ? (unsigned)s.con_pair[i] | (unsigned)s.con_slot[i] << 16 : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e));
      __stcs(rec + OFF_MEFF + i, i < ncon ? s.con_meff[i] : 0.f);
      __stcs(rec + OFF_ANCS + 3 * i + 0, i < ncon ? s.con_anc_S[i][0] : 0.f);
      __stcs(rec + OFF_ANCS + 3 * i + 1, i < ncon ? s.con_anc_S[i][1] : 0.f);
      __stcs(rec + OFF_ANCS + 3 * i + 2, i < ncon ? s.con_anc_S[i][2] : 0.f);
    }
  }
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = s.q0_save[i];  // restore q0 for fused substep_post
  __syncwarp();
  }  // warp 1 (or the only warp)
}
"""

SUBSTEP_POST_WRAP = r"""template <class S>
__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {
  substep_post_impl(s, iterations, lane, niter_out, rec);
}

"""


def apply_engine(src, m, icfg, max_contacts=None):
    """Transform forest_engine's combined device source (adjoint.cuda_source) for implicit penalty contact."""
    from nablaengine.forest_engine import step
    mc = max_contacts or step.maxcon(m)
    # 1. Replace tape header defines (REC_WORDS .. TAPE_CON_NONE) with implicit tape header
    i_t = src.index("#define REC_WORDS ")
    j_t = src.index("#define TAPE_CON_NONE ", i_t)
    j_t = src.index("\n", j_t) + 1
    src = src[:i_t] + tape_header(m, mc, icfg) + src[j_t:]

    # 2. Prepend implicit #defines
    src = _defines(m, mc, icfg) + src

    # 3. Ensure con_C has 6 scalars in struct Sim
    src = _patch.sub(src, "float con_C[MAXCON][CC];", "float con_C[MAXCON][6];  // (implicit: 6 scalars)",
                     what="Sim::con_C")

    # 4. Augment struct Sim, SimNT, Hand, SimP
    src = _patch.sub(src, "  float (*oforce)[3];  // null, or con_fo\n",
                     "  float (*oforce)[3];  // null, or con_fo\n" + SIM_EXTRA, what="Sim extra")
    src = _replace_block(src, "template <int NC, int NR>\nstruct SimNT {",
                         "typedef SimNT<SPLIT_NCON, SPLIT_NEFC> SimN;", SIMNT_REPL, "SimNT")
    src = _patch.sub(src, "  float con_force[MAXCON][3];  // the last substep's contact forces in the contact frames (substep_post)\n",
                     "  float con_force[MAXCON][3];  // the last substep's contact forces in the contact frames (substep_post)\n"
                     + HAND_EXTRA, what="Hand extra")
    src = _patch.sub(src, "  float *con_dist, (*con_pos)[3], (*con_frame)[9];  // in Hand\n",
                     "  float *con_dist, (*con_pos)[3], (*con_frame)[9];  // in Hand\n" + SIMP_EXTRA, what="SimP extra")

    # 5. Inject IMPL_DEVICE right before template <int PHASE = 0, class S>\n__device__ void substep_pre
    src = _patch.sub(src, "template <int PHASE = 0, class S>\n__device__ void substep_pre(",
                     IMPL_DEVICE + "\ntemplate <int PHASE = 0, class S>\n__device__ void substep_pre(",
                     what="IMPL_DEVICE insert")

    # 6. Patch substep_pre: integrate q_pred at start, keep f_bias in qsm & kp*clamp(u) in qacc0, replace efc rows with m_eff + anchors
    src = _patch.sub(
        src,
        "  if (rec) {  // tape: the substep's input state\n"
        "    tape_put(rec + OFF_QPOS, s.qpos, NQ, NQ, lane);\n"
        "    tape_put(rec + OFF_QVEL, s.qvel, NV, NV, lane);\n"
        "  }\n",
        PRE_START_NEW,
        what="substep_pre q_pred",
    )
    src = _replace_block(
        src,
        "  for (int i0 = 0; i0 < NV; i0 += 32) {  // qfrc_smooth = clamped actuator force - bias\n",
        "\n  {\n  // collision\n",
        PRE_SMOOTH_NEW,
        "substep_pre smooth block",
    )
    _rows_end = "\n#ifndef DK_FREE_GYRO\n" if "\n#ifndef DK_FREE_GYRO\n" in src else "\ntemplate <bool NARROW> struct ZWord"
    src = _replace_block(
        src,
        "  // constraint rows: dof frictionloss rows (dof order)",
        _rows_end,
        PRE_ROWS_NEW,
        "substep_pre rows block",
    )

    # 7. Inject IMPL_POST_DEVICE (after free_gyro's _defs) and replace substep_post body with substep_post_impl
    src = _replace_block(
        src,
        "template <class S>\n__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {\n",
        "template <class S>\n__device__ __forceinline__ void substep(",
        IMPL_POST_DEVICE + "\n" + SUBSTEP_POST_WRAP,
        "substep_post",
    )

    # 8. Patch Adj struct and inject IMPL_ADJ_CONTACT_VJP (before adj_contact_one) and IMPL_ADJ_SUBSTEP (after adj_contacts)
    src = _patch.sub(src, "  unsigned con[MAXCON];  // the record's contact table: pair | slot << 16\n",
                     "  unsigned con[MAXCON];  // the record's contact table: pair | slot << 16\n" + ADJ_EXTRA,
                     what="Adj extra")
    src = _patch.sub(src, "__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {\n",
                     IMPL_ADJ_CONTACT_VJP + "\n__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {\n",
                     what="IMPL_ADJ_CONTACT_VJP insert")
    src = _patch.sub(src, "__global__ void k_adjoint(",
                     IMPL_ADJ_SUBSTEP + "\n__global__ void k_adjoint(",
                     what="IMPL_ADJ_SUBSTEP insert")

    # 9. Patch adj_contact_one: swap contact_psi_vjp -> contact_impl_vjp (and skip MuJoCo impedance call)
    psi_call = "  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
    psi_call4 = (
        "  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4, Ov, Oa, Ol,\n"
        "                  dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n"
    )
    impl_call = (
        "  contact_impl_vjp(Vv, Va, Vl, fr, mu, dim, d, s.con_meff[c], s.con_anc_S[c], Wv, Wa, Wl, cot, cot + 4);\n"
    )
    if psi_call4 in src:
        src = _patch.sub(src, psi_call4,
                         impl_call + "  for (int t = 0; t < 3; t++) AWv[t] = AWa[t] = AWl[t] = 0.f;\n",
                         what="adj_contact_one psi4")
    if psi_call in src:
        src = _patch.sub(src, psi_call, impl_call, what="adj_contact_one psi3")
    # In adj_contacts (and cyp_pre if DK_CY_POOL=1), mark every valid contact active (zone = 1u)
    zone_old = (
        "    unsigned zone = 0u;\n"
        "    if (use && r0x < NEFC) {\n"
        "      const int nr = min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0x), w = r0x >> 5;\n"
        "      unsigned long long zz = s.zone[w];\n"
        "      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;\n"
        "      zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);\n"
        "    }\n"
    )
    zone_new = "    const unsigned zone = use ? 1u : 0u;  // (implicit: all contacts smooth)\n"
    if zone_old in src:
        src = src.replace(zone_old, zone_new)
    else:
        while "    unsigned zone = 0u;\n" in src:
            i_z = src.index("    unsigned zone = 0u;\n")
            j_z = src.find("    bool bad = false;\n", i_z)
            j_z2 = src.find("    const bool mine =", i_z)
            j_end = min(x for x in (j_z, j_z2) if x >= 0)
            src = src[:i_z] + zone_new + src[j_end:]

    # Patch cyp_pre (DK_CY_POOL=1) if present: integrate q_pred = q0 (+) h*v0 and skip OFF_QACC/OFF_ZONE
    cyp_old = (
        "  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);\n"
        "  for (int i = lane; i < NV; i += 32) { s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = __ldcs(rec + OFF_QACC + i); }\n"
        "  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));\n"
    )
    cyp_new = (
        "  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);\n"
        "  for (int i = lane; i < NV; i += 32) { s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = 0.f; }\n"
        "  __syncwarp();\n"
        "  impl_integrate_pos(s.q, s.q, s.v, c_misc[0], lane);  // (implicit: q_pred)\n"
    )
    if cyp_old in src:
        src = src.replace(cyp_old, cyp_new)

    # 10. Redirect adj_substep -> adj_substep_impl
    src = _patch.sub(
        src,
        "    adj_substep(s, tape + r * REC_WORDS, lane, dbg ? dbg + r * DBG_WORDS : nullptr,\n"
        "                ctrl ? ctrl + (size_t)w * NU : nullptr);\n",
        "    adj_substep_impl(s, tape + r * REC_WORDS, lane, dbg ? dbg + r * DBG_WORDS : nullptr,\n"
        "                     ctrl ? ctrl + (size_t)w * NU : nullptr);\n",
        what="k_adjoint call",
    )
    return src


def apply_host(host_kernel, icfg):
    """Transform forest_engine.host.KERNEL for implicit contact: warm anchor table load/store, SimP/SimN Hand pointers,
    true distance in ocon, and ncon-bucketed DK_SPLIT_ORDER."""
    t = host_kernel
    # 1. k_substep: load/store anchor table in warm
    t = _patch.sub(
        t,
        "  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NV + i]; }\n",
        "  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NWARM + i]; }\n"
        "#if IMPL_ANCHOR\n"
        "  for (int i = lane; i < IMPL_ANC_W; i += 32) (&s.anc_tab[0][0])[i] = warm[(size_t)w * NWARM + NV + i];\n"
        "#endif\n",
        what="k_substep warm load",
    )
    t = _patch.sub(
        t,
        "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NV + i] = s.qacc[i]; }\n",
        "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NWARM + i] = s.qacc[i]; }\n"
        "#if IMPL_ANCHOR\n"
        "  for (int i = lane; i < IMPL_ANC_W; i += 32) owarm[(size_t)w * NWARM + NV + i] = (&s.anc_tab[0][0])[i];\n"
        "#endif\n",
        what="k_substep warm store",
    )
    # 2. pre_world: wire Hand pointers for anchors / meff / phi_tilde
    t = _patch.sub(
        t,
        "    s.M = g.M; s.con_dist = g.con_dist; s.con_pos = g.con_pos; s.con_frame = g.con_frame;\n",
        "    s.M = g.M; s.con_dist = g.con_dist; s.con_pos = g.con_pos; s.con_frame = g.con_frame;\n"
        "    s.anc_tab = g.anc_tab; s.con_anc_S = g.con_anc_S; s.con_sproj = g.con_sproj;\n"
        "    s.con_ploc = g.con_ploc; s.con_qref = g.con_qref;\n"
        "    s.con_meff = g.con_meff; s.phi_tilde = g.phi_tilde;\n",
        what="pre_world Hand ptrs",
    )
    # 3. post_world_on: compact SimN_impl load (no efc_* copies!) + implicit per-contact fields + warm anchor store
    post_old = (
        "  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NV + i];\n"
        "  for (int i = lane; i < NTRI; i += 32) s.M[i] = g.M[i];\n"
        "  for (int r = lane; r < nefc; r += 32) {\n"
        "    s.efc_kind[r] = g.efc_kind[r]; s.efc_a[r] = g.efc_a[r]; s.efc_b[r] = g.efc_b[r]; s.efc_D[r] = g.efc_D[r];\n"
        "  }\n"
        "  for (int c = lane; c < ncon; c += 32) {\n"
        "    s.con_dim[c] = g.con_dim[c]; s.con_row[c] = g.con_row[c]; s.con_nrow[c] = g.con_nrow[c]; s.con_nd[c] = g.con_nd[c];\n"
        "  }\n"
        "  if (lane == 0) {\n"
        "    s.ncon = g.ncon; s.nefc = nefc; s.nefc_dof = g.nefc_dof; s.unsupported = g.unsupported;\n"
        "    s.min_nu_bits = g.min_nu_bits;\n"
        "    s.qpos = q; s.qvel = v; s.qsm = g.qsm; s.qacc0 = g.qacc0; s.con_mu = g.con_mu; s.efc_aref = g.efc_aref;\n"
        "    s.con_pair = g.con_pair; s.con_J = g.con_J; s.con_dof = g.con_dof; s.con_mask = g.con_mask;\n"
        "    s.kvoff = g.kvoff;\n"
    )
    post_new = (
        "  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NWARM + i];\n"
        "  for (int i = lane; i < NTRI; i += 32) s.M[i] = g.M[i];\n"
        "  for (int c = lane; c < ncon; c += 32) {\n"
        "    s.con_dim[c] = g.con_dim[c]; s.con_nd[c] = g.con_nd[c];\n"
        "    s.phi_tilde[c] = g.phi_tilde[c]; s.con_meff[c] = g.con_meff[c];\n"
        "    s.con_sproj[c][0] = g.con_sproj[c][0]; s.con_sproj[c][1] = g.con_sproj[c][1];\n"
        "  }\n"
        "  if (lane == 0) {\n"
        "    s.ncon = g.ncon; s.nefc = nefc; s.nefc_dof = g.nefc_dof; s.unsupported = g.unsupported;\n"
        "    s.min_nu_bits = g.min_nu_bits;\n"
        "    s.qpos = q; s.qvel = v; s.qsm = g.qsm; s.qacc0 = g.qacc0; s.con_mu = g.con_mu;\n"
        "    s.con_pair = g.con_pair; s.con_J = g.con_J; s.con_dof = g.con_dof; s.con_mask = g.con_mask;\n"
        "    s.kvoff = g.kvoff; s.con_pos = g.con_pos; s.con_frame = g.con_frame;\n"
        "    s.con_ploc = g.con_ploc; s.con_qref = g.con_qref;\n"
        "    s.anc_tab = const_cast<Hand&>(g).anc_tab;\n"
    )
    t = _patch.sub(t, post_old, post_new, what="post_world_on load")
    t = _patch.sub(
        t,
        "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NV + i] = s.qacc[i];\n",
        "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NWARM + i] = s.qacc[i];\n"
        "#if IMPL_ANCHOR\n"
        "  if (k == nsub - 1)\n"
        "    for (int i = lane; i < IMPL_ANC_W; i += 32) owarm[(size_t)w * NWARM + NV + i] = (&s.anc_tab[0][0])[i];\n"
        "#endif\n",
        what="post_world_on warm store",
    )
    # 4. dk_forward_split: CUDA-graph-safe kernel to copy input anchor table from warm into Hand::anc_tab before substep 0
    anc_kern = (
        "#if IMPL_ANCHOR\n"
        "__global__ void k_impl_load_anc(int nw, const float* warm, Hand* hand) {\n"
        "  const int w = blockIdx.x, lane = threadIdx.x;\n"
        "  if (w >= nw) return;\n"
        "  float* dst = &hand[w].anc_tab[0][0];\n"
        "  const float* src = warm + (size_t)w * NWARM + NV;\n"
        "  for (int i = lane; i < IMPL_ANC_W; i += 32) dst[i] = src[i];\n"
        "}\n"
        "#endif\n"
    )
    t = _patch.sub(
        t,
        "__global__ void SPLIT_PRE_BOUNDS k_pre(",
        anc_kern + "\n__global__ void SPLIT_PRE_BOUNDS k_pre(",
        what="k_impl_load_anc def",
    )
    split_load = (
        "#if IMPL_ANCHOR\n"
        "  k_impl_load_anc<<<nw, 32, 0, st>>>(nw, warm, hand);\n"
        "#endif\n"
    )
    t = _patch.sub(
        t,
        "  for (int k = 0; k < nsub; k++) {\n#if CV_DEFER\n    if (dk_split_only != 2) {\n",
        split_load + "  for (int k = 0; k < nsub; k++) {\n#if CV_DEFER\n    if (dk_split_only != 2) {\n",
        what="dk_forward_split anchor load",
    )
    # 5. k_pre DK_SPLIT_ORDER: bucket worlds by ncon (most contacts first) instead of nefc (which is 0)
    t = _patch.sub(
        t,
        "    int b = SPLIT_NBUCKET - 1 - min(work[w].nefc >> SPLIT_ROW_SHIFT, SPLIT_NBUCKET - 1);\n",
        "    int b = SPLIT_NBUCKET - 1 - min(min(work[w].ncon, MAXCON), SPLIT_NBUCKET - 1);  // (implicit: by ncon)\n",
        what="k_pre split order",
    )
    # 6. ocon: report true signed distance (s.con_dist[c] + IMPL_MSHIFT)
    t = _patch.sub(
        t,
        "  o[0] = v ? (float)s.con_pair[c] : -1.f; o[1] = v ? s.con_dist[c] : 0.f;\n",
        "  o[0] = v ? (float)s.con_pair[c] : -1.f; o[1] = v ? (s.con_dist[c] + IMPL_MSHIFT) : 0.f;\n",
        2,
        what="ocon true dist",
    )
    return t


def apply_ffi(ffi_src, maxcon, icfg):
    """Update dk_ffi.cu warm buffer width checks when implicit anchor table is enabled."""
    aw = anchor_words(maxcon, icfg)
    if aw == 0:
        return ffi_src
    t = ffi_src
    for old, new in (("dims_are(warm, {B, NV})", f"dims_are(warm, {{B, NV + {aw}}})"),
                     ("dims_are(*wo, {B, NV})", f"dims_are(*wo, {{B, NV + {aw}}})"),
                     ("warm (B, nv)", "warm (B, nv + anchor table)"),
                     ("warm' (B, nv)", "warm' (B, nv + anchor table)")):
        t = t.replace(old, new)
    return t
