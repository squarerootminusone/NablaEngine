"""DK_POST2W: the split forward's k_post with two warps per world (forest engine; jax_ffi.post2w_mode).

k_post's time is its slowest world's latency (one warp per world, a few worlds per SM: the launch is latency bound).
With DK_POST2W=1 k_post launches 64 threads per world. Warp 0 runs substep_post as before: the Newton solver, the
implicitfast solve and the integration, and k_post's loads and stores. Warp 1 takes the work that does not depend on
the Newton iterations, or that can run beside warp 0's after them:
  1. the warm start's other candidate, qacc_smooth: M qacc_smooth, J qacc_smooth - aref and the cost there
     (substep_post's second refresh / total_cost, into warp 1's own buffers, rows_jv through a view with its own
     con_dot scratch), while warp 0 evaluates the warm start (named barrier 1: warp 0 then keeps one of the two);
  2. implicitfast's factor chol(M + h kv) (independent of the solver: M, kv, damping, substep_pre's kv-off mask) into
     its own buffer during the Newton iterations, and the tape's L_Q from it. chol_factor_q is chol_solve_bcast_wide
     without the right-hand side; it keeps the reciprocal pivots and the tail rows' last register values, so warp 0's
     solve (chol_solve_q) repeats chol_solve_bcast_wide's solve operations in their order and gives a_adv bitwise
     (1 / L_ii in place of the refined rsqrt pivots would not be bitwise). Named barrier 2: Newton's end on warp 0,
     the factor on warp 1;
  3. after Newton: the standalone free bodies' implicit block (forest_engine.free_gyro: fg_solve into its own buffer,
     named barrier 3, while warp 0 runs the solve), then the tape fields of Newton's end (zone words, L_H, a*).
Forward results and tape are bitwise the one-warp k_post's. Applied by jax_ffi to the forward unit only, as the last
edit of its text; without DK_POST2W the units are byte-identical. What it refuses (check(), and #error in the unit):
other Cholesky variants for M + h kv than chol_solve_bcast_wide (36 <= NV <= 48 with a tree of more than 12 dofs; on
sm_90 DK_FOREST_CHOL_WIDE=1), the fused forward, noslip, float64, DK_ANCHOR, DK_HSCALE, DK_PROFILE, DK_TAPE_VERIFY, and
any text another module changed in the places this one edits (RuntimeError naming the place).

Registers: two-warp blocks at the one-warp kernel's 168 registers fit 6 worlds per SM; SPLIT_POST2W_MINB (default 8,
__launch_bounds__(64, 8): 128 registers, 1,056 worlds resident on a 132-SM GH200) sets the bound, 0 none
(DK_FP32_DEFINES="CV_EPA_C=1 SPLIT_POST2W_MINB=0")."""

import os
import re

VAR = "DK_POST2W"

SUBSTEP_HEAD = "template <class S>\n__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {\n"

WARM_OLD = """  refresh(s, lane);
  float cost = total_cost(s, lane);
  // the warm start's qacc, Ma and jar kept in tmp, p and efc_jv (all free here; SimN's Mp shares tmp's storage) in
  // case it stays the start
  for (int i = lane; i < NV; i += 32) { s.tmp[i] = s.qacc[i]; s.qacc[i] = s.qacc0[i]; s.p[i] = s.Ma[i]; }
  for (int r = lane; r < s.nefc; r += 32) s.efc_jv[r] = s.efc_jar[r];
  __syncwarp();
  refresh(s, lane);
  float cost0 = total_cost(s, lane);
  if (UNIFORM(cost0 > cost)) {
    for (int i = lane; i < NV; i += 32) { s.qacc[i] = s.tmp[i]; s.Ma[i] = s.p[i]; }
    for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] = s.efc_jv[r];
    __syncwarp();
  } else cost = cost0;
"""
WARM_SPLIT = "  float cost = total_cost(s, lane);\n"

TAPE_LH = """  if (rec) {  // tape: the final zones and their Hessian factor, before the implicitfast solve overwrites L
    unsigned z = zone_word(s, lane);
    if (lane < (NEFC + 31) / 32) __stcs(rec + OFF_ZONE + lane, __uint_as_float(z));
    tape_put(rec + OFF_LH, s.L, NTRI, OFF_LQ - OFF_LH, lane);
  }
"""

IMPL_HEAD = "  // implicitfast: (M + h kv) qacc' = M qacc; then qvel, qpos\n"
IMPL_COPY = "  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];\n  __syncwarp();\n"
IMPL_LOOP = ("  for (int i = lane; i < NV; i += 32) {  // kv off at the actuator forcerange (substep_pre's kvoff), damping "
             "always\n")
IMPL_LOOP_END = "    s.tmp[i] = s.Ma[i];\n  }\n  __syncwarp();\n"
IMPL_SOLVE = "  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n"
# lines forest_engine.tendon puts between the loop and the solve (+ h d c c' of tendon damping, + h kv c c' of the
# tendon actuators); warp 1 runs them on its factor's matrix
TEN_OUTER = re.compile(r"  ten_outer\(s\.L, [^;]*\);[^\n]*\n")
TACT_LINE = re.compile(r"  tact_implicit\(s, h, lane\);[^\n]*\n")
TACT_HEAD = "__device__ void tact_implicit(S& s, float h, int lane) {\n"

FG_OLD = ("#if DK_FREE_GYRO  // (forest_engine.free_gyro: a_adv of the standalone free bodies)\n"
          "  __syncwarp();\n  for (int f = lane; f < NFG; f += 32) fg_solve(s, f, h);\n  __syncwarp();\n#endif\n")
FG_HEAD = "template <class S>\n__device__ __forceinline__ void fg_solve(S& s, int f, float h) {\n"
FG_LAST = "  for (int i = 0; i < 6; i++) s.tmp[d0 + i] = A[i][6];\n}\n"

TAPE_Q = re.compile(r"    tape_put\(rec \+ OFF_LQ, s\.L, NTRI, (\w+) - OFF_LQ, lane\);\n"
                    r"    tape_put\(rec \+ OFF_QACC, s\.qacc, NV, NV, lane\);\n")  # (the end: REC_WORDS, or another
# module's next field)

SIMN_END = "typedef SimNT<MAXCON, NEFC> SimNfull;  // the worlds beyond it (Hand::big)\n"

HOST_LOAD = ("  float *q = oqpos + (size_t)w * NQ, *v = oqvel + (size_t)w * NV;  // implicitfast updates the outputs in "
             "place\n")
HOST_CALL = ("  __syncwarp();\n  int nit = 0;\n  substep_post(s, iterations, lane, &nit, tape ? tape + ((size_t)w * nsub + "
             "k) * REC_WORDS : nullptr);\n")
HOST_KERNEL = "__global__ void SPLIT_POST_BOUNDS k_post("
HOST_OPTIN = "  dk_smem_optin(smem_pre, smem_post);  // (NablaMimic 0023)\n"
HOST_LAUNCH = "      k_post<<<nw, 32, smem_post, st>>>("

# total_cost / refresh as warp 1 repeats them (post2w_warp1, p2w_cost): the unit must still have these texts
COST_TEXT = """__device__ DK_INL_COST float total_cost(S& s, int lane) {
  float g = 0.f;
  for (int i = lane; i < NV; i += 32) g += 0.5f * (s.Ma[i] - s.qsm[i]) * (s.qacc[i] - s.qacc0[i]);
  for (int r = lane; r < s.nefc; r += 32) {
    float ds, dd, c;
    row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
    g += c;
  }
  return warp_sum(g);
}
"""
REFRESH_TEXT = """__device__ void refresh(S& s, int lane) {  // Ma, jar at the current qacc
  matvec(s.M, s.qacc, s.Ma, lane);
  SUBPROF(18);
  rows_jv(s, s.qacc, s.efc_jar, lane);
  SUBPROF(19);
  for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] -= s.efc_aref[r];
  __syncwarp();
}
"""

DEVICE = r"""// ---- DK_POST2W (forest_engine.post2w): k_post with two warps per world ----
#if !DK_POST2W
#error "forest_engine.post2w: the unit needs -DDK_POST2W=1"
#endif
#if !CHOL_BCAST_WIDE || CHOL_TREES
#error "DK_POST2W: k_post's two warps need chol_solve_bcast_wide for M + h kv (36 <= NV <= 48, a tree of more than 12 dofs; sm_90: DK_FOREST_CHOL_WIDE=1)"
#endif
#if defined(DK_PROFILE) || defined(DK_TAPE_VERIFY)
#error "DK_POST2W: no profile or tape-verify build"
#endif
#define PFMS(a, b, c) __fmaf_rn(-(a), (b), (c))  // the roundings of chol_solve_bcast_wide (WFMS, WMUL)
#define PMUL(a, b) __fmul_rn((a), (b))
struct Post2W {  // warp 1's buffers in k_post's dynamic shared memory, after SimN (dk_post2w)
  alignas(16) float Lq[NTRI];      // chol(M + h kv)
  alignas(16) float cbq[CHOL_CB];  // its factorization's scratch
  float qinv[NV];                  // its reciprocal pivots: rows 0..31, then the tail rows
  float qT[CHOL_WT][32];           // the tail rows' entries left of column 32 as the factorization leaves its registers
  float q0[NV], Ma2[NV];           // the start's other candidate qacc_smooth, M qacc_smooth
  float jar2[NEFC];                // J qacc_smooth - aref
  float cd2[MAXCON][CD];           // its rows_jv scratch (con_dot)
@@FG_BUF@@  float cost0;                     // the cost at qacc_smooth
};
__device__ __forceinline__ Post2W* dk_post2w();  // (after SimN)

// the columns of rows_jv / con_jv that warp 1 runs beside warp 0's (SimN's arrays, its own con_dot)
struct P2WRows {
  int ncon, nefc;
  float* qpos;  // (the equality / tendon rows' J v read it)
  const unsigned char* con_nd;
  const float (*con_J)[CD][KDOF];
  const unsigned char (*con_dof)[KDOF];
  float (*con_dot)[CD];
  const unsigned char *efc_kind, *efc_a;
  const signed char* efc_b;
  const float* con_mu;
  const int* con_pair;
};

// total_cost (same operations) at qacc qa with M qa and J qa - aref given
template <class S>
__device__ __forceinline__ float p2w_cost(const S& s, const float* Ma, const float* qa, const float* jar, int lane) {
  float g = 0.f;
  for (int i = lane; i < NV; i += 32) g += 0.5f * (Ma[i] - s.qsm[i]) * (qa[i] - s.qacc0[i]);
  for (int r = lane; r < s.nefc; r += 32) {
    float ds, dd, c;
    row_eval(s, r, jar[r], &ds, &dd, &c);
    g += c;
  }
  return warp_sum(g);
}

// chol_solve_bcast_wide's factorization without the right-hand side (the same operations on A and L, so the same L):
// inv: the reciprocal pivots (inv[r], r < 32: step r's; inv[32 + t]: the tail's step t), T[t][r]: lane r's register T[t]
// at the end of the 32 steps (L[32 + t][r] up to the sign of a zero), for chol_solve_q
__device__ __noinline__ void chol_factor_q(const float* A, float* L, int lane, float* cb, float* inv_out,
                                           float (*T_out)[32]) {
  const int r = lane;
  float a[32];
#pragma unroll
  for (int j = 0; j < 32; j++) a[j] = j <= r ? A[TRI(r, j)] : 0.f;
  float T[CHOL_WT];
#pragma unroll
  for (int t = 0; t < CHOL_WT; t++) T[t] = A[TRI(32 + t, r)];
  float myinv = 0.f;
  __syncwarp();
  float dn = a[0];
#pragma unroll 2
  for (int k = 0; k < 32; k++) {
    float* buf = cb + (k & 1) * CHOL_WS;
    float dkk = fmaxf(__shfl_sync(0xffffffffu, dn, k), 1e-30f);
    float inv = rsqrt_normal_w(dkk);
    inv = PMUL(inv, PFMS(PMUL(PMUL(0.5f, dkk), inv), inv, 1.5f));
    float d = PMUL(dkk, inv);
    float l = r > k ? PMUL(a[0], inv) : (r == k ? d : 0.f);
    if (r >= k) L[TRI(r, k)] = l;
    if (r == k) {
      myinv = inv;
      float tw[CHOL_WH];
#pragma unroll
      for (int t = 0; t < CHOL_WH; t++) tw[t] = 0.f;
#pragma unroll
      for (int t = 0; t < CHOL_WT; t++) { T[t] = PMUL(T[t], inv); L[TRI(32 + t, k)] = T[t]; tw[t] = T[t]; }
#pragma unroll
      for (int t = 0; t < CHOL_WH; t += 4)
        *reinterpret_cast<float4*>(buf + t) = make_float4(tw[t], tw[t + 1], tw[t + 2], tw[t + 3]);
      l = 0.f;
    }
    if (r > k) buf[CHOL_WH + r - k - 1] = l;
    dn = PFMS(l, l, a[1]);
    __syncwarp();
    float tl[CHOL_WH];
#pragma unroll
    for (int t = 0; t < CHOL_WH; t += 4) {
      float4 v = *reinterpret_cast<const float4*>(buf + t);
      tl[t] = v.x; tl[t + 1] = v.y; tl[t + 2] = v.z; tl[t + 3] = v.w;
    }
#pragma unroll
    for (int t = 0; t < CHOL_WT; t++) T[t] = PFMS(tl[t], l, T[t]);
#pragma unroll
    for (int g = 1; g < 32; g += 4) {
      float4 c = *reinterpret_cast<const float4*>(buf + CHOL_WH + g - 1);
      a[g - 1] = PFMS(l, c.x, a[g]);
      if (g + 1 < 32) a[g] = PFMS(l, c.y, a[g + 1]);
      if (g + 2 < 32) a[g + 1] = PFMS(l, c.z, a[g + 2]);
      if (g + 3 < 32) a[g + 2] = PFMS(l, c.w, a[g + 3]);
    }
  }
  __syncwarp();
  constexpr int NS = CHOL_WT * (CHOL_WT + 1) / 2;  // S = A22 - L21 L21' in place (each entry on one lane)
#pragma unroll
  for (int e0 = 0; e0 < NS; e0 += 32) {
    const int e = e0 + lane;
    if (e < NS) {
      int t = 0;
#pragma unroll
      for (int i = 1; i < CHOL_WT; i++) t = e >= i * (i + 1) / 2 ? i : t;
      const int u = e - t * (t + 1) / 2;
      const float* p = L + TRI(32 + t, 0);
      const float* q = L + TRI(32 + u, 0);
      float s = A[TRI(32 + t, 32 + u)];
#pragma unroll
      for (int j = 0; j < 32; j++) s = PFMS(p[j], q[j], s);
      L[TRI(32 + t, 32 + u)] = s;
    }
  }
  __syncwarp();
  const bool own = r < CHOL_WT;
  float s[CHOL_WT];
#pragma unroll
  for (int j = 0; j < CHOL_WT; j++) s[j] = own && j <= r ? L[TRI(32 + r, 32 + j)] : 0.f;
  float tinv = 0.f;
  __syncwarp();
  dn = s[0];
#pragma unroll
  for (int k = 0; k < CHOL_WT; k++) {
    float* buf = cb + (k & 1) * 20;
    float dkk = fmaxf(__shfl_sync(0xffffffffu, dn, k), 1e-30f);
    float inv = rsqrt_normal_w(dkk);
    inv = PMUL(inv, PFMS(PMUL(PMUL(0.5f, dkk), inv), inv, 1.5f));
    float d = PMUL(dkk, inv);
    float l = r > k ? PMUL(s[k], inv) : (r == k ? d : 0.f);
    if (own && r >= k) L[TRI(32 + r, 32 + k)] = l;
    if (r == k) {
      tinv = inv;
      l = 0.f;
    }
    if (own && r > k) buf[r - k] = l;
    if (k + 1 < CHOL_WT) dn = PFMS(l, l, s[k + 1]);
    __syncwarp();
#pragma unroll
    for (int j = k + 1; j < CHOL_WT; j++) s[j] = PFMS(l, buf[j - k], s[j]);
  }
  inv_out[r] = myinv;
  if (own) inv_out[32 + r] = tinv;
#pragma unroll
  for (int t = 0; t < CHOL_WT; t++) T_out[t][r] = T[t];
  __syncwarp();
}

// b = (L L')^-1 b in place with chol_factor_q's factor: chol_solve_bcast_wide's solve operations in its order (the
// forward solve of rows 0..31 column by column as it runs inside the factorization, the tail's right-hand side
// b2 - L21 y1, the tail's forward and backward solves, y1 - L21' x2 with the registers T, the backward solve of rows
// 0..31), so b is bitwise chol_solve_bcast_wide's
__device__ __noinline__ void chol_solve_q(const float* L, const float* inv, const float (*T)[32], float* b, int lane) {
  const int r = lane;
  const float myinv = inv[r];
  float y = b[r];
#pragma unroll 4
  for (int k = 0; k < 32; k++) {
    const float l = r > k ? L[TRI(r, k)] : 0.f;
    if (r == k) y = PMUL(y, myinv);
    y = PFMS(l, __shfl_sync(0xffffffffu, y, k), y);
  }
  b[r] = y;
  __syncwarp();
  const bool own = r < CHOL_WT;
  if (own) {  // b2 - L21 y1
    const float* p = L + TRI(32 + r, 0);
    float s = b[32 + r];
#pragma unroll
    for (int j = 0; j < 32; j++) s = PFMS(p[j], b[j], s);
    b[32 + r] = s;
  }
  __syncwarp();
  float yt = own ? b[32 + r] : 0.f;
  const float tinv = own ? inv[32 + r] : 0.f;
#pragma unroll
  for (int k = 0; k < CHOL_WT; k++) {
    const float l = own && r > k ? L[TRI(32 + r, 32 + k)] : 0.f;
    if (r == k) yt = PMUL(yt, tinv);
    yt = PFMS(l, __shfl_sync(0xffffffffu, yt, k), yt);
  }
#pragma unroll
  for (int k = CHOL_WT - 1; k >= 0; k--) {  // backward on the tail: L22' x2 = y2, column by column
    float xk = __shfl_sync(0xffffffffu, PMUL(yt, tinv), k);
    float lk = r < k ? L[TRI(32 + k, 32 + r)] : 0.f;
    yt = r == k ? xk : PFMS(lk, xk, yt);
  }
#pragma unroll
  for (int t = CHOL_WT - 1; t >= 0; t--) y = PFMS(T[t][r], __shfl_sync(0xffffffffu, yt, t), y);  // y1 - L21' x2
#pragma unroll 4
  for (int k = 31; k >= 0; k--) {
    float xk = __shfl_sync(0xffffffffu, PMUL(y, myinv), k);
    float lk = r < k ? L[TRI(k, r)] : 0.f;
    y = r == k ? xk : PFMS(lk, xk, y);
  }
  b[r] = y;
  if (own) b[32 + r] = yt;
  __syncwarp();
}
@@FG_TO@@@@TACT_TO@@
// warp 1 of k_post (substep_post on SimN or Hand::big, after the state's loads): the start's other candidate, the
// factor of M + h kv and its tape field, then after the Newton iterations the free bodies' block and the tape fields of
// Newton's end. Warp 0's side: substep_post (P2W)
template <class S>
__device__ __forceinline__ void post2w_warp1(S& s, float* rec, int lane) {
  Post2W& P = *dk_post2w();
  const float h = c_misc[0];
  // 1. qacc_smooth: refresh and total_cost (substep_post's second pair) into Ma2, jar2, cost0
  for (int i = lane; i < NV; i += 32) P.q0[i] = s.qacc0[i];
  __syncwarp();
  matvec(s.M, P.q0, P.Ma2, lane);
  {
    P2WRows v;
    v.ncon = s.ncon; v.nefc = s.nefc; v.qpos = s.qpos; v.con_nd = s.con_nd; v.con_J = s.con_J; v.con_dof = s.con_dof;
    v.con_dot = P.cd2; v.efc_kind = s.efc_kind; v.efc_a = s.efc_a; v.efc_b = s.efc_b; v.con_mu = s.con_mu;
    v.con_pair = s.con_pair;
    rows_jv(v, P.q0, P.jar2, lane);
  }
  for (int r = lane; r < s.nefc; r += 32) P.jar2[r] -= s.efc_aref[r];
  __syncwarp();
  const float cost0 = p2w_cost(s, P.Ma2, P.q0, P.jar2, lane);
  if (lane == 0) P.cost0 = cost0;
  __threadfence_block();
  __syncwarp();  // (the barrier instructions are warp-aligned)
  asm volatile("bar.arrive 1, 64;" ::: "memory");
  // 2. implicitfast's factor of M + h kv (substep_post's assembly, into Lq) and the tape's L_Q
  for (int e = lane; e < NTRI; e += 32) P.Lq[e] = s.M[e];
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
@@DIAG@@  }
  __syncwarp();
@@EXTRA@@  __syncwarp();
  chol_factor_q(P.Lq, P.Lq, lane, P.cbq, P.qinv, P.qT);
  if (rec) tape_put(rec + OFF_LQ, P.Lq, NTRI, @@LQ_END@@ - OFF_LQ, lane);
  __threadfence_block();
  __syncwarp();
  asm volatile("bar.sync 2, 64;" ::: "memory");  // the factor for warp 0; Newton's end on warp 0
  // 3. the free bodies' block (beside warp 0's solve), the tape of Newton's end
@@FG_CALL@@@@TAPE_LH@@  if (rec) tape_put(rec + OFF_QACC, s.qacc, NV, NV, lane);
}
// ---- end DK_POST2W ----

"""

FG_BUF = "#if DK_FREE_GYRO\n  float fgx[NFG * 6];              // the free bodies' a_adv entries (fg_solve_to)\n#endif\n"
FG_CALL = ("#if DK_FREE_GYRO\n  for (int f = lane; f < NFG; f += 32) fg_solve_to(s, f, h, P.fgx);\n  __syncwarp();\n"
           "  __threadfence_block();\n  __syncwarp();\n  asm volatile(\"bar.arrive 3, 64;\" ::: \"memory\");  // fgx for warp 0\n#endif\n")

SIMN_DEV = r"""// (DK_POST2W) warp 1's buffers: after SimN in k_post's dynamic shared memory
#define P2W_OFF ((sizeof(SimN) + 15) & ~(size_t)15)
__device__ __forceinline__ Post2W* dk_post2w() {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  return reinterpret_cast<Post2W*>(dk_smem + P2W_OFF);
}
static inline size_t dk_post2w_smem(size_t smem_post) {  // k_post's dynamic shared memory with them
  const size_t need = P2W_OFF + sizeof(Post2W);
  return smem_post > need ? smem_post : need;
}
"""

BOUNDS = r"""#ifndef SPLIT_POST2W_MINB
#define SPLIT_POST2W_MINB 8  // (DK_POST2W) two-warp k_post blocks per SM: 8 = 128 registers (0: no bound)
#endif
#if SPLIT_POST2W_MINB > 0
#define POST2W_BOUNDS __launch_bounds__(64, SPLIT_POST2W_MINB)
#else
#define POST2W_BOUNDS __launch_bounds__(64)
#endif
"""


def enabled():
    """$DK_POST2W: "1" builds the two-warp k_post, "0" or unset not (ValueError otherwise)."""
    v = (os.environ.get(VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: 0 or 1")
    return v == "1"


def check(m, noslip_pairs=None):
    """ValueError where DK_POST2W=1 cannot build model m (the forest engine's split forward assumed)."""
    what = f"${VAR}=1 (k_post on two warps)"
    if not 36 <= int(m.nv) <= 48:
        raise ValueError(f"{what}: models of 36 to 48 dofs (chol_solve_bcast_wide for M + h kv); this one has {m.nv}")
    if int(m.opt.noslip_iterations) > 0 or noslip_pairs is not None:
        raise ValueError(f"{what}: not with noslip")
    from nablaengine.forest_engine import fp64 as _fp64
    if _fp64.enabled():
        raise ValueError(f"{what}: float32 only (DK_FP64=0)")
    for v in ("DK_ANCHOR", "DK_HSCALE"):
        if (os.environ.get(v) or "0").strip() not in ("", "0"):
            raise ValueError(f"{what}: not with ${v}")


def _once(src, old, new, where):
    n = src.count(old)
    if n != 1:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): {where} found {n} times in the forward unit (another "
                           "module changed that text); not supported")
    return src.replace(old, new)


def _diag(src):
    """The implicitfast block of substep_post (its text after every other module's edits), the loop body that adds
    h (kv + damping) to the diagonal of L, and warp 1's version of the lines between the loop and the solve
    (forest_engine.tendon's, on P.Lq)."""
    i = src.find(IMPL_HEAD)
    if i < 0 or src.count(IMPL_HEAD) != 1:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): the implicitfast block not found once")
    j = src.find(IMPL_LOOP_END, i)
    k = src.find(IMPL_SOLVE, j) if j >= 0 else -1
    if j < 0 or k < 0:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): the implicitfast block does not end in CHOL_M_SOLVE "
                           "after its loop; not supported")
    block = src[i + len(IMPL_HEAD):k + len(IMPL_SOLVE)]
    if not block.startswith(IMPL_COPY + IMPL_LOOP):
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): the implicitfast block's assembly was changed; not "
                           "supported")
    body = src[i + len(IMPL_HEAD) + len(IMPL_COPY + IMPL_LOOP):j]
    bad = [t for t in ("s.tmp", "s.Ma", "s.qacc", "s.p[", "s.grad", "s.efc", "s.con", "__syncwarp", "CHOL", "s.cbuf",
                       "return") if t in body]
    if bad or "s.L[TRI(i, i)]" not in body:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): the implicitfast diagonal reads {bad or 'no s.L'}; "
                           "not supported")
    extra, rest, tact = "", src[j + len(IMPL_LOOP_END):k], False
    while rest:
        m = TEN_OUTER.match(rest) or TACT_LINE.match(rest)
        if not m:
            raise RuntimeError(f"forest_engine.post2w ({VAR}=1): another module adds to M + h kv before the solve "
                               f"({rest.splitlines()[0].strip()!r}); not supported")
        line = m.group(0)
        if TACT_LINE.match(line):
            tact = True
            extra += line.replace("tact_implicit(s, h, lane)", "tact_implicit_to(s, P.Lq, h, lane)")
        else:
            extra += line.replace("ten_outer(s.L, ", "ten_outer(P.Lq, ")
        rest = rest[len(line):]
    return block, body, extra, tact


def _tact_to(src):
    """forest_engine.tendon's tact_implicit with L a parameter (tact_implicit_to: the same operations into L)."""
    i = src.find(TACT_HEAD)
    if i < 0 or src.count(TACT_HEAD) != 1 or src.find(SUBSTEP_HEAD) < i:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): tact_implicit not found once before substep_post")
    j = src.index("\n}\n", i) + 3
    f = src[i:j]
    if f.count("s.L[") != 1:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): tact_implicit's writes to L changed; not supported")
    return ("template <class S>  // (DK_POST2W: tact_implicit into L)\n"
            + f.replace(TACT_HEAD, "__device__ void tact_implicit_to(S& s, float* L, float h, int lane) {\n")
            .replace("s.L[", "L["))


def apply(src):
    """The forward unit's text (its final text: every other module's edits made) with the two-warp k_post."""
    for name, text in (("total_cost", COST_TEXT), ("refresh", REFRESH_TEXT)):
        if src.count(text) != 1:
            raise RuntimeError(f"forest_engine.post2w ({VAR}=1): {name} was changed by another module; not supported")
    block, body, extra, tact = _diag(src)
    fg = FG_OLD in src
    tq = TAPE_Q.findall(src)
    if len(tq) != 1:
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): the tape's L_Q and a* stores found {len(tq)} times")
    tq_text = TAPE_Q.search(src).group(0)
    dev = (DEVICE.replace("@@DIAG@@", body.replace("s.L[", "P.Lq[")).replace("@@LQ_END@@", tq[0])
           .replace("@@EXTRA@@", extra).replace("@@TACT_TO@@", _tact_to(src) if tact else ""))
    dev = dev.replace("@@TAPE_LH@@", TAPE_LH)
    if fg:
        i = src.find(FG_HEAD)
        j = src.find(FG_LAST, i)
        if i < 0 or j < 0 or src.count(FG_HEAD) != 1:
            raise RuntimeError(f"forest_engine.post2w ({VAR}=1): free_gyro's fg_solve not found once")
        fgt = src[i:j + len(FG_LAST)]
        if fgt.count("s.tmp") != 1:
            raise RuntimeError(f"forest_engine.post2w ({VAR}=1): fg_solve writes s.tmp elsewhere; not supported")
        fgt = (fgt.replace(FG_HEAD, "template <class S>  // (DK_POST2W: fg_solve, the result into out[6 f ..])\n"
                           "__device__ __forceinline__ void fg_solve_to(S& s, int f, float h, float* out) {\n")
               .replace(FG_LAST, "  for (int i = 0; i < 6; i++) out[6 * f + i] = A[i][6];\n}\n"))
        dev = (dev.replace("@@FG_BUF@@", FG_BUF).replace("@@FG_TO@@", "#if DK_FREE_GYRO\n" + fgt + "#endif\n")
               .replace("@@FG_CALL@@", FG_CALL))
    else:
        dev = dev.replace("@@FG_BUF@@", "").replace("@@FG_TO@@", "").replace("@@FG_CALL@@", "")
    assert "@@" not in dev
    # warp 0: the warm start against warp 1's qacc_smooth
    warm_rest = WARM_OLD[WARM_OLD.index(WARM_SPLIT) + len(WARM_SPLIT):]
    src = _once(src, WARM_OLD,
                "  if constexpr (P2W) {  // (DK_POST2W) warp 1: the candidate qacc_smooth, the factor of M + h kv, ...\n"
                "    if (threadIdx.x >= 32) { post2w_warp1(s, rec, lane); return; }\n  }\n"
                + WARM_OLD[:WARM_OLD.index(WARM_SPLIT) + len(WARM_SPLIT)]
                + "  if constexpr (P2W) {\n"
                "    __syncwarp();\n    asm volatile(\"bar.sync 1, 64;\" ::: \"memory\");  // warp 1's cost at qacc_smooth\n"
                "    const Post2W& P = *dk_post2w();\n"
                "    const float cost0 = P.cost0;\n"
                "    if (!UNIFORM(cost0 > cost)) {  // qacc_smooth is the start: its qacc, Ma and jar from warp 1\n"
                "      for (int i = lane; i < NV; i += 32) { s.qacc[i] = P.q0[i]; s.Ma[i] = P.Ma2[i]; }\n"
                "      for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] = P.jar2[r];\n"
                "      __syncwarp();\n"
                "      cost = cost0;\n"
                "    }\n"
                "  } else {\n" + warm_rest + "  }\n", "the warm start")
    src = _once(src, TAPE_LH,
                "  if constexpr (P2W) {  // (DK_POST2W) Newton's end for warp 1 (its tape of it); warp 1's factor\n"
                "    __threadfence_block();\n"
                "    __syncwarp();\n    asm volatile(\"bar.sync 2, 64;\" ::: \"memory\");\n"
                "  } else\n" + TAPE_LH, "the tape's zones and L_H")
    src = _once(src, IMPL_HEAD + block,
                IMPL_HEAD + "  if constexpr (P2W) {  // (DK_POST2W) the solve on warp 1's factor (post2w_warp1)\n"
                "    for (int i = lane; i < NV; i += 32) s.tmp[i] = s.Ma[i];\n"
                "    __syncwarp();\n"
                "    const Post2W& P = *dk_post2w();\n"
                "    chol_solve_q(P.Lq, P.qinv, P.qT, s.tmp, lane);\n"
                "  } else {\n" + block + "  }\n", "the implicitfast block")
    if fg:
        src = _once(src, FG_OLD,
                    "#if DK_FREE_GYRO  // (forest_engine.free_gyro: a_adv of the standalone free bodies)\n"
                    "  if constexpr (P2W) {  // (DK_POST2W) warp 1's fg_solve_to\n"
                    "    __syncwarp();\n    asm volatile(\"bar.sync 3, 64;\" ::: \"memory\");\n"
                    "    const Post2W& P = *dk_post2w();\n"
                    "    for (int f = lane; f < NFG; f += 32)\n"
                    "      for (int i = 0; i < 6; i++) s.tmp[c_fg_dof[f] + i] = P.fgx[6 * f + i];\n"
                    "    __syncwarp();\n"
                    "  } else {\n"
                    + FG_OLD[FG_OLD.index("\n") + 1:FG_OLD.index("#endif\n")] + "  }\n#endif\n", "free_gyro's block")
    src = _once(src, tq_text, "    if constexpr (!P2W) {  // (DK_POST2W: warp 1's)\n" + tq_text + "    }\n",
                "the tape's L_Q and a*")
    # device: warp 1's code before substep_post (after the edits above: it holds copies of their texts), dk_post2w
    # after SimN
    src = _once(src, SUBSTEP_HEAD, dev + SUBSTEP_HEAD
                + "  constexpr bool P2W = dk_is_ptr<decltype(s.qpos)>::value;  // (DK_POST2W: k_post's SimN, Hand::big)\n",
                "substep_post's head")
    src = _once(src, SIMN_END, SIMN_END + SIMN_DEV, "SimNfull's typedef")
    # host: warp 0 loads, both warps run substep_post, warp 0 stores; 64 threads per block
    src = _once(src, HOST_LOAD, HOST_LOAD + "  if (threadIdx.x < 32) {  // (DK_POST2W: warp 0 loads the state)\n",
                "post_world_on's loads")
    src = _once(src, HOST_CALL,
                "  __syncwarp();\n  }\n  __syncthreads();  // (DK_POST2W: the state for warp 1)\n"
                + HOST_CALL[len("  __syncwarp();\n"):]
                + "  if (threadIdx.x >= 32) return;  // (DK_POST2W: warp 1 is done)\n", "post_world_on's substep_post")
    src = _once(src, HOST_KERNEL, BOUNDS + "__global__ void POST2W_BOUNDS k_post(", "k_post")
    src = _once(src, HOST_OPTIN, "  dk_smem_optin(smem_pre, dk_post2w_smem(smem_post));  // (NablaMimic 0023; "
                "DK_POST2W: warp 1's buffers)\n", "dk_smem_optin's call")
    src = _once(src, HOST_LAUNCH, "      k_post<<<nw, 64, dk_post2w_smem(smem_post), st>>>(", "k_post's launch")
    if re.search(r"k_post<<<nw, 32,", src):
        raise RuntimeError(f"forest_engine.post2w ({VAR}=1): another one-warp launch of k_post")
    return src
