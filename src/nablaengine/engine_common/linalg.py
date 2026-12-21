"""Shared Cholesky and packed-triangular linear-algebra CUDA primitives for forest_engine and g1_engine."""


def tri(i, j):
    """TRI(i, j): the packed lower triangle's index, j <= i."""
    return i * (i + 1) // 2 + j


CHOL_WARP_REG_COMPACT = r"""// in-place Cholesky A = L L^T (lower triangle of a dense NV x NV shared matrix) by one warp, left-looking (Crout):
// column k from the finished columns to its left; lane l computes rows k+1+l, k+33+l, ... as read-only dot products
// (row stride NV = 35 keeps the lanes on distinct banks; row k is a broadcast)
__device__ __forceinline__ void chol_warp(float* A, int lane) {
  for (int k = 0; k < NV; k++) {
    const float* Ak = A + k * NV;
    float part = 0.f;
    for (int j = lane; j < k; j += 32) part += Ak[j] * Ak[j];
    float d = sqrtf(fmaxf(Ak[k] - warp_sum(part), 1e-30f)), inv = 1.f / d;
    for (int i = k + 1 + lane; i < NV; i += 32) {
      const float* Ai = A + i * NV;
      float a0 = Ai[k], a1 = 0.f, a2 = 0.f, a3 = 0.f;
      int j = 0;
      for (; j + 4 <= k; j += 4) {
        a0 -= Ai[j] * Ak[j]; a1 -= Ai[j + 1] * Ak[j + 1]; a2 -= Ai[j + 2] * Ak[j + 2]; a3 -= Ai[j + 3] * Ak[j + 3];
      }
      for (; j < k; j++) a0 -= Ai[j] * Ak[j];
      A[i * NV + k] = ((a0 + a1) + (a2 + a3)) * inv;
    }
    __syncwarp();
    if (lane == 0) A[k * NV + k] = d;
    __syncwarp();
  }
}

// Cholesky factorization and solve in registers: L L^T = A (A: packed lower triangle TRI(i, j) in shared memory, read
// before anything is written, so L may alias A), then x = A^-1 b in place (b: shared NV vector). Lane l holds rows l and
// l + 32 (NV <= 64) in registers; the factorization is right-looking with column k broadcast by __shfl_sync, all loops
// unrolled at compile time. L (packed lower triangle, with the true diagonal) is written to L for the back substitution
// and for callers that keep it.
#ifndef CHOL_INLINE
#define CHOL_INLINE __noinline__  // one copy of the (large, fully unrolled) code: -DCHOL_INLINE=__forceinline__ inlines it
#endif
__device__ CHOL_INLINE void chol_solve_reg(const float* A, float* L, float* b, int lane) {
  static_assert(NV <= 64, "two rows per lane");
  const int r0 = lane, r1 = lane + 32;
  const bool has1 = r1 < NV;
  float a0[NV], a1[NV], dinv[NV];
#pragma unroll
  for (int j = 0; j < NV; j++) { a0[j] = j <= r0 ? A[TRI(r0, j)] : 0.f; a1[j] = has1 && j <= r1 ? A[TRI(r1, j)] : 0.f; }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < NV; k++) {
    float dkk = fmaxf(__shfl_sync(0xffffffffu, k < 32 ? a0[k] : a1[k], k & 31), 1e-30f);
    float inv = rsqrtf(dkk);
    inv = inv * (1.5f - 0.5f * dkk * inv * inv);  // one Newton step: about full float precision
    float d = dkk * inv;
    dinv[k] = inv;
    if (r0 > k) a0[k] *= inv; else if (r0 == k) a0[k] = d;
    if (r1 > k) a1[k] *= inv; else if (r1 == k) a1[k] = d;
#pragma unroll
    for (int j = k + 1; j < NV; j++) {  // unpredicated: above the diagonal this updates the symmetric Schur complement
      float ljk = __shfl_sync(0xffffffffu, j < 32 ? a0[k] : a1[k], j & 31);  // (bounded, never read as L)
      a0[j] -= a0[k] * ljk;
      a1[j] -= a1[k] * ljk;
    }
  }
#pragma unroll
  for (int j = 0; j < NV; j++) { if (j <= r0) L[TRI(r0, j)] = a0[j]; if (has1 && j <= r1) L[TRI(r1, j)] = a1[j]; }
  float y0 = b[r0], y1 = has1 ? b[r1] : 0.f;
#pragma unroll
  for (int k = 0; k < NV; k++) {  // forward: L y = b, column-wise
    float yk = __shfl_sync(0xffffffffu, k < 32 ? y0 : y1, k & 31) * dinv[k];
    if (r0 == k) y0 = yk; else if (r0 > k) y0 -= a0[k] * yk;
    if (r1 == k) y1 = yk; else if (r1 > k) y1 -= a1[k] * yk;
  }
  __syncwarp();
  // backward: L^T x = y; lane i holds y_i and reads row k of L (contiguous) to update its entries i < k
#pragma unroll
  for (int k = NV - 1; k >= 0; k--) {
    float xk = __shfl_sync(0xffffffffu, k < 32 ? y0 : y1, k & 31) * dinv[k];
    if (r0 == k) y0 = xk; else if (r0 < k) y0 -= L[TRI(k, r0)] * xk;
    if (r1 == k) y1 = xk; else if (r1 < k) y1 -= L[TRI(k, r1)] * xk;
  }
  b[r0] = y0;
  if (has1) b[r1] = y1;
  __syncwarp();
}

// Compact variant of chol_solve_reg (same contract): the column loop is not unrolled. Lane registers a0 / a1 hold the
// trailing part of rows lane / lane + 32, shifted left by one entry per step (a0[m] = row(k + m) at step k), so every
// register index stays a compile-time constant; finished columns of L go to shared memory as they are produced. The
// trailing update runs in groups of 8 columns and stops after the last group that holds a column. Small code (no
// instruction-fetch stalls) at the price of more executed instructions than the fully unrolled version.
__device__ __noinline__ void chol_solve_compact(const float* A, float* L, float* b, int lane) {
  static_assert(NV <= 64, "two rows per lane");
  const int r0 = lane, r1 = lane + 32;
  const bool has1 = r1 < NV;
  float a0[NV], a1[NV];
#pragma unroll
  for (int j = 0; j < NV; j++) { a0[j] = j <= r0 ? A[TRI(r0, j)] : 0.f; a1[j] = has1 && j <= r1 ? A[TRI(r1, j)] : 0.f; }
  __syncwarp();
  for (int k = 0; k < NV; k++) {
    float dkk = fmaxf(__shfl_sync(0xffffffffu, k < 32 ? a0[0] : a1[0], k & 31), 1e-30f);
    float inv = rsqrtf(dkk);
    inv = inv * (1.5f - 0.5f * dkk * inv * inv);
    float d = dkk * inv;
    float l0 = r0 > k ? a0[0] * inv : (r0 == k ? d : 0.f), l1 = r1 > k ? a1[0] * inv : (r1 == k ? d : 0.f);
    if (r0 >= k) L[TRI(r0, k)] = l0;
    if (has1 && r1 >= k) L[TRI(r1, k)] = l1;
    if (r0 == k) l0 = 0.f;  // the pivot row takes no part in the trailing update
    if (r1 == k) l1 = 0.f;
#pragma unroll
    for (int g = 1; g < NV; g += 8) {
      if (k + g >= NV) break;  // uniform: no column left in this group
#pragma unroll
      for (int m = g; m < g + 8 && m < NV; m++) {
        int j = k + m;
        float ljk = __shfl_sync(0xffffffffu, j < 32 ? l0 : l1, j & 31);
        a0[m - 1] = a0[m] - l0 * ljk;
        a1[m - 1] = a1[m] - l1 * ljk;
      }
    }
  }
  __syncwarp();
  float y0 = b[r0], y1 = has1 ? b[r1] : 0.f;
  for (int k = 0; k < NV; k++) {  // forward: L y = b, column-wise
    float yk = __shfl_sync(0xffffffffu, k < 32 ? y0 : y1, k & 31) / L[TRI(k, k)];
    if (r0 == k) y0 = yk; else if (r0 > k) y0 -= L[TRI(r0, k)] * yk;
    if (r1 == k) y1 = yk; else if (has1 && r1 > k) y1 -= L[TRI(r1, k)] * yk;
  }
  for (int k = NV - 1; k >= 0; k--) {  // backward: L^T x = y
    float xk = __shfl_sync(0xffffffffu, k < 32 ? y0 : y1, k & 31) / L[TRI(k, k)];
    if (r0 == k) y0 = xk; else if (r0 < k) y0 -= L[TRI(k, r0)] * xk;
    if (r1 == k) y1 = xk; else if (has1 && r1 < k) y1 -= L[TRI(k, r1)] * xk;
  }
  b[r0] = y0;
  if (has1) b[r1] = y1;
  __syncwarp();
}
"""


def chol_bcast_device(forest=False):
    """Broadcast Cholesky factor+solve (32 < NV <= 35) and blocked resolve (chol_back32, chol_solve_bcast,
    chol_resolve). When forest=True, enables the CHOL_BCAST_WIDE guards for 36 <= NV <= 48."""
    head = (
        "// CHOL_BCAST_WIDE: chol_solve_bcast_wide (below) for 36 <= NV <= 48; with it chol_back32 / chol_resolve (NEWTON_REUSE_WIDE)\n"
        "#ifndef CHOL_BCAST_WIDE\n"
        "#if FEAT_CHOL_BLK && NV <= 48\n"
        "#define CHOL_BCAST_WIDE 0  // (DK_FOREST_CHOL_BLK)\n"
        "#else\n"
        "#define CHOL_BCAST_WIDE (NV >= 36 && NV <= 48)\n"
        "#endif\n"
        "#endif\n"
        "#if NV > 32 && NV <= 35 || CHOL_BCAST_WIDE\n"
    ) if forest else "#if NV > 32 && NV <= 35\n"
    bcast_open = "#if NV <= 35\n" if forest else ""
    bcast_close = "#endif  // NV <= 35\n" if forest else ""
    resolve_sig = (
        "#if CHOL_BCAST_WIDE\n"
        "__device__ __forceinline__ void chol_resolve(const float* L, float* b, int lane, float* cb) {\n"
        "#else\n"
        "__device__ __noinline__ void chol_resolve(const float* L, float* b, int lane, float* cb) {\n"
        "#endif\n"
    ) if forest else "__device__ __noinline__ void chol_resolve(const float* L, float* b, int lane, float* cb) {\n"
    return (
        head
        + r"""#define CHOL_NT (NV - 32)  // tail rows
// The arithmetic below is written with explicit roundings (FMS: c - a b in one fma; MUL): ptxas otherwise fuses
// mul / add pairs depending on the calling kernel, and k_substep, k_pre and k_post must agree bitwise
#define FMS(a, b, c) __fmaf_rn(-(a), (b), (c))
#define MUL(a, b) __fmul_rn((a), (b))
// rsqrtf for a normal argument (x >= 2^-126): the bare MUFU.RSQ without rsqrtf's scaling of denormals (same result)
__device__ __forceinline__ float rsqrt_normal(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// backward substitution L' x = y on rows 0..31 in blocks of 8 (lane r: y_r in, x_r out; the contributions of rows 32..
// already subtracted): a block's own triangle is solved redundantly on every lane (broadcast loads of L; rinv: the
// reciprocal pivots in shared memory), then each lane updates its row: one round of shuffles per block, not per row
__device__ __forceinline__ float chol_back32(const float* L, const float* rinv, float y, int lane) {
#pragma unroll
  for (int kb = 24; kb >= 0; kb -= 8) {
    float xb[8];
#pragma unroll
    for (int j = 0; j < 8; j++) xb[j] = __shfl_sync(0xffffffffu, y, kb + j);
#pragma unroll
    for (int j = 7; j >= 0; j--) {
      float t = xb[j];
#pragma unroll
      for (int i = j + 1; i < 8; i++) t = FMS(L[TRI(kb + i, kb + j)], xb[i], t);
      xb[j] = MUL(t, rinv[kb + j]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++)
      y = lane < kb ? FMS(L[TRI(kb + j, min(lane, kb + j))], xb[j], y) : (lane == kb + j ? xb[j] : y);
  }
  return y;
}

"""
        + bcast_open
        + r"""__device__ __noinline__ void chol_solve_bcast(const float* A, float* L, float* b, int lane, float* cb) {
  static_assert(NV > 32 && NV <= 35, "a tail of 1..3 rows");
  const int r = lane;
  float a[32];  // a[m] = A[r][k + m] at step k (entries right of the diagonal: bounded garbage, never read as L)
#pragma unroll
  for (int j = 0; j < 32; j++) a[j] = j <= r ? A[TRI(r, j)] : 0.f;
  float T[CHOL_NT], tb[CHOL_NT * (CHOL_NT + 1) / 2], bt[CHOL_NT];  // A[32 + t][r]; the tail block (packed); b tail
#pragma unroll
  for (int t = 0; t < CHOL_NT; t++) {
    T[t] = A[TRI(32 + t, r)];
    bt[t] = b[32 + t];
#pragma unroll
    for (int u = 0; u <= t; u++) tb[t * (t + 1) / 2 + u] = A[TRI(32 + t, 32 + u)];
  }
  float y = b[r], myinv = 0.f;
  __syncwarp();
  float dn = a[0];  // the next pivot (lane k at step k): the diagonal after the updates so far
#pragma unroll 2
  for (int k = 0; k < 32; k++) {
    float* buf = cb + (k & 1) * 36;  // double buffered: [0, 4) L[32 + t][k], y_k; 4 + (j - k - 1): L[j][k], k < j < 32
    float dkk = fmaxf(__shfl_sync(0xffffffffu, dn, k), 1e-30f);
    float inv = rsqrt_normal(dkk);
    inv = MUL(inv, FMS(MUL(MUL(0.5f, dkk), inv), inv, 1.5f));  // one Newton step: about full float precision
    float d = MUL(dkk, inv);
    float l = r > k ? MUL(a[0], inv) : (r == k ? d : 0.f);
    if (r >= k) L[TRI(r, k)] = l;
    if (r == k) {
      myinv = inv;
      y = MUL(y, inv);
      float tw[4] = {0.f, 0.f, 0.f, y};
#pragma unroll
      for (int t = 0; t < CHOL_NT; t++) { T[t] = MUL(T[t], inv); L[TRI(32 + t, k)] = T[t]; tw[t] = T[t]; }
      *reinterpret_cast<float4*>(buf) = make_float4(tw[0], tw[1], tw[2], tw[3]);
      l = 0.f;  // the pivot row takes no part in the trailing update
    }
    if (r > k) buf[4 + r - k - 1] = l;
    dn = FMS(l, l, a[1]);  // lane k + 1: its next diagonal (= a[0] after the shift below)
    __syncwarp();
    float4 tv = *reinterpret_cast<const float4*>(buf);
    float tl[3] = {tv.x, tv.y, tv.z};
    y = FMS(l, tv.w, y);
#pragma unroll
    for (int t = 0; t < CHOL_NT; t++) {
      T[t] = FMS(tl[t], l, T[t]);
      bt[t] = FMS(tl[t], tv.w, bt[t]);
#pragma unroll
      for (int u = 0; u <= t; u++) tb[t * (t + 1) / 2 + u] = FMS(tl[t], tl[u], tb[t * (t + 1) / 2 + u]);
    }
#pragma unroll
    for (int g = 1; g < 32; g += 4) {
      float4 c = *reinterpret_cast<const float4*>(buf + 4 + g - 1);
      a[g - 1] = FMS(l, c.x, a[g]);
      if (g + 1 < 32) a[g] = FMS(l, c.y, a[g + 1]);
      if (g + 2 < 32) a[g + 1] = FMS(l, c.z, a[g + 2]);
      if (g + 3 < 32) a[g + 2] = FMS(l, c.w, a[g + 3]);
    }
  }
  float dt[CHOL_NT], it[CHOL_NT], xt[CHOL_NT];  // the tail block's factor and solve, on every lane
#pragma unroll
  for (int t = 0; t < CHOL_NT; t++) {
    float s = tb[t * (t + 1) / 2 + t];
#pragma unroll
    for (int u = 0; u < t; u++) s = FMS(tb[t * (t + 1) / 2 + u], tb[t * (t + 1) / 2 + u], s);
    float dkk = fmaxf(s, 1e-30f), inv = rsqrt_normal(dkk);
    inv = MUL(inv, FMS(MUL(MUL(0.5f, dkk), inv), inv, 1.5f));
    dt[t] = MUL(dkk, inv); it[t] = inv;
#pragma unroll
    for (int v = t + 1; v < CHOL_NT; v++) {
      float e = tb[v * (v + 1) / 2 + t];
#pragma unroll
      for (int u = 0; u < t; u++) e = FMS(tb[v * (v + 1) / 2 + u], tb[t * (t + 1) / 2 + u], e);
      tb[v * (v + 1) / 2 + t] = MUL(e, inv);
    }
    float yt = bt[t];
#pragma unroll
    for (int u = 0; u < t; u++) yt = FMS(tb[t * (t + 1) / 2 + u], xt[u], yt);
    xt[t] = MUL(yt, inv);  // forward
  }
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < CHOL_NT; t++) {
#pragma unroll
      for (int u = 0; u < t; u++) L[TRI(32 + t, 32 + u)] = tb[t * (t + 1) / 2 + u];
      L[TRI(32 + t, 32 + t)] = dt[t];
    }
  }
#pragma unroll
  for (int t = CHOL_NT - 1; t >= 0; t--) {  // backward on the tail
    float x = xt[t];
#pragma unroll
    for (int v = t + 1; v < CHOL_NT; v++) x = FMS(tb[v * (v + 1) / 2 + t], xt[v], x);
    xt[t] = MUL(x, it[t]);
  }
#pragma unroll
  for (int t = 0; t < CHOL_NT; t++) y = FMS(T[t], xt[t], y);
  __syncwarp();
#pragma unroll 4
  for (int k = 31; k >= 0; k--) {
    float xk = __shfl_sync(0xffffffffu, MUL(y, myinv), k);
    float lk = r < k ? L[TRI(k, r)] : 0.f;
    y = r == k ? xk : FMS(lk, xk, y);
  }
  b[r] = y;
  if (lane == 0) {  // (lane t writing entry t became a dynamically indexed local array)
#pragma unroll
    for (int t = 0; t < CHOL_NT; t++) b[32 + t] = xt[t];
  }
  __syncwarp();
}
"""
        + bcast_close
        + "\n// x = (L L')^-1 b in place with a factor L from CHOL_SOLVE (packed lower triangle, true diagonal)\n"
        + resolve_sig
        + r"""  const int r = lane;
  float* rinv = cb;
  rinv[r] = 1.f / L[TRI(r, r)];
  if (r < CHOL_NT) rinv[32 + r] = 1.f / L[TRI(32 + r, 32 + r)];
  const int r1 = min(32 + r, NV - 1);  // lanes 0 .. CHOL_NT - 1: tail row 32 + r (y1); others a valid dummy row
  float y = b[r], y1 = b[r1];
  const int tr = TRI(r, 0), tr1 = TRI(r1, 0);
  __syncwarp();
#pragma unroll
  for (int kb = 0; kb < 32; kb += 8) {  // forward: L y = b on rows 0..31
    float yb[8];
#pragma unroll
    for (int j = 0; j < 8; j++) yb[j] = __shfl_sync(0xffffffffu, y, kb + j);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float t = yb[j];
#pragma unroll
      for (int i = 0; i < j; i++) t = FMS(L[TRI(kb + j, kb + i)], yb[i], t);
      yb[j] = MUL(t, rinv[kb + j]);
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      y = r >= kb + 8 ? FMS(L[tr + min(kb + j, r)], yb[j], y) : (r == kb + j ? yb[j] : y);
      y1 = FMS(L[tr1 + kb + j], yb[j], y1);
    }
  }
  float yt[CHOL_NT];  // the tail rows on every lane: forward, backward, then their part of rows 0..31
#pragma unroll
  for (int t = 0; t < CHOL_NT; t++) {
    float u = __shfl_sync(0xffffffffu, y1, t);
#pragma unroll
    for (int i = 0; i < t; i++) u = FMS(L[TRI(32 + t, 32 + i)], yt[i], u);
    yt[t] = MUL(u, rinv[32 + t]);
  }
#pragma unroll
  for (int t = CHOL_NT - 1; t >= 0; t--) {
    float u = yt[t];
#pragma unroll
    for (int i = t + 1; i < CHOL_NT; i++) u = FMS(L[TRI(32 + i, 32 + t)], yt[i], u);
    yt[t] = MUL(u, rinv[32 + t]);
  }
#pragma unroll
  for (int t = 0; t < CHOL_NT; t++) y = FMS(L[TRI(32 + t, r)], yt[t], y);
  y = chol_back32(L, rinv, y, lane);
  b[r] = y;
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < CHOL_NT; t++) b[32 + t] = yt[t];
  }
  __syncwarp();
}
#undef FMS
#undef MUL
#endif
"""
    )


CHOL_SOLVE_WARP = r"""// solve L L^T x = b in place (b in shared memory) with the factor from chol_warp
__device__ __forceinline__ void chol_solve_warp(const float* L, float* b, int lane) {
  for (int k = 0; k < NV; k++) {  // forward: L y = b
    if (lane == 0) b[k] /= L[k * NV + k];
    __syncwarp();
    for (int i = k + 1 + lane; i < NV; i += 32) b[i] -= L[i * NV + k] * b[k];
    __syncwarp();
  }
  for (int k = NV - 1; k >= 0; k--) {  // backward: L^T x = y
    if (lane == 0) b[k] /= L[k * NV + k];
    __syncwarp();
    for (int i = lane; i < k; i += 32) b[i] -= L[k * NV + i] * b[k];
    __syncwarp();
  }
}
"""


def adj_tri_device(forest=False):
    """Adjoint packed-triangular solver (LANE_BOUND, rcp_step, div_fast, tri_solve_packed, tri_mul_llt)."""
    wide_guard = (
        "#ifndef DK_ADJ_TRI_BLOCKED_WIDE\n"
        "#define DK_ADJ_TRI_BLOCKED_WIDE 0\n"
        "#endif\n"
        "#if DK_ADJ_TRI_BLOCKED || DK_ADJ_TRI_BLOCKED_WIDE\n"
        "#if DK_ADJ_TRI_BLOCKED_WIDE && NV >= 36\n"
        'static_assert(NV <= 48, "rows 0..31 on the lanes, a tail of 4..16 rows on every lane");\n'
        "#else\n"
        'static_assert(NV > 32 && NV <= 35, "rows 0..31 on the lanes, a tail of 1..3 rows on every lane");\n'
        "#endif\n"
    ) if forest else (
        "#if DK_ADJ_TRI_BLOCKED\n"
        'static_assert(NV > 32 && NV <= 35, "rows 0..31 on the lanes, a tail of 1..3 rows on every lane");\n'
    )
    return (
        r"""#define LANE_BOUND(lane) __builtin_assume((lane) >= 0 && (lane) < 32)

// y / d via branchless reciprocal + Newton + residual step (matches IEEE div.rn.f32 for normal operands |y| >= 2^-102)
__device__ __forceinline__ float rcp_step(float d) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
  return __fmaf_rn(r, __fmaf_rn(-d, r, 1.f), r);
}
__device__ __forceinline__ float div_fast(float y, float d, float r2) {
  const float q = __fmaf_rn(y, r2, 0.f);
  return __fmaf_rn(r2, __fmaf_rn(-d, q, y), q);
}

// x = (L L')^-1 b in place for packed lower-triangular L (TRI) in shared memory and shared NV vector b
#ifndef DK_ADJ_TRI_BLOCKED
#define DK_ADJ_TRI_BLOCKED (NV > 32 && NV <= 35)
#endif
"""
        + wide_guard
        + r"""#define TRI_NT (NV - 32)  // tail rows
__device__ __noinline__ void tri_solve_packed(const float* L, float* b, int lane) {
  const int r = lane, r1 = min(32 + lane, NV - 1);  // lanes 0 .. TRI_NT - 1: tail row 32 + lane (y1); others a dummy
  const int tr = TRI(r, 0), tr1 = TRI(r1, 0);  // the rows' starts
  __syncwarp();
  float y = b[r], y1 = b[r1];
#pragma unroll
  for (int kb = 0; kb < 32; kb += 8) {  // forward: L y = b on rows 0..31
    float yb[8];
#pragma unroll
    for (int j = 0; j < 8; j++) yb[j] = __shfl_sync(0xffffffffu, y, kb + j);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      float u = yb[j];
#pragma unroll
      for (int i = 0; i < j; i++) u = u - L[TRI(kb + j, kb + i)] * yb[i];
      const float d = L[TRI(kb + j, kb + j)];
      yb[j] = div_fast(u, d, rcp_step(d));
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
      y = r >= kb + 8 ? y - L[tr + min(kb + j, r)] * yb[j] : (r == kb + j ? yb[j] : y);
      y1 = y1 - L[tr1 + kb + j] * yb[j];
    }
  }
  float yt[TRI_NT];  // the tail rows on every lane: forward, backward, then their part of rows 0..31
#pragma unroll
  for (int t = 0; t < TRI_NT; t++) {
    float u = __shfl_sync(0xffffffffu, y1, t);
#pragma unroll
    for (int i = 0; i < t; i++) u = u - L[TRI(32 + t, 32 + i)] * yt[i];
    const float d = L[TRI(32 + t, 32 + t)];
    yt[t] = div_fast(u, d, rcp_step(d));
  }
#pragma unroll
  for (int t = TRI_NT - 1; t >= 0; t--) {
    float u = yt[t];
#pragma unroll
    for (int i = TRI_NT - 1; i > t; i--) u = u - L[TRI(32 + i, 32 + t)] * yt[i];
    const float d = L[TRI(32 + t, 32 + t)];
    yt[t] = div_fast(u, d, rcp_step(d));
  }
#pragma unroll
  for (int t = TRI_NT - 1; t >= 0; t--) y = y - L[TRI(32 + t, r)] * yt[t];
#pragma unroll
  for (int kb = 24; kb >= 0; kb -= 8) {  // backward: L' x = y on rows 0..31
    float xb[8];
#pragma unroll
    for (int j = 0; j < 8; j++) xb[j] = __shfl_sync(0xffffffffu, y, kb + j);
#pragma unroll
    for (int j = 7; j >= 0; j--) {
      float u = xb[j];
#pragma unroll
      for (int i = 7; i > j; i--) u = u - L[TRI(kb + i, kb + j)] * xb[i];
      const float d = L[TRI(kb + j, kb + j)];
      xb[j] = div_fast(u, d, rcp_step(d));
    }
#pragma unroll
    for (int j = 7; j >= 0; j--)
      y = r < kb ? y - L[TRI(kb + j, min(r, kb + j))] * xb[j] : (r == kb + j ? xb[j] : y);
  }
  __syncwarp();
  b[r] = y;
  if (lane == 0) {  // (lane t writing entry 32 + t would index yt dynamically)
#pragma unroll
    for (int t = 0; t < TRI_NT; t++) b[32 + t] = yt[t];
  }
  __syncwarp();
}
#undef TRI_NT
#else
__device__ __noinline__ void tri_solve_packed(const float* L, float* b, int lane) {
  static_assert(NV <= 64, "two entries per lane");
  const int r0 = lane, r1 = min(lane + 32, NV - 1);  // r1: clamped to a valid row (only lanes with has1 use it)
  const bool has1 = lane + 32 < NV;
  const int t0 = TRI(r0, 0), t1 = TRI(r1, 0);  // the rows' starts
  __syncwarp();
  float y0 = b[r0], y1 = has1 ? b[r1] : 0.f;
#pragma unroll 5
  for (int k = 0; k < NV; k++) {  // forward: L y = b
    const float d = L[TRI(k, k)], l0 = L[t0 + min(k, r0)], l1 = L[t1 + min(k, r1)];
    const float yk = div_fast(__shfl_sync(0xffffffffu, k < 32 ? y0 : y1, k & 31), d, rcp_step(d));
    y0 = r0 == k ? yk : (r0 > k ? y0 - l0 * yk : y0);
    y1 = r1 == k ? yk : (has1 && r1 > k ? y1 - l1 * yk : y1);
  }
#pragma unroll 5
  for (int k = NV - 1; k >= 0; k--) {  // backward: L' x = y
    const int tk = TRI(k, 0);
    const float d = L[tk + k], l0 = L[tk + min(r0, k)], l1 = L[tk + min(r1, k)];
    const float xk = div_fast(__shfl_sync(0xffffffffu, k < 32 ? y0 : y1, k & 31), d, rcp_step(d));
    y0 = r0 == k ? xk : (r0 < k ? y0 - l0 * xk : y0);
    y1 = r1 == k ? xk : (has1 && r1 < k ? y1 - l1 * xk : y1);
  }
  __syncwarp();
  b[r0] = y0;
  if (has1) b[r1] = y1;
  __syncwarp();
}
#endif

// out = L (L' x) for a packed lower-triangular L (Q x for L = L_Q); tmp: NV scratch; all shared (-DDK_ADJ_DEBUG: |M a*|)
__device__ void tri_mul_llt(const float* L, const float* x, float* tmp, float* out, int lane) {
  for (int j = lane; j < NV; j += 32) {  // tmp = L' x, column j
    float acc = 0.f;
    for (int i = j; i < NV; i++) acc += L[TRI(i, j)] * x[i];
    tmp[j] = acc;
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {  // out = L tmp, row i
    float acc = 0.f;
    for (int j = 0; j <= i; j++) acc += L[TRI(i, j)] * tmp[j];
    out[i] = acc;
  }
  __syncwarp();
}
"""
    )
