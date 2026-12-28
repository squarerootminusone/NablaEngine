#define LANE_BOUND(lane) __builtin_assume((lane) >= 0 && (lane) < 32)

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
@@WIDE_GUARD@@#define TRI_NT (NV - 32)  // tail rows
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
#ifndef DK_ADJ_TRI_BLOCKED_64
#define DK_ADJ_TRI_BLOCKED_64 (NV > 48 && NV <= 64)
#endif
#if DK_ADJ_TRI_BLOCKED_64
// blocks of 8 columns; every row subtracts the same terms in the same order as column by column (same bits)
__device__ __noinline__ void tri_solve_packed(const float* L, float* b, int lane) {
  static_assert(NV > 32 && NV <= 64, "two entries per lane");
  const int r0 = lane;
  const int r1 = min(lane + 32, NV - 1);  // clamped to a valid row (its y1 is not written back)
  const bool has1 = lane + 32 < NV;
  const int t0 = TRI(r0, 0), t1 = TRI(r1, 0);  // the rows' starts
  __syncwarp();
  float y0 = b[r0], y1 = has1 ? b[r1] : 0.f;
#pragma unroll
  for (int kb = 0; kb < NV; kb += 8) {  // forward: L y = b
    const int n = NV - kb < 8 ? NV - kb : 8;
    float yb[8];
#pragma unroll
    for (int j = 0; j < n; j++) yb[j] = __shfl_sync(0xffffffffu, kb < 32 ? y0 : y1, (kb + j) & 31);
#pragma unroll
    for (int j = 0; j < n; j++) {
      float u = yb[j];
#pragma unroll
      for (int i = 0; i < j; i++) u = u - L[TRI(kb + j, kb + i)] * yb[i];
      const float d = L[TRI(kb + j, kb + j)];
      yb[j] = div_fast(u, d, rcp_step(d));
    }
#pragma unroll
    for (int j = 0; j < n; j++) {
      if (kb < 32) y0 = r0 >= kb + n ? y0 - L[t0 + min(kb + j, r0)] * yb[j] : (r0 == kb + j ? yb[j] : y0);
      y1 = r1 >= kb + n ? y1 - L[t1 + min(kb + j, r1)] * yb[j] : (r1 == kb + j ? yb[j] : y1);
    }
  }
#pragma unroll
  for (int kb = (NV - 1) / 8 * 8; kb >= 0; kb -= 8) {  // backward: L' x = y
    const int n = NV - kb < 8 ? NV - kb : 8;
    float xb[8];
#pragma unroll
    for (int j = 0; j < n; j++) xb[j] = __shfl_sync(0xffffffffu, kb < 32 ? y0 : y1, (kb + j) & 31);
#pragma unroll
    for (int j = n - 1; j >= 0; j--) {
      float u = xb[j];
#pragma unroll
      for (int i = n - 1; i > j; i--) u = u - L[TRI(kb + i, kb + j)] * xb[i];
      const float d = L[TRI(kb + j, kb + j)];
      xb[j] = div_fast(u, d, rcp_step(d));
    }
#pragma unroll
    for (int j = n - 1; j >= 0; j--) {
      y0 = r0 < kb ? y0 - L[TRI(kb + j, min(r0, kb))] * xb[j] : (r0 == kb + j ? xb[j] : y0);
      if (kb >= 32) y1 = r1 < kb ? y1 - L[TRI(kb + j, min(r1, kb))] * xb[j] : (r1 == kb + j ? xb[j] : y1);
    }
  }
  __syncwarp();
  b[r0] = y0;
  if (has1) b[r1] = y1;
  __syncwarp();
}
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
