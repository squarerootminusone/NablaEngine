// @section warp_reg_compact
// in-place Cholesky A = L L^T (lower triangle of a dense NV x NV shared matrix) by one warp, left-looking (Crout):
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
// @section solve_warp
// solve L L^T x = b in place (b in shared memory) with the factor from chol_warp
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
