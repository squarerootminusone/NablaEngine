@@HEAD@@#define CHOL_NT (NV - 32)  // tail rows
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

@@BCAST_OPEN@@__device__ __noinline__ void chol_solve_bcast(const float* A, float* L, float* b, int lane, float* cb) {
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
@@BCAST_CLOSE@@
// x = (L L')^-1 b in place with a factor L from CHOL_SOLVE (packed lower triangle, true diagonal)
@@RESOLVE_SIG@@  const int r = lane;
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
