// @section fwd_body
// forward kinematics and velocity / acceleration propagation of body b from its parent's state. Explicit roundings
// (RMUL ...): the forward (substep_pre, with qacc = 0) and the adjoint (adj_poses, at a*) compute the same bits
__device__ __forceinline__ void fwd_body(int b, const float* Qp, const float* Xp, const float* Wp, const float* Vp,
                                         const float* ALp, const float* Ap, const float* qpos, const float* qvel,
                                         const float* qacc, float* Q, float* X, float* W, float* V, float* AL,
                                         float* A) {
  const int jt = JT_OF(b);
  if (jt == JFREE) {  // free root: world position, quaternion, world linear / local angular velocity
    const float* qp = qpos + c_qadr[b];
    const float* qv = qvel + c_dadr[b];
    const float* qa = qacc + c_dadr[b];
    float n = rsqrtf(RFMA(qp[6], qp[6], RFMA(qp[5], qp[5], RFMA(qp[3], qp[3], RMUL(qp[4], qp[4])))));
    for (int k = 0; k < 4; k++) Q[k] = RMUL(qp[3 + k], n);
#if FEAT_WORLD_FORCES && PW_GRAV >= 0
    for (int k = 0; k < 3; k++) { X[k] = qp[k]; V[k] = qv[k]; A[k] = RSUB(qa[k], -Ap[k]); }
#else
    for (int k = 0; k < 3; k++) { X[k] = qp[k]; V[k] = qv[k]; A[k] = RSUB(qa[k], c_grav[k]); }
#endif
    qrot_rn(Q, qv + 3, W);
    qrot_rn(Q, qa + 3, AL);
    return;
  }
  float q0[4];
  fwd_hinge_pos(Qp, Xp, c_quat + 4 * b, c_pos + 3 * b, q0, X);
  float qj = qpos[c_qadr[b]], qd = qvel[c_dadr[b]], qdd = qacc[c_dadr[b]];
  if (jt == JSLIDE) {  // slide: X += R ax q; W = Wp, AL = ALp; V, A of the moving origin
    float aw[3], r[3], u[3], u2[3], wr[3], awd[3], c2[3];
    for (int k = 0; k < 4; k++) Q[k] = q0[k];
    qrot_rn(Q, c_axis + 3 * b, aw);
    for (int k = 0; k < 3; k++) { X[k] = RFMA(aw[k], qj, X[k]); r[k] = RSUB(X[k], Xp[k]); awd[k] = RMUL(aw[k], qd); }
    for (int k = 0; k < 3; k++) { W[k] = Wp[k]; AL[k] = ALp[k]; }
    cross_rn(Wp, r, wr);
    for (int k = 0; k < 3; k++) V[k] = RADD(RADD(Vp[k], wr[k]), awd[k]);
    cross_rn(ALp, r, u);
    cross_rn(Wp, wr, u2);
    cross_rn(Wp, awd, c2);
    for (int k = 0; k < 3; k++)
      A[k] = RFMA(aw[k], qdd, RADD(RADD(RADD(Ap[k], u[k]), u2[k]), RMUL(2.f, c2[k])));
    return;
  }
  float ha[4];
  fwd_hinge_rot(qj, c_axis + 3 * b, ha);
  fwd_hinge_rest(q0, ha, c_axis + 3 * b, qd, qdd, Xp, Wp, Vp, ALp, Ap, Q, X, W, V, AL, A);
}

// Pose-only forward kinematics (bitwise identical Q, X to fwd_body; skips W, V, AL, A for k_pre_a PHASE 1)
__device__ __forceinline__ void fwd_body_pos(int b, const float* Qp, const float* Xp, const float* qpos,
                                             float* Q, float* X) {
  const int jt = JT_OF(b);
  if (jt == JFREE) {
    const float* qp = qpos + c_qadr[b];
    float n = rsqrtf(RFMA(qp[6], qp[6], RFMA(qp[5], qp[5], RFMA(qp[3], qp[3], RMUL(qp[4], qp[4])))));
    for (int k = 0; k < 4; k++) Q[k] = RMUL(qp[3 + k], n);
    for (int k = 0; k < 3; k++) X[k] = qp[k];
    return;
  }
  float q0[4];
  fwd_hinge_pos(Qp, Xp, c_quat + 4 * b, c_pos + 3 * b, q0, X);
  float qj = qpos[c_qadr[b]];
  if (jt == JSLIDE) {
    float aw[3];
    for (int k = 0; k < 4; k++) Q[k] = q0[k];
    qrot_rn(Q, c_axis + 3 * b, aw);
    for (int k = 0; k < 3; k++) X[k] = RFMA(aw[k], qj, X[k]);
    return;
  }
  float ha[4];
  fwd_hinge_rot(qj, c_axis + 3 * b, ha);
  qmul_rn(q0, ha, Q);
}

// @section torques
__device__ __forceinline__ void torques(int b, const float* Q, const float* F, const float* N, float* qfrc) {
  const int jt = JT_OF(b);
  if (jt == JFREE) {
    float l[3];
    qrot_inv(Q, N, l);
    float* o = qfrc + c_dadr[b];
    for (int k = 0; k < 3; k++) { o[k] = F[k]; o[3 + k] = l[k]; }
  } else {
    float aw[3];
    qrot(Q, c_axis + 3 * b, aw);
    qfrc[c_dadr[b]] = dot3(aw, jt == JSLIDE ? F : N);
  }
}

// @section dof_motion
// motion subspace of dof t of body k about O: w (angular), v (velocity of the point O); a free body's O is its origin
__device__ __forceinline__ void dof_motion(int k, int t, const float* Q, const float* X, const float* O, float* w,
                                           float* v) {
  if (JT_OF(k) == JSLIDE) {
    qrot(Q, c_axis + 3 * k, v);
    w[0] = w[1] = w[2] = 0.f;
    return;
  }
  if (JT_OF(k) == JFREE) {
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

// @section cholesky
// Wide broadcast variant (same contract as chol_solve_bcast; cb: CHOL_CB floats of 16-byte aligned shared scratch) for
// 36 <= NV <= 48, e.g. a humanoid with a free object. Rows 0..31 as in chol_solve_bcast (lane r: row r in registers,
// shifted, column k broadcast through the double-buffered scratch together with the tail entries L[32 + t][k] and
// y_k), the WT = NV - 32 tail rows held transposed (lane r: A[32 + t][r]), but without the tail block on every lane:
// after the 32 steps the Schur complement S = A22 - L21 L21' and the tail's right-hand side b2 - L21 y1 are formed once,
// one entry per lane and round (dot products of length 32 over the rows of L21 in shared memory, in the order of the
// rank-1 updates: the same roundings as updating them step by step), written in place of A22 / b2; then lane t < WT
// factors and solves row t of S as chol_solve_small does (column broadcast through the scratch), and the backward
// solve runs column by column (tail, then rows 0..31). -DCHOL_BCAST_WIDE=0: the previous CHOL_SOLVE for these sizes
// (chol_solve_compact below Ampere, chol_solve_reg from Ampere on)
#if CHOL_BCAST_WIDE
#define CHOL_WT (NV - 32)                      // tail rows
#define CHOL_WH ((CHOL_WT + 4) / 4 * 4)        // a step's header: L[32 + t][k] (t < WT), y_k, padded to float4
#define CHOL_WS (CHOL_WH + 32)                 // one buffer: the header, then L[j][k] at CHOL_WH + (j - k - 1)
#define CHOL_CB (2 * CHOL_WS)                  // the scratch (Sim::cbuf and the like)
#define WFMS(a, b, c) __fmaf_rn(-(a), (b), (c))  // explicit roundings, as chol_solve_bcast
#define WMUL(a, b) __fmul_rn((a), (b))
__device__ __forceinline__ float rsqrt_normal_w(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __noinline__ void chol_solve_bcast_wide(const float* A, float* L, float* b, int lane, float* cb) {
  static_assert(NV >= 36 && NV <= 48, "a tail of 4..16 rows");
  const int r = lane;
  float a[32];  // a[m] = A[r][k + m] at step k (entries right of the diagonal: bounded garbage, never read as L)
#pragma unroll
  for (int j = 0; j < 32; j++) a[j] = j <= r ? A[TRI(r, j)] : 0.f;
  float T[CHOL_WT];  // A[32 + t][r], updated to L[32 + t][r]
#pragma unroll
  for (int t = 0; t < CHOL_WT; t++) T[t] = A[TRI(32 + t, r)];
  float y = b[r], myinv = 0.f;
  __syncwarp();
  float dn = a[0];  // the next pivot (lane k at step k)
#pragma unroll 2
  for (int k = 0; k < 32; k++) {
    float* buf = cb + (k & 1) * CHOL_WS;
    float dkk = fmaxf(__shfl_sync(0xffffffffu, dn, k), 1e-30f);
    float inv = rsqrt_normal_w(dkk);
    inv = WMUL(inv, WFMS(WMUL(WMUL(0.5f, dkk), inv), inv, 1.5f));  // one Newton step
    float d = WMUL(dkk, inv);
    float l = r > k ? WMUL(a[0], inv) : (r == k ? d : 0.f);
    if (r >= k) L[TRI(r, k)] = l;
    if (r == k) {
      myinv = inv;
      y = WMUL(y, inv);
      float tw[CHOL_WH];
#pragma unroll
      for (int t = 0; t < CHOL_WH; t++) tw[t] = 0.f;
#pragma unroll
      for (int t = 0; t < CHOL_WT; t++) { T[t] = WMUL(T[t], inv); L[TRI(32 + t, k)] = T[t]; tw[t] = T[t]; }
      tw[CHOL_WT] = y;
#pragma unroll
      for (int t = 0; t < CHOL_WH; t += 4)
        *reinterpret_cast<float4*>(buf + t) = make_float4(tw[t], tw[t + 1], tw[t + 2], tw[t + 3]);
      l = 0.f;  // the pivot row takes no part in the trailing update
    }
    if (r > k) buf[CHOL_WH + r - k - 1] = l;
    dn = WFMS(l, l, a[1]);  // lane k + 1: its next diagonal
    __syncwarp();
    float tl[CHOL_WH];
#pragma unroll
    for (int t = 0; t < CHOL_WH; t += 4) {
      float4 v = *reinterpret_cast<const float4*>(buf + t);
      tl[t] = v.x; tl[t + 1] = v.y; tl[t + 2] = v.z; tl[t + 3] = v.w;
    }
    y = WFMS(l, tl[CHOL_WT], y);
#pragma unroll
    for (int t = 0; t < CHOL_WT; t++) T[t] = WFMS(tl[t], l, T[t]);
#pragma unroll
    for (int g = 1; g < 32; g += 4) {
      float4 c = *reinterpret_cast<const float4*>(buf + CHOL_WH + g - 1);
      a[g - 1] = WFMS(l, c.x, a[g]);
      if (g + 1 < 32) a[g] = WFMS(l, c.y, a[g + 1]);
      if (g + 2 < 32) a[g + 1] = WFMS(l, c.z, a[g + 2]);
      if (g + 3 < 32) a[g + 2] = WFMS(l, c.w, a[g + 3]);
    }
  }
  b[r] = y;  // y_r of rows 0..31, read by the tail's right-hand side
  __syncwarp();
  // S = A22 - L21 L21' (packed, entry e < WT (WT + 1) / 2) and b2 - L21 y1 (entry WT (WT + 1) / 2 + t): each entry read
  // and written by one lane, in place (A22 / b2 are read nowhere else, L21 and y1 are in columns / entries < 32)
  constexpr int NS = CHOL_WT * (CHOL_WT + 1) / 2, NE = NS + CHOL_WT;
#pragma unroll
  for (int e0 = 0; e0 < NE; e0 += 32) {
    const int e = e0 + lane;
    if (e < NE) {
      int t = 0;
#pragma unroll
      for (int i = 1; i < CHOL_WT; i++) t = e >= i * (i + 1) / 2 ? i : t;
      const bool rhs = e >= NS;
      const int tr = rhs ? e - NS : t, u = e - t * (t + 1) / 2;
      const float* p = L + TRI(32 + tr, 0);
      const float* q = rhs ? b : L + TRI(32 + u, 0);
      float* out = rhs ? b + 32 + tr : L + TRI(32 + t, 32 + u);
      float s = rhs ? b[32 + tr] : A[TRI(32 + t, 32 + u)];
#pragma unroll
      for (int j = 0; j < 32; j++) s = WFMS(p[j], q[j], s);
      *out = s;
    }
  }
  __syncwarp();
  // the tail: lane t < WT holds row t of S (unshifted; the loop is unrolled), the forward solve inside the factorization
  const bool own = r < CHOL_WT;
  float s[CHOL_WT];
#pragma unroll
  for (int j = 0; j < CHOL_WT; j++) s[j] = own && j <= r ? L[TRI(32 + r, 32 + j)] : 0.f;
  float yt = own ? b[32 + r] : 0.f, tinv = 0.f;
  __syncwarp();
  dn = s[0];
#pragma unroll
  for (int k = 0; k < CHOL_WT; k++) {
    float* buf = cb + (k & 1) * 20;  // [0]: y_k; [j - k]: L[32 + j][32 + k], k < j < WT
    float dkk = fmaxf(__shfl_sync(0xffffffffu, dn, k), 1e-30f);
    float inv = rsqrt_normal_w(dkk);
    inv = WMUL(inv, WFMS(WMUL(WMUL(0.5f, dkk), inv), inv, 1.5f));
    float d = WMUL(dkk, inv);
    float l = r > k ? WMUL(s[k], inv) : (r == k ? d : 0.f);
    if (own && r >= k) L[TRI(32 + r, 32 + k)] = l;
    if (r == k) {
      tinv = inv;
      yt = WMUL(yt, inv);
      buf[0] = yt;
      l = 0.f;
    }
    if (own && r > k) buf[r - k] = l;
    if (k + 1 < CHOL_WT) dn = WFMS(l, l, s[k + 1]);
    __syncwarp();
    yt = WFMS(l, buf[0], yt);
#pragma unroll
    for (int j = k + 1; j < CHOL_WT; j++) s[j] = WFMS(l, buf[j - k], s[j]);
  }
  __syncwarp();
#pragma unroll
  for (int k = CHOL_WT - 1; k >= 0; k--) {  // backward on the tail: L22' x2 = y2, column by column
    float xk = __shfl_sync(0xffffffffu, WMUL(yt, tinv), k);
    float lk = r < k ? L[TRI(32 + k, 32 + r)] : 0.f;
    yt = r == k ? xk : WFMS(lk, xk, yt);
  }
#pragma unroll
  for (int t = CHOL_WT - 1; t >= 0; t--) y = WFMS(T[t], __shfl_sync(0xffffffffu, yt, t), y);  // y1 - L21' x2
  // backward on rows 0..31, as chol_solve_bcast
#pragma unroll 4
  for (int k = 31; k >= 0; k--) {
    float xk = __shfl_sync(0xffffffffu, WMUL(y, myinv), k);
    float lk = r < k ? L[TRI(k, r)] : 0.f;
    y = r == k ? xk : WFMS(lk, xk, y);
  }
  b[r] = y;
  if (own) b[32 + r] = yt;
  __syncwarp();
}
#undef WFMS
#undef WMUL
#endif
#ifndef CHOL_CB
#define CHOL_CB 72  // CHOL_SOLVE's scratch (floats): chol_solve_bcast's two buffers of 36
#endif

#if NV <= 32
// chol_solve_small: as chol_solve_bcast (lane r: row r of A in registers, shifted one entry per step so that the
// entry the step needs is a[0]; the column of L broadcast through the double-buffered scratch cb; the forward solve
// during the factorization, then the backward one column by column), for NV <= 32 rows and no tail. Explicit roundings
// (k_substep, k_pre and k_post must agree bitwise)
#define SFMS(a, b, c) __fmaf_rn(-(a), (b), (c))
#define SMUL(a, b) __fmul_rn((a), (b))
__device__ __noinline__ void chol_solve_small(const float* A, float* L, float* b, int lane, float* cb) {
  const int r = lane;
  const bool own = r < NV;
  float a[32];  // a[m] = A[r][k + m] at step k (entries right of the diagonal: bounded garbage, never read as L)
#pragma unroll
  for (int j = 0; j < 32; j++) a[j] = (own && j <= r && j < NV) ? A[TRI(r, j)] : 0.f;
  float y = own ? b[r] : 0.f, myinv = 0.f;
  __syncwarp();
  float dn = a[0];  // the next pivot (lane k at step k)
#pragma unroll 2
  for (int k = 0; k < NV; k++) {
    float* buf = cb + (k & 1) * 36;  // [0]: y_k; [1 + (j - k - 1)]: L[j][k], k < j < 32
    float dkk = fmaxf(__shfl_sync(0xffffffffu, dn, k), 1e-30f);
    float inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(dkk));
    inv = SMUL(inv, SFMS(SMUL(SMUL(0.5f, dkk), inv), inv, 1.5f));  // one Newton step
    float d = SMUL(dkk, inv);
    float l = r > k ? SMUL(a[0], inv) : (r == k ? d : 0.f);
    if (own && r >= k) L[TRI(r, k)] = l;
    if (r == k) {
      myinv = inv;
      y = SMUL(y, inv);
      buf[0] = y;
      l = 0.f;  // the pivot row takes no part in the trailing update
    }
    if (r > k) buf[r - k] = l;
    dn = SFMS(l, l, a[1]);
    __syncwarp();
    y = SFMS(l, buf[0], y);
#pragma unroll
    for (int g = 1; g < 32; g++) a[g - 1] = SFMS(l, buf[g], a[g]);  // (buf[g] past the rows: zeros from those lanes)
  }
  __syncwarp();
#pragma unroll 4
  for (int k = NV - 1; k >= 0; k--) {  // backward: L' x = y
    float xk = __shfl_sync(0xffffffffu, SMUL(y, myinv), k);
    float lk = (r < k) ? L[TRI(k, r)] : 0.f;
    y = r == k ? xk : SFMS(lk, xk, y);
  }
  if (own) b[r] = y;
  __syncwarp();
}
#undef SFMS
#undef SMUL
#endif

// chol_solve_trees: the solve with a block-diagonal A, one block per kinematic tree (M and M + h kv: no coupling
// between trees without equality constraints or tendons), same contract as CHOL_SOLVE (A == L allowed). Lane t factors
// block t in registers (fully unrolled to MAXTD rows, a shorter block padded with identity rows: the same instructions
// on every lane), solves its part of b, and writes its block of L; the entries of L outside the blocks are zero.
// Explicit roundings (k_substep, k_pre and k_post must agree bitwise)
#if NTREE <= 32 && MAXTD <= 12
#define TFMS(a, b, c) __fmaf_rn(-(a), (b), (c))
#define TMUL(a, b) __fmul_rn((a), (b))
__device__ __noinline__ void chol_solve_trees(const float* A, float* L, float* b, int lane) {
  int o, n;
  TREE_OF(lane, o, n);
  float a[MAXTD * (MAXTD + 1) / 2], y[MAXTD], rinv[MAXTD];
#pragma unroll
  for (int i = 0; i < MAXTD; i++) {
#pragma unroll
    for (int j = 0; j <= i; j++) a[TRI(i, j)] = i < n ? A[TRI(o + i, o + j)] : (i == j ? 1.f : 0.f);
    y[i] = i < n ? b[o + i] : 0.f;
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32)  // the entries outside the blocks (zero in A too: A == L is safe)
    for (int j = 0, j1 = TREE_START(i); j < j1; j++) L[TRI(i, j)] = 0.f;
#pragma unroll
  for (int j = 0; j < MAXTD; j++) {  // factor (Cholesky-Crout, column j), with the forward solve
    float s = a[TRI(j, j)];
#pragma unroll
    for (int k = 0; k < j; k++) s = TFMS(a[TRI(j, k)], a[TRI(j, k)], s);
    float dkk = fmaxf(s, 1e-30f), inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(dkk));
    inv = TMUL(inv, TFMS(TMUL(TMUL(0.5f, dkk), inv), inv, 1.5f));  // one Newton step
    a[TRI(j, j)] = TMUL(dkk, inv);
    rinv[j] = inv;
#pragma unroll
    for (int i = j + 1; i < MAXTD; i++) {
      float e = a[TRI(i, j)];
#pragma unroll
      for (int k = 0; k < j; k++) e = TFMS(a[TRI(i, k)], a[TRI(j, k)], e);
      a[TRI(i, j)] = TMUL(e, inv);
    }
    float t = y[j];
#pragma unroll
    for (int k = 0; k < j; k++) t = TFMS(a[TRI(j, k)], y[k], t);
    y[j] = TMUL(t, inv);
  }
#pragma unroll
  for (int i = MAXTD - 1; i >= 0; i--) {  // backward: L' x = y
    float t = y[i];
#pragma unroll
    for (int k = i + 1; k < MAXTD; k++) t = TFMS(a[TRI(k, i)], y[k], t);
    y[i] = TMUL(t, rinv[i]);
  }
#pragma unroll
  for (int i = 0; i < MAXTD; i++) {
    if (i < n) {
      b[o + i] = y[i];
#pragma unroll
      for (int j = 0; j <= i; j++) L[TRI(o + i, o + j)] = a[TRI(i, j)];
    }
  }
  __syncwarp();
}
#undef TFMS
#undef TMUL
#endif

// which Cholesky the engine uses for M (CHOL_M_SOLVE: the smooth acceleration, implicitfast): chol_solve_trees by
// default where the trees allow it (two or more, at most 12 dofs each; -DCHOL_TREES=0: CHOL_SOLVE)
#ifndef CHOL_TREES
#define CHOL_TREES (NTREE >= 2 && NTREE <= 32 && MAXTD <= 12)
#endif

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
#ifndef CHOL_SMALL  // chol_solve_small below Ampere (a 22-dof two-arm robot: the Cholesky phases 3x faster than _compact),
// from Ampere on chol_solve_reg as the tree engine (RTX 3090: forest / tree forward 1.01-1.07 -> 0.91-0.98 on go1, go2, h1,
// spot), except the build targets sm_90 / sm_90a until verified there
// (DK_FOREST_SM90_SMALL: nablaengine.cuda.forest_hold_defines)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(DK_FOREST_SM90_SMALL)
#define CHOL_SMALL 0
#else
#define CHOL_SMALL (NV <= 32)
#endif
#endif
// (DK_FOREST_CHOL_BLK: chol_solve_blk, chol_resolve_blk for this NV, forest_engine.chol_blk)
// @slot chol_blk
#if CHOL_BCAST
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_bcast(A, L, b, lane, cb)
#elif CHOL_BCAST_WIDE
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_bcast_wide(A, L, b, lane, cb)
#elif CHOL_SMALL
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_small(A, L, b, lane, cb)
#elif CHOL_COMPACT
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_compact(A, L, b, lane)
#else
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_reg(A, L, b, lane)
#endif
// chol_solve_comps: CHOL_SOLVE for a Hessian whose trees are coupled by some contacts only (same contract, A == L
// allowed). The coupling is read from A (tree blocks with a nonzero entry), its transitive closure gives the connected
// components of trees; the natural-order factor of A is zero between components and, within one, the factor of the
// component's submatrix in ascending dof order, so each component is factored on its own: by its lowest tree's lane in
// registers (gathered, unrolled to CB rows, padded with identity rows) when every component has at most CB dofs, else
// the whole matrix by CHOL_SOLVE (a world with a large component). Explicit roundings as chol_solve_trees
#ifndef CB
#define CB 12
#endif
#if NTREE <= 32 && MAXTD <= CB
#define CFMS(a, b, c) __fmaf_rn(-(a), (b), (c))
#define CMUL(a, b) __fmul_rn((a), (b))
__device__ __noinline__ void chol_solve_comps(const float* A, float* L, float* b, int lane, float* cb) {
  unsigned* adj = reinterpret_cast<unsigned*>(cb);  // adj[t]: the trees coupled to tree t
  if (lane < NTREE) adj[lane] = 1u << lane;
  __syncwarp();
#pragma unroll
  for (int i0 = 0; i0 < NV; i0 += 32) {  // row i: the tree blocks left of its own with a nonzero entry
    const int i = i0 + lane;
    if (i < NV) {
      const int ti = TREE_ID(i), j1 = TREE_START(i);
      unsigned bits = 0u;
      for (int j = 0; j < j1; j++)
        if (A[TRI(i, j)] != 0.f) bits |= 1u << (TREE_ID(j));
      if (bits) {
        atomicOr(adj + ti, bits);
        for (unsigned v = bits; v; v &= v - 1) atomicOr(adj + (__ffs(v) - 1), 1u << ti);
      }
    }
  }
  __syncwarp();
  unsigned cm = lane < NTREE ? adj[lane] : 0u;  // closure: cm = the component of tree lane
  for (bool more = true; more;) {
    unsigned c2 = cm;
#pragma unroll
    for (int t = 0; t < NTREE; t++) {
      unsigned v = __shfl_sync(0xffffffffu, cm, t);
      if ((cm >> t) & 1u) c2 |= v;
    }
    more = __any_sync(0xffffffffu, c2 != cm);
    cm = c2;
  }
  const bool rep = lane < NTREE && (cm & ((1u << lane) - 1u)) == 0u;  // the component's lowest tree
  int n = 0;
#pragma unroll
  for (int t = 0; t < NTREE; t++) {
    int o, k;
    TREE_OF(t, o, k);
    if (rep && ((cm >> t) & 1u)) n += k;
  }
  if (__any_sync(0xffffffffu, n > CB)) {  // a large component: the dense factorization
#if FEAT_CHOL_BLK
    chol_solve_blk(A, L, b, lane, cb);  // (DK_FOREST_CHOL_BLK)
#else
    CHOL_SOLVE(A, L, b, lane, cb);
#endif
    return;
  }
  int idx[CB];  // the component's dofs, ascending (trees are contiguous ascending dof ranges)
#pragma unroll
  for (int i = 0; i < CB; i++) {
    int rem = i, d = 0;
    bool found = false;
#pragma unroll
    for (int t = 0; t < NTREE; t++) {
      int o, k;
      TREE_OF(t, o, k);
      if (!found && ((cm >> t) & 1u)) {
        if (rem < k) { d = o + rem; found = true; } else rem -= k;
      }
    }
    idx[i] = d;
  }
  float a[CB * (CB + 1) / 2], y[CB], rinv[CB];
#pragma unroll
  for (int i = 0; i < CB; i++) {
#pragma unroll
    for (int j = 0; j <= i; j++) a[TRI(i, j)] = i < n ? A[TRI(idx[i], idx[j])] : (i == j ? 1.f : 0.f);
    y[i] = i < n ? b[idx[i]] : 0.f;
  }
  if (A != L) {  // the entries between components (zero in A)
    __syncwarp();
#pragma unroll
    for (int i0 = 0; i0 < NV; i0 += 32) {
      const int i = i0 + lane;
      const unsigned ci = __shfl_sync(0xffffffffu, cm, i < NV ? TREE_ID(i) : 0);
      if (i < NV)
        for (int j = 0; j < i; j++)
          if (!((ci >> (TREE_ID(j))) & 1u)) L[TRI(i, j)] = 0.f;
    }
  }
#pragma unroll
  for (int j = 0; j < CB; j++) {
    float s = a[TRI(j, j)];
#pragma unroll
    for (int k = 0; k < j; k++) s = CFMS(a[TRI(j, k)], a[TRI(j, k)], s);
    float dkk = fmaxf(s, 1e-30f), inv;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(dkk));
    inv = CMUL(inv, CFMS(CMUL(CMUL(0.5f, dkk), inv), inv, 1.5f));
    a[TRI(j, j)] = CMUL(dkk, inv);
    rinv[j] = inv;
#pragma unroll
    for (int i = j + 1; i < CB; i++) {
      float e = a[TRI(i, j)];
#pragma unroll
      for (int k = 0; k < j; k++) e = CFMS(a[TRI(i, k)], a[TRI(j, k)], e);
      a[TRI(i, j)] = CMUL(e, inv);
    }
    float t = y[j];
#pragma unroll
    for (int k = 0; k < j; k++) t = CFMS(a[TRI(j, k)], y[k], t);
    y[j] = CMUL(t, inv);
  }
#pragma unroll
  for (int i = CB - 1; i >= 0; i--) {
    float t = y[i];
#pragma unroll
    for (int k = i + 1; k < CB; k++) t = CFMS(a[TRI(k, i)], y[k], t);
    y[i] = CMUL(t, rinv[i]);
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < CB; i++) {
    if (i < n) {
      b[idx[i]] = y[i];
#pragma unroll
      for (int j = 0; j <= i; j++) L[TRI(idx[i], idx[j])] = a[TRI(i, j)];
    }
  }
  __syncwarp();
}
#undef CFMS
#undef CMUL
#endif

// the Newton Hessian's (CHOL_H_SOLVE): chol_solve_comps by default where the trees allow it (two or more, NV > 32: the
// smaller models' CHOL_SOLVE is chol_solve_small; -DCHOL_COMPS=0: CHOL_SOLVE)
#ifndef CHOL_COMPS
#define CHOL_COMPS (NTREE >= 2 && NTREE <= 32 && MAXTD <= CB && NV > 32)
#endif
#if CHOL_COMPS
#define CHOL_H_SOLVE(A, L, b, lane, cb) chol_solve_comps(A, L, b, lane, cb)
#else
#define CHOL_H_SOLVE(A, L, b, lane, cb) CHOL_SOLVE(A, L, b, lane, cb)
#endif
#if CHOL_TREES
#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_trees(A, L, b, lane)
#else
#define CHOL_M_SOLVE(A, L, b, lane, cb) CHOL_SOLVE(A, L, b, lane, cb)
#endif
#if FEAT_CHOL_BLK  // (DK_FOREST_CHOL_BLK)
#if !CHOL_COMPS
#undef CHOL_H_SOLVE
#define CHOL_H_SOLVE(A, L, b, lane, cb) chol_solve_blk(A, L, b, lane, cb)
#endif
#if !CHOL_TREES
#undef CHOL_M_SOLVE
#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_blk(A, L, b, lane, cb)
#endif
#endif

