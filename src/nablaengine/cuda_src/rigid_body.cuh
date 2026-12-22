// @section body_force
// force F and moment N about the body origin that body b alone needs (Newton-Euler at its COM)
__device__ __forceinline__ void body_force(int b, const float* Q, const float* W, const float* AL, const float* A,
                                           const float* ipos, float* F, float* N) {
  float cvec[3], u[3], u2[3], wc[3];
  qrot(Q, ipos, cvec);
  cross(AL, cvec, u);
  cross(W, cvec, wc);
  cross(W, wc, u2);
@@FORCE_LINES@@  float qi[4], l[3], Iw[3], Ia[3], cf[3];
  qmul(Q, c_iquat + 4 * b, qi);
  qrot_inv(qi, W, l);
  for (int k = 0; k < 3; k++) l[k] *= c_inert[3 * b + k];
  qrot(qi, l, Iw);
  qrot_inv(qi, AL, l);
  for (int k = 0; k < 3; k++) l[k] *= c_inert[3 * b + k];
  qrot(qi, l, Ia);
  cross(W, Iw, u);
  cross(cvec, F, cf);
  for (int k = 0; k < 3; k++) N[k] = Ia[k] + u[k] + cf[k];
}
// @section accumulate
__device__ __forceinline__ void accumulate(const float* Xb, const float* Xc, const float* Fc, const float* Nc, float* F,
                                           float* N) {
  float r[3] = {Xc[0] - Xb[0], Xc[1] - Xb[1], Xc[2] - Xb[2]}, u[3];
  cross(r, Fc, u);
  for (int k = 0; k < 3; k++) { F[k] += Fc[k]; N[k] += Nc[k] + u[k]; }
}
// @section body_inertia
// spatial inertia of body b about the point O, packed as J (xx yy zz xy xz yz), h = m c (3), m; c = com - O
__device__ __forceinline__ void body_inertia(int b, const float* Q, const float* X, const float* O, const float* ipos,
                                             float* J) {
  float qi[4], R[9], c[3], t[3];
  qmul(Q, c_iquat + 4 * b, qi);
  for (int k = 0; k < 3; k++) {
    float e[3] = {0.f, 0.f, 0.f};
    e[k] = 1.f;
    qrot(qi, e, R + 3 * k);  // column k of the inertia frame
  }
  const float* I = c_inert + 3 * b;
  J[0] = I[0] * R[0] * R[0] + I[1] * R[3] * R[3] + I[2] * R[6] * R[6];
  J[1] = I[0] * R[1] * R[1] + I[1] * R[4] * R[4] + I[2] * R[7] * R[7];
  J[2] = I[0] * R[2] * R[2] + I[1] * R[5] * R[5] + I[2] * R[8] * R[8];
  J[3] = I[0] * R[0] * R[1] + I[1] * R[3] * R[4] + I[2] * R[6] * R[7];
  J[4] = I[0] * R[0] * R[2] + I[1] * R[3] * R[5] + I[2] * R[6] * R[8];
  J[5] = I[0] * R[1] * R[2] + I[1] * R[4] * R[5] + I[2] * R[7] * R[8];
  qrot(Q, ipos, t);
  for (int k = 0; k < 3; k++) c[k] = X[k] + t[k] - O[k];
  float m = c_mass[b], cc = dot3(c, c);
  J[0] += m * (cc - c[0] * c[0]); J[1] += m * (cc - c[1] * c[1]); J[2] += m * (cc - c[2] * c[2]);
  J[3] -= m * c[0] * c[1]; J[4] -= m * c[0] * c[2]; J[5] -= m * c[1] * c[2];
  J[6] = m * c[0]; J[7] = m * c[1]; J[8] = m * c[2]; J[9] = m;
}

// (n, f) = I (w, v) for a packed spatial inertia about O; n = J w + h x v, f = m v - h x w
__device__ __forceinline__ void apply_inertia(const float* J, const float* w, const float* v, float* n, float* f) {
  float hv[3], hw[3];
  cross(J + 6, v, hv);
  cross(J + 6, w, hw);
  n[0] = J[0] * w[0] + J[3] * w[1] + J[4] * w[2] + hv[0];
  n[1] = J[3] * w[0] + J[1] * w[1] + J[5] * w[2] + hv[1];
  n[2] = J[4] * w[0] + J[5] * w[1] + J[2] * w[2] + hv[2];
  for (int k = 0; k < 3; k++) f[k] = J[9] * v[k] - hw[k];
}
// @section body_ipos
// COM offset of body b in its frame, with the per-world torso offset (domain randomization) applied
__device__ __forceinline__ void body_ipos(int b, const float* com, float* out) {
  for (int k = 0; k < 3; k++) out[k] = c_ipos[3 * b + k] + (b == (int)c_misc[1] ? com[k] : 0.f);
}
// @section order_world
// DK_SPLIT_ORDER's ordering memory (after the Hand records): counters cnt[SPLIT_MAXSUB][SPLIT_NBUCKET] (zero at the
// call), then order[2][SPLIT_NBUCKET][nw]: substep k's worlds of bucket b (most rows first) at order[k & 1][b]
#if DK_SPLIT_ORDER
// block i's world in bucket order via warp prefix scan over SPLIT_NBUCKET counters
__device__ __forceinline__ int dk_order_world(const int* cnt, const int* order, int nw, int i, int lane) {
  constexpr int PER = (SPLIT_NBUCKET + 31) / 32;
  int c[PER], s = 0;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int b = lane * PER + j;
    c[j] = b < SPLIT_NBUCKET ? cnt[b] : 0;
    s += c[j];
  }
  int incl = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  const int excl = incl - s;
  const unsigned m = __ballot_sync(0xffffffffu, i >= excl && i < incl);  // one lane (the counters sum to nw > i)
  const int src = __ffs(m) - 1;
  int b = lane * PER + PER - 1, r = i - excl;
  bool found = false;
#pragma unroll
  for (int j = 0; j < PER; j++) {  // the lane's first bucket j with r < c[0] + ... + c[j]
    if (!found && r < c[j]) { b = lane * PER + j; found = true; }
    else if (!found) r -= c[j];
  }
  b = __shfl_sync(0xffffffffu, b, src);
  r = __shfl_sync(0xffffffffu, r, src);
  return order[(size_t)b * nw + r];
}
#endif
