// adjoint (forest_engine.free_gyro), A1: columns k of Z = Q0^-1 (h G_c) of every body in zk (k = 0, 1, 2), then
// u = Q0 y from (I + h Z)' u = a_adv bar, written over a_adv bar's angular entries (lane f: body f)
__device__ __forceinline__ void fg_adj_cols(Adj& s, float* z0, float* z1, float* z2, int lane) {
  const float h = c_misc[0];
  for (int i = lane; i < NV; i += 32) { z0[i] = 0.f; z1[i] = 0.f; z2[i] = 0.f; }
  __syncwarp();
  for (int f = lane; f < NFG; f += 32) {
    const int d0 = c_fg_dof[f];
    float R[9], G[18];
    fg_rot(s.q + c_fg_qadr[f] + 3, R);
    const float w[3] = {s.v[d0 + 3], s.v[d0 + 4], s.v[d0 + 5]};
    float p[10];
    fg_row(f, FG_COM(s), p);
    fg_hg(p, w, R, h, G);
    for (int i = 0; i < 6; i++) { z0[d0 + i] = G[3 * i]; z1[d0 + i] = G[3 * i + 1]; z2[d0 + i] = G[3 * i + 2]; }
  }
  __syncwarp();
}
// Q0^-1 of those columns with the dense factor L_Q: body f's columns are zero outside its 6 dofs and L_Q couples these to
// no other dof (bodies(): a free joint alone in its tree), so lane 3 f + c solves column c of body f on the body's 6 x 6
// block: tri_solve_packed's operations on the same values (bitwise), without its NV rows
__device__ __noinline__ void fg_tri_cols(const float* L, float* z0, float* z1, float* z2, int lane) {
  LANE_BOUND(lane);
  __syncwarp();
  if (lane < 30)
    for (int f = lane / 3; f < NFG; f += 10) {
      const int c = lane % 3, d0 = c_fg_dof[f];
      float* z = (c == 0 ? z0 : c == 1 ? z1 : z2) + d0;
      float x[6], l[21], r2[6];
#pragma unroll
      for (int i = 0; i < 6; i++) {
        x[i] = z[i];
        const float* Li = L + TRI(d0 + i, 0) + d0;
#pragma unroll
        for (int j = 0; j <= i; j++) l[TRI(i, j)] = Li[j];
        r2[i] = rcp_step(l[TRI(i, i)]);
      }
#pragma unroll
      for (int k = 0; k < 6; k++) {  // forward: L y = b
        x[k] = div_fast(x[k], l[TRI(k, k)], r2[k]);
#pragma unroll
        for (int i = k + 1; i < 6; i++) x[i] = x[i] - l[TRI(i, k)] * x[k];
      }
#pragma unroll
      for (int k = 5; k >= 0; k--) {  // backward: L' x = y
        x[k] = div_fast(x[k], l[TRI(k, k)], r2[k]);
#pragma unroll
        for (int i = 0; i < k; i++) x[i] = x[i] - l[TRI(k, i)] * x[k];
      }
#pragma unroll
      for (int i = 0; i < 6; i++) z[i] = x[i];
    }
  __syncwarp();
}
__device__ __forceinline__ void fg_adj_u(Adj& s, const float* z0, const float* z1, const float* z2, int lane) {
  for (int f = lane; f < NFG; f += 32) {
    const int d0 = c_fg_dof[f];
    const float* z[3] = {z0 + d0, z1 + d0, z2 + d0};
    float r[3], B[9];  // B = I + Z_r' (3 x 3), r = a_adv bar_r - Z_l' a_adv bar_l
    for (int k = 0; k < 3; k++) {
      r[k] = s.abar[d0 + 3 + k] - (z[k][0] * s.abar[d0] + z[k][1] * s.abar[d0 + 1] + z[k][2] * s.abar[d0 + 2]);
      for (int j = 0; j < 3; j++) B[3 * k + j] = (k == j ? 1.f : 0.f) + z[k][3 + j];
    }
    const float c0 = B[4] * B[8] - B[5] * B[7], c1 = B[5] * B[6] - B[3] * B[8], c2 = B[3] * B[7] - B[4] * B[6];
    const float idet = 1.f / (B[0] * c0 + B[1] * c1 + B[2] * c2);
    const float u0 = (r[0] * c0 + r[1] * (B[2] * B[7] - B[1] * B[8]) + r[2] * (B[1] * B[5] - B[2] * B[4])) * idet;
    const float u1 = (r[0] * c1 + r[1] * (B[0] * B[8] - B[2] * B[6]) + r[2] * (B[2] * B[3] - B[0] * B[5])) * idet;
    const float u2 = (r[0] * c2 + r[1] * (B[1] * B[6] - B[0] * B[7]) + r[2] * (B[0] * B[4] - B[1] * B[3])) * idet;
    s.abar[d0 + 3] = u0; s.abar[d0 + 4] = u1; s.abar[d0 + 5] = u2;
  }
  __syncwarp();
}
// adjoint, A8: P_v += h d(y' G a_adv)/dw, P_q += h d(y' G a_adv)/d(theta) of body f (y = -ny, a_adv = a* - a~)
__device__ __forceinline__ void fg_adj_compose(Adj& s, int lane) {
  const float h = c_misc[0];
  for (int f = lane; f < NFG; f += 32) {
    const int d0 = c_fg_dof[f];
    float p[10];
    fg_row(f, FG_COM(s), p);
    const float m = p[0];
    float R[9], K[9], C[9], y[6], a[3], u[3];
    fg_rot(s.q + c_fg_qadr[f] + 3, R);
    for (int i = 0; i < 6; i++) y[i] = -s.ny[d0 + i];
    for (int k = 0; k < 3; k++) a[k] = s.a[d0 + 3 + k] - s.at[d0 + 3 + k];
    for (int k = 0; k < 3; k++) u[k] = R[k] * y[0] + R[3 + k] * y[1] + R[6 + k] * y[2];  // R' y_l
    for (int k = 0; k < 3; k++) {  // d/dw_k: G is linear in w
      float e[3] = {0.f, 0.f, 0.f};
      e[k] = 1.f;
      fg_kc(p, e, K, C);
      float g = 0.f;
      for (int i = 0; i < 3; i++) {
        const float Ka = K[3 * i] * a[0] + K[3 * i + 1] * a[1] + K[3 * i + 2] * a[2];
        const float Ca = C[3 * i] * a[0] + C[3 * i + 1] * a[1] + C[3 * i + 2] * a[2];
        g += -m * u[i] * Ka + y[3 + i] * Ca;
      }
      s.Pv[d0 + 3 + k] += h * g;
    }
    const float w[3] = {s.v[d0 + 3], s.v[d0 + 4], s.v[d0 + 5]};
    fg_kc(p, w, K, C);
    float Ka[3];
    for (int i = 0; i < 3; i++) Ka[i] = K[3 * i] * a[0] + K[3 * i + 1] * a[1] + K[3 * i + 2] * a[2];
    const float hm = -h * m;  // d/d(theta) of -m y_l' R [theta]x K a: -m (K a) x (R' y_l)
    s.Pq[d0 + 3] += hm * (Ka[1] * u[2] - Ka[2] * u[1]);
    s.Pq[d0 + 4] += hm * (Ka[2] * u[0] - Ka[0] * u[2]);
    s.Pq[d0 + 5] += hm * (Ka[0] * u[1] - Ka[1] * u[0]);
  }
  __syncwarp();
}
