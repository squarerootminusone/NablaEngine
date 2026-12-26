// @section dev
#if FEAT_CONNECT
// connect equalities (MuJoCo C 3.17's mjEQ_CONNECT rows, Jdot v at the current velocities)
// explicitly rounded scalar operations (D1 has its own; the adjoint replays ec_eval over D1)
__device__ __forceinline__ float ec_m(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float ec_a(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float ec_s(float a, float b) { return __fsub_rn(a, b); }
template <class T>
__device__ __forceinline__ void ec_cross(const T* a, const T* b, T* o) {
  o[0] = ec_s(ec_m(a[1], b[2]), ec_m(a[2], b[1]));
  o[1] = ec_s(ec_m(a[2], b[0]), ec_m(a[0], b[2]));
  o[2] = ec_s(ec_m(a[0], b[1]), ec_m(a[1], b[0]));
}
// o = q v q^-1 (q a unit quaternion): v + q0 t + u x t, t = 2 u x v
template <class T>
__device__ __forceinline__ void ec_qrot(const T* q, const T* v, T* o) {
  T t[3], c[3];
  ec_cross(q + 1, v, t);
  for (int k = 0; k < 3; k++) t[k] = ec_m(T(2.f), t[k]);
  ec_cross(q + 1, t, c);
  for (int k = 0; k < 3; k++) o[k] = ec_a(ec_a(v[k], ec_m(q[0], t[k])), c[k]);
}
// the world position of the point a (body frame) of body b (0: the world)
template <class T>
__device__ __forceinline__ void ec_point(int b, const float* a, const T (*Q)[4], const T (*X)[3], T* p) {
  const T av[3] = {T(a[0]), T(a[1]), T(a[2])};
  if (b == 0) { for (int k = 0; k < 3; k++) p[k] = av[k]; return; }
  T r[3];
  ec_qrot(Q[b], av, r);
  for (int k = 0; k < 3; k++) p[k] = ec_a(X[b][k], r[k]);
}
#if FEAT_WELD
// welds (MuJoCo C's mjEQ_WELD rows): two row triples of the connect tables, c_ecw 1 the translation (a connect at the
// weld's anchors), 2 the rotation: ts vec(q2* q1), q1 = Q_b1 R1, q2 = Q_b2 R2 (c_ecrq), ts the torquescale. Both
// triples' impedance is at the norm of all six positions
template <class T>
__device__ __forceinline__ void ec_qmul(const T* a, const T* b, T* o) {
  o[0] = ec_s(ec_s(ec_s(ec_m(a[0], b[0]), ec_m(a[1], b[1])), ec_m(a[2], b[2])), ec_m(a[3], b[3]));
  o[1] = ec_s(ec_a(ec_a(ec_m(a[0], b[1]), ec_m(a[1], b[0])), ec_m(a[2], b[3])), ec_m(a[3], b[2]));
  o[2] = ec_a(ec_a(ec_s(ec_m(a[0], b[2]), ec_m(a[1], b[3])), ec_m(a[2], b[0])), ec_m(a[3], b[1]));
  o[3] = ec_a(ec_s(ec_a(ec_m(a[0], b[3]), ec_m(a[1], b[2])), ec_m(a[2], b[1])), ec_m(a[3], b[0]));
}
// body b's orientation times the constant r
template <class T>
__device__ __forceinline__ void ew_quat(int b, const float* r, const T (*Q)[4], T* o) {
  const T rt[4] = {T(r[0]), T(r[1]), T(r[2]), T(r[3])};
  if (b == 0) { for (int k = 0; k < 4; k++) o[k] = rt[k]; return; }
  ec_qmul(Q[b], rt, o);
}
// q1 and q2* of the weld of triple c
template <class T>
__device__ __forceinline__ void ew_quats(int c, const T (*Q)[4], T* q1, T* q2c) {
  ew_quat(c_ecb[2 * c], c_ecrq + 8 * c, Q, q1);
  ew_quat(c_ecb[2 * c + 1], c_ecrq + 8 * c + 4, Q, q2c);
  for (int k = 1; k < 4; k++) q2c[k] = -q2c[k];
}
// o = f vec(q2* (s, w) q1)
template <class T>
__device__ __forceinline__ void ew_sand(const T* q2c, const T* sw, const T* q1, float f, T* o) {
  T a[4], b[4];
  ec_qmul(q2c, sw, a);
  ec_qmul(a, q1, b);
  for (int k = 0; k < 3; k++) o[k] = ec_m(T(f), b[k + 1]);
}
template <class T>
__device__ __forceinline__ void ew_rotpos(int c, const T* q1, const T* q2c, T* o) {
  T q[4];
  ec_qmul(q2c, q1, q);
  for (int k = 0; k < 3; k++) o[k] = ec_m(T(c_ects[c]), q[k + 1]);
}
// the position of the weld's other triple (0 for a connect)
template <class T>
__device__ __forceinline__ void ew_other(int c, const T (*Q)[4], const T (*X)[3], T* o) {
  if (c_ecw[c] == 1) {
    T q1[4], q2c[4];
    ew_quats(c, Q, q1, q2c);
    ew_rotpos(c, q1, q2c, o);
  } else if (c_ecw[c] == 2) {
    T p1[3], p2[3];
    ec_point(c_ecb[2 * c], c_ecanc + 6 * c, Q, X, p1);
    ec_point(c_ecb[2 * c + 1], c_ecanc + 6 * c + 3, Q, X, p2);
    for (int k = 0; k < 3; k++) o[k] = ec_s(p1[k], p2[k]);
  } else for (int k = 0; k < 3; k++) o[k] = T(0.f);
}
#endif  // FEAT_WELD
// connect c at the body poses Q, X (per body) and the velocities v (per dof): pos = p1 - p2, vel = J v and jdv = Jdot v
// (3 each, world frame), and J's row rsel over the support into Jout (KEQC entries; rsel < 0: all three rows, 3 KEQC).
// Spatial motion vectors about O = p1 (a fixed point at this instant): the support dof k's subspace S_k = (w, u), the
// twists T_k = T_parent + S_k v_k, dS_k/dt = T_tw x S_k, A_i = sum over chain i of v_k dS_k/dt; Jdot v = A_1(p1) +
// w_1 x pdot_1 - A_2(p2) - w_2 x pdot_2. Only the support bodies' poses and v enter (the adjoint's replay seeds them)
template <class T>
__device__ void ec_eval(int c, const T (*Q)[4], const T (*X)[3], const T* v, T* pos, T* vel, T* jdv, T* Jout,
                        int rsel) {
  const int nd = c_ecnd[c], b1 = c_ecb[2 * c], b2 = c_ecb[2 * c + 1];
  const unsigned char* dof = c_ecdof + KEQC * c;
  T p1[3], p2[3], r2[3];
  ec_point(b1, c_ecanc + 6 * c, Q, X, p1);
  ec_point(b2, c_ecanc + 6 * c + 3, Q, X, p2);
  for (int k = 0; k < 3; k++) { pos[k] = ec_s(p1[k], p2[k]); r2[k] = -pos[k]; }  // r2 = p2 - O
  T S[KEQC][6], Tw[KEQC][6];
  for (int k = 0; k < nd; k++) {
    const int i = dof[k], b = c_dofbody[i], jt = JT_OF(b), t = i - c_dadr[b];
    T w[3] = {T(0.f), T(0.f), T(0.f)}, u[3];
    if (jt == JSLIDE || (jt == JFREE && t < 3)) {
      const T e[3] = {T(t == 0 ? 1.f : 0.f), T(t == 1 ? 1.f : 0.f), T(t == 2 ? 1.f : 0.f)};
      if (jt == JSLIDE) {
        const T ax[3] = {T(c_axis[3 * b]), T(c_axis[3 * b + 1]), T(c_axis[3 * b + 2])};
        ec_qrot(Q[b], ax, u);
      } else for (int q = 0; q < 3; q++) u[q] = e[q];
    } else {
      T ax[3];
      if (jt == JFREE) { for (int q = 0; q < 3; q++) ax[q] = T(q == t - 3 ? 1.f : 0.f); }
      else { for (int q = 0; q < 3; q++) ax[q] = T(c_axis[3 * b + q]); }
      ec_qrot(Q[b], ax, w);
      T d[3];
      for (int q = 0; q < 3; q++) d[q] = ec_s(p1[q], X[b][q]);
      ec_cross(w, d, u);
    }
    const int pa = c_ecpar[KEQC * c + k];
    const T vi = v[i];
    for (int q = 0; q < 3; q++) {
      S[k][q] = w[q]; S[k][3 + q] = u[q];
      Tw[k][q] = ec_a(pa >= 0 ? Tw[pa][q] : T(0.f), ec_m(w[q], vi));
      Tw[k][3 + q] = ec_a(pa >= 0 ? Tw[pa][3 + q] : T(0.f), ec_m(u[q], vi));
    }
  }
#if FEAT_WELD
  const bool rot = c_ecw[c] == 2;
  T q1[4], q2c[4], A1w[3] = {T(0.f), T(0.f), T(0.f)};
  if (rot) ew_quats(c, Q, q1, q2c);
#endif
  T A1[3] = {T(0.f), T(0.f), T(0.f)}, A2w[3] = {T(0.f), T(0.f), T(0.f)}, A2u[3] = {T(0.f), T(0.f), T(0.f)};
  for (int q = 0; q < 3; q++) vel[q] = T(0.f);
  for (int k = 0; k < nd; k++) {
    const int sd = c_ecside[KEQC * c + k], tw = c_ectw[KEQC * c + k];
    const T vi = v[dof[k]];
    if (tw >= 0) {  // dS/dt = T x S = (om x w, om x u + vo x w)
      T dw[3], du[3], x1[3];
      ec_cross(Tw[tw], S[k], dw);
      ec_cross(Tw[tw], S[k] + 3, du);
      ec_cross(Tw[tw] + 3, S[k], x1);
      for (int q = 0; q < 3; q++) du[q] = ec_a(du[q], x1[q]);
      for (int q = 0; q < 3; q++) {
        if (sd & 1) A1[q] = ec_a(A1[q], ec_m(vi, du[q]));
#if FEAT_WELD
        if (sd & 1) A1w[q] = ec_a(A1w[q], ec_m(vi, dw[q]));
#endif
        if (sd & 2) { A2w[q] = ec_a(A2w[q], ec_m(vi, dw[q])); A2u[q] = ec_a(A2u[q], ec_m(vi, du[q])); }
      }
    }
    T col[3], wr[3];  // J's column: chain 1 u (at O = p1), chain 2 -(u + w x r2), both w x pos
    ec_cross(S[k], r2, wr);
    for (int q = 0; q < 3; q++)
      col[q] = sd == 3 ? -wr[q] : sd == 1 ? S[k][3 + q] : -ec_a(S[k][3 + q], wr[q]);
#if FEAT_WELD
    if (rot) {  // the rotation's column: ts / 2 vec(q2* (0, +-w) q1), 0 on both chains
      T sw[4] = {T(0.f), T(0.f), T(0.f), T(0.f)};
      if (sd != 3) for (int q = 0; q < 3; q++) sw[q + 1] = sd == 1 ? S[k][q] : -S[k][q];
      ew_sand(q2c, sw, q1, 0.5f * c_ects[c], col);
    }
#endif
    for (int q = 0; q < 3; q++) vel[q] = ec_a(vel[q], ec_m(col[q], vi));
    if (rsel < 0) { for (int q = 0; q < 3; q++) Jout[KEQC * q + k] = col[q]; }
    else Jout[k] = col[rsel];
  }
  const int k1 = c_eck[2 * c], k2 = c_eck[2 * c + 1];
#if FEAT_WELD
  if (rot) {  // Jdot v = ts / 2 vec(q2* (-|w|^2 / 2, wdot + w1 x w2) q1), w = w1 - w2, wdot = A_1 - A_2
    T w1[3], w2[3], w[3], x12[3], sw[4];
    for (int q = 0; q < 3; q++) {
      w1[q] = k1 >= 0 ? Tw[k1][q] : T(0.f);
      w2[q] = k2 >= 0 ? Tw[k2][q] : T(0.f);
      w[q] = ec_s(w1[q], w2[q]);
    }
    ec_cross(w1, w2, x12);
    sw[0] = ec_m(T(-0.5f), ec_a(ec_a(ec_m(w[0], w[0]), ec_m(w[1], w[1])), ec_m(w[2], w[2])));
    for (int q = 0; q < 3; q++) sw[q + 1] = ec_a(ec_s(A1w[q], A2w[q]), x12[q]);
    ew_sand(q2c, sw, q1, 0.5f * c_ects[c], jdv);
    ew_rotpos(c, q1, q2c, pos);
    return;
  }
#endif
  T j1[3] = {T(0.f), T(0.f), T(0.f)}, j2[3], t2[3], pd2[3] = {T(0.f), T(0.f), T(0.f)};
  if (k1 >= 0) {  // A_1 at p1 = O, plus w_1 x pdot_1 (pdot_1 = vo_1)
    ec_cross(Tw[k1], Tw[k1] + 3, j1);
  }
  for (int q = 0; q < 3; q++) j1[q] = ec_a(A1[q], j1[q]);
  ec_cross(A2w, r2, j2);  // A_2 at p2, plus w_2 x pdot_2 (pdot_2 = vo_2 + w_2 x r2)
  for (int q = 0; q < 3; q++) j2[q] = ec_a(A2u[q], j2[q]);
  if (k2 >= 0) {
    ec_cross(Tw[k2], r2, t2);
    for (int q = 0; q < 3; q++) pd2[q] = ec_a(Tw[k2][3 + q], t2[q]);
    ec_cross(Tw[k2], pd2, t2);
    for (int q = 0; q < 3; q++) j2[q] = ec_a(j2[q], t2[q]);
  }
  for (int q = 0; q < 3; q++) jdv[q] = ec_s(j1[q], j2[q]);
}
#if FEAT_WELD
// the position norm of a weld's rows (p: this triple's position, o: the other's; a connect: o = 0)
__device__ __forceinline__ float ew_norm(const float* p, const float* o) {
  return __fsqrt_rn(RFMA(o[2], o[2], RFMA(o[1], o[1], RFMA(o[0], o[0],
                    RFMA(p[2], p[2], RFMA(p[1], p[1], RMUL(p[0], p[0])))))));
}
#endif
// the stored J of the connect rows (per world, KEQC entries per row): right after con_J in struct Sim / struct Hand
template <class S>
__device__ __forceinline__ float* ec_J(const S& s) {
  return (float*)(s.con_J + MAXCON);
}
// J v of connect c's row r (v an NV vector)
template <class S>
__device__ __forceinline__ float ec_jv(const S& s, int c, int r, const float* v) {
  const float* J = ec_J(s) + (3 * c + r) * KEQC;
  const unsigned char* dof = c_ecdof + KEQC * c;
  float acc = 0.f;
  for (int k = 0; k < c_ecnd[c]; k++) acc += J[k] * v[dof[k]];
  return acc;
}
#endif  // FEAT_CONNECT

// joint equality e (MuJoCo Warp's _equality_joint): the coefficient J_2 of dof d2 in its row
// J = e_d1 + J_2 e_d2 (J_2 = -P'(q2); 0 without joint2), from qpos
__device__ __forceinline__ float eq_j2(const float* qpos, int e) {
  const float* c = c_eqpoly + 5 * e;
  if (c_eqd2[e] < 0) return 0.f;
#if EQ_LINEAR
  (void)qpos;
  return -c[1];
#else
  const float x = qpos[c_dqadr[c_eqd2[e]]];
  return -RFMA(x, RFMA(x, RFMA(x, RMUL(4.f, c[4]), RMUL(3.f, c[3])), RMUL(2.f, c[2])), c[1]);
#endif
}
// its dJ_2 / dq2 = -P''(q2) (the adjoint)
__device__ __forceinline__ float eq_j2d(const float* qpos, int e) {
#if EQ_LINEAR
  (void)qpos; (void)e;
  return 0.f;
#else
  const float* c = c_eqpoly + 5 * e;
  if (c_eqd2[e] < 0) return 0.f;
  const float x = qpos[c_dqadr[c_eqd2[e]]];
  return -RFMA(x, RFMA(x, RMUL(12.f, c[4]), RMUL(6.f, c[3])), RMUL(2.f, c[2]));
#endif
}
// its position pos = q1 - P(q2) (qpos0 = 0: capability T3); explicit roundings: the adjoint replays it bitwise
__device__ __forceinline__ float eq_pos(const float* qpos, int e) {
  const float* c = c_eqpoly + 5 * e;
  const float q1 = qpos[c_dqadr[c_eqd1[e]]];
  if (c_eqd2[e] < 0) return RSUB(q1, c[0]);
  const float x = qpos[c_dqadr[c_eqd2[e]]];
#if EQ_LINEAR
  return RSUB(q1, RFMA(x, c[1], c[0]));
#else
  return RSUB(q1, RFMA(x, RFMA(x, RFMA(x, RFMA(x, c[4], c[3]), c[2]), c[1]), c[0]));
#endif
}
// its invweight: dof_invweight0[d1] + dof_invweight0[d2]
__device__ __forceinline__ float eq_invw(int e) {
  return c_eqd2[e] < 0 ? c_dinvw[c_eqd1[e]] : RADD(c_dinvw[c_eqd1[e]], c_dinvw[c_eqd2[e]]);
}
// J v of equality e's row (v an NV vector)
__device__ __forceinline__ float eq_jv(const float* qpos, int e, const float* v) {
  const int d2 = c_eqd2[e];
  return d2 < 0 ? v[c_eqd1[e]] : v[c_eqd1[e]] + eq_j2(qpos, e) * v[d2];
}
// J' f of the equality rows on dof i, added to acc in equality order (f per row; rows from nefc_dof)
template <class S>
__device__ __forceinline__ void eq_jtf(const S& s, const float* f, int i, float& acc) {
#pragma unroll
  for (int e = 0; e < NEQJ; e++) {
    const float fe = f[s.nefc_dof + e];
    if (c_eqd1[e] == i) acc += fe;
    if (c_eqd2[e] == i) acc += eq_j2(s.qpos, e) * fe;
  }
#if FEAT_CONNECT
  const float* EJ = ec_J(s);  // then the connect rows, in connect order
  for (int c = 0; c < NEQC; c++) {
    const int k = c_ecpos[NV * c + i];
    if (k >= 0) {
      const int r0 = s.nefc_dof + NEQJ + 3 * c;
      const float* J = EJ + 3 * c * KEQC;
      acc += J[k] * f[r0] + J[KEQC + k] * f[r0 + 1] + J[2 * KEQC + k] * f[r0 + 2];
    }
  }
#endif
}
// H += J' D J of the equality rows (lane 0, in equality order: rows may share entries; the caller fences)
template <class S>
__device__ __forceinline__ void eq_hessian(S& s, int lane) {
  if (lane == 0)
    for (int e = 0; e < NEQJ; e++) {
      const int d1 = c_eqd1[e], d2 = c_eqd2[e];
      const float D = s.efc_D[s.nefc_dof + e];
      s.L[TRI(d1, d1)] += D;
      if (d2 >= 0) {
        const float j2 = eq_j2(s.qpos, e), dj = D * j2;
        s.L[TRI(d2, d2)] += dj * j2;
        s.L[d1 > d2 ? TRI(d1, d2) : TRI(d2, d1)] += dj;
      }
    }
#if FEAT_CONNECT
  __syncwarp();
  for (int c = 0; c < NEQC; c++) {  // the connect rows: lane a adds the entries (a, b <= a) of its support (distinct per
    const int r0 = s.nefc_dof + NEQJ + 3 * c, nd = c_ecnd[c];  // lane), the connects one after another
    const float* J = ec_J(s) + 3 * c * KEQC;
    const unsigned char* dof = c_ecdof + KEQC * c;
    if (lane < nd) {
      const int da = dof[lane];
      const float g0 = s.efc_D[r0] * J[lane], g1 = s.efc_D[r0 + 1] * J[KEQC + lane],
                  g2 = s.efc_D[r0 + 2] * J[2 * KEQC + lane];
      for (int b = 0; b <= lane; b++) s.L[TRI(da, dof[b])] += g0 * J[b] + g1 * J[KEQC + b] + g2 * J[2 * KEQC + b];
    }
    __syncwarp();
  }
#endif
}

// @section adj
#if FEAT_CONNECT
// A5 / A6, connect equalities: Psi_c = sum over the 3 rows of D(|pos|) x_r (J lam)_r with
// x = J a* + k imp pos + b J v + Jdot v (a*, lam fixed), differentiated exactly by forward-mode replays of the forward's
// ec_eval over D1: support lane k replays it once with the pose tangent of dof k (the bodies of its subtree, c_ecsub,
// turn about its axis or translate along it: dX_b = w x (X_b - x_k) + t, dQ_b = (0, w) Q_b / 2; the axes and anchors
// of the dofs below follow from the seeded rotations) for P_q,k and once with qvel_k's tangent for P_v,k. The replay's
// values are bitwise the forward's (the same explicitly rounded operations on the same poses). Lanes write distinct
// dofs; the connects one after another (deterministic). d|pos| = 0 at pos = 0 (a subgradient)
__device__ __forceinline__ D1 ec_m(D1 a, D1 b) { return a * b; }
__device__ __forceinline__ D1 ec_a(D1 a, D1 b) { return a + b; }
__device__ __forceinline__ D1 ec_s(D1 a, D1 b) { return a - b; }
// the directional derivative of Psi_c of connect c with the poses Q, X and the velocities v (D1: their tangents);
// jtf (debug build): the rows' J' f onto the support (the values)
__device__ __noinline__ float adj_connect_dpsi(Adj& s, int c, const D1 (*Q)[4], const D1 (*X)[3], const D1* v, int kj) {
  D1 pos[3], vel[3], jdv[3], J[3 * KEQC];
  ec_eval<D1>(c, Q, X, v, pos, vel, jdv, J, -1);
#if FEAT_WELD
  D1 po[3];
  ew_other<D1>(c, Q, X, po);
  const float pv[3] = {pos[0].v, pos[1].v, pos[2].v}, ov[3] = {po[0].v, po[1].v, po[2].v};
  const float n = ew_norm(pv, ov);
#else
  const float n = __fsqrt_rn(RFMA(pos[2].v, pos[2].v, RFMA(pos[1].v, pos[1].v, RMUL(pos[0].v, pos[0].v))));
#endif
  float ri[6];
  adj_row_impedance(c_ecsolref + 2 * c, c_ecsolimp + 5 * c, n, c_ecinvw[c], ri);
  const float k = ri[0], b = ri[1];
#if FEAT_WELD
  const float dn = n > 0.f ? (pos[0].v * pos[0].d + pos[1].v * pos[1].d + pos[2].v * pos[2].d
                              + po[0].v * po[0].d + po[1].v * po[1].d + po[2].v * po[2].d) / n : 0.f;
#else
  const float dn = n > 0.f ? (pos[0].v * pos[0].d + pos[1].v * pos[1].d + pos[2].v * pos[2].d) / n : 0.f;
#endif
  const D1 imp(ri[2], ri[3] * dn), D(ri[4], ri[5] * dn);
  const unsigned char* dof = c_ecdof + KEQC * c;
  D1 psi(0.f);
  for (int r = 0; r < 3; r++) {
    D1 ja(0.f), jl(0.f);
    for (int q = 0; q < c_ecnd[c]; q++) {
      ja = ja + J[KEQC * r + q] * s.a[dof[q]];
      jl = jl + J[KEQC * r + q] * s.lam[dof[q]];
    }
    const D1 x = ja + k * imp * pos[r] + b * vel[r] + jdv[r];
    psi = psi + D * x * jl;
#ifdef DK_ADJ_DEBUG
    if (kj >= 0) s.jtf[dof[kj]] += -D.v * x.v * J[KEQC * r + kj].v;
#endif
  }
  (void)kj;
  return psi.d;
}
__device__ __noinline__ void adj_connect(Adj& s, int lane, bool jtf) {
  for (int c = 0; c < NEQC; c++) {
    const int nd = c_ecnd[c];
    if (lane < nd) {
      const unsigned char* dof = c_ecdof + KEQC * c;
      D1 Q[NB][4], X[NB][3], v[NV];
      for (int i = 0; i < NV; i++) v[i] = D1(s.v[i]);
      for (int q = 0; q < nd; q++) {  // the support bodies at rest
        const int b = c_dofbody[dof[q]];
        for (int t = 0; t < 4; t++) Q[b][t] = D1(s.Q[b][t]);
        for (int t = 0; t < 3; t++) X[b][t] = D1(s.X[b][t]);
      }
      const int i = dof[lane];
      v[i].d = 1.f;  // qvel_i's tangent
      s.Pv[i] += adj_connect_dpsi(s, c, Q, X, v, jtf ? lane : -1);
      v[i].d = 0.f;
      const int bk = c_dofbody[i], jt = JT_OF(bk), ti = i - c_dadr[bk];
      float w[3] = {0.f, 0.f, 0.f}, tr[3] = {0.f, 0.f, 0.f};  // dof i's pose tangent: turn w about X_bk, translate tr
      if (jt == JFREE && ti < 3) tr[ti] = 1.f;
      else {
        float ax[3] = {0.f, 0.f, 0.f};
        if (jt == JFREE) ax[ti - 3] = 1.f;
        else for (int t = 0; t < 3; t++) ax[t] = c_axis[3 * bk + t];
        qrot(s.Q[bk], ax, jt == JSLIDE ? tr : w);
      }
      const unsigned sub = c_ecsub[KEQC * c + lane];
      for (int q = 0; q < nd; q++) {
        if (!((sub >> q) & 1u)) continue;
        const int b = c_dofbody[dof[q]];
        const float* Qb = s.Q[b];
        const float d[3] = {s.X[b][0] - s.X[bk][0], s.X[b][1] - s.X[bk][1], s.X[b][2] - s.X[bk][2]};
        X[b][0].d = w[1] * d[2] - w[2] * d[1] + tr[0];
        X[b][1].d = w[2] * d[0] - w[0] * d[2] + tr[1];
        X[b][2].d = w[0] * d[1] - w[1] * d[0] + tr[2];
        Q[b][0].d = -0.5f * (w[0] * Qb[1] + w[1] * Qb[2] + w[2] * Qb[3]);
        Q[b][1].d = 0.5f * (Qb[0] * w[0] + w[1] * Qb[3] - w[2] * Qb[2]);
        Q[b][2].d = 0.5f * (Qb[0] * w[1] + w[2] * Qb[1] - w[0] * Qb[3]);
        Q[b][3].d = 0.5f * (Qb[0] * w[2] + w[0] * Qb[2] - w[1] * Qb[1]);
      }
      s.Pq[i] += adj_connect_dpsi(s, c, Q, X, v, -1);
    }
    __syncwarp();
  }
  (void)jtf;
}
#endif  // FEAT_CONNECT

// A5 / A6, joint equalities: every row is on its quadratic piece (no zone bit needed); lane 0
// in equality order (rows may share dofs: deterministic, no atomics). P_q, P_v of the row's dofs; jtf (debug build):
// also the rows' J' f into s.jtf
__device__ __noinline__ void adj_equality(Adj& s, int lane, bool jtf) {
  if (lane == 0)
    for (int e = 0; e < NEQJ; e++) {
      const int d1 = c_eqd1[e], d2 = c_eqd2[e];
      const float pos = eq_pos(s.q, e), j2 = eq_j2(s.q, e), j2d = eq_j2d(s.q, e);  // the forward's pos, bitwise
      float ri[6];
      adj_row_impedance(c_eqsolref + 2 * e, c_eqsolimp + 5 * e, pos, eq_invw(e), ri);
      const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];
      float ja = s.a[d1], jv = s.v[d1], jl = s.lam[d1];
      if (d2 >= 0) { ja += j2 * s.a[d2]; jv += j2 * s.v[d2]; jl += j2 * s.lam[d2]; }
      const float x = ja + k * imp * pos + b * jv;
      const float sp = jl * (dD * x + D * (k * (imp + dimp * pos))), pv = D * b * jl;
      s.Pq[d1] += sp;
      s.Pv[d1] += pv;
      if (d2 >= 0) {
        s.Pq[d2] += sp * j2 + j2d * (D * ((s.a[d2] + b * s.v[d2]) * jl + x * s.lam[d2]));
        s.Pv[d2] += pv * j2;
      }
#ifdef DK_ADJ_DEBUG
      if (jtf) { s.jtf[d1] += -D * x; if (d2 >= 0) s.jtf[d2] += -D * x * j2; }
#else
      (void)jtf;
#endif
    }
  __syncwarp();
#if FEAT_CONNECT
  adj_connect(s, lane, jtf);
#endif
}
