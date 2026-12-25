// @section fwd

// ---------------------------------------------------------------- noslip, elliptic cone (forest_engine.noslip)
// lane k & 31's register k >> 5 of a per-direction array, on every lane
__device__ __forceinline__ float ns_pick(const float (&a)[NS_NSR], int k) {
  float v = a[0];
#pragma unroll
  for (int t = 1; t < NS_NSR; t++) if ((k >> 5) == t) v = a[t];
  return __shfl_sync(0xffffffffu, v, k & 31);
}

// MuJoCo's QCQP (mju_QCQP2 / 3 and their 1-d analogue): min 0.5 x' A x + x' b over sum (x_j / mu_j)^2 <= r^2 by
// Newton on the multiplier la of the scaled problem (v = x / mu: (A~ + la) v = -b~); returns 0: inside (la 0),
// 1: on the constraint (la > 0), 2: A~ + la not positive definite (x = 0)
__device__ __forceinline__ int ns_qcqp(int n, const float (&A)[3][3], const float* b, const float* mu, float r,
                                       float* x, float* la_out) {
  float a11 = A[0][0] * mu[0] * mu[0], b1 = b[0] * mu[0];
  float a22 = n > 1 ? A[1][1] * mu[1] * mu[1] : 0.f, a12 = n > 1 ? A[0][1] * mu[0] * mu[1] : 0.f, b2 = n > 1 ? b[1] * mu[1] : 0.f;
  float a33 = n > 2 ? A[2][2] * mu[2] * mu[2] : 0.f, a13 = n > 2 ? A[0][2] * mu[0] * mu[2] : 0.f;
  float a23 = n > 2 ? A[1][2] * mu[1] * mu[2] : 0.f, b3 = n > 2 ? b[2] * mu[2] : 0.f;
  float la = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
  for (int it = 0; it < 20; it++) {
    float p11, p22, p33 = 0.f, p12 = 0.f, p13 = 0.f, p23 = 0.f, det;
    if (n == 1) {
      det = a11 + la;
      if (det < 1e-10f) { x[0] = 0.f; *la_out = 0.f; return 2; }
      p11 = 1.f / det; p22 = 0.f;
    } else if (n == 2) {
      det = (a11 + la) * (a22 + la) - a12 * a12;
      if (det < 1e-10f) { x[0] = x[1] = 0.f; *la_out = 0.f; return 2; }
      const float di = 1.f / det;
      p11 = (a22 + la) * di; p22 = (a11 + la) * di; p12 = -a12 * di;
    } else {
      p11 = (a22 + la) * (a33 + la) - a23 * a23;
      p22 = (a11 + la) * (a33 + la) - a13 * a13;
      p33 = (a11 + la) * (a22 + la) - a12 * a12;
      p12 = a13 * a23 - a12 * (a33 + la);
      p13 = a12 * a23 - a13 * (a22 + la);
      p23 = a12 * a13 - a23 * (a11 + la);
      det = (a11 + la) * p11 + a12 * p12 + a13 * p13;
      if (det < 1e-10f) { x[0] = x[1] = x[2] = 0.f; *la_out = 0.f; return 2; }
      const float di = 1.f / det;
      p11 *= di; p22 *= di; p33 *= di; p12 *= di; p13 *= di; p23 *= di;
    }
    v1 = -p11 * b1 - p12 * b2 - p13 * b3;
    v2 = -p12 * b1 - p22 * b2 - p23 * b3;
    v3 = -p13 * b1 - p23 * b2 - p33 * b3;
    const float val = v1 * v1 + v2 * v2 + v3 * v3 - r * r;
    if (val < 1e-10f) break;
    const float deriv = -2.f * (p11 * v1 * v1 + p22 * v2 * v2 + p33 * v3 * v3)
                        - 4.f * (p12 * v1 * v2 + p13 * v1 * v3 + p23 * v2 * v3);
    const float delta = -val / deriv;
    if (delta < 1e-10f) break;
    la += delta;
  }
  x[0] = v1 * mu[0];
  if (n > 1) x[1] = v2 * mu[1];
  if (n > 2) x[2] = v3 * mu[2];
  *la_out = la;
  return la != 0.f ? 1 : 0;
}

// one elliptic contact in a sweep: its nb friction directions k .. k + nb - 1 (MuJoCo's solNoSlip elliptic branch:
// the block of A without R, diagonal at least 1e-10, b = res - A f_old, the normal force fN fixed; fN < 1e-15: zero;
// else the QCQP, onto the ellipse when active; the cost change restores a step that went up). Returns nb.
template <class S, class G>
__device__ __forceinline__ int ns_ell_block(const S& s, G& g, int k, int ndir, float (&rr)[NS_NSR], float (&yy)[NS_NSR],
                                            int (&st)[NS_NSR], float fN, float* imp, int ik, int lane) {
  const int c = g.ns_dir[k] >> 12;
  int nb = 1;
  while (nb < 3 && k + nb < ndir && (g.ns_dir[k + nb] >> 12) == c) nb++;
  float r[3] = {0.f, 0.f, 0.f}, y[3] = {0.f, 0.f, 0.f}, bc[3], x[3] = {0.f, 0.f, 0.f}, mu[3], A[3][3];
  for (int j = 0; j < nb; j++) { r[j] = ns_pick(rr, k + j); y[j] = ns_pick(yy, k + j); }
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) A[i][j] = i < nb && j < nb ? g.ns_A[k + i][k + j] : 0.f;
  for (int i = 0; i < nb; i++) A[i][i] = fmaxf(1e-10f, A[i][i]);
  for (int i = 0; i < 3; i++) {
    bc[i] = r[i];
    for (int j = 0; j < nb; j++) bc[i] -= A[i][j] * y[j];
  }
  mu[0] = mu[1] = s.con_mu[c];
#if HAS_CONDIM4
  mu[2] = PMUS(s.con_pair[c]);
#else
  mu[2] = 0.f;
#endif
  int stc;
  float la = 0.f;
  if (fN < 1e-15f) stc = 2;
  else {
    stc = ns_qcqp(nb, A, bc, mu, fN, x, &la);
    if (stc == 1) {  // onto the ellipse (projectEllipsoid, not feasible)
      float q = 0.f;
      for (int j = 0; j < nb; j++) q += x[j] * x[j] / (mu[j] * mu[j]);
      const float scl = sqrtf(fN * fN / fmaxf(1e-15f, q));
      for (int j = 0; j < nb; j++) x[j] *= scl;
    }
  }
  float d[3] = {0.f, 0.f, 0.f}, chg = 0.f;
  for (int j = 0; j < nb; j++) d[j] = x[j] - y[j];
  for (int i = 0; i < nb; i++) {
    float ad = 0.f;
    for (int j = 0; j < nb; j++) ad += A[i][j] * d[j];
    chg += 0.5f * d[i] * ad + d[i] * r[i];
  }
  if (chg > 1e-10f) {  // (the cost went up: restored, status kept)
    for (int j = 0; j < nb; j++) { x[j] = y[j]; d[j] = 0.f; }
    chg = 0.f; stc = -1;
  }
  if ((ik & 31) == lane) imp[ik >> 5] -= chg;
  for (int j = 0; j < nb; j++) {
    if (d[j] == 0.f) continue;
    const float* Ak = g.ns_A[k + j];
#pragma unroll
    for (int t = 0; t < NS_NSR; t++) {
      const int kp = lane + 32 * t;
      if (kp < ndir) rr[t] += Ak[kp] * d[j];
    }
  }
  for (int j = 0; j < nb; j++)
    if (lane == ((k + j) & 31))
#pragma unroll
      for (int t = 0; t < NS_NSR; t++)
        if (((k + j) >> 5) == t) { yy[t] = x[j]; if (stc >= 0) st[t] = stc; }
  return nb;
}
// @section psi

// pass A for an elliptic contact (delegates to elliptic.cuh's contact_psi_ell_core with phi offset)
__device__ __forceinline__ void contact_psi_phi_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                    float fric, int dim, unsigned zone, float d, float D, float dD,
                                                    float k, float b, float imp, float dimp, const float* phi, float* Wv,
                                                    float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                    , const float* Ov, const float* Oa, const float* Ol, float f3,
                                                    float* AWv, float* AWa, float* AWl
#endif
                                                    ) {
#if HAS_CONDIM4
  contact_psi_ell_core<true, true>(Vv, Va, Vl, fr, fric, dim, zone, d, D, dD, k, b, imp, dimp, phi, Wv, Wa, Wl, dbar,
                                   frbar, Ov, Oa, Ol, f3, AWv, AWa, AWl);
#else
  contact_psi_ell_core<false, true>(Vv, Va, Vl, fr, fric, dim, zone, d, D, dD, k, b, imp, dimp, phi, Wv, Wa, Wl, dbar,
                                    frbar, nullptr, nullptr, nullptr, 0.f, nullptr, nullptr, nullptr);
#endif
}

// pass B for an elliptic contact: Psi = -sum_k (f_ns - f*)_k (fr_k . V_lam) + sum_t kappa_t fr_t . (V_a + b V_v)
// (the frame rows; condim 4's torsional row on the angular motions)
__device__ __forceinline__ void contact_psi_ns_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                   float fric, int dim, float b, const float* fns, const float* kap,
                                                   float* Wv, float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                   , const float* Ov, const float* Oa, const float* Ol, float f3,
                                                   float* AWv, float* AWa, float* AWl
#endif
                                                   ) {
  float cl[3] = {-fns[0], dim >= 3 ? -fns[1] : 0.f, dim >= 3 ? -fns[2] : 0.f};
  float ca[3] = {0.f, dim >= 3 ? kap[0] : 0.f, dim >= 3 ? kap[1] : 0.f};
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
  const float awl = dim == 4 ? -fns[3] : 0.f, awa = dim == 4 ? kap[2] : 0.f;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i];
    frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
  }
#endif
  (void)fric;
  *dbar = 0.f;
}
// @section phi
    const int sx = dim >= 3 ? ns_ell_status(st, __ldcs(cw + 13)) : 3;
    float psi[4] = {0.f, 0.f, 0.f, 0.f};
    if (dim >= 3 && sx != 3) {
      const int nb = nr - 1;
      const float lt[3] = {l[1], l[2], l[3]};
      for (int t = 0; t < nb; t++) psi[1 + t] = -lt[t];  // (the pass replaced the Newton friction forces)
      if (sx == 1) {  // on the ellipse: (x . J lam1) / fN on the normal force, kappa = P J lam1
        float x[3] = {0.f, 0.f, 0.f}, xl = 0.f;
        const float fN = __ldcs(rec + OFF_NSF + rc), la = __ldcs(cw + 13);
        for (int t = 0; t < nb; t++) { x[t] = __ldcs(rec + OFF_NSF + rc + 1 + t); xl += x[t] * lt[t]; }
        psi[0] = xl / fN;
        if (lane < nb) {
          const float mt = lane == 2 ? mus : mu;
          s.ns_kap[c][lane] = (mt * mt * lt[lane] - x[lane] * xl / (fN * fN)) / la;
        }
      }
    }
    if (lane < 6) s.ns_phi[c][lane] = lane < 4 ? psi[lane] : 0.f;  // (pass A's offsets: psi = phi - J lam1)
    if (zone) {
      float jr[4] = {0.f, 0.f, 0.f, 0.f}, C[10];
      for (int q = 0; q < nr && q < 4; q++) jr[q] = __ldcs(rec + OFF_NSJAR + rc + q);
      ns_ell_C(jr, nr, dim, D, mu, mus, C);
      const float c0 = C[0] * psi[0] + C[1] * psi[1] + C[3] * psi[2] + C[6] * psi[3];
      const float c1 = C[1] * psi[0] + C[2] * psi[1] + C[5] * psi[2] + C[8] * psi[3];
      const float c2 = C[3] * psi[0] + C[5] * psi[1] + C[4] * psi[2] + C[9] * psi[3];
      const float c3 = C[6] * psi[0] + C[8] * psi[1] + C[9] * psi[2] + C[7] * psi[3];
      if (c0 != 0.f || c1 != 0.f || c2 != 0.f || c3 != 0.f)
        for (int h = 0; h < NDL_NS; h++) {
          const int i = lane + 32 * h;
          if (i < NV) s.ns_g[i] += c0 * dc[h][0] + c1 * dc[h][1] + c2 * dc[h][2] + c3 * dc[h][3];
        }
    }
    __syncwarp();
  }
// @section adj

// ---------------------------------------------------------------- noslip adjoint, elliptic cone (forest_engine.noslip)
// a contact's status for the adjoint: the tape's (0 interior, 1 on the ellipse, 2 zero, 3 untouched); on the ellipse
// with no positive multiplier: as interior
__device__ __forceinline__ int ns_ell_status(unsigned st, float la) {
  const int s0 = (int)(st & 3u);
  return s0 == 1 && !(la > 0.f) ? 0 : s0;
}

// the contact's Hessian block C (g1_engine.elliptic ell_coef's order) at the Newton rows' jar (ELL_NT rows of D0 the
// normal row's D, friction f, torsional f3)
__device__ __forceinline__ void ns_ell_C(const float* jar, int nr, int dim, float D0, float f, float f3, float* C) {
  for (int q = 0; q < 10; q++) C[q] = 0.f;
  if (nr <= 0) return;
  if (dim < 3) { C[0] = jar[0] < 0.f ? D0 : 0.f; return; }
  const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D0 / s2;
  const float mu = f * ELL_ISQ, N = jar[0] * mu;
  const float u1 = nr > 1 ? jar[1] * f : 0.f, u2 = nr > 2 ? jar[2] * f : 0.f, u3 = nr > 3 ? jar[3] * f3 : 0.f;
  const float TT = u1 * u1 + u2 * u2 + u3 * u3, T = TT <= 0.f ? 0.f : sqrtf(TT);
  if (N >= mu * T || (T <= 0.f && N >= 0.f)) return;  // top zone
  if (mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) {  // bottom zone: the rows' D
    C[0] = D0; C[2] = nr > 1 ? Dt : 0.f; C[4] = nr > 2 ? Dt : 0.f;
    if (nr > 3) C[7] = D0 / RMUL(s2, RMUL(f, f) / RMUL(f3, f3));
    return;
  }
  const float mu2 = mu * mu, dm = D0 / (mu2 * (1.f + mu2));
  if (dm == 0.f) return;
  ell_cone_hessian_c<true>(dm, mu, mu2, f, f3, N, u1, u2, u3, nr, C);
}

// M~ = M + sum over the contacts on their ellipse of J_c' P_c J_c, factored into s.L (s.L holds chol(M) on entry, and
// keeps it when no contact is on its ellipse)
__device__ __noinline__ void ns_ell_metric(Adj& s, const float* rec, int lane) {
  const int ncon = s.hdr & 255, nlim = ((unsigned)s.hdr >> 18) & 63;
  bool any = false;
  for (int c = 0; c < ncon; c++) {
    const int dim = PDIM(s.con[c] & 0xFFFFu);
    if (dim < 3) continue;
    const unsigned st = __float_as_uint(__ldcs(rec + OFF_NSST + c));
    if (ns_ell_status(st, __ldcs(rec + OFF_NSCON + NS_CON_WORDS * c + 13)) == 1) { any = true; break; }
  }
  if (!any) return;
  for (int i = lane; i < NV; i += 32)
    for (int j = 0; j <= i; j++) {
      float acc = 0.f;
      for (int k = 0; k <= j; k++) acc += s.L[TRI(i, k)] * s.L[TRI(j, k)];
      s.ns_Mt[TRI(i, j)] = acc;
    }
  __syncwarp();
  int r0 = NFLOSS + nlim + NS_NEQR;
  for (int c = 0; c < ncon; c++) {
    const unsigned e = s.con[c];
    const int pair = e & 0xFFFFu, dim = PDIM(pair);
    const int nr = max(0, min(dim >= 3 ? (dim == 4 ? 4 : 3) : 1, NEFC - r0)), rc = r0;
    r0 += dim >= 3 ? (dim == 4 ? 4 : 3) : 1;
    if (dim < 3 || nr < 2) continue;
    const float* cw = rec + OFF_NSCON + NS_CON_WORDS * c;
    const unsigned st = __float_as_uint(__ldcs(rec + OFF_NSST + c));
    const float la = __ldcs(cw + 13);
    if (ns_ell_status(st, la) != 1) continue;
    const int nb = nr - 1;
    float p[3], fr[9], x[3] = {0.f, 0.f, 0.f}, mt[3];
    for (int t = 0; t < 3; t++) p[t] = __ldcs(cw + t);
    for (int t = 0; t < 9; t++) fr[t] = __ldcs(cw + 3 + t);
    const float mu = PFOOT(pair) ? s.fric : PMU(pair);
    mt[0] = mt[1] = mu;
#if HAS_CONDIM4
    mt[2] = dim == 4 ? PMUS(pair) : 0.f;
#else
    mt[2] = 0.f;
#endif
    const float fN = __ldcs(rec + OFF_NSF + rc);
    for (int t = 0; t < nb; t++) x[t] = __ldcs(rec + OFF_NSF + rc + 1 + t);
    float P[3][3];
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++)
        P[a][b] = a < nb && b < nb ? ((a == b ? mt[a] * mt[a] : 0.f) - x[a] * x[b] / (fN * fN)) / la : 0.f;
    for (int i = lane; i < NV; i += 32) {  // J_c's columns (the friction rows) into ns_B[0 .. 2]
      float col[3], ang[3];
      ns_dof_col(s, pair, p, i, col, ang);
      s.ns_B[0][i] = dot3(fr + 3, col); s.ns_B[1][i] = dot3(fr + 6, col); s.ns_B[2][i] = nb > 2 ? dot3(fr, ang) : 0.f;
    }
    __syncwarp();
    for (int i = lane; i < NV; i += 32) {
      float u[3];
      for (int a = 0; a < 3; a++) u[a] = P[a][0] * s.ns_B[0][i] + P[a][1] * s.ns_B[1][i] + P[a][2] * s.ns_B[2][i];
      if (u[0] == 0.f && u[1] == 0.f && u[2] == 0.f) continue;
      for (int j = 0; j <= i; j++) s.ns_Mt[TRI(i, j)] += u[0] * s.ns_B[0][j] + u[1] * s.ns_B[1][j] + u[2] * s.ns_B[2][j];
    }
    __syncwarp();
  }
#if NV > 64
  chol_solve_dense(s.ns_Mt, s.L, s.ns_g, lane);
#else
  chol_solve_compact(s.ns_Mt, s.L, s.ns_g, lane);
#endif
  __syncwarp();
}
