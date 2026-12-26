// @section fwd_device

// ---- elliptic friction cones (engine_common.elliptic; MuJoCo Warp 3.17's solver.py) ----
// Shared elliptic-cone Hessian block C[0..9] (used by ell_coef and noslip's ns_ell_C).
template <bool HAS_TOR>
__device__ __forceinline__ void ell_cone_hessian_c(float dm, float mu, float mu2, float f, float f3, float N,
                                                   float u1, float u2, float u3, int nr, float* C) {
  const float uu = HAS_TOR ? (u1 * u1 + u2 * u2 + u3 * u3) : (u1 * u1 + u2 * u2);
  const float t = fmaxf(sqrtf(uu), 1e-15f), it = 1.f / t, w1 = u1 * it, w2 = u2 * it;
  const float mnt = mu * N * it, td = mu2 - mnt, ff = f * f;
  C[0] = dm * mu2;
  C[1] = -dm * mu2 * f * w1;
  C[3] = -dm * mu2 * f * w2;
  C[2] = dm * ff * (mnt * w1 * w1 + td);
  C[4] = dm * ff * (mnt * w2 * w2 + td);
  C[5] = dm * ff * mnt * w1 * w2;
  if (HAS_TOR && nr > 3) {
    const float w3 = u3 * it;
    C[6] = -dm * mu2 * f3 * w3;
    C[7] = dm * f3 * f3 * (mnt * w3 * w3 + td);
    C[8] = dm * f * f3 * mnt * w1 * w3;
    C[9] = dm * f * f3 * mnt * w2 * w3;
  }
}

// MuJoCo Warp's _eval_constraint for elliptic row r (kind 4) at the rows' jar in s: its force and cost (the cone's on
// the normal row), returns the contact's zone (0 top, 1 bottom: quadratic, 2 cone)
template <class S>
__device__ __forceinline__ int ell_row(const S& s, int r, float* force, float* cost) {
  const int c = s.efc_a[r], t = s.efc_b[r], r0 = r - t, nr = s.con_nrow[c];
  const float f = s.con_mu[c], mu = f * ELL_ISQ, N = s.efc_jar[r0] * mu;
  float TT = 0.f, uf = 0.f;
#pragma unroll
  for (int j = 1; j < ELL_NT; j++)
    if (j < nr) {
#if ELL_NT == 6
      const float fj = j < 3 ? f : (j == 3 ? PMUS(s.con_pair[c]) : PMUR(s.con_pair[c]));  // (condim 6: the rolling rows')
#elif ELL_NT == 4
#if ANC_SPIN
      const float fj = j == 3 ? PMUS(s.con_pair[c]) * s.con_anc[c][13] : f;  // (condim 4: the torsional row's friction)
#else
      const float fj = j == 3 ? PMUS(s.con_pair[c]) : f;  // (condim 4: the torsional row's friction)
#endif
#else
      const float fj = f;
#endif
      const float u = s.efc_jar[r0 + j] * fj;
      TT += u * u;
      if (j == t) uf = u * fj;
    }
  const float T = TT <= 0.f ? 0.f : sqrtf(TT), x = s.efc_jar[r], D = s.efc_D[r];
  if (N >= mu * T || (T <= 0.f && N >= 0.f)) { *force = 0.f; *cost = 0.f; return 0; }
  if (mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) { *force = -D * x; *cost = 0.5f * D * x * x; return 1; }
  const float dm = s.efc_D[r0] / (mu * mu * (1.f + mu * mu)), nmt = N - mu * T, fn = -dm * nmt * mu;
  if (t == 0) { *force = fn; *cost = 0.5f * dm * nmt * nmt; }
  else { *force = -(fn / T) * uf; *cost = 0.f; }
  return 2;
}

// contact c's Hessian coefficients C (n n, n t1, t1 t1, n t2, t2 t2, t1 t2; condim 4 also n r, r r, t1 r, t2 r; in condim-6 builds the
// block's factors, see below) at the rows' jar: condim 1 the normal row's D when active; elliptic: the bottom zone's diagonal D, the cone's block
// (curvature_terms and _elliptic_hessian_entry_from_projections on the frame rows). Returns whether C is nonzero
template <class S>
__device__ __forceinline__ bool ell_coef(const S& s, int c, float* C) {
  const int r0 = s.con_row[c], nr = s.con_nrow[c];
#pragma unroll
  for (int k = 0; k < ELL_NC; k++) C[k] = 0.f;
  if (nr <= 0) return false;
  const float D0 = s.efc_D[r0];
  if (s.con_dim[c] < 3) {
    C[0] = s.efc_jar[r0] < 0.f ? D0 : 0.f;
    return C[0] != 0.f;
  }
  float fo, co;
  const int z = ell_row(s, r0, &fo, &co);
  if (z == 0) return false;
#if ELL_NT == 6
  // the 6 x 6 block from 12 words: C = a g g' + diag(0, e) - beta h h' with g = (1, -h): a = C[0], beta = C[1],
  // h = C[2 .. 6], e = C[7 .. 11] (rows 1 .. 5). Bottom zone: h = 0, e the rows' D; cone zone: h = f^2 x / T (the
  // gradient of T), e = beta f^2, beta = dm mu (mu T - N) / T
  const float f = s.con_mu[c], mu = f * ELL_ISQ;
  C[0] = D0;
  if (z == 1) {
#pragma unroll
    for (int j = 1; j < 6; j++) C[6 + j] = nr > j ? s.efc_D[r0 + j] : 0.f;
    return true;
  }
  const float a = D0 / (1.f + mu * mu);
  if (a == 0.f) return false;
  float ff[6], TT = 0.f;
#pragma unroll
  for (int j = 1; j < 6; j++) {
    ff[j] = nr > j ? (j < 3 ? f : (j == 3 ? PMUS(s.con_pair[c]) : PMUR(s.con_pair[c]))) : 0.f;
    const float u = nr > j ? s.efc_jar[r0 + j] * ff[j] : 0.f;
    C[1 + j] = u;
    TT += u * u;
  }
  const float T = fmaxf(sqrtf(TT), 1e-15f), beta = a * (T - s.efc_jar[r0]) / T;
  C[0] = a; C[1] = beta;
#pragma unroll
  for (int j = 1; j < 6; j++) { C[1 + j] *= ff[j] / T; C[6 + j] = beta * ff[j] * ff[j]; }
  return true;
#else
  if (z == 1) {
    C[0] = D0;
    C[2] = nr > 1 ? s.efc_D[r0 + 1] : 0.f;
    C[4] = nr > 2 ? s.efc_D[r0 + 2] : 0.f;
#if ELL_NT == 4
    C[7] = nr > 3 ? s.efc_D[r0 + 3] : 0.f;
#endif
    return true;
  }
  const float f = s.con_mu[c], mu = f * ELL_ISQ, mu2 = mu * mu, dm = D0 / (mu2 * (1.f + mu2));
  if (dm == 0.f) return false;
  const float n = s.efc_jar[r0] * mu, u1 = nr > 1 ? s.efc_jar[r0 + 1] * f : 0.f, u2 = nr > 2 ? s.efc_jar[r0 + 2] * f : 0.f;
#if ELL_NT == 4
#if ANC_SPIN
  const float f3 = nr > 3 ? PMUS(s.con_pair[c]) * s.con_anc[c][13] : 0.f, u3 = nr > 3 ? s.efc_jar[r0 + 3] * f3 : 0.f;
#else
  const float f3 = nr > 3 ? PMUS(s.con_pair[c]) : 0.f, u3 = nr > 3 ? s.efc_jar[r0 + 3] * f3 : 0.f;
#endif
  ell_cone_hessian_c<true>(dm, mu, mu2, f, f3, n, u1, u2, u3, nr, C);
#else
  ell_cone_hessian_c<false>(dm, mu, mu2, f, 0.f, n, u1, u2, 0.f, nr, C);
#endif
  return true;
#endif
}

// an elliptic contact in the line search: its rows' jar x and J p j at alpha = 0, their D, the cone's mu, the friction f
struct EllLs {
  float x[ELL_NT], j[ELL_NT], D[ELL_NT], mu, f;
#if ELL_NT >= 4
  float f3;  // the torsional row's friction (condim 4)
#endif
#if ELL_NT == 6
  float f4;  // the rolling rows' (condim 6)
#endif
  int nr;  // 0: not an elliptic contact (or none)
};
template <class S>
__device__ __forceinline__ void ell_ls_load(const S& s, int c, int ncon, EllLs& e) {
  e.nr = 0;
  e.mu = e.f = 0.f;
#if ELL_NT >= 4
  e.f3 = 0.f;
#endif
#if ELL_NT == 6
  e.f4 = 0.f;
#endif
#pragma unroll
  for (int k = 0; k < ELL_NT; k++) e.x[k] = e.j[k] = e.D[k] = 0.f;
  if (c >= ncon || s.con_dim[c] < 3 || s.con_nrow[c] <= 0) return;
  const int r0 = s.con_row[c];
  e.nr = s.con_nrow[c];
  e.f = s.con_mu[c];
  e.mu = e.f * ELL_ISQ;
#if ELL_NT == 6
  e.f4 = PMUR(s.con_pair[c]);
#endif
#if ELL_NT >= 4
#if ANC_SPIN
  e.f3 = PMUS(s.con_pair[c]) * s.con_anc[c][13];
#else
  e.f3 = PMUS(s.con_pair[c]);
#endif
#endif
#pragma unroll
  for (int k = 0; k < ELL_NT; k++)
    if (k < e.nr) { e.x[k] = s.efc_jar[r0 + k]; e.j[k] = s.efc_jv[r0 + k]; e.D[k] = s.efc_D[r0 + k]; }
}
// the contact's cost derivative d1, curvature d2 and cost at alpha (MuJoCo Warp's _eval_elliptic_*); returns its zone
__device__ __forceinline__ int ell_ls_eval(const EllLs& e, float alpha, float* d1, float* d2, float* cost) {
  *d1 = *d2 = *cost = 0.f;
  if (e.nr == 0) return 0;
  float xa[ELL_NT];
#pragma unroll
  for (int k = 0; k < ELL_NT; k++) xa[k] = e.x[k] + alpha * e.j[k];
#if ELL_NT == 6
  const float N = xa[0] * e.mu, u1 = xa[1] * e.f, u2 = xa[2] * e.f, u3 = xa[3] * e.f3, u4 = xa[4] * e.f4,
              u5 = xa[5] * e.f4, TT = u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4 + u5 * u5;
#elif ELL_NT == 4
  const float N = xa[0] * e.mu, u1 = xa[1] * e.f, u2 = xa[2] * e.f, u3 = xa[3] * e.f3, TT = u1 * u1 + u2 * u2 + u3 * u3;
#else
  const float N = xa[0] * e.mu, u1 = xa[1] * e.f, u2 = xa[2] * e.f, TT = u1 * u1 + u2 * u2;
#endif
  const float T = TT <= 0.f ? 0.f : sqrtf(TT);
  if (N >= e.mu * T || (T <= 0.f && N >= 0.f)) return 0;
  if (e.mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) {
#pragma unroll
    for (int k = 0; k < ELL_NT; k++) {
      *d1 += e.D[k] * xa[k] * e.j[k];
      *d2 += e.D[k] * e.j[k] * e.j[k];
      *cost += 0.5f * e.D[k] * xa[k] * xa[k];
    }
    return 1;
  }
  const float dm = e.D[0] / (e.mu * e.mu * (1.f + e.mu * e.mu));
#if ELL_NT == 6
  const float v1 = e.j[1] * e.f, v2 = e.j[2] * e.f, v3 = e.j[3] * e.f3, v4 = e.j[4] * e.f4, v5 = e.j[5] * e.f4,
              T1 = (u1 * v1 + u2 * v2 + u3 * v3 + u4 * v4 + u5 * v5) / T,
              T2 = (v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5 - T1 * T1) / T;
#elif ELL_NT == 4
  const float v1 = e.j[1] * e.f, v2 = e.j[2] * e.f, v3 = e.j[3] * e.f3, T1 = (u1 * v1 + u2 * v2 + u3 * v3) / T,
              T2 = (v1 * v1 + v2 * v2 + v3 * v3 - T1 * T1) / T;
#else
  const float v1 = e.j[1] * e.f, v2 = e.j[2] * e.f, T1 = (u1 * v1 + u2 * v2) / T, T2 = (v1 * v1 + v2 * v2 - T1 * T1) / T;
#endif
  const float r = N - e.mu * T, r1 = e.j[0] * e.mu - e.mu * T1;
  *d1 = dm * r * r1;
  *d2 = dm * (r1 * r1 - e.mu * r * T2);
  *cost = 0.5f * dm * r * r;
  return 2;
}
// contact c's rows' forces at the rows' jar into efc_jv (ell_row each)
template <class S>
__device__ __forceinline__ void ell_forces(S& s, int c, int ncon) {
  if (c >= ncon || s.con_dim[c] < 3) return;
  const int r0 = s.con_row[c], nr = s.con_nrow[c];
  for (int k = 0; k < nr; k++) {
    float fo, co;
    ell_row(s, r0 + k, &fo, &co);
    s.efc_jv[r0 + k] = fo;
  }
}
// any contact on its cone zone at the rows' jar (warp vote)
template <class S>
__device__ __forceinline__ bool ell_any_cone(const S& s, int lane) {
  bool cone = false;
  const int ncon = min(s.ncon, MAXCON);
  for (int c = lane; c < ncon; c += 32)
    if (s.con_dim[c] >= 3 && s.con_nrow[c] > 0) {
      float fo, co;
      cone |= ell_row(s, s.con_row[c], &fo, &co) == 2;
    }
  return __any_sync(0xffffffffu, cone);
}

// @section adj_core

// Shared elliptic contact Psi_c VJP core (used by contact_psi_vjp_ell, contact_psi_vjp_ell4, and noslip's
// contact_psi_phi_ell): HAS_TOR enables condim-4 torsional row; HAS_PHI adds offset phi[0..3] to lf[0..3].
template <bool HAS_TOR, bool HAS_PHI>
__device__ __forceinline__ void contact_psi_ell_core(
    const float* Vv, const float* Va, const float* Vl, const float* fr, float fric, int dim, unsigned zone, float d,
    float D, float dD, float k, float b, float imp, float dimp, const float* phi, float* Wv, float* Wa, float* Wl,
    float* dbar, float* frbar, const float* Ov, const float* Oa, const float* Ol, float f3, float* AWv, float* AWa,
    float* AWl
#if DK_ANCHOR
    , float as1 = 0.f, float as2 = 0.f, float as3 = 0.f  // (anchor) k s_t, k theta
#endif
    ) {
  float vf[4] = {0.f, 0.f, 0.f, 0.f}, af[4] = {0.f, 0.f, 0.f, 0.f}, lf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  if (HAS_TOR) { vf[3] = dot3(fr, Ov); af[3] = dot3(fr, Oa); lf[3] = dot3(fr, Ol); }
  const bool tor = HAS_TOR && (dim == 4);
  const float lw[4] = {
    HAS_PHI ? lf[0] + phi[0] : lf[0],
    HAS_PHI ? lf[1] + phi[1] : lf[1],
    HAS_PHI ? lf[2] + phi[2] : lf[2],
    HAS_TOR ? (HAS_PHI ? lf[3] + phi[3] : lf[3]) : 0.f,
  };
  const float g = k * imp * d, gd = k * (imp + dimp * d);
#if DK_ANCHOR  // (anchor) the friction rows' position terms k K I s_t, the torsional row's k K I theta
  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1] + k * imp * as1, af[2] + b * vf[2] + k * imp * as2,
                      HAS_TOR ? af[3] + b * vf[3] + k * imp * as3 : 0.f};
  const float ga1 = k * dimp * as1, ga2 = k * dimp * as2;  // their derivatives in the distance
#if ANC_SPIN  // the spin spring kappa f_n theta enters as k K I as3 = kappa f_n theta / D_r, D_r ~ I / (1 - I)
  const float ga3 = ANC_KAPPA > 0.f ? -k * dimp * as3 / fmaxf(1.f - imp, 1e-6f) : k * dimp * as3;
#else
  const float ga3 = k * dimp * as3;
#endif
#else
  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2], HAS_TOR ? af[3] + b * vf[3] : 0.f};
#endif
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, db = 0.f;  // -f and C l (frame components)
  if (dim < 3) {  // condim 1: the frictionless normal row
    if (zone & 1u) { cl[0] = D * x[0]; ca[0] = D * lw[0]; db = lw[0] * (dD * x[0] + D * gd); }
  } else if (zone & 1u) {  // bottom zone: every row quadratic
    const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D / s2, dDt = dD / s2;
    cl[0] = D * x[0]; cl[1] = Dt * x[1]; cl[2] = Dt * x[2];
    ca[0] = D * lw[0]; ca[1] = Dt * lw[1]; ca[2] = Dt * lw[2];
    db = lw[0] * (dD * x[0] + D * gd) + dDt * (lw[1] * x[1] + lw[2] * x[2]);
#if DK_ANCHOR
    db += Dt * (lw[1] * ga1 + lw[2] * ga2);
#endif
    if (tor) {
      const float sr = RMUL(s2, RMUL(fric, fric) / RMUL(f3, f3)), Dr = D / sr, dDr = dD / sr;
      cl[3] = Dr * x[3]; ca[3] = Dr * lw[3];
      db += dDr * lw[3] * x[3];
#if DK_ANCHOR
      db += Dr * lw[3] * ga3;
#endif
    }
  } else if (zone & 2u) {  // cone zone
    const float mu = fric * ELL_ISQ, mu2 = mu * mu, dm = D / (mu2 * (1.f + mu2));
    const float N = x[0] * mu, u1 = x[1] * fric, u2 = x[2] * fric, u3 = tor ? x[3] * f3 : 0.f;
    const float T = sqrtf(HAS_TOR ? (u1 * u1 + u2 * u2 + u3 * u3) : (u1 * u1 + u2 * u2));
    if (T > 0.f && dm != 0.f) {
      const float r = N - mu * T, sv = dm * r * mu, w1 = u1 / T, w2 = u2 / T, w3 = HAS_TOR ? u3 / T : 0.f;
      cl[0] = sv; cl[1] = -sv * fric * w1; cl[2] = -sv * fric * w2; cl[3] = tor ? -sv * f3 * w3 : 0.f;
      const float tt = fmaxf(T, 1e-15f), v1 = u1 / tt, v2 = u2 / tt, v3 = HAS_TOR ? u3 / tt : 0.f;
      const float mnt = mu * N / tt, td = mu2 - mnt, ff = fric * fric;
      const float C00 = dm * mu2, C01 = -dm * mu2 * fric * v1, C02 = -dm * mu2 * fric * v2;
      const float C11 = dm * ff * (mnt * v1 * v1 + td), C22 = dm * ff * (mnt * v2 * v2 + td), C12 = dm * ff * mnt * v1 * v2;
      if (HAS_TOR) {
        const float C03 = -dm * mu2 * f3 * v3, C33 = tor ? dm * f3 * f3 * (mnt * v3 * v3 + td) : 0.f;
        const float C13 = dm * fric * f3 * mnt * v1 * v3, C23 = dm * fric * f3 * mnt * v2 * v3;
        ca[0] = C00 * lw[0] + C01 * lw[1] + C02 * lw[2] + C03 * lw[3];
        ca[1] = C01 * lw[0] + C11 * lw[1] + C12 * lw[2] + C13 * lw[3];
        ca[2] = C02 * lw[0] + C12 * lw[1] + C22 * lw[2] + C23 * lw[3];
        ca[3] = C03 * lw[0] + C13 * lw[1] + C23 * lw[2] + C33 * lw[3];
      } else {
        ca[0] = C00 * lw[0] + C01 * lw[1] + C02 * lw[2];
        ca[1] = C01 * lw[0] + C11 * lw[1] + C12 * lw[2];
        ca[2] = C02 * lw[0] + C12 * lw[1] + C22 * lw[2];
      }
      const float psi = cl[0] * lw[0] + cl[1] * lw[1] + cl[2] * lw[2] + (HAS_TOR ? cl[3] * lw[3] : 0.f);
      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)
#if DK_ANCHOR
      db += ca[1] * ga1 + ca[2] * ga2 + (HAS_TOR ? ca[3] * ga3 : 0.f);
#endif
    }
  }
  if (!tor) { cl[3] = 0.f; ca[3] = 0.f; }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
    if (HAS_TOR) { AWl[i] = cl[3] * fr[i]; AWa[i] = ca[3] * fr[i]; AWv[i] = b * AWa[i]; }
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
  if (HAS_TOR) {
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[i] += cl[3] * Ol[i] + ca[3] * (Oa[i] + b * Ov[i]);
  }
  *dbar = db;
}

// @section adj

// the elliptic contact's Psi_c VJP (contact_psi_vjp's contract; condim 1 / 3)
__device__ __forceinline__ void contact_psi_vjp_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                    float fric, int dim, unsigned zone, float d, float D, float dD,
                                                    float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                    float* Wl, float* dbar, float* frbar
#if DK_ANCHOR
                                                    , float as1, float as2  // (anchor) k s_t
#endif
                                                    ) {
  contact_psi_ell_core<false, false>(Vv, Va, Vl, fr, fric, dim, zone, d, D, dD, k, b, imp, dimp, nullptr, Wv, Wa, Wl,
                                     dbar, frbar, nullptr, nullptr, nullptr, 0.f, nullptr, nullptr, nullptr
#if DK_ANCHOR
                                     , as1, as2, 0.f
#endif
                                     );
}

// @section adj4

// contact_psi_vjp_ell with condim 4 (torsional row 3 on relative angular motions Om)
__device__ __forceinline__ void contact_psi_vjp_ell4(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                     float fric, int dim, unsigned zone, float d, float D, float dD,
                                                     float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                     float* Wl, float* dbar, float* frbar, const float* Ov,
                                                     const float* Oa, const float* Ol, float f3, float* AWv, float* AWa,
                                                     float* AWl
#if DK_ANCHOR
                                                     , float as1, float as2, float as3  // (anchor) k s_t, k theta
#endif
                                                     ) {
  contact_psi_ell_core<true, false>(Vv, Va, Vl, fr, fric, dim, zone, d, D, dD, k, b, imp, dimp, nullptr, Wv, Wa, Wl,
                                    dbar, frbar, Ov, Oa, Ol, f3, AWv, AWa, AWl
#if DK_ANCHOR
                                    , as1, as2, as3
#endif
                                    );
}

// @section adj6

// contact_psi_vjp_ell in a condim-6 build: every contact's rows by ell6_rows (condim 1 / 3 / 4 / 6), the cone's block by
// ell_coef's factors: a (l0 - q) on the normal row, e_j l_j - h_j (a (l0 - q) + beta q) on the others, q = h . l
__device__ __forceinline__ void contact_psi_vjp_ell6(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                     float fric, int dim, unsigned zone, float d, float D, float dD,
                                                     float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                     float* Wl, float* dbar, float* frbar, const float* Ov,
                                                     const float* Oa, const float* Ol, float f3, float mur, float* AWv,
                                                     float* AWa, float* AWl) {
  float x[6], l[6], f[6], cl[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ca[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // -f and C l
  const int nr = ell6_rows(Vv, Va, Vl, fr, fric, dim, d, k, b, imp, Ov, Oa, Ol, f3, mur, x, l, f);
  const float gd = k * (imp + dimp * d);
  float db = 0.f;
  if (zone & 1u) {  // condim 1's row, or the bottom zone: every row quadratic
    const float s2 = RMUL(RMUL(ELL_ISQ, ELL_ISQ), RMUL(fric, fric));
#pragma unroll
    for (int j = 0; j < 6; j++) {
      if (j >= nr) break;
      const float w = j ? f[j] * f[j] / s2 : 1.f;  // D_j / D
      cl[j] = w * D * x[j]; ca[j] = w * D * l[j];
      db += w * dD * l[j] * x[j];
    }
    db += D * l[0] * gd;
  } else if (dim >= 3 && (zone & 2u)) {  // cone zone
    const float mu = fric * ELL_ISQ, a = D / (1.f + mu * mu);
    float TT = 0.f;
#pragma unroll
    for (int j = 1; j < 6; j++) TT += f[j] * f[j] * x[j] * x[j];
    const float T = sqrtf(TT);
    if (T > 0.f && a != 0.f) {
      const float sv = a * (x[0] - T), beta = -sv / T;
      float h[6], q = 0.f, psi = sv * l[0];
      cl[0] = sv;
#pragma unroll
      for (int j = 1; j < 6; j++) { h[j] = f[j] * f[j] * x[j] / T; q += h[j] * l[j]; cl[j] = -sv * h[j]; psi += cl[j] * l[j]; }
      ca[0] = a * (l[0] - q);
      const float t = ca[0] + beta * q;
#pragma unroll
      for (int j = 1; j < 6; j++) ca[j] = beta * f[j] * f[j] * l[j] - h[j] * t;
      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D)
    }
  }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    AWl[i] = cl[3] * fr[i] + cl[4] * fr[3 + i] + cl[5] * fr[6 + i];
    AWa[i] = ca[3] * fr[i] + ca[4] * fr[3 + i] + ca[5] * fr[6 + i];
    Wv[i] = b * Wa[i]; AWv[i] = b * AWa[i];
    const float ab = Va[i] + b * Vv[i], oab = Oa[i] + b * Ov[i];
#pragma unroll
    for (int j = 0; j < 3; j++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab + cl[3 + j] * Ol[i] + ca[3 + j] * oab;
  }
  *dbar = db;
}
