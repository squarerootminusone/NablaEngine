// @section ls
    constexpr int RT = (NEFC + 31) / 32;
    const int nefc = s.nefc;
    float rx[RT], rj[RT], rD[RT], rF[RT];
    unsigned ellm = 0u;  // the lane's elliptic rows (kind 4): their cost per contact (EllLs) below
#pragma unroll
    for (int t = 0; t < RT; t++) {
      int r = lane + 32 * t;
      bool v = r < nefc;
      rx[t] = v ? s.efc_jar[r] : 0.f; rj[t] = v ? s.efc_jv[r] : 0.f; rD[t] = v ? s.efc_D[r] : 0.f;
      rF[t] = row_floss(s, r);
      if (v && s.efc_kind[r] == 4) ellm |= 1u << t;
    }
    const int ncon_e = min(s.ncon, MAXCON);
    EllLs el[2];  // the lane's contacts lane, lane + 32
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) ell_ls_load(s, lane + 32 * h2, ncon_e, el[h2]);
    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f;
    unsigned long long zprev = 0ull;  // the rows' pieces, 2 bits each (up to 32 per lane)
    unsigned zeprev = 0u;  // the contacts' zones
    bool newton = false;
    for (int k = 0; k <= 40; k++) {
      float fd = 0.f, fdd = 0.f;
      unsigned long long z = 0ull;
      bool cone = false;
#pragma unroll
      for (int t = 0; t < RT; t++) {
        if (32 * t >= nefc) break;
        if ((ellm >> t) & 1u) continue;
        float ds, dd, jv = rj[t];
        z |= (unsigned long long)row_piece(lane + 32 * t, rx[t] + alpha * jv, rD[t], rF[t], &ds, &dd) << (2 * t);
        fd += ds * jv; fdd += dd * jv * jv;
      }
      unsigned ze = 0u;
#pragma unroll
      for (int h2 = 0; h2 < 2; h2++) {
        float e1, e2, ec;
        const int zz = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);
        ze |= (unsigned)zz << (2 * h2);
        cone |= zz == 2;
        fd += e1; fdd += e2;
      }
      if (__all_sync(0xffffffffu, newton && z == zprev && ze == zeprev && !cone)) break;  // every row / contact kept
      if (k == 40) break;
#ifdef DK_PROFILE
      if (lane == 0) s.prof[13]++;
#endif
      fd = warp_sum(fd) + a1 + alpha * a2;
      fdd = warp_sum(fdd) + a2;
      if (k == 0) { d0 = fd; if (UNIFORM(d0 >= 0.f)) break; }
      if (UNIFORM(fabsf(fd) <= 1e-7f * fabsf(d0))) break;
      if (fd < 0.f) lo = alpha; else hi = alpha;
      float nx = alpha - fd / fdd;
      newton = nx > lo && nx < hi;
      if (!newton) nx = hi < 1e29f ? 0.5f * (lo + hi) : 2.f * fmaxf(alpha, 1e-6f);
      zprev = z; zeprev = ze;
      alpha = nx;
    }
    // move along p: qacc, M qacc and J qacc - aref are linear in alpha; with the new cost (as total_cost) and the rows'
    // forces for newton_grad (the elliptic rows' per contact, after their rows' jar are all written)
    float g = 0.f;
    for (int i = lane; i < NV; i += 32) {
      float qa = s.qacc[i] + alpha * s.p[i], ma = s.Ma[i] + alpha * s.Mp[i];
      s.qacc[i] = qa; s.Ma[i] = ma;
      g += 0.5f * (ma - s.qsm[i]) * (qa - s.qacc0[i]);
    }
    bool chg = false;  // a row of this lane changes its zone (tape: the Hessian factored above is then out of date)
#pragma unroll
    for (int t = 0; t < RT; t++) {
      int r = lane + 32 * t;
      if (32 * t >= nefc) break;
      if (r < nefc) {
        float xn = rx[t] + alpha * rj[t], ds, dd;
        s.efc_jar[r] = xn;
        if ((ellm >> t) & 1u) continue;
        int z0 = row_piece(r, rx[t], rD[t], rF[t], &ds, &dd), z1 = row_piece(r, xn, rD[t], rF[t], &ds, &dd);
        chg |= z0 != z1;
        g += row_cost(z1, xn, rD[t], rF[t]);
        s.efc_jv[r] = -ds;  // the line search's J p is not needed any more
      }
    }
    __syncwarp();
    bool econe = false;
#pragma unroll
    for (int h2 = 0; h2 < 2; h2++) {
      float e1, e2, ec0, ec;
      const int z0 = ell_ls_eval(el[h2], 0.f, &e1, &e2, &ec0), z1 = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);
      chg |= z0 != z1;
      econe |= z1 == 2;
      g += ec;
      ell_forces(s, lane + 32 * h2, ncon_e);
    }
    zsame = !__any_sync(0xffffffffu, chg || econe);  // then the next H is this one (a cone contact's changes with jar)
// @section adj

// the elliptic contact's Psi_c VJP (contact_psi_vjp's contract; fric: the friction coefficient, zone: the tape's bits
// of the contact's rows, bit 0 = bottom zone, bit 1 = cone zone; top zone: zone 0, everything 0):
// Psi_c = -sum_k f_k(x) l_k over the frame rows k (l_k = fr_k . V_lam), x_k = fr_k . V_a + b fr_k . V_v (+ k imp d on
// the normal row), f the forward's forces (ell_row); dPsi_c / dx = C l with C the contact's Hessian block (ell_coef):
// the bottom zone's diagonal D (tangent rows D / impratio), the cone's block
__device__ __forceinline__ void contact_psi_vjp_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                    float fric, int dim, unsigned zone, float d, float D, float dD,
                                                    float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                    float* Wl, float* dbar, float* frbar) {
  float vf[3], af[3], lf[3];
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  const float x[3] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2]};
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f}, db = 0.f;  // -f and C l (frame components)
  if (dim != 3) {  // condim 1: the frictionless normal row
    if (zone & 1u) { cl[0] = D * x[0]; ca[0] = D * lf[0]; db = lf[0] * (dD * x[0] + D * gd); }
  } else if (zone & 1u) {  // bottom zone: every row quadratic
    const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D / s2, dDt = dD / s2;
    cl[0] = D * x[0]; cl[1] = Dt * x[1]; cl[2] = Dt * x[2];
    ca[0] = D * lf[0]; ca[1] = Dt * lf[1]; ca[2] = Dt * lf[2];
    db = lf[0] * (dD * x[0] + D * gd) + dDt * (lf[1] * x[1] + lf[2] * x[2]);
  } else if (zone & 2u) {  // cone zone
    const float mu = fric * ELL_ISQ, mu2 = mu * mu, dm = D / (mu2 * (1.f + mu2));
    const float N = x[0] * mu, u1 = x[1] * fric, u2 = x[2] * fric, T = sqrtf(u1 * u1 + u2 * u2);
    if (T > 0.f && dm != 0.f) {
      const float r = N - mu * T, sv = dm * r * mu, w1 = u1 / T, w2 = u2 / T;  // f_0 = -sv, f_j = sv fric w_j
      cl[0] = sv; cl[1] = -sv * fric * w1; cl[2] = -sv * fric * w2;
      const float tt = fmaxf(T, 1e-15f), v1 = u1 / tt, v2 = u2 / tt, mnt = mu * N / tt, td = mu2 - mnt, ff = fric * fric;
      const float C00 = dm * mu2, C01 = -dm * mu2 * fric * v1, C02 = -dm * mu2 * fric * v2;
      const float C11 = dm * ff * (mnt * v1 * v1 + td), C22 = dm * ff * (mnt * v2 * v2 + td), C12 = dm * ff * mnt * v1 * v2;
      ca[0] = C00 * lf[0] + C01 * lf[1] + C02 * lf[2];
      ca[1] = C01 * lf[0] + C11 * lf[1] + C12 * lf[2];
      ca[2] = C02 * lf[0] + C12 * lf[1] + C22 * lf[2];
      const float psi = cl[0] * lf[0] + cl[1] * lf[1] + cl[2] * lf[2];
      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)
    }
  }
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
  *dbar = db;
}

// @section adj4

// contact_psi_vjp_ell with condim 4 (g1_engine.condim4): the torsional row 3 on the contact's relative angular motions
// Om (x_3 = n . Om_a + b n . Om_v, l_3 = n . Om_lam; scale f3 = friction[2], D_3 = D / (impratio^-1 f0^2 / f3^2)); its
// weights on the angular columns AW = (aw n) and n's cotangent in frbar
__device__ __forceinline__ void contact_psi_vjp_ell4(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                     float fric, int dim, unsigned zone, float d, float D, float dD,
                                                     float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                     float* Wl, float* dbar, float* frbar, const float* Ov,
                                                     const float* Oa, const float* Ol, float f3, float* AWv, float* AWa,
                                                     float* AWl) {
  float vf[4], af[4], lf[4];
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  vf[3] = dot3(fr, Ov); af[3] = dot3(fr, Oa); lf[3] = dot3(fr, Ol);
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2], af[3] + b * vf[3]};
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, db = 0.f;  // -f and C l (frame components)
  const bool tor = dim == 4;
  if (dim < 3) {  // condim 1: the frictionless normal row
    if (zone & 1u) { cl[0] = D * x[0]; ca[0] = D * lf[0]; db = lf[0] * (dD * x[0] + D * gd); }
  } else if (zone & 1u) {  // bottom zone: every row quadratic
    const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D / s2, dDt = dD / s2;
    cl[0] = D * x[0]; cl[1] = Dt * x[1]; cl[2] = Dt * x[2];
    ca[0] = D * lf[0]; ca[1] = Dt * lf[1]; ca[2] = Dt * lf[2];
    db = lf[0] * (dD * x[0] + D * gd) + dDt * (lf[1] * x[1] + lf[2] * x[2]);
    if (tor) {
      const float sr = RMUL(s2, RMUL(fric, fric) / RMUL(f3, f3)), Dr = D / sr, dDr = dD / sr;
      cl[3] = Dr * x[3]; ca[3] = Dr * lf[3];
      db += dDr * lf[3] * x[3];
    }
  } else if (zone & 2u) {  // cone zone
    const float mu = fric * ELL_ISQ, mu2 = mu * mu, dm = D / (mu2 * (1.f + mu2));
    const float N = x[0] * mu, u1 = x[1] * fric, u2 = x[2] * fric, u3 = tor ? x[3] * f3 : 0.f;
    const float T = sqrtf(u1 * u1 + u2 * u2 + u3 * u3);
    if (T > 0.f && dm != 0.f) {
      const float r = N - mu * T, sv = dm * r * mu, w1 = u1 / T, w2 = u2 / T, w3 = u3 / T;
      cl[0] = sv; cl[1] = -sv * fric * w1; cl[2] = -sv * fric * w2; cl[3] = -sv * f3 * w3;
      const float tt = fmaxf(T, 1e-15f), v1 = u1 / tt, v2 = u2 / tt, v3 = u3 / tt, mnt = mu * N / tt, td = mu2 - mnt;
      const float ff = fric * fric;
      const float C00 = dm * mu2, C01 = -dm * mu2 * fric * v1, C02 = -dm * mu2 * fric * v2, C03 = -dm * mu2 * f3 * v3;
      const float C11 = dm * ff * (mnt * v1 * v1 + td), C22 = dm * ff * (mnt * v2 * v2 + td), C12 = dm * ff * mnt * v1 * v2;
      const float C33 = tor ? dm * f3 * f3 * (mnt * v3 * v3 + td) : 0.f, C13 = dm * fric * f3 * mnt * v1 * v3,
                  C23 = dm * fric * f3 * mnt * v2 * v3;
      ca[0] = C00 * lf[0] + C01 * lf[1] + C02 * lf[2] + C03 * lf[3];
      ca[1] = C01 * lf[0] + C11 * lf[1] + C12 * lf[2] + C13 * lf[3];
      ca[2] = C02 * lf[0] + C12 * lf[1] + C22 * lf[2] + C23 * lf[3];
      ca[3] = C03 * lf[0] + C13 * lf[1] + C23 * lf[2] + C33 * lf[3];
      const float psi = cl[0] * lf[0] + cl[1] * lf[1] + cl[2] * lf[2] + cl[3] * lf[3];
      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)
    }
  }
  if (!tor) { cl[3] = 0.f; ca[3] = 0.f; }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
    AWl[i] = cl[3] * fr[i]; AWa[i] = ca[3] * fr[i]; AWv[i] = b * AWa[i];
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#pragma unroll
  for (int i = 0; i < 3; i++) frbar[i] += cl[3] * Ol[i] + ca[3] * (Oa[i] + b * Ov[i]);
  *dbar = db;
}

