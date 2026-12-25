// @section adj

// ---------------------------------------------------------------- noslip adjoint (forest_engine.noslip)
// contact rows on dof i: J_u,i = s_i u . col_i, and the angular one s_i u . z_i (0 for translations and slides)
__device__ __forceinline__ void ns_dof_col(const Adj& s, int pair, const float* p, int i, float* col, float* ang) {
  const int b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  const int bi = c_dofbody[i];
  for (int t = 0; t < 3; t++) col[t] = ang[t] = 0.f;
  if (!(((m1 ^ m2) >> bi) & 1u)) return;
  const float sg = (m2 >> bi) & 1u ? 1.f : -1.f;
  const int jt = JT_OF(bi), k = i - c_dadr[bi];
  if (jt == JFREE && k < 3) { col[k] = sg; return; }
  float z[3], r[3];
  if (jt == JFREE) {
    const float ek[3] = {k == 3 ? 1.f : 0.f, k == 4 ? 1.f : 0.f, k == 5 ? 1.f : 0.f};
    qrot(s.Q[bi], ek, z);
  } else qrot(s.Q[bi], c_axis + 3 * bi, z);
  if (jt == JSLIDE) { for (int t = 0; t < 3; t++) col[t] = sg * z[t]; return; }
  for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
  cross(z, r, col);
  for (int t = 0; t < 3; t++) { col[t] *= sg; ang[t] = sg * z[t]; }
}

// b = L^-1 b in place (packed lower L, shared b)
__device__ __noinline__ void ns_fwd_solve(const float* L, float* b, int lane) {
  for (int k = 0; k < NV; k++) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = k + 1 + lane; i < NV; i += 32) b[i] -= L[TRI(i, k)] * bk;
    __syncwarp();
  }
}
__device__ __noinline__ void ns_bwd_solve(const float* L, float* b, int lane) {
  for (int k = NV - 1; k >= 0; k--) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = lane; i < k; i += 32) b[i] -= L[TRI(k, i)] * bk;
    __syncwarp();
  }
}

// the noslip stage after adj_solves (s.abar = a bar of the noslip acceleration): lam1 (s.ns_l1), lamN (s.ns_lN), and
// per contact ns_fns, ns_phi, ns_kap (noslip elliptic adjoint)
__device__ __noinline__ void adj_noslip(Adj& s, const float* rec, int lane) {
  LANE_BOUND(lane);
  const int ncon = s.hdr & 255, nlim = ((unsigned)s.hdr >> 18) & 63;
  for (int i = lane; i < NV; i += 32) s.ns_u[i] = s.abar[i];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LM + e);
  __syncwarp();
  ns_fwd_solve(s.L, s.ns_u, lane);
  // the free directions (contact by contact, pair by pair) in batches of 32, one lane per direction: their rows g
  // (ns_B), Z = L^-1 g, classical Gram-Schmidt twice against the columns so far (Q in ns_Q, coefficients in ns_Hb),
  // then right-looking modified Gram-Schmidt within the batch. A direction whose residual norm is above 1e-3 of its
  // own norm becomes the next unit column (R in ns_R); dependent directions get lam2 = 0. (Was: one direction at a time
  // on the whole warp, 16 of the backward's 42 ms on the G1.)
  int rank = 0;
  for (int b0 = 0;; b0 += 32) {
    int nS = 0, r0 = nlim;
    for (int i = lane; i < 32 * NV; i += 32) (&s.ns_B[0][0])[i] = 0.f;
    __syncwarp();
    for (int c = 0; c < ncon; c++) {
      const unsigned e = s.con[c];
      const int pair = e & 0xFFFFu, dim = PDIM(pair);
      const int nr = max(0, min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0));
      const int rc = r0;
      r0 += dim >= 3 ? (dim == 4 ? 6 : 4) : 1;
      unsigned zone = 0u;
      if (nr > 0) {
        const int w = rc >> 5;
        unsigned long long zz = s.zone[w];
        if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
        zone = (unsigned)(zz >> (rc & 31)) & ((1u << nr) - 1u);
      }
      if (b0 == 0) {
        if (lane < 6) s.ns_fns[c][lane] = lane < nr ? __ldcs(rec + OFF_NSDF + rc + lane) : 0.f;  // (f_ns - f*)
        if (lane < 3) { s.ns_col[c][lane] = -1; s.ns_kap[c][lane] = 0.f; }
        if (lane < 6) s.ns_phi[c][lane] = 0.f;
      }
      if (!zone || dim < 3) continue;
      const unsigned st = __float_as_uint(__ldcs(rec + OFF_NSST + c));
      const int np = min(dim - 1, nr / 2);
      unsigned fm = 0u;  // the free pairs
      for (int t = 0; t < np; t++)
        if (((st >> (2 * t)) & 3u) == 0u) fm |= 1u << t;
      if (!fm) continue;
      const int n = __popc(fm);
      if (nS + n > b0 && nS < b0 + 32) {  // a direction of this batch
        const float* cw = rec + OFF_NSCON + NS_CON_WORDS * c;
        float p[3], fr[9];
        for (int t = 0; t < 3; t++) p[t] = __ldcs(cw + t);
        for (int t = 0; t < 9; t++) fr[t] = __ldcs(cw + 3 + t);
        const float mu = PFOOT(pair) ? s.fric : PMU(pair);
#if HAS_CONDIM4
        const float mus = dim == 4 ? PMUS(pair) : 0.f;
#else
        const float mus = 0.f;
#endif
        for (int i = lane; i < NV; i += 32) {
          float col[3], ang[3];
          ns_dof_col(s, pair, p, i, col, ang);
          int k = nS;
          for (int t = 0; t < 3; t++)
            if ((fm >> t) & 1u) {
              if (k >= b0 && k < b0 + 32)
                s.ns_B[k - b0][i] = t == 2 ? 2.f * mus * dot3(fr, ang) : 2.f * mu * dot3(fr + 3 * (1 + t), col);
              k++;
            }
        }
        if (lane == 0)
          for (int t = 0, k = nS; t < 3; t++)
            if ((fm >> t) & 1u) { if (k >= b0 && k < b0 + 32) s.ns_dk[k - b0] = c | t << 8; k++; }
      }
      nS += n;
    }
    const int nb = min(32, nS - b0);
    if (nb <= 0) break;
    __syncwarp();
    if (lane < nb) {  // this lane's direction: Z = L^-1 g, |z|^2, CGS2 against the columns so far
      float* z = s.ns_B[lane];
      for (int i = 0; i < NV; i++) {
        float x = z[i];
        for (int j = 0; j < i; j++) x -= s.L[TRI(i, j)] * z[j];
        z[i] = x / s.L[TRI(i, i)];
      }
      float n0 = 0.f;
      for (int i = 0; i < NV; i++) n0 += z[i] * z[i];
      s.ns_n0[lane] = n0;
      for (int j = 0; j < rank; j++) s.ns_Hb[lane][j] = 0.f;
      for (int pass = 0; pass < 2; pass++)
        for (int j = 0; j < rank; j++) {
          const float* q = s.ns_Q[j];
          float h = 0.f;
          for (int i = 0; i < NV; i++) h += q[i] * z[i];
          for (int i = 0; i < NV; i++) z[i] -= h * q[i];
          s.ns_Hb[lane][j] += h;
        }
    }
    __syncwarp();
    for (int k = 0; k < nb; k++) {  // within the batch: right-looking MGS
      const float* z = s.ns_B[k];
      float n1 = 0.f;
      for (int i = lane; i < NV; i += 32) n1 += z[i] * z[i];
      n1 = sqrtf(warp_sum(n1));
      if (!(rank < NS_QC && n1 > 1e-3f * sqrtf(s.ns_n0[k]))) {  // (uniform: warp_sum) a dependent direction, or the
        if (lane == 0) s.flags |= (int)ADJ_NOSLIP_DEPENDENT;  // Q cap: lam2 is not unique there and the gradient is
        continue;  // not the noslip map's (noslip.ADJ_NOSLIP_DEPENDENT; jax_ffi DIAG noslip_dependent_worlds)
      }
      for (int i = lane; i < NV; i += 32) s.ns_Q[rank][i] = z[i] / n1;
      for (int j = lane; j < rank; j += 32) s.ns_R[TRI(rank, j)] = s.ns_Hb[k][j];
      if (lane == 0) {
        s.ns_R[TRI(rank, rank)] = n1;
        s.ns_col[s.ns_dk[k] & 255][s.ns_dk[k] >> 8] = rank;
      }
      __syncwarp();
      const int k2 = k + 1 + lane;
      if (k2 < nb) {  // the later directions of the batch against q
        float* z2 = s.ns_B[k2];
        const float* q = s.ns_Q[rank];
        float h = 0.f;
        for (int i = 0; i < NV; i++) h += q[i] * z2[i];
        for (int i = 0; i < NV; i++) z2[i] -= h * q[i];
        s.ns_Hb[k2][rank] = h;
      }
      rank++;
      __syncwarp();
    }
    if (nb < 32) break;
  }
  // lam2 (on the independent columns) = R^-1 Q' u; w = u - Q Q' u; lam1 = L^-T w
  for (int q = 0; q < 2; q++) {
    const int j = lane + 32 * q;
    if (j < rank) { const float* qj = s.ns_Q[j]; float acc = 0.f; for (int i = 0; i < NV; i++) acc += qj[i] * s.ns_u[i]; s.ns_h[j] = acc; }
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    float acc = s.ns_u[i];
    for (int j = 0; j < rank; j++) acc -= s.ns_h[j] * s.ns_Q[j][i];
    s.ns_l1[i] = acc;
  }
  if (lane == 0)
    for (int j = rank - 1; j >= 0; j--) {
      float x = s.ns_h[j];
      for (int k = j + 1; k < rank; k++) x -= s.ns_R[TRI(k, j)] * s.ns_w[k];
      s.ns_w[j] = x / s.ns_R[TRI(j, j)];
    }
  __syncwarp();
  ns_bwd_solve(s.L, s.ns_l1, lane);
  // kappa, phi, and g = M lam1 - sum_zone D_e J_e' psi_e
  for (int c = 0; c < ncon; c++) {
    const unsigned e = s.con[c];
    const int pair = e & 0xFFFFu, dim = PDIM(pair);
    if (lane < 3 && s.ns_col[c][lane] >= 0) {
      const float mu = PFOOT(pair) ? s.fric : PMU(pair);
#if HAS_CONDIM4
      const float mt = lane == 2 ? PMUS(pair) : mu;
#else
      const float mt = mu;
#endif
      s.ns_kap[c][lane] = 2.f * mt * s.ns_w[s.ns_col[c][lane]];
    }
  }
  for (int i = lane; i < NV; i += 32) s.ns_g[i] = 0.f;
  __syncwarp();
  int r0 = nlim;
  for (int c = 0; c < ncon; c++) {
    const unsigned e = s.con[c];
    const int pair = e & 0xFFFFu, dim = PDIM(pair);
    const int nr = max(0, min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0));
    const int rc = r0;
    r0 += dim >= 3 ? (dim == 4 ? 6 : 4) : 1;
    unsigned zone = 0u;
    if (nr > 0) {
      const int w = rc >> 5;
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
      zone = (unsigned)(zz >> (rc & 31)) & ((1u << nr) - 1u);
    }
    if (!zone && !NS_ALL_ROWS) continue;  // (cone_mu: every contact's rows have a slope weight)
    const unsigned st = dim >= 3 ? __float_as_uint(__ldcs(rec + OFF_NSST + c)) : 0u;
    const float* cw = rec + OFF_NSCON + NS_CON_WORDS * c;
    float p[3], fr[9];
    for (int t = 0; t < 3; t++) p[t] = __ldcs(cw + t);
    for (int t = 0; t < 9; t++) fr[t] = __ldcs(cw + 3 + t);
    const float D = __ldcs(cw + 12), mu = PFOOT(pair) ? s.fric : PMU(pair);
#if HAS_CONDIM4
    const float mus = dim == 4 ? PMUS(pair) : 0.f;
#else
    const float mus = 0.f;
#endif
    float l[4] = {0.f, 0.f, 0.f, 0.f};  // n, t1, t2, r rows times lam1
    constexpr int NDL_NS = (NV + 31) / 32;
    float dc[NDL_NS][4];  // cached frame projections of ns_dof_col across the two loops
    for (int h = 0; h < NDL_NS; h++) {
      const int i = lane + 32 * h;
      if (i >= NV) continue;
      float col[3], ang[3];
      ns_dof_col(s, pair, p, i, col, ang);
      dc[h][0] = dot3(fr, col); dc[h][1] = dot3(fr + 3, col); dc[h][2] = dot3(fr + 6, col); dc[h][3] = dot3(fr, ang);
      const float li = s.ns_l1[i];
      for (int q = 0; q < 4; q++) l[q] += dc[h][q] * li;
    }
    for (int q = 0; q < 4; q++) l[q] = warp_sum(l[q]);
    float phi[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, psi[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (dim < 3) phi[0] = l[0];
    else
      for (int t = 0; t < nr / 2; t++) {
        const float mt = t == 2 ? mus : mu, lt = t == 2 ? l[3] : l[1 + t];
        const float le0 = l[0] + mt * lt, le1 = l[0] - mt * lt;
        const unsigned sx = (st >> (2 * t)) & 3u;
        const float ph = sx == 0u ? l[0] : sx == 1u ? le0 : le1;
        phi[2 * t] = sx == 3u ? le0 : ph;
        phi[2 * t + 1] = sx == 3u ? le1 : ph;
        psi[2 * t] = phi[2 * t] - le0;
        psi[2 * t + 1] = phi[2 * t + 1] - le1;
      }
    if (lane < 6) s.ns_phi[c][lane] = psi[lane];  // (pass A's offsets: psi = phi - J lam1)
    float cn = 0.f, ct[3] = {0.f, 0.f, 0.f};
    for (int q = 0; q < nr; q++) {
      const float wq = NS_ROW_W(rc + q, (zone >> q) & 1u, (zone >> (q & ~1)) & 3u);  // (a row's slope weight)
      if (wq == 0.f) continue;
      cn += wq * psi[q];
      const int t = q >> 1;
      if (dim >= 3) ct[t] += wq * ((q & 1) ? -1.f : 1.f) * (t == 2 ? mus : mu) * psi[q];
    }
    if (cn != 0.f || ct[0] != 0.f || ct[1] != 0.f || ct[2] != 0.f)
      for (int h = 0; h < NDL_NS; h++) {
        const int i = lane + 32 * h;
        if (i < NV) s.ns_g[i] += D * (cn * dc[h][0] + ct[0] * dc[h][1] + ct[1] * dc[h][2] + ct[2] * dc[h][3]);
      }
    __syncwarp();
  }
  // w = M lam1 - g (M = L L'), lam_tot = H^-1 w, lamN = lam_tot - lam1
  for (int i = lane; i < NV; i += 32) {
    float acc = 0.f;
    for (int k = i; k < NV; k++) acc += s.L[TRI(k, i)] * s.ns_l1[k];
    s.ns_u[i] = acc;
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    float acc = 0.f;
    for (int k = 0; k <= i; k++) acc += s.L[TRI(i, k)] * s.ns_u[k];
    s.ns_w[i] = acc - s.ns_g[i];
  }
  __syncwarp();
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);
  __syncwarp();
  NS_TOT_SOLVE(s.L, s.ns_w, lane);  // (lam_tot = H^-1 w; the surrogate's cone_mu: H_mu, surrogate_hooks)
  for (int i = lane; i < NV; i += 32) s.ns_lN[i] = s.ns_w[i];  // lam_tot = lamN + lam1
  __syncwarp();
}
// @section psi

// pass A: contact_psi_vjp with the offset psi_e of each row added to u_e . V_lam in the force-value terms
__device__ __forceinline__ void contact_psi_phi(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                float mu, int dim, unsigned zone, float d, float D, float dD, float k,
                                                float b, float imp, float dimp, const float* phi, float* Wv, float* Wa,
                                                float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                , const float* Ov, const float* Oa, const float* Ol, float mus,
                                                float* AWv, float* AWa, float* AWl
#endif
                                                ) {
  float vf[3], af[3], lf[3];
#pragma unroll
  for (int j = 0; j < 3; j++) {
    vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl);
  }
  float g = k * imp * d, gd = k * (imp + dimp * d);
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f}, db = 0.f;
#pragma unroll
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    float sm = (e & 1) ? -mu : mu;
    float uv = vf[0], ua = af[0], ul = lf[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; ul += sm * lf[t]; }
    const float uw = ul + phi[e];
    float x = ua + g + b * uv, Dx = D * x, Dl = D * uw;
    cl[0] += Dx; ca[0] += Dl;
    if (dim >= 3) { cl[t] += sm * Dx; ca[t] += sm * Dl; }
    db += uw * (dD * x + D * gd);
  }
#if HAS_CONDIM4
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
#pragma unroll
    for (int e = 4; e < 6; e++) {
      if (!((zone >> e) & 1u)) continue;
      const float sm = (e & 1) ? -mus : mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl, uw = ul + phi[e];
      const float x = ua + g + b * uv, Dx = D * x, Dl = D * uw;
      cl[0] += Dx; ca[0] += Dl;
      awl += sm * Dx; awa += sm * Dl;
      db += uw * (dD * x + D * gd);
    }
  }
#pragma unroll
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
#pragma unroll
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = db;
}

// pass B: Psi = -sum_e f_e (u_e . V_lam) + sum_t kappa_t T_t . (V_a + b V_v) (f: f_ns - f* of the rows, V_lam of
// lam1, V_a of the noslip acceleration); no distance term
__device__ __forceinline__ void contact_psi_ns(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                               float mu, int dim, float b, const float* fns, const float* kap,
                                               float* Wv, float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                               , const float* Ov, const float* Oa, const float* Ol, float mus,
                                               float* AWv, float* AWa, float* AWl
#endif
                                               ) {
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f};
#pragma unroll
  for (int e = 0; e < 4; e++) {
    if (e > 0 && dim < 3) continue;
    const int t = 1 + (e >> 1);
    const float sm = (e & 1) ? -mu : mu, f = fns[e];
    cl[0] -= f;
    if (dim >= 3) cl[t] -= sm * f;
  }
  if (dim >= 3) { ca[1] = kap[0]; ca[2] = kap[1]; }
#if HAS_CONDIM4
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
#pragma unroll
    for (int e = 4; e < 6; e++) {
      const float sm = (e & 1) ? -mus : mus, f = fns[e];
      cl[0] -= f;
      awl -= sm * f;
    }
    awa = kap[2];
  }
#pragma unroll
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
#pragma unroll
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = 0.f;
}
