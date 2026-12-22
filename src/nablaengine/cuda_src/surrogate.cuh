
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
// the cone relaxation's row coefficients of one contact (one lane per contact): replay (the forward's dist, point,
// frame), impedance and x_e as adj_contact_one; cw = p (0-2), frame (3-11), c_e = (w_e - z_e) D_e of rows 0-5 (12-17;
// 0 for rows past nr)
__device__ __forceinline__ void sur_contact_coef(const Adj& s, int c, int pair, int slot, unsigned zone, int nr, float* cw) {
  (void)c;
  const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2], dim = PDIM(pair);
  float d, p[3], fr[9], nu;
  adj_pair_geom(pair, slot, s.sgx, s.sgq, &d, p, fr, &nu, nullptr, nullptr@MVID@);
  const float mu = PFOOT(pair) ? s.fric : PMU(pair);
  float ri[6];
  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);
  const float k = ri[0], b = ri[1], imp = ri[2], D = ri[4];
  float Vv[3] = {0.f, 0.f, 0.f}, Va[3] = {0.f, 0.f, 0.f}, Ov[3] = {0.f, 0.f, 0.f}, Oa[3] = {0.f, 0.f, 0.f};
  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  unsigned hb = (m1 ^ m2) & ~1u;
#pragma unroll 1
  while (hb) {
    const int bi = __ffs(hb) - 1;
    hb &= hb - 1u;
    const float sg = (m2 >> bi) & 1u ? 1.f : -1.f;
    const int jt = JT_OF(bi), d0 = c_dadr[bi];
    float r[3];
    for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
    if (jt == JFREE)
      for (int t = 0; t < 3; t++) { Vv[t] += sg * s.v[d0 + t]; Va[t] += sg * s.a[d0 + t]; }
    const int nrot = jt == JFREE ? 3 : 1;
    for (int e = 0; e < nrot; e++) {
      const int i = jt == JFREE ? d0 + 3 + e : d0;
      const float vi = sg * s.v[i], ai = sg * s.a[i];
      float z[3], col[3];
      if (jt == JFREE) {
        const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
        qrot(s.Q[bi], ek, z);
      } else {
        qrot(s.Q[bi], c_axis + 3 * bi, z);
      }
      if (jt == JSLIDE) {
        for (int t = 0; t < 3; t++) { Vv[t] += vi * z[t]; Va[t] += ai * z[t]; }
        continue;
      }
      cross(z, r, col);
      for (int t = 0; t < 3; t++) { Vv[t] += vi * col[t]; Va[t] += ai * col[t]; Ov[t] += vi * z[t]; Oa[t] += ai * z[t]; }
    }
  }
  float vf[3], af[3];
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); }
  const float g = k * imp * d;
  for (int t = 0; t < 3; t++) cw[t] = p[t];
  for (int t = 0; t < 9; t++) cw[3 + t] = fr[t];
  for (int e = 0; e < 6; e++) cw[12 + e] = 0.f;
  for (int e = 0; e < 4 && e < nr; e++) {
    if (e > 0 && dim < 3) break;
    const int t = 1 + (e >> 1);
    const float sm = (e & 1) ? -mu : mu;
    float uv = vf[0], ua = af[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; }
    const float x = ua + g + b * uv, zf = ((zone >> e) & 1u) ? 1.f : 0.f;
    cw[12 + e] = (sur_weight(x, s.sur_mu) - zf) * D;
  }
#if HAS_CONDIM4
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), mus = PMUS(pair);
    for (int e = 4; e < 6 && e < nr; e++) {
      const float sm = (e & 1) ? -mus : mus;
      const float x = af[0] + sm * wa + g + b * (vf[0] + sm * wv), zf = ((zone >> e) & 1u) ? 1.f : 0.f;
      cw[12 + e] = (sur_weight(x, s.sur_mu) - zf) * D;
    }
  }
#endif
  (void)nu;
}

// the cone relaxation's Hessian, in s.L (which holds L_H): H = L_H L_H' in place, then per differentiated contact of
// the tape's table (adj_contacts' selection and row offsets) the rank update sum_e c_e J_e' J_e, c_e = (w_e - z_e) D_e:
// one lane per contact for the coefficients, then per contact the rows J_e on the dof lanes (s.sjr: J_e,i = s_i u_e .
// col_i, spin rows s_i (n . col_i + mus_e n . z_i)) and the update on the lanes of the triangle's columns. Before
// chol_solve_compact (H_mu = M + sum_e w_e D_e J_e' J_e is positive definite)
__device__ __noinline__ void adj_sur_hessian(Adj& s, int lane) {
  LANE_BOUND(lane);
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;
  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py), as adj_contacts
    const int b = c_gbody[g];
#if NFIX
    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.sgx[g], s.sgq[g]); continue; }
#endif
    geom_pose(g, s.Q[b], s.X[b], s.sgx[g], s.sgq[g]);
  }
  for (int i = NV - 1; i >= 0; i--) {  // H = L L' in place: row i from rows <= i of L (rows < i still L), cols <= j
    float h[2] = {0.f, 0.f};
    for (int t = 0; t < 2; t++) {
      const int j = lane + 32 * t;
      if (j <= i) {
        float acc = 0.f;
        for (int q = 0; q <= j; q++) acc += s.L[TRI(i, q)] * s.L[TRI(j, q)];
        h[t] = acc;
      }
    }
    __syncwarp();
    for (int t = 0; t < 2; t++) {
      const int j = lane + 32 * t;
      if (j <= i) s.L[TRI(i, j)] = h[t];
    }
    __syncwarp();
  }
  const unsigned below = (1u << lane) - 1u;
  int ntri = 0, nquad = 0;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane, nb = min(32, ncon - c0);
    const bool on = c < ncon;
    const unsigned e = on ? s.con[c] : 0u;
    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);
@ROW0@
    ntri += __popc(b3);
#if HAS_CONDIM4
    const unsigned b4 = __ballot_sync(0xffffffffu, dim == 4);
    const int r0x = r0 + 2 * (nquad + __popc(b4 & below));
    nquad += __popc(b4);
#else
    const int r0x = r0;
#endif
    const bool use = on && DK_ADJ_CONTACTS && (DK_ADJ_STAGE >= 3 || c_gbody[PG1(pair)] == 0 || c_gbody[PG2(pair)] == 0)
                     && !PFROZEN(pair);
    float cw[18];
#pragma unroll
    for (int q = 0; q < 18; q++) cw[q] = 0.f;
    int cb = -1;  // body 1 | body 2 << 8 | dim << 16
    if (use && r0x < NEFC) {
      const int nr = min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0x), w = r0x >> 5;
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
      const unsigned zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);
      sur_contact_coef(s, c, pair, slot, zone, nr, cw);
      cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8 | dim << 16;
    }
#pragma unroll 1
    for (int j = 0; j < nb; j++) {
      const int cj = __shfl_sync(0xffffffffu, cb, j);
      if (UNIFORM(cj < 0)) continue;
      float w[18];
#pragma unroll
      for (int q = 0; q < 18; q++) w[q] = __shfl_sync(0xffffffffu, cw[q], j);
      const int c1 = cj & 255, c2 = (cj >> 8) & 255, dm = cj >> 16;
      const unsigned m1 = c_ancmask[c1], m2 = c_ancmask[c2];
      for (int i = lane; i < NV; i += 32) {  // the rows J_e on dof i
        const int bi = c_dofbody[i];
        float col[3] = {0.f, 0.f, 0.f}, ang[3] = {0.f, 0.f, 0.f}, sg = 0.f;
        if (((m1 ^ m2) >> bi) & 1u) {
          sg = (m2 >> bi) & 1u ? 1.f : -1.f;
          const int jt = JT_OF(bi), k = i - c_dadr[bi];
          if (jt == JFREE && k < 3) col[k] = 1.f;
          else {
            float z[3], r[3];
            if (jt == JFREE) {
              const float ek[3] = {k == 3 ? 1.f : 0.f, k == 4 ? 1.f : 0.f, k == 5 ? 1.f : 0.f};
              qrot(s.Q[bi], ek, z);
            } else {
              qrot(s.Q[bi], c_axis + 3 * bi, z);
            }
            if (jt == JSLIDE) {
              for (int t = 0; t < 3; t++) col[t] = z[t];
            } else {
              for (int t = 0; t < 3; t++) { r[t] = w[t] - s.X[bi][t]; ang[t] = z[t]; }
              cross(z, r, col);
            }
          }
        }
        const float cn = w[3] * col[0] + w[4] * col[1] + w[5] * col[2];
        const float c1t = w[6] * col[0] + w[7] * col[1] + w[8] * col[2];
        const float c2t = w[9] * col[0] + w[10] * col[1] + w[11] * col[2];
        if (dm >= 3) {
          // n, t1, t2 components; the pyramid rows u_e = n +- mu t_k are formed in the update (below)
          s.sjr[0][i] = sg * cn; s.sjr[1][i] = sg * c1t; s.sjr[2][i] = sg * c2t;
        } else {
          s.sjr[0][i] = sg * cn; s.sjr[1][i] = 0.f; s.sjr[2][i] = 0.f;
        }
        s.sjr[3][i] = sg * (w[3] * ang[0] + w[4] * ang[1] + w[5] * ang[2]);  // n . z (spin rows)
      }
      __syncwarp();
      // the contact's friction coefficients (the pair of contact c0 + j: its table entry)
      const unsigned ej = s.con[c0 + j];
      const int pj = ej & 0xFFFFu;
      const float muj = PFOOT(pj) ? s.fric : PMU(pj);
#if HAS_CONDIM4
      const float musj = dm == 4 ? PMUS(pj) : 0.f;
#else
      const float musj = 0.f;
#endif
      for (int a = 0; a < NV; a++) {
        const float na = s.sjr[0][a], t1a = s.sjr[1][a], t2a = s.sjr[2][a], sa = s.sjr[3][a];
        for (int bb = lane; bb <= a; bb += 32) {
          const float nb_ = s.sjr[0][bb], t1b = s.sjr[1][bb], t2b = s.sjr[2][bb], sb = s.sjr[3][bb];
          float acc = 0.f;
          if (dm >= 3) {
            const float u0a = na + muj * t1a, u0b = nb_ + muj * t1b, u1a = na - muj * t1a, u1b = nb_ - muj * t1b;
            const float u2a = na + muj * t2a, u2b = nb_ + muj * t2b, u3a = na - muj * t2a, u3b = nb_ - muj * t2b;
            acc = w[12] * u0a * u0b + w[13] * u1a * u1b + w[14] * u2a * u2b + w[15] * u3a * u3b;
            if (dm == 4) {
              const float u4a = na + musj * sa, u4b = nb_ + musj * sb, u5a = na - musj * sa, u5b = nb_ - musj * sb;
              acc += w[16] * u4a * u4b + w[17] * u5a * u5b;
            }
          } else {
            acc = w[12] * na * nb_;
          }
          s.L[TRI(a, bb)] += acc;
        }
      }
      __syncwarp();
    }
  }
}
#endif
