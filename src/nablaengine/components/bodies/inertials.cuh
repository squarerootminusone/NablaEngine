// @section com_vjp
// body_params: d psi_b / d ipos of a body's COM offset (body frame): body_local_vjp's c bar (the cotangent of
// c = R_b ipos) rotated into the body frame, psi_b = F1.Vl + N1.Wl + F2.Vy + N2.Wy as there
__device__ void inertial_com_vjp(int b, const float* Q, const float* ipos, const float* W, const float* AL,
                                 const float* A, const float* AL2, const float* A2, const float* Wl, const float* Vl,
                                 const float* Wy, const float* Vy, float* dc) {
  float c[3], t[3], u[3], wc[3], wwc[3], F1[3], F2[3], g[3], gw[3], cb[3];
  const float m = ipos[3];
  qrot(Q, ipos, c);
  cross(W, c, wc);
  cross(W, wc, wwc);
  cross(AL, c, t);
  for (int k = 0; k < 3; k++) F1[k] = m * (A[k] + t[k] + wwc[k] + c_gcomp[b] * c_grav[k]);
  cross(AL2, c, t);
  for (int k = 0; k < 3; k++) F2[k] = m * (A2[k] + t[k]);
  cross(Wl, c, t);
  for (int k = 0; k < 3; k++) g[k] = m * (Vl[k] + t[k]);
  cross(g, W, gw);
  cross(F1, Wl, t);
  cross(g, AL, u);
  for (int k = 0; k < 3; k++) cb[k] = t[k] + u[k];
  cross(gw, W, t);
  for (int k = 0; k < 3; k++) cb[k] += t[k];
  cross(Wy, c, t);
  for (int k = 0; k < 3; k++) g[k] = m * (Vy[k] + t[k]);
  cross(F2, Wy, t);
  cross(g, AL2, u);
  for (int k = 0; k < 3; k++) cb[k] += t[k] + u[k];
  qrot_inv(Q, cb, dc);
}

// @section iw_mass

// body_params: invweight0 per world, per_world_mass: the model's inverse weights, and 1 / m of the free-floating
// target bodies (c_iwm_b: body (-1: the torso fields' body), mass word), m their world's mass (the torso fields' or body_inertial's, else the
// model's, as iw0_factor). Whole warp; begins and ends with __syncwarp
__device__ __forceinline__ double iw0_mass(int b, const float* inr, const float* pw) {
  double m = c_iw_mass[b];
#if defined(PW_TMASS)
  if (b == (int)c_misc[1] && PW_TMASS >= 0) m = pw[PW_TMASS >= 0 ? PW_TMASS : 0];
#endif
#if defined(NIB)
  if (IB_SLOT(b) >= 0) m = inr[7 * IB_SLOT(b)];
#endif
  (void)inr;
  (void)pw;
  return m;
}
__device__ __noinline__ void iw0_world(const float* cof, const float* inr, const float* pw, int lane, float* biw,
                                       float* diw, double* sh) {
  (void)cof;
  (void)sh;
  __syncwarp();
  for (int i = lane; i < NB; i += 32) biw[i] = c_binvw[i];
  for (int i = lane; i < NV; i += 32) diw[i] = c_dinvw[i];
  __syncwarp();
  if (lane < IWM_N) {
    const int b = c_iwm_b[2 * lane] >= 0 ? c_iwm_b[2 * lane] : (int)c_misc[1];
    biw[b] = (float)(1.0 / iw0_mass(b, inr, pw));
  }
  __syncwarp();
}
// @section iw

// body_params: invweight0 per world (MuJoCo's mj_setConst at qpos0, double precision). iw0_factor: M at qpos0 with the
// world's inertials (com: the state's com array, the COM offset and the inertial bodies' words; pw: the world's
// parameters; the model's values in double, c_iw_*, where the world does not set them, so that a world at a model's
// values gets that model's invweight0; cof: the COM offset input, inr: the inertial bodies' 7 words each) and its LDL'
// factor; out: the lane's bodies' COMs cp (world) and masses mb, the
// lane's dof rows (M = L' D L: row[.][0] = D, row[.][p] = L to the chain's p-th ancestor). Whole warp
__device__ __forceinline__ void iw0_factor(const float* cof, const float* inr, const float* pw, int lane,
                                           double (*cp)[3], double* mb, double (*row)[IW_MAXDEP]) {
  (void)inr;
  (void)pw;
  double ci[IW_NBH][10];  // the lane's bodies' spatial inertias about the origin (m, m c, I_o)
  for (int h = 0; h < IW_NBH; h++) {
    const int b = lane + 32 * h;
    for (int k = 0; k < 10; k++) ci[h][k] = 0.0;
    for (int k = 0; k < 3; k++) cp[h][k] = 0.0;
    mb[h] = 0.0;
    if (b >= 1 && b < NB) {
      double m = c_iw_mass[b], d0 = c_iw_inert[3 * b], d1 = c_iw_inert[3 * b + 1], d2 = c_iw_inert[3 * b + 2];
      double ip[3] = {c_iw_ipos[3 * b], c_iw_ipos[3 * b + 1], c_iw_ipos[3 * b + 2]};
      if (b == (int)c_misc[1]) {  // init's COM offset; the torso fields
        for (int k = 0; k < 3; k++) ip[k] += (double)cof[k];
#if defined(PW_TMASS)
        if (PW_TMASS >= 0) m = pw[PW_TMASS >= 0 ? PW_TMASS : 0];
        if (PW_TINERT >= 0) {
          d0 = pw[(PW_TINERT >= 0 ? PW_TINERT : 0)]; d1 = pw[(PW_TINERT >= 0 ? PW_TINERT : 0) + 1];
          d2 = pw[(PW_TINERT >= 0 ? PW_TINERT : 0) + 2];
        }
#endif
      }
#if defined(NIB)
      if (IB_SLOT(b) >= 0) {  // body_inertial
        const float* x = inr + 7 * IB_SLOT(b);
        m = x[0]; d0 = x[1]; d1 = x[2]; d2 = x[3];
        for (int k = 0; k < 3; k++) ip[k] += (double)x[4 + k];
      }
#endif
      const double* R = c_iw_xmat + 9 * b;
      const double* Ri = c_iw_ximat + 9 * b;
      double c[3];
      for (int k = 0; k < 3; k++)
        c[k] = c_iw_xpos[3 * b + k] + (R[3 * k] * ip[0] + R[3 * k + 1] * ip[1] + R[3 * k + 2] * ip[2]);
      double I[6];  // R diag(d) R' (xx yy zz xy xz yz)
      const int ia[6] = {0, 1, 2, 0, 0, 1}, ib[6] = {0, 1, 2, 1, 2, 2};
      for (int e = 0; e < 6; e++)
        I[e] = d0 * Ri[3 * ia[e]] * Ri[3 * ib[e]] + d1 * Ri[3 * ia[e] + 1] * Ri[3 * ib[e] + 1]
             + d2 * Ri[3 * ia[e] + 2] * Ri[3 * ib[e] + 2];
      const double cc = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
      ci[h][0] = m;
      mb[h] = m;
      for (int k = 0; k < 3; k++) { ci[h][1 + k] = m * c[k]; cp[h][k] = c[k]; }
      for (int e = 0; e < 6; e++) ci[h][4 + e] = I[e] + m * ((ia[e] == ib[e] ? cc : 0.0) - c[ia[e]] * c[ib[e]]);
    }
  }
  double crb[IW_NBH][10];  // composite: the subtree sums (body order)
  for (int h = 0; h < IW_NBH; h++)
    for (int k = 0; k < 10; k++) crb[h][k] = 0.0;
  for (int c = 1; c < NB; c++) {
    double v[10];
    for (int k = 0; k < 10; k++) v[k] = __shfl_sync(0xffffffffu, ci[c >> 5][k], c & 31);
    for (int h = 0; h < IW_NBH; h++) {
      const int b = lane + 32 * h;
      if (b >= 1 && b < NB && ((c_iw_sub[b] >> c) & 1ull))
        for (int k = 0; k < 10; k++) crb[h][k] += v[k];
    }
  }
  for (int h = 0; h < IW_NH; h++) {
    const int i = lane + 32 * h, bi = i < NV ? c_iw_dbody[i] : 0;
    double cr[10];
    for (int k = 0; k < 10; k++) {
      double v = 0.0;
      for (int hb = 0; hb < IW_NBH; hb++) {
        const double x = __shfl_sync(0xffffffffu, crb[hb][k], bi & 31);
        if ((bi >> 5) == hb) v = x;
      }
      cr[k] = v;
    }
    for (int p = 0; p < IW_MAXDEP; p++) row[h][p] = 0.0;
    if (i < NV) {
      const double* s = c_iw_cdof + 6 * i;  // (w, v) about the origin
      const double m = cr[0], hx = cr[1], hy = cr[2], hz = cr[3];
      // L = I_o w + h x v, P = m v - h x w
      const double L0 = cr[4] * s[0] + cr[7] * s[1] + cr[8] * s[2] + (hy * s[5] - hz * s[4]);
      const double L1 = cr[7] * s[0] + cr[5] * s[1] + cr[9] * s[2] + (hz * s[3] - hx * s[5]);
      const double L2 = cr[8] * s[0] + cr[9] * s[1] + cr[6] * s[2] + (hx * s[4] - hy * s[3]);
      const double P0 = m * s[3] - (hy * s[2] - hz * s[1]);
      const double P1 = m * s[4] - (hz * s[0] - hx * s[2]);
      const double P2 = m * s[5] - (hx * s[1] - hy * s[0]);
      for (int p = 0; p <= c_iw_dd[i]; p++) {
        const double* t = c_iw_cdof + 6 * c_iw_chain[i * IW_MAXDEP + p];
        row[h][p] = t[0] * L0 + t[1] * L1 + t[2] * L2 + t[3] * P0 + t[4] * P1 + t[5] * P2;
      }
#if defined(PW_ARM) && PW_ARM >= 0
      row[h][0] += (double)pw[PW_ARM + i];
#else
      row[h][0] += c_iw_arm[i];
#endif
    }
  }
  for (int k = NV - 1; k >= 0; k--) {  // MuJoCo's sparse LDL' (mj_factorI): rows from the leaves
    double rk[IW_MAXDEP];
    for (int p = 0; p < IW_MAXDEP; p++) rk[p] = __shfl_sync(0xffffffffu, row[k >> 5][p], k & 31);
    const int ddk = c_iw_dd[k];
    for (int h = 0; h < IW_NH; h++) {
      const int i = lane + 32 * h;
      if (i >= NV || i == k) continue;
      const int p = ddk - c_iw_dd[i];
      if (p < 1 || c_iw_chain[k * IW_MAXDEP + p] != i) continue;
      const double t = rk[p] / rk[0];
      for (int q = 0; q <= c_iw_dd[i]; q++) row[h][q] -= t * rk[p + q];
    }
    if (lane == (k & 31))
      for (int p = 1; p <= ddk; p++) row[k >> 5][p] = rk[p] / rk[0];
  }
}

// the lane's task t (bodies 1 .. NB - 1: the COM Jacobian's 3 translational rows; then the dof tasks: unit rows):
// its rows y over the chain of dof st; ob: its body (-1), od / no: its dofs; returns the row count (0: no task).
// Whole warp (the body's COM from its lane)
__device__ __forceinline__ int iw0_task(int t, const double (*cp)[3], double (*y)[IW_MAXDEP], int* st, int* ob, int* od,
                                        int* no) {
  const int nt = NB - 1 + IW_NTD;
  int nr = 0;
  *st = 0; *ob = -1; *od = -1; *no = 0;
  for (int r = 0; r < 3; r++)
    for (int p = 0; p < IW_MAXDEP; p++) y[r][p] = 0.0;
  const int bt = t + 1 < NB ? t + 1 : 0;  // (the COM of a body task's body from its lane)
  double c[3];
  for (int k = 0; k < 3; k++) {
    double v = 0.0;
    for (int hb = 0; hb < IW_NBH; hb++) {
      const double x = __shfl_sync(0xffffffffu, cp[hb][k], bt & 31);
      if ((bt >> 5) == hb) v = x;
    }
    c[k] = v;
  }
  if (t < NB - 1) {
    *ob = t + 1; *st = c_iw_blast[*ob]; nr = 3;
    for (int p = 0; p <= c_iw_dd[*st]; p++) {  // rows: v + w x c of the chain's dofs
      const double* s = c_iw_cdof + 6 * c_iw_chain[*st * IW_MAXDEP + p];
      y[0][p] = s[3] + (s[1] * c[2] - s[2] * c[1]);
      y[1][p] = s[4] + (s[2] * c[0] - s[0] * c[2]);
      y[2][p] = s[5] + (s[0] * c[1] - s[1] * c[0]);
    }
  } else if (t < nt) {
    const int* q = c_iw_task + 5 * (t - (NB - 1));
    *st = q[0]; nr = q[2]; *od = q[3]; *no = q[4];
    for (int r = 0; r < nr; r++) y[r][c_iw_dd[*st] - c_iw_dd[q[1] + r]] = 1.0;
  }
  return nr;
}

// y = L^-T y (L' y = J') over the chain of st in place, the rows broadcast from their lanes (whole warp); dg: D at the
// chain's positions; returns sum y' D^-1 y (the rows' diag(J M^-1 J') summed)
__device__ __forceinline__ double iw0_lt(const double (*row)[IW_MAXDEP], int st, int nr, double (*y)[IW_MAXDEP],
                                         double* dg) {
  double acc = 0.0;
  for (int k = NV - 1; k >= 0; k--) {
    double rk[IW_MAXDEP];
    for (int p = 0; p < IW_MAXDEP; p++) rk[p] = __shfl_sync(0xffffffffu, row[k >> 5][p], k & 31);
    if (!nr) continue;
    const int p = c_iw_dd[st] - c_iw_dd[k];
    if (p < 0 || c_iw_chain[st * IW_MAXDEP + p] != k) continue;
    dg[p] = rk[0];
    for (int r = 0; r < nr; r++) {
      const double yp = y[r][p];
      acc += yp * yp / rk[0];
      for (int q = 1; q <= c_iw_dd[k]; q++) y[r][p + q] -= rk[q] * yp;
    }
  }
  return acc;
}

// iw0_lt with the rows in shared memory (sh: NV x IW_MAXDEP), each lane on its own task's chain alone: the same
// operations in the same order (the chain's dofs from st up are iw0_lt's k from NV - 1 down that act), so the same bits
__device__ __forceinline__ double iw0_lt_sh(const double* sh, int st, int nr, double (*y)[IW_MAXDEP], double* dg) {
  double acc = 0.0;
  if (!nr) return acc;
  for (int p = 0; p <= c_iw_dd[st]; p++) {
    const int k = c_iw_chain[st * IW_MAXDEP + p];
    const double* rk = sh + k * IW_MAXDEP;
    dg[p] = rk[0];
    for (int r = 0; r < nr; r++) {
      const double yp = y[r][p];
      acc += yp * yp / rk[0];
      for (int q = 1; q <= c_iw_dd[k]; q++) y[r][p + q] -= rk[q] * yp;
    }
  }
  return acc;
}

// the world's body_invweight0[:, 0] and dof_invweight0 into biw / diw (shared or global); sh: null, or the warp's
// NV x IW_MAXDEP doubles of shared memory for the rows (k_iw: no shuffles in the solves). Whole warp; begins and ends
// with __syncwarp
__device__ __noinline__ void iw0_world(const float* cof, const float* inr, const float* pw, int lane, float* biw,
                                       float* diw, double* sh) {
  __syncwarp();
  double cp[IW_NBH][3], mb[IW_NBH], row[IW_NH][IW_MAXDEP];
  iw0_factor(cof, inr, pw, lane, cp, mb, row);
  if (sh) {
    for (int h = 0; h < IW_NH; h++)
      if (lane + 32 * h < NV)
        for (int p = 0; p < IW_MAXDEP; p++) sh[(lane + 32 * h) * IW_MAXDEP + p] = row[h][p];
    __syncwarp();
  }
  const int nt = NB - 1 + IW_NTD;
  for (int t0 = 0; t0 < nt; t0 += 32) {
    int st, ob, od, no;
    double y[3][IW_MAXDEP], dg[IW_MAXDEP];
    const int nr = iw0_task(t0 + lane, cp, y, &st, &ob, &od, &no);
    const double acc = sh ? iw0_lt_sh(sh, st, nr, y, dg) : iw0_lt(row, st, nr, y, dg);
    if (ob >= 0) biw[ob] = (float)(acc / 3.0);
    for (int o = 0; o < no; o++) diw[od + o] = (float)(acc / (double)nr);
  }
  if (lane == 0) biw[0] = c_binvw[0];
  __syncwarp();
}
// @section iw_grad

// body_params: the cotangents of the per-world invweight0 on the parameters (the derivative of mj_setConst's values).
// dL / d iw (Adj.giw per body: the contacts' rows, R = iw (1 - imp) / imp; Adj.gdiw per dof: the limit rows) is summed
// over the substeps; here, with L_iw = sum_b G_b tr(Jp_b M^-1 Jp_b') / 3 + sum_t H_t sum_r e_r' M^-1 e_r at qpos0:
// dL = sum_tasks w [2 tr(dJ X') - tr(X' dM X)], X = M^-1 J' (the task's rows), with dM: mass m_k: Jp_k' Jp_k (COM
// Jacobian), principal moment j: Jr_k' u_j u_j' Jr_k, COM offset (world e_l): m_k (dJp' Jp + Jp' dJp), dJp = -[e_l]x Jr
// (the columns w_i x e_l), armature i: e_i e_i'; and the own term 2 w tr(dJp_b X') of a body task's COM. Added to
// Adj.gpw (the targets c_iw_tg: body (-1: the torso fields' body), mass, moments, COM offset words; PW_ARM)
__device__ __forceinline__ double iw_wsum(double v) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __noinline__ void iw0_grad(Adj& s, int lane) {
  __syncwarp();
  double cp[IW_NBH][3], mb[IW_NBH], row[IW_NH][IW_MAXDEP];
  iw0_factor(s.com, s.com + 7, s.pw, lane, cp, mb, row);
  for (int h = 0; h < IW_NH; h++)  // the rows into shared memory: the solves need no shuffles
    if (lane + 32 * h < NV)
      for (int p = 0; p < IW_MAXDEP; p++) s.iwsh[(lane + 32 * h) * IW_MAXDEP + p] = row[h][p];
  __syncwarp();
  double tc[IW_NTG][3], tm[IW_NTG], gt[IW_NTG][7];  // the targets' COMs (world), masses; their cotangents
  for (int j = 0; j < IW_NTG; j++) {
    const int kb = c_iw_tg[4 * j] >= 0 ? c_iw_tg[4 * j] : (int)c_misc[1];
    for (int k = 0; k < 3; k++) {
      double v = 0.0;
      for (int hb = 0; hb < IW_NBH; hb++) {
        const double x = __shfl_sync(0xffffffffu, cp[hb][k], kb & 31);
        if ((kb >> 5) == hb) v = x;
      }
      tc[j][k] = v;
    }
    double v = 0.0;
    for (int hb = 0; hb < IW_NBH; hb++) {
      const double x = __shfl_sync(0xffffffffu, mb[hb], kb & 31);
      if ((kb >> 5) == hb) v = x;
    }
    tm[j] = v;
    for (int k = 0; k < 7; k++) gt[j][k] = 0.0;
  }
  double ga[NV];
  for (int i = 0; i < NV; i++) ga[i] = 0.0;
  const int nt = NB - 1 + IW_NTD;
  for (int t0 = 0; t0 < nt; t0 += 32) {
    int st, ob, od, no;
    double y[3][IW_MAXDEP], dg[IW_MAXDEP], X[3][NV];
    const int nr = iw0_task(t0 + lane, cp, y, &st, &ob, &od, &no);
    iw0_lt_sh(s.iwsh, st, nr, y, dg);
    for (int r = 0; r < 3; r++)
      for (int i = 0; i < NV; i++) X[r][i] = 0.0;
    if (nr)
      for (int p = 0; p <= c_iw_dd[st]; p++)
        for (int r = 0; r < nr; r++) X[r][c_iw_chain[st * IW_MAXDEP + p]] = y[r][p] / dg[p];
    for (int k = 0; k < NV; k++) {  // X = L^-1 (D^-1 y): L x = z from the roots
      const double* rk = s.iwsh + k * IW_MAXDEP;
      for (int r = 0; r < nr; r++) {
        double x = X[r][k];
        for (int q = 1; q <= c_iw_dd[k]; q++) x -= rk[q] * X[r][c_iw_chain[k * IW_MAXDEP + q]];
        X[r][k] = x;
      }
    }
    double w = 0.0;  // the task's weight: dL / d (its sum)
    if (ob >= 0) w = (double)s.giw[ob] / 3.0;
    for (int o = 0; o < no; o++) w += (double)s.gdiw[od + o] / (double)nr;
    if (w == 0.0) continue;
    for (int j = 0; j < IW_NTG; j++) {
      const int kb = c_iw_tg[4 * j] >= 0 ? c_iw_tg[4 * j] : (int)c_misc[1];
      const int sk = c_iw_blast[kb];
      double P[3][3], Q[3][3];  // Jp_k X', Jr_k X' (row a, task row r)
      for (int a = 0; a < 3; a++)
        for (int r = 0; r < 3; r++) P[a][r] = Q[a][r] = 0.0;
      for (int p = 0; p <= c_iw_dd[sk]; p++) {
        const int i = c_iw_chain[sk * IW_MAXDEP + p];
        const double* sv = c_iw_cdof + 6 * i;
        const double jp[3] = {sv[3] + (sv[1] * tc[j][2] - sv[2] * tc[j][1]), sv[4] + (sv[2] * tc[j][0] - sv[0] * tc[j][2]),
                              sv[5] + (sv[0] * tc[j][1] - sv[1] * tc[j][0])};
        for (int r = 0; r < nr; r++)
          for (int a = 0; a < 3; a++) { P[a][r] += jp[a] * X[r][i]; Q[a][r] += sv[a] * X[r][i]; }
      }
      const double* Ri = c_iw_ximat + 9 * kb;
      for (int r = 0; r < nr; r++) {
        gt[j][0] -= w * (P[0][r] * P[0][r] + P[1][r] * P[1][r] + P[2][r] * P[2][r]);
        for (int a = 0; a < 3; a++) {
          const double u = Ri[a] * Q[0][r] + Ri[3 + a] * Q[1][r] + Ri[6 + a] * Q[2][r];  // (principal axis a: column a)
          gt[j][1 + a] -= w * u * u;
        }
        // -2 m_k w P_r x Q_r (M's COM dependence), and a body task of the target body: 2 w e_r x Q_r
        gt[j][4] -= 2.0 * tm[j] * w * (P[1][r] * Q[2][r] - P[2][r] * Q[1][r]);
        gt[j][5] -= 2.0 * tm[j] * w * (P[2][r] * Q[0][r] - P[0][r] * Q[2][r]);
        gt[j][6] -= 2.0 * tm[j] * w * (P[0][r] * Q[1][r] - P[1][r] * Q[0][r]);
        if (ob == kb) {
          const double e[3] = {r == 0 ? 1.0 : 0.0, r == 1 ? 1.0 : 0.0, r == 2 ? 1.0 : 0.0};
          gt[j][4] += 2.0 * w * (e[1] * Q[2][r] - e[2] * Q[1][r]);
          gt[j][5] += 2.0 * w * (e[2] * Q[0][r] - e[0] * Q[2][r]);
          gt[j][6] += 2.0 * w * (e[0] * Q[1][r] - e[1] * Q[0][r]);
        }
      }
    }
    for (int i = 0; i < NV; i++)
      for (int r = 0; r < nr; r++) ga[i] -= w * X[r][i] * X[r][i];
  }
  for (int j = 0; j < IW_NTG; j++) {
    const int kb = c_iw_tg[4 * j] >= 0 ? c_iw_tg[4 * j] : (int)c_misc[1];
    double g[7];
    for (int k = 0; k < 7; k++) g[k] = iw_wsum(gt[j][k]);
    if (lane == 0) {
      const int om = c_iw_tg[4 * j + 1], oi = c_iw_tg[4 * j + 2], oc = c_iw_tg[4 * j + 3];
      if (om >= 0) s.gpw[om] += (float)g[0];
      if (oi >= 0) for (int a = 0; a < 3; a++) s.gpw[oi + a] += (float)g[1 + a];
      if (oc >= 0) {  // world -> the body frame (xmat at qpos0)
        const double* R = c_iw_xmat + 9 * kb;
        for (int a = 0; a < 3; a++) s.gpw[oc + a] += (float)(R[a] * g[4] + R[3 + a] * g[5] + R[6 + a] * g[6]);
      }
    }
  }
#if defined(PW_ARM) && PW_ARM >= 0
  for (int i = 0; i < NV; i++) {
    const double g = iw_wsum(ga[i]);
    if (lane == 0) s.gpw[PW_ARM + i] += (float)g;
  }
#endif
  __syncwarp();
}
// @section iw_contact

// body_params: sum_e (u_e . V_lam) x_e over the contact's rows in its zone, times D (contact_param_vjp's rows)
__device__ float contact_iw_vjp(const float* Vv, const float* Va, const float* Vl, const float* fr, float mu, int dim,
                                unsigned zone, float d, float D, float k, float b, float imp, const float* Ov,
                                const float* Oa, const float* Ol, float mus ROLL_PARAM) {
  if (!(D < 1e15f)) return 0.f;
  float vf[3], af[3], lf[3], acc = 0.f;
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    const float se = dim >= 3 ? ((e & 1) ? -1.f : 1.f) : 0.f, sm = se * mu;
    const float uv = vf[0] + sm * vf[t], ua = af[0] + sm * af[t], ul = lf[0] + sm * lf[t];
    acc += ul * (ua + k * imp * d + b * uv);
  }
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
    for (int e = 4; e < 6; e++) {
      if (!((zone >> e) & 1u)) continue;
      const float sm = ((e & 1) ? -1.f : 1.f) * mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl;
      acc += ul * (ua + k * imp * d + b * uv);
    }
  }
#if HAS_CONDIM6
  for (int e = 6; e < 10; e++) {  // the rolling rows
    if (!((zone >> e) & 1u)) continue;
    float uu[3];
    roll_row(e, mur, fr, Vv, Va, Vl, Ov, Oa, Ol, uu);
    acc += uu[2] * (uu[1] + k * imp * d + b * uu[0]);
  }
#endif
  return D * acc;
}
// @section iw_contact_ell

// body_params (elliptic cone): Psi_c over the elliptic contact's frame rows (condim 1 / 3 / 4; zone bit 0 = bottom,
// bit 1 = cone; D < 1e15 guards the R >= 1e-15 floor where dD/dw = 0). Since Psi_c is linear in D = 1 / R and
// R = w (1 - imp) / imp, dL / dw = -dPsi_c / dw = +Psi_c / w.
__device__ float contact_iw_vjp(const float* Vv, const float* Va, const float* Vl, const float* fr, float mu, int dim,
                                unsigned zone, float d, float D, float k, float b, float imp, const float* Ov,
                                const float* Oa, const float* Ol, float mus ROLL_PARAM) {
  if (!(D < 1e15f) || !zone) return 0.f;
#if HAS_CONDIM6
  float x[6], l[6], f[6], S = 0.f, TT = 0.f;  // S = sum_j f_j^2 x_j l_j, T = |f x| over the friction rows
  ell6_rows(Vv, Va, Vl, fr, mu, dim, d, k, b, imp, Ov, Oa, Ol, mus, mur, x, l, f);
  for (int j = 1; j < 6; j++) { S += f[j] * f[j] * x[j] * l[j]; TT += f[j] * f[j] * x[j] * x[j]; }
  if (dim < 3 || (zone & 1u)) return (zone & 1u) ? D * (x[0] * l[0] + (dim < 3 ? 0.f : S / (ELL_ISQ * ELL_ISQ * mu * mu))) : 0.f;
  const float em = mu * ELL_ISQ, T = sqrtf(TT);
  return (zone & 2u) && T > 0.f ? D / (1.f + em * em) * (x[0] - T) * (l[0] - S / T) : 0.f;
#else
  float vf[4], af[4], lf[4];
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  const bool tor = dim == 4;
  vf[3] = tor ? dot3(fr, Ov) : 0.f; af[3] = tor ? dot3(fr, Oa) : 0.f; lf[3] = tor ? dot3(fr, Ol) : 0.f;
  const float x0 = af[0] + k * imp * d + b * vf[0], x1 = af[1] + b * vf[1], x2 = af[2] + b * vf[2],
              x3 = tor ? (af[3] + b * vf[3]) : 0.f;
  if (dim < 3) return (zone & 1u) ? D * x0 * lf[0] : 0.f;
  if (zone & 1u) {
    const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D / s2;
    float psi = D * x0 * lf[0] + Dt * (x1 * lf[1] + x2 * lf[2]);
    if (tor) {
      const float sr = RMUL(s2, RMUL(mu, mu) / RMUL(mus, mus));
      psi += (D / sr) * x3 * lf[3];
    }
    return psi;
  }
  if (zone & 2u) {
    const float em = mu * ELL_ISQ, em2 = em * em, dm = D / (em2 * (1.f + em2));
    const float N = x0 * em, u1 = x1 * mu, u2 = x2 * mu, u3 = tor ? x3 * mus : 0.f;
    const float T = sqrtf(u1 * u1 + u2 * u2 + u3 * u3);
    if (T > 0.f && dm != 0.f) {
      const float sv = dm * (N - em * T) * em;
      return sv * (lf[0] - (mu * (u1 * lf[1] + u2 * lf[2]) + (tor ? mus * u3 * lf[3] : 0.f)) / T);
    }
  }
  return 0.f;
#endif
}
// @section iwh
#define IWC_CAP 16384  // (body_params DK_IW_HOIST) worlds the inverse-weight cache keeps
#define IWC_W (1 + COM_STRIDE + NB + NV)  // a cache entry: marker, the com row it was computed from, the values
#define IWC_MARK 0x1A2B3C4Du
__device__ float g_iwc[(size_t)IWC_CAP * IWC_W];
__global__ void __launch_bounds__(128) k_iw(int nw, const float* com, Hand* work, float* tape, int nsub) {  // (body_params)
  const int lane = threadIdx.x & 31, w = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (w >= nw) return;  // (a whole warp)
  __shared__ double sh[4][NV * IW_MAXDEP];  // the warps' factor rows
  const float* row = com + (size_t)w * COM_STRIDE;
  float* ce = w < IWC_CAP ? g_iwc + (size_t)w * IWC_W : nullptr;
  bool same = ce != nullptr && __float_as_uint(ce[0]) == IWC_MARK;
  if (ce)
    for (int i = lane; i < COM_STRIDE; i += 32) same = same && __float_as_uint(ce[1 + i]) == __float_as_uint(row[i]);
  const bool hit = __all_sync(0xffffffffu, same);
  if (hit) {  // (DK_IW_HOIST) this row's values, computed by an earlier call
    for (int i = lane; i < NB; i += 32) work[w].iwb[i] = ce[1 + COM_STRIDE + i];
    for (int i = lane; i < NV; i += 32) work[w].iwd[i] = ce[1 + COM_STRIDE + NB + i];
    __syncwarp();
  } else {
    iw0_world(row, row + IW_INR, row + PW_OFF, lane, work[w].iwb, work[w].iwd, sh[threadIdx.x >> 5]);
    if (ce) {
      if (lane == 0) ce[0] = 0.f;
      __threadfence();
      __syncwarp();
      for (int i = lane; i < COM_STRIDE; i += 32) ce[1 + i] = row[i];
      for (int i = lane; i < NB; i += 32) ce[1 + COM_STRIDE + i] = work[w].iwb[i];
      for (int i = lane; i < NV; i += 32) ce[1 + COM_STRIDE + NB + i] = work[w].iwd[i];
      __threadfence();
      __syncwarp();
      if (lane == 0) ce[0] = __uint_as_float(IWC_MARK);
    }
  }
  if (tape) {  // (DK_IW_HOIST) into the first record, for k_adjoint
    float* r0 = tape + (size_t)w * nsub * REC_WORDS + OFF_IW;
    for (int i = lane; i < NB; i += 32) r0[i] = work[w].iwb[i];
    for (int i = lane; i < NV; i += 32) r0[NB + i] = work[w].iwd[i];
  }
}
// @section sole

// body_params: a geom's pose with the world's sole thickness th: a sole geom (SOLE_SLOT) at geom_pos + th n (body frame)
__device__ __forceinline__ void geom_pose_sole(int g, const float* Qb, const float* Xb, float* gx, float* gq, float th) {
  const int k = SOLE_SLOT(g);
  if (k < 0) { geom_pose(g, Qb, Xb, gx, gq); return; }
  float p[3], t[3];
  for (int i = 0; i < 3; i++) p[i] = RFMA(th, c_sole_n[3 * k + i], c_gpos[3 * g + i]);
  qrot_rn(Qb, p, t);
  for (int i = 0; i < 3; i++) gx[i] = RADD(Xb[i], t[i]);
  qmul_rn(Qb, c_gquat + 4 * g, gq);
}
// @section sole_vjp

// body_params: a contact's geom-position cotangent xbar on geom g of body b into the sole thickness's (this lane's sum)
__device__ __forceinline__ void sole_vjp(Adj& s, int g, int b, const float* xbar) {
  const int k = SOLE_SLOT(g);
  if (k < 0) return;
  float n[3];
  qrot(s.Q[b], c_sole_n + 3 * k, n);
  s.sole_acc[threadIdx.x & 31] += dot3(xbar, n);
}
// @section iw_grad_mass

// body_params: per_world_mass's cotangents: d (1 / m) / d m = -1 / m^2 on each target's mass word (Adj.giw: dL / d iw)
__device__ __noinline__ void iw0_grad(Adj& s, int lane) {
  __syncwarp();
  if (lane == 0)
    for (int j = 0; j < IWM_N; j++) {
      const int b = c_iwm_b[2 * j] >= 0 ? c_iwm_b[2 * j] : (int)c_misc[1];
      const double m = iw0_mass(b, s.com + 7, s.pw);
      s.gpw[c_iwm_b[2 * j + 1]] += (float)(-(double)s.giw[b] / (m * m));
    }
  __syncwarp();
}
// @section iwh_load

// body_params (DK_IW_HOIST): the world's inverse weights from the first record of the call (k_iw's)
__device__ __forceinline__ void iw_load(const float* rec0, int lane, float* biw, float* diw) {
  __syncwarp();
  for (int i = lane; i < NB; i += 32) biw[i] = __ldcs(rec0 + OFF_IW + i);
  for (int i = lane; i < NV; i += 32) diw[i] = __ldcs(rec0 + OFF_IW + NB + i);
  __syncwarp();
}
