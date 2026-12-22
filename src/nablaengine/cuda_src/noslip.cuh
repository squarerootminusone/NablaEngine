// @section fwd

// ---------------------------------------------------------------- noslip (forest_engine.noslip)
__device__ __forceinline__ int ns_tree(int b) { return b > 0 ? c_root[b] : -1; }
__device__ __forceinline__ int ns_find(int* par, int x) { while (par[x] != x) x = par[x]; return x; }

// L x = b, then L' x = x (in place; packed lower L, shared vector b)
__device__ __noinline__ void ns_llt_solve(const float* L, float* b, int lane) {
  for (int k = 0; k < NV; k++) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = k + 1 + lane; i < NV; i += 32) b[i] -= L[TRI(i, k)] * bk;
    __syncwarp();
  }
  for (int k = NV - 1; k >= 0; k--) {
    const float bk = b[k] / L[TRI(k, k)];
    __syncwarp();
    if (lane == 0) b[k] = bk;
    for (int i = lane; i < k; i += 32) b[i] -= L[TRI(k, i)] * bk;
    __syncwarp();
  }
}

// direction k's row g (pair t of contact c: g = J_{2t} - J_{2t+1} = 2 mu_t T_t; a frictionloss row: e_dof) dotted with
// the shared vector v
template <class S>
__device__ __forceinline__ float ns_gdot(const S& s, int dir, const float* v) {
  const int r0 = dir & 1023, t = (dir >> 10) & 3, c = dir >> 12;
  if (t == 3) return v[s.efc_a[r0]];
  const float mu = t == 2 ? 0.f : s.con_mu[c];
  float mt = mu;
#if HAS_CONDIM4
  if (t == 2) mt = PMUS(s.con_pair[c]);
#endif
  float acc = 0.f;
  const int nd = s.con_nd[c];
  for (int k = 0; k < nd; k++) acc += s.con_J[c][1 + t][k] * v[s.con_dof[c][k]];
  return 2.f * mt * acc;
}

template <class S>
__device__ void noslip_pass(S& s, int lane, float* rec) {
  if constexpr (!dk_is_ptr<decltype(s.qsm)>::value) {  // the fused forward: no scratch, no pass (flagged)
    if (rec && lane == 0) __stcs(rec + OFF_NSHDR, __uint_as_float(NS_FLAG_SKIPPED));
    return;
  } else {
  // the world's struct Hand from k_post's pointer into it (post_world_on: s.qsm = g.qsm, also for Hand::big)
  Hand& g = *reinterpret_cast<Hand*>(reinterpret_cast<char*>(const_cast<float*>(s.qsm)) - offsetof(Hand, qsm));
  const unsigned FULL = 0xffffffffu, below = (1u << lane) - 1u;
  const int nefc = s.nefc, ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  float* F = g.ns_f;
  // the Newton forces f* (the rows' -s'(jar)), the tape's a*
  for (int r = lane; r < nefc; r += 32) {
    float ds, dd, c;
    row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
    F[r] = -ds;
    g.ns_f0[r] = -ds;
  }
  if (rec) tape_put(rec + OFF_NSQN, s.qacc, NV, OFF_NSHDR - OFF_NSQN, lane);
  __syncwarp();
  // L = chol(M); tmp = qacc of the dual (MuJoCo's AR f + b): M^-1 (qfrc_smooth + J' f*)
  rows_jtf(s, F, s.tmp, lane);
  for (int i = lane; i < NV; i += 32) s.tmp[i] += s.qsm[i];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];
  __syncwarp();
  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);
  if (rec) tape_put(rec + OFF_LM, s.L, NTRI, REC_WORDS - OFF_LM, lane);
  // directions: the frictionloss rows (the first NFLOSS rows), then per contact of condim >= 3 its row pairs
  int nd = NFLOSS;
  for (int k = lane; k < NFLOSS && k < NS_CAP; k += 32) g.ns_dir[k] = k | 3 << 10;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const int np = c < ncon && s.con_dim[c] >= 3 && NS_PAIR(s.con_pair[c]) ? min(s.con_dim[c] - 1, s.con_nrow[c] / 2) : 0;
    int inc = np;
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(FULL, inc, o);
      if (lane >= o) inc += t;
    }
    const int k0 = nd + inc - np;
    if (c < ncon) g.ns_k0[c] = k0;
    for (int t = 0; t < np; t++)
      if (k0 + t < NS_CAP) g.ns_dir[k0 + t] = (s.con_row[c] + 2 * t) | t << 10 | c << 12;
    nd += __shfl_sync(FULL, inc, 31);
  }
  const int ndir = min(nd, NS_CAP);
  unsigned hdr = nd > NS_CAP ? NS_FLAG_OVERFLOW : 0u;
  // islands (lane 0): trees joined by the contacts; a tree with a row is constrained; scale = 1 / trace(M) per island
  if (lane == 0) {
    int* par = g.ns_isl;
    unsigned long long used = 0ull;
    for (int b = 0; b < NB; b++) par[b] = b;
    for (int r = 0; r < nefc; r++) {
      const int kind = s.efc_kind[r], a = s.efc_a[r];
      if (kind <= 1) { used |= 1ull << ns_tree(c_dofbody[a]); continue; }
      const int pr = s.con_pair[a], t1 = ns_tree(c_gbody[PG1(pr)]), t2 = ns_tree(c_gbody[PG2(pr)]);
      if (t1 >= 0) used |= 1ull << t1;
      if (t2 >= 0) used |= 1ull << t2;
      if (t1 >= 0 && t2 >= 0) {
        const int x = ns_find(par, t1), y = ns_find(par, t2);
        if (x != y) par[max(x, y)] = min(x, y);
      }
    }
    for (int b = 0; b < NB; b++) g.ns_scale[b] = 0.f;
    for (int i = 0; i < NV; i++) {
      const int t = ns_tree(c_dofbody[i]);
      if ((used >> t) & 1ull) g.ns_scale[ns_find(par, t)] += s.M[TRI(i, i)];
    }
    for (int b = 0; b < NB; b++) {
      g.ns_scale[b] = 1.f / fmaxf(1e-15f, g.ns_scale[b]);
      par[b] = (used >> b) & 1ull ? ns_find(par, b) : -1;  // (ascending b: a parent is below its child)
    }
  }
  __syncwarp();
  // per direction (lane k & 31, register k >> 5): Z = L^-1 g in global scratch, residual, mid / bound, island
  float rr[NS_NSR], yy[NS_NSR], mm[NS_NSR];
  int isl[NS_NSR], st[NS_NSR];
#pragma unroll
  for (int t = 0; t < NS_NSR; t++) {
    const int k = lane + 32 * t;
    rr[t] = yy[t] = mm[t] = 0.f; isl[t] = -1; st[t] = 0;
    if (k >= ndir) continue;
    const int dir = g.ns_dir[k], r0 = dir & 1023, tt = (dir >> 10) & 3, c = dir >> 12;
    float* z = g.ns_Z[k];
    for (int i = 0; i < NV; i++) z[i] = 0.f;
    if (tt == 3) {
      z[s.efc_a[r0]] = 1.f;
      isl[t] = g.ns_isl[ns_tree(c_dofbody[s.efc_a[r0]])];
      rr[t] = s.tmp[s.efc_a[r0]] - s.efc_aref[r0];
      yy[t] = F[r0]; mm[t] = c_floss[s.efc_a[r0]];
    } else {
      float mt = s.con_mu[c];
#if HAS_CONDIM4
      if (tt == 2) mt = PMUS(s.con_pair[c]);
#endif
      const int ndc = s.con_nd[c];
      for (int q = 0; q < ndc; q++) z[s.con_dof[c][q]] = 2.f * mt * s.con_J[c][1 + tt][q];
      const int pr = s.con_pair[c], t1 = ns_tree(c_gbody[PG1(pr)]);
      isl[t] = g.ns_isl[t1 >= 0 ? t1 : ns_tree(c_gbody[PG2(pr)])];
      rr[t] = ns_gdot(s, dir, s.tmp) - (s.efc_aref[r0] - s.efc_aref[r0 + 1]);
      mm[t] = 0.5f * (F[r0] + F[r0 + 1]); yy[t] = 0.5f * (F[r0] - F[r0 + 1]);
    }
    for (int i = 0; i < NV; i++) {  // forward substitution in place
      float x = z[i];
      for (int j = 0; j < i; j++) x -= s.L[TRI(i, j)] * z[j];
      z[i] = x / s.L[TRI(i, i)];
    }
  }
  __syncwarp();
  for (int q = lane; q < ndir * ndir; q += 32) {  // A = Z' Z (each pair once, both halves: symmetric)
    const int a = q / ndir, b = q - a * ndir;
    if (b < a) continue;
    float acc = 0.f;
    for (int i = 0; i < NV; i++) acc += g.ns_Z[a][i] * g.ns_Z[b][i];
    g.ns_A[a][b] = acc;
    g.ns_A[b][a] = acc;
  }
  __syncwarp();
  // the sweeps; every island with rows takes part (MuJoCo: also the ones without friction directions; they stop after 2 sweeps)
  unsigned long long all = 0ull;
  for (int r = lane; r < nefc; r += 32) {
    const int kind = s.efc_kind[r], a = s.efc_a[r];
    int tr;
    if (kind <= 1) tr = ns_tree(c_dofbody[a]);
    else { const int pr = s.con_pair[a]; tr = ns_tree(c_gbody[PG1(pr)]); if (tr < 0) tr = ns_tree(c_gbody[PG2(pr)]); }
    all |= 1ull << g.ns_isl[tr];
  }
  for (int o = 16; o > 0; o >>= 1) all |= __shfl_xor_sync(FULL, all, o);
  unsigned long long done = 0ull;
  int niter = 0;
  for (int it = 0; it < NS_ITER; it++) {
    if ((all & ~done) == 0ull) break;
    float imp[2] = {0.f, 0.f};
    if (it == 0)  // 0.5 sum f^2 R over the island's rows
      for (int r0 = 0; r0 < nefc; r0 += 32) {
        const int r = r0 + lane;
        float term = 0.f;
        int j = -1;
        if (r < nefc) {
          const int kind = s.efc_kind[r], a = s.efc_a[r];
          int tr;
          if (kind <= 1) tr = ns_tree(c_dofbody[a]);
          else { const int pr = s.con_pair[a]; tr = ns_tree(c_gbody[PG1(pr)]); if (tr < 0) tr = ns_tree(c_gbody[PG2(pr)]); }
          j = g.ns_isl[tr];
          term = 0.5f * F[r] * F[r] / s.efc_D[r];
        }
        for (int q = 0; q < 32; q++) {
          const float tq = __shfl_sync(FULL, term, q);
          const int jq = __shfl_sync(FULL, j, q);
          if (jq >= 0 && (jq & 31) == lane) imp[jq >> 5] += tq;
        }
      }
#pragma unroll 1
    for (int k = 0; k < ndir; k++) {
      const int ow = k & 31, tk = k >> 5;
      float r = rr[0], y = yy[0], m = mm[0];
      int ik = isl[0];
#pragma unroll
      for (int t = 1; t < NS_NSR; t++)
        if (tk == t) { r = rr[t]; y = yy[t]; m = mm[t]; ik = isl[t]; }
      r = __shfl_sync(FULL, r, ow); y = __shfl_sync(FULL, y, ow); m = __shfl_sync(FULL, m, ow);
      ik = __shfl_sync(FULL, ik, ow);
      if ((done >> ik) & 1ull) continue;
      const float akk = g.ns_A[k][k];
      const bool fl = k < NFLOSS;
      float yn, chg;
      int bnd = 0;
      if (fl) {
        const float ainv = 1.f / fmaxf(1e-15f, akk);
        yn = y - r * ainv;
        if (yn < -m) yn = -m; else if (yn > m) yn = m;
        const float d = yn - y;
        chg = 0.5f * d * d / ainv + d * r;
      } else {
        if (akk < 1e-15f) yn = 0.f;
        else {
          yn = y - r / akk;
          if (yn < -m) { yn = -m; bnd = 2; } else if (yn > m) { yn = m; bnd = 1; }
        }
        const float d = yn - y;
        chg = 0.5f * akk * d * d + d * r;
        if (chg > 1e-10f) { yn = y; chg = 0.f; bnd = -1; }  // (the cost went up: restored, status kept)
      }
      if ((ik & 31) == lane) imp[ik >> 5] -= chg;
      const float d = yn - y;
      if (d != 0.f) {
        const float* Ak = g.ns_A[k];
#pragma unroll
        for (int t = 0; t < NS_NSR; t++) {
          const int kp = lane + 32 * t;
          if (kp < ndir) rr[t] += Ak[kp] * d;
        }
      }
      if (lane == ow)
#pragma unroll
        for (int t = 0; t < NS_NSR; t++)
          if (tk == t) { yy[t] = yn; if (bnd >= 0) st[t] = bnd; }
    }
    niter = it + 1;
    // per island: stop when the scaled improvement is below the tolerance
    unsigned long long stop = 0ull;
#pragma unroll
    for (int h = 0; h < 2; h++) {
      const int j = lane + 32 * h;
      if (j < NB && ((all & ~done) >> j) & 1ull && imp[h] * g.ns_scale[j] < NS_TOL) stop |= 1ull << j;
    }
    for (int o = 16; o > 0; o >>= 1) stop |= __shfl_xor_sync(FULL, stop, o);
    done |= stop;
  }
  if ((all & ~done) != 0ull) hdr |= NS_FLAG_NONCONV;
  // the final forces and statuses
#pragma unroll
  for (int t = 0; t < NS_NSR; t++) {
    const int k = lane + 32 * t;
    if (k >= ndir) continue;
    const int dir = g.ns_dir[k], r0 = dir & 1023;
    if (((dir >> 10) & 3) == 3) F[r0] = yy[t];
    else { F[r0] = mm[t] + yy[t]; F[r0 + 1] = mm[t] - yy[t]; }
    g.ns_dst[k] = st[t];
  }
  __syncwarp();
  if (rec) {
    for (int c = lane; c < MAXCON; c += 32) {
      unsigned w = 0u;
      if (c < ncon && s.con_dim[c] >= 3) {
        const int np = min(s.con_dim[c] - 1, s.con_nrow[c] / 2), k0 = g.ns_k0[c];
        const bool sel = NS_PAIR(s.con_pair[c]);  // (a pair outside noslip_pairs: its rows keep the Newton forces)
        for (int t = 0; t < np; t++) w |= (unsigned)(sel && k0 + t < ndir ? g.ns_dst[k0 + t] : 3) << (2 * t);
      }
      __stcs(rec + OFF_NSST + c, __uint_as_float(w));
    }
    tape_put(rec + OFF_NSF, F, nefc, OFF_NSDF - OFF_NSF, lane);
    tape_put(rec + OFF_NSJAR, s.efc_jar, nefc, OFF_LM - OFF_NSJAR, lane);  // (the Newton x = J a* - aref of the rows)
    for (int r = lane; r < OFF_NSJAR - OFF_NSDF; r += 32) __stcs(rec + OFF_NSDF + r, r < nefc ? F[r] - g.ns_f0[r] : 0.f);
    if (lane == 0) __stcs(rec + OFF_NSHDR, __uint_as_float(hdr | (unsigned)min(niter, 255)));
  }
  // qacc = M^-1 (qfrc_smooth + J' f), M qacc, and the rows' forces for the contact forces
  rows_jtf(s, F, s.tmp, lane);
  for (int i = lane; i < NV; i += 32) s.tmp[i] += s.qsm[i];
  __syncwarp();
  ns_llt_solve(s.L, s.tmp, lane);
  for (int i = lane; i < NV; i += 32) s.qacc[i] = s.tmp[i];
  __syncwarp();
  matvec(s.M, s.qacc, s.Ma, lane);
  for (int r = lane; r < nefc; r += 32) s.efc_jv[r] = F[r];
  __syncwarp();
  }
}
// @section ell_fwd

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
// @section ell_psi

// pass A for an elliptic contact (g1_engine.elliptic contact_psi_vjp_ell / _ell4 with the offset phi_k of each frame
// row added to l_k = fr_k . V_lam in the force-value terms)
__device__ __forceinline__ void contact_psi_phi_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                    float fric, int dim, unsigned zone, float d, float D, float dD,
                                                    float k, float b, float imp, float dimp, const float* phi, float* Wv,
                                                    float* Wa, float* Wl, float* dbar, float* frbar
#if HAS_CONDIM4
                                                    , const float* Ov, const float* Oa, const float* Ol, float f3,
                                                    float* AWv, float* AWa, float* AWl
#endif
                                                    ) {
  float vf[4] = {0.f, 0.f, 0.f, 0.f}, af[4] = {0.f, 0.f, 0.f, 0.f}, lf[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
#if HAS_CONDIM4
  vf[3] = dot3(fr, Ov); af[3] = dot3(fr, Oa); lf[3] = dot3(fr, Ol);
  const bool tor = dim == 4;
#else
  const bool tor = false;
  const float f3 = 0.f;
#endif
  const float lw[4] = {lf[0] + phi[0], lf[1] + phi[1], lf[2] + phi[2], lf[3] + phi[3]};
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2], af[3] + b * vf[3]};
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, db = 0.f;
  if (dim < 3) {
    if (zone & 1u) { cl[0] = D * x[0]; ca[0] = D * lw[0]; db = lw[0] * (dD * x[0] + D * gd); }
  } else if (zone & 1u) {
    const float s2 = RMUL(ELL_ISQ, ELL_ISQ), Dt = D / s2, dDt = dD / s2;
    cl[0] = D * x[0]; cl[1] = Dt * x[1]; cl[2] = Dt * x[2];
    ca[0] = D * lw[0]; ca[1] = Dt * lw[1]; ca[2] = Dt * lw[2];
    db = lw[0] * (dD * x[0] + D * gd) + dDt * (lw[1] * x[1] + lw[2] * x[2]);
    if (tor) {
      const float sr = RMUL(s2, RMUL(fric, fric) / RMUL(f3, f3)), Dr = D / sr, dDr = dD / sr;
      cl[3] = Dr * x[3]; ca[3] = Dr * lw[3];
      db += dDr * lw[3] * x[3];
    }
  } else if (zone & 2u) {
    const float mu = fric * ELL_ISQ, mu2 = mu * mu, dm = D / (mu2 * (1.f + mu2));
    const float N = x[0] * mu, u1 = x[1] * fric, u2 = x[2] * fric, u3 = tor ? x[3] * f3 : 0.f;
    const float T = sqrtf(u1 * u1 + u2 * u2 + u3 * u3);
    if (T > 0.f && dm != 0.f) {
      const float r = N - mu * T, sv = dm * r * mu, w1 = u1 / T, w2 = u2 / T, w3 = u3 / T;
      cl[0] = sv; cl[1] = -sv * fric * w1; cl[2] = -sv * fric * w2; cl[3] = tor ? -sv * f3 * w3 : 0.f;
      const float tt = fmaxf(T, 1e-15f), v1 = u1 / tt, v2 = u2 / tt, v3 = u3 / tt, mnt = mu * N / tt, td = mu2 - mnt;
      const float ff = fric * fric;
      const float C00 = dm * mu2, C01 = -dm * mu2 * fric * v1, C02 = -dm * mu2 * fric * v2, C03 = -dm * mu2 * f3 * v3;
      const float C11 = dm * ff * (mnt * v1 * v1 + td), C22 = dm * ff * (mnt * v2 * v2 + td), C12 = dm * ff * mnt * v1 * v2;
      const float C33 = tor ? dm * f3 * f3 * (mnt * v3 * v3 + td) : 0.f, C13 = dm * fric * f3 * mnt * v1 * v3,
                  C23 = dm * fric * f3 * mnt * v2 * v3;
      ca[0] = C00 * lw[0] + C01 * lw[1] + C02 * lw[2] + C03 * lw[3];
      ca[1] = C01 * lw[0] + C11 * lw[1] + C12 * lw[2] + C13 * lw[3];
      ca[2] = C02 * lw[0] + C12 * lw[1] + C22 * lw[2] + C23 * lw[3];
      ca[3] = C03 * lw[0] + C13 * lw[1] + C23 * lw[2] + C33 * lw[3];
      const float psi = cl[0] * lw[0] + cl[1] * lw[1] + cl[2] * lw[2] + cl[3] * lw[3];
      db = ca[0] * gd + psi * dD / D;
    }
  }
  if (!tor) { cl[3] = 0.f; ca[3] = 0.f; }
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
#pragma unroll
  for (int i = 0; i < 3; i++) {
    AWl[i] = cl[3] * fr[i]; AWa[i] = ca[3] * fr[i]; AWv[i] = b * AWa[i];
    frbar[i] += cl[3] * Ol[i] + ca[3] * (Oa[i] + b * Ov[i]);
  }
#endif
  *dbar = db;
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
// @section ell_phi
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
        for (int i = lane; i < NV; i += 32) {
          float col[3], ang[3];
          ns_dof_col(s, pair, p, i, col, ang);
          s.ns_g[i] += c0 * dot3(fr, col) + c1 * dot3(fr + 3, col) + c2 * dot3(fr + 6, col) + c3 * dot3(fr, ang);
        }
    }
    __syncwarp();
  }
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
