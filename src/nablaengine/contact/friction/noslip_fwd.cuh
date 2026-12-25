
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
    const int inc = warp_scan_inc(np, lane);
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
