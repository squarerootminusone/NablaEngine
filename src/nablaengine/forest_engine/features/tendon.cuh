// @section dev
// fixed tendons (forest_engine.tendon): L = sum c_i q_i over the support, explicitly rounded (the adjoint replays the
// limit rows' test and the equality rows' pos bitwise)
__device__ __forceinline__ float ten_len(const float* qpos, int t) {
  const unsigned char* d = c_tdof + KTEN * t;
  const float* c = c_tco + KTEN * t;
  float L = RMUL(c[0], qpos[c_dqadr[d[0]]]);
  for (int k = 1; k < c_tnd[t]; k++) L = RFMA(c[k], qpos[c_dqadr[d[k]]], L);
  return L;
}
// c . v of tendon t (v an NV vector)
__device__ __forceinline__ float ten_jv(const float* v, int t) {
  const unsigned char* d = c_tdof + KTEN * t;
  const float* c = c_tco + KTEN * t;
  float acc = 0.f;
  for (int k = 0; k < c_tnd[t]; k++) acc += c[k] * v[d[k]];
  return acc;
}
// the part of c . v on M's sparsity pattern relative to dof i (its ancestors and descendants on the support,
// c_tpat): the implicit damping's row i, (h d c c' restricted) y = h d c_i ten_jv_pat(y, t, i)
__device__ __forceinline__ float ten_jv_pat(const float* v, int t, int i) {
  const unsigned char* d = c_tdof + KTEN * t;
  const float* c = c_tco + KTEN * t;
  int a = 0;
  while (d[a] != i) a++;
  float acc = 0.f;
  for (int k = 0; k < c_tnd[t]; k++) {
    const bool on = k <= a ? (c_tpat[KTEN * t + a] >> k) & 1u : (c_tpat[KTEN * t + k] >> a) & 1u;
    if (on) acc += c[k] * v[d[k]];
  }
  return acc;
}
// tendon equality e: J_2 = -P'(L2) (0 without tendon 2), its derivative -P''(L2), pos = L1 - P(L2)
__device__ __forceinline__ float et_j2(const float* qpos, int e) {
  const int t2 = c_ett[2 * e + 1];
  if (t2 < 0) return 0.f;
  const float* c = c_etpoly + 5 * e;
  const float x = ten_len(qpos, t2);
  return -RFMA(x, RFMA(x, RFMA(x, RMUL(4.f, c[4]), RMUL(3.f, c[3])), RMUL(2.f, c[2])), c[1]);
}
__device__ __forceinline__ float et_j2d(const float* qpos, int e) {
  const int t2 = c_ett[2 * e + 1];
  if (t2 < 0) return 0.f;
  const float* c = c_etpoly + 5 * e;
  const float x = ten_len(qpos, t2);
  return -RFMA(x, RFMA(x, RMUL(12.f, c[4]), RMUL(6.f, c[3])), RMUL(2.f, c[2]));
}
__device__ __forceinline__ float et_pos(const float* qpos, int e) {
  const float* c = c_etpoly + 5 * e;
  const float L1 = ten_len(qpos, c_ett[2 * e]);
  const int t2 = c_ett[2 * e + 1];
  if (t2 < 0) return RSUB(L1, c[0]);
  const float x = ten_len(qpos, t2);
  return RSUB(L1, RFMA(x, RFMA(x, RFMA(x, RFMA(x, c[4], c[3]), c[2]), c[1]), c[0]));
}
// its J at dof i (J_2 = et_j2)
__device__ __forceinline__ float et_J(int e, int i, float j2) {
  const int t2 = c_ett[2 * e + 1];
  const float c1 = c_tcd[NV * c_ett[2 * e] + i];
  return t2 < 0 ? c1 : c1 + j2 * c_tcd[NV * t2 + i];
}
__device__ __forceinline__ float et_jv(const float* qpos, int e, const float* v) {
  const float j2 = et_j2(qpos, e);
  const unsigned char* d = c_etdof + KET * e;
  float acc = 0.f;
  for (int k = 0; k < c_etnd[e]; k++) acc += et_J(e, d[k], j2) * v[d[k]];
  return acc;
}
// limited tendon l, side 0 (lower: dist = L - range[0], J = +c) or 1 (upper: dist = range[1] - L, J = -c)
__device__ __forceinline__ float tl_dist(const float* qpos, int l, int side) {
  const float L = ten_len(qpos, c_tlt[l]);
  return side ? RSUB(c_tlr[2 * l + 1], L) : RSUB(L, c_tlr[2 * l]);
}
// the number of active tendon limit rows at qpos (the forward's test)
__device__ __forceinline__ int tl_rows(const float* qpos) {
  int n = 0;
  for (int l = 0; l < NTL; l++)
    for (int side = 0; side < 2; side++) n += tl_dist(qpos, l, side) < c_tlmargin[l] ? 1 : 0;
  return n;
}
// the passive force of tendon t (index into the tendon table): -k (L - s) - d (c . v), s the deadband's nearer end
// (L inside: no spring force); keff: its dF/dL (k outside the deadband, else 0)
__device__ __forceinline__ float ten_passive_f(const float* qpos, const float* v, int t, float* keff) {
  const float L = ten_len(qpos, t), lo = c_tlsp[2 * t], hi = c_tlsp[2 * t + 1], k = c_tstiff[t];
  const float sp = L > hi ? -k * (L - hi) : L < lo ? -k * (L - lo) : 0.f;
  *keff = L > hi || L < lo ? k : 0.f;
  return sp - c_tdamp[t] * ten_jv(v, t);
}
// the tendons' passive force on dof i
__device__ __forceinline__ float ten_qfrc(const float* qpos, const float* v, int i) {
  float acc = 0.f, ke;
  for (int p = 0; p < NTP; p++) {
    const int t = c_tpas[p];
    const float c = c_tcd[NV * t + i];
    if (c != 0.f) acc += c * ten_passive_f(qpos, v, t, &ke);
  }
  return acc;
}
// A += w_t c_t c_t' over the tendons in list[0 .. n) (w = scale * wt[p]) on M's sparsity pattern (c_tpat: MuJoCo's
// sparse qM); lane a: the entries (a, b <= a) of the support, tendons one after another (fenced)
__device__ __forceinline__ void ten_outer(float* A, const int* list, const float* wt, int n, float scale, int lane) {
  for (int p = 0; p < n; p++) {
    const int t = list[p], nd = c_tnd[t];
    const unsigned char* d = c_tdof + KTEN * t;
    const float* c = c_tco + KTEN * t;
    if (lane < nd) {
      const float g = scale * wt[p] * c[lane];
      const unsigned pm = c_tpat[KTEN * t + lane];
      for (int b = 0; b <= lane; b++)
        if ((pm >> b) & 1u) A[TRI(d[lane], d[b])] += g * c[b];
    }
    __syncwarp();
  }
}
// the tendon actuators' force on dof i: f = kp u - kq L - kv (c . v), u = ctrl clamped to ctrlrange, f clamped to
// the forcerange; on the carrier dof also the flags (ctrl clamped, force at its forcerange) for the tape's bits
__device__ __forceinline__ float tact_qfrc(const float* qpos, const float* v, const float* ctrl, int i, bool* aclamp,
                                           bool* uclamp, bool* clamp) {
  float acc = 0.f;
  for (int k = 0; k < NTACT; k++) {
    const int t = c_tat[k], a = c_taa[k];
    const float c = c_tcd[NV * t + i];
    const bool car = c_tacar[k] == i;
    if (c == 0.f && !car) continue;
    const float u = fminf(fmaxf(ctrl[a], c_tactr[2 * k]), c_tactr[2 * k + 1]);
    float f = c_takp[k] * u - c_takq[k] * ten_len(qpos, t) - c_takv[k] * ten_jv(v, t);
    const bool fc = f <= -c_tafrc[k] || f >= c_tafrc[k];
    f = fminf(fmaxf(f, -c_tafrc[k]), c_tafrc[k]);
    if (car) { *uclamp = *uclamp || u != ctrl[a]; *aclamp = *aclamp || fc; *clamp = *clamp || fc; }
    acc += c * f;
  }
  return acc;
}
// L += h kv c c' of the tendon actuators whose kv is on (the carrier dof's kvoff bit), on M's sparsity pattern
template <class S>
__device__ void tact_implicit(S& s, float h, int lane) {
  for (int k = 0; k < NTACT; k++) {
    const int t = c_tat[k], cr = c_tacar[k], nd = c_tnd[t];
    if ((s.kvoff[cr >> 5] >> (cr & 31)) & 1u) continue;
    const unsigned char* d = c_tdof + KTEN * t;
    const float* c = c_tco + KTEN * t;
    if (lane < nd) {
      const float g = h * c_takv[k] * c[lane];
      const unsigned pm = c_tpat[KTEN * t + lane];
      for (int b = 0; b <= lane; b++)
        if ((pm >> b) & 1u) s.L[TRI(d[lane], d[b])] += g * c[b];
    }
    __syncwarp();
  }
}
// J' f of the tendon rows on dof i, added to acc: the tendon equality rows (after the connect rows), then the tendon
// limit rows (kind 7, after the equality rows)
template <class S>
__device__ __forceinline__ void ten_jtf(const S& s, const float* f, int i, float& acc) {
  for (int e = 0; e < NEQT; e++) {
    const float fe = f[s.nefc_dof + NEQJ + 3 * NEQC + e];
    const float J = et_J(e, i, et_j2(s.qpos, e));
    if (J != 0.f) acc += J * fe;
  }
  for (int r = s.nefc_dof + NEQR; r < s.nefc && s.efc_kind[r] == 7; r++) {
    const float c = c_tcd[NV * c_tlt[s.efc_a[r]] + i];
    if (c != 0.f) acc += s.efc_b[r] * c * f[r];
  }
}
// H += J' D J of the tendon rows (lane a: the entries (a, b <= a) of the row's support; rows one after another):
// the equality rows always, the limit rows on their quadratic piece
template <class S>
__device__ void ten_hessian(S& s, int lane) {
  for (int e = 0; e < NEQT; e++) {
    const int r = s.nefc_dof + NEQJ + 3 * NEQC + e, nd = c_etnd[e];
    const unsigned char* d = c_etdof + KET * e;
    const float j2 = et_j2(s.qpos, e), D = s.efc_D[r];
    if (lane < nd) {
      const float g = D * et_J(e, d[lane], j2);
      for (int b = 0; b <= lane; b++) s.L[TRI(d[lane], d[b])] += g * et_J(e, d[b], j2);
    }
    __syncwarp();
  }
  for (int r = s.nefc_dof + NEQR; r < s.nefc && s.efc_kind[r] == 7; r++) {
    float ds, dd, cost;
    row_eval(s, r, s.efc_jar[r], &ds, &dd, &cost);
    if (dd != 0.f) {
      const int t = c_tlt[s.efc_a[r]], nd = c_tnd[t];
      const unsigned char* d = c_tdof + KTEN * t;
      const float* c = c_tco + KTEN * t;
      if (lane < nd) {
        const float g = dd * c[lane];
        for (int b = 0; b <= lane; b++) s.L[TRI(d[lane], d[b])] += g * c[b];
      }
    }
    __syncwarp();
  }
}

// @section adj

// A5 / A6, tendon rows (forest_engine.tendon), lane 0 in row order (deterministic): the tendon equality rows (always on
// their quadratic piece) as the joint rows with J = c_1 + J_2 c_2 (dJ/dq_m = -P''(L2) c2_m c2), then the tendon limit
// rows replayed with the forward's test (tl_dist), the tape's zone bits, limit_row_vjp in the tendon coordinate times
// c. jtf (debug build): the rows' J' f into s.jtf
__device__ __noinline__ void adj_tendon(Adj& s, int lane, bool jtf) {
  if (lane == 0) {
    for (int e = 0; e < NEQT; e++) {
      const int t2 = c_ett[2 * e + 1], nd = c_etnd[e];
      const unsigned char* d = c_etdof + KET * e;
      const float pos = et_pos(s.q, e), j2 = et_j2(s.q, e), j2d = et_j2d(s.q, e);
      float ri[6];
      adj_row_impedance(c_etsolref + 2 * e, c_etsolimp + 5 * e, pos, c_etinvw[e], ri);
      const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];
      float ja = 0.f, jv = 0.f, jl = 0.f, c2a = 0.f, c2v = 0.f, c2l = 0.f;
      for (int q = 0; q < nd; q++) {
        const int i = d[q];
        const float J = et_J(e, i, j2);
        ja += J * s.a[i]; jv += J * s.v[i]; jl += J * s.lam[i];
        if (t2 >= 0) {
          const float c2 = c_tcd[NV * t2 + i];
          c2a += c2 * s.a[i]; c2v += c2 * s.v[i]; c2l += c2 * s.lam[i];
        }
      }
      const float x = ja + k * imp * pos + b * jv;
      const float sp = jl * (dD * x + D * (k * (imp + dimp * pos))), pv = D * b * jl;
      const float sn = t2 >= 0 ? j2d * (D * ((c2a + b * c2v) * jl + x * c2l)) : 0.f;
      for (int q = 0; q < nd; q++) {
        const int i = d[q];
        const float J = et_J(e, i, j2);
        s.Pq[i] += sp * J + (t2 >= 0 ? sn * c_tcd[NV * t2 + i] : 0.f);
        s.Pv[i] += pv * J;
#ifdef DK_ADJ_DEBUG
        if (jtf) s.jtf[i] += -D * x * J;
#endif
      }
    }
    int r = NFLOSS + (((unsigned)s.hdr >> 18) & 63u) + NEQR;  // the first tendon limit row
    for (int l = 0; l < NTL; l++)
      for (int side = 0; side < 2; side++) {
        const float dist = tl_dist(s.q, l, side);
        if (!(dist < c_tlmargin[l])) continue;
        const bool act = (s.zone[r >> 5] >> (r & 31)) & 1u;
        r++;
        if (!act) continue;
        const int t = c_tlt[l], nd = c_tnd[t];
        const unsigned char* d = c_tdof + KTEN * t;
        const float* c = c_tco + KTEN * t;
        const float pos = RSUB(dist, c_tlmargin[l]), sg = side ? -1.f : 1.f;
        float ri[6], pq, pv, ca = 0.f, cv = 0.f, cl = 0.f;
        adj_row_impedance(c_tlsolref + 2 * l, c_tlsolimp + 5 * l, pos, c_tlinvw[l], ri);
        for (int q = 0; q < nd; q++) { ca += c[q] * s.a[d[q]]; cv += c[q] * s.v[d[q]]; cl += c[q] * s.lam[d[q]]; }
        limit_row_vjp(sg, pos, ca, cv, cl, ri[0], ri[1], ri[2], ri[3], ri[4], ri[5], &pq, &pv);
        for (int q = 0; q < nd; q++) { s.Pq[d[q]] += pq * c[q]; s.Pv[d[q]] += pv * c[q]; }
#ifdef DK_ADJ_DEBUG
        if (jtf) {
          const float x = sg * ca + ri[0] * ri[2] * pos + ri[1] * (sg * cv);
          for (int q = 0; q < nd; q++) s.jtf[d[q]] += -ri[4] * x * sg * c[q];
        }
#endif
      }
  }
  (void)jtf;
  __syncwarp();
}
