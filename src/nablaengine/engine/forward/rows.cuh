// @section invweight


// the invweight of a contact of pair pr (friction mu): body 1's + body 2's, for condim 3 MuJoCo's pyramid scaling
__device__ __forceinline__ float contact_invw(int pr, float mu) {
  float iw = RADD(c_binvw[c_gbody[PG1(pr)]], c_binvw[c_gbody[PG2(pr)]]);
  if (PDIM(pr) >= 3) iw = RMUL(RMUL(RMUL(RFMA(RMUL(mu, mu), iw, iw), 2.f), mu), mu) / c_sopt[0];
  return iw;
}

// @section row_jv


// J v for every row (v a shared NV vector) into out[] (NEFC entries); contact rows from con_jv
template <class S>
__device__ DK_INL_ROWSJV void rows_jv(S& s, const float* v, float* out, int lane) {
  con_jv(s, v, lane);
  for (int r = lane; r < s.nefc; r += 32) {
    int kind = s.efc_kind[r], a = s.efc_a[r], b = s.efc_b[r];
    float val;
#if FEAT_CONNECT
    if (kind == 6) val = ec_jv(s, a, b, v);  // connect row
    else
#endif
#if FEAT_EQUALITY
    if (kind == 5) val = eq_jv(s.qpos, a, v);  // joint equality row
    else
#endif
    if (kind == 0) val = v[a];
    else if (kind == 1) val = b * v[a];
    else if (kind == 2) {
      float mu = s.con_mu[a], sg = (b & 1) ? -1.f : 1.f;
#if HAS_CONDIM4
#if HAS_CONDIM6
      if (b >= 6) val = s.con_dot[a][0] + sg * PMUR(s.con_pair[a]) * s.con_dot[a][1 + (b >> 1)];  // (the rolling rows)
      else
#endif
      if (b >= 4) val = s.con_dot[a][0] + sg * PMUS(s.con_pair[a]) * s.con_dot[a][3];  // (the spin rows)
      else
#endif
      val = s.con_dot[a][0] + sg * mu * s.con_dot[a][1 + (b >> 1)];
    } else val = s.con_dot[a][0];
    out[r] = val;
  }
  __syncwarp();
}

// @section row_jtf


// J^T f into out (f per row): a contact's rows combined into one force per frame direction (pyramid rows
// n +- mu t1, n +- mu t2), then per dof the dof rows plus the contacts
template <class S>
__device__ __forceinline__ void con_force(const S& s, const float* f, int c, float* g) {  // contact c's, per direction
  const float* fr = f + s.con_row[c];
  int nr = s.con_nrow[c];
  float f0 = nr > 0 ? fr[0] : 0.f, f1 = nr > 1 ? fr[1] : 0.f, f2 = nr > 2 ? fr[2] : 0.f, f3 = nr > 3 ? fr[3] : 0.f;
  float mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f;
  g[0] = f0 + f1 + f2 + f3; g[1] = mu * (f0 - f1); g[2] = mu * (f2 - f3);
#if HAS_CONDIM4
  float f4 = nr > 4 ? fr[4] : 0.f, f5 = nr > 5 ? fr[5] : 0.f;
  g[0] += f4 + f5; g[3] = PMUS(s.con_pair[c]) * (f4 - f5);
#endif
#if HAS_CONDIM6 && !defined(ELLIPTIC)  // the rolling rows n +- mur r_t
#pragma unroll
  for (int t = 0; t < 2; t++) {
    const float a = nr > 6 + 2 * t ? fr[6 + 2 * t] : 0.f, b = nr > 7 + 2 * t ? fr[7 + 2 * t] : 0.f;
    g[0] += a + b; g[4 + t] = nr > 6 ? PMUR(s.con_pair[c]) * (a - b) : 0.f;
  }
#endif
}
template <class S>
__device__ void rows_jtf(S& s, const float* f, float* out, int lane) {
  int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  // per dof in registers (lane l: dofs l and l + 32): the dof rows, then the contacts in contact order (the sums of the
  // scatter below, bitwise). Lane i of a block of 32 contacts holds contact c0 + i's forces and support mask
  // (con_mask), shuffled to all lanes per contact; dof d is in contact c's support when bit d of the mask is set, at
  // support position k = the set bits below d. No __syncwarp() between the contacts and no shared memory
  float acc[2];
#pragma unroll
  for (int t = 0; t < 2; t++) {
    const int i = lane + 32 * t;
    acc[t] = 0.f;
    if (i < NV)
      for (int r = 0; r < s.nefc_dof; r++) {
        if (s.efc_a[r] != i) continue;
        acc[t] += r < NFLOSS ? f[r] : s.efc_b[r] * f[r];  // frictionloss rows (kind 0) first, then limits (kind 1)
      }
  }
#if FEAT_EQUALITY
#pragma unroll
  for (int t = 0; t < 2; t++)
    if (lane + 32 * t < NV) eq_jtf(s, f, lane + 32 * t, acc[t]);
#endif
  SUBPROF(21);
  SUBPROF(22);
  const unsigned below = (1u << lane) - 1u;
  const auto CJ = s.con_J;  // (SimP / SimN: the pointer into Hand, loaded once)
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    float g[CD] = {};
    unsigned glo = 0u, ghi = 0u;
    if (c0 + lane < ncon) {
      con_force(s, f, c0 + lane, g);
      const unsigned long long m = s.con_mask[c0 + lane];
      glo = (unsigned)m; ghi = (unsigned)(m >> 32);
    }
    const int n = min(32, ncon - c0);
    int i0 = 0;
#if MAXCON > 64
    // many contacts (tabletop scenes): the loads of JTF_BATCH contacts first, then their sums in contact order (the
    // loop below waits on each contact's loads from Hand: some 550 cycles per contact on V100)
    constexpr int JTF_BATCH = 8;
#pragma unroll 1
    for (; i0 + JTF_BATCH <= n; i0 += JTF_BATCH) {
      float jv[JTF_BATCH][CD], fv[JTF_BATCH][CD];
      bool on[JTF_BATCH];
#pragma unroll
      for (int u = 0; u < JTF_BATCH; u++) {
        const int i = i0 + u;
        const unsigned lo = __shfl_sync(0xffffffffu, glo, i);
        fv[u][0] = __shfl_sync(0xffffffffu, g[0], i); fv[u][1] = __shfl_sync(0xffffffffu, g[1], i);
        fv[u][2] = __shfl_sync(0xffffffffu, g[2], i);
#if HAS_CONDIM4
        fv[u][3] = __shfl_sync(0xffffffffu, g[3], i);
#endif
#if HAS_CONDIM6
        fv[u][4] = __shfl_sync(0xffffffffu, g[4], i); fv[u][5] = __shfl_sync(0xffffffffu, g[5], i);
#endif
        on[u] = (lo >> lane) & 1u;
        const int k = on[u] ? __popc(lo & below) : 0;
        const float* J = CJ[c0 + i][0];
        jv[u][0] = J[k]; jv[u][1] = J[KDOF + k]; jv[u][2] = J[2 * KDOF + k];
#if HAS_CONDIM4
        jv[u][3] = J[3 * KDOF + k];
#endif
#if HAS_CONDIM6
        jv[u][4] = J[4 * KDOF + k]; jv[u][5] = J[5 * KDOF + k];
#endif
      }
#pragma unroll
      for (int u = 0; u < JTF_BATCH; u++)
        if (on[u]) acc[0] += fv[u][0] * jv[u][0] + fv[u][1] * jv[u][1] + fv[u][2] * jv[u][2]
#if HAS_CONDIM4
                             + fv[u][3] * jv[u][3]
#endif
#if HAS_CONDIM6
                             + fv[u][4] * jv[u][4] + fv[u][5] * jv[u][5]
#endif
            ;
    }
#endif
#pragma unroll 1
    for (int i = i0; i < n; i++) {  // the dofs 0-31 (not unrolled: 2 / 4 times were 1.7% / 4.8% slower on V100)
      const unsigned lo = __shfl_sync(0xffffffffu, glo, i);
      const float f0 = __shfl_sync(0xffffffffu, g[0], i), f1 = __shfl_sync(0xffffffffu, g[1], i),
                  f2 = __shfl_sync(0xffffffffu, g[2], i);
#if HAS_CONDIM4
      const float f3 = __shfl_sync(0xffffffffu, g[3], i);
#endif
#if HAS_CONDIM6
      const float f4 = __shfl_sync(0xffffffffu, g[4], i), f5 = __shfl_sync(0xffffffffu, g[5], i);
#endif
      const float* J = CJ[c0 + i][0];
      if ((lo >> lane) & 1u) {
        const int k = __popc(lo & below);
        acc[0] += f0 * J[k] + f1 * J[KDOF + k] + f2 * J[2 * KDOF + k]
#if HAS_CONDIM4
                  + f3 * J[3 * KDOF + k]
#endif
#if HAS_CONDIM6
                  + f4 * J[4 * KDOF + k] + f5 * J[5 * KDOF + k]
#endif
            ;
      }
    }
    // the dofs 32.. (lanes 0 ..): only the contacts with support there (few: a right wrist), in contact order. In the
    // loop above they cost every contact 3 predicated loads and 7 more instructions (ptxas if-converts a uniform
    // branch around them), and the gather was then 1-2% slower than the scatter on the RTX 3090
    if (NV > 32)
      for (unsigned hm = __ballot_sync(0xffffffffu, ghi != 0u); hm; hm &= hm - 1u) {
        const int i = __ffs(hm) - 1;
        const unsigned lo = __shfl_sync(0xffffffffu, glo, i), hi = __shfl_sync(0xffffffffu, ghi, i);
        const float f0 = __shfl_sync(0xffffffffu, g[0], i), f1 = __shfl_sync(0xffffffffu, g[1], i),
                    f2 = __shfl_sync(0xffffffffu, g[2], i);
#if HAS_CONDIM4
        const float f3 = __shfl_sync(0xffffffffu, g[3], i);
#endif
#if HAS_CONDIM6
        const float f4 = __shfl_sync(0xffffffffu, g[4], i), f5 = __shfl_sync(0xffffffffu, g[5], i);
#endif
        const float* J = CJ[c0 + i][0];
        if ((hi >> lane) & 1u) {
          const int k = __popc(lo) + __popc(hi & below);
          acc[1] += f0 * J[k] + f1 * J[KDOF + k] + f2 * J[2 * KDOF + k]
#if HAS_CONDIM4
                    + f3 * J[3 * KDOF + k]
#endif
#if HAS_CONDIM6
                    + f4 * J[4 * KDOF + k] + f5 * J[5 * KDOF + k]
#endif
              ;
        }
      }
  }
#pragma unroll
  for (int t = 0; t < 2; t++)
    if (lane + 32 * t < NV) out[lane + 32 * t] = acc[t];
  __syncwarp();
  SUBPROF(23);
}

// @section cost


// total cost at the current qacc (needs Ma and efc_jar)
template <class S>
__device__ DK_INL_COST float total_cost(S& s, int lane) {
  float g = 0.f;
  for (int i = lane; i < NV; i += 32) g += 0.5f * (s.Ma[i] - s.qsm[i]) * (s.qacc[i] - s.qacc0[i]);
  for (int r = lane; r < s.nefc; r += 32) {
    float ds, dd, c;
    row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
    g += c;
  }
  return warp_sum(g);
}

template <class S>
__device__ void refresh(S& s, int lane) {  // Ma, jar at the current qacc
  matvec(s.M, s.qacc, s.Ma, lane);
  SUBPROF(18);
  rows_jv(s, s.qacc, s.efc_jar, lane);
  SUBPROF(19);
  for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] -= s.efc_aref[r];
  __syncwarp();
}

// the free joint (lane 0): position, then the orientation rotated by h times the angular velocity. Not inlined: ptxas
// fuses some of its mul / add pairs depending on the surrounding code, and k_substep and k_post must agree bitwise
__device__ __noinline__ void integrate_root(float* qpos, const float* qvel, float h) {
  for (int k = 0; k < 3; k++) qpos[k] += h * qvel[k];
  float w[3] = {qvel[3], qvel[4], qvel[5]}, nw = sqrtf(dot3(w, w));
  if (nw > 0.f) {
    float ang = h * nw, sa, ca;
    sincosf(0.5f * ang, &sa, &ca);
    float dq[4] = {ca, sa * w[0] / nw, sa * w[1] / nw, sa * w[2] / nw};
    float q[4] = {qpos[3], qpos[4], qpos[5], qpos[6]}, o[4];
    qmul(q, dq, o);
    float on = rsqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
    for (int k = 0; k < 4; k++) qpos[3 + k] = o[k] * on;
  }
}
