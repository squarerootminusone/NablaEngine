// @section step_impedance
#ifndef FEAT_DIRECT_SOLREF
#define FEAT_DIRECT_SOLREF 0
#endif
// impedance (k, b, imp) at pos_imp with refsafe (timeconst >= 2 h); explicit roundings: the adjoint's kbimp_d calls it
__device__ __forceinline__ void kbimp(const float* solref, const float* solimp, float pos_imp, float h, float* k,
                                      float* b, float* imp) {
  float tc = fmaxf(solref[0], RMUL(2.f, h)), dr = solref[1];
  float dmin = fminf(fmaxf(solimp[0], 1e-4f), 0.9999f), dmax = fminf(fmaxf(solimp[1], 1e-4f), 0.9999f);
  float width = fmaxf(1e-15f, solimp[2]), mid = fminf(fmaxf(solimp[3], 1e-4f), 0.9999f);
  const float power = SOLIMP_POW2 ? 2.f : fmaxf(1.f, solimp[4]);  // a constant: pow_imp folds to x * x and mid
#if FEAT_DIRECT_SOLREF
  *k = solref[0] <= 0.f ? -solref[0] / fmaxf(1e-15f, RMUL(dmax, dmax))
                       : 1.f / fmaxf(1e-15f, RMUL(RMUL(RMUL(RMUL(RMUL(dmax, dmax), tc), tc), dr), dr));
  *b = solref[1] <= 0.f ? -solref[1] / fmaxf(1e-15f, dmax) : 2.f / fmaxf(1e-15f, RMUL(dmax, tc));
#else
  *k = 1.f / fmaxf(1e-15f, RMUL(RMUL(RMUL(RMUL(RMUL(dmax, dmax), tc), tc), dr), dr));
  *b = 2.f / fmaxf(1e-15f, RMUL(dmax, tc));
#endif
  float x = fabsf(pos_imp) / width;
  if (dmin == dmax || solimp[2] <= 1e-15f) *imp = RMUL(0.5f, RADD(dmin, dmax));
  else if (x <= 0.f) *imp = dmin;
  else if (x >= 1.f) *imp = dmax;
  else if (power == 1.f) *imp = RFMA(x, RSUB(dmax, dmin), dmin);
  else *imp = fminf(fmaxf(imp_raw(x, dmin, dmax, mid, power, x <= mid), dmin), dmax);
}

// the distances of hinge dof i at angle q to its lower and upper limit (the limit rows' test and pos: one IEEE
// subtraction each; the adjoint's adj_limits replays the test)
__device__ __forceinline__ void limit_dists(int i, float q, float* dmin, float* dmax) {
  *dmin = RSUB(q, c_jrange[2 * i]);
  *dmax = RSUB(c_jrange[2 * i + 1], q);
}
// @section con_jv
// a row's D = 1 / max(R, 1e-15), R = invw (1 - imp) / imp
__device__ __forceinline__ float efc_D(float iw, float imp) { return 1.f / fmaxf(RMUL(iw, RSUB(1.f, imp)) / imp, 1e-15f); }

// @slot equality_dev
template <class T> struct dk_is_ptr { static constexpr bool value = false; };
template <class T> struct dk_is_ptr<T*> { static constexpr bool value = true; };

// con_dot[c][d] = J_c,d v for every contact and frame direction (one lane per pair; v a shared NV vector)
template <class S>
__device__ void con_jv(S& s, const float* v, int lane) {
  int ncon = min(s.ncon, MAXCON);
  for (int q = lane; q < @@CD@@ * ncon; q += 32) {
    int c = q / @@CD@@, nd = s.con_nd[c];
    const float* J = s.con_J[c][q % @@CD@@];
    const unsigned char* dof = s.con_dof[c];
    float a0 = 0.f, a1 = 0.f;  // even / odd support entries (unrolled and predicated: the loads are independent)
#if KDOF == 16
    if constexpr (dk_is_ptr<decltype(s.con_J)>::value) {
      const uint4 dw = *reinterpret_cast<const uint4*>(dof);  // the KDOF support dofs, 4 per word
      const unsigned dws[4] = {dw.x, dw.y, dw.z, dw.w};
#pragma unroll
      for (int k4 = 0; k4 < KDOF; k4 += 4) {
        float4 j4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k4 < nd) j4 = *reinterpret_cast<const float4*>(J + k4);
        const float jk[4] = {j4.x, j4.y, j4.z, j4.w};
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
          const int k = k4 + t;
          if (k < nd) a0 += jk[t] * v[(dws[k4 >> 2] >> (8 * t)) & 255u];
          if (k + 1 < nd) a1 += jk[t + 1] * v[(dws[k4 >> 2] >> (8 * t + 8)) & 255u];
        }
      }
    } else
#endif
    {
#pragma unroll
      for (int k = 0; k < KDOF; k += 2) {
        if (k < nd) a0 += J[k] * v[dof[k]];
        if (k + 1 < nd) a1 += J[k + 1] * v[dof[k + 1]];
      }
    }
    s.con_dot[c][q % @@CD@@] = a0 + a1;
  }
  __syncwarp();
}
// @section row_eval
// The piece of row r's cost at x (0 inactive, 1 quadratic, 2 / 3 the linear frictionloss pieces), with the cost
// derivative s'(x) and the curvature (D on the quadratic piece, else 0); D the row's, F its frictionloss bound.
__device__ __forceinline__ int row_piece(int r, float x, float D, float F, float* ds, float* dd) {
#if FEAT_EQUALITY
  if (F < 0.f) { *ds = D * x; *dd = D; return 1; }  // an equality row (row_floss -1): always quadratic
#endif
  if (NFLOSS > 0 && r < NFLOSS) {
    float R = 1.f / D;
    if (x <= -R * F) { *ds = -F; *dd = 0.f; return 2; }
    if (x >= R * F) { *ds = F; *dd = 0.f; return 3; }
    *ds = D * x; *dd = D; return 1;
  }
  if (x < 0.f) { *ds = D * x; *dd = D; return 1; }
  *ds = 0.f; *dd = 0.f; return 0;
}
__device__ __forceinline__ float row_cost(int z, float x, float D, float F) {  // the row's cost s(x) on piece z
  if (NFLOSS > 0 && z >= 2) { float R = 1.f / D; return (z == 2 ? -F * x : F * x) - 0.5f * R * F * F; }
  return z == 1 ? 0.5f * D * x * x : 0.f;
}
template <class S>
__device__ __forceinline__ float row_floss(const S& s, int r) {  // frictionloss bound of row r (0 for the others)
#if FEAT_EQUALITY
  if ((unsigned)(r - s.nefc_dof) < (unsigned)NEQR) return -1.f;  // equality rows: row_piece's quadratic piece
#endif
  return NFLOSS > 0 && r < NFLOSS ? c_floss[s.efc_a[r]] : 0.f;
}

// row cost derivative s'(x), curvature (D on the quadratic zone, else 0) and cost s(x)
template <class S>
__device__ __forceinline__ void row_eval(const S& s, int r, float x, float* ds, float* dd, float* cost) {
  float D = s.efc_D[r], F = row_floss(s, r);
  *cost = row_cost(row_piece(r, x, D, F, ds, dd), x, D, F);
}
// @section newton_common
// zone of row r at x (the piece of its cost): 0 inactive, 1 quadratic, 2 / 3 the linear frictionloss pieces
template <class S>
__device__ __forceinline__ int row_zone(const S& s, int r, float x) {
  float ds, dd;
  return row_piece(r, x, s.efc_D[r], row_floss(s, r), &ds, &dd);
}

// tape: the rows on their quadratic zone at the current jar, as bits (lane j returns rows 32 j .. 32 j + 31)
template <class S>
__device__ __noinline__ unsigned zone_word(const S& s, int lane) {
  unsigned z = 0u;
  const int nefc = uniform_int(s.nefc, @@EFC_BITS@@);
  for (int r0 = 0; r0 < nefc; r0 += 32) {
    int r = r0 + lane;
    unsigned b = __ballot_sync(0xffffffffu, r < nefc && row_zone(s, r, s.efc_jar[r]) == 1);
    if (lane == r0 >> 5) z = b;
  }
  return z;
}

// tape: n words from shared memory into the record and zeros up to word end, lane-strided streaming stores
__device__ __noinline__ void tape_put(float* dst, const float* src, int n, int end, int lane) {
  for (int i = lane; i < end; i += 32) __stcs(dst + i, i < n ? src[i] : 0.f);
}

// constraint forces at the current jar, J^T f into tmp and grad = M qacc - qfrc_smooth - J^T f; returns |grad|
template <class S>
__device__ DK_INL_GRAD float2 newton_grad(S& s, int lane, bool forces = true, float extra = 0.f) {
  if (forces)
    for (int r = lane; r < s.nefc; r += 32) {
      float ds, dd, c;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
      s.efc_jv[r] = -ds;  // the line search's J p is not needed any more
    }
  __syncwarp();
  SUBPROF(20);
  rows_jtf(s, s.efc_jv, s.tmp, lane);
  float gn = 0.f;
  for (int i = lane; i < NV; i += 32) { float g = s.Ma[i] - s.qsm[i] - s.tmp[i]; s.grad[i] = g; gn += g * g; }
  __syncwarp();
  for (int o = 16; o > 0; o >>= 1) {  // warp_sum of both (the same sums, interleaved)
    gn += __shfl_xor_sync(0xffffffffu, gn, o);
    extra += __shfl_xor_sync(0xffffffffu, extra, o);
  }
  return make_float2(sqrtf(gn), extra);
}

// out = A v for a symmetric shared NV x NV matrix stored as its packed lower triangle
__device__ DK_INL_MATVEC void matvec(const float* A, const float* v, float* out, int lane) {
  for (int i = lane; i < NV; i += 32) {  // one trip count for all lanes: element (i, j) from row max(i, j)
    const int ri = TRI(i, 0);
    float acc = 0.f, acc2 = 0.f;  // even / odd columns
#pragma unroll
    for (int j = 0; j < NV; j++) {  // fully unrolled, no branches: TRI(j, 0) is a constant
      const float* e = A + (j <= i ? ri + j : TRI(j, 0) + i);
      if (j & 1) acc2 += *e * v[j]; else acc += *e * v[j];
    }
    out[i] = acc + acc2;
  }
  __syncwarp();
}

template <bool NARROW> struct ZWord { typedef unsigned T; };  // the line search's row piece codes
template <> struct ZWord<false> { typedef unsigned long long T; };
