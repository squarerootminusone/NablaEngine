// @section sort
// A terrain build's contact order (forest_engine.terrain; the tree engine's terrain_sort_contacts with CPL contacts per
// lane): sorted by (pair, element, slot), ties in their order of arrival, so that the order, and hence the constraint
// rows and the solver's bits, depend only on the contact set; nothing moves when the contacts arrived sorted
template <class S>
__device__ void terrain_sort_contacts(S& s, int ncon, int lane) {
#if TERRAIN_SORT
  __syncwarp();
  unsigned long long key[CPL];
  int rk[CPL];
  bool moved = false;
#pragma unroll
  for (int h = 0; h < CPL; h++) {
    const int c = lane + 32 * h;
    key[h] = c < ncon ? (unsigned long long)s.con_pair[c] << 32 | (unsigned long long)s.con_elem[c] << 8 |
                            (unsigned long long)s.con_slot[c]
                      : ~0ull;
    rk[h] = 0;
  }
  for (int j = 0; j < ncon; j++) {
    const unsigned long long kj = (unsigned long long)s.con_pair[j] << 32 | (unsigned long long)s.con_elem[j] << 8 |
                                  (unsigned long long)s.con_slot[j];
#pragma unroll
    for (int h = 0; h < CPL; h++) rk[h] += kj < key[h] || (kj == key[h] && j < lane + 32 * h);
  }
#pragma unroll
  for (int h = 0; h < CPL; h++) moved |= lane + 32 * h < ncon && rk[h] != lane + 32 * h;
  if (!__any_sync(0xffffffffu, moved)) return;
  int pr[CPL], dm[CPL];
  unsigned char sl[CPL];
  unsigned short el[CPL];
  float di[CPL], mu[CPL], ps[CPL][3], fr[CPL][9];
#if TERRAIN_HF_NATIVE
  unsigned aux[CPL];
#endif
#pragma unroll
  for (int h = 0; h < CPL; h++) {
    const int c = lane + 32 * h;
    if (c < ncon) {
      pr[h] = s.con_pair[c]; sl[h] = s.con_slot[c]; el[h] = s.con_elem[c]; dm[h] = s.con_dim[c];
      di[h] = s.con_dist[c]; mu[h] = s.con_mu[c];
      for (int k = 0; k < 3; k++) ps[h][k] = s.con_pos[c][k];
      for (int k = 0; k < 9; k++) fr[h][k] = s.con_frame[c][k];
#if TERRAIN_HF_NATIVE
      aux[h] = s.con_aux[c];
#endif
    }
  }
  __syncwarp();
#pragma unroll
  for (int h = 0; h < CPL; h++) {
    if (lane + 32 * h < ncon) {
      const int c = rk[h];
      s.con_pair[c] = pr[h]; s.con_slot[c] = sl[h]; s.con_elem[c] = el[h]; s.con_dim[c] = dm[h];
      s.con_dist[c] = di[h]; s.con_mu[c] = mu[h];
      for (int k = 0; k < 3; k++) s.con_pos[c][k] = ps[h][k];
      for (int k = 0; k < 9; k++) s.con_frame[c][k] = fr[h][k];
#if TERRAIN_HF_NATIVE
      s.con_aux[c] = aux[h];
#endif
    }
  }
  __syncwarp();
#endif
}

// @section obj_vel
// (forest_engine.terrain, OBJ_VEL) the slots moved to the substep's time (obj_advance), their motion words after
// them as in com; dk_objc: the world's slots in com
#define OBJ_VW 18  // motion words per slot: v, w, s, a, al, sd
__shared__ float dk_objk[TERRAIN_NOBJ * (15 + OBJ_VW)];
__shared__ const float* dk_objc;
__shared__ float dk_objt;  // the substep's time t = k h (obj_advance)
// object slot e's motion words at the substep: v (3) at the slot's position, w (3), world; s (3) slot frame; a, al
// (world), sd (slot frame)
__device__ __forceinline__ const float* obj_vel(int e) { return dk_obj + 15 * TERRAIN_NOBJ + OBJ_VW * e; }
// R x for a slot's row-major rotation ob + 3
__device__ __forceinline__ void obj_rot(const float* ob, const float* x, float* y) {
  for (int t = 0; t < 3; t++) y[t] = ob[3 + 3 * t] * x[0] + ob[4 + 3 * t] * x[1] + ob[5 + 3 * t] * x[2];
}
// the slot's surface velocity u and acceleration A at point p of a contact with normal n
__device__ __forceinline__ void obj_point_motion(int e, const float* p, const float* n, float* u, float* A) {
  const float *ov = obj_vel(e), *ob = dk_obj + 15 * e;
  const float r[3] = {p[0] - ob[0], p[1] - ob[1], p[2] - ob[2]};
  float rs[3], rd[3];
  cross(ov + 3, r, u);
  obj_rot(ob, ov + 6, rs);
  obj_rot(ob, ov + 15, rd);
  const float rn = dot3(n, rs), dn = dot3(n, rd);
  for (int t = 0; t < 3; t++) u[t] += ov[t] + rs[t] - n[t] * rn;
  cross(ov + 12, r, A);
  for (int t = 0; t < 3; t++) A[t] += ov[9 + t] + rd[t] - n[t] * dn;
}
// R' = exp([th]) R (Rodrigues; th = 0: R copied)
__device__ __forceinline__ void obj_rotate(const float* th3, const float* o, float* d) {
  const float th = sqrtf(dot3(th3, th3));
  if (!(th > 0.f)) {
    for (int i = 0; i < 9; i++) d[i] = o[i];
    return;
  }
  const float k[3] = {th3[0] / th, th3[1] / th, th3[2] / th}, sn = sinf(th), cs = 1.f - cosf(th);
  const float Q[9] = {1.f - cs * (k[1] * k[1] + k[2] * k[2]), -sn * k[2] + cs * k[0] * k[1], sn * k[1] + cs * k[0] * k[2],
                      sn * k[2] + cs * k[0] * k[1], 1.f - cs * (k[0] * k[0] + k[2] * k[2]), -sn * k[0] + cs * k[1] * k[2],
                      -sn * k[1] + cs * k[0] * k[2], sn * k[0] + cs * k[1] * k[2], 1.f - cs * (k[0] * k[0] + k[1] * k[1])};
  float R[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) R[3 * i + j] = Q[3 * i] * o[j] + Q[3 * i + 1] * o[3 + j] + Q[3 * i + 2] * o[6 + j];
  for (int i = 0; i < 9; i++) d[i] = R[i];
}
// the world's slots at substep k (t = k h) into dk_objk, dk_obj pointed at it
__device__ __forceinline__ void obj_advance(int k, float h, int lane) {
  __syncwarp();
  const float t = k * h;
  for (int e = lane; e < TERRAIN_NOBJ; e += 32) {
    const float *o = dk_objc + 15 * e, *ov = dk_objc + 15 * TERRAIN_NOBJ + OBJ_VW * e;
    float* d = dk_objk + 15 * e;
    float* dv = dk_objk + 15 * TERRAIN_NOBJ + OBJ_VW * e;
    const float kk = 0.5f * (float)(k * (k + 1));  // sum_{j<=k} j
    for (int i = 0; i < 3; i++) d[i] = o[i] + (t * ov[i] + (h * h * kk) * ov[9 + i]);
    const bool alz = ov[12] == 0.f && ov[13] == 0.f && ov[14] == 0.f;
    if (alz) {  // constant w: one rotation exp(t [w])
      const float th3[3] = {t * ov[3], t * ov[4], t * ov[5]};
      obj_rotate(th3, o + 3, d + 3);
    } else {  // R_k = exp(h [w_k]) ... exp(h [w_1]) R
      for (int i = 0; i < 9; i++) d[3 + i] = o[3 + i];
      for (int j = 1; j <= k; j++) {
        const float th3[3] = {h * (ov[3] + (j * h) * ov[12]), h * (ov[4] + (j * h) * ov[13]), h * (ov[5] + (j * h) * ov[14])};
        obj_rotate(th3, d + 3, d + 3);
      }
    }
    for (int i = 12; i < 15; i++) d[i] = o[i];
    for (int i = 0; i < 3; i++) {
      dv[i] = ov[i] + t * ov[9 + i];
      dv[3 + i] = ov[3 + i] + t * ov[12 + i];
      dv[6 + i] = ov[6 + i] + t * ov[15 + i];
    }
    for (int i = 9; i < OBJ_VW; i++) dv[i] = ov[i];
  }
  if (lane == 0) { dk_obj = dk_objk; dk_objt = t; }
  __syncwarp();
}
// @section mat_decl
// (forest_engine.terrain, OBJ_MAT / TER_MAT) contact materials of the object slots (OBJ_MW words each in com after
// the slots and their motion words; dk_omat: the world's, set with dk_obj) and of the static terrain's elements (g_tmat:
// TER_MW words each, the boxes then the heightfields, set with the terrain; null: none)
#define OBJ_MAT_ON @OBJ@
#define TER_MAT_ON @TER@
#define OBJ_MW 7
#define TER_MW 8
#if OBJ_MAT_ON
__shared__ const float* dk_omat;
__device__ __forceinline__ const float* obj_mat(int e) { return dk_omat + OBJ_MW * e; }
#endif
#if TER_MAT_ON
__device__ const float* g_tmat;
#endif
// the material of a contact of pair with terrain element e into *p: 0 none (the pair's parameters), 1 its friction
// mixed by max, 2 its friction, solref and solimp (an object slot's: 2)
__device__ __forceinline__ int el_mat(int pair, int e, const float** p) {
  *p = nullptr;
  if (pair < NPAIR) return 0;
#if OBJ_MAT_ON
  if (e >= OBJ_E0) { *p = obj_mat(e - OBJ_E0); return 2; }
#endif
#if TER_MAT_ON
  if (e < OBJ_E0 && g_tmat) {
    const float* q = g_tmat + TER_MW * e;
    const int md = (int)q[7];
    if (md == 1 || md == 2) { *p = q; return md; }
  }
#endif
  return 0;
}

// @section mat_reduce
    {  // (forest_engine.terrain, OBJ_MAT) the batch's object contacts' material cotangents, slot by slot (a warp sum)
      const int oe = cb >= 0 && pair >= NPAIR && (slot >> 8) >= OBJ_E0 ? (slot >> 8) - OBJ_E0 : -1;
      unsigned om = __ballot_sync(0xffffffffu, oe >= 0);
      while (om) {  // (uniform: om is the warp's)
        const int k = __shfl_sync(0xffffffffu, oe, __ffs(om) - 1);
        const bool mine = oe == k;
        om &= ~__ballot_sync(0xffffffffu, mine);
#pragma unroll
        for (int q = 0; q < 7; q++) {  // contact_param_vjp's (tc, dr, dmin, dmax, width, mid, mu) -> the words' order
          float sv = mine ? mg[q] : 0.f;
          for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
          if (lane == 0) s.omg[OBJ_MW * k + (q == 6 ? 0 : q + 1)] -= sv;  // (the gradient is -P)
        }
      }
    }
