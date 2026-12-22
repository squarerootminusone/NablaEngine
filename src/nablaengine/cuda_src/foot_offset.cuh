// @section dev
// ---- foot_offset (forest_engine.foot_offset): a contact's foot (0 left, 1 right, -1 none: a foot pair whose
// second geom is on a foot body), its point along the foot (a_w . (p - X_b), a_w = R_b FOFF_AXIS), the toe weight and
// the offset s = s_h + (s_t - s_h) w; explicit roundings (the adjoint's replay computes the same bits)
__device__ __forceinline__ int foff_side(int pair) {
  const int b = c_gbody[PG2(pair)];
  return PFOOT(pair) ? (b == FOFF_BL ? 0 : (b == FOFF_BR ? 1 : -1)) : -1;
}
__device__ __forceinline__ float foff_x(const float* Q, const float* X, const float* p, float* aw) {
  const float ax[3] = FOFF_AXIS;
  qrot_rn(Q, ax, aw);
  const float r[3] = {RSUB(p[0], X[0]), RSUB(p[1], X[1]), RSUB(p[2], X[2])};
  return dot3_rn(aw, r);
}
__device__ __forceinline__ float foff_w(float x) {
  return fminf(fmaxf(__fdiv_rn(RSUB(x, FOFF_XH), FOFF_LEN), 0.f), 1.f);
}
__device__ __forceinline__ float foff_dw(float x) {  // d w / d x (0 where clipped)
  return x > FOFF_XH && x < FOFF_XT ? 1.f / FOFF_LEN : 0.f;
}
__device__ __forceinline__ float foff_s(const float* sp, float w) { return RFMA(RSUB(sp[1], sp[0]), w, sp[0]); }

// @section compact
// (foot_offset) the foot contacts' distance d + s(x), then the contacts with d + s >= 0 out (stable)
template <class S>
__device__ __forceinline__ void foff_contacts(S& s, int lane) {
  const int n = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  int out = 0;
  for (int c0 = 0; c0 < n; c0 += 32) {
    const int c = c0 + lane;
    int pr = 0, sl = 0, dm = 0, fs = -1;
    float di = 0.f, mu = 0.f, po[3] = {0.f, 0.f, 0.f}, fr[9];
#if defined(HAS_TERRAIN) && HAS_TERRAIN
    unsigned short el = 0;
#if TERRAIN_HF_NATIVE
    unsigned ax = 0u;
#endif
#endif
    bool keep = c < n;
    if (keep) {
      pr = s.con_pair[c]; sl = s.con_slot[c]; dm = s.con_dim[c]; di = s.con_dist[c]; mu = s.con_mu[c];
      for (int k = 0; k < 3; k++) po[k] = s.con_pos[c][k];
      for (int k = 0; k < 9; k++) fr[k] = s.con_frame[c][k];
#if defined(HAS_TERRAIN) && HAS_TERRAIN
      el = s.con_elem[c];
#if TERRAIN_HF_NATIVE
      ax = s.con_aux[c];
#endif
#endif
      fs = foff_side(pr);
      if (fs >= 0) {
        const int fb = c_gbody[PG2(pr)];
        float aw[3];
        di = RADD(di, foff_s(s.pw + PW_FOFF + 2 * fs, foff_w(foff_x(s.Q[fb], s.X[fb], po, aw))));
        keep = di < 0.f;
      }
    }
    const unsigned bal = __ballot_sync(0xffffffffu, keep);
    const int dst = out + __popc(bal & ((1u << lane) - 1u));
    __syncwarp();
    if (keep && dst != c) {
      s.con_pair[dst] = pr; s.con_slot[dst] = (unsigned char)sl; s.con_dim[dst] = dm; s.con_dist[dst] = di;
      s.con_mu[dst] = mu;
      for (int k = 0; k < 3; k++) s.con_pos[dst][k] = po[k];
      for (int k = 0; k < 9; k++) s.con_frame[dst][k] = fr[k];
#if defined(HAS_TERRAIN) && HAS_TERRAIN
      s.con_elem[dst] = el;
#if TERRAIN_HF_NATIVE
      s.con_aux[dst] = ax;
#endif
#endif
    } else if (keep && fs >= 0) {
      s.con_dist[c] = di;
    }
    out += __popc(bal);
    __syncwarp();
  }
  if (lane == 0) s.ncon -= n - out;
  __syncwarp();
}

