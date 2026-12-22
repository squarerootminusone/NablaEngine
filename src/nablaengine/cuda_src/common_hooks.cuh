// @section kin_state_nb64
template <class S>
__device__ __forceinline__ void kin_state(S& s, int lane) {  // (model_hooks.KIN_NB64: bodies lane and lane + 32)
  if (lane == 0) {
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
    for (int k = 0; k < 3; k++) s.X[0][k] = s.W[0][k] = s.V[0][k] = 0.f;
  }
  __syncwarp();
  for (int L = 1; L <= MAXD; L++) {
    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {
      const int p = c_parent[b];
      float Qp[4], Xp[3], Wp[3], Vp[3], Qb[4], Xb[3], Wb[3], Vb[3], ALb[3], Ab[3], q0[4];
      const float z3[3] = {0.f, 0.f, 0.f};
      for (int k = 0; k < 4; k++) Qp[k] = s.Q[p][k];
      for (int k = 0; k < 3; k++) { Xp[k] = s.X[p][k]; Wp[k] = s.W[p][k]; Vp[k] = s.V[p][k]; }
      if (L == 1) {  // body 1, the free root
        fwd_body(1, Qp, Xp, Wp, Vp, z3, z3, s.qpos, s.qvel, s.qvel, Qb, Xb, Wb, Vb, ALb, Ab);
      } else {
        float qb[4], pb[3], ax[3], ha[4];
        for (int k = 0; k < 4; k++) qb[k] = c_quat[4 * b + k];
        for (int k = 0; k < 3; k++) { pb[k] = c_pos[3 * b + k]; ax[k] = c_axis[3 * b + k]; }
        const float qd = s.qvel[c_dadr[b]];
        fwd_hinge_rot(s.qpos[c_qadr[b]], ax, ha);
        fwd_hinge_pos(Qp, Xp, qb, pb, q0, Xb);
        fwd_hinge_rest(q0, ha, ax, qd, 0.f, Xp, Wp, Vp, z3, z3, Qb, Xb, Wb, Vb, ALb, Ab);
      }
      for (int k = 0; k < 4; k++) s.Q[b][k] = Qb[k];
      for (int k = 0; k < 3; k++) { s.X[b][k] = Xb[k]; s.W[b][k] = Wb[k]; s.V[b][k] = Vb[k]; }
    }
    __syncwarp();
  }
  for (int b = lane; b < NB; b += 32) if (b >= 1) {
    float ip[3], c[3];
    body_ipos(b, s.com, ip);
    qrot(s.Q[b], ip, c);
    const float Mb = c_mass[b];
    for (int k = 0; k < 3; k++) s.C[b][k] = (s.X[b][k] + c[k]) * Mb;
    s.Mt[b] = Mb;
  }
  __syncwarp();
  for (int L = MAXD - 1; L >= 1; L--) {
    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {
      int ch[3];
      const int nch = kin_children(b, ch);
      float S3[3] = {s.C[b][0], s.C[b][1], s.C[b][2]}, Mb = s.Mt[b];
#pragma unroll
      for (int i = 0; i < 3; i++)
        if (i < nch) {
          for (int k = 0; k < 3; k++) S3[k] += s.C[ch[i]][k];
          Mb += s.Mt[ch[i]];
        }
      for (int k = 0; k < 3; k++) s.C[b][k] = S3[k];
      s.Mt[b] = Mb;
    }
    __syncwarp();
  }
  for (int b = lane; b < NB; b += 32)
    if (b >= 1)
      for (int k = 0; k < 3; k++) s.C[b][k] = s.C[b][k] / s.Mt[b];
  __syncwarp();
  if (lane == 0) {
    for (int k = 0; k < 3; k++) s.C[0][k] = s.C[1][k];
    s.Mt[0] = s.Mt[1];
  }
  __syncwarp();
}
// @section kin_out_nb64
  float o[2][6] = {};  // cvel_b = [W_b; V_b + W_b x (C_1 - X_b)], body 0: zeros (model_hooks.KIN_NB64)
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int b = lane + 32 * h;
    if (b >= 1 && b < NB) {
      float r[3], u[3];
      for (int k = 0; k < 3; k++) r[k] = s.C[1][k] - s.X[b][k];
      cross(s.W[b], r, u);
      for (int k = 0; k < 3; k++) { o[h][k] = s.W[b][k]; o[h][3 + k] = s.V[b][k] + u[k]; }
    }
  }
  __syncwarp();  // (cv aliases W, V)
#pragma unroll
  for (int h = 0; h < 2; h++)
    if (lane + 32 * h < NB)
      for (int k = 0; k < 6; k++) s.cv[lane + 32 * h][k] = o[h][k];
// @section kin_vjp_nb64
  // (model_hooks.KIN_NB64: bodies lane and lane + 32; F, N hold the bodies' f bar, tau bar and rb the subtree sums'
  // cotangents S bar until the sweeps)
  const float C1[3] = {s.C[1][0], s.C[1][1], s.C[1][2]};
  float gr[3] = {0.f, 0.f, 0.f};
  for (int b = lane; b < NB; b += 32) if (b >= 1) {
    const size_t row = (size_t)w * NB + b;
    float wb[3], vb[3], r[3], t[3], g[3], tb[3] = {0.f, 0.f, 0.f};
    for (int k = 0; k < 3; k++) { wb[k] = gcvel[row * 6 + k]; vb[k] = gcvel[row * 6 + 3 + k]; r[k] = C1[k] - s.X[b][k]; }
    cross(r, vb, t);
    for (int k = 0; k < 3; k++) { s.bW[b][k] = wb[k] + t[k]; s.bV[b][k] = vb[k]; }
    cross(vb, s.W[b], g);
    for (int k = 0; k < 3; k++) { gr[k] += g[k]; s.F[b][k] = gxpos[row * 3 + k] - g[k]; s.rb[b][k] = gsc[row * 3 + k]; }
    if (b >= 2) {
      const float* q = s.Q[b];  // vec(g q*)
      const float g0 = gxquat[row * 4], g1 = gxquat[row * 4 + 1], g2 = gxquat[row * 4 + 2], g3 = gxquat[row * 4 + 3];
      tb[0] = 0.5f * (-g0 * q[1] + g1 * q[0] - g2 * q[3] + g3 * q[2]);
      tb[1] = 0.5f * (-g0 * q[2] + g1 * q[3] + g2 * q[0] - g3 * q[1]);
      tb[2] = 0.5f * (-g0 * q[3] - g1 * q[2] + g2 * q[1] + g3 * q[0]);
    }
    for (int k = 0; k < 3; k++) s.N[b][k] = tb[k];
  }
  float gc1[3];  // C_1 bar from the cvel reference point (every lane: the same sum)
  for (int k = 0; k < 3; k++) gc1[k] = warp_sum(gr[k]);
  __syncwarp();
  for (int b = lane; b < NB; b += 32)
    if (b >= 1)
      for (int k = 0; k < 3; k++)
        s.rb[b][k] = (b == 1 ? s.rb[b][k] + gsc[(size_t)w * NB * 3 + k] + gc1[k] : s.rb[b][k]) / s.Mt[b];
  __syncwarp();  // (every lane has read C_1: G overwrites C)
  for (int L = 1; L <= MAXD; L++) {
    for (int b = lane; b < NB; b += 32)
      if (c_depth[b] == L)
        for (int k = 0; k < 3; k++) s.G[b][k] = s.rb[b][k] + (b >= 2 ? s.G[c_parent[b]][k] : 0.f);
    __syncwarp();
  }
  for (int b = lane; b < NB; b += 32) if (b >= 1) {  // xipos_b = X_b + c_b, c_b = R_b ipos_b: f bar += g, tau bar += c x g
    float ip[3], c[3], g[3], t[3];
    body_ipos(b, s.com, ip);
    qrot(s.Q[b], ip, c);
    const float m = c_mass[b];
    for (int k = 0; k < 3; k++) { g[k] = m * s.G[b][k]; s.F[b][k] += g[k]; }
    cross(c, g, t);
    for (int k = 0; k < 3; k++) s.N[b][k] += t[k];
  }
  __syncwarp();
  // leaf to root: the twists' recursion reversed with the pose sweep (as below for NB <= 32)
  for (int L = MAXD; L >= 1; L--) {
    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L) {
      const int p = c_parent[b];
      const size_t row = (size_t)w * NB + b;
      int ch[3];
      const int nch = kin_children(b, ch);
      float bW[3], bV[3], F[3], N[3], t[3], u[3];
      for (int k = 0; k < 3; k++) { bW[k] = s.bW[b][k]; bV[k] = s.bV[b][k]; F[k] = s.F[b][k]; N[k] = s.N[b][k]; }
#pragma unroll
      for (int i = 0; i < 3; i++) {
        if (i >= nch) break;
        const int c = ch[i];
        float r[3];
        for (int k = 0; k < 3; k++) r[k] = s.X[c][k] - s.X[b][k];
        cross(r, s.bV[c], t);  // V_c = V_b + W_b x r_c
        cross(r, s.F[c], u);
        for (int k = 0; k < 3; k++) {
          bW[k] += s.bW[c][k] + t[k]; bV[k] += s.bV[c][k];
          F[k] += s.F[c][k] - s.rb[c][k]; N[k] += s.N[c][k] + u[k];
        }
      }
      if (b >= 2) {
        const int i = c_dadr[b];
        const float qd = s.qvel[i];
        float rb[3], z[3];
        qrot(s.Q[b], c_axis + 3 * b, z);
        s.gv[i] = dot3(z, bW);
        for (int k = 0; k < 3; k++) u[k] = qd * bW[k];
        cross(z, u, t);  // z = R_b axis rotates with the body
        cross(bV, s.W[p], rb);  // V_b = V_p + W_p x r_b
        for (int k = 0; k < 3; k++) { N[k] += t[k]; F[k] += rb[k]; s.rb[b][k] = rb[k]; }
        s.gq[c_qadr[b]] = dot3(z, N);
      } else {  // the root: V_1 = qvel[0:3], W_1 = R_1 qvel[3:6]; X_1 = qpos[0:3], Q_1 = normalize(qpos[3:7])
        float l[3];
        qrot_inv(s.Q[1], bW, l);
        for (int k = 0; k < 3; k++) { s.gv[k] = bV[k]; s.gv[3 + k] = l[k]; s.gq[k] = F[k]; }
        cross(s.W[1], bW, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        const float n0[4] = {0.f, N[0], N[1], N[2]}, *u4 = s.Q[1], *q = s.qpos + 3;
        float a[4];
        qmul(n0, u4, a);  // dL/dQ_1 (tangential) = 2 [0; N] Q_1, plus the direct cotangents of Q_1
        for (int k = 0; k < 4; k++) a[k] = 2.f * a[k] + gxquat[row * 4 + k] + gqn[(size_t)w * NQ + 3 + k];
        const float nq = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        const float ua = u4[0] * a[0] + u4[1] * a[1] + u4[2] * a[2] + u4[3] * a[3];
        for (int k = 0; k < 4; k++) s.gq[3 + k] = (a[k] - u4[k] * ua) / nq;  // normalize's VJP
      }
      for (int k = 0; k < 3; k++) { s.bW[b][k] = bW[k]; s.bV[b][k] = bV[k]; s.F[b][k] = F[k]; s.N[b][k] = N[k]; }
    }
    __syncwarp();
  }
// @section capbox_coop
#if CB_COOP_ON
// (g1_engine.model_hooks.CAPBOX_COOP_DEV) the batch's box contacts whose VJP adj_contact_one deferred (mine: this
// lane's contact (pair, slot), its record in cw[12..18]): their pose cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void cb_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw) {
  unsigned m = __ballot_sync(0xffffffffu, mine);
  const unsigned wide = __ballot_sync(0xffffffffu, mine && CB_COOP_WIDE(pair, slot));
#pragma unroll 1
  while (m) {
    unsigned gs = 0xFFFFFFFFu, done = 0u;  // group k (lanes 8k..8k+7) -> its contact's lane in bits 8k..8k+7 (0xFF: none)
    int used = 0;
#pragma unroll 1
    while (m) {  // (uniform: the ballots' bits)
      const int c = __ffs(m) - 1, need = (wide >> c) & 1u ? 2 : 1;
      if (used + need > 4) break;
      for (int t = 0; t < need; t++, used++) gs = (gs & ~(0xFFu << (8 * used))) | ((unsigned)c << (8 * used));
      m &= m - 1u;
      done |= 1u << c;
    }
    const int gk = lane >> 3, src = (gs >> (8 * gk)) & 0xFFu;
    const bool has = src != 0xFF;
    const int sc = has ? src : 0;
    const bool w = (wide >> sc) & 1u;
    const int first = gk > 0 && has && (int)((gs >> (8 * (gk - 1))) & 0xFFu) == src ? gk - 1 : gk, sub = lane - 8 * first;
    const int pr = __shfl_sync(0xffffffffu, pair, sc), sl = __shfl_sync(0xffffffffu, slot, sc);
    float rec[7];
#pragma unroll
    for (int k = 0; k < 7; k++) rec[k] = __shfl_sync(0xffffffffu, cw[12 + k], sc);
    float g = 0.f;
    if (has && sub < (w ? 12 : 6)) g = cb_coop_dir(s.gx, s.gq, pr, sl, w ? sub : 6 + sub, rec);
    const bool me = (done >> lane) & 1u, mw = (wide >> lane) & 1u;
    int base = 0;  // this contact lane's first group
    for (int k = 3; k >= 0; k--)
      if ((int)((gs >> (8 * k)) & 0xFFu) == lane) base = 8 * k;
    float gb[12];
#pragma unroll
    for (int k = 0; k < 12; k++) {
      const int sk = mw ? base + k : base + k - 6;
      const float x = __shfl_sync(0xffffffffu, g, sk < 0 ? 0 : (sk > 31 ? 31 : sk));
      gb[k] = mw || k >= 6 ? x : 0.f;
    }
    if (me) {  // adj_contact_one's geom_to_body_vjp
      const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
      float fg[12];
      for (int t = 0; t < 12; t++) fg[t] = 0.f;
      if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);
      geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
      for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
    }
  }
}
#endif

// @section tree_coop
#if CB_COOP_ON
// (g1_engine.model_hooks.TREE_COOP_DEV) the batch's box contacts whose VJP adj_contact_one deferred (mine: this lane's
// contact (pair, slot), its record in cw[12..18]): their pose cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void cb_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw) {
  const unsigned m = __ballot_sync(0xffffffffu, mine);
  if (!m) return;  // (uniform)
  const unsigned wide = CB_COOP_ANY_WIDE ? __ballot_sync(0xffffffffu, mine && CB_COOP_WIDE(pair, slot)) : 0u;
  const unsigned below = (1u << lane) - 1u;
  const int nu = __popc(m) + __popc(wide), nt = 6 * nu;  // units, jobs
  const int u0 = __popc(m & below) + __popc(wide & below);  // this lane's contact's first unit
  const bool mw = (wide >> lane) & 1u;
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += 32) {  // (uniform)
    const int t = i0 + lane, u = t < nt ? t / 6 : 0, j6 = t - 6 * u;
    int c = 0;  // the contact lane of unit u: the last lane c with units(lanes < c) <= u
#if __CUDA_ARCH__ >= 700
    if (!wide) {
      c = __fns(m, 0, u + 1);
    } else
#endif
    {
#pragma unroll
      for (int b = 16; b; b >>= 1) {
        const unsigned lt = (1u << (c + b)) - 1u;
        if (__popc(m & lt) + __popc(wide & lt) <= u) c += b;
      }
    }
    const int half = u - __popc(m & ((1u << c) - 1u)) - __popc(wide & ((1u << c) - 1u));
    const bool w = (wide >> c) & 1u;
    const int pr = __shfl_sync(0xffffffffu, pair, c), sl = __shfl_sync(0xffffffffu, slot, c);
    float rec[7];
#pragma unroll
    for (int k = 0; k < 7; k++) rec[k] = __shfl_sync(0xffffffffu, cw[12 + k], c);
    float g = 0.f;
    if (t < nt) g = cb_coop_dir(s.gx, s.gq, pr, sl, (w ? 6 * half : 6) + j6, rec);
#pragma unroll
    for (int k = CB_COOP_ANY_WIDE ? 0 : 6; k < 12; k++) {  // direction k of this lane's contact: job 6 u0 + its index
      const int sk = 6 * u0 + (mw ? k : k - 6) - i0;
      const float x = __shfl_sync(0xffffffffu, g, sk & 31);
      if (mine && (mw || k >= 6) && sk >= 0 && sk < 32) gb[k] = x;
    }
  }
  if (mine) {  // adj_contact_one's geom_to_body_vjp, once
    const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
    float fg[12];
    for (int t = 0; t < 12; t++) fg[t] = 0.f;
    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);  // (a terrain contact: gb[0..5] 0)
    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
    for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
  }
}
#endif

