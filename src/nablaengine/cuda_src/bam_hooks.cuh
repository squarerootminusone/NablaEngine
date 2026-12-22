// @section pre_block
#if DK_BAM
  // BAM (bam_hooks): this substep's voltage scale and friction budget from the previous solve's torques
  float bsc;
  {
    float st = 0.f;
    for (int i = lane; i < NV; i += 32) if (i >= 6) st += fabsf(s.btau[i]);
    st = warp_sum(st);
    bsc = fmaxf(s.bvin - s.bdrop * st, BAM_VIN_MIN) * (1.f / BAM_VIN_NOM);
    for (int i = lane; i < NV; i += 32) s.bfl[i] = i >= 6 ? bam_budget(s.btau[i], s.bext[i], s.qvel[i]) : 0.f;
    if (rec) {  // tape: the scale and the torques the budget came from (then the servo forces, below)
      if (lane == 0) __stcs(rec + OFF_BAM, bsc);
      for (int i = lane; i < NV; i += 32) { __stcs(rec + OFF_BAM + 1 + i, s.btau[i]); __stcs(rec + OFF_BAM + 1 + NV + i, s.bext[i]); }
      for (int j = 1 + 4 * NV + lane; j < BAM_TAPE_WORDS; j += 32) __stcs(rec + OFF_BAM + j, 0.f);  // (the padding)
    }
    __syncwarp();
  }
#endif
// @section adj_rows
#if DK_BAM
  {  // BAM (bam_hooks): each friction row's piece at the recorded solution: D and D b on its quadratic piece, else the
     // sign of its force +-F (x = a_i + b v_i: force +F for x < 0, -F for x > 0)
    const unsigned below_b = (1u << lane) - 1u;
    int nf = 0;
    for (int i0 = 0; i0 < NV; i0 += 32) {
      const int i = i0 + lane;
      const bool on = i < NV && c_floss[i] > 0.f;
      const unsigned bal = __ballot_sync(0xffffffffu, on);
      if (on) {
        const int r = nf + __popc(bal & below_b);
        float ri[6];
        adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
        const bool quad = (s.zone[r >> 5] >> (r & 31)) & 1u;
        s.bD[i] = quad ? ri[4] : 0.f; s.bDb[i] = quad ? ri[4] * ri[1] : 0.f;
        s.bsg[i] = quad ? 0.f : (s.a[i] + ri[1] * s.v[i] > 0.f ? -1.f : 1.f);
      }
      nf += __popc(bal);
    }
    __syncwarp();
  }
#endif
// @section adj_end_new
    for (int k = 0; k < 4; k++) s.qbar[3 + k] -= 2.f * t[k];
  }
  __syncwarp();
#if DK_BAM
  {  // BAM (bam_hooks): the scale's and the friction budget's cotangents onto the substep's input torques, velocity
     // and the world's supply parameters; tau' = act - KD v and ext' = ... + d v - (friction row force) onto v
    float st = 0.f;
    for (int i = 6 + lane; i < NV; i += 32) st += fabsf(s.btau[i]);
    st = warp_sum(st);
    const float scb = warp_sum(bscb);
    const float g = s.bvin - s.bdrop * st > BAM_VIN_MIN ? scb * (1.f / BAM_VIN_NOM) : 0.f;
    if (lane == 0) { s.bgvin += g; s.bgdrop -= st * g; }
    for (int i = 6 + lane; i < NV; i += 32) {
      const float tb = s.btb[i], eb = s.beb[i];
      const float Fb = s.bsg[i] * (s.lam[i] - eb);  // the budget's cotangent: the row's force +-F, and -(that) in ext'
      float dt, de, dv;
      bam_budget_d(s.btau[i], s.bext[i], s.v[i], &dt, &de, &dv);
      s.vbar[i] += -BAM_KD * tb + (c_damp[i] + s.bDb[i]) * eb + Fb * dv;
      const float sg = s.btau[i] > 0.f ? 1.f : (s.btau[i] < 0.f ? -1.f : 0.f);
      s.btb[i] = -s.bdrop * sg * g + Fb * dt;
      s.beb[i] = Fb * de;
      s.bw1[i] = -eb;  // (the seed of the pass below)
    }
    for (int i = lane; i < NV; i += 32) { if (i < 6) s.bw1[i] = 0.f; s.bw2[i] = 0.f; }
    __syncwarp();
  }
  // ext' = M(q) a* - ... also depends on q through M: q bar += ext' bar . d(M a*)/dq, the sweeps' channel 2 (a seed ny
  // against d(M a~)/dq, no velocity, no gravity) run once more with a~ := a*, ny := -ext' bar and the lam channel off
  for (int i = lane; i < NV; i += 32) s.at[i] = s.a[i];
  __syncwarp();
  adj_tree_down_c2(s, s.bw1, lane);  // channel 2 alone: the poses are still the main pass's (Q, X persist)
  adj_tree_up_c2(s, s.bw1, lane);
  for (int i = lane; i < NV; i += 32) {
    if (i < 3) s.qbar[i] -= s.Pq[i];
    else if (i >= 6) s.qbar[i + 1] -= s.Pq[i];
    s.vbar[i] -= s.Pv[i];
  }
  if (lane == 0) {
    float g[4] = {0.f, s.Pq[3], s.Pq[4], s.Pq[5]}, t[4];
    qmul(s.q + 3, g, t);
    for (int k = 0; k < 4; k++) s.qbar[3 + k] -= 2.f * t[k];
  }
  __syncwarp();
#endif
}
// @section adj_c2
#if DK_BAM
// BAM (bam_hooks): the pass for ext's dependence on q as channel 2 alone: adj_tree_down / adj_tree_up / body_local_vjp with the lambda
// channel's seed zero drop to their channel-2 and pose terms (the channel-1 terms are products with exact zeros), and
// the poses Q, X are still those of the main pass's adj_poses (members outside the unions), so it is not run again.
// Same terms in the same order as the full sweeps with lam = 0 (rounding may differ by the compiler's contractions).
__device__ void body_local_vjp_c2(int b, const float* Q, const float* ipos, const float* AL2, const float* A2,
                                  const float* Wy, const float* Vy, float* bAL2, float* bA2, float* bWy, float* bVy,
                                  float* tb) {
  float c[3], qi[4], t[3], u[3];
  qrot(Q, ipos, c);
  qmul(Q, c_iquat + 4 * b, qi);
  const float* d = c_inert + 3 * b;
  const float m = c_mass[b];
  float IL2[3], IWy[3], F2[3], g[3], cb[3], tau[3];
  inert_mul(qi, d, AL2, IL2);
  inert_mul(qi, d, Wy, IWy);
  cross(AL2, c, t);
  for (int k = 0; k < 3; k++) F2[k] = m * (A2[k] + t[k]);
  cross(c, F2, u);
  for (int k = 0; k < 3; k++) { bVy[k] = F2[k]; bWy[k] = IL2[k] + u[k]; }
  cross(Wy, c, t);
  for (int k = 0; k < 3; k++) g[k] = m * (Vy[k] + t[k]);
  cross(c, g, t);
  for (int k = 0; k < 3; k++) { bA2[k] = g[k]; bAL2[k] = t[k] + IWy[k]; }
  cross(F2, Wy, t);
  cross(g, AL2, u);
  for (int k = 0; k < 3; k++) cb[k] = t[k] + u[k];
  cross(IL2, Wy, t);
  cross(AL2, IWy, u);
  for (int k = 0; k < 3; k++) tau[k] = t[k] - u[k];
  cross(c, cb, t);
  for (int k = 0; k < 3; k++) tb[k] = tau[k] + t[k];
}

__device__ __noinline__ void adj_tree_down_c2(Adj& s, const float* ny, int lane) {
  LANE_BOUND(lane);
  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;
  const int i = b >= 2 && b < NB ? c_dadr[b] : 0;
  float r[3];
  for (int k = 0; k < 3; k++) r[k] = b < NB ? s.X[b][k] - s.X[p][k] : 0.f;
  const float sa = s.at[i], sy = ny[i];
  for (int L = 1; L <= MAXD; L++) {
    if (d == L) {
      if (b >= 2) qrot(s.Q[b], c_axis + 3 * b, s.z[b]);
      adj_twist(b, s.Q[b], s.z[b], r, s.AL2[p], s.A2[p], s.at, sa, s.AL2[b], s.A2[b]);
      adj_twist(b, s.Q[b], s.z[b], r, s.Wy[p], s.Vy[p], ny, sy, s.Wy[b], s.Vy[b]);
    }
    __syncwarp();
  }
  if (b >= 1 && b < NB) {
    float ip[3];
    body_ipos(b, s.com, ip);
    body_local_vjp_c2(b, s.Q[b], ip, s.AL2[b], s.A2[b], s.Wy[b], s.Vy[b], s.bAL2[b], s.bA2[b], s.bWy[b], s.bVy[b], s.tb[b]);
    for (int k = 0; k < 3; k++) s.fb[b][k] = 0.f;
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
  __syncwarp();
}

__device__ __noinline__ void adj_tree_up_c2(Adj& s, const float* ny, int lane) {
  LANE_BOUND(lane);
  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;
  for (int L = MAXD; L >= 1; L--) {
    if (d == L) {
      float bAL2[3], bA2[3], bWy[3], bVy[3], F[3], N[3], t[3];
      for (int k = 0; k < 3; k++) {
        bAL2[k] = s.bAL2[b][k]; bA2[k] = s.bA2[b][k]; bWy[k] = s.bWy[b][k]; bVy[k] = s.bVy[b][k];
        F[k] = s.fb[b][k]; N[k] = s.tb[b][k];
      }
      for (int j = 0; j < c_nchild[b]; j++) {
        const int c = c_child[3 * b + j];
        float r[3];
        for (int k = 0; k < 3; k++) r[k] = s.X[c][k] - s.X[b][k];
        cross(r, s.bA2[c], t);
        for (int k = 0; k < 3; k++) { bAL2[k] += s.bAL2[c][k] + t[k]; bA2[k] += s.bA2[c][k]; }
        cross(r, s.bVy[c], t);
        for (int k = 0; k < 3; k++) { bWy[k] += s.bWy[c][k] + t[k]; bVy[k] += s.bVy[c][k]; }
        cross(r, s.fb[c], t);
        for (int k = 0; k < 3; k++) { F[k] += s.fb[c][k] - s.rb[c][k]; N[k] += s.tb[c][k] + t[k]; }
      }
      if (b >= 2) {
        const int i = c_dadr[b];
        const float* z = s.z[b];
        float zb[3], rb[3];
        for (int k = 0; k < 3; k++) zb[k] = s.at[i] * bAL2[k] + ny[i] * bWy[k];
        cross(bA2, s.AL2[p], rb);
        cross(bVy, s.Wy[p], t);
        for (int k = 0; k < 3; k++) rb[k] += t[k];
        cross(z, zb, t);
        for (int k = 0; k < 3; k++) { N[k] += t[k]; F[k] += rb[k]; s.rb[b][k] = rb[k]; }
        s.Pq[i] += dot3(z, N);
      } else {  // root: AL2_1 and Wy_1 rotate with the root
        float l[3];
        cross(s.AL2[1], bAL2, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        cross(s.Wy[1], bWy, t);
        for (int k = 0; k < 3; k++) N[k] += t[k];
        qrot_inv(s.Q[1], N, l);
        for (int k = 0; k < 3; k++) { s.Pq[k] += F[k]; s.Pq[3 + k] += l[k]; }
      }
      for (int k = 0; k < 3; k++) {
        s.bAL2[b][k] = bAL2[k]; s.bA2[b][k] = bA2[k]; s.bWy[b][k] = bWy[k]; s.bVy[b][k] = bVy[k];
        s.fb[b][k] = F[k]; s.tb[b][k] = N[k];
      }
    }
    __syncwarp();
  }
}
#endif

