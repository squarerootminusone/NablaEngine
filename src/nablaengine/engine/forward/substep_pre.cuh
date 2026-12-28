// one substep for the world in s (qpos, qvel, qacc warm start, com, fric set); ctrl: this world's NV-6 setpoints.
// Two halves (substep_pre: smooth dynamics, collision, Jacobians, rows; substep_post: Newton, implicitfast) so that they can
// also run as separate kernels with the state in global memory (engine_step_check.py --split).
// rec: this world's tape record of the substep (tape.py), or null (no tape); the same
// pointer goes to both halves. The record is written at five points: the input state (here), the actuator clamp mask,
// the contact table (end of substep_pre), the final zones with their Hessian factor L_H, and after the implicitfast
// solve L_Q, a*, a_adv and the header (substep_post). The forward results do not depend on rec.
// PHASE (the split forward with deferred pairs, host.py): 0 everything (k_substep, k_pre); 1 the kinematics and the
// collision only, the deferred pairs queued for k_ccd (k_pre_a; no tape); 2 everything, the collision's contacts read
// from the handoff instead (k_pre after k_ccd: the caller loads them; the smooth phase recomputed: the same bits, where
// handing k_pre_a's smooth state on was 2-4% faster but not bitwise k_substep's)
#if FEAT_WORLD_FORCES && PW_XFRC >= 0
// world_forces: the external wrench of body b (its xfrc slot; none: unchanged) on the body's RNE force about its origin:
// F -= f, N -= t + (R p) x f (f, t world frame, p body frame)
__device__ __forceinline__ void xfrc_apply(const float* pw, int b, const float* Q, float* F, float* N) {
  const int k = XFRC_SLOT(b);
  if (k < 0) return;
  const float* x = pw + (PW_XFRC >= 0 ? PW_XFRC : 0) + 9 * k;
  float e[3], u[3];
  qrot(Q, x + 6, e);
  cross(e, x, u);
  for (int i = 0; i < 3; i++) { F[i] -= x[i]; N[i] -= x[3 + i] + u[i]; }
}
#endif
#if HAS_DEFER
// k_pre: the contacts of k_pre_a and k_ccd from the world's Hand, read only here, after the smooth part, so that the
// smooth part can run while k_ccd still does (DK_LAUNCH)
template <class S>
__device__ __forceinline__ void load_contacts(S& s, int lane) {
  DK_WAIT_PREV();
  const auto& g = *s.hand;
  const int n = min(g.ncon, MAXCON);
  for (int c = lane; c < n; c += 32) {
    s.con_pair[c] = g.con_pair[c]; s.con_slot[c] = g.con_slot[c]; s.con_dim[c] = g.con_dim[c];
    s.con_mu[c] = g.con_mu[c];
#if HAS_TERRAIN
    s.con_elem[c] = g.con_elem[c];  // (forest_engine.terrain)
#if TERRAIN_HF_NATIVE
    s.con_aux[c] = g.con_aux[c];
#endif
#endif
  }
  if (lane == 0) {
    s.ncon = g.ncon; s.min_nu_bits = g.min_nu_bits; s.unsupported |= g.unsupported;
#if FEAT_CAPACITY_DIAG
    s.cap_xrows = g.cap_xrows;
#endif
  }
  __syncwarp();
}
#endif
#ifdef OFF_GPOSE
template <class S>
__device__ __forceinline__ void tape_gpose(const S& s, float* rec, int lane) {  // tape: the collision geoms' poses
  for (int i = lane; i < NGEOMC; i += 32) {
    for (int t = 0; t < 3; t++) __stcs(rec + OFF_GPOSE + 3 * i + t, s.gx[i][t]);
    for (int t = 0; t < 4; t++) __stcs(rec + OFF_GPOSE + 3 * NGEOMC + 4 * i + t, s.gq[i][t]);
  }
}
#endif
// @slot body_params_iw
template <int PHASE = 0, class S>
__device__ void substep_pre(S& s, const float* ctrl, int lane, float* rec) {
  const float h = c_misc[0];
  int b = lane, d = (b < NB) ? c_depth[b] : -1, p = (b < NB) ? c_parent[b] : 0;
  {
  if (rec) {  // tape: the substep's input state
    tape_put(rec + OFF_QPOS, s.qpos, NQ, NQ, lane);
    tape_put(rec + OFF_QVEL, s.qvel, NV, NV, lane);
  }
  if (lane == 0) {
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
#if FEAT_WORLD_FORCES && PW_GRAV >= 0
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -s.pw[(PW_GRAV >= 0 ? PW_GRAV : 0) + k]; }
#else
    for (int k = 0; k < 3; k++) { s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = 0.f; s.A[0][k] = -c_grav[k]; }  // gravity
#endif
    // as the world's acceleration: the trees with a hinge / slide root
    s.nefc = 0;  // s.unsupported accumulates over substeps; the caller clears it
    if (PHASE != 2) {  // (PHASE 2: load_contacts sets them)
      s.ncon = 0;
#if FEAT_CAPACITY_DIAG
      s.cap_xrows = 0;
#endif
      s.min_nu_bits = 0x7f800000;  // +inf
    }
  }
  if constexpr (PHASE != 1) {
    for (int i = lane; i < NV; i += 32) s.zero[i] = 0.f;
    for (int i = lane; i < NTRI; i += 32) s.M[i] = 0.f;
  }
  PROF_START();
  // The tree passes below read what they need from shared memory into registers before they store anything: the
  // compiler cannot tell a body's arrays from its parent's or children's (same arrays, variable indices), so a load
  // after a store would wait for it (one shared-memory latency per element). The arithmetic is unchanged
  for (int L = 1; L <= MAXD; L++) {  // kinematics and velocities (zero acceleration: RNE gives the bias forces)
    if (d == L) {
      if constexpr (PHASE == 1) {
        float Qp[4], Xp[3], Qb[4], Xb[3];
        for (int k = 0; k < 4; k++) Qp[k] = s.Q[p][k];
        for (int k = 0; k < 3; k++) Xp[k] = s.X[p][k];
#if NFIX
        if (c_fixb[b] >= 0) {
          for (int k = 0; k < 4; k++) Qp[k] = s.fixq[c_fixb[b]][k];
          for (int k = 0; k < 3; k++) Xp[k] = s.fixx[c_fixb[b]][k];
        }
#endif
        fwd_body_pos(b, Qp, Xp, s.qpos, Qb, Xb);
        for (int k = 0; k < 4; k++) s.Q[b][k] = Qb[k];
        for (int k = 0; k < 3; k++) s.X[b][k] = Xb[k];
      } else {
        float Qp[4], Xp[3], Wp[3], Vp[3], ALp[3], Ap[3], Qb[4], Xb[3], Wb[3], Vb[3], ALb[3], Ab[3];
        for (int k = 0; k < 4; k++) Qp[k] = s.Q[p][k];
        for (int k = 0; k < 3; k++) {
          Xp[k] = s.X[p][k]; Wp[k] = s.W[p][k]; Vp[k] = s.V[p][k]; ALp[k] = s.AL[p][k]; Ap[k] = s.A[p][k];
        }
#if NFIX
        if (c_fixb[b] >= 0) {  // a fixture's moving part: its parent frame is the fixture's placement (at rest)
          for (int k = 0; k < 4; k++) Qp[k] = s.fixq[c_fixb[b]][k];
          for (int k = 0; k < 3; k++) Xp[k] = s.fixx[c_fixb[b]][k];
        }
#endif
        fwd_body(b, Qp, Xp, Wp, Vp, ALp, Ap, s.qpos, s.qvel, s.zero, Qb, Xb, Wb, Vb, ALb, Ab);
        for (int k = 0; k < 4; k++) s.Q[b][k] = Qb[k];
        for (int k = 0; k < 3; k++) {
          s.X[b][k] = Xb[k]; s.W[b][k] = Wb[k]; s.V[b][k] = Vb[k]; s.AL[b][k] = ALb[k]; s.A[b][k] = Ab[k];
        }
      }
    }
    __syncwarp();
  }
  SUBPROF(14);
  }
  if constexpr (PHASE != 1) {  // (PHASE 1: kinematics and collision only)
  {
  const int rt = (b >= 1 && b < NB) ? c_root[b] : 1;  // the body's tree root, whose origin is the tree's point O
  const float O[3] = {s.X[rt][0], s.X[rt][1], s.X[rt][2]};
  if (b >= 1 && b < NB) {
    float ip[3], Qb[4], Xb[3], Wb[3], ALb[3], Ab[3], Fb[3], Nb[3], Jb[10];
    for (int k = 0; k < 4; k++) Qb[k] = s.Q[b][k];
    for (int k = 0; k < 3; k++) { Xb[k] = s.X[b][k]; Wb[k] = s.W[b][k]; ALb[k] = s.AL[b][k]; Ab[k] = s.A[b][k]; }
    body_ipos(b, s.com, ip);
    body_force(b, Qb, Wb, ALb, Ab, ip, Fb, Nb);
#if FEAT_WORLD_FORCES && PW_XFRC >= 0
    xfrc_apply(s.pw, b, Qb, Fb, Nb);
#endif
    body_inertia(b, Qb, Xb, O, ip, Jb);
    for (int k = 0; k < 3; k++) { s.F[b][k] = Fb[k]; s.N[b][k] = Nb[k]; }
    for (int k = 0; k < 10; k++) s.J[b][k] = Jb[k];
    if (JT_OF(b) != JFREE) {  // the joint's motion subspace about O into W, V (no longer needed), for the mass matrix and the
      float w[3], v[3];  // contact Jacobians
      dof_motion(b, 0, Qb, Xb, O, w, v);
      for (int k = 0; k < 3; k++) { s.W[b][k] = w[k]; s.V[b][k] = v[k]; }
    }
  }
  __syncwarp();
  SUBPROF(15);
  for (int L = MAXD - 1; L >= 1; L--) {
    if (d == L && c_nchild[b] > 0) {
      int nch = c_nchild[b];
      float Xb[3], Fb[3], Nb[3], Jb[10];
      for (int k = 0; k < 3; k++) { Xb[k] = s.X[b][k]; Fb[k] = s.F[b][k]; Nb[k] = s.N[b][k]; }
      for (int k = 0; k < 10; k++) Jb[k] = s.J[b][k];
      for (int i = 0; i < nch; i++) {
        int c = c_child[NCH * b + i];
        float Xc[3], Fc[3], Nc[3];
        for (int k = 0; k < 3; k++) { Xc[k] = s.X[c][k]; Fc[k] = s.F[c][k]; Nc[k] = s.N[c][k]; }
        accumulate(Xb, Xc, Fc, Nc, Fb, Nb);
        for (int k = 0; k < 10; k++) Jb[k] += s.J[c][k];
      }
      for (int k = 0; k < 3; k++) { s.F[b][k] = Fb[k]; s.N[b][k] = Nb[k]; }
      for (int k = 0; k < 10; k++) s.J[b][k] = Jb[k];
    }
    __syncwarp();
  }
  SUBPROF(16);
  if (b >= 1 && b < NB) torques(b, s.Q[b], s.F[b], s.N[b], s.qsm);  // qsm holds the bias for now
  float sw[3], sv[3], kw[3], kv[3], n[3], f[3];
  const float q1[4] = {s.Q[rt][0], s.Q[rt][1], s.Q[rt][2], s.Q[rt][3]};  // the root's rotation (its dofs' subspace)
  const bool rfree = b >= 1 && b < NB && JT_OF(rt) == JFREE;
  if (b >= 1 && b < NB && JT_OF(b) != JFREE) {
    int j = c_dadr[b], na = c_nanc[b], ad[12];
    float Jb[10], aw[12][3], av[12][3];
    for (int k = 0; k < 10; k++) Jb[k] = s.J[b][k];
    for (int k = 0; k < 3; k++) { sw[k] = s.W[b][k]; sv[k] = s.V[b][k]; }
#pragma unroll
    for (int a = 0; a < 12; a++)  // the hinge ancestors' motion subspaces, all loaded before the first store
      if (a < na) {
        int k = c_anc[12 * b + a];
        ad[a] = c_dadr[k];
        for (int t = 0; t < 3; t++) { aw[a][t] = s.W[k][t]; av[a][t] = s.V[k][t]; }
      }
    apply_inertia(Jb, sw, sv, n, f);
    s.M[TRI(j, j)] = dot3(sw, n) + dot3(sv, f) + c_armature[j];
#pragma unroll
    for (int a = 0; a < 12; a++)
      if (a < na) s.M[TRI(j, ad[a])] = dot3(aw[a], n) + dot3(av[a], f);
    if (rfree) {
      const int r0 = c_dadr[rt];
      float R1[9];
      q2m_fma(q1, R1);
      for (int t = 0; t < 3; t++) {
        s.M[TRI(j, r0 + t)] = f[t];
        s.M[TRI(j, r0 + 3 + t)] = R1[t] * n[0] + R1[3 + t] * n[1] + R1[6 + t] * n[2];
      }
    }
  }
  if (b >= 1 && b < NB && JT_OF(b) == JFREE) {
    float J1[10];
    float R1[9];
    const int r0 = c_dadr[b];
    for (int k = 0; k < 10; k++) J1[k] = s.J[b][k];
    q2m_fma(q1, R1);
    for (int j = 0; j < 6; j++) {
      for (int k = 0; k < 3; k++) {
        sw[k] = j >= 3 ? R1[3 * k + j - 3] : 0.f;
        sv[k] = j < 3 && k == j ? 1.f : 0.f;
      }
      apply_inertia(J1, sw, sv, n, f);
      for (int i = 0; i <= j; i++) {
        for (int k = 0; k < 3; k++) {
          kw[k] = i >= 3 ? R1[3 * k + i - 3] : 0.f;
          kv[k] = i < 3 && k == i ? 1.f : 0.f;
        }
        s.M[TRI(r0 + j, r0 + i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? c_armature[r0 + j] : 0.f);
      }
    }
  }
  __syncwarp();
  SUBPROF(17);
  for (int i0 = 0; i0 < NV; i0 += 32) {  // qfrc_smooth = clamped actuator force - bias
    int i = i0 + lane;
    bool clamp = false;
    bool aclamp = false, uclamp = false;
    if (i < NV) {
      float act = 0.f;
      const int a = ACT_OF(i);
      if (a >= 0) {  // MuJoCo Warp's order: ctrl clamped to ctrlrange, gain ctrl + bias, actuator forcerange, then the
        // joint's actfrcrange
        float u = fminf(fmaxf(ctrl[a], c_ctrlr[2 * i]), c_ctrlr[2 * i + 1]);
        uclamp = u != ctrl[a];  // (the adjoint: no ctrl gradient)
        act = c_kp[i] * u - c_kq[i] * s.qpos[DQADR(i)] - c_kv[i] * s.qvel[i];
        aclamp = act <= -c_afrc[i] || act >= c_afrc[i];  // MuJoCo Warp: no implicit kv at the forcerange
        act = fminf(fmaxf(act, -c_afrc[i]), c_afrc[i]);
        clamp = aclamp || act <= -c_frclim[i] || act >= c_frclim[i];  // at the limit: MuJoCo Warp's actuator_lam test
        act = fminf(fmaxf(act, -c_frclim[i]), c_frclim[i]);
      }
      s.qsm[i] = act - c_damp[i] * s.qvel[i] - s.qsm[i];
    }
    {  // the dofs whose implicit kv is off (actuator force at its forcerange), for substep_post; tape: that mask and
       // the ctrl-clamp mask
      unsigned bal = __ballot_sync(0xffffffffu, aclamp), ubal = __ballot_sync(0xffffffffu, uclamp);
      if (lane == 0) s.kvoff[i0 >> 5] = bal;
      if (rec && lane == 0) {
        __stcs(rec + OFF_KVOFF + (i0 >> 5), __uint_as_float(bal));
        __stcs(rec + OFF_UCLAMP + (i0 >> 5), __uint_as_float(ubal));
      }
    }
    if (rec) {  // tape: the clamp mask (dof bits), stored rather than recomputed: the adjoint's FMA contraction of the
      unsigned bal = __ballot_sync(0xffffffffu, clamp);  // force could differ and flip a dof at the limit
      if (lane == 0) __stcs(rec + OFF_CLAMP + (i0 >> 5), __uint_as_float(bal));
    }
  }
  PROF(0);
  for (int i = lane; i < NV; i += 32) s.qacc0[i] = s.qsm[i];
  __syncwarp();
  CHOL_M_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);
  PROF(1);
  }

  }  // PHASE != 1

  {
  // collision
  if constexpr (PHASE == 2) {  // the contacts of k_pre_a and k_ccd, in canonical order
    __syncwarp();
    load_contacts(s, lane);
#ifdef OFF_SPOINT
    sort_contacts(s, lane, rec, s.hand->con_sp);
#else
    sort_contacts(s, lane);
#endif
  } else {
  geom_poses(s, lane);
  __syncwarp();
#ifdef OFF_GPOSE
  if (rec) tape_gpose(s, rec, lane);
#endif
  SUBPROF(26);
  {  // broad phase: the pairs whose bounding test passes (collide_pair's first test, here with a relative slack of 1e-5
     // so that it keeps every pair collide_pair keeps), in pair order into s.cand; then collide_pair on them, one per
     // lane (rather than 16 pairs per lane, most of them rejected and the narrow phases of the others diverging)
    static_assert(NPAIR < 65536, "candidate pairs as 16-bit indices");
    const unsigned lanes_below = (1u << lane) - 1u;
#if FLOOR_G >= 0
    float fn[3];  // the only plane's normal
    zaxis_rn(s.gq[FLOOR_G], fn);
#define FN fn
#else
#define FN nullptr
#endif
    int ncand = 0;
#if BROAD_GROUPS
    // first the pair groups (step.broad_groups: one geom against the bounding sphere of a body), the passing ones into
    // s.gcand; then their pairs in pair order, 32 groups at a time (lane j: the group's pairs at stream positions
    // exc_j .. inc_j - 1), with the per-pair test below
    int ngc = 0;
    for (int k = 0; k < (NGRP + 31) / 32; k++) {
      int gi = lane + 32 * k;
      bool keep = false;
      if (gi < NGRP) {
        const unsigned e = c_grp[gi];
        const int g1 = e & ((1u << GW_SHIFT) - 1u), b = (e >> GW_SHIFT) & 255u;
        float dif[3] = {RSUB(s.X[b][0], s.gx[g1][0]), RSUB(s.X[b][1], s.gx[g1][1]), RSUB(s.X[b][2], s.gx[g1][2])};
        if (e >> (GW_SHIFT + 8)) {
          float n[3];
          zaxis_rn(s.gq[g1], n);
          keep = dot3(dif, n) <= c_brad[b];
        } else {
          float rb = RADD(c_grbound[g1], c_brad[b]);
          keep = dot3(dif, dif) <= RFMA(RMUL(rb, rb), 1.f + 1e-5f, 1e-12f);
        }
      }
      unsigned bal = __ballot_sync(0xffffffffu, keep);
      if (keep) s.gcand[ngc + __popc(bal & lanes_below)] = (unsigned short)gi;
      ngc += __popc(bal);
    }
    __syncwarp();
    for (int j0 = 0; j0 < ngc; j0 += 32) {
      const int j = j0 + lane, gi = j < ngc ? s.gcand[j] : 0;
      const int first = j < ngc ? c_gstart[gi] : 0, cnt = j < ngc ? c_gstart[gi + 1] - first : 0;
      const int inc = warp_scan_inc(cnt, lane);
      const int total = __shfl_sync(0xffffffffu, inc, 31), exc = inc - cnt;
      for (int t0 = 0; t0 < total; t0 += 32) {
        const int t = t0 + lane;
        int lo = 0;  // the last lane whose stream start is <= t (exc ascending; the lanes past ngc start at total)
#pragma unroll
        for (int st = 16; st; st >>= 1) {
          int e = __shfl_sync(0xffffffffu, exc, (lo + st) & 31);
          if (lo + st < 32 && e <= t) lo += st;
        }
        const int pr = __shfl_sync(0xffffffffu, first, lo) + t - __shfl_sync(0xffffffffu, exc, lo);
        const bool keep = t < total && pair_bound(s, pr, FN);
        const unsigned bal = __ballot_sync(0xffffffffu, keep);
        const int at = ncand + __popc(bal & lanes_below);
        if (keep && at < NCAND) s.cand[at] = (unsigned short)pr;
        ncand += __popc(bal);
      }
    }
    if (ncand > NCAND) {  // candidates beyond capacity: their contacts are dropped
      if (lane == 0) s.unsupported |= 4;
      ncand = NCAND;
    }
#else
#pragma unroll 4
    for (int k = 0; k < (NPAIR + 31) / 32; k++) {
      int pr = lane + 32 * k;
      bool keep = pr < NPAIR && pair_bound(s, pr, FN);
      unsigned bal = __ballot_sync(0xffffffffu, keep);
      if (keep) s.cand[ncand + __popc(bal & lanes_below)] = (unsigned short)pr;
      ncand += __popc(bal);
    }
#endif
    __syncwarp();
    SUBPROF(29);
    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);
#if HAS_TERRAIN
    collide_terrain(s, lane);
#endif
#undef FN
  }
  __syncwarp();
  if constexpr (PHASE == 1) return;  // (k_pre_a: the caller hands the contacts and geom poses to k_ccd)
#if FEAT_FOOT_OFFSET
  foff_contacts(s, lane);  // (foot_offset)
#endif
  // the canonical contact order (pair, slot): the split forward's k_ccd appends in no fixed order, and the fused
  // forward's lanes reach add_contact in an order the compiled code decides (any change of it would permute the rows)
  sort_contacts(s, lane);
#ifdef OFF_SPOINT
  if constexpr (PHASE == 0) if (rec) { __syncwarp(); tape_spoint(s, rec, lane); }
#endif
  }  // PHASE != 2
  PROF(2);
  if (lane == 0 && s.ncon > MAXCON) s.unsupported |= 4;
  int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
#if HAS_TERRAIN
  terrain_sort_contacts(s, ncon, lane);
#endif
  {  // contact Jacobians: frame rows of J(body2, pos) - J(body1, pos) on the dofs on exactly one chain, packed in
     // ascending order. Lane l keeps the motion subspaces (w, v about O) of dofs l and l + 32, and the two bodies'
     // ancestor masks of contacts l, l + 32, .. (CPL of them; shuffled to all lanes per contact)
    static_assert(NV <= 64 && MAXCON <= MAXCON_CAP, "two dofs per lane; contact counts fit header width");
    float dw[2][3], dv[2][3], dO[2][3];
    int dbody[2];
    unsigned am1[CPL], am2[CPL];
#pragma unroll
    for (int h = 0; h < CPL; h++) {
      int c = lane + 32 * h, pr = c < ncon ? s.con_pair[c] : 0;
      am1[h] = c_ancmask[c_gbody[PG1(pr)]];
      am2[h] = c_ancmask[c_gbody[PG2(pr)]];
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
      int i = lane + 32 * h;
      dbody[h] = i < NV ? c_dofbody[i] : 0;
      const int db = dbody[h], dr = db >= 1 ? c_root[db] : 1;  // the dof's body and its tree root (point O)
      for (int t = 0; t < 3; t++) dO[h][t] = s.X[dr][t];
      if (db >= 1 && JT_OF(db) == JFREE) {
        const float qr[4] = {s.Q[db][0], s.Q[db][1], s.Q[db][2], s.Q[db][3]};
        dof_motion(db, i - c_dadr[db], qr, dO[h], dO[h], dw[h], dv[h]);
      } else if (db >= 1)
        for (int t = 0; t < 3; t++) { dw[h][t] = s.W[db][t]; dv[h][t] = s.V[db][t]; }
    }
    for (int c = 0; c < ncon; c++) {
      unsigned a1 = am1[0], a2 = am2[0];
#pragma unroll
      for (int h = 1; h < CPL; h++)
        if (c >> 5 == h) { a1 = am1[h]; a2 = am2[h]; }
      unsigned m1 = __shfl_sync(0xffffffffu, a1, c & 31);
      unsigned m2 = __shfl_sync(0xffffffffu, a2, c & 31);
      float pos[3], fr[9];
      for (int t = 0; t < 3; t++) pos[t] = s.con_pos[c][t];
      for (int t = 0; t < 9; t++) fr[t] = s.con_frame[c][t];
      int base = 0;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        int i = lane + 32 * h, bi = dbody[h];
        int in2 = (m2 >> bi) & 1, in1 = (m1 >> bi) & 1;
        bool on = i < NV && in1 != in2;
        unsigned bal = __ballot_sync(0xffffffffu, on);
        if (on) {
          int k = base + __popc(bal & ((1u << lane) - 1u));
          float r[3], u[3], jp[3];
          for (int t = 0; t < 3; t++) r[t] = pos[t] - dO[h][t];
          cross(dw[h], r, u);
          float sg = in2 ? 1.f : -1.f;
          for (int t = 0; t < 3; t++) jp[t] = sg * (dv[h][t] + u[t]);
          for (int dd = 0; dd < 3; dd++) s.con_J[c][dd][k] = dot3(fr + 3 * dd, jp);
#if HAS_CONDIM4  // the normal's angular row: sg (w_i . n), 0 for a slide
          s.con_J[c][3][k] = sg * dot3(fr, dw[h]);
#endif
#if HAS_CONDIM6  // the tangents' angular rows
          for (int dd = 1; dd < 3; dd++) s.con_J[c][3 + dd][k] = sg * dot3(fr + 3 * dd, dw[h]);
#endif
          s.con_dof[c][k] = (unsigned char)i;
        }
        base += __popc(bal);
      }
      if (lane == 0) s.con_nd[c] = base;
    }
#pragma unroll
    for (int h = 0; h < CPL; h++)
      if (lane + 32 * h < ncon) s.con_mask[lane + 32 * h] = support_mask(am1[h] ^ am2[h]);  // (the ballots' bits)
  }
  PROF(3);

  // constraint rows: dof frictionloss rows (dof order), active hinge limits (dof order), then per contact (contact order)
  // 4 pyramid rows (condim 3) or 1 normal row (condim 1); row indices from ballot prefix counts. First the dof rows'
  // (kind, dof, sign), one lane per dof
  const unsigned below = (1u << lane) - 1u;
  int ndof = 0;
  for (int i0 = 0; i0 < NV; i0 += 32) {
    int i = i0 + lane;
    bool on = i < NV && c_floss[i] > 0.f;
    unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) { int r = ndof + __popc(bal & below); s.efc_kind[r] = 0; s.efc_a[r] = i; s.efc_b[r] = 1; }
    ndof += __popc(bal);
  }
  for (int i0 = 0; i0 < NV; i0 += 32) {
    int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch
    float dmin, dmax;
    limit_dists(i, s.qpos[DQADR(i)], &dmin, &dmax);
    bool on = i0 + lane < NV && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f;  // (free dofs: c_jlim 0)
    unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      int r = ndof + __popc(bal & below);
      s.efc_kind[r] = 1; s.efc_a[r] = i; s.efc_b[r] = dmin < dmax ? 1 : -1;
    }
    ndof += __popc(bal);
  }
#if FEAT_CONNECT
  for (int e = lane; e < NEQR; e += 32) {  // the equality rows after the dof rows: joint
    const int r = ndof + e, c = (e - NEQJ) / 3;  // (kind 5), then 3 per connect (kind 6, efc_b the row)
    if (e < NEQJ) { s.efc_kind[r] = 5; s.efc_a[r] = e; s.efc_b[r] = 0; }
    else { s.efc_kind[r] = 6; s.efc_a[r] = c; s.efc_b[r] = e - NEQJ - 3 * c; }
  }
  ndof += NEQR;  // (jobs j in [ndof - NEQR, ndof): equality row j - ndof + NEQR; s.nefc_dof below: the dof rows only)
#elif FEAT_EQUALITY
  for (int e = lane; e < NEQR; e += 32) {  // the equality rows (kind 5) after the dof rows
    const int r = ndof + e;
    s.efc_kind[r] = 5; s.efc_a[r] = e; s.efc_b[r] = 0;
  }
  ndof += NEQR;  // (jobs j in [ndof - NEQR, ndof): equality j - ndof + NEQR; s.nefc_dof below: the dof rows only)
#endif
  con_jv(s, s.qvel, lane);  // contact J qvel for the contact rows' velocities (its __syncwarp also publishes the above)
#if OBJ_VEL
  for (int c = lane; c < ncon; c += 32)  // (forest_engine.terrain, OBJ_VEL) relative to the object slot's surface
    if (s.con_pair[c] >= NPAIR && s.con_elem[c] >= OBJ_E0) {
      const int e = s.con_elem[c] - OBJ_E0;
      float p[3], fr[9], u[3], A[3];
      for (int t = 0; t < 3; t++) p[t] = s.con_pos[c][t];
      for (int t = 0; t < 9; t++) fr[t] = s.con_frame[c][t];
      obj_point_motion(e, p, fr, u, A);
      for (int d = 0; d < 3; d++) s.con_dot[c][d] -= dot3(fr + 3 * d, u);
#if HAS_CONDIM4
      s.con_dot[c][3] -= dot3(fr, obj_vel(e) + 3);
#endif
    }
  __syncwarp();
#endif
  // then one lane per job, a dof row (job j < ndof) or a contact (c = j - ndof): impedance, D and aref of its rows;
  // contact c's first row is ndof + c + 3 * (the number of condim-3 contacts before c)
  int ntri = 0, nquad = 0;
#if HAS_CONDIM6
  int nroll = 0;  // (condim-6 contacts)
#endif
  for (int j0 = 0; j0 < ndof + ncon; j0 += 32) {
    int j = j0 + lane, c = j - ndof;
    bool con = c >= 0 && c < ncon, tri = con && s.con_dim[c] >= 3;
    unsigned b3 = __ballot_sync(0xffffffffu, tri);
    int r0 = ndof + c + 3 * (ntri + __popc(b3 & below));
    ntri += __popc(b3);
#if HAS_CONDIM6  // condim 6: the rolling rows after its condim-4 rows
    const unsigned b6 = __ballot_sync(0xffffffffu, con && PROLL(s.con_pair[c]));
#endif
#if HAS_CONDIM4  // condim 4: two more rows (after its 4 pyramid rows)
    const bool quad = con && s.con_dim[c] == 4;
    const unsigned b4 = __ballot_sync(0xffffffffu, quad);
    r0 += 2 * (nquad + __popc(b4 & below)) ROLL_SKIP(nroll, b6);
    nquad += __popc(b4);
#endif
#if HAS_CONDIM6
    nroll += __popc(b6);
#endif
    if (j < ndof + ncon) {
      const float *sref, *simp;
#if FEAT_WORLD_PARAMS
#if FEAT_FLOSS_IMP
      float iw, pos = 0.f, mu = 0.f, fsi[5], fli[5];
#else
      float iw, pos = 0.f, mu = 0.f, fsi[5];
#endif
#else
      float iw, pos = 0.f, mu = 0.f;
#endif
      int i = 0;
#if FEAT_CONNECT
      const bool eqr = !con && j >= ndof - NEQR;  // an equality row
      float eqvel = 0.f, eqpos = 0.f, eqjd = 0.f;
      if (eqr) {
        const int e = j - (ndof - NEQR);
        if (e < NEQJ) {  // joint
          pos = eq_pos(s.qpos, e); eqpos = pos;
          eqvel = eq_jv(s.qpos, e, s.qvel);
          iw = eq_invw(e);
          sref = c_eqsolref + 2 * e; simp = c_eqsolimp + 5 * e;
        } else {  // connect c's row r: J row r into ec_J, the impedance at |pos|
          const int c = (e - NEQJ) / 3, r = e - NEQJ - 3 * c;
          float p3[3], v3[3], jd3[3];
          ec_eval<float>(c, s.Q, s.X, s.qvel, p3, v3, jd3, ec_J(s) + (3 * c + r) * KEQC, r);
#if FEAT_WELD
          float o3[3];
          ew_other<float>(c, s.Q, s.X, o3);
          pos = ew_norm(p3, o3);  // (a weld: over all six)
#else
          pos = __fsqrt_rn(RFMA(p3[2], p3[2], RFMA(p3[1], p3[1], RMUL(p3[0], p3[0]))));
#endif
          eqpos = p3[r]; eqvel = v3[r]; eqjd = jd3[r];
          iw = c_ecinvw[c];
          sref = c_ecsolref + 2 * c; simp = c_ecsolimp + 5 * c;
        }
      } else
#elif FEAT_EQUALITY
      const bool eqr = !con && j >= ndof - NEQR;  // an equality row
      float eqvel = 0.f;
      if (eqr) {
        const int e = j - (ndof - NEQR);
        pos = eq_pos(s.qpos, e);
        eqvel = eq_jv(s.qpos, e, s.qvel);
        iw = eq_invw(e);
        sref = c_eqsolref + 2 * e; simp = c_eqsolimp + 5 * e;
      } else
#endif
      if (!con) {  // dof row j: frictionloss (at 0) or limit
        i = s.efc_a[j];
        bool fl = s.efc_kind[j] == 0;
        float dmin, dmax;
        limit_dists(i, s.qpos[DQADR(i)], &dmin, &dmax);
        iw = c_dinvw[i];
        pos = fl ? 0.f : fminf(dmin, dmax);
        sref = fl ? c_dsolref : c_jsolref; simp = fl ? c_dsolimp : c_jsolimp;
      } else {
        int pr = s.con_pair[c];
        mu = s.con_mu[c];
        iw = contact_invw(pr, mu);
        pos = s.con_dist[c]; sref = PSOLREF(pr); simp = PSOLIMP(pr);
#if FEAT_WORLD_PARAMS
        if (PFOOT(pr)) {  // the world's foot-pair impedance (world_params)
          if (PW_SOLREF >= 0) sref = s.pw + (PW_SOLREF >= 0 ? PW_SOLREF : 0);
          if (PW_SOLIMP >= 0) {
            for (int k = 0; k < 4; k++) fsi[k] = s.pw[(PW_SOLIMP >= 0 ? PW_SOLIMP : 0) + k];
            fsi[4] = PSOLIMP(pr)[4];
            simp = fsi;
          }
        }
#endif
      }
#if FEAT_FLOSS_IMP
      if (!con && s.efc_kind[j] == 0) {  // a frictionloss row: the world's impedance (forest_engine.floss)
        if (PW_FSREF >= 0) sref = s.pw + (PW_FSREF >= 0 ? PW_FSREF : 0);
        if (PW_FSIMP >= 0) {
          for (int q = 0; q < 4; q++) fli[q] = s.pw[(PW_FSIMP >= 0 ? PW_FSIMP : 0) + q];
          fli[4] = simp[4];
          simp = fli;
        }
      }
#endif
#if OBJ_MAT || TER_MAT
      float omsi[5];  // (forest_engine.terrain, OBJ_MAT / TER_MAT) an overriding material's impedance
      if (con) {
        const float* em;
        if (el_mat(s.con_pair[c], s.con_elem[c], &em) == 2) {
          for (int t = 0; t < 4; t++) omsi[t] = em[3 + t];
          omsi[4] = simp[4];
          sref = em + 1;
          simp = omsi;
        }
      }
#endif
      float k, bb, imp;
      kbimp(sref, simp, pos, h, &k, &bb, &imp);
      float D = efc_D(iw, imp);
#if OBJ_VEL
      if (con && s.con_pair[c] >= NPAIR && s.con_elem[c] >= OBJ_E0 && bb != 0.f) {  // (OBJ_VEL) the slot's acceleration
        const int e = s.con_elem[c] - OBJ_E0;
        float p[3], fr[9], u[3], A[3];
        for (int t = 0; t < 3; t++) p[t] = s.con_pos[c][t];
        for (int t = 0; t < 9; t++) fr[t] = s.con_frame[c][t];
        obj_point_motion(e, p, fr, u, A);
        for (int d = 0; d < 3; d++) s.con_dot[c][d] -= dot3(fr + 3 * d, A) / bb;
#if HAS_CONDIM4
        s.con_dot[c][3] -= dot3(fr, obj_vel(e) + 12) / bb;
#endif
      }
#endif
      if (!con) {
#if FEAT_CONNECT
        s.efc_D[j] = D; s.efc_aref[j] = eqr ? -k * imp * eqpos - bb * eqvel - eqjd
                                            : -k * imp * pos - bb * (s.efc_b[j] * s.qvel[i]);
#elif FEAT_EQUALITY
        s.efc_D[j] = D; s.efc_aref[j] = -k * imp * pos - bb * (eqr ? eqvel : s.efc_b[j] * s.qvel[i]);
#else
        s.efc_D[j] = D; s.efc_aref[j] = -k * imp * pos - bb * (s.efc_b[j] * s.qvel[i]);
#endif
      } else {
        int nr = max(0, min(tri ? (HAS_CONDIM4 && s.con_dim[c] == 4 ? 6 ROLL_NR(s.con_pair[c]) : 4) : 1, NEFC - r0));  // rows beyond NEFC: dropped
        s.con_row[c] = r0; s.con_nrow[c] = nr;
#pragma unroll
        for (int t = 0; t < 2 * CD - 2; t++) {
          if (t >= nr) break;
          float sg = (t & 1) ? -1.f : 1.f;
          float vel = tri ? s.con_dot[c][0] + sg * mu * s.con_dot[c][1 + (t >> 1)] : s.con_dot[c][0];
#if HAS_CONDIM4
          if (t >= 4) vel = s.con_dot[c][0] + sg * PMUS(s.con_pair[c]) * s.con_dot[c][3];
#endif
#if HAS_CONDIM6
          if (t >= 6) vel = s.con_dot[c][0] + sg * PMUR(s.con_pair[c]) * s.con_dot[c][1 + (t >> 1)];
#endif
          s.efc_kind[r0 + t] = tri ? 2 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = D; s.efc_aref[r0 + t] = -k * imp * pos - bb * vel;
        }
      }
    }
  }
  if (lane == 0) {
    int need = ndof + ncon + 3 * ntri + 2 * nquad;
#if HAS_CONDIM6
    need += ROLL_ROWS * nroll;
#endif
    if (need > NEFC) s.unsupported |= 16;  // constraint rows beyond capacity are dropped
#if FEAT_CAPACITY_DIAG
    s.cap_con = max(s.cap_con, s.ncon);
    s.cap_rows = max(s.cap_rows, need + s.cap_xrows);
#endif
    s.nefc = min(need, NEFC);
#if FEAT_EQUALITY
    s.nefc_dof = ndof - NEQR;  // dof rows (frictionloss, limits) come first, then the equality rows, then the contacts
#else
    s.nefc_dof = ndof;  // dof rows (frictionloss, limits) come first; contact rows follow
#endif
  }
  PROF(4);
  if (rec)  // tape: the contact table in contact (= row) order, one entry pair | slot << 16 per word
    for (int i = lane; i < MAXCON; i += 32) {
      unsigned e = i < ncon ? (unsigned)s.con_pair[i] | (unsigned)s.con_slot[i] << 16 : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e));
    }
#if HAS_TERRAIN
  if (rec)  // tape (terrain): the contacts' terrain elements, 16 bits each
    for (int i = lane; i < (MAXCON + 1) / 2; i += 32) {
      const unsigned x0 = 2 * i < ncon ? (unsigned)s.con_elem[2 * i] : 0u;
      const unsigned x1 = 2 * i + 1 < ncon ? (unsigned)s.con_elem[2 * i + 1] : 0u;
      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));
    }
#if TERRAIN_HF_NATIVE
  if (rec)  // tape (native heightfields): the contacts' candidate ids
    for (int i = lane; i < MAXCON; i += 32) __stcs(rec + OFF_TAUX + i, __uint_as_float(i < ncon ? s.con_aux[i] : 0u));
#endif
#endif
#if FEAT_NOSLIP
  if (rec) {  // tape (forest_engine.noslip): each contact's position, frame and its rows' D
    __syncwarp();
    for (int i = lane; i < MAXCON; i += 32) {
      float* o = rec + OFF_NSCON + NS_CON_WORDS * i;
      const bool v = i < ncon;
      for (int t = 0; t < 3; t++) __stcs(o + t, v ? s.con_pos[i][t] : 0.f);
      for (int t = 0; t < 9; t++) __stcs(o + 3 + t, v ? s.con_frame[i][t] : 0.f);
      __stcs(o + 12, v && s.con_nrow[i] > 0 ? s.efc_D[s.con_row[i]] : 0.f);
    }
  }
#endif
  }  // warp 1 (or the only warp)
}

