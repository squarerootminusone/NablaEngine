

// A5 / A6 of contact c of the tape's table, (pair, slot) with the zone bits of its rows (bit e: row e on its quadratic
// zone), on its own lane: the replay (adj_pair_geom: dist, pos, frame bitwise the forward's), the rows' impedance with
// the forward's expressions (substep_pre: mu = the world's foot friction on a foot pair, the pyramid invweight for
// condim 3, kbimp_d / efc_D_d), the contact point's motions V_v, V_a, V_lam = sum over the support dofs of
// s_i col_i (v_i, a*_i, lam_i) and their angular parts Om_* = sum over the rotational ones of s_i z_i (.)_i (support:
// the dofs on exactly one of the two chains, s_i = +1 on body 2's; col_i = z_i x (p - x_i), x_i the origin of the dof's
// body, X_1 for the root rotations; e_k for the root translations), contact_psi_vjp, p bar = contact_pbar_motion, the
// primitive's VJP (adj_pair_geom with the cotangents) and geom_to_body_vjp of both geoms (the floor takes none). Writes
// cs[CS_N] (the lane's registers): W_v, W_a, W_lam, p, the geometry's (f bar, tau bar) of body 1 and of body 2.
// Returns the replayed distance. dbg (-DDK_ADJ_DEBUG, may be null): the contact's debug entries
// @slot noslip_psi
// @slot world_params_partials
// @slot surrogate_partials
// @slot body_params_contact
__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,
                                                 float* dbg) {
  const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2], dim = PDIM(pair);
  float d, p[3], fr[9], nu;
  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr);
  const float mu = PFOOT(pair) ? s.fric : PMU(pair);
  float ri[6];
  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);
  const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];
  float Vv[3] = {0.f, 0.f, 0.f}, Va[3] = {0.f, 0.f, 0.f}, Vl[3] = {0.f, 0.f, 0.f};
  float Ov[3] = {0.f, 0.f, 0.f}, Oa[3] = {0.f, 0.f, 0.f}, Ol[3] = {0.f, 0.f, 0.f};
  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2], sup = m1 ^ m2;  // body bits on exactly one chain
  // the support's dofs, body by body in ascending order (the forest engine): a free body's translations (columns e_k)
  // and rotations (z = R e_k about its origin), a hinge's (z x (p - x)), a slide's (column z, no angular part)
  unsigned hb = sup & ~1u;  // (bit 0: the world)
#pragma unroll 1
  while (hb) {
    const int bi = __ffs(hb) - 1;
    hb &= hb - 1u;
    const float sg = (m2 >> bi) & 1u ? 1.f : -1.f;
    const int jt = JT_OF(bi), d0 = c_dadr[bi];
    float r[3];
    for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
    // one rotational dof i with axis z (the free body's R e_k, a hinge's z): column z x r, angular part z
    auto rot_dof = [&](int i, const float* z) {
      const float vi = sg * s.v[i], ai = sg * s.a[i], li = sg * s.lam[i];
      float col[3];
      cross(z, r, col);
      for (int t = 0; t < 3; t++) {
        Vv[t] += vi * col[t]; Va[t] += ai * col[t]; Vl[t] += li * col[t];
        Ov[t] += vi * z[t]; Oa[t] += ai * z[t]; Ol[t] += li * z[t];
      }
    };
    if (jt == JFREE) {  // its translations, then rotation dofs 3, 4, 5 (unrolled: R e_k from constant e_k)
      for (int t = 0; t < 3; t++) { Vv[t] += sg * s.v[d0 + t]; Va[t] += sg * s.a[d0 + t]; Vl[t] += sg * s.lam[d0 + t]; }
#pragma unroll
      for (int e = 0; e < 3; e++) {
        const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
        float z[3];
        qrot(s.Q[bi], ek, z);
        rot_dof(d0 + 3 + e, z);
      }
    } else if (jt == JSLIDE) {
      const float vi = sg * s.v[d0], ai = sg * s.a[d0], li = sg * s.lam[d0], *z = s.z[bi];
      for (int t = 0; t < 3; t++) { Vv[t] += vi * z[t]; Va[t] += ai * z[t]; Vl[t] += li * z[t]; }
    } else {
      rot_dof(d0, s.z[bi]);
    }
  }
#if OBJ_VEL
  const int oe = pair >= NPAIR && (slot >> 8) >= OBJ_E0 ? (slot >> 8) - OBJ_E0 : -1;  // (OBJ_VEL) its slot
  if (oe >= 0) {  // (forest_engine.terrain, OBJ_VEL) relative to the slot's surface
    float u[3], A[3];
    obj_point_motion(oe, p, fr, u, A);
    const float* ov = obj_vel(oe);
    for (int t = 0; t < 3; t++) { Vv[t] -= u[t]; Ov[t] -= ov[3 + t]; Va[t] -= A[t]; Oa[t] -= ov[12 + t]; }
  }
#endif
  float Wv[3], Wa[3], Wl[3], cot[13], fg[12];  // cot = (d bar, p bar, frame bar): adj_contact_geom's cotangent
#if HAS_CONDIM4
  float AWv[3], AWa[3], AWl[3];
  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4, Ov, Oa, Ol,
                  dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);
#else
  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);
#endif
#if HAS_CONDIM6 && !defined(ELLIPTIC)
  if (PROLL(pair))  // condim 6: the rolling rows' terms added
    contact_roll_vjp(Vv, Va, Vl, Ov, Oa, Ol, fr, PMUR(pair), zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, AWv, AWa, AWl,
                     cot, cot + 4);
#endif
#if OBJ_VEL
  float og[24];  // (OBJ_VEL) the slot's motion cotangents (18), then the pose partials' contact parts (6)
#pragma unroll
  for (int t = 0; t < 24; t++) og[t] = 0.f;
  if (oe >= 0) {
    const float *ov = obj_vel(oe), *ob = dk_obj + 15 * oe;
    float rs[3], rd[3], r[3], x[3];
    obj_rot(ob, ov + 6, rs);
    obj_rot(ob, ov + 15, rd);
    for (int t = 0; t < 3; t++) r[t] = p[t] - ob[t];
    const float rn = dot3(fr, rs), dn = dot3(fr, rd), wn = dot3(fr, Wv), an = dot3(fr, Wa);
    for (int t = 0; t < 3; t++) cot[4 + t] += rn * Wv[t] + wn * rs[t] + dn * Wa[t] + an * rd[t];  // n bar
    float wt[3], at[3];
    for (int t = 0; t < 3; t++) { og[t] = Wv[t]; og[9 + t] = Wa[t]; wt[t] = Wv[t] - fr[t] * wn; at[t] = Wa[t] - fr[t] * an; }
    cross(r, Wv, og + 3);
    cross(r, Wa, og + 12);
#if HAS_CONDIM4
    for (int t = 0; t < 3; t++) { og[3 + t] += AWv[t]; og[12 + t] += AWa[t]; }
#endif
    for (int j = 0; j < 3; j++) {
      og[6 + j] = ob[3 + j] * wt[0] + ob[6 + j] * wt[1] + ob[9 + j] * wt[2];
      og[15 + j] = ob[3 + j] * at[0] + ob[6 + j] * at[1] + ob[9 + j] * at[2];
    }
    cross(rs, wt, x);  // the rotation partial's surface terms (og[21 ..] completed below)
    for (int t = 0; t < 3; t++) og[21 + t] = -x[t];
    cross(rd, at, x);
    for (int t = 0; t < 3; t++) og[21 + t] -= x[t];
  }
#endif
#if OBJ_MAT
  if (om_e >= 0 && zone)  // (OBJ_MAT) the slot material's partials (P sign)
    contact_param_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, mg
                      );
#endif
  cot[1] = cot[2] = cot[3] = 0.f;
  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);
  for (int t = 0; t < 12; t++) fg[t] = 0.f;
  // @slot contact_pre_prim
  if (zone
#if FEAT_SURROGATE
      || s.sur_mu > 0.f
#endif
      ) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents on their bodies
    float d2, p2[3], fr2[9], nu2, gb[12];
    // (NablaMimic 0024) ptxas/nvcc 12 codegen barrier before divergent adj_pair_geom VJP call (without it, converged
    // CCD crashed in heightfield scenes with an OOB SMEM read). Uses __activemask() because there is no cross-lane
    // data exchange here and replay_guard / contact_vjp can exit early per lane (a static pre-branch mask would deadlock).
    __syncwarp(__activemask());
    adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb);
    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);
    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
#if FEAT_FOOT_OFFSET
    if (fo_C != 0.f) {  // (foot_offset) the x term on the foot's pose
      const float r[3] = {p[0] - s.X[b2][0], p[1] - s.X[b2][1], p[2] - s.X[b2][2]};
      float u[3];
      cross(fo_aw, r, u);
      for (int t = 0; t < 3; t++) { fg[6 + t] -= fo_C * fo_aw[t]; fg[9 + t] += fo_C * u[t]; }
    }
#endif
  }
  for (int t = 0; t < 3; t++) {
    cs[t] = Wv[t]; cs[3 + t] = Wa[t]; cs[6 + t] = Wl[t]; cs[9 + t] = p[t];
  }
  for (int t = 0; t < 12; t++) cs[12 + t] = fg[t];
#if OBJ_VEL
  if (oe >= 0) {  // (OBJ_VEL) the slot pose's partials without the robot geom's terms
    const float *ov = obj_vel(oe), *ob = dk_obj + 15 * oe;
    float x[3], y[3], nb[3], r[3];
    cross(Wv, ov + 3, x);
    cross(Wa, ov + 12, y);
    for (int t = 0; t < 3; t++) { og[18 + t] = cot[1 + t] + x[t] + y[t]; r[t] = p[t] - ob[t]; }
    make_frame_vjp(fr, cot + 4, nb);
    cross(fr, nb, x);
    cross(r, cot + 1, y);
    for (int t = 0; t < 3; t++) og[21 + t] += x[t] + y[t];
  }
#pragma unroll
  for (int t = 0; t < 24; t++) cs[CS_OV + t] = og[t];  // (OBJ_VEL)
#endif
#if HAS_CONDIM4
  for (int t = 0; t < 3; t++) { cs[24 + t] = AWv[t]; cs[27 + t] = AWa[t]; cs[30 + t] = AWl[t]; }
#endif
#ifdef DK_ADJ_DEBUG
  if (dbg) {  // replay, cotangents, rows (x, kink, force) and the state groups' diagnostics (reference.adjoint_groups)
    dbg[DBG_CON_DIST + c] = d;
    dbg[DBG_CON_DIST_BAR + c] = cot[0];
    dbg[DBG_CON_BR + c] = (float)br;
    for (int t = 0; t < 3; t++) { dbg[DBG_CON_POS + 3 * c + t] = p[t]; dbg[DBG_CON_POS_BAR + 3 * c + t] = cot[1 + t]; }
    for (int t = 0; t < 9; t++) dbg[DBG_CON_FRAME_BAR + 9 * c + t] = cot[4 + t];
    float vf[3], af[3], F[3] = {0.f, 0.f, 0.f}, kink = DBG_NO_ROW;
    for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); }
    for (int e = 0; e < (dim == 3 ? 4 : 1); e++) {
      const int t = 1 + (e >> 1);
      const float sm = dim == 3 ? ((e & 1) ? -mu : mu) : 0.f;
      const float uv = vf[0] + sm * vf[t], ua = af[0] + sm * af[t], aref = -k * imp * d - b * uv, x = ua - aref;
      dbg[DBG_CON_X + 4 * c + e] = x;
      kink = fminf(kink, fabsf(x) / fmaxf(fabsf(ua) + fabsf(aref), 1e-30f));
      if ((zone >> e) & 1u)
        for (int q = 0; q < 3; q++) F[q] += -D * x * (fr[q] + sm * fr[3 * t + q]);
    }
    for (int q = 0; q < 3; q++) dbg[DBG_CON_FORCE + 3 * c + q] = F[q];
    dbg[DBG_CON_KINK + c] = kink;
    float basis = DBG_NO_ROW, sfree = DBG_NO_ROW, a1[3], a2[3], w[3];
    const int t1 = c_gtype[g1], t2 = c_gtype[g2];
    zaxis_rn(s.gq[g1], a1);
    zaxis_rn(s.gq[g2], a2);
    if (t1 != 0) basis = fabsf(fabsf(fr[1]) - 0.5f);  // self contact: make_frame's basis test on n_y
    else if (t2 == 2) {  // plane-capsule: the projected axis length beta against 0.5
      const float na = dot3(fr, a2);
      for (int q = 0; q < 3; q++) w[q] = a2[q] - fr[q] * na;
      basis = fabsf(sqrtf(dot3(w, w)) - 0.5f);
    }
    if (t1 == 2 && t2 == 2 && (br & ADJ_BR_FREE1) && (br & ADJ_BR_FREE2)) {
      cross(a1, a2, w);
      sfree = sqrtf(dot3(w, w));
    }
    dbg[DBG_CON_BASIS + c] = basis;
    dbg[DBG_CON_SIN_FREE + c] = sfree;
  }
#endif
  (void)nu;
  return d;
}

// A5 / A6, contacts: the collision geoms' world poses from the body poses (geom_poses of the forward,
// so the replay is bitwise its collision) and the root's rotation axes, then the tape's contacts in batches of 32 with
// one lane per contact (adj_contact_one into the lane's registers; row offsets as substep_pre: the limit rows first,
// then per contact 4 pyramid rows (condim 3) or 1, rows past NEFC dropped), and one lane per body that sums the batch
// in contact order, each contact's words broadcast from its lane by shuffles (no shared scratch, 3200 B per world;
// the body-1 words only for a self contact; the batch loops are uniform for the compiler, see below): for each contact
// whose support holds its dof, G_i = s_i (v_i W_v + a*_i W_a + lam_i W_lam), P_v,i += s_i col_i . W_v,
// f bar += z_i x G_i, tau bar += z_i x ((p - x_i) x G_i) (contact_dof_vjp; lane 1: the root translations and rotation
// dof 3, lanes 0 and 31: rotation dofs 4 and 5, handed to lane 1 after the batch), and the geometry's pose cotangents
// of its body. Adds to s.fb, s.tb (bodies) and s.Pv (dofs): a fixed order, independent of scheduling. DK_ADJ_STAGE 2:
// plane contacts only (records with self contacts set ADJ_ROWS_SKIPPED). DBG: the debug build's pass by source, which
// writes every contact's debug entries (also without a quadratic row) to dbg; production: <false> (see adj_limits)
#ifndef FEAT_ROOT_SPREAD
#define FEAT_ROOT_SPREAD 0
#endif
template <bool DBG>
__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {
  LANE_BOUND(lane);
  float* const dbg = DBG ? dbg_in : nullptr;
  (void)dbg;  // no debug entries without -DDK_ADJ_DEBUG
  // ncon through votes (uniform_int, step.py), and UNIFORM for the per-contact branches: the batch loops and the
  // shuffles in them are then uniform for the compiler (no divergence checks; see step.py UNIFORM). Without the votes
  // the shuffles cost 5% of k_adjoint (RTX 3090, at 6 worlds per SM)
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;
  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)
    const int b = c_gbody[g];
#if NFIX
    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.gx[g], s.gq[g]); continue; }
#endif
#if FEAT_SOLE
    geom_pose_sole(g, s.Q[b], s.X[b], s.gx[g], s.gq[g], s.pw[PW_SOLE]);  // (body_params)
#else
    geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);
#endif
  }
#ifdef DK_ADJ_DEBUG
  if (dbg) {
    for (int g = lane; g < NGEOMC; g += 32)
      for (int k = 0; k < 4; k++) {
        if (k < 3) dbg[DBG_GEOM_X + 3 * g + k] = s.gx[g][k];
        dbg[DBG_GEOM_Q + 4 * g + k] = s.gq[g][k];
      }
    for (int b = lane; b < NB; b += 32)
      for (int k = 0; k < 4; k++) {
        if (k < 3) dbg[DBG_BODY_X + 3 * b + k] = s.X[b][k];
        dbg[DBG_BODY_Q + 4 * b + k] = s.Q[b][k];
      }
  }
#endif
  __syncwarp();
  APROF_COUNT(APROF_COUNT_CONTACTS, ncon);
  APROF(APROF_CONTACT_SETUP);
  const unsigned below = (1u << lane) - 1u;
  const bool body = lane >= 1 && lane < NB;
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
  // (root_spread) the spare lanes 0, 31, 30, .. in pairs: rotation dofs 1, 2 of the free bodies ADJ_SPREAD_BODY(k)
  const int sx = lane == 0 ? 0 : (lane >= NB ? 32 - lane : 2 * ADJ_SPREAD_N);
  const bool rot = sx < 2 * ADJ_SPREAD_N;  // a helper lane
  const int rb = body ? lane : (rot ? ADJ_SPREAD_BODY(sx >> 1) : 1), jt = JT_OF(rb), di = c_dadr[rb];
  const bool own = body && ((ADJ_SPREAD >> rb) & 1u);  // a spread free body's lane: rotation dof 0
  const int e0 = rot ? 1 + (sx & 1) : 0, nr = rot || own ? 1 : 3;  // a free joint's first rotation dof, count
  float zl[3][3];  // the lane's rotation axes: a free body's R e_k (k = e0 ..), a hinge / slide's z
  for (int e = 0; e < 3; e++)
    for (int k = 0; k < 3; k++) zl[e][k] = 0.f;
  if ((body || rot) && jt == JFREE)
    for (int e = 0; e < nr; e++) {
      const int x = e0 + e;
      const float ek[3] = {x == 0 ? 1.f : 0.f, x == 1 ? 1.f : 0.f, x == 2 ? 1.f : 0.f};
      qrot(s.Q[rb], ek, zl[e]);
    }
  else if (body)
    for (int k = 0; k < 3; k++) zl[0][k] = s.z[rb][k];
#else
  const int rb = body ? lane : 1, jt = JT_OF(rb), di = c_dadr[rb];  // the lane's body, its joint and first dof
  float zl[3][3];  // the lane's rotation axes: a free body's R e_k, a hinge / slide's z
  for (int e = 0; e < 3; e++)
    for (int k = 0; k < 3; k++) zl[e][k] = 0.f;
  if (body && jt == JFREE)
    for (int e = 0; e < 3; e++) {
      const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
      qrot(s.Q[rb], ek, zl[e]);
    }
  else if (body)
    for (int k = 0; k < 3; k++) zl[0][k] = s.z[rb][k];
#endif
  int ntri = 0, nquad = 0;  // condim-3 / 4 contacts before the batch (condim 4: 6 rows)
#if HAS_CONDIM6
  int nroll = 0;  // condim-6 contacts before the batch
#endif
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane, nb = min(32, ncon - c0);
    const bool on = c < ncon;
    const unsigned e = on ? s.con[c] : 0u;
#if HAS_TERRAIN
    const unsigned x = on ? (s.telem[c >> 1] >> (16 * (c & 1))) & 0xFFFFu : 0u;  // (terrain: the element)
    const int pair = e & 0xFFFFu, slot = (int)(e >> 16 | x << 8), dim = on ? PDIM(pair) : 0;
#else
    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;
#endif
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);
    const int r0 = nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row
    ntri += __popc(b3);
#if HAS_CONDIM6  // (condim 6: the rolling rows after its condim-4 rows)
    const unsigned b6 = __ballot_sync(0xffffffffu, on && PROLL(pair));
#endif
#if HAS_CONDIM4  // (condim 4: two more rows, the spin rows, shift the later contacts' rows)
    const unsigned b4 = __ballot_sync(0xffffffffu, dim == 4);
    const int r0x = r0 + 2 * (nquad + __popc(b4 & below)) ROLL_SKIP(nroll, b6);
    nquad += __popc(b4);
#else
    const int r0x = r0;
#endif
#if HAS_CONDIM6
    nroll += __popc(b6);
#endif
    const bool use = on && DK_ADJ_CONTACTS && (DK_ADJ_STAGE >= 3 || c_gbody[PG1(pair)] == 0 || c_gbody[PG2(pair)] == 0)
                     && !PFROZEN(pair);  // (stage 2: a world geom on either side, e.g. a block on a box table)
    unsigned zone = 0u;
    if (use && r0x < NEFC) {
      const int nr = min(dim >= 3 ? (dim == 4 ? 6 ROLL_NR(pair) : 4) : 1, NEFC - r0x), w = r0x >> 5;
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
      zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);
    }
    bool bad = false;
    int cb = -1;  // body 1 | body 2 << 8 of a contact with a quadratic row, -1: nothing to add
    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles
#pragma unroll
    for (int k = 0; k < CS_N; k++) cw[k] = 0.f;
#if OBJ_MAT
    float mg[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // (OBJ_MAT) its slot material's partials
#endif
    if (use && (zone || dbg)) {  // a contact without a quadratic row adds nothing (MuJoCo Warp's _contact_any_active)
      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg) < 0.f);
      if (zone) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;
    }
    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);
    if (lane == 0) s.flags |= (skip ? (int)ADJ_ROWS_SKIPPED : 0) | (mis ? (int)ADJ_REPLAY_MISMATCH : 0);
    __syncwarp();
    APROF_COUNT(APROF_COUNT_CONTACTS_ACTIVE, __popc(__ballot_sync(0xffffffffu, cb >= 0)));
    APROF(APROF_CONTACT_ROWS);
// @slot terrain_mat_reduce
#if OBJ_VEL
    {  // (forest_engine.terrain, OBJ_VEL) the batch's object contacts' slot motion cotangents (after cb_coop)
      const int oe = cb >= 0 && pair >= NPAIR && (slot >> 8) >= OBJ_E0 ? (slot >> 8) - OBJ_E0 : -1;
      float g[18];
      const float t = dk_objt, tq = 0.5f * t * (t + c_misc[0]);  // d v_k / d a, d pos_k / d a
#pragma unroll
      for (int q = 0; q < 9; q++) { g[q] = cw[CS_OV + q]; g[9 + q] = cw[CS_OV + 9 + q] + t * cw[CS_OV + q]; }
      if (oe >= 0 && t > 0.f) {  // the slot's motion within the step through the contact geometry
        const float *ov = obj_vel(oe), *ob = dk_obj + 15 * oe, *X = s.X[c_gbody[PG2(pair)]];
        float xs[3], ts[3], r[3], u[3];
        for (int i = 0; i < 3; i++) { xs[i] = cw[CS_OV + 18 + i] - cw[18 + i]; r[i] = X[i] - ob[i]; }
        cross(r, cw + 18, u);
        for (int i = 0; i < 3; i++) ts[i] = cw[CS_OV + 21 + i] - cw[21 + i] - u[i];
        const float w0[3] = {ov[3] - t * ov[12], ov[4] - t * ov[13], ov[5] - t * ov[14]};  // the step's w
        const float ph[3] = {t * w0[0], t * w0[1], t * w0[2]}, th2 = dot3(ph, ph), th = sqrtf(th2);
        const float ca = th < 1e-3f ? 0.5f - th2 / 24.f : (1.f - cosf(th)) / th2;
        const float cb3 = th < 1e-3f ? 1.f / 6.f - th2 / 120.f : (th - sinf(th)) / (th2 * th);
        float a1[3], a2[3];
        cross(ph, ts, a1);
        cross(ph, a1, a2);
        for (int i = 0; i < 3; i++) {
          const float jt = ts[i] - ca * a1[i] + cb3 * a2[i];
          g[i] -= t * xs[i]; g[9 + i] -= tq * xs[i]; g[3 + i] -= t * jt; g[12 + i] -= tq * jt;
        }
      }
      unsigned om = __ballot_sync(0xffffffffu, oe >= 0);
      while (om) {  // slot by slot (uniform: om is the warp's)
        const int k = __shfl_sync(0xffffffffu, oe, __ffs(om) - 1);
        const bool mine = oe == k;
        om &= ~__ballot_sync(0xffffffffu, mine);
#pragma unroll
        for (int q = 0; q < 18; q++) {
          float sv = mine ? g[q] : 0.f;
          for (int o = 16; o > 0; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);
          if (lane == 0) s.ovbar[OBJ_VW * k + q] += sv;
        }
      }
    }
#endif
    float f[3] = {0.f, 0.f, 0.f}, t[3] = {0.f, 0.f, 0.f}, pt[3] = {0.f, 0.f, 0.f}, pv[3] = {0.f, 0.f, 0.f};
#pragma unroll 1
    for (int j = 0; j < nb; j++) {  // the batch in contact order
      const int cj = __shfl_sync(0xffffffffu, cb, j);
      if (UNIFORM(cj < 0)) continue;
      const int c1 = cj & 255, c2 = cj >> 8;
      float w[CS_N];
#pragma unroll
      for (int k = 0; k < 12; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
#if HAS_CONDIM4
#pragma unroll
      for (int k = 24; k < 33; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
#endif
      const unsigned i2 = (c_ancmask[c2] >> rb) & 1u, i1 = (c_ancmask[c1] >> rb) & 1u;
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
      if ((body || rot) && i1 != i2) {  // this lane's dofs in the support (contact_dof_vjp)
        const float sg = i2 ? 1.f : -1.f;
        const int nrot = jt == JFREE ? nr : 1, dr = jt == JFREE ? di + 3 + e0 : di;
#else
      if (body && i1 != i2) {  // this lane's dofs in the support (contact_dof_vjp)
        const float sg = i2 ? 1.f : -1.f;
        const int nrot = jt == JFREE ? 3 : 1, dr = jt == JFREE ? di + 3 : di;
#endif
        float wv[3], r[3];
        for (int k = 0; k < 3; k++) { wv[k] = w[k]; r[k] = w[9 + k] - s.X[rb][k]; }
        for (int e = 0; e < nrot; e++) {
          const float vi = sg * s.v[dr + e], ai = sg * s.a[dr + e], li = sg * s.lam[dr + e];
          const float* z = zl[e];
          float G[3], col[3], u[3], x[3], y[3];
          for (int k = 0; k < 3; k++) G[k] = vi * wv[k] + ai * w[3 + k] + li * w[6 + k];
          if (jt == JSLIDE) {  // column z: P_v, and z rotates with the body
            pv[0] += sg * dot3(z, wv);
            cross(z, G, u);
            for (int k = 0; k < 3; k++) t[k] += u[k];
            continue;
          }
          cross(z, r, col);
          pv[e] += sg * dot3(col, wv);
          cross(z, G, u);
          cross(r, G, x);
          cross(z, x, y);
          for (int k = 0; k < 3; k++) { f[k] += u[k]; t[k] += y[k]; }
#if HAS_CONDIM4  // the spin rows' angular column z: P_v += s z . AW_v, and z turns with its body: tbar += z x G_ang
          {
            float Ga[3];
            for (int k = 0; k < 3; k++) Ga[k] = vi * w[24 + k] + ai * w[27 + k] + li * w[30 + k];
            pv[e] += sg * (z[0] * w[24] + z[1] * w[25] + z[2] * w[26]);
            cross(z, Ga, u);
            for (int k = 0; k < 3; k++) t[k] += u[k];
          }
#endif
        }
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
        if (jt == JFREE && body)
          for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the free body's translations: columns e_k, no pose term
#else
        if (jt == JFREE)
          for (int k = 0; k < 3; k++) pt[k] += sg * wv[k];  // the free body's translations: columns e_k, no pose term
#endif
      }
      if (UNIFORM(c1 != 0)) {  // the floor, body 0, takes no pose cotangent
#pragma unroll
        for (int k = 12; k < 18; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
        if (body && rb == c1)
          for (int k = 0; k < 3; k++) { f[k] += w[12 + k]; t[k] += w[15 + k]; }
      }
#pragma unroll
      for (int k = 18; k < 24; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
      if (body && rb == c2)
        for (int k = 0; k < 3; k++) { f[k] += w[18 + k]; t[k] += w[21 + k]; }
    }
#if FEAT_ROOT_SPREAD && DK_ADJ_SPREAD
    {  // (root_spread) a spread free body's lane adds its helpers' f bar, tau bar (lanes l1: dof 1, l2: dof 2)
      const int k = __popc(ADJ_SPREAD & ((1u << lane) - 1u));
      const int l1 = own ? (k == 0 ? 0 : 32 - 2 * k) : lane, l2 = own ? 31 - 2 * k : lane;
      float o1[6], o2[6];
      for (int q = 0; q < 3; q++) {
        o1[q] = __shfl_sync(0xffffffffu, f[q], l1); o1[3 + q] = __shfl_sync(0xffffffffu, t[q], l1);
        o2[q] = __shfl_sync(0xffffffffu, f[q], l2); o2[3 + q] = __shfl_sync(0xffffffffu, t[q], l2);
      }
      if (own)
        for (int q = 0; q < 3; q++) { f[q] += o1[q] + o2[q]; t[q] += o1[3 + q] + o2[3 + q]; }
    }
    if (body) {
      for (int k = 0; k < 3; k++) { s.fb[rb][k] += f[k]; s.tb[rb][k] += t[k]; }
      if (jt == JFREE)
        for (int k = 0; k < 3; k++) {
          s.Pv[di + k] += pt[k];
          if (k < nr) s.Pv[di + 3 + k] += pv[k];
        }
      else
        s.Pv[di] += pv[0];
    } else if (rot)
      s.Pv[di + 3 + e0] += pv[0];
#else
    if (body) {
      for (int k = 0; k < 3; k++) { s.fb[rb][k] += f[k]; s.tb[rb][k] += t[k]; }
      if (jt == JFREE)
        for (int k = 0; k < 3; k++) { s.Pv[di + k] += pt[k]; s.Pv[di + 3 + k] += pv[k]; }
      else
        s.Pv[di] += pv[0];
    }
#endif
    __syncwarp();
    APROF(APROF_CONTACT_REDUCE);
  }
}
#else
#endif

// (forest_engine.surrogate: adj_sur_hessian, generated for the build)
// @slot surrogate_hessian
#ifdef DK_ADJ_DEBUG
