// @section newton
// @slot free_gyro_defs
#if FEAT_NOSLIP
template <class S> __device__ void noslip_pass(S& s, int lane, float* rec);  // (forest_engine.noslip)
#endif

template <class S>
__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {
  const float h = c_misc[0];
  int ncon = uniform_int(min(s.ncon, MAXCON), CON_BITS);
  PROF_START();
  // Newton solver from the warm start (or qacc_smooth when that is cheaper)
  const float scale = 1.f / (c_sopt[1] * NV), tol = c_sopt[2];
  refresh(s, lane);
  float cost = total_cost(s, lane);
  // the warm start's qacc, Ma and jar kept in tmp, p and efc_jv (all free here; SimN's Mp shares tmp's storage) in
  // case it stays the start
  for (int i = lane; i < NV; i += 32) { s.tmp[i] = s.qacc[i]; s.qacc[i] = s.qacc0[i]; s.p[i] = s.Ma[i]; }
  for (int r = lane; r < s.nefc; r += 32) s.efc_jv[r] = s.efc_jar[r];
  __syncwarp();
  refresh(s, lane);
  float cost0 = total_cost(s, lane);
  if (UNIFORM(cost0 > cost)) {
    for (int i = lane; i < NV; i += 32) { s.qacc[i] = s.tmp[i]; s.Ma[i] = s.p[i]; }
    for (int r = lane; r < s.nefc; r += 32) s.efc_jar[r] = s.efc_jv[r];
    __syncwarp();
  } else cost = cost0;
  PROF(5);
  newton_grad(s, lane);
  PROF(6);
  // contacts against the world, for the Hessian assembly: the support of such a contact is the whole chain of the
  // other body, so the dofs two of them share are their common ancestors' dofs, at the same positions in both supports,
  // and an entry of L they share comes from the same support pair (a, b), which is always on the same lane: no
  // __syncwarp() between them. The world contacts on one body have the same support and are summed in registers before
  // one update of L (grp[q]: lane masks of the contacts 32 q .. 32 q + 31 on the same body). A contact between two
  // bodies (support: the dofs on exactly one chain) is fenced on both sides.
  static_assert(KDOF <= 32, "hess_columns fits 32 lanes");
  unsigned world[CPL], grp[CPL];
#pragma unroll
  for (int q = 0; q < CPL; q++) {
    int c = 32 * q + lane, pr = c < ncon ? s.con_pair[c] : 0, b1 = c_gbody[PG1(pr)], b2 = c_gbody[PG2(pr)];
    bool w = c < ncon && (b1 == 0 || b2 == 0);
    world[q] = __ballot_sync(0xffffffffu, w);
    grp[q] = __match_any_sync(0xffffffffu, w ? b1 + b2 : -1 - lane);
  }
  // tape (rec): L_H must be the Hessian factor at the final zones. The last factorization was assembled at the jar
  // before the last step; when that step moved a row to another zone (chg, tested where jar is updated), or no step was
  // made, the loop runs once more without a step (refact): assembly and factorization at the final jar, so the tape
  // needs no second copy of the assembly code. Only the scratch s.L, s.p and s.con_C change, so the forward results are
  // the same with and without the tape
  int it = 0;
  bool conv = false, zchanged = rec && iterations <= 0, refact = zchanged, zsame = false;
  while (UNIFORM(it < iterations || refact)) {  // (every condition of this loop is the same on all lanes)
#if FEAT_CHOL_BLK
#ifndef NEWTON_REUSE_BLK  // (DK_FOREST_CHOL_BLK)
#define NEWTON_REUSE_BLK 1
#endif
#if NEWTON_REUSE_BLK && !CHOL_COMPS
    if (UNIFORM(zsame && !refact)) {  // no row changed its zone in the last step: H and its factor in s.L are the same
      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];
      __syncwarp();
      chol_resolve_blk(s.L, s.p, lane);
    } else
#endif
#else
#if NEWTON_REUSE || NEWTON_REUSE_WIDE
    if (UNIFORM(zsame && !refact)) {  // no row changed its zone in the last step: H and its factor in s.L are the same
      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];
      __syncwarp();
      chol_resolve(s.L, s.p, lane, s.cbuf);
    } else
#endif
#endif
    {
      hessian(s, ncon, world, grp, lane);
      PROF(7);
      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];
      __syncwarp();
      CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);
    }
    PROF(8);
    if (UNIFORM(refact)) break;  // the tape's re-factorization: no step
    // exact line search along p on the piecewise-quadratic cost: 1-D Newton, stopping when the step stays on its piece
    rows_jv(s, s.p, s.efc_jv, lane);
    SUBPROF(24);
    matvec(s.M, s.p, s.Mp, lane);
    SUBPROF(25);
#ifdef DK_PROFILE
    __syncwarp(); if (lane == 0) s.prof[12] += clock64() - s.prof_t;
#endif
    float a1 = 0.f, a2 = 0.f;
    for (int i = lane; i < NV; i += 32) { a1 += (s.Ma[i] - s.qsm[i]) * s.p[i]; a2 += s.p[i] * s.Mp[i]; }
    a1 = warp_sum(a1); a2 = warp_sum(a2);
    // the lane's rows r = lane + 32 t stay in registers for all steps (jar, J p, D, frictionloss bound; zeros past
    // nefc: inactive, no contribution), their pieces as 2-bit codes; a Newton step's test whether it kept every row on
    // its piece (then it landed on the exact minimizer) is done by the next pass over the rows
// @section finish
    PROF(9);
#if DK_GRAD_COST
    PROF(10);
    const float2 gc = newton_grad(s, lane, false, g);  // gradient at the new point (the stopping test and the next
    const float gn = gc.x, newcost = gc.y;             // step), the new cost
    float improvement = scale * (cost - newcost);
    cost = newcost;
#else
    float newcost = warp_sum(g);
    PROF(10);
    float improvement = scale * (cost - newcost);
    cost = newcost;
    float gn = newton_grad(s, lane, false);  // gradient at the new point: the stopping test and the next step
#endif
    PROF(6);
    it++;
    conv = UNIFORM(improvement < tol || scale * gn < tol);
    if (UNIFORM(conv || it == iterations)) {
      if (rec) {  // tape: did the last step change a zone?
        zchanged = __any_sync(0xffffffffu, chg);
#ifdef DK_TAPE_VERIFY
        for (int e = lane; e < NTRI; e += 32) s.Lv[e] = s.L[e];  // debug: always re-assemble, compare below
        refact = true;
#else
        refact = zchanged;
#endif
      }
      if (UNIFORM(!refact)) break;
    }
  }
  if (niter_out && lane == 0) *niter_out = it;
  if (s.oforce) {  // the contacts' forces at the solution (the last substep): the rows' forces -s'(J a* - aref) on
    // their pieces, per contact in its frame (con_force: normal, t1, t2); recomputed here, as a re-assembly of H for
    // the tape reuses their memory
#if !FEAT_NOSLIP
    for (int r = lane; r < s.nefc; r += 32) {
      float ds, dd, cst;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &cst);
      s.efc_jv[r] = -ds;
    }
    __syncwarp();
#endif
    const int nc = min(s.ncon, MAXCON);
    for (int c = lane; c < nc; c += 32) {
      float g[CD];
      con_force(s, s.efc_jv, c, g);
      for (int k = 0; k < 3; k++) s.oforce[c][k] = g[k];
    }
    __syncwarp();
  }
// @slot anchor_post_force
  if (rec) {  // tape: the final zones and their Hessian factor, before the implicitfast solve overwrites L
    unsigned z = zone_word(s, lane);
    if (lane < (NEFC + 31) / 32) __stcs(rec + OFF_ZONE + lane, __uint_as_float(z));
    tape_put(rec + OFF_LH, s.L, NTRI, OFF_LQ - OFF_LH, lane);
  }
#ifdef DK_TAPE_VERIFY
  bool vdiff = false;  // the factor of the last Newton assembly differs from the one at the final zones
  if (rec && it > 0) {
    bool d = false;
    for (int e = lane; e < NTRI; e += 32) d |= __float_as_uint(s.L[e]) != __float_as_uint(s.Lv[e]);
    vdiff = __any_sync(0xffffffffu, d);
  }
#endif

  // implicitfast: (M + h kv) qacc' = M qacc; then qvel, qpos
  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {  // kv off at the actuator forcerange (substep_pre's kvoff), damping always
    const bool off = (s.kvoff[i >> 5] >> (i & 31)) & 1u;
    s.L[TRI(i, i)] += h * ((off ? 0.f : c_kv[i]) + c_damp[i]);
    s.tmp[i] = s.Ma[i];
  }
  __syncwarp();
  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);
#if FEAT_FREE_GYRO
  __syncwarp();  // (forest_engine.free_gyro: a_adv of the standalone free bodies)
  for (int f = lane; f < NFG; f += 32) fg_solve(s, f, h);
  __syncwarp();
#endif
  if (rec) {  // tape: L_Q = chol(M + h kv), a* and a_adv (qvel' = qvel + h a_adv), header
    tape_put(rec + OFF_LQ, s.L, NTRI, REC_WORDS - OFF_LQ, lane);
    tape_put(rec + OFF_QACC, s.qacc, NV, NV, lane);
    tape_put(rec + OFF_QADV, s.tmp, NV, OFF_LH - OFF_QADV, lane);
    if (lane == 0) {
      float nu = __int_as_float(s.min_nu_bits);
      unsigned fl = (unsigned)(s.unsupported & 31) | (zchanged ? TAPE_REFACT : 0u) | (conv ? 0u : TAPE_NONCONV)
                    | (nu < TAPE_SINGULAR_NU ? TAPE_SINGULAR : 0u);
#ifdef DK_TAPE_VERIFY
      if (vdiff) fl |= TAPE_VERIFY_DIFF;
#endif
      unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 18
                    | (unsigned)min(it, 255) << 24;
      __stcs(rec + OFF_HDR, __uint_as_float(hd));
      __stcs(rec + OFF_FLAGS, __uint_as_float(fl));
      __stcs(rec + OFF_MIN_NU, nu);
      __stcs(rec + OFF_RESERVED, 0.f);
    }
  }
  for (int i = lane; i < NV; i += 32) s.qvel[i] += h * s.tmp[i];
  __syncwarp();
  for (int b = 1 + lane; b < NB; b += 32)  // hinge / slide: q += h qdot
    if (JT_OF(b) != JFREE) s.qpos[c_qadr[b]] += h * s.qvel[c_dadr[b]];
  __syncwarp();  // then the free joints, not in the same branch: ptxas 12.9 left the address of s in a uniform register
  // there (one per warp), the call overwrote it and the hinges' lanes read s.qvel from a wrong address (the plain G1)
  for (int b = 1 + lane; b < NB; b += 32)
    if (JT_OF(b) == JFREE) integrate_root(s.qpos + c_qadr[b], s.qvel + c_dadr[b], h);
  __syncwarp();
// @slot anchor_post_update
  PROF(11);
}

template <class S>
__device__ __forceinline__ void substep(S& s, const float* ctrl, int iterations, int lane, int* niter_out,
                                        float* rec) {
  substep_pre(s, ctrl, lane, rec);
  substep_post(s, iterations, lane, niter_out, rec);
}

// The split forward (host.py: k_pre, k_post, dk_forward_split): substep_pre (SimP) and substep_post (SimN) run as
// separate kernels communicating via per-world Hand in global memory. substep_post uses shared-memory SimNT<SPLIT_NCON,
// SPLIT_NEFC> when a world's contacts/rows fit and falls back to global SimN otherwise.
// Override via DK_FP32_DEFINES="CV_EPA_C=1 SPLIT_NCON=32 SPLIT_NEFC=128" if tighter shared memory is needed.
#ifndef SPLIT_NCON
#ifdef CON512
#define SPLIT_NCON 128  // (con512): more contacts or rows: Hand::big
#else
#define SPLIT_NCON (MAXCON >= 64 ? MAXCON : MAXCON < 32 ? MAXCON : 32)  // k_post's shared-memory capacity: contacts
#endif
#endif
#ifndef SPLIT_NEFC
#ifdef CON512
#define SPLIT_NEFC 512
#else
#define SPLIT_NEFC (MAXCON > 64 ? NEFC : MAXCON == 64 ? (NEFC < 384 ? NEFC : 384) : NEFC < 128 ? NEFC : 128)  // and rows
#endif
#endif
