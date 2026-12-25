// @section substep

#if DK_ADJ_STAGE >= 2
// J'f of the replayed rows for the residual check, one lane per dof, from the debug entries of adj_limits and
// adj_contacts (written by other lanes before the caller's __syncwarp): the limit row's sigma f, and s_i col_i . F_c
// of every contact c whose support holds the dof (F_c: its force sum_e -D x_e u_e at its point)
__device__ void adj_jtf(Adj& s, const float* dbg, int lane) {
  const int ncon = s.hdr & 255;
  for (int i = lane; i < NV; i += 32) {
    const int bi = c_dofbody[i];
    float acc = 0.f;
    if (i >= 6) {
      const float q = s.q[i + 1];
      acc = (q - c_jrange[2 * i] < c_jrange[2 * i + 1] - q ? 1.f : -1.f) * dbg[DBG_LIM_FORCE + i];
    }
    for (int c = 0; c < ncon; c++) {
      const int pair = s.con[c] & 0xFFFFu;
      const unsigned m1 = c_ancmask[c_gbody[PG1(pair)]], m2 = c_ancmask[c_gbody[PG2(pair)]];
      if (!(((m1 ^ m2) >> bi) & 1u)) continue;
      const float sg = (m2 >> bi) & 1u ? 1.f : -1.f, *F = dbg + DBG_CON_FORCE + 3 * c, *p = dbg + DBG_CON_POS + 3 * c;
      if (i < 3) { acc += sg * F[i]; continue; }
      float zl[3];
      if (i < 6) {
        const float e[3] = {i == 3 ? 1.f : 0.f, i == 4 ? 1.f : 0.f, i == 5 ? 1.f : 0.f};
        qrot(s.Q[bi], e, zl);
      }
      const float* z = i < 6 ? zl : s.z[bi];
      float r[3], col[3];
      for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
      cross(z, r, col);
      acc += sg * dot3(col, F);
    }
    s.jtf[i] = acc;
  }
  __syncwarp();
}
#endif
#endif

// the world body (at rest), and the debug build's zero vector; the caller syncs
__device__ void adj_init(Adj& s, int lane) {
#ifdef DK_ADJ_DEBUG
  for (int i = lane; i < NV; i += 32) { s.zero[i] = 0.f; s.jtf[i] = 0.f; }  // DK_ADJ_STAGE 1 has no rows
#endif
  if (lane == 0) { s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f; s.flags = 0; }
  if (lane < 3) {
    s.X[0][lane] = s.z[0][lane] = s.W[0][lane] = s.V[0][lane] = s.AL[0][lane] = s.A[0][lane] = 0.f;
    s.AL2[0][lane] = s.A2[0][lane] = s.Wl[0][lane] = s.Vl[0][lane] = s.Wy[0][lane] = s.Vy[0][lane] = 0.f;
  }
}

// @slot noslip_adj
// one substep's VJP (A0-A8): s.qbar, s.vbar hold the cotangents of its output state and become those of its input;
// s.ubar accumulates. rec: its tape record. dbg, ctrl: -DDK_ADJ_DEBUG (this world's debug record of the substep, the
// world's ctrl); null otherwise
__device__ void adj_substep(Adj& s, const float* rec, int lane, float* dbg, const float* ctrl) {
  // A0
  {
  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);
  for (int i = lane; i < NV; i += 32) {
    float a = __ldcs(rec + OFF_QACC + i), aadv = __ldcs(rec + OFF_QADV + i);
    s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = a; s.aadv[i] = aadv; s.at[i] = a - aadv;
  }
  if (lane < (NV + 31) / 32) {
    s.clamp[lane] = __float_as_uint(__ldcs(rec + OFF_CLAMP + lane));
    s.kvoff[lane] = __float_as_uint(__ldcs(rec + OFF_KVOFF + lane));
    s.uclamp[lane] = __float_as_uint(__ldcs(rec + OFF_UCLAMP + lane));
  }
  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));
#if FEAT_NOSLIP
  for (int i = lane; i < NV; i += 32) {  // (noslip: a_ns kept, the main pass at the Newton a*; at = a_ns - a_adv)
    s.ns_an[i] = s.a[i]; s.ns_qn[i] = __ldcs(rec + OFF_NSQN + i); s.a[i] = s.ns_qn[i];
  }
#endif
  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
#if DK_ANCHOR
  for (int i = lane; i < ANC_TP * MAXCON; i += 32) (&s.anc[0][0])[i] = __ldcs(rec + OFF_ANC + i);  // (anchor)
#endif
#if HAS_TERRAIN
  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.telem[i] = __float_as_uint(__ldcs(rec + OFF_TELEM + i));
#if TERRAIN_HF_NATIVE
  for (int i = lane; i < MAXCON; i += 32) s.taux[i] = __float_as_uint(__ldcs(rec + OFF_TAUX + i));
#endif
#endif
  if (lane == 0) {
    unsigned hd = __float_as_uint(__ldcs(rec + OFF_HDR));
    s.hdr = (int)hd;
    s.flags |= (int)__float_as_uint(__ldcs(rec + OFF_FLAGS));
#if FEAT_NOSLIP
    if (__float_as_uint(__ldcs(rec + OFF_NSHDR)) & (NS_FLAG_NONCONV | NS_FLAG_OVERFLOW | NS_FLAG_SKIPPED))
      s.flags |= 16384;  // (noslip.ADJ_NOSLIP)
#endif
    if (DK_ADJ_STAGE < 2 && (hd & 0x3FFFFu)) s.flags |= ADJ_ROWS_SKIPPED;  // contacts (ncon) or rows (nefc)
    if (!DK_ADJ_CONTACTS && (hd & 0xFFu)) s.flags |= ADJ_ROWS_SKIPPED;  // contacts frozen (adj_contacts: per contact)
  }
  }
  __syncwarp();
  APROF(APROF_RECORD);
  adj_poses(s, lane);  // A3: poses and channel 1
  APROF(APROF_POSES);
#ifdef DK_ADJ_DEBUG
  if (dbg) { dbg_put(dbg + DBG_G_QPOS_OUT, s.qbar, NQ, 1.f, lane); dbg_put(dbg + DBG_G_QVEL_OUT, s.vbar, NV, 1.f, lane); }
  __syncwarp();  // lane 0 of adj_integrator overwrites qbar[3..6], vbar[3..5] that other lanes just read
#endif
  adj_integrator(s, lane);  // A1
  APROF(APROF_INTEGRATOR);
#ifdef DK_ADJ_DEBUG
  if (dbg) {
    dbg_put(dbg + DBG_ADJ_QPOS_INT, s.qbar, NQ, 1.f, lane); dbg_put(dbg + DBG_ADJ_QVEL_INT, s.vbar, NV, 1.f, lane);
    dbg_put(dbg + DBG_ADJ_QACC_ADV, s.abar, NV, 1.f, lane);
  }
#endif
  adj_solves(s, rec, lane);  // A1, A2 (marks solve_Q inside)
  APROF(APROF_SOLVE_H);
#ifdef DK_ADJ_DEBUG
  if (dbg) {  // the split of P by source: the RNE's channel 1 (lambda) and 2 (-y) alone, then the actuator
    dbg_put(dbg + DBG_Y, s.y, NV, 1.f, lane); dbg_put(dbg + DBG_ADJ_QACC, s.abar, NV, 1.f, lane);
    dbg_put(dbg + DBG_LAM, s.lam, NV, 1.f, lane); dbg_put(dbg + DBG_W_DIR, s.at, NV, 1.f, lane);
#if DK_ADJ_STAGE >= 2
    // the constraint rows alone: the limit rows (direct P terms), then the contacts (their pose cotangents through the
    // pose sweep, with zero RNE seeds: adj_tree_down then leaves f bar = tau bar = 0), and their forces J'f
    adj_tree_down(s, s.zero, s.zero, lane);
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
    adj_limits<true>(s, lane, dbg);
#if FEAT_EQUALITY
    adj_equality(s, lane, false);  // (in the limit group)
#endif
    dbg_qpos(dbg + DBG_RES_QPOS_LIMIT, s.Pq, s.q, 1.f, lane); dbg_put(dbg + DBG_RES_QVEL_LIMIT, s.Pv, NV, 1.f, lane);
    __syncwarp();
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
    adj_contacts<true>(s, lane, dbg);
    adj_tree_up(s, s.zero, s.zero, lane);
    dbg_qpos(dbg + DBG_RES_QPOS_CONTACT, s.Pq, s.q, 1.f, lane);
    dbg_put(dbg + DBG_RES_QVEL_CONTACT, s.Pv, NV, 1.f, lane);
    __syncwarp();
    adj_jtf(s, dbg, lane);
#if FEAT_EQUALITY
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
    adj_equality(s, lane, true);  // (the equality rows' J'f)
#endif
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    __syncwarp();
#endif
    adj_tree_down(s, s.lam, s.zero, lane);
    adj_residual(s, ctrl, dbg, lane);
    adj_tree_up(s, s.lam, s.zero, lane);
    dbg_qpos(dbg + DBG_RES_QPOS_RNE, s.Pq, s.q, 1.f, lane); dbg_put(dbg + DBG_RES_QVEL_RNE, s.Pv, NV, 1.f, lane);
    __syncwarp();
    for (int i = lane; i < NV; i += 32) { s.Pq[i] = 0.f; s.Pv[i] = 0.f; }
    adj_tree_down(s, s.zero, s.ny, lane);
    adj_tree_up(s, s.zero, s.ny, lane);
    dbg_qpos(dbg + DBG_ADJ_QPOS_M, s.Pq, s.q, -1.f, lane);  // P of the seed -y is -grad_q[y' M a~]
    __syncwarp();
    for (int i = lane; i < NV; i += 32) {
      float lt = LAM_ACT(s, i);
      s.tmp[i] = c_kp[i] * lt;
      dbg[DBG_RES_QVEL_ACT + i] = i >= 6 ? c_kv[i] * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]) : 0.f;
      if (i >= 6) dbg[DBG_GRAD_CTRL_K + i - 6] = c_kp[i] * lt;
      s.Pq[i] = 0.f; s.Pv[i] = 0.f;
    }
    __syncwarp();
    dbg_qpos(dbg + DBG_RES_QPOS_ACT, s.tmp, s.q, 1.f, lane);
    __syncwarp();
  }
#endif
#if FEAT_NOSLIP
  adj_noslip(s, rec, lane);
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.ns_lN[i];
  if (lane == 0) s.ns_pass = 0;
  __syncwarp();
#endif
  adj_tree_down(s, s.lam, s.ny, lane);  // A3 (channel 2, twists), A4
  APROF(APROF_TREE_DOWN);
#if DK_ADJ_STAGE >= 2
  adj_limits<false>(s, lane, nullptr);  // A5, A6: P_q, P_v of the limit rows' dofs (marks limits)
#if FEAT_EQUALITY
  adj_equality(s, lane, false);  // A5, A6: the equality rows
#endif
#if DK_ADJ_CONTACTS
  DK_WAIT_PREV();  // (the pooled contact passes, adj_geom_pool)
  adj_contacts<false>(s, lane, nullptr);  // A5, A6: the contacts' pose cotangents s.fb / s.tb, P_v of the support dofs
                                          // (marks contact_setup, then contact_rows and contact_reduce per batch)
#endif
#endif
  adj_tree_up(s, s.lam, s.ny, lane);  // A7
  APROF(APROF_TREE_UP);
  adj_compose(s, lane);  // A8
  APROF(APROF_COMPOSE);
#if FEAT_NOSLIP
  // pass B (forest_engine.noslip): lam1' M(q) (a_ns - a*) as channel 2, contacts' -lam1' J' (f_ns - f*) and lam2' G (a_ns + b v)
  for (int i = lane; i < NV; i += 32) {
    s.at[i] = s.ns_an[i] - s.ns_qn[i]; s.a[i] = s.ns_an[i]; s.lam[i] = s.ns_l1[i]; s.ny[i] = 0.f; s.ns_zero[i] = 0.f;
  }
  if (lane == 0) s.ns_pass = 1;
  __syncwarp();
  adj_poses(s, lane);
  adj_tree_down(s, s.ns_zero, s.ns_l1, lane);
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
  adj_contacts<false>(s, lane, nullptr);
#endif
  adj_tree_up(s, s.ns_zero, s.ns_l1, lane);
#if FEAT_NOSLIP_FLOSS
  for (int i = lane; i < NV; i += 32)  // (a free frictionloss row: lam2 (a_i + b v_i))
    if (c_floss[i] > 0.f && s.ns_kf[i] != 0.f) {
      float ri[6];
      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
      s.Pv[i] += s.ns_kf[i] * ri[1];
    }
  __syncwarp();
#endif
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
  adj_compose(s, lane);
#endif
#ifdef DK_ADJ_DEBUG
  if (dbg) { dbg_put(dbg + DBG_GRAD_QPOS_IN, s.qbar, NQ, 1.f, lane); dbg_put(dbg + DBG_GRAD_QVEL_IN, s.vbar, NV, 1.f, lane); }
  __syncwarp();
#endif
}
// @section kernel

#ifdef DK_PROFILE
// PROF_PHASES summed over the worlds of every launch since it was last zeroed (zero at load): the host zeroes it
// (cudaMemcpyToSymbol) before the launch it profiles and reads it right after (the adjoint check binary, which also
// prints the launches since the zero; nablaengine.checks.run rejects a reading that is not of one launch)
__device__ unsigned long long g_aprof[NAPROF];
#endif
// the adjoint of one control step (nsub substeps) per world: tape = nw * nsub records (record w * nsub + k), gq_out /
// gv_out the cotangents of the step's output qpos / qvel, gq_in / gv_in / gctrl the gradients of its input qpos, qvel
// and ctrl (summed over the substeps), info the union of the records' flags, ADJ_ROWS_SKIPPED and ADJ_REPLAY_MISMATCH.
// fric: the worlds' foot friction (the foot pairs' mu, as the forward). dbg, ctrl: -DDK_ADJ_DEBUG (nw * nsub records of
// DBG_WORDS, ctrl for the residual check), may be null. DK_ADJ_CLAMP_KV=2: ctrl (nw * nu, the control step's) is
// required, and clamp_soft (ADJ_SOFT_PARAM) is the soft clamp's delta
// @slot body_params_iw_grad
__global__ void k_adjoint(int nw, int nsub, const float* tape, const float* fric, const float* com, const float* gq_out,
                          const float* gv_out, float* gq_in, float* gv_in, float* gctrl, int* info, float* dbg,
                          const float* ctrl ADJ_SOFT_PARAM) {
  extern __shared__ __align__(16) unsigned char dk_smem[];  // dynamic, as the forward
  Adj& s = *reinterpret_cast<Adj*>(dk_smem);
  const int lane = threadIdx.x & 31, w = blockIdx.x;  // (& 31: see host.py k_substep)
  if (w >= nw) return;
#if FEAT_IW
  const int iw_nopg = (nsub >> 16) & 1;  // (body_params DK_IW_HOIST: no parameter cotangents wanted)
  nsub &= 0xFFFF;
#endif
#ifdef DK_PROFILE
  if (lane < NAPROF) s.aprof[lane] = 0;
#endif
  APROF_START();
  if (threadIdx.x < 32) {  // (one warp per block, so always true; kept: ptxas's code depends on it)
  adj_init(s, lane);
  for (int i = lane; i < NQ; i += 32) s.qbar[i] = gq_out[(size_t)w * NQ + i];
  for (int i = lane; i < NV; i += 32) s.vbar[i] = gv_out[(size_t)w * NV + i];
#if OBJ_VEL
  for (int i = lane; i < OBJ_VW * TERRAIN_NOBJ; i += 32) s.ovbar[i] = 0.f;  // (OBJ_VEL)
#endif
#if OBJ_MAT
  for (int i = lane; i < OBJ_MW * TERRAIN_NOBJ; i += 32) s.omg[i] = 0.f;  // (OBJ_MAT)
#endif
  for (int i = lane; i < NU; i += 32) s.ubar[i] = 0.f;
  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];
  load_fixtures(s, com, w, lane);
  if (lane == 0) s.fric = fric ? fric[w] : 0.f;
#if FEAT_SURROGATE
  if (lane == 0) {  // the surrogates' parameters (surrogate.py): both off run the exact adjoint's code
    s.sur_mu = cone_mu;
    s.sur_clip = impulse_clip;
    s.sur_on = cone_mu > 0.f || impulse_clip < INFINITY;
  }
#endif
#if DK_ADJ_CLAMP_KV == 2
  for (int i = lane; i < NU; i += 32) s.u[i] = ctrl[(size_t)w * NU + i];
  if (lane == 0) s.soft = clamp_soft;
#endif
  }
  __syncwarp();
#if FEAT_IW
  iw_load(tape + (size_t)w * nsub * REC_WORDS, lane, dk_biw, dk_diw);  /* (DK_IW_HOIST) */  // (body_params)
#endif
  APROF(APROF_IO);
  for (int k = nsub - 1; UNIFORM(k >= 0); k--) {
    const size_t r = (size_t)w * nsub + k;
#if OBJ_VEL
    obj_advance(k, c_misc[0], lane);  // (forest_engine.terrain, OBJ_VEL) the slots at the substep
#endif
    adj_substep(s, tape + r * REC_WORDS, lane, dbg ? dbg + r * DBG_WORDS : nullptr,
                ctrl ? ctrl + (size_t)w * NU : nullptr);
  }
  if (threadIdx.x >= 32) return;
  for (int i = lane; i < NQ; i += 32) gq_in[(size_t)w * NQ + i] = s.qbar[i];
  for (int i = lane; i < NV; i += 32) gv_in[(size_t)w * NV + i] = s.vbar[i];
  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];
  if (lane == 0) info[w] = s.flags;
#ifdef DK_PROFILE
  APROF(APROF_IO);
  if (lane < NAPROF) atomicAdd(&g_aprof[lane], (unsigned long long)s.aprof[lane]);
#endif
}

#ifndef DK_ADJ_WORLDS_PER_SM
#define DK_ADJ_WORLDS_PER_SM -1  // -1: adj_worlds_per_sm()'s choice for the GPU; 0: as many as fit; N > 0: at most N
#endif
// host: the worlds-per-SM cap of a k_adjoint launch on the current device: DK_ADJ_WORLDS_PER_SM if >= 0, else the
// choice for the GPU. V100 (sm_70): 4 (at 15740 B per world, when 6 fitted: 6 -> 4 gave 5.1 -> 4.5 ms per control
// step; with 5 or 6 worlds some warps share a scheduler and slow down; at 10108 B 9 fit and 8 / 9 run 6-11% faster
// than 4, not adopted: V100 is not a target GPU); the RTX 3090 (sm_86) gains up to
// the 9 that fit, so no cap elsewhere (0). -1 if the device cannot be queried, with the CUDA error in *err
// (cudaSuccess otherwise; err may be null)
static inline int adj_worlds_per_sm(cudaError_t* err = nullptr) {
  cudaError_t e = cudaSuccess;
  int dev = 0, major = 0, minor = 0;
  if (DK_ADJ_WORLDS_PER_SM < 0) {
    e = cudaGetDevice(&dev);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
  }
  if (err) *err = e;
  if (e != cudaSuccess) return -1;
  if (DK_ADJ_WORLDS_PER_SM >= 0) return DK_ADJ_WORLDS_PER_SM;
  return major == 7 && minor == 0 ? 4 : 0;
}
// host: the dynamic shared memory of a k_adjoint launch on the current device; also sets k_adjoint's opt-in to it on
// that device (cudaFuncSetAttribute: once per device is enough, e.g. with the constant upload, and not per launch).
// worlds_per_sm: -1 (default) adj_worlds_per_sm()'s choice, 0 no cap (sizeof(Adj)), N > 0 at most N worlds per SM:
// (shared memory per SM / N - 1 KB) rounded down to 256 B (1 KB: the per-block reservation of sm_80 and later; 256 B:
// the allocation granularity, 128 B on sm_86), more than the kernel needs (the rest of the SM's shared memory is left
// unused: limiting the occupancy by the carveout instead, with a larger L1, measured slower on V100), in signed
// arithmetic and never below sizeof(Adj) (a cap above what fits is no cap) nor above the device's per-block opt-in
// limit. Returns 0 on failure, with the CUDA error in *err (cudaSuccess otherwise; err may be null): no current device,
// a refused attribute query or opt-in (e.g. sizeof(Adj) above the opt-in limit), or worlds_per_sm < -1
// (cudaErrorInvalidValue). Callers must check for 0: a launch with 0 bytes is not rejected, the kernel would use shared
// memory it was not given. Launch: k_adjoint<<<nw, 32, smem, stream>>>(...)
static inline size_t adj_launch_smem(int worlds_per_sm = -1, cudaError_t* err = nullptr) {
  cudaError_t e = cudaSuccess;
  if (worlds_per_sm == -1) worlds_per_sm = adj_worlds_per_sm(&e);
  else if (worlds_per_sm < -1) e = cudaErrorInvalidValue;
  long long smem = (long long)sizeof(Adj);
  int dev = 0, optin = 0, per_sm = 0;
  if (e == cudaSuccess) e = cudaGetDevice(&dev);
  if (e == cudaSuccess) e = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (e == cudaSuccess && worlds_per_sm > 0) {
    e = cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
    long long want = ((long long)per_sm / worlds_per_sm - 1024) / 256 * 256;  // < 0 for large worlds_per_sm
    if (want > optin) want = optin;
    if (e == cudaSuccess && want > smem) smem = want;
  }
  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_adjoint, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (err) *err = e;
  return e == cudaSuccess ? (size_t)smem : 0;
}
