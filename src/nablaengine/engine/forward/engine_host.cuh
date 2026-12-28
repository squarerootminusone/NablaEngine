// @section pre_order

#ifndef DK_SPLIT
#define DK_SPLIT 1  // engine_step_check.py's and the FFI's forward: 1 the split kernels (dk_forward_split), 0 k_substep
#endif
#ifdef DK_PROFILE
static_assert(NPROF <= 32, "one profile counter per lane (step.PROF_PHASES: at most 32 phases)");
__device__ unsigned long long g_prof[NPROF];
#endif
// tape: null, or nw * nsub records of REC_WORDS (tape.py), record w * nsub + k for world w and substep k
__global__ void k_substep(int nw, const float* qpos, const float* qvel, const float* warm, const float* ctrl,
                          const float* fric, const float* com, int iterations, int nsub, float* oqpos, float* oqvel,
                          float* owarm, int* info, float* ocon, float* tape) {
  extern __shared__ __align__(16) unsigned char dk_smem[];  // dynamic: struct Sim can exceed the 48 KB static limit
  Sim& s = *reinterpret_cast<Sim*>(dk_smem);
  // lane = threadIdx.x & 31, not threadIdx.x (also in k_pre, k_post, k_adjoint): the block is one warp, but the
  // compiler bounds threadIdx.x only by 1024 (even under __launch_bounds__(32, ...)), so every lane-strided loop of the
  // inlined code (for i = lane; i < n; i += 32) has an unknown trip count and is unrolled by 4 with a remainder loop;
  // with the mask it has at most ceil(n / 32) trips and stays a short loop (a __noinline__ callee's lane parameter has
  // no bound: adjoint.py LANE_BOUND). Results bitwise the same. SASS (sm_86): k_substep 10949 -> 9672 instructions,
  // k_pre 6375 -> 5771, k_post 11983 -> 9303, k_adjoint 2882 -> 1810; k_post's spills on sm_120 / sm_90a (16 / 20 B,
  // ptxas 12.9 on nvcc 12.4's PTX) gone. RTX 3090 (a 4096-state corpus, 10 iterations): the forward 2.5% / 2.2%
  // faster at 1787 / 4096 worlds, k_adjoint 3.0% / 3.1% (the mask alone)
  int lane = threadIdx.x & 31, w = blockIdx.x;
  if (w >= nw) return;
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = qpos[(size_t)w * NQ + i];
  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NV + i]; }
  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];
  load_fixtures(s, com, w, lane);
  if (lane == 0) {
    s.fric = fric[w]; s.unsupported = 0;
#if FEAT_CAPACITY_DIAG
    s.cap_con = s.cap_rows = 0;
#endif
  }
#ifdef DK_PROFILE
  if (lane < NPROF) s.prof[lane] = 0;
#endif
  __syncwarp();
#if FEAT_IW
  iw0_world(s.com, s.com + 7, s.pw, lane, dk_biw, dk_diw, nullptr);  // (body_params)
#endif
  int nit = 0;
  for (int k = 0; k < nsub; k++) {
#if OBJ_VEL
    obj_advance(k, c_misc[0], lane);  // (forest_engine.terrain, OBJ_VEL) the slots at the substep
#endif
    if (lane == 0) s.oforce = k == nsub - 1 ? s.con_fo : nullptr;  // the contact forces of the last substep
    __syncwarp();
    substep(s, ctrl + (size_t)w * NU, iterations, lane, &nit,
            tape ? tape + ((size_t)w * nsub + k) * REC_WORDS : nullptr);
  }
  for (int i = lane; i < NQ; i += 32) oqpos[(size_t)w * NQ + i] = s.qpos[i];
  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NV + i] = s.qacc[i]; }
#ifdef DK_PROFILE
  __syncwarp();
  if (lane < NPROF) atomicAdd(&g_prof[lane], (unsigned long long)s.prof[lane]);
#endif
#if FEAT_CAPACITY_DIAG
  if (lane == 0) {
    info[w * 6] = nit; info[w * 6 + 1] = s.ncon; info[w * 6 + 2] = s.nefc; info[w * 6 + 3] = s.unsupported;
    info[w * 6 + 4] = s.cap_con; info[w * 6 + 5] = s.cap_rows;
  }
#else
  if (lane == 0) { info[w * 4] = nit; info[w * 4 + 1] = s.ncon; info[w * 4 + 2] = s.nefc; info[w * 4 + 3] = s.unsupported; }
#endif
  for (int c = lane; c < MAXCON; c += 32) {  // contacts of the last substep: pair, dist, pos, normal, force, normal force
    float* o = ocon + ((size_t)w * MAXCON + c) * CON_WORDS;
    bool v = c < min(s.ncon, MAXCON);
    o[0] = v ? (float)s.con_pair[c] : -1.f; o[1] = v ? s.con_dist[c] : 0.f;
    for (int k = 0; k < 3; k++) { o[2 + k] = v ? s.con_pos[c][k] : 0.f; o[5 + k] = v ? s.con_frame[c][k] : 0.f; }
    for (int k = 0; k < 3; k++)
      o[8 + k] = v ? s.con_fo[c][0] * s.con_frame[c][k] + s.con_fo[c][1] * s.con_frame[c][3 + k]
                         + s.con_fo[c][2] * s.con_frame[c][6 + k] : 0.f;
    o[11] = v ? s.con_fo[c][0] : 0.f;
  }
}

// The split forward: each substep runs as k_pre (substep_pre on SimP) and k_post (substep_post on SimN), passing
// per-world state through Hand in global memory. Results, tape, and contacts are bitwise identical to k_substep.
// DK_SPLIT_ORDER=1 (default) orders k_post worlds by constraint-row count (SPLIT_NBUCKET buckets of 2^SPLIT_ROW_SHIFT
// rows) to avoid long-tail worlds landing in the final wave; results are order-independent.
// SPLIT_PRE_MINB / SPLIT_POST_MINB (__launch_bounds__) and SPLIT_POST_MAXNREG (__maxnreg__, nvcc 12.4+) cap register
// usage to increase SM occupancy (sm_90/sm_90a caps are configured in nablaengine.cuda.unit_defines).
#ifndef DK_SPLIT_ORDER
#define DK_SPLIT_ORDER 1
#endif
#ifndef SPLIT_NBUCKET
#define SPLIT_NBUCKET 64
#endif
#ifndef SPLIT_ROW_SHIFT
#define SPLIT_ROW_SHIFT 1  // the bucket width: 2 rows (bucket 0, the first, also takes the worlds above the range)
#endif
#define SPLIT_MAXSUB 32  // substeps per call with DK_SPLIT_ORDER (the bucket counters)
// the counters zeroed at the start of a call: SPLIT_NBUCKET per substep, then the CVQ_N pair queues' per substep
#define SPLIT_NCNT (SPLIT_MAXSUB * (SPLIT_NBUCKET + CVQ_N))
#define SPLIT_MINB_DEFAULT 12
#ifndef SPLIT_PRE_MINB
#define SPLIT_PRE_MINB SPLIT_MINB_DEFAULT
#endif
#ifndef SPLIT_POST_MINB
#define SPLIT_POST_MINB SPLIT_MINB_DEFAULT
#endif
#define PRE_THREADS 32
#if SPLIT_PRE_MINB > 0
#define SPLIT_PRE_BOUNDS __launch_bounds__(32, SPLIT_PRE_MINB)
#else
#define SPLIT_PRE_BOUNDS
#endif
#if defined(SPLIT_POST_MAXNREG) && SPLIT_POST_MAXNREG > 0
#if __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1204
#error "SPLIT_POST_MAXNREG: __maxnreg__ needs nvcc 12.4 or newer"
#endif
#define SPLIT_POST_BOUNDS __maxnreg__(SPLIT_POST_MAXNREG)
#elif SPLIT_POST_MINB > 0
#define SPLIT_POST_BOUNDS __launch_bounds__(32, SPLIT_POST_MINB)
#else
#define SPLIT_POST_BOUNDS
#endif

#if HAS_DEFER
// The split forward with deferred pairs (CV_DEFER, default 1; box-box, capsule-box, mesh, convex cylinder pairs:
// step.defer_queues): per substep k_pre_a (kinematics, collision; those pairs queued past their OBB test), k_ccd (one
// thread per queued pair: box_pair, convex_pair or plane_mesh, its contacts appended to the world's Hand), k_pre
// (substep_pre PHASE 2: the contacts in canonical order, step.sort_contacts), k_post. A warp of k_ccd takes 32 pairs of
// different worlds instead of a world's few on as many lanes of its warp, and all from one queue: each collision
// routine has its own, so that a warp doesn't run them one after the other (P2P on GH200, 4,096 worlds: k_ccd 51 ->
// 33 us).
#ifndef CV_DEFER
#define CV_DEFER 1
#endif
#if FEAT_SURFACES
#define CVQ_LANES (CVQ_N - 1 - SURF_TWO)  // the queues of one lane a pair
#else
#define CVQ_LANES CVQ_N
#endif
#ifndef CVQ_PER_WORLD
#define CVQ_PER_WORLD 64  // a queue's capacity per world (beyond: the pairs dropped, unsupported bit 4)
#endif
// a new entry's index in queue q >= J, counters n. The address is a constant offset in each branch, not n + q: the
// compiler adds once per warp only for an address that is the same in the whole warp (else k_pre_a +26 us per launch at
// 4,096 worlds)
template <int J = 0>
__device__ __forceinline__ int cvq_next(int* n, int q) {
  if constexpr (J + 1 < CVQ_N)
    if (q != J) return cvq_next<J + 1>(n, q);
  return atomicAdd(n + J, 1);
}
__device__ __forceinline__ bool cv_defer(SimP& s, int pair) {
#if !CV_DEFER
  if (!s.cvq) return false;
#endif
#if FEAT_SURFACES
  const int q = SURF_PAIR2(pair) ? CVQ_LANES : SURF_PAIR(pair) ? CVQ_N - 1 : CVQ_OF(c_gtype[PG1(pair)], c_gtype[PG2(pair)]), i = cvq_next(s.cvn, q);
#else
  const int q = CVQ_OF(c_gtype[PG1(pair)], c_gtype[PG2(pair)]), i = cvq_next(s.cvn, q);
#endif
  if (i < s.cvcap) s.cvq[(size_t)q * s.cvcap + i] = make_int2(s.world, pair);
  else atomicOr(&s.unsupported, 4);
  return true;
}
#else
#define CV_DEFER 0
#endif

// the pre half of substep k for world w
__device__ __forceinline__ void pre_world(SimP& s, Hand& g, int w, int lane, const float* qpos, const float* qvel,
                                          const float* ctrl, const float* fric, const float* com, int k, int nsub,
                                          float* ocon, float* tape) {
  if (threadIdx.x < 32) {  // (one warp per block, so always true; kept: ptxas's code depends on it)
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = qpos[(size_t)w * NQ + i];
  for (int i = lane; i < NV; i += 32) s.qvel[i] = qvel[(size_t)w * NV + i];
  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];
  load_fixtures(s, com, w, lane);
#if OBJ_VEL
  obj_advance(k, c_misc[0], lane);  // (forest_engine.terrain, OBJ_VEL) the slots at the substep
#endif
  if (lane == 0) {
    s.fric = fric[w];
    s.unsupported = k ? g.unsupported : 0;  // accumulated over the substeps (the post half does not change it)
#if FEAT_CAPACITY_DIAG
    s.cap_con = k ? g.cap_con : 0; s.cap_rows = k ? g.cap_rows : 0;
#endif
    s.M = g.M; s.con_dist = g.con_dist; s.con_pos = g.con_pos; s.con_frame = g.con_frame;
#if DK_ANCHOR
    s.anc_tab = g.anc_tab; s.con_anc = g.con_anc;  // (anchor)
#endif
    s.con_J = g.con_J; s.con_dof = g.con_dof; s.con_mask = g.con_mask; s.kvoff = g.kvoff;
    s.efc_kind = g.efc_kind; s.efc_a = g.efc_a; s.efc_b = g.efc_b; s.efc_D = g.efc_D; s.efc_aref = g.efc_aref;
#if HAS_DEFER
    s.cvq = nullptr; s.hand = &g;
#endif
  }
#ifdef DK_PROFILE
  if (lane < NPROF) s.prof[lane] = 0;
#endif
  }
#if FEAT_IW
  for (int i = lane; i < NB; i += 32) dk_biw[i] = g.iwb[i];  // the world's inverse weights (body_params: k_iw)
  for (int i = lane; i < NV; i += 32) dk_diw[i] = g.iwd[i];
#endif
  __syncwarp();
#if CV_DEFER
  substep_pre<2>(s, ctrl + (size_t)w * NU, lane, tape ? tape + ((size_t)w * nsub + k) * REC_WORDS : nullptr);
#else
  substep_pre(s, ctrl + (size_t)w * NU, lane, tape ? tape + ((size_t)w * nsub + k) * REC_WORDS : nullptr);
#endif
  if (threadIdx.x >= 32) return;
  int ncon = min(s.ncon, MAXCON);
  for (int i = lane; i < NV; i += 32) { g.qsm[i] = s.qsm[i]; g.qacc0[i] = s.qacc0[i]; }
  for (int c = lane; c < ncon; c += 32) {
    g.con_pair[c] = s.con_pair[c]; g.con_dim[c] = s.con_dim[c]; g.con_row[c] = s.con_row[c];
    g.con_nrow[c] = s.con_nrow[c]; g.con_nd[c] = s.con_nd[c]; g.con_mu[c] = s.con_mu[c];
  }
  if (lane == 0) {
    g.ncon = s.ncon; g.nefc = s.nefc; g.nefc_dof = s.nefc_dof; g.unsupported = s.unsupported;
#if FEAT_CAPACITY_DIAG
    g.cap_con = s.cap_con; g.cap_rows = s.cap_rows;
#endif
    g.min_nu_bits = s.min_nu_bits;
  }
  if (k == nsub - 1)  // contacts of the last substep's collision: pair, dist, pos, normal
    for (int c = lane; c < MAXCON; c += 32) {
      float* o = ocon + ((size_t)w * MAXCON + c) * CON_WORDS;  // (words 8 .. 11: the forces, k_post)
      bool v = c < ncon;
      o[0] = v ? (float)s.con_pair[c] : -1.f; o[1] = v ? s.con_dist[c] : 0.f;
      for (int t = 0; t < 3; t++) { o[2 + t] = v ? s.con_pos[c][t] : 0.f; o[5 + t] = v ? s.con_frame[c][t] : 0.f; }
      if (!v) for (int t = 8; t < 12; t++) o[t] = 0.f;  // (past the world's contacts: k_post writes none)
    }
#ifdef DK_PROFILE
  __syncwarp();
  if (lane < NPROF) atomicAdd(&g_prof[lane], (unsigned long long)s.prof[lane]);
#endif
  __syncwarp();
}

template <class S>  // the post half of substep k for world w on its state s (SimN in shared memory, or Hand::big)
__device__ __forceinline__ void post_world_on(S& s, const Hand& g, int w, int lane, const float* qpos,
                                              const float* qvel, const float* warm, int iterations, int k, int nsub,
                                              float* oqpos, float* oqvel, float* owarm, int* info, float* tape,
                                              float* ocon, float (*fo)[3]) {
  const int ncon = min(g.ncon, MAXCON), nefc = g.nefc;
  float *q = oqpos + (size_t)w * NQ, *v = oqvel + (size_t)w * NV;  // implicitfast updates the outputs in place
  if (k == 0) {  // (from substep 1 on, the inputs are the outputs)
    for (int i = lane; i < NQ; i += 32) q[i] = qpos[(size_t)w * NQ + i];
    for (int i = lane; i < NV; i += 32) v[i] = qvel[(size_t)w * NV + i];
  }
  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NV + i];
  for (int i = lane; i < NTRI; i += 32) s.M[i] = g.M[i];
  for (int r = lane; r < nefc; r += 32) {
    s.efc_kind[r] = g.efc_kind[r]; s.efc_a[r] = g.efc_a[r]; s.efc_b[r] = g.efc_b[r]; s.efc_D[r] = g.efc_D[r];
  }
  for (int c = lane; c < ncon; c += 32) {
    s.con_dim[c] = g.con_dim[c]; s.con_row[c] = g.con_row[c]; s.con_nrow[c] = g.con_nrow[c]; s.con_nd[c] = g.con_nd[c];
  }
  if (lane == 0) {
    s.ncon = g.ncon; s.nefc = nefc; s.nefc_dof = g.nefc_dof; s.unsupported = g.unsupported;
    s.min_nu_bits = g.min_nu_bits;
    s.qpos = q; s.qvel = v; s.qsm = g.qsm; s.qacc0 = g.qacc0; s.con_mu = g.con_mu; s.efc_aref = g.efc_aref;
    s.con_pair = g.con_pair; s.con_J = g.con_J; s.con_dof = g.con_dof; s.con_mask = g.con_mask;
    s.kvoff = g.kvoff;
#if DK_ANCHOR
    s.anc_tab = const_cast<Hand&>(g).anc_tab; s.con_anc = const_cast<Hand&>(g).con_anc;  // (anchor)
#endif
    s.oforce = k == nsub - 1 ? fo : nullptr;  // the contact forces of the last substep (Hand::con_force)
  }
#ifdef DK_PROFILE
  if (lane < NPROF) s.prof[lane] = 0;
#endif
  __syncwarp();
  int nit = 0;
  substep_post(s, iterations, lane, &nit, tape ? tape + ((size_t)w * nsub + k) * REC_WORDS : nullptr);
  if (k == nsub - 1 && ocon)  // the contact table's forces (k_pre wrote the rest): world force, normal force
    for (int c = lane; c < ncon; c += 32) {
      float* o = ocon + ((size_t)w * MAXCON + c) * CON_WORDS;
      for (int j = 0; j < 3; j++)
        o[8 + j] = fo[c][0] * g.con_frame[c][j] + fo[c][1] * g.con_frame[c][3 + j] + fo[c][2] * g.con_frame[c][6 + j];
      o[11] = fo[c][0];
    }
  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NV + i] = s.qacc[i];
  if (k == nsub - 1 && lane == 0) {
#if FEAT_CAPACITY_DIAG
    info[w * 6] = nit; info[w * 6 + 1] = s.ncon; info[w * 6 + 2] = s.nefc; info[w * 6 + 3] = s.unsupported;
    info[w * 6 + 4] = g.cap_con; info[w * 6 + 5] = g.cap_rows;
#else
    info[w * 4] = nit; info[w * 4 + 1] = s.ncon; info[w * 4 + 2] = s.nefc; info[w * 4 + 3] = s.unsupported;
#endif
  }
#ifdef DK_PROFILE
  __syncwarp();
  if (lane < NPROF) atomicAdd(&g_prof[lane], (unsigned long long)s.prof[lane]);
#endif
  __syncwarp();
}

// the post half: on SimN in shared memory (smem) when the world's contacts and rows fit, else on Hand::big
// (Hand::big is compiled out when SimN already covers full capacity MAXCON / NEFC, avoiding a second instantiation of
// substep_post in k_post that bloats I-cache and register spills).
__device__ __forceinline__ void post_world(unsigned char* smem, Hand& g, int w, int lane, const float* qpos,
                                           const float* qvel, const float* warm, int iterations, int k, int nsub,
                                           float* oqpos, float* oqvel, float* owarm, int* info, float* tape,
                                           float* ocon) {
#ifndef DK_SPLIT_ALL_BIG  // (debug: every world on the full-capacity state in global memory)
#if SPLIT_NCON < MAXCON || SPLIT_NEFC < NEFC
  if (min(g.ncon, MAXCON) <= SPLIT_NCON && g.nefc <= SPLIT_NEFC)
#endif
    post_world_on(*reinterpret_cast<SimN*>(smem), g, w, lane, qpos, qvel, warm, iterations, k, nsub, oqpos, oqvel,
                  owarm, info, tape, ocon, g.con_force);
#if SPLIT_NCON < MAXCON || SPLIT_NEFC < NEFC
  else
#endif
#endif
#if defined(DK_SPLIT_ALL_BIG) || SPLIT_NCON < MAXCON || SPLIT_NEFC < NEFC
    post_world_on(g.big, g, w, lane, qpos, qvel, warm, iterations, k, nsub, oqpos, oqvel, owarm, info, tape, ocon,
                  g.con_force);
#endif
}

// @section post_order

#if CV_DEFER
// k_pre_a: substep_pre PHASE 1 (kinematics, collision with the deferred pairs queued), its contacts and geom poses
// into Hand for k_ccd and k_pre
__global__ void SPLIT_PRE_BOUNDS k_pre_a(int nw, const float* qpos, const float* qvel, const float* ctrl,
                                         const float* fric, const float* com, int k, int nsub, Hand* work, int2* cvq,
                                         int* cvn, float* tape) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  SimP& s = *reinterpret_cast<SimP*>(dk_smem);
  const int lane = threadIdx.x & 31, w = blockIdx.x;
  if (w >= nw) return;
  Hand& g = work[w];
  (void)qvel;
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = qpos[(size_t)w * NQ + i];
  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];
  load_fixtures(s, com, w, lane);
#if OBJ_VEL
  obj_advance(k, c_misc[0], lane);  // (forest_engine.terrain, OBJ_VEL) the slots at the substep
#endif
  if (lane == 0) {
    s.fric = fric[w];
    s.unsupported = k ? g.unsupported : 0;
    s.M = g.M; s.con_dist = g.con_dist; s.con_pos = g.con_pos; s.con_frame = g.con_frame; s.kvoff = g.kvoff;
    s.cvq = cvq; s.cvn = cvn; s.cvcap = nw * CVQ_PER_WORLD; s.world = w;
  }
  __syncwarp();
  substep_pre<1>(s, ctrl + (size_t)w * NU, lane, nullptr);  // (no tape: k_pre writes it)
  const int n = min(s.ncon, MAXCON);
  for (int c = lane; c < n; c += 32) {
    g.con_pair[c] = s.con_pair[c]; g.con_slot[c] = s.con_slot[c]; g.con_dim[c] = s.con_dim[c];
    g.con_mu[c] = s.con_mu[c];
#if HAS_TERRAIN
    g.con_elem[c] = s.con_elem[c];  // (forest_engine.terrain)
#if TERRAIN_HF_NATIVE
    g.con_aux[c] = s.con_aux[c];
#endif
#endif
  }
  for (int i = lane; i < NGEOMC; i += 32) {
    for (int t = 0; t < 3; t++) g.gx[i][t] = s.gx[i][t];
    for (int t = 0; t < 4; t++) g.gq[i][t] = s.gq[i][t];
  }
#ifdef OFF_GPOSE
  if (tape) tape_gpose(s, tape + ((size_t)w * nsub + k) * REC_WORDS, lane);
#endif
  if (lane == 0) {
    g.ncon = s.ncon; g.min_nu_bits = s.min_nu_bits; g.unsupported = s.unsupported;
#if FEAT_CAPACITY_DIAG
    g.cap_xrows = s.cap_xrows;
#endif
  }
}

#ifndef CCD_WARPS
#define CCD_WARPS 4  // k_ccd's warps per SM while they get fewer than 32 pairs each: one per scheduler
#endif
// k_ccd: one thread per queued pair: its contacts appended to the world's. A warp takes as long as its slowest pair, so
// it gets L pairs instead of 32 while that makes at most CCD_WARPS warps per SM (GH200, 1,024 worlds: boxstack 143 ->
// 121 us, S3 200 -> 187; with 8 warps per SM 146 and 174).
// With smooth surfaces (contact.shapes.surface) their pairs have the last queue (two surfaces the one before), in the warps after the others', SURF_LANES lanes
// each: always as many, because with more a pair could find other contacts, which must not depend on the other worlds. The launch has
// at most CCD_FIT warps per SM, which fit there at once, so that none waits for a place and k_pre can start; a longer queue goes
// round (W01 hands, 1,024 worlds: the control step -2%). Not one per possible pair: the empty ones take places too
#if FEAT_SURFACES
#ifndef CCD_FIT
#define CCD_FIT 12
#endif
static inline int dk_ccd_blocks(int cap) {
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  return min((cap + 63) / 64 * (2 * CVQ_N + 2), CCD_FIT / 2 * sms);
}
#define CCD_NEXT continue
#define CCD_GRID(cap) dk_ccd_blocks(cap)
#define CCD_BLOCK 64
#else
#define CCD_NEXT return
#define CCD_GRID(cap) (cap + 63) / 64
#define CCD_BLOCK 64 * CVQ_N
#endif
__global__ void k_ccd(const int2* cvq, const int* cvn, int cap, Hand* work, const float* fric) {
  DK_RELEASE_NEXT();  // (k_pre: its smooth part needs nothing from here)
  int sms, total = 0, i = blockIdx.x * blockDim.x + threadIdx.x, q = 0;
  asm("mov.u32 %0, %%nsmid;" : "=r"(sms));
  for (int j = 0; j < CVQ_LANES; j++) total += min(cvn[j], cap);
  const int warps = min(CCD_WARPS * sms, (int)(gridDim.x * blockDim.x / 32)) - CVQ_N;  // (- the queues' partial ones)
  const int per = (total + warps - 1) / warps, L = per > 16 ? 32 : per < 2 ? 1 : 1 << (32 - __clz(per - 1));
#if FEAT_SURFACES
  int first = 0;
  for (int j = 0; j < CVQ_LANES; j++) first += (min(cvn[j], cap) + L - 1) / L;
  int need = first;  // (warps with work)
  for (int j = CVQ_LANES; j < CVQ_N; j++) need += (min(cvn[j], cap) * SURF_LANES + 31) / 32;
  for (int i0 = i; (i0 >> 5) < need; i0 += gridDim.x * blockDim.x) {
  i = i0; q = 0;
  const bool surf = (i >> 5) >= first;
  if (surf) {
    q = CVQ_LANES;
    i -= 32 * first;
#if SURF_TWO  // (pairs of two surfaces have a queue and warps of their own, before the other surfaces')
    const int two = (min(cvn[q], cap) * SURF_LANES + 31) & -32;
    if (i >= two) { i -= two; q++; }
#endif
    i /= SURF_LANES;
  } else {
#endif
  if ((i & 31) >= L) CCD_NEXT;
  i = (i >> 5) * L + (i & 31);
#if FEAT_SURFACES
  }
#endif
  for (; q < CVQ_LANES - 1; q++) {  // the queues one after the other, each from a warp of its own
    const int n = (min(cvn[q], cap) + L - 1) & -L;
    if (i < n) break;
    i -= n;
  }
  if (i >= min(cvn[q], cap)) CCD_NEXT;
  const int2 job = cvq[(size_t)q * cap + i];
  const int w = job.x, pair = job.y;
  Hand& g = work[w];
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1], t2 = c_gtype[g2];
  CSink o;
  o.n = 0; o.unsupported = 0;
#if FEAT_SURFACES
  float sp[4];
  if (surf) surf_ccd(g1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o, sp);
  else {
#endif
#if HAS_MESH
  if (t2 == 4) {
    if (t1 == 0) {
      float n[3];
      zaxis_rn(g.gq[g1], n);
      CV_PLANE(g.gx[g1], n, g2, g.gx[g2], g.gq[g2], o);
    } else {
      CV_PAIR(g1, t1, g.gx[g1], g.gq[g1], g2, t2, g.gx[g2], g.gq[g2], o);
    }
  }
#endif
#if HAS_BOX
  if (t2 == 3) box_pair(g1, t1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o);
#endif
#if FEAT_SURFACES
  }
#endif
  if (o.unsupported) atomicOr(&g.unsupported, o.unsupported);
  if (!o.n) CCD_NEXT;
  const int c0 = atomicAdd(&g.ncon, o.n);
  for (int j = 0; j < o.n; j++) {
    const int c = c0 + j;
#if FEAT_CAPACITY_DIAG
    if (c >= MAXCON) {
      atomicOr(&g.unsupported, 4);
      atomicAdd(&g.cap_xrows, CAP_ROWS(PDIM(pair)) ROLL_NR(pair));
      continue;
    }
#else
    if (c >= MAXCON) { atomicOr(&g.unsupported, 4); continue; }
#endif
    g.con_pair[c] = pair; g.con_slot[c] = (unsigned char)o.slot[j]; g.con_dim[c] = PDIM(pair);
#if HAS_TERRAIN
    g.con_elem[c] = 0;  // (forest_engine.terrain: a model pair)
#if TERRAIN_HF_NATIVE
    g.con_aux[c] = 0u;
#endif
#endif
    g.con_mu[c] = PFOOT(pair) ? fric[w] : PMU(pair);
    g.con_dist[c] = o.dist[j];
    for (int t = 0; t < 3; t++) g.con_pos[c][t] = o.pos[j][t];
    for (int t = 0; t < 9; t++) g.con_frame[c][t] = o.fr[j][t];
#ifdef OFF_SPOINT
    if (surf) for (int t = 0; t < 4; t++) g.con_sp[c][t] = sp[t];
#endif
  }
#if FEAT_SURFACES
  }
#endif
}
#endif

__global__ void SPLIT_PRE_BOUNDS k_pre(int nw, const float* qpos, const float* qvel, const float* ctrl,
                                       const float* fric, const float* com, int k, int nsub, Hand* work, float* ocon,
                                       float* tape) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  const int lane = threadIdx.x & 31, w = blockIdx.x;  // (& 31: see k_substep)
  if (w >= nw) return;
  pre_world(*reinterpret_cast<SimP*>(dk_smem), work[w], w, lane, qpos, qvel, ctrl, fric, com, k, nsub, ocon, tape);
  if (threadIdx.x >= 32) return;
#if DK_SPLIT_ORDER
  if (lane == 0) {
    int* cnt = reinterpret_cast<int*>(work + nw);
    int* order = cnt + SPLIT_NCNT + (size_t)(k & 1) * SPLIT_NBUCKET * nw;
    int b = SPLIT_NBUCKET - 1 - min(work[w].nefc >> SPLIT_ROW_SHIFT, SPLIT_NBUCKET - 1);
    order[(size_t)b * nw + atomicAdd(cnt + k * SPLIT_NBUCKET + b, 1)] = w;
  }
#endif
}

__global__ void SPLIT_POST_BOUNDS k_post(int nw, const float* qpos, const float* qvel, const float* warm,
                                         int iterations, int k, int nsub, Hand* work, float* oqpos, float* oqvel,
                                         float* owarm, int* info, float* tape, float* ocon) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  const int lane = threadIdx.x & 31;  // (& 31: see k_substep)
  int w = blockIdx.x;
  if (w >= nw) return;
#if DK_SPLIT_ORDER
  {  // block w takes the w-th world in bucket order
    const int* cnt = reinterpret_cast<const int*>(work + nw);
    w = dk_order_world(cnt + k * SPLIT_NBUCKET,
                       cnt + SPLIT_NCNT + (size_t)(k & 1) * SPLIT_NBUCKET * nw, nw, w, lane);
  }
#endif
  post_world(dk_smem, work[w], w, lane, qpos, qvel, warm, iterations, k, nsub, oqpos, oqvel, owarm, info, tape, ocon);
}

// work memory of dk_forward_split for nw worlds: nw records of struct Hand (and DK_SPLIT_ORDER's ordering memory)
// @slot iw_host_kernel
static inline size_t dk_order_bytes(int nw) {
  return DK_SPLIT_ORDER ? (SPLIT_NCNT + (size_t)2 * nw * SPLIT_NBUCKET) * sizeof(int) : 0;
}
static inline size_t dk_work_bytes(int nw) {
#if CV_DEFER
  static_assert(CVQ_N <= 4, "the counters take 16 bytes");
  return (size_t)nw * sizeof(Hand) + dk_order_bytes(nw) + 16 + (size_t)CVQ_N * nw * CVQ_PER_WORLD * sizeof(int2);
  // (counters, queues)
#else
  return (size_t)nw * sizeof(Hand) + dk_order_bytes(nw);
#endif
}
static int dk_split_only = 0;  // timing experiments (engine_step_check.py): 1 / 2 launches only k_pre / k_post, on the
                              // state the previous launches left (the results are not a forward then)
// (NablaMimic 0023) a per-world state over the 48 KB launch default below nv128's range (in double: about 55 to 64
// dofs with 128 contacts) needs the opt-in too, else the launch fails with an invalid argument
static inline void dk_smem_optin(size_t pre, size_t post) {
  static size_t setp[64] = {}, seto[64] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) return;
  if (pre > 49152 && pre > setp[dev]) {
    setp[dev] = pre;
    cudaFuncSetAttribute(k_pre, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pre);
#if CV_DEFER
    cudaFuncSetAttribute(k_pre_a, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)pre);
#endif
  }
  if (post > 49152 && post > seto[dev]) {
    seto[dev] = post;
    cudaFuncSetAttribute(k_post, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)post);
  }
}
// DK_LAUNCH's split for k_pre_a, k_ccd and k_pre: k_pre joins k_ccd on an SM only when both ask for the same one. The
// shared memory of a full SM of worlds, while the worlds need at most half of the SMs' block slots (P2P on GH200: 1,024
// worlds -5% of the forward's time); beyond, -1: the driver's choice (2,048 worlds: +4% with the split, L1 misses)
static inline int dk_pre_split(int nw, size_t pre) {
  int dev = 0, sms = 0, mem = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaDeviceGetAttribute(&mem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  if (2 * nw > SPLIT_PRE_MINB * sms) return -1;
#if FEAT_SURFACES  // only for the worlds an SM gets: the rest is L1, through which the distance grids are read (G1 with W01 hands: the
  const int per = min(SPLIT_PRE_MINB, (nw + sms - 1) / sms);  // control step -6%; without surfaces, G1 and a box: +7%)
#else
  const int per = SPLIT_PRE_MINB;
#endif
  const long long pct = (100ll * per * (long long)pre + mem - 1) / mem;
  return pct < 100 ? (int)pct : 100;
}
// one control step (k_substep's arguments) on stream st; work: dk_work_bytes(nw) bytes (16-byte aligned); smem_pre /
// smem_post: the kernels' dynamic shared memory (at least sizeof(SimP) / sizeof(SimN); more caps the worlds per SM,
// and above 48 KB needs the cudaFuncAttributeMaxDynamicSharedMemorySize opt-in)
static inline cudaError_t dk_forward_split(cudaStream_t st, int nw, const float* qpos, const float* qvel,
                                           const float* warm, const float* ctrl, const float* fric, const float* com,
                                           int iterations, int nsub, float* oqpos, float* oqvel, float* owarm,
                                           int* info, float* ocon, float* tape, void* work,
                                           size_t smem_pre = sizeof(SimP), size_t smem_post = sizeof(SimN)) {
  dk_smem_optin(smem_pre, smem_post);  // (NablaMimic 0023)
  [[maybe_unused]] const int split = DK_PDL && CV_DEFER ? dk_pre_split(nw, smem_pre) : -1;
  Hand* hand = reinterpret_cast<Hand*>(work);
#if DK_SPLIT_ORDER
  if (nsub > SPLIT_MAXSUB) return cudaErrorInvalidValue;
  if (dk_split_only != 2)  // (k_post alone reuses the previous launches' order)
    cudaMemsetAsync(hand + nw, 0, SPLIT_NCNT * sizeof(int), st);
#endif
#if CV_DEFER
  int* cvn = reinterpret_cast<int*>(reinterpret_cast<char*>(work) + (size_t)nw * sizeof(Hand) + dk_order_bytes(nw));
  int2* cvq = reinterpret_cast<int2*>(reinterpret_cast<char*>(cvn) + 16);
  const int cvcap = nw * CVQ_PER_WORLD;
#endif
#if DK_ANCHOR
  cudaMemcpy2DAsync(reinterpret_cast<char*>(hand) + offsetof(Hand, anc_tab), sizeof(Hand), warm + NV,
                    NWARM * sizeof(float), ANC_TW * MAXCON * sizeof(float), nw, cudaMemcpyDeviceToDevice, st);  // (anchor)
#endif
#if FEAT_IW
  if (dk_split_only != 2) k_iw<<<(nw + 3) / 4, 128, 0, st>>>(nw, com, hand, tape, nsub);  /* (DK_IW_HOIST) */  // (body_params)
#endif
  for (int k = 0; k < nsub; k++) {
#if CV_DEFER
    if (dk_split_only != 2) {
#if DK_SPLIT_ORDER
      cvn = reinterpret_cast<int*>(hand + nw) + SPLIT_MAXSUB * SPLIT_NBUCKET + CVQ_N * k;  // (zeroed above)
#else
      cudaMemsetAsync(cvn, 0, CVQ_N * sizeof(int), st);
#endif
      DK_LAUNCH(false, split, k_pre_a, nw, 32, smem_pre, st, nw, k ? oqpos : qpos, k ? oqvel : qvel, ctrl, fric, com,
                k, nsub, hand, cvq, cvn, tape);
#ifndef CV_NO_CCD  // (timing experiments)
      // (2 warps per queue in a block: as many blocks as with one queue; empty ones cost 0.7 us per 1,000)
      DK_LAUNCH(false, split, k_ccd, CCD_GRID(cvcap), CCD_BLOCK, 0, st, cvq, cvn, cvcap, hand, fric);
#endif
    }
#endif
    if (dk_split_only != 2)
      DK_LAUNCH(CV_DEFER, split, k_pre, nw, PRE_THREADS, smem_pre, st, nw, k ? oqpos : qpos, k ? oqvel : qvel, ctrl,
                fric, com, k, nsub, hand, ocon, tape);
    if (dk_split_only != 1)
      k_post<<<nw, 32, smem_post, st>>>(nw, k ? oqpos : qpos, k ? oqvel : qvel, k ? owarm : warm, iterations, k, nsub,
                                        hand, oqpos, oqvel, owarm, info, tape, ocon);
  }
  return cudaGetLastError();
}
