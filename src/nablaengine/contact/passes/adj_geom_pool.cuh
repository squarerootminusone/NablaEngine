// @section head
#define DK_ADJ_GEOM_POOL 1  // (forest_engine.adj_geom_pool)
#if @BB@ && !BOX_BOX_CCD
#define AGP_BB_ON 1
#else
#define AGP_BB_ON 0
#endif
#define AGP_CB_ON @CB@
#define AGP_ON (AGP_BB_ON || AGP_CB_ON)
#define AGP_BB_PAIR(pair) (AGP_BB_ON && (pair) < NPAIR && c_gtype[PG1(pair)] == 3 && c_gtype[PG2(pair)] == 3)
#define AGP_CB_PAIR(pair) (AGP_CB_ON && (pair) < NPAIR && (c_gtype[PG1(pair)] == 1 || c_gtype[PG1(pair)] == 2) && c_gtype[PG2(pair)] == 3)
#define AGP_PAIR(pair) (AGP_BB_PAIR(pair) || AGP_CB_PAIR(pair))
#define AGP_RW 100  // 0: dist, 1..3: pos, 4..12: fr, 13: ok (1 / -1), 14: br, 16..99: 12 * 7 pose tangents
#if AGP_ON
// (forest_engine.adj_geom_pool) pool buffers carved from dk_agp_buf (reserved at trace time):
//   cnt[0]: queued BB contacts, cnt[1]: queued CB contacts, cnt[2]: total res slots allocated (<= cap = wk * MAXCON)
struct AgpPool { int* cnt; int* idx; int* job_bb; int* job_cb; float* pose; float* res; int cap; };
__device__ AgpPool g_agp;
#endif
// @section dev
#if AGP_ON
__global__ void k_agp_set(AgpPool p) { g_agp = p; p.cnt[0] = p.cnt[1] = p.cnt[2] = 0; }

static inline long long agp_bytes(int nw, int nsub) {
  auto al = [](long long x) { return (x + 255) & ~(long long)255; };
  const long long wk = (long long)nw * nsub, cap = wk * MAXCON;
  return (256 + al(wk * MAXCON * (long long)sizeof(int))
          + (AGP_BB_ON ? al(cap * 4 * (long long)sizeof(int)) : 0)
          + (AGP_CB_ON ? al(cap * 4 * (long long)sizeof(int)) : 0)
          + al(wk * NGEOMC * 7 * (long long)sizeof(float))
          + al(cap * AGP_RW * (long long)sizeof(float)) + 256);
}

static inline AgpPool agp_carve(void* p, int nw, int nsub) {
  auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
  const size_t wk = (size_t)nw * nsub, cap = wk * MAXCON;
  char* q = (char*)p;
  AgpPool a{};
  a.cnt = (int*)q; q += 256;
  a.idx = (int*)q; q += al(wk * MAXCON * sizeof(int));
  if (AGP_BB_ON) { a.job_bb = (int*)q; q += al(cap * 4 * sizeof(int)); }
  if (AGP_CB_ON) { a.job_cb = (int*)q; q += al(cap * 4 * sizeof(int)); }
  a.pose = (float*)q; q += al(wk * NGEOMC * 7 * sizeof(float));
  a.res = (float*)q;
  a.cap = (int)cap;
  return a;
}

struct AgpS {  // (forest_engine.adj_geom_pool: world parameters pointer for object_size)
  const float* pw;
};

#if AGP_BB_ON
__device__ __forceinline__ void agp_bb_run(AgpS& s, int tid) {
  (void)s;
  const int ci = tid / 12, j = tid - 12 * ci;
  const int* J = g_agp.job_bb + 4 * (size_t)ci;
  const int wk = J[0], pair = J[1], slot = J[2], rslot = J[3];
  const float* P = g_agp.pose + (size_t)wk * NGEOMC * 7;
  const float (*gx)[3] = reinterpret_cast<const float (*)[3]>(P);
  const float (*gq)[4] = reinterpret_cast<const float (*)[4]>(P + 3 * NGEOMC);
  const int g1 = PG1(pair), g2 = PG2(pair);
  const float *p1 = gx[g1], *p2 = gx[g2], *sz1 = c_gsize + 3 * g1, *sz2 = c_gsize + 3 * g2;
  float R1[9], R2[9];
  quat2mat(gq[g1], R1);
  quat2mat(gq[g2], R2);
  D1 P1[3], Q1[9], P2[3], Q2[9], dd, pp[3], nn[3];
  const int b = j / 6, a = j % 3;
  const bool rot = (j % 6) >= 3;
  for (int k = 0; k < 3; k++) {
    P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
    P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
  }
  const float* R = b ? R2 : R1;
  float e[3] = {0.f, 0.f, 0.f};
  e[a] = 1.f;
  for (int c = 0; c < 3; c++) {  // ([e_a] R)_rc = (e_a x R_col c)_r
    float x[3] = {0.f, 0.f, 0.f};
    if (rot) {
      float col[3] = {R[c], R[3 + c], R[6 + c]};
      cross(e, col, x);
    }
    for (int r = 0; r < 3; r++) {
      Q1[3 * r + c] = D1(R1[3 * r + c], b == 0 ? x[r] : 0.f);
      Q2[3 * r + c] = D1(R2[3 * r + c], b == 1 ? x[r] : 0.f);
    }
  }
  const int ok = bb_slot_t<D1>(P1, Q1, sz1, P2, Q2, sz2, slot, &dd, pp, nn);
  float* out = g_agp.res + (size_t)rslot * AGP_RW;
  if (j == 0) {
    if (ok) {
      float nrm[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];
      make_frame(nrm, fr);
      __stcs(out + 0, dd.v);
      for (int k = 0; k < 3; k++) __stcs(out + 1 + k, pp[k].v);
      for (int k = 0; k < 9; k++) __stcs(out + 4 + k, fr[k]);
      __stcs(out + 13, 1.f);
      __stcs(out + 14, (!(-0.5f < nrm[1] && nrm[1] < 0.5f)) ? (float)ADJ_BR_FRAME_Z : 0.f);
    } else {
      __stcs(out + 13, -1.f);
    }
  }
  float* td = out + 16 + 7 * j;
  if (ok) {
    __stcs(td + 0, dd.d);
    for (int k = 0; k < 3; k++) { __stcs(td + 1 + k, pp[k].d); __stcs(td + 4 + k, nn[k].d); }
  } else {
    for (int k = 0; k < 7; k++) __stcs(td + k, 0.f);
  }
}

__global__ void __launch_bounds__(64) k_agp_bb(int nsub, const float* com) {
  DK_RELEASE_NEXT();
  const int n = min(g_agp.cnt[0], g_agp.cap) * 12;
  for (int tid = blockIdx.x * 64 + threadIdx.x; tid < n; tid += gridDim.x * 64) {
    AgpS s;
#ifdef PW_OFF
    s.pw = com + (size_t)(g_agp.job_bb[4 * (size_t)(tid / 12)] / nsub) * COM_STRIDE + PW_OFF;
#else
    (void)nsub; (void)com;
    s.pw = nullptr;
#endif
    agp_bb_run(s, tid);
  }
}
#endif

#if AGP_CB_ON
__device__ __forceinline__ void agp_cb_run(AgpS& s, int tid) {
  (void)s;
  const int ci = tid / 12, j = tid - 12 * ci;
  const int* J = g_agp.job_cb + 4 * (size_t)ci;
  const int wk = J[0], pair = J[1], slot = J[2], rslot = J[3];
  const float* P = g_agp.pose + (size_t)wk * NGEOMC * 7;
  const float (*gx)[3] = reinterpret_cast<const float (*)[3]>(P);
  const float (*gq)[4] = reinterpret_cast<const float (*)[4]>(P + 3 * NGEOMC);
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1];
  const int b = j / 6, a = j % 3;
  const bool rot = (j % 6) >= 3;
  float* out = g_agp.res + (size_t)rslot * AGP_RW;
  float* td = out + 16 + 7 * j;
  if (t1 == 1 && b == 0 && rot) {  // a sphere's contact does not turn with it (j != 0: b == 0 && rot)
    for (int k = 0; k < 7; k++) __stcs(td + k, 0.f);
    return;
  }
  const float *p1 = gx[g1], *p2 = gx[g2], *sz1 = c_gsize + 3 * g1, *sz2 = c_gsize + 3 * g2;
  float R2[9], a1[3] = {0.f, 0.f, 1.f};
  quat2mat(gq[g2], R2);
  if (t1 == 2) zaxis_rn(gq[g1], a1);
  float e[3] = {0.f, 0.f, 0.f}, ta[3];
  e[a] = 1.f;
  cross(e, a1, ta);
  D1 P1[3], A1[3], P2[3], Q2[9], dd, pp[3], nn[3];
  for (int k = 0; k < 3; k++) {
    P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
    A1[k] = D1(a1[k], rot && b == 0 ? ta[k] : 0.f);
    P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
  }
  for (int c = 0; c < 3; c++) {
    float col[3] = {R2[c], R2[3 + c], R2[6 + c]}, x[3];
    cross(e, col, x);
    for (int r = 0; r < 3; r++) Q2[3 * r + c] = D1(R2[3 * r + c], rot && b == 1 ? x[r] : 0.f);
  }
  const int ok = cb_slot_t<D1>(t1, slot, P1, A1, sz1, P2, Q2, sz2, &dd, pp, nn);
  if (j == 0) {
    if (ok) {
      float nrm[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];
      make_frame(nrm, fr);
      __stcs(out + 0, dd.v);
      for (int k = 0; k < 3; k++) __stcs(out + 1 + k, pp[k].v);
      for (int k = 0; k < 9; k++) __stcs(out + 4 + k, fr[k]);
      __stcs(out + 13, 1.f);
      __stcs(out + 14, (!(-0.5f < nrm[1] && nrm[1] < 0.5f)) ? (float)ADJ_BR_FRAME_Z : 0.f);
    } else {
      __stcs(out + 13, -1.f);
    }
  }
  if (ok) {
    __stcs(td + 0, dd.d);
    for (int k = 0; k < 3; k++) { __stcs(td + 1 + k, pp[k].d); __stcs(td + 4 + k, nn[k].d); }
  } else {
    for (int k = 0; k < 7; k++) __stcs(td + k, 0.f);
  }
}

__global__ void __launch_bounds__(64) k_agp_cb(int nsub, const float* com) {
  DK_RELEASE_NEXT();
  if (blockIdx.x == 0) DK_WAIT_PREV();  // (runs beside k_agp_bb and ends after it: k_adjoint waits for both)
  const int n = min(g_agp.cnt[1], g_agp.cap) * 12;
  for (int tid = blockIdx.x * 64 + threadIdx.x; tid < n; tid += gridDim.x * 64) {
    AgpS s;
#ifdef PW_OFF
    s.pw = com + (size_t)(g_agp.job_cb[4 * (size_t)(tid / 12)] / nsub) * COM_STRIDE + PW_OFF;
#else
    (void)nsub; (void)com;
    s.pw = nullptr;
#endif
    agp_cb_run(s, tid);
  }
}
#endif

// (forest_engine.adj_geom_pool) standalone prep pass for record wk = w * nsub + k: replays adj_poses + geom_poses,
// writes geom poses to g_agp.pose[wk], and queues active quadratic-zone BB / CB contacts with warp-aggregated atomics
__device__ __noinline__ void agp_pre_run(Adj& s, const float* rec, int lane, int wk) {
  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);
  for (int i = lane; i < NV; i += 32) { s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = __ldcs(rec + OFF_QACC + i); }
  for (int i = lane; i < (NEFC + 31) / 32; i += 32) s.zone[i] = __float_as_uint(__ldcs(rec + OFF_ZONE + i));
  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
  if (lane == 0) s.hdr = (int)__float_as_uint(__ldcs(rec + OFF_HDR));
  __syncwarp();
  adj_poses(s, lane);
  __syncwarp();
@GEOM_POSES@
  __syncwarp();
  {
    float* P = g_agp.pose + (size_t)wk * NGEOMC * 7;
    for (int g = lane; g < NGEOMC; g += 32) {
      for (int k = 0; k < 3; k++) __stcs(P + 3 * g + k, s.gx[g][k]);
      for (int k = 0; k < 4; k++) __stcs(P + 3 * NGEOMC + 4 * g + k, s.gq[g][k]);
    }
  }
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;
  const unsigned below = (1u << lane) - 1u;
  int ntri = 0, nquad = 0;
  (void)nquad;
#if HAS_CONDIM6
  int nroll = 0;
#endif
  int* idxb = g_agp.idx + (size_t)wk * MAXCON;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const bool on = c < ncon;
    const unsigned e = on ? s.con[c] : 0u;
    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);
@ROW_ZONE@
    const bool active = use && zone != 0u;
    const bool is_bb = active && AGP_BB_PAIR(pair);
    const bool is_cb = active && AGP_CB_PAIR(pair);
    const unsigned mbb = __ballot_sync(0xffffffffu, is_bb);
    const unsigned mcb = __ballot_sync(0xffffffffu, is_cb);
    const int nbb = __popc(mbb), ncb = __popc(mcb);
    int b_bb = 0, b_cb = 0, b_res = 0;
    if (lane == 0 && (nbb + ncb) > 0) {
      b_res = atomicAdd(g_agp.cnt + 2, nbb + ncb);
      if (nbb) b_bb = atomicAdd(g_agp.cnt + 0, nbb);
      if (ncb) b_cb = atomicAdd(g_agp.cnt + 1, ncb);
    }
    b_res = __shfl_sync(0xffffffffu, b_res, 0);
    b_bb = __shfl_sync(0xffffffffu, b_bb, 0);
    b_cb = __shfl_sync(0xffffffffu, b_cb, 0);
    int my_idx = -1;
    if (is_bb) {
      const int u = __popc(mbb & below);
      const int rslot = b_res + u, qslot = b_bb + u;
      my_idx = rslot;
      int* J = g_agp.job_bb + 4 * (size_t)qslot;
      J[0] = wk; J[1] = pair; J[2] = slot; J[3] = rslot;
    } else if (is_cb) {
      const int u = __popc(mcb & below);
      const int rslot = b_res + nbb + u, qslot = b_cb + u;
      my_idx = rslot;
      int* J = g_agp.job_cb + 4 * (size_t)qslot;
      J[0] = wk; J[1] = pair; J[2] = slot; J[3] = rslot;
    }
    if (on) idxb[c] = my_idx;
  }
}

__global__ void __launch_bounds__(32) k_agp_prep(int nw, int nsub, const float* tape, const float* com) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  Adj& s = *reinterpret_cast<Adj*>(dk_smem);
  const int lane = threadIdx.x & 31, wk = (int)blockIdx.x;
  const int w = wk / nsub;
  if (w >= nw) return;
  adj_init(s, lane);
#ifdef COM_STRIDE
  const int agp_cs = COM_STRIDE;
#else
  const int agp_cs = COM_WORDS;
#endif
  if (lane < 3) s.com[lane] = com[(size_t)w * agp_cs + lane];
  load_fixtures(s, com, w, lane);
#ifdef PW_OFF
  for (int i = lane; i < NPARAM; i += 32) s.pw[i] = com[(size_t)w * COM_STRIDE + PW_OFF + i];
#endif
  __syncwarp();
  agp_pre_run(s, tape + (size_t)wk * REC_WORDS, lane, wk);
}
#endif
// @section launch_pre
#if AGP_ON
  // (forest_engine.adj_geom_pool) prep + pooled BB/CB dual passes before k_adjoint
  {
    const int agp_ns = nsub & 0xFFFF;
    const long long agp_need = agp_bytes(nw, agp_ns);
    long long agp_have = 0;
    void* agp_mem = dk_agp_buf ? dk_agp_buf(dev, &agp_have) : nullptr;
    if (!agp_mem || agp_have < agp_need) {
      cudaStreamCaptureStatus agp_cap = cudaStreamCaptureStatusNone;
      if (dk_agp_reserve && cudaStreamIsCapturing(st, &agp_cap) == cudaSuccess
          && agp_cap == cudaStreamCaptureStatusNone) {
        const int agp_rc = dk_agp_reserve(dev, agp_need);
        if (agp_rc != 0) return agp_rc;
        agp_mem = dk_agp_buf ? dk_agp_buf(dev, &agp_have) : nullptr;
      }
    }
    if (!agp_mem || agp_have < agp_need) return (int)cudaErrorMemoryAllocation;
    AgpPool agp = agp_carve(agp_mem, nw, agp_ns);
    k_agp_set<<<1, 1, 0, st>>>(agp);
    k_agp_prep<<<nw * agp_ns, 32, sizeof(Adj), st>>>(nw, agp_ns, tape, com);
    const long long agp_blocks = ((long long)agp.cap * 12 + 63) / 64;
    const int agp_grid = (int)(agp_blocks < 1 ? 1 : (agp_blocks < 4096 ? agp_blocks : 4096));
#ifdef SURF_RW  // (contact.shapes.surface: the contacts' points)
    k_agp_surf<<<agp_grid, 64, 0, st>>>(agp_ns, com);
#endif
#if AGP_BB_ON
    k_agp_bb<<<agp_grid, 64, 0, st>>>(agp_ns, com);
#endif
#if AGP_CB_ON
    DK_LAUNCH(AGP_BB_ON, -1, k_agp_cb, agp_grid, 64, 0, st, agp_ns, com);
#endif
  }
#endif
// @section ffi

#include <mutex>
// (forest_engine.adj_geom_pool) per-device pool memory grown by dk_agp_reserve (at trace time for JAX, or lazily
// outside CUDA graph capture for PyTorch / direct C callers); a smaller earlier buffer is kept for captured graphs
static std::mutex g_agp_mu;
static constexpr int AGP_MAX_DEVICES = 16;
static void* g_agp_mem[AGP_MAX_DEVICES];
static long long g_agp_have[AGP_MAX_DEVICES];
extern "C" void* dk_agp_buf(int dev, long long* bytes) {
  std::lock_guard<std::mutex> lock(g_agp_mu);
  if (dev < 0 || dev >= AGP_MAX_DEVICES) { *bytes = 0; return nullptr; }
  *bytes = g_agp_have[dev];
  return g_agp_mem[dev];
}
extern "C" int dk_agp_reserve(int dev, long long bytes) {
  std::lock_guard<std::mutex> lock(g_agp_mu);
  if (dev < 0 || dev >= AGP_MAX_DEVICES) return (int)cudaErrorInvalidDevice;
  if (g_agp_have[dev] >= bytes) return 0;
  int old = -1;
  cudaGetDevice(&old);
  cudaError_t e = cudaSetDevice(dev);
  void* p = nullptr;
  if (e == cudaSuccess) e = cudaMalloc(&p, (size_t)bytes);
  cudaSetDevice(old);
  if (e != cudaSuccess) return (int)e;
  g_agp_mem[dev] = p;
  g_agp_have[dev] = bytes;
  return 0;
}
