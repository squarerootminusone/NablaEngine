"""Pooled contact-geometry dual passes outside k_adjoint (DK_ADJ_GEOM_POOL=1; default 0, the text unchanged).

On models with box-box (bb_box_box_t<D1>) or sphere/capsule-box (cb_segs_t<D1>) contacts, compiling those dual
replays inside k_adjoint's call graph drives k_adjoint to 255 registers/thread (8 worlds/SM = 1,056 worlds/wave on
GH200) and ~360-400 KB SASS (above Hopper's 128 KB L1 I-cache, 70%+ instruction-fetch stalls).

Because contact-geometry replay and its 12 pose-direction tangents depend only on the forward tape's qpos, contact
table, zone bits and per-world object_size (not on reverse cotangents), this pass lifts them into standalone kernels
launched before k_adjoint inside the same CUDA graph:
  1. k_agp_prep (grid nw * nsub, 32 threads/block): replays adj_poses + geom_poses for every world-substep, writes
     geom poses to the pool, and queues active quadratic-zone box-box and sphere/capsule-box contacts into separate
     contiguous queues (zero warp divergence across pair classes; capacity nw * nsub * MAXCON, no overflow possible).
  2. k_agp_bb / k_agp_cb (grid-stride, 64 threads/block, 12 threads per active contact): each kernel compiles only its
     own primitive's D1 pass (fits inside L1 I-cache), writing values (dist, pos, frame, br) and 12 * 7 tangents.
  3. k_adjoint: has all call edges to bb_slot_t<D1>, cb_slot_t<D1>, bb_coop and cb_coop stripped (in production; debug
     builds keep them), loads values and tangents from the pool, contracts with (cot, nbar) in the exact same order,
     and stays in the ~128-register forest_adj_light regime (up to 16 worlds/SM = 2,112 worlds/wave on GH200).

Bitwise equal to the unpooled adjoint (exact same D1/RF arithmetic and contact reduction order)."""
import re

from nablaengine import config

VAR = "DK_ADJ_GEOM_POOL"


def enabled():
    """$DK_ADJ_GEOM_POOL: 1 lifts box-box and sphere/capsule-box duals out of k_adjoint, 0 (default) unchanged."""
    v = (config.env.get(VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: must be 0 or 1")
    return v == "1"


def active(m, terrain=None, surrogate=False, noslip=False):
    """True when DK_ADJ_GEOM_POOL=1 applies to forest model m."""
    if not enabled() or terrain is not None or surrogate or noslip or m.nv > 64:
        return False
    from nablaengine.forest_engine import model_hooks
    return bool(model_hooks.box_prim(m) or model_hooks.has_sphere_box(m) or model_hooks.has_capsule_box(m))


HEAD = r"""#define DK_ADJ_GEOM_POOL 1  // (forest_engine.adj_geom_pool)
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
"""

POOL_DEVICE = r"""#if AGP_ON
__global__ void k_agp_set(AgpPool p) { g_agp = p; }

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
__device__ __noinline__ void agp_bb_run(AgpS& s, int tid) {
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
__device__ __noinline__ void agp_cb_run(AgpS& s, int tid) {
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
"""


def _extract_block(src, start_anchor, end_anchor, what):
    if src.count(start_anchor) != 1:
        raise RuntimeError(f"adj_geom_pool: {what} start anchor found {src.count(start_anchor)} times")
    i = src.index(start_anchor)
    j = src.index(end_anchor, i)
    return src[i:j]


def _wrap_geom_branch(src, start_anchor, macro_guard, what):
    """Wrap an `if (...) { ... return br;\n  }\n` branch inside adj_contact_geom with `#if !<macro> || defined(DK_ADJ_DEBUG)`."""
    if src.count(start_anchor) != 1:
        raise RuntimeError(f"adj_geom_pool: {what} branch found {src.count(start_anchor)} times")
    i = src.index(start_anchor)
    end_tok = "    return br;\n  }\n"
    j = src.index(end_tok, i) + len(end_tok)
    body = src[i:j]
    return src[:i] + f"#if !{macro_guard} || defined(DK_ADJ_DEBUG)\n" + body + "#endif\n" + src[j:]


def apply(src, m, terrain=None, surrogate=False, noslip=False):
    """Apply pooled box-box / sphere-capsule-box contact-geometry VJPs to adjoint.cuda_source's text
    (placed after elliptic / equality / world_params / body_params and BEFORE object_size / rows4095 / con512)."""
    if not active(m, terrain=terrain, surrogate=surrogate, noslip=noslip):
        return src
    from nablaengine.forest_engine import model_hooks
    bb = bool(model_hooks.box_prim(m))
    cb = bool(model_hooks.has_sphere_box(m) or model_hooks.has_capsule_box(m))

    # 1. Extract exact geom_poses and contact row/zone calculation from adj_contacts (already edited by elliptic/equality)
    adj_fn = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
    if src.count(adj_fn) != 1:
        raise RuntimeError("adj_geom_pool: adj_contacts not found once")
    ia = src.index(adj_fn)
    gp_start = src.index("  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)\n", ia)
    gp_end = src.index("\n  }\n", gp_start) + len("\n  }\n")
    geom_poses = src[gp_start:gp_end].replace("// geom_poses (step.py)", "// (adj_geom_pool: adj_contacts' geom poses)")

    b3_tok = "    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);\n"
    rz_start = src.index(b3_tok, ia) + len(b3_tok)
    rz_end = src.index("    bool bad = false;\n", rz_start)
    row_zone = src[rz_start:rz_end]

    # 2. Insert HEAD macros before adj_contact_geom (and before BB_COOP_ON / CB_COOP_ON checks)
    head = HEAD.replace("@BB@", str(int(bb))).replace("@CB@", str(int(cb)))
    geom_decl = "__device__ __noinline__ int adj_contact_geom("
    # Put HEAD right before the earliest of CYC_FN / CB_COOP_ON / BB_COOP_ON / adj_contact_geom
    anchors = [a for a in (
        "#ifndef DK_CAPBOX_COOP\n",
        "#ifndef DK_CONTACT_COOP\n",
        geom_decl,
    ) if a in src]
    pos = min(src.index(a) for a in anchors)
    src = src[:pos] + head + src[pos:]

    # 3. Disable in-kernel bb_coop and cb_coop when AGP handles those pair classes (removes their call edges + dead code)
    if bb and "#define BB_COOP_ON 1  // box-box contacts" in src:
        src = src.replace("#define BB_COOP_ON 1  // box-box contacts",
                          "#define BB_COOP_ON (!AGP_BB_ON)  // (adj_geom_pool disables in-kernel bb_coop)")
    if cb and "#define CB_COOP_ON DK_CAPBOX_COOP\n" in src:
        src = src.replace("#define CB_COOP_ON DK_CAPBOX_COOP\n",
                          "#define CB_COOP_ON (DK_CAPBOX_COOP && !AGP_CB_ON)  // (adj_geom_pool disables in-kernel cb_coop)\n")

    # 4. Strip inline box-box and sphere/capsule-box branches from adj_contact_geom in production (!DK_ADJ_DEBUG)
    if bb:
        src = _wrap_geom_branch(src, "  if (t1 == 3 && t2 == 3) {  // box-box, the separating-axis primitive",
                                "AGP_BB_ON", "box-box primitive")
    if cb:
        src = _wrap_geom_branch(src, "  if ((t1 == 1 || t1 == 2) && t2 == 3) {  // sphere-box / capsule-box contact",
                                "AGP_CB_ON", "capbox")

    # 5. Add s.agp_wk to struct Adj and populate in k_adjoint's substep loop
    hdr_field = "  int hdr;  // the record's header: ncon | nefc << 8 | nlim << 18 | niter << 24\n"
    if src.count(hdr_field) != 1:
        raise RuntimeError("adj_geom_pool: Adj::hdr not found once")
    src = src.replace(hdr_field, hdr_field + "  int agp_wk;  // (adj_geom_pool) the record's index w * nsub + k\n", 1)

    r_set = "    const size_t r = (size_t)w * nsub + k;\n"
    if src.count(r_set) != 1:
        raise RuntimeError("adj_geom_pool: k_adjoint substep record index not found once")
    src = src.replace(r_set, r_set + "    s.agp_wk = (int)r;  // (adj_geom_pool)\n", 1)

    # 6. Hook adj_contact_one: load replay values & contract tangents from g_agp for pooled pairs
    mt_rep = re.search(r"\n( *)(const int br = (adj_pair_geom(?:_aux)?\(pair, slot, [^\n]*\));\n)", src)
    if mt_rep is None or src.count(mt_rep.group(2)) != 1:
        raise RuntimeError("adj_geom_pool: no single replay call in adj_contact_one")
    ind = mt_rep.group(1)
    call_rep = mt_rep.group(3)
    rep_new = (
        f"{ind}int br = -1;\n"
        f"{ind}int agp_slot = -1;\n"
        f"#if AGP_ON\n"
        f"{ind}if (!dbg && AGP_PAIR(pair) && g_agp.idx) {{\n"
        f"{ind}  agp_slot = g_agp.idx[(size_t)s.agp_wk * MAXCON + c];\n"
        f"{ind}  if (agp_slot >= 0) {{\n"
        f"{ind}    const float* ar_ = g_agp.res + (size_t)agp_slot * AGP_RW;\n"
        f"{ind}    if (__ldcs(ar_ + 13) > 0.f) {{\n"
        f"{ind}      d = __ldcs(ar_ + 0);\n"
        f"{ind}      for (int t = 0; t < 3; t++) p[t] = __ldcs(ar_ + 1 + t);\n"
        f"{ind}      for (int t = 0; t < 9; t++) fr[t] = __ldcs(ar_ + 4 + t);\n"
        f"{ind}      nu = __int_as_float(0x7f800000);\n"
        f"{ind}      br = (int)__ldcs(ar_ + 14);\n"
        f"{ind}    }}\n"
        f"{ind}  }}\n"
        f"{ind}}} else\n"
        f"#endif\n"
        f"{ind}{{ br = {call_rep}; }}\n"
    )
    src = src[:mt_rep.start() + 1] + rep_new + src[mt_rep.end():]

    mt_vjp = re.search(r"\n( *)__syncwarp\(__activemask\(\)\);\n\1(adj_pair_geom(?:_aux)?\(pair, slot, [^\n]*cot, gb[^\n]*\);)\n", src)
    if mt_vjp is None:
        raise RuntimeError("adj_geom_pool: no VJP adj_pair_geom call in adj_contact_one")
    ind2 = mt_vjp.group(1)
    call_vjp = mt_vjp.group(2)
    vjp_new = (
        f"#if AGP_ON\n"
        f"{ind2}if (agp_slot >= 0) {{\n"
        f"{ind2}  const float* at_ = g_agp.res + (size_t)agp_slot * AGP_RW + 16;\n"
        f"{ind2}  float nbar[3];\n"
        f"{ind2}  make_frame_vjp(fr, cot + 4, nbar);\n"
        f"{ind2}  for (int j = 0; j < 12; j++) {{\n"
        f"{ind2}    float gv_ = cot[0] * __ldcs(at_ + 7 * j);\n"
        f"{ind2}    for (int q = 0; q < 3; q++)\n"
        f"{ind2}      gv_ += cot[1 + q] * __ldcs(at_ + 7 * j + 1 + q) + nbar[q] * __ldcs(at_ + 7 * j + 4 + q);\n"
        f"{ind2}    gb[j] = gv_;\n"
        f"{ind2}  }}\n"
        f"{ind2}}} else\n"
        f"#endif\n"
        f"{ind2}{{\n"
        f"{ind2}  __syncwarp(__activemask());\n"
        f"{ind2}  {call_vjp}\n"
        f"{ind2}}}\n"
    )
    src = src[:mt_vjp.start() + 1] + vjp_new + src[mt_vjp.end():]

    # 7. Emit pool kernels right before k_adjoint and opt-in k_agp_prep's dynamic shared memory in adj_launch_smem
    pool_code = POOL_DEVICE.replace("@GEOM_POSES@\n", geom_poses).replace("@ROW_ZONE@\n", row_zone)
    k_decl = "__global__ void k_adjoint("
    if src.count(k_decl) != 1:
        raise RuntimeError("adj_geom_pool: k_adjoint declaration not found once")
    src = src.replace(k_decl, pool_code + k_decl, 1)

    smem_attr = "  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_adjoint, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n"
    if src.count(smem_attr) != 1:
        raise RuntimeError("adj_geom_pool: adj_launch_smem setAttribute not found once")
    src = src.replace(
        smem_attr,
        smem_attr
        + "#if AGP_ON\n"
        + "  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_agp_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Adj));\n"
        + "#endif\n",
        1,
    )
    return src


# ---- FFI unit launch & buffer reservation (exact analogue of contact_coop.pool_unit / FFI_POOL) ------------------
LAUNCH = "  k_adjoint<<<nw, 32, g_adj_smem[dev], st>>>(nw, nsub, "
LAUNCH_PRE = r"""#if AGP_ON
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
    cudaMemsetAsync(agp.cnt, 0, 3 * sizeof(int), st);
    k_agp_set<<<1, 1, 0, st>>>(agp);
    k_agp_prep<<<nw * agp_ns, 32, sizeof(Adj), st>>>(nw, agp_ns, tape, com);
    const long long agp_blocks = ((long long)agp.cap * 12 + 63) / 64;
    const int agp_grid = (int)(agp_blocks < 1 ? 1 : (agp_blocks < 4096 ? agp_blocks : 4096));
#if AGP_BB_ON
    k_agp_bb<<<agp_grid, 64, 0, st>>>(agp_ns, com);
#endif
#if AGP_CB_ON
    k_agp_cb<<<agp_grid, 64, 0, st>>>(agp_ns, com);
#endif
  }
#endif
"""

UNIT_DECL = ('extern "C" __attribute__((weak)) void* dk_agp_buf(int dev, long long* bytes);  '
             '// (forest_engine.adj_geom_pool: the FFI unit\'s)\n'
             'extern "C" __attribute__((weak)) int dk_agp_reserve(int dev, long long bytes);  '
             '// (forest_engine.adj_geom_pool: lazy reserve outside CUDA graph capture)\n')


def pool_unit(t):
    """A variant unit's text with adj_geom_pool's pre-kernel launches and <pfx>_agp_bytes(nw, nsub)."""
    if t.count(LAUNCH) != 1:
        raise RuntimeError("adj_geom_pool.pool_unit: k_adjoint launch not found once")
    i = t.index(LAUNCH)
    t = t[:i] + LAUNCH_PRE + t[i:]
    k = t.index('extern "C" int ')
    pfx = t[k:].split("(", 1)[0].split()[-1].rsplit("_", 1)[0]
    exp = (f'extern "C" long long {pfx}_agp_bytes(int nw, int nsub) {{ return agp_bytes(nw, nsub); }}  '
           '// (forest_engine.adj_geom_pool)\n')
    return t[:k] + UNIT_DECL + exp + t[k:]


FFI_POOL = r"""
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
"""
