"""Cooperative VJP passes of the forest engine's adjoint for the costly contact replays (DK_CONTACT_COOP, default 1).

adj_contacts runs one lane per contact, and adj_contact_one replays each contact's collision over duals on its own lane:
a box-box contact of the separating-axis primitive (model_hooks.ADJ_BOX_BOX_PRIM) once per pose direction (12 D1 runs
of bb_slot_t), a convex pair with a cylinder (g1_engine.cylccd, kind-0 record: the full GJK / EPA search) in
12 / CY_NT dual passes (DN; D1 with CY_NT 1). The warp waits for its slowest lane, so these lanes set the kernel's
time. Here the VJP call of such a contact returns at once and adj_contact_one keeps its record (cot[0..3],
nbar = make_frame_vjp(fr, cot + 4), a marker in cw[19]); after the batch's calls

  bb_coop: the batch's box-box contacts' 12 directions as one job each, spread over the warp (bb_dir: the loop body of
           ADJ_BOX_BOX_PRIM for one direction);
  cy_coop: per cylinder pair of the batch, its 12 / CY_NT dual passes as one job each (cy_dir: cyc_adj's pass, the
           full search, rec null), every one of the pair's contacts in the batch read from the same pass,

and each contact's lane gathers its 12 directions and applies geom_to_body_vjp as adj_contact_one did. Every value is
computed by the same expressions on the same inputs as before, so the gradients are the lane-serial ones' (bitwise
where nvcc contracts the same FMAs). $DK_FOREST_CONTACT_COOP=0 leaves the text unchanged (the previous build)."""
import re
from nablaengine import config

VAR = "DK_FOREST_CONTACT_COOP"

CYL_T = "((t1) == 2 && (t2) == 5) || ((t1) == 5 && ((t2) == 5 || (t2) == 3))"  # forest_engine.cylinder.CCD_COND

HEAD = r"""#ifndef DK_CONTACT_COOP
#define DK_CONTACT_COOP 1  // (forest_engine.contact_coop)
#endif
#if DK_CONTACT_COOP && @BB@ && !BOX_BOX_CCD
#define BB_COOP_ON 1  // box-box contacts of the separating-axis primitive: bb_coop
#else
#define BB_COOP_ON 0
#endif
#if DK_CONTACT_COOP && @CY@
#define CY_COOP_ON 1  // convex pairs with a cylinder: cy_coop
#else
#define CY_COOP_ON 0
#endif
#define CT_COOP_ON (BB_COOP_ON || CY_COOP_ON)
#ifndef CY_PRE
#define CY_PRE 1  // cy_pre: a batch's cylinder-pair passes before adj_contact_one, which takes their values (no replay)
#endif
#define CY_PRE_ON (CY_COOP_ON && CY_PRE)
#ifndef CY_POOL
#define CY_POOL 0  // (DK_CY_POOL=1: cy_pre's jobs pooled over all worlds and substeps before k_adjoint, cy_pool below)
#endif
#define CY_POOL_ON (CY_PRE_ON && CY_POOL)
#define CY_PRE_R 3  // rounds of 32 jobs cy_pre keeps (a batch with more takes the replay and cy_coop's passes)
#ifndef CT_TEST_SKIP
#define CT_TEST_SKIP 0  // (timing tests only: bit 1 skips bb_coop's jobs, bit 2 cy_coop's; their gradients then 0)
#endif
#define BB_COOP_T(t1, t2) (BB_COOP_ON && (t1) == 3 && (t2) == 3)
#define CY_COOP_T(t1, t2) (CY_COOP_ON && (@CYL_T@))
#define BB_COOP_PAIR(pair) ((pair) < NPAIR && BB_COOP_T(c_gtype[PG1(pair)], c_gtype[PG2(pair)]))
#define CY_COOP_PAIR(pair) ((pair) < NPAIR && CY_COOP_T(c_gtype[PG1(pair)], c_gtype[PG2(pair)]))
"""

BB_DEFER = """#if BB_COOP_ON
    if (cot) return 0;  // (the VJP: adj_contacts' cooperative pass, bb_coop; forest_engine.contact_coop)
#endif
"""

CY_DEFER = """#if CY_COOP_ON
    if (cot && CY_COOP_T(t1, t2)) return br;  // (the VJP: adj_contacts' cooperative pass, cy_coop; a cylinder pair's
    // record is kind 0: cyc_adj's passes run the full search; forest_engine.contact_coop)
#endif
"""

G2B = ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
       "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n")
G2B_NEW = ("#if CT_COOP_ON\n"
           "    if (BB_COOP_PAIR(pair) || CY_COOP_PAIR(pair)) {  // the record for bb_coop / cy_coop "
           "(forest_engine.contact_coop),\n"
           "      for (int t = 0; t < 4; t++) fg[t] = cot[t];   // marked in fg[7]\n"
           "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
           "      fg[7] = 1.f;\n"
           "    } else\n"
           "#endif\n"
           "    {\n" + G2B + "    }\n")

SKIP = "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n"
CALLS = ("#if CT_COOP_ON  // (forest_engine.contact_coop: the deferred VJPs, marked in cw[19] by adj_contact_one)\n"
         "    bb_coop(s, lane, on && BB_COOP_PAIR(pair) && cw[19] != 0.f, pair, slot, cw);\n"
         "#if CY_PRE_ON\n"
         "    if (cyp) cy_post(s, lane, use && (zone || dbg) && CY_COOP_PAIR(pair), pair, cw, cyt);\n"
         "    else\n"
         "#endif\n"
         "    cy_coop(s, lane, on && CY_COOP_PAIR(pair) && cw[19] != 0.f, pair, slot, cw);\n"
         "#endif\n")

CW = ("    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles\n#pragma unroll\n"
      "    for (int k = 0; k < CS_N; k++) cw[k] = 0.f;\n")
PRE_CALL = ("#if CY_PRE_ON  // (forest_engine.contact_coop) the batch's cylinder pairs' passes: values into cw[0..13], "
            "tangents into cyt\n"
            "    float cyt[CY_PRE_R][4][7][CY_NT];\n"
            "    const bool cyp = cy_pre(s, lane, use && (zone || dbg) && CY_COOP_PAIR(pair), pair, slot, cw, cyt, c0 >> 5);\n"
            "#endif\n")
REC = "  if (!rec) { rec = &lrec; rec->kind = -1; }\n"
REC_PRE = """#if CY_PRE_ON
  if (!cot && rec->kind == 3) {  // (forest_engine.contact_coop) cy_pre's values: the replay's (its pass' values)
    *dist = rec->dist;
    for (int k = 0; k < 3; k++) pos[k] = rec->pos[k];
    for (int k = 0; k < 9; k++) fr[k] = rec->fr[k];
    return 0;
  }
  if (!cot && rec->kind == -3) { rec->kind = -1; return -1; }  // (cy_pre: no contact `slot`)
#endif
"""
ONE_PRE = """#if CY_PRE_ON
@I@if (CY_COOP_PAIR(pair) && cs[13] != 0.f) {  // (forest_engine.contact_coop) cy_pre's values for the replay call
@I@  crec.kind = cs[13] > 0.f ? 3 : -3;
@I@  crec.dist = cs[0];
@I@  for (int k = 0; k < 3; k++) crec.pos[k] = cs[1 + k];
@I@  for (int k = 0; k < 9; k++) crec.fr[k] = cs[4 + k];
@I@  for (int k = 0; k < 14; k++) cs[k] = 0.f;
@I@}
#endif
"""

DEVICE = r"""#if CT_COOP_ON
// (forest_engine.contact_coop) adj_contact_one's geom_to_body_vjp of a deferred contact's pose cotangents gb[12] into
// cw[12..23]
__device__ __forceinline__ void ct_g2b(Adj& s, int pair, const float* gb, float* cw) {
  const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
  float fg[12];
  for (int t = 0; t < 12; t++) fg[t] = 0.f;
  if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);
  geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
  for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
}
#endif
#if BB_COOP_ON
// (forest_engine.contact_coop) direction j of box-box contact (pair, slot)'s VJP, gb[j] of ADJ_BOX_BOX_PRIM's loop;
// rec: cot[0..3], nbar
__device__ __noinline__ float bb_dir(const float (*gx)[3], const float (*gq)[4], int pair, int slot, int j,
                                     const float* rec) {
  const int g1 = PG1(pair), g2 = PG2(pair);
  const float *p1 = gx[g1], *p2 = gx[g2], *sz1 = c_gsize + 3 * g1, *sz2 = c_gsize + 3 * g2, *cot = rec, *nbar = rec + 4;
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
  for (int r = 0; r < 3; r++)
    for (int c = 0; c < 3; c++) {  // ([e_a] R)_rc = (e_a x R_col c)_r
      const float* R = b ? R2 : R1;
      float e[3] = {0.f, 0.f, 0.f}, col[3] = {R[c], R[3 + c], R[6 + c]}, x[3];
      e[a] = 1.f;
      cross(e, col, x);
      Q1[3 * r + c] = D1(R1[3 * r + c], rot && b == 0 ? x[r] : 0.f);
      Q2[3 * r + c] = D1(R2[3 * r + c], rot && b == 1 ? x[r] : 0.f);
    }
  bb_slot_t<D1>(P1, Q1, sz1, P2, Q2, sz2, slot, &dd, pp, nn);
  float g = cot[0] * dd.d;
  for (int k = 0; k < 3; k++) g += cot[1 + k] * pp[k].d + nbar[k] * nn[k].d;
  return g;
}
// (forest_engine.contact_coop) the batch's box-box contacts whose VJP adj_contact_one deferred (mine: this lane's
// contact (pair, slot), its record in cw[12..18]): 12 jobs (directions) per contact over the warp, their pose
// cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void bb_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw) {
  const unsigned m = __ballot_sync(0xffffffffu, mine);
  if (!m) return;  // (uniform)
  const int nt = 12 * __popc(m), u0 = __popc(m & ((1u << lane) - 1u));  // jobs; this lane's contact
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
#pragma unroll 1
  for (int i0 = 0; i0 < nt; i0 += 32) {  // (uniform)
    const int t = i0 + lane, u = t < nt ? t / 12 : 0, j = t - 12 * u;
    int c = 0;  // the lane of contact u: the last lane c with contacts(lanes < c) <= u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(m & ((1u << (c + b)) - 1u)) <= u) c += b;
    const int pr = __shfl_sync(0xffffffffu, pair, c), sl = __shfl_sync(0xffffffffu, slot, c);
    float rec[7];
#pragma unroll
    for (int k = 0; k < 7; k++) rec[k] = __shfl_sync(0xffffffffu, cw[12 + k], c);
    float g = 0.f;
    if (t < nt && !(CT_TEST_SKIP & 1)) g = bb_dir(s.gx, s.gq, pr, sl, j, rec);
#pragma unroll
    for (int k = 0; k < 12; k++) {  // direction k of this lane's contact: job 12 u0 + k
      const int sk = 12 * u0 + k - i0;
      const float x = __shfl_sync(0xffffffffu, g, sk & 31);
      if (mine && sk >= 0 && sk < 32) gb[k] = x;
    }
  }
  if (mine) ct_g2b(s, pair, gb, cw);
}
#else
__device__ __forceinline__ void bb_coop(Adj&, int, bool, int, int, float*) {}
#endif
#if CY_COOP_ON
#define CY_NJ (12 / CY_NT)  // jobs (direction groups) per pair
#if CY_NT > 1  // cyc_adj's dual type and its tangent k
#define CY_DUAL DN
#define CY_D(x, k) DN_D(x, k)
#else
#define CY_DUAL D1
#define CY_D(x, k) ((x).d)
#endif
// (forest_engine.contact_coop) job jj of convex cylinder pair `pair`: cyc_adj's dual pass along pose directions
// CY_NT jj .. CY_NT jj + CY_NT - 1 (the full search: a cylinder pair's record is kind 0); out[i][k] = cyc_adj's
// gb[CY_NT jj + k] of the pair's contact i < nm (slot sl[i], record cr[i]: cot[0..3], nbar), 0 for i >= nm
__device__ __noinline__ void cy_dir(const float (*gx)[3], const float (*gq)[4], int pair, int jj, int nm,
                                    const int* sl, const float (*cr)[7], float (*out)[CY_NT]) {
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = CYT(c_gtype[g1]), t2 = CYT(c_gtype[g2]);
  const float *p1 = gx[g1], *p2 = gx[g2], *s1 = c_gsize + 3 * g1, *s2 = c_gsize + 3 * g2;
  float R1[9], R2[9];
  quat2mat(gq[g1], R1);
  quat2mat(gq[g2], R2);
  const int j0 = CY_NT * jj;
  CY_DUAL P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
  cyc_geom<CY_DUAL>(t1, p1, R1, s1, P1, Q1, S1);
  cyc_geom<CY_DUAL>(t2, p2, R2, s2, P2, Q2, S2);
  for (int k = 0; k < CY_NT; k++) {
    const int j = j0 + k, g = j / 6, jd = j % 6;  // geom g, direction jd
    const float* R = g == 0 ? R1 : R2;
    float ea[3] = {0.f, 0.f, 0.f};
    ea[jd % 3] = 1.f;
    CY_DUAL* P = g == 0 ? P1 : P2;
    CY_DUAL* Q = g == 0 ? Q1 : Q2;
    if (jd < 3) CY_D(P[jd], k) = 1.f;
    else
      for (int cc = 0; cc < 3; cc++) {  // d col = e x col
        float col[3] = {R[cc], R[3 + cc], R[6 + cc]}, dc[3];
        cross(ea, col, dc);
        for (int r = 0; r < 3; r++) CY_D(Q[3 * r + cc], k) = dc[r];
      }
  }
  cycd::Sink d;
  cycd::cy_pair(cyc_cgeom<cycd::CGeom, CY_DUAL>(t1, g1, P1, Q1, S1),
                cyc_cgeom<cycd::CGeom, CY_DUAL>(t2, g2, P2, Q2, S2), d, nullptr, false);
#pragma unroll
  for (int i = 0; i < 4; i++) {  // (CY_SINK_MAX 4)
    int cd = -1;
    if (i < nm)
      for (int q = 0; q < d.n; q++) if (d.slot[q] == sl[i]) cd = q;
    const float *cot = cr[i], *nbar = cr[i] + 4;
    for (int k = 0; k < CY_NT; k++) {
      if (cd < 0) { out[i][k] = 0.f; continue; }  // (not reached for i < nm: the replay's values are the forward's)
      float gj = cot[0] * CY_D(d.dist[cd], k);
      for (int t = 0; t < 3; t++) gj += cot[1 + t] * CY_D(d.pos[cd][t], k) + nbar[t] * CY_D(d.nrm[cd][t], k);
      out[i][k] = gj;
    }
  }
}
// (forest_engine.contact_coop) the batch's cylinder-pair contacts whose VJP adj_contact_one deferred (mine: this lane's
// contact (pair, slot), its record in cw[12..18]): per pair CY_NJ jobs (cy_dir) over the warp, each pass read by all of
// the pair's contacts, their pose cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void cy_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw) {
  if (!__ballot_sync(0xffffffffu, mine)) return;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);  // this lane's pair's lanes
  const int ld = __ffs(grp) - 1;
  const bool lead = mine && ld == lane;
  const unsigned L = __ballot_sync(0xffffffffu, lead);
  const int nj = CY_NJ * __popc(L), u0 = __popc(L & ((1u << ld) - 1u));  // jobs; this lane's pair's index
  const int ci = __popc(grp & ((1u << lane) - 1u));  // this contact's index among its pair's lanes
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
#pragma unroll 1
  for (int i0 = 0; i0 < nj; i0 += 32) {  // (uniform)
    const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0, jj = t - CY_NJ * u;
    int c = 0;  // the leader lane of pair u: the last lane c with leaders(lanes < c) <= u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(L & ((1u << (c + b)) - 1u)) <= u) c += b;
    const unsigned gm = __shfl_sync(0xffffffffu, grp, c);
    const int pr = __shfl_sync(0xffffffffu, pair, c);
    int sl[4], nm = 0;
    float cr[4][7];
    unsigned mm = gm;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the pair's contacts in lane order (CY_SINK_MAX 4)
      const int src = mm ? __ffs(mm) - 1 : c;
      sl[i] = __shfl_sync(0xffffffffu, slot, src);
#pragma unroll
      for (int k = 0; k < 7; k++) cr[i][k] = __shfl_sync(0xffffffffu, cw[12 + k], src);
      if (mm) { nm++; mm &= mm - 1u; }
    }
    float out[4][CY_NT];
    if (t < nj && !(CT_TEST_SKIP & 2)) {
      cy_dir(s.gx, s.gq, pr, jj, nm, sl, cr, out);
    } else {
      for (int i = 0; i < 4; i++)
        for (int k = 0; k < CY_NT; k++) out[i][k] = 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int k = 0; k < 12; k++) {  // direction k of this lane's contact: job CY_NJ u0 + k / CY_NT, tangent k % CY_NT
        const int sk = CY_NJ * u0 + k / CY_NT - i0;
        const float x = __shfl_sync(0xffffffffu, out[i][k % CY_NT], sk & 31);
        if (mine && ci == i && sk >= 0 && sk < 32) gb[k] = x;
      }
  }
  if (mine) ct_g2b(s, pair, gb, cw);
}
#if CY_PRE_ON
// (forest_engine.contact_coop) cy_dir's pass without the cotangents: per contact i < nm of the pair (slot sl[i]) its
// values val[i] (dist, pos, frame: the replay's bits; val[i][13] 1, or -1 where the pass has no contact `slot`) and
// tangents tan[i] (dist, pos, normal) along directions CY_NT jj .. CY_NT jj + CY_NT - 1
__device__ __noinline__ void cy_job(const float (*gx)[3], const float (*gq)[4], int pair, int jj, int nm,
                                    const int* sl, float (*val)[14], float (*tan)[7][CY_NT]) {
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = CYT(c_gtype[g1]), t2 = CYT(c_gtype[g2]);
  const float *p1 = gx[g1], *p2 = gx[g2], *s1 = c_gsize + 3 * g1, *s2 = c_gsize + 3 * g2;
  float R1[9], R2[9];
  quat2mat(gq[g1], R1);
  quat2mat(gq[g2], R2);
  const int j0 = CY_NT * jj;
  CY_DUAL P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
  cyc_geom<CY_DUAL>(t1, p1, R1, s1, P1, Q1, S1);
  cyc_geom<CY_DUAL>(t2, p2, R2, s2, P2, Q2, S2);
  for (int k = 0; k < CY_NT; k++) {
    const int j = j0 + k, g = j / 6, jd = j % 6;  // geom g, direction jd
    const float* R = g == 0 ? R1 : R2;
    float ea[3] = {0.f, 0.f, 0.f};
    ea[jd % 3] = 1.f;
    CY_DUAL* P = g == 0 ? P1 : P2;
    CY_DUAL* Q = g == 0 ? Q1 : Q2;
    if (jd < 3) CY_D(P[jd], k) = 1.f;
    else
      for (int cc = 0; cc < 3; cc++) {  // d col = e x col
        float col[3] = {R[cc], R[3 + cc], R[6 + cc]}, dc[3];
        cross(ea, col, dc);
        for (int r = 0; r < 3; r++) CY_D(Q[3 * r + cc], k) = dc[r];
      }
  }
  cycd::Sink d;
  cycd::cy_pair(cyc_cgeom<cycd::CGeom, CY_DUAL>(t1, g1, P1, Q1, S1),
                cyc_cgeom<cycd::CGeom, CY_DUAL>(t2, g2, P2, Q2, S2), d, nullptr, false);
  for (int i = 0; i < 4; i++) {
    int cd = -1;
    if (i < nm)
      for (int q = 0; q < d.n; q++) if (d.slot[q] == sl[i]) cd = q;
    for (int v = 0; v < 14; v++) val[i][v] = 0.f;
    for (int o = 0; o < 7; o++)
      for (int k = 0; k < CY_NT; k++) tan[i][o][k] = 0.f;
    if (i < nm) val[i][13] = cd < 0 ? -1.f : 1.f;
    if (cd < 0) continue;
    val[i][0] = d.dist[cd].v;
    for (int t = 0; t < 3; t++) val[i][1 + t] = d.pos[cd][t].v;
    for (int t = 0; t < 9; t++) val[i][4 + t] = d.fr[cd][t].v;
    for (int k = 0; k < CY_NT; k++) {
      tan[i][0][k] = CY_D(d.dist[cd], k);
      for (int t = 0; t < 3; t++) { tan[i][1 + t][k] = CY_D(d.pos[cd][t], k); tan[i][4 + t][k] = CY_D(d.nrm[cd][t], k); }
    }
  }
}
#if CY_POOL_ON
// (forest_engine.contact_coop, cy_pool) cy_pre's jobs of every world and substep of a backward call, one thread per job
// (k_cyp_job) before k_adjoint: k_adjoint's pre pass (grid nw * nsub, cyp_pre) replays each substep's poses as
// adj_substep does, writes the geom poses and appends the batches' jobs (the same jobs in the same order as cy_pre:
// pairs by leader lane, CY_NJ direction groups each); k_cyp_job runs cy_job on them; cy_pre then loads the values and
// tangents in place of running cy_job (the same function on the same inputs: the same bits)
#if CY_NT == 1
#error "DK_CY_POOL=1 needs DK_CCD_NT >= 2 (with CY_NT 1 k_cyp_job stops on an illegal instruction)"
#endif
#define CYP_NBT ((MAXCON + 31) / 32)  // contact batches per substep
#define CYP_JW (4 * 14 + 4 * 7 * CY_NT)  // a job's results: the pair's contacts' values and tangents
#define CYP_JPW 24  // jobs per world and substep the pool holds on average (more: those batches run in k_adjoint)
struct CyPool { int* cnt; int2* base; int* job; float* pose; float* res; int cap; };
__device__ CyPool g_cyp;  // (k_cyp_set; base null: no pool)
__global__ void k_cyp_set(CyPool p) { g_cyp = p; }
__device__ __forceinline__ void cyp_load(int j, float (*val)[14], float (*tan)[7][CY_NT]) {
  const float* r = g_cyp.res + (size_t)j * CYP_JW;
  for (int i = 0; i < 4; i++)
    for (int v = 0; v < 14; v++) val[i][v] = __ldcs(r + 14 * i + v);
  r += 56;
  for (int i = 0; i < 4; i++)
    for (int o = 0; o < 7; o++)
      for (int k = 0; k < CY_NT; k++) tan[i][o][k] = __ldcs(r + (7 * i + o) * CY_NT + k);
}
// bytes of the pool for nw worlds and nsub substeps
static inline long long cyp_bytes(int nw, int nsub) {
  const long long wk = (long long)nw * nsub, cap = wk * CYP_JPW;
  return 256 + wk * CYP_NBT * 8 + cap * 8 * 4 + wk * NGEOMC * 7 * 4 + cap * CYP_JW * 4 + 4 * 256;
}
// the pool's arrays in p (cyp_bytes(nw, nsub) bytes, 256-byte aligned)
static inline CyPool cyp_carve(void* p, int nw, int nsub) {
  auto al = [](size_t x) { return (x + 255) & ~(size_t)255; };
  const size_t wk = (size_t)nw * nsub, cap = wk * CYP_JPW;
  char* q = (char*)p;
  CyPool c;
  c.cnt = (int*)q; q += 256;
  c.base = (int2*)q; q += al(wk * CYP_NBT * 8);
  c.job = (int*)q; q += al(cap * 8 * 4);
  c.pose = (float*)q; q += al(wk * NGEOMC * 7 * 4);
  c.res = (float*)q;
  c.cap = (int)cap;
  return c;
}
struct CypS {  // (k_cyp_job's state: the world's parameters, for the per-world geom sizes of object_size)
  const float* pw;
};
__device__ __noinline__ void cyp_run(CypS& s, int j) {
  (void)s;
  const int* J = g_cyp.job + 8 * (size_t)j;
  const int wk = J[0], pr = J[1], jj = J[2], nm = J[3];
  const int sl[4] = {J[4], J[5], J[6], J[7]};
  const float* P = g_cyp.pose + (size_t)wk * NGEOMC * 7;
  float val[4][14], tan[4][7][CY_NT];
  cy_job(reinterpret_cast<const float (*)[3]>(P), reinterpret_cast<const float (*)[4]>(P + 3 * NGEOMC), pr, jj, nm, sl,
         val, tan);
  float* r = g_cyp.res + (size_t)j * CYP_JW;
  for (int i = 0; i < 4; i++)
    for (int v = 0; v < 14; v++) __stcs(r + 14 * i + v, val[i][v]);
  r += 56;
  for (int i = 0; i < 4; i++)
    for (int o = 0; o < 7; o++)
      for (int k = 0; k < CY_NT; k++) __stcs(r + (7 * i + o) * CY_NT + k, tan[i][o][k]);
}
__global__ void __launch_bounds__(64) k_cyp_job(int nsub, const float* com) {
  const int j = blockIdx.x * 64 + threadIdx.x;
  if (j >= min(*g_cyp.cnt, g_cyp.cap)) return;
  CypS s;
#ifdef PW_OFF
  s.pw = com + (size_t)(g_cyp.job[8 * (size_t)j] / nsub) * COM_STRIDE + PW_OFF;
#else
  (void)nsub; (void)com;
  s.pw = nullptr;
#endif
  cyp_run(s, j);
}
#endif
// (forest_engine.contact_coop) before the batch's adj_contact_one calls: per cylinder pair of the batch (mine: this
// lane's contact (pair, slot) will be replayed) its CY_NJ jobs (cy_job) over the warp, the contacts' values into their
// lanes' cw[0..13] (adj_contact_one's replay call takes them), the jobs' tangents kept in cyt (round r: jobs 32 r ..);
// false (cw untouched) where the batch has no such pair or more than CY_PRE_R rounds of jobs
__device__ __forceinline__ bool cy_pre(Adj& s, int lane, bool mine, int pair, int slot, float* cw,
                                       float (*cyt)[4][7][CY_NT], int cbatch) {
  if (!__ballot_sync(0xffffffffu, mine)) return false;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
  const int ld = __ffs(grp) - 1;
  const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
  const int nj = CY_NJ * __popc(L), u0 = __popc(L & ((1u << ld) - 1u)), ci = __popc(grp & ((1u << lane) - 1u));
  if (nj > 32 * CY_PRE_R) return false;  // (uniform)
  (void)cbatch;
#if CY_POOL_ON
  int pst = -1;  // (cy_pool) this batch's jobs, run by k_cyp_job before k_adjoint: the first one's index
  if (g_cyp.base) {
    const int2 bj = g_cyp.base[(size_t)s.cyp_wk * CYP_NBT + cbatch];
    if (bj.x >= 0 && bj.y == nj) pst = bj.x;  // (else the pre pass saw other jobs, or the pool was full: computed here)
  }
#endif
#pragma unroll 1
  for (int r = 0; r < CY_PRE_R; r++) {
    const int i0 = 32 * r;
    if (i0 >= nj) break;  // (uniform)
    const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0, jj = t - CY_NJ * u;
    int c = 0;  // the leader lane of pair u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(L & ((1u << (c + b)) - 1u)) <= u) c += b;
    const unsigned gm = __shfl_sync(0xffffffffu, grp, c);
    const int pr = __shfl_sync(0xffffffffu, pair, c);
    int sl[4], nm = 0;
    unsigned mm = gm;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the pair's contacts in lane order (CY_SINK_MAX 4)
      const int src = mm ? __ffs(mm) - 1 : c;
      sl[i] = __shfl_sync(0xffffffffu, slot, src);
      if (mm) { nm++; mm &= mm - 1u; }
    }
    float val[4][14];
    if (t < nj) {
#if CY_POOL_ON
      if (pst >= 0) cyp_load(pst + t, val, cyt[r]); else
#endif
      cy_job(s.gx, s.gq, pr, jj, nm, sl, val, cyt[r]);
    } else {
      for (int i = 0; i < 4; i++)
        for (int v = 0; v < 14; v++) val[i][v] = 0.f;
    }
    const int sk = CY_NJ * u0 - i0;  // this lane's pair's first job
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int v = 0; v < 14; v++) {
        const float x = __shfl_sync(0xffffffffu, val[i][v], sk & 31);
        if (mine && ci == i && sk >= 0 && sk < 32) cw[v] = x;
      }
  }
  return true;
}
// (forest_engine.contact_coop) cy_coop after cy_pre (mine: cy_pre's mask): each job's tangents (cyt) against its pair's
// contacts' records (the lanes whose VJP adj_contact_one deferred, marked in cw[19]), gathered into the contact
// lanes as cy_coop does, their pose cotangents on the bodies into cw[12..23]
__device__ __forceinline__ void cy_post(Adj& s, int lane, bool mine, int pair, float* cw,
                                        const float (*cyt)[4][7][CY_NT]) {
  if (!__ballot_sync(0xffffffffu, mine)) return;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
  const int ld = __ffs(grp) - 1;
  const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
  const int nj = CY_NJ * __popc(L), u0 = __popc(L & ((1u << ld) - 1u)), ci = __popc(grp & ((1u << lane) - 1u));
  const bool mk = mine && cw[19] != 0.f;  // its VJP deferred (adj_contact_one's record)
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
#pragma unroll 1
  for (int r = 0; r < CY_PRE_R; r++) {
    const int i0 = 32 * r;
    if (i0 >= nj) break;  // (uniform)
    const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0;
    int c = 0;  // the leader lane of pair u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(L & ((1u << (c + b)) - 1u)) <= u) c += b;
    const unsigned gm = __shfl_sync(0xffffffffu, grp, c);
    float out[4][CY_NT];
    unsigned mm = gm;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the pair's contacts in lane order: their records (cy_dir's cotangent terms)
      const int src = mm ? __ffs(mm) - 1 : c;
      const bool ok = __shfl_sync(0xffffffffu, (int)mk, src) && mm;
      float cr[7];
#pragma unroll
      for (int k = 0; k < 7; k++) cr[k] = __shfl_sync(0xffffffffu, cw[12 + k], src);
      if (mm) mm &= mm - 1u;
      const float *cot = cr, *nbar = cr + 4;
      for (int k = 0; k < CY_NT; k++) {
        if (!(t < nj && ok)) { out[i][k] = 0.f; continue; }
        float gj = cot[0] * cyt[r][i][0][k];
        for (int q = 0; q < 3; q++) gj += cot[1 + q] * cyt[r][i][1 + q][k] + nbar[q] * cyt[r][i][4 + q][k];
        out[i][k] = gj;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int k = 0; k < 12; k++) {  // direction k of this lane's contact: job CY_NJ u0 + k / CY_NT, tangent k % CY_NT
        const int sk = CY_NJ * u0 + k / CY_NT - i0;
        const float x = __shfl_sync(0xffffffffu, out[i][k % CY_NT], sk & 31);
        if (mk && ci == i && sk >= 0 && sk < 32) gb[k] = x;
      }
  }
  if (mk) ct_g2b(s, pair, gb, cw);
}
#endif
#else
__device__ __forceinline__ void cy_coop(Adj&, int, bool, int, int, float*) {}
#endif

"""

BB_ANCHOR = "    // about the world axes, dR = [e] R), with the collision's branches fixed by the values\n"
CY_ANCHOR = ("    if (cyc_adj(CYT(t1), p1, q1, sz1, CYT(t2), p2, q2, sz2, slot, cot, gb, dist, pos, fr, crec) < 0) "
             "return -1;\n")
ADJ = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
GEOM = "__device__ __noinline__ int adj_contact_geom("
CYC_FN = ("// the forward's contact `slot` of a convex pair with a cylinder (dist, pos, fr: its bits) and, with cot, its "
          "VJP")


def enabled():
    """$DK_FOREST_CONTACT_COOP: 1 (default) the passes, 0 the text unchanged."""
    v = (config.env.get(VAR) or "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: must be 0 or 1")
    return v == "1"


def apply(src, bb, cy):
    """src (the forest engine text after model_hooks' other edits: cylccd.apply_rec, capbox and ccd_coop's) with the
    passes for box-box primitive contacts (bb: model_hooks.box_prim) and convex cylinder pairs (cy:
    forest_engine.cylinder.ccd_pairs); unchanged with neither or with $DK_FOREST_CONTACT_COOP=0."""
    if not (bb or cy) or not enabled():
        return src

    def one(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError(f"contact_coop.apply: anchor found {s.count(a)} times: {a[:70]!r}")
        return s.replace(a, b)

    if bb:
        src = one(src, BB_ANCHOR, BB_ANCHOR + BB_DEFER)
    if cy:
        src = one(src, CY_ANCHOR, CY_DEFER + CY_ANCHOR)
        src = one(src, REC, REC + REC_PRE)
        mt = re.search(r"\n( *)(const int br = adj_pair_geom(_aux)?\(pair, slot, [^\n]*&crec\);\n)", src)
        if mt is None or src.count(mt.group(2)) != 1:
            raise RuntimeError("contact_coop.apply: no single replay call in adj_contact_one")
        src = src[:mt.start() + 1] + ONE_PRE.replace("@I@", mt.group(1)) + src[mt.start() + 1:]
        src = one(src, CW, CW + PRE_CALL)
    src = one(src, G2B, G2B_NEW)
    src = one(src, SKIP, CALLS + SKIP)
    head = HEAD.replace("@BB@", str(int(bool(bb)))).replace("@CY@", str(int(bool(cy)))).replace("@CYL_T@", CYL_T)
    if cy and pool_enabled():
        head = "#define CY_POOL 1  // (DK_CY_POOL)\n" + head
    if cy:  # (ahead of cyc_adj, which reads CY_PRE_ON)
        src = one(src, CYC_FN, head + CYC_FN)
    else:
        src = one(src, GEOM, head + GEOM)
    src = one(src, ADJ, DEVICE + ADJ)
    return pool(src) if cy and pool_enabled() else src


# ---- cy_pool (DK_CY_POOL=1): the pre pass and its launch ---------------------------------------------------------
POOL_VAR = "DK_CY_POOL"


def pool_enabled():
    v = (config.env.get(POOL_VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${POOL_VAR}={v!r}: must be 0 or 1")
    return v == "1"


PRE_PASS = r"""#if CY_POOL_ON
// (forest_engine.contact_coop, cy_pool) k_adjoint's pre pass for record wk = w nsub + k: A0's state words, adj_poses and
// adj_contacts' geom poses (the same code as adj_substep / adj_contacts), the poses into the pool, and per contact
// batch the jobs cy_pre would run (its mask with dbg null), appended to the pool's job list
__device__ __noinline__ void cyp_pre(Adj& s, const float* rec, int lane, int wk) {
  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);
  for (int i = lane; i < NV; i += 32) { s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = __ldcs(rec + OFF_QACC + i); }
  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));
  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
  if (lane == 0) s.hdr = (int)__float_as_uint(__ldcs(rec + OFF_HDR));
  __syncwarp();
  adj_poses(s, lane);
  __syncwarp();
@GEOM_POSES@
  __syncwarp();
  {
    float* P = g_cyp.pose + (size_t)wk * NGEOMC * 7;
    for (int g = lane; g < NGEOMC; g += 32) {
      for (int k = 0; k < 3; k++) P[3 * g + k] = s.gx[g][k];
      for (int k = 0; k < 4; k++) P[3 * NGEOMC + 4 * g + k] = s.gq[g][k];
    }
  }
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;
  const unsigned below = (1u << lane) - 1u;
  int ntri = 0, nquad = 0;
  (void)nquad;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const bool on = c < ncon;
    const unsigned e = on ? s.con[c] : 0u;
    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);
@ROW0@
    ntri += __popc(b3);
#if HAS_CONDIM4
    const unsigned b4 = __ballot_sync(0xffffffffu, dim == 4);
    const int r0x = r0 + 2 * (nquad + __popc(b4 & below));
    nquad += __popc(b4);
#else
    const int r0x = r0;
#endif
    const bool use = on && DK_ADJ_CONTACTS && (DK_ADJ_STAGE >= 3 || c_gbody[PG1(pair)] == 0 || c_gbody[PG2(pair)] == 0)
                     && !PFROZEN(pair);
    unsigned zone = 0u;
    if (use && r0x < NEFC) {
      const int nr = min(dim >= 3 ? (dim == 4 ? 6 : 4) : 1, NEFC - r0x), w = r0x >> 5;
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
      zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);
    }
    const bool mine = use && zone && CY_COOP_PAIR(pair);  // (cy_pre's mask)
    int2* bslot = g_cyp.base + (size_t)wk * CYP_NBT + (c0 >> 5);
    if (!__ballot_sync(0xffffffffu, mine)) {
      if (lane == 0) *bslot = make_int2(-1, 0);
      continue;
    }
    const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
    const int ld = __ffs(grp) - 1;
    const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
    const int nj = CY_NJ * __popc(L);
    if (nj > 32 * CY_PRE_R) {
      if (lane == 0) *bslot = make_int2(-1, 0);
      continue;
    }
    int st = 0;
    if (lane == 0) {
      st = atomicAdd(g_cyp.cnt, nj);
      if (st + nj > g_cyp.cap) st = -2;
      *bslot = make_int2(st, nj);
    }
    st = __shfl_sync(0xffffffffu, st, 0);
    if (st < 0) continue;
    for (int i0 = 0; i0 < nj; i0 += 32) {  // (uniform) the jobs in cy_pre's order
      const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0, jj = t - CY_NJ * u;
      int cl = 0;  // the leader lane of pair u
#pragma unroll
      for (int b = 16; b; b >>= 1)
        if (__popc(L & ((1u << (cl + b)) - 1u)) <= u) cl += b;
      const unsigned gm = __shfl_sync(0xffffffffu, grp, cl);
      const int pr = __shfl_sync(0xffffffffu, pair, cl);
      int sl[4], nm = 0;
      unsigned mm = gm;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int src = mm ? __ffs(mm) - 1 : cl;
        sl[i] = __shfl_sync(0xffffffffu, slot, src);
        if (mm) { nm++; mm &= mm - 1u; }
      }
      if (t < nj) {
        int* J = g_cyp.job + 8 * (size_t)(st + t);
        J[0] = wk; J[1] = pr; J[2] = jj; J[3] = nm;
        for (int i = 0; i < 4; i++) J[4 + i] = sl[i];
      }
    }
  }
}
#endif
"""
ADJ_STATE = "  int hdr;  // the record's header: ncon | nefc << 8 | nlim << 18 | niter << 24\n"
ADJ_STATE_NEW = ADJ_STATE + "  int cyp_wk;  // (contact_coop cy_pool) the record's index w nsub + k\n"
ADJ_SET = "    const size_t r = (size_t)w * nsub + k;\n"
ADJ_SET_NEW = ADJ_SET + "    s.cyp_wk = (int)r;  // (contact_coop cy_pool)\n"
ADJ_TOP = "  const int lane = threadIdx.x & 31, w = blockIdx.x;  // (& 31: see host.py k_substep)\n  if (w >= nw) return;\n"
ADJ_TOP_NEW = ("  const int cyp_k = (nsub >> 17) & 1 ? (int)(blockIdx.x % (nsub & 0xFFFF)) : -1;  // (cy_pool: the pre pass)\n"
               "  const int lane = threadIdx.x & 31, w = cyp_k >= 0 ? (int)(blockIdx.x / (nsub & 0xFFFF)) : (int)blockIdx.x;\n"
               "  if (w >= nw) return;\n")
ADJ_LOOP = "  APROF(APROF_IO);\n  for (int k = nsub - 1; k >= 0; k--) {\n"
ADJ_PRE = ("#if CY_POOL_ON\n"
           "  if (cyp_k >= 0) {  // (contact_coop cy_pool) the pre pass of record (w, cyp_k)\n"
           "    if (DK_ADJ_WARPS == 2) __syncthreads(); else __syncwarp();\n"
           "    if (threadIdx.x >= 32) return;\n"
           "    const int ns = nsub & 0xFFFF;\n"
           "    cyp_pre(s, tape + ((size_t)w * ns + cyp_k) * REC_WORDS, lane, w * ns + cyp_k);\n"
           "    return;\n"
           "  }\n"
           "#endif\n")


def pool(src):
    """cy_pool's edits of the engine text (after apply's)."""
    from nablaengine.forest_engine import adjoint
    i = src.index(ADJ)
    j = src.index("  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)\n", i)
    k = src.index("\n  }\n", j) + len("\n  }\n")
    poses = src[j:k].replace("// geom_poses (step.py)", "// (cy_pool: adj_contacts' geom poses)")
    pre = PRE_PASS.replace("@GEOM_POSES@\n", poses).replace("@ROW0@", adjoint.contact_row_line(src))

    def one(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError(f"contact_coop.pool: anchor found {s.count(a)} times: {a[:70]!r}")
        return s.replace(a, b)
    src = one(src, ADJ_STATE, ADJ_STATE_NEW)
    src = one(src, ADJ_SET, ADJ_SET_NEW)
    src = one(src, ADJ_TOP, ADJ_TOP_NEW)
    # the pre pass's early return goes ahead of the line before the substep loop (the warps' sync)
    a = src.index(ADJ_LOOP)
    b = src.rindex("\n", 0, a - 1) + 1
    if src.count(ADJ_LOOP) != 1:
        raise RuntimeError("contact_coop.pool: k_adjoint's substep loop")
    src = src[:b] + ADJ_PRE + src[b:]
    return one(src, "__global__ void k_adjoint(", pre + "__global__ void k_adjoint(")


LAUNCH = "  k_adjoint<<<nw, 32, g_adj_smem[dev], st>>>(nw, nsub, "
LAUNCH_HEAD = r"""#if CY_POOL_ON
  // (contact_coop cy_pool) with the pool (dk_cyp_buf: jax_ffi reserves it at trace time): the pre pass, the jobs, then
  // k_adjoint; without it (no buffer, or too small) k_adjoint alone, which then runs cy_pre's jobs itself
  long long cyp_have = 0;
  void* cyp_mem = dk_cyp_buf ? dk_cyp_buf(dev, &cyp_have) : nullptr;
  const bool cyp_on = cyp_mem && cyp_have >= cyp_bytes(nw, nsub & 0xFFFF);
  CyPool cyp{};
  if (cyp_on) {
    cyp = cyp_carve(cyp_mem, nw, nsub & 0xFFFF);
    cudaMemsetAsync(cyp.cnt, 0, sizeof(int), st);
  }
  k_cyp_set<<<1, 1, 0, st>>>(cyp);
  for (int cyp_pass = cyp_on ? 0 : 1; cyp_pass < 2; cyp_pass++) {
  if (cyp_pass == 1 && cyp_on) k_cyp_job<<<(cyp.cap + 63) / 64, 64, 0, st>>>(nsub & 0xFFFF, com);
  const int cyp_nsub = cyp_pass == 0 ? (nsub | (1 << 17)) : nsub, cyp_grid = cyp_pass == 0 ? nw * (nsub & 0xFFFF) : nw;
#else
  {
  const int cyp_nsub = nsub, cyp_grid = nw;
#endif
  k_adjoint<<<cyp_grid, 32, g_adj_smem[dev], st>>>(nw, cyp_nsub, """
UNIT_DECL = ('extern "C" __attribute__((weak)) void* dk_cyp_buf(int dev, long long* bytes);  // (contact_coop cy_pool: '
             'the FFI unit\'s)\n')


def pool_unit(t):
    """A variant unit's text (jax_ffi.VARIANT_UNIT after its edits) with cy_pool's launch; also exports
    <unit>_cyp_bytes(nw, nsub)."""
    launch, head = LAUNCH, LAUNCH_HEAD
    if t.count(launch) != 1:  # (the two-warp adjoint of DK_FOREST_LATENCY=1: its VJPs differ with the pool, job 4202028)
        raise RuntimeError("contact_coop.pool_unit: k_adjoint's one-warp launch not found (DK_CY_POOL=1 is not "
                           "supported with DK_FOREST_LATENCY=1)")
    i = t.index(launch)
    j = t.index(";\n", i) + 2
    t = t[:i] + head + t[i + len(launch):j] + "  }\n" + t[j:]
    k = t.index('extern "C" int ')
    pfx = t[k:].split("(", 1)[0].split()[-1].rsplit("_", 1)[0]  # (the unit's prefix: <pfx>_upload)
    exp = (f'extern "C" long long {pfx}_cyp_bytes(int nw, int nsub) {{ return cyp_bytes(nw, nsub); }}  '
           '// (contact_coop cy_pool)\n')
    return t[:k] + UNIT_DECL + exp + t[k:]


FFI_POOL = r"""
// (contact_coop cy_pool) the pool's memory per device: grown by dk_cyp_reserve (jax_ffi.backward at trace time, outside
// any graph capture); a smaller earlier buffer is kept (a captured graph may hold its address)
static void* g_cyp_mem[MAX_DEVICES];
static long long g_cyp_have[MAX_DEVICES];
extern "C" void* dk_cyp_buf(int dev, long long* bytes) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (dev < 0 || dev >= MAX_DEVICES) { *bytes = 0; return nullptr; }
  *bytes = g_cyp_have[dev];
  return g_cyp_mem[dev];
}
extern "C" int dk_cyp_reserve(int dev, long long bytes) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (dev < 0 || dev >= MAX_DEVICES) return (int)cudaErrorInvalidDevice;
  if (g_cyp_have[dev] >= bytes) return 0;
  int old = -1;
  cudaGetDevice(&old);
  cudaError_t e = cudaSetDevice(dev);
  void* p = nullptr;
  if (e == cudaSuccess) e = cudaMalloc(&p, (size_t)bytes);
  cudaSetDevice(old);
  if (e != cudaSuccess) return (int)e;
  g_cyp_mem[dev] = p;  // (the old buffer is not freed: see above)
  g_cyp_have[dev] = bytes;
  return 0;
}
"""

