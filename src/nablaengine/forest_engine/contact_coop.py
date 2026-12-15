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
import os
import re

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
            "    const bool cyp = cy_pre(s, lane, use && (zone || dbg) && CY_COOP_PAIR(pair), pair, slot, cw, cyt);\n"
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
// (forest_engine.contact_coop) before the batch's adj_contact_one calls: per cylinder pair of the batch (mine: this
// lane's contact (pair, slot) will be replayed) its CY_NJ jobs (cy_job) over the warp, the contacts' values into their
// lanes' cw[0..13] (adj_contact_one's replay call takes them), the jobs' tangents kept in cyt (round r: jobs 32 r ..);
// false (cw untouched) where the batch has no such pair or more than CY_PRE_R rounds of jobs
__device__ __forceinline__ bool cy_pre(Adj& s, int lane, bool mine, int pair, int slot, float* cw,
                                       float (*cyt)[4][7][CY_NT]) {
  if (!__ballot_sync(0xffffffffu, mine)) return false;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
  const int ld = __ffs(grp) - 1;
  const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
  const int nj = CY_NJ * __popc(L), u0 = __popc(L & ((1u << ld) - 1u)), ci = __popc(grp & ((1u << lane) - 1u));
  if (nj > 32 * CY_PRE_R) return false;  // (uniform)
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
    v = (os.environ.get(VAR) or "1").strip()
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
    if cy:  # (ahead of cyc_adj, which reads CY_PRE_ON)
        src = one(src, CYC_FN, head + CYC_FN)
    else:
        src = one(src, GEOM, head + GEOM)
    return one(src, ADJ, DEVICE + ADJ)
