#if TERRAIN_HF_NATIVE
// ---- native heightfield contacts (TerrainConfig.mode = "native"): MuJoCo's prisms (mjc_ConvexHField: two triangular
// prisms per cell under the geom's bounding box, from the surface triangle down to the heightfield bottom). Returns
// one contact per penetrating prism (deepest point) in prism order, up to HF_MAXCON = 50 (mjMAXCONPAIR).
// Contact types for the adjoint: HF_FACE (constant normal), HF_POINT (point-to-point normal from prism q), HF_DEEP
// (penetrating prism core, resolved by GJK/EPA when HF_DEEP_CCD=1).
// Core, prism vertices, and hf_prism use explicit rounding (RMUL/RADD/RFMA) so forward and adjoint replay match bit-for-bit.
#define HF_MAXCAND 24
#define HF_MAXCON 50
#ifndef HF_DEEP_CCD
#define HF_DEEP_CCD 1  // (NablaMimic 0012) HF_DEEP by GJK and EPA, as MuJoCo C
#endif
#define HF_FACE 0
#define HF_POINT 1
#define HF_DEEP 2
#ifndef MESH_GTYPE
#define MESH_GTYPE 4
#endif

struct HfCand {  // a candidate (hfield frame): the core point x = a + t d, its prism point x - (dist + r) n
  float dist, n[3], t;  // t: the core parameter (0 .. 1 from axis end -1 to +1)
  int type;
  unsigned pid;  // ((cell r ncol + c) << 1 | triangle) << 4 | the candidate's index in its prism (hf_prism's sub)
};
struct HfCon {  // a chosen contact (hfield frame): pos midway between the prism point q and the geom's surface
  float dist, pos[3], n[3], q[3], t;
  int type;
  unsigned pid;
};

__device__ __forceinline__ void hf_mtv3(const float* R, const float* v, float* o) {  // R^T v (R row major)
#pragma unroll
  for (int k = 0; k < 3; k++) o[k] = RFMA(R[6 + k], v[2], RFMA(R[k], v[0], RMUL(R[3 + k], v[1])));
}
__device__ __forceinline__ void hf_mv3(const float* R, const float* v, float* o) {  // R v
#pragma unroll
  for (int k = 0; k < 3; k++) o[k] = dot3_rn(R + 3 * k, v);
}

// segment p1 + s d1 against segment p2 + t d2 (s, t in [0, 1]; Ericson, Real-Time Collision Detection 5.1.9)
__device__ __forceinline__ void hf_segseg(const float* p1, const float* d1, const float* p2, const float* d2, float* s,
                                          float* t) {
  const float r[3] = {RSUB(p1[0], p2[0]), RSUB(p1[1], p2[1]), RSUB(p1[2], p2[2])};
  const float a = dot3_rn(d1, d1), e = dot3_rn(d2, d2), f = dot3_rn(d2, r);
  if (a <= 1e-20f) { *s = 0.f; *t = e > 1e-20f ? fminf(fmaxf(f / e, 0.f), 1.f) : 0.f; return; }
  const float c = dot3_rn(d1, r);
  if (e <= 1e-20f) { *t = 0.f; *s = fminf(fmaxf(-c / a, 0.f), 1.f); return; }
  const float b = dot3_rn(d1, d2), den = RFMS(b, b, RMUL(a, e));  // a e - b b
  *s = den > 0.f ? fminf(fmaxf(RFMS(c, e, RMUL(b, f)) / den, 0.f), 1.f) : 0.f;  // (b f - c e) / den
  *t = RFMA(b, *s, f) / e;
  if (*t < 0.f) { *t = 0.f; *s = fminf(fmaxf(-c / a, 0.f), 1.f); }
  else if (*t > 1.f) { *t = 1.f; *s = fminf(fmaxf(RSUB(b, c) / a, 0.f), 1.f); }
}

// the candidates of the core a + t d (t in [0, 1]; d = 0: a sphere) with radius r against the prism of top vertices
// v[0..2] (counterclockwise from above) and bottom zb, hfield frame: emit(type, dist, n, t, sub) for each, sub its index
// in the prism (2 face + end, 10 the edge / vertex pair, 11 the intersection)
template <class E>
__device__ __forceinline__ void hf_prism(const float (*v)[3], float zb, const float* a, const float* d, float r,
                                         E& emit) {
  float P[6][3];  // 0..2 top, 3..5 bottom
#pragma unroll
  for (int i = 0; i < 3; i++)
#pragma unroll
    for (int k = 0; k < 3; k++) { P[i][k] = v[i][k]; P[3 + i][k] = k == 2 ? zb : v[i][k]; }
  // faces: 0 top (P0 P1 P2), 1 bottom (P3 P5 P4), 2..4 sides (Pi Pj P3+j P3+i), outward normals
  const int fv[5][4] = {{0, 1, 2, -1}, {3, 5, 4, -1}, {0, 3, 4, 1}, {1, 4, 5, 2}, {2, 5, 3, 0}};
  const int ev[9][2] = {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}};
  float fn[5][3], hA[5], hd[5];  // normal; h(t) = hA + t hd
#pragma unroll
  for (int f = 0; f < 5; f++) {
    const float *p0 = P[fv[f][0]], *p1 = P[fv[f][1]], *p2 = P[fv[f][2]];
    float e1[3], e2[3], w[3];
#pragma unroll
    for (int k = 0; k < 3; k++) { e1[k] = RSUB(p1[k], p0[k]); e2[k] = RSUB(p2[k], p0[k]); w[k] = RSUB(a[k], p0[k]); }
    cross_rn(e1, e2, fn[f]);
    const float il = rsqrtf(dot3_rn(fn[f], fn[f]));
#pragma unroll
    for (int k = 0; k < 3; k++) fn[f][k] = RMUL(fn[f][k], il);
    hA[f] = dot3_rn(fn[f], w); hd[f] = dot3_rn(fn[f], d);
  }
  // the core at least r outside a face plane at both ends: the prism (on the inner side of all its face planes) is at
  // least r away, no candidate (most prisms under a geom's bounding box end here)
#pragma unroll
  for (int f = 0; f < 5; f++)
    if (fminf(hA[f], RADD(hA[f], hd[f])) >= r) return;
  // inside test of the core's ends and pierced faces: intersection -> separating axes
  bool inA = true, inB = true;
#pragma unroll
  for (int f = 0; f < 5; f++) { inA = inA && hA[f] < 0.f; inB = inB && RADD(hA[f], hd[f]) < 0.f; }
  bool hit = inA || inB;
  float ti0[5], ti1[5];  // each face's region interval of the core
#pragma unroll
  for (int f = 0; f < 5; f++) {
    float t0 = 0.f, t1 = 1.f;  // (an empty interval stays empty: t0 only grows, t1 only shrinks)
    const int nv = fv[f][3] < 0 ? 3 : 4;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      if (k >= nv) break;
      const float *q0 = P[fv[f][k]], *q1 = P[fv[f][(k + 1) % nv]];
      float e[3], m[3], w[3];
#pragma unroll
      for (int q = 0; q < 3; q++) { e[q] = RSUB(q1[q], q0[q]); w[q] = RSUB(a[q], q0[q]); }
      cross_rn(e, fn[f], m);  // outward in the face plane
      const float g0 = dot3_rn(m, w), g1 = dot3_rn(m, d);  // inside: g0 + t g1 <= 0
      if (fabsf(g1) <= 1e-20f) { if (g0 > 0.f) t1 = -1.f; }
      else if (g1 > 0.f) t1 = fminf(t1, -g0 / g1);
      else t0 = fmaxf(t0, -g0 / g1);
    }
    ti0[f] = t0; ti1[f] = t1;
    if (t0 <= t1 && RMUL(RFMA(t0, hd[f], hA[f]), RFMA(t1, hd[f], hA[f])) < 0.f) hit = true;  // the core pierces f
  }
  if (hit) {  // minimum translation: axes fn (faces) and normalize(d x edge); push the core out along +u
#if HF_DEEP_CCD
    {  // (NablaMimic 0012) MuJoCo C's contact for the deep case: GJK and EPA on the prism and the full shape
      float cd, cn[3], ct;
      if (hfc_deep(P, a, d, r, &cd, cn, &ct)) emit(HF_DEEP, cd, cn, ct, 11);
      return;
    }
#else
    const float dd = dot3_rn(d, d);
    float best = 3.4e38f, bu[3] = {0.f, 0.f, 1.f};
#pragma unroll
    for (int ax = 0; ax < 14; ax++) {
      float u[3];
      if (ax < 5) {
#pragma unroll
        for (int k = 0; k < 3; k++) u[k] = fn[ax][k];
      } else {
        const float *q0 = P[ev[ax - 5][0]], *q1 = P[ev[ax - 5][1]];
        const float e[3] = {RSUB(q1[0], q0[0]), RSUB(q1[1], q0[1]), RSUB(q1[2], q0[2])};
        cross_rn(d, e, u);
        const float l2 = dot3_rn(u, u);
        if (l2 <= RMUL(RMUL(1e-12f, dd), dot3_rn(e, e)) || l2 <= 1e-30f) continue;
        const float il = rsqrtf(l2);
#pragma unroll
        for (int k = 0; k < 3; k++) u[k] = RMUL(u[k], il);
      }
      float pmax = -3.4e38f, pmin = 3.4e38f;
#pragma unroll
      for (int i = 0; i < 6; i++) { const float x = dot3_rn(u, P[i]); pmax = fmaxf(pmax, x); pmin = fminf(pmin, x); }
      const float sa = dot3_rn(u, a), sb = RADD(sa, dot3_rn(u, d)), smin = fminf(sa, sb), smax = fmaxf(sa, sb);
      const float pp = RSUB(pmax, smin), pm = RSUB(smax, pmin);  // translation along +u, along -u
      if (pp < best) { best = pp; for (int k = 0; k < 3; k++) bu[k] = u[k]; }
      if (ax >= 5 && pm < best) { best = pm; for (int k = 0; k < 3; k++) bu[k] = -u[k]; }
    }
    const float ud = dot3_rn(bu, d), tol = RMUL(1e-7f, sqrtf(dd));
    // (NablaMimic) the contact's point on the core: its deepest point along bu among the part inside the prism (t in
    // [tin, tout], on the inner side of every face plane), as MuJoCo C's EPA witness; it was the deepest end of the
    // whole core, which for a capsule nearly parallel to a side face (a foot standing in a bump) lies outside the
    // prism, up to the capsule's length away (9 cm on the G1's foot against MuJoCo C, step 27)
    float tin = 0.f, tout = 1.f;
#pragma unroll
    for (int f = 0; f < 5; f++) {
      if (fabsf(hd[f]) <= 1e-20f) { if (hA[f] > 0.f) tout = -1.f; }
      else if (hd[f] > 0.f) tout = fminf(tout, -hA[f] / hd[f]);
      else tin = fmaxf(tin, -hA[f] / hd[f]);
    }
    float tdeep = ud > tol ? 0.f : (ud < -tol ? 1.f : 0.5f);
    if (tin <= tout) tdeep = ud > tol ? tin : (ud < -tol ? tout : 0.5f * (tin + tout));
    emit(HF_DEEP, RSUB(-best, r), bu, tdeep, 11);
    return;
#endif
  }
  // disjoint: the face-region ends in front of their face (exact distances), then the closest edge pair if it is closer
  float dmin = 3.4e38f;
#pragma unroll
  for (int f = 0; f < 5; f++) {
    if (ti0[f] > ti1[f]) continue;
    const float h0 = RFMA(ti0[f], hd[f], hA[f]), h1 = RFMA(ti1[f], hd[f], hA[f]);
    if (h0 < 0.f) continue;  // behind the face (then the whole region part is: no pierce)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (e == 1 && !(ti1[f] > ti0[f])) break;
      const float t = e ? ti1[f] : ti0[f], h = e ? h1 : h0;
      dmin = fminf(dmin, h);
      if (RSUB(h, r) >= 0.f) continue;
      emit(HF_FACE, RSUB(h, r), fn[f], t, 2 * f + e);
    }
  }
  float bd = 3.4e38f, bx[3] = {0.f, 0.f, 0.f}, bq[3] = {0.f, 0.f, 0.f}, bt = 0.f;
#pragma unroll
  for (int i = 0; i < 9; i++) {
    const float *q0 = P[ev[i][0]], *q1 = P[ev[i][1]];
    const float e[3] = {RSUB(q1[0], q0[0]), RSUB(q1[1], q0[1]), RSUB(q1[2], q0[2])};
    float s, t, x[3], q[3], w[3];
    hf_segseg(a, d, q0, e, &s, &t);
#pragma unroll
    for (int k = 0; k < 3; k++) { x[k] = RFMA(s, d[k], a[k]); q[k] = RFMA(t, e[k], q0[k]); w[k] = RSUB(x[k], q[k]); }
    const float dd = dot3_rn(w, w);
    if (dd < bd) { bd = dd; bt = s; for (int k = 0; k < 3; k++) { bx[k] = x[k]; bq[k] = q[k]; } }
  }
  bd = sqrtf(bd);
  if (bd < dmin && RSUB(bd, r) < 0.f && bd > 0.f) {
    const float n[3] = {RSUB(bx[0], bq[0]) / bd, RSUB(bx[1], bq[1]) / bd, RSUB(bx[2], bq[2]) / bd};
    emit(HF_POINT, RSUB(bd, r), n, bt, 10);
  }
}

// the forward's candidate list (local memory): every candidate, tagged with its prism
struct HfEmitAll {
  HfCand* cand;
  int nc, over;
  unsigned tag;
  __device__ __forceinline__ void operator()(int type, float dist, const float* n, float t, int sub) {
    if (nc >= HF_MAXCAND) { over = 1; return; }
    HfCand& c = cand[nc++];
    c.dist = dist; c.t = t; c.type = type; c.pid = tag | (unsigned)sub;
    for (int k = 0; k < 3; k++) c.n[k] = n[k];
  }
};
// the replay's: the candidate with index want in its prism
struct HfEmitOne {
  int want;
  bool found;
  HfCand c;
  __device__ __forceinline__ void operator()(int type, float dist, const float* n, float t, int sub) {
    if (sub != want) return;
    found = true;
    c.dist = dist; c.t = t; c.type = type;
    for (int k = 0; k < 3; k++) c.n[k] = n[k];
  }
};

// grid coordinate (x of column c, y of row c) of a heightfield: d c - hs
__device__ __forceinline__ float hf_grid(float d, int c, float hs) { return RFMA(d, float(c), -hs); }

// the four corners of cell (rr, cc) (columns cc - 1 .. cc, rows rr .. rr + 1): k[0] (cc-1, rr), k[1] (cc, rr),
// k[2] (cc-1, rr+1), k[3] (cc, rr+1), hfield frame
__device__ __forceinline__ void hf_cell(const float* hs, const float* hd, int ncol, float dx, float dy, int rr, int cc,
                                        float (*k)[3]) {
  const float x0 = hf_grid(dx, cc - 1, hs[0]), x1 = hf_grid(dx, cc, hs[0]);
  const float y0 = hf_grid(dy, rr, hs[1]), y1 = hf_grid(dy, rr + 1, hs[1]);
  k[0][0] = x0; k[0][1] = y0; k[0][2] = RMUL(hd[rr * ncol + cc - 1], hs[2]);
  k[1][0] = x1; k[1][1] = y0; k[1][2] = RMUL(hd[rr * ncol + cc], hs[2]);
  k[2][0] = x0; k[2][1] = y1; k[2][2] = RMUL(hd[(rr + 1) * ncol + cc - 1], hs[2]);
  k[3][0] = x1; k[3][1] = y1; k[3][2] = RMUL(hd[(rr + 1) * ncol + cc], hs[2]);
}

// top vertices of the cell's triangle i, counterclockwise from above, in MuJoCo C's and MuJoCo Warp's prism order
// ((cc-1, rr+1) (cc-1, rr) (cc, rr+1), then (cc-1, rr) (cc, rr+1) (cc, rr): the cell split along k0-k3; NablaMimic: it
// was k0 k1 k2, k2 k1 k3, the other diagonal): 0: k0 k3 k2, 1: k0 k1 k3; false where the prism is below zmin (MuJoCo's
// prism height test)
__device__ __forceinline__ bool hf_tri(const float (*k)[3], int i, float zmin, float (*v)[3]) {
#pragma unroll
  for (int q = 0; q < 3; q++) { v[0][q] = k[0][q]; v[1][q] = i ? k[1][q] : k[3][q]; v[2][q] = i ? k[3][q] : k[2][q]; }
  return !(v[0][2] < zmin && v[1][2] < zmin && v[2][2] < zmin);
}

// add_contact (step.py) returning the contact's index (-1 beyond MAXCON): the native contacts tape their candidate
template <class S>
__device__ __forceinline__ int add_contact_aux(S& s, int pair, int slot, float dist, const float* pos,
                                               const float* frame) {
  int c = atomicAdd(&s.ncon, 1);
  if (c >= MAXCON) return -1;
  s.con_pair[c] = pair;
  s.con_slot[c] = (unsigned char)(slot & 255);
  s.con_elem[c] = (unsigned short)(slot >> 8);
  s.con_dim[c] = PDIM(pair);
  s.con_dist[c] = dist;
  for (int k = 0; k < 3; k++) s.con_pos[c][k] = pos[k];
  for (int k = 0; k < 9; k++) s.con_frame[c][k] = frame[k];
  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);
  return c;
}

// the geom's core in the frame of heightfield hh (g_ter.hfh + 16 j): a + t d (t in [0, 1]), and its bounding box
// lo .. hi (with the radius)
__device__ __forceinline__ void hf_core(const float* hh, int gt, const float* sz, const float* gp, const float* gq,
                                        float* a, float* d, float* lo, float* hi) {
  const float dw[3] = {RSUB(gp[0], hh[0]), RSUB(gp[1], hh[1]), RSUB(gp[2], hh[2])};
  float c[3], ax[3] = {0.f, 0.f, 0.f};
  hf_mtv3(hh + 3, dw, c);
  const float r = sz[0], hl = gt == 2 ? sz[1] : 0.f;
  if (gt == 2) { float aw[3]; zaxis_rn(gq, aw); hf_mtv3(hh + 3, aw, ax); }
#pragma unroll
  for (int k = 0; k < 3; k++) {
    const float e = RFMA(fabsf(ax[k]), hl, r);
    lo[k] = RSUB(c[k], e); hi[k] = RADD(c[k], e);
    a[k] = RFMS(hl, ax[k], c[k]); d[k] = RMUL(2.f * hl, ax[k]);
  }
}

// a chosen candidate as a contact (hfield frame)
__device__ __forceinline__ void hf_con_of(const HfCand& c, const float* a, const float* d, float r, HfCon* o) {
  o->dist = c.dist; o->t = c.t; o->type = c.type; o->pid = c.pid;
  const float s = RFMA(0.5f, c.dist, r), h = RADD(c.dist, r);
#pragma unroll
  for (int q = 0; q < 3; q++) {
    const float x = RFMA(c.t, d[q], a[q]);
    o->pos[q] = RFMS(s, c.n[q], x); o->n[q] = c.n[q]; o->q[q] = RFMS(h, c.n[q], x);
  }
}
// a contact's point (hfield frame) in the world: R p + pos of heightfield hh
__device__ __forceinline__ void hf_world_point(const float* hh, const float* p, float* o) {
  hf_mv3(hh + 3, p, o);
#pragma unroll
  for (int k = 0; k < 3; k++) o[k] = RADD(o[k], hh[k]);
}

// (NablaMimic 0013) a box (centre c, rotation Rl row major, half sizes sz; hfield frame) against the prism of top
// vertices v and bottom zb as MuJoCo C's mjc_penetration (mjc_ccd without the sphere / capsule shrink: GJK from the
// centres, then EPA, discrete shapes, one contact): false where none; else dist (< 0), n (prism to box), pos
__device__ __noinline__ bool hfc_box(const float (*v)[3], float zb, const float* c, const float* Rl, const float* sz,
                                     float* dist, float* n, float* pos, float* feat = nullptr, int ty = 3) {
  hfc_CGeom g2;
  g2.pos = hfc_mk3(c[0], c[1], c[2]);
  for (int k = 0; k < 9; k++) g2.R[k] = Rl[k];
  g2.size = hfc_mk3(sz[0], sz[1], sz[2]); g2.type = ty; g2.index = -1; g2.pv = 0; g2.mesh = -1;
  const bool disc = ty == 3;  // (NablaMimic 0016) MuJoCo C's discreteGeom: box (and the prism), not cylinder or ellipsoid
  float dd;
  hfc_f3 x1, x2;
  if (!hfc_prism_run(v, zb, g2, disc, &dd, &x1, &x2, feat)) return false;
  const hfc_f3 nv = ccd_tpl::nz3(x1 - x2), pm = 0.5f * (x1 + x2);
  *dist = dd; n[0] = nv.x; n[1] = nv.y; n[2] = nv.z; pos[0] = pm.x; pos[1] = pm.y; pos[2] = pm.z;
  return true;
}

// (NablaMimic 0013) a box geom's pose (gp, gq) in heightfield hh's frame: centre c, rotation Rl (row major)
__device__ __forceinline__ void hf_box_local(const float* hh, const float* gp, const float* gq, float* c, float* Rl) {
  const float dw[3] = {gp[0] - hh[0], gp[1] - hh[1], gp[2] - hh[2]};
  hf_mtv3(hh + 3, dw, c);
  float Rg[9];
  quat2mat(gq, Rg);
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      Rl[3 * i + j] = hh[3 + i] * Rg[j] + hh[3 + 3 + i] * Rg[3 + j] + hh[3 + 6 + i] * Rg[6 + j];
}

// (NablaMimic 0013) the native contacts of a box geom and heightfield j, as hfield_native's (MuJoCo C's prism order,
// one per penetrating prism, at most HF_MAXCON)
// (NablaMimic 0016) a cylinder's or ellipsoid's extent along hfield axis k (as MuJoCo C's support along +-e_k)
__device__ __forceinline__ void hf_cvx_extent(int ty, const float* c, const float* Rl, const float* sz, int k,
                                              float* lo, float* hi) {
  for (int sg = 0; sg < 2; sg++) {
    const float s = sg ? -1.f : 1.f;
    const float ld[3] = {s * Rl[3 * k], s * Rl[3 * k + 1], s * Rl[3 * k + 2]};  // R^T (s e_k)
    float l[3];
    if (ty == 5) {
      const float n2 = ld[0] * ld[0] + ld[1] * ld[1];
      const float scl = n2 >= 1e-30f ? sz[0] / sqrtf(n2) : 0.f;
      l[0] = scl * ld[0]; l[1] = scl * ld[1]; l[2] = ld[2] >= 0.f ? sz[1] : -sz[1];
    } else {
      float ls[3] = {ld[0] * sz[0], ld[1] * sz[1], ld[2] * sz[2]};
      const float n2 = ls[0] * ls[0] + ls[1] * ls[1] + ls[2] * ls[2];
      if (n2 < 1e-30f) { l[0] = sz[0]; l[1] = 0.f; l[2] = 0.f; }
      else { const float ni = 1.f / sqrtf(n2); for (int t = 0; t < 3; t++) l[t] = ls[t] * ni * sz[t]; }
    }
    const float x = c[k] + Rl[3 * k] * l[0] + Rl[3 * k + 1] * l[1] + Rl[3 * k + 2] * l[2];
    if (sg) *lo = x; else *hi = x;
  }
}

__device__ __noinline__ int hfield_native_box(int j, const float* sz, const float* gp, const float* gq, HfCon* out,
                                              int* over, int ty = 3) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  float c[3], Rl[9], lo[3], hi3[3];
  hf_box_local(hh, gp, gq, c, Rl);
  for (int k = 0; k < 3; k++) {
    if (ty != 3) { hf_cvx_extent(ty, c, Rl, sz, k, lo + k, hi3 + k); continue; }  // (NablaMimic 0016)
    const float e = fabsf(Rl[3 * k]) * sz[0] + fabsf(Rl[3 * k + 1]) * sz[1] + fabsf(Rl[3 * k + 2]) * sz[2];
    lo[k] = c[k] - e; hi3[k] = c[k] + e;
  }
  *over = 0;
  if (lo[0] > hs[0] || hi3[0] < -hs[0] || lo[1] > hs[1] || hi3[1] < -hs[1] || lo[2] > hs[2] || hi3[2] < -hs[3])
    return 0;
  const float xs = 0.5f * float(ncol - 1) / hs[0], ys = 0.5f * float(nrow - 1) / hs[1];
  const int cmin = max(0, int(floorf((lo[0] + hs[0]) * xs))), cmax = min(ncol - 1, int(ceilf((hi3[0] + hs[0]) * xs)));
  const int rmin = max(0, int(floorf((lo[1] + hs[1]) * ys))), rmax = min(nrow - 1, int(ceilf((hi3[1] + hs[1]) * ys)));
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  int nc = 0;
  for (int rr = rmin; rr < rmax && nc < HF_MAXCON; rr++)
    for (int cc = cmin + 1; cc <= cmax && nc < HF_MAXCON; cc++) {
      float k[4][3];
      hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
#pragma unroll 1
      for (int i = 0; i < 2 && nc < HF_MAXCON; i++) {
        float v[3][3];
        if (!hf_tri(k, i, lo[2], v)) continue;
        HfCon& o = out[nc];
        if (!hfc_box(v, -hs[3], c, Rl, sz, &o.dist, o.n, o.pos, nullptr, ty)) continue;
        for (int q = 0; q < 3; q++) o.q[q] = o.pos[q] + 0.5f * o.dist * o.n[q];
        o.t = 0.f; o.type = HF_DEEP;
        o.pid = ((unsigned)((rr * ncol + cc) << 1 | i) << 4) | 11u;
        nc++;
      }
    }
  return nc;
}

// (NablaMimic 0013) the adjoint's replay of a box's native contact pid
__device__ __noinline__ bool hfield_native_box_one(int j, const float* sz, const float* gp, const float* gq,
                                                   unsigned pid, HfCon* o, int ty = 3) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float c[3], Rl[9], k[4][3], v[3][3];
  hf_box_local(hh, gp, gq, c, Rl);
  const int cell = (int)(pid >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
  if (rr < 0 || rr + 1 >= nrow || cc < 1 || cc >= ncol) return false;
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  hf_tri(k, i, -3.4e38f, v);
  if (!hfc_box(v, -hs[3], c, Rl, sz, &o->dist, o->n, o->pos, nullptr, ty)) return false;
  for (int q = 0; q < 3; q++) o->q[q] = o->pos[q] + 0.5f * o->dist * o->n[q];
  o->t = 0.f; o->type = HF_DEEP; o->pid = pid;
  (void)nrow;
  return true;
}

#if defined(HAS_MESH) && HAS_MESH
// (NablaMimic 0014) a convex mesh g2 (hfield frame; its support warm start g2.index runs on, as MuJoCo C's mjCCDObj)
// against the prism of top vertices v and bottom zb: hfc_box's GJK and EPA
__device__ __noinline__ bool hfc_mesh(const float (*v)[3], float zb, hfc_CGeom& g2, float* dist, float* n, float* pos,
                                      float* feat = nullptr) {
  float dd;
  hfc_f3 x1, x2;
  if (!hfc_prism_run(v, zb, g2, true, &dd, &x1, &x2, feat)) return false;
  const hfc_f3 nv = ccd_tpl::nz3(x1 - x2), pm = 0.5f * (x1 + x2);
  *dist = dd; n[0] = nv.x; n[1] = nv.y; n[2] = nv.z; pos[0] = pm.x; pos[1] = pm.y; pos[2] = pm.z;
  return true;
}

// (NablaMimic 0014) a mesh geom (collision geom g) in heightfield hh's frame, as a CCD geom (warm start index)
__device__ __forceinline__ void hf_mesh_geom(const float* hh, int g, const float* gp, const float* gq, int index,
                                             hfc_CGeom& g2) {
  float c[3], Rl[9];
  hf_box_local(hh, gp, gq, c, Rl);
  g2.pos = hfc_mk3(c[0], c[1], c[2]);
  for (int k = 0; k < 9; k++) g2.R[k] = Rl[k];
  g2.size = hfc_mk3(0.f, 0.f, 0.f); g2.type = 4; g2.index = index; g2.pv = 0; g2.mesh = c_gmesh[g];
}

// (NablaMimic 0014) the native contacts of a mesh geom and heightfield j (MuJoCo C's prism order, at most HF_MAXCON);
// the bounding box from six support calls (+x, -x, +y, -y, +z, -z: MuJoCo C's order, which moves the warm start)
__device__ __noinline__ int hfield_native_mesh(int j, int g, const float* gp, const float* gq, HfCon* out, int* over) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  hfc_CGeom g2;
  hf_mesh_geom(hh, g, gp, gq, -1, g2);
  float lo[3], hi3[3];
  for (int k = 0; k < 3; k++) {
    hfc_f3 d = hfc_mk3(k == 0 ? 1.f : 0.f, k == 1 ? 1.f : 0.f, k == 2 ? 1.f : 0.f);
    hfc_SupportPoint sp = hfc_cv_support(g2, d); g2.index = sp.cached;
    hi3[k] = hfc_cget(sp.point, k);
    sp = hfc_cv_support(g2, -d); g2.index = sp.cached;
    lo[k] = hfc_cget(sp.point, k);
  }
  *over = 0;
  if (lo[0] > hs[0] || hi3[0] < -hs[0] || lo[1] > hs[1] || hi3[1] < -hs[1] || lo[2] > hs[2] || hi3[2] < -hs[3])
    return 0;
  const float xs = 0.5f * float(ncol - 1) / hs[0], ys = 0.5f * float(nrow - 1) / hs[1];
  const int cmin = max(0, int(floorf((lo[0] + hs[0]) * xs))), cmax = min(ncol - 1, int(ceilf((hi3[0] + hs[0]) * xs)));
  const int rmin = max(0, int(floorf((lo[1] + hs[1]) * ys))), rmax = min(nrow - 1, int(ceilf((hi3[1] + hs[1]) * ys)));
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  int nc = 0;
  for (int rr = rmin; rr < rmax && nc < HF_MAXCON; rr++)
    for (int cc = cmin + 1; cc <= cmax && nc < HF_MAXCON; cc++) {
      float k[4][3];
      hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
#pragma unroll 1
      for (int i = 0; i < 2 && nc < HF_MAXCON; i++) {
        float v[3][3];
        if (!hf_tri(k, i, lo[2], v)) continue;
        const int w0 = g2.index;  // (the warm start this prism begins with: the replay's)
        HfCon& o = out[nc];
        if (!hfc_mesh(v, -hs[3], g2, &o.dist, o.n, o.pos)) continue;
        for (int q = 0; q < 3; q++) o.q[q] = o.pos[q] + 0.5f * o.dist * o.n[q];
        o.t = 0.f; o.type = HF_DEEP;
        const unsigned cell = (unsigned)(rr * ncol + cc);
        if (cell >= (1u << 17)) { *over = 1; continue; }  // 17-bit cell id (up to 131,071 cells)
        const unsigned wpack = (w0 >= 0 && (w0 + 1) < (1 << 14)) ? (unsigned)(w0 + 1) : 0u;
        o.pid = (wpack << 18) | (cell << 1) | (unsigned)(i & 1);
        nc++;
      }
    }
  return nc;
}

// (NablaMimic 0014) the adjoint's replay of a mesh's native contact pid (its prism, from the recorded warm start)
__device__ __noinline__ bool hfield_native_mesh_one(int j, int g, const float* gp, const float* gq, unsigned pid,
                                                    HfCon* o) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float k[4][3], v[3][3];
  hfc_CGeom g2;
  hf_mesh_geom(hh, g, gp, gq, (int)(pid >> 18) - 1, g2);
  const int cell = (int)((pid >> 1) & 0x1FFFFu), rr = cell / ncol, cc = cell - rr * ncol, i = (int)(pid & 1u);
  if (rr < 0 || rr + 1 >= nrow || cc < 1 || cc >= ncol) return false;
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  hf_tri(k, i, -3.4e38f, v);
  if (!hfc_mesh(v, -hs[3], g2, &o->dist, o->n, o->pos)) return false;
  for (int q = 0; q < 3; q++) o->q[q] = o->pos[q] + 0.5f * o->dist * o->n[q];
  o->t = 0.f; o->type = HF_DEEP; o->pid = pid;
  return true;
}
#endif


// (NablaMimic 0015) the features of a box's or mesh's native contact pid (its prism replayed): feat as hfc_box's
__device__ __noinline__ bool hfield_native_feat(int j, int gt, const float* sz, const float* gp, const float* gq,
                                                unsigned pid, float* feat) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float k[4][3], v[3][3], dist, n[3], pos[3];
  const bool is_mesh = gt == MESH_GTYPE;
  const int cell = is_mesh ? (int)((pid >> 1) & 0x1FFFFu) : (int)(pid >> 5);
  const int rr = cell / ncol, cc = cell - rr * ncol, i = is_mesh ? (int)(pid & 1u) : (int)((pid >> 4) & 1u);
  if (rr < 0 || rr + 1 >= nrow || cc < 1 || cc >= ncol) return false;
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  hf_tri(k, i, -3.4e38f, v);
  if (gt == 3 || gt == 5 || gt == 7) {  // (NablaMimic 0016: cylinders and ellipsoids too)
    float c[3], Rl[9];
    hf_box_local(hh, gp, gq, c, Rl);
    return hfc_box(v, -hs[3], c, Rl, sz, &dist, n, pos, feat, gt == 3 ? 3 : gt == 5 ? 5 : 8);
  }
#if defined(HAS_MESH) && HAS_MESH
  if (gt == MESH_GTYPE) {
    hfc_CGeom g2;
    hf_mesh_geom(hh, (int)((sz - c_gsize) / 3), gp, gq, (int)(pid >> 18) - 1, g2);
    return hfc_mesh(v, -hs[3], g2, &dist, n, pos, feat);
  }
#endif
  return false;
}

// the native contacts of robot geom (type gt, size sz, pose gp / gq) and heightfield j: out[0..n-1] in MuJoCo C's
// prism order, one per penetrating prism (its deepest candidate; hfield frame), returns n (0..HF_MAXCON); *over: a prism
// emitted more than HF_MAXCAND candidates
__device__ __noinline__ int hfield_native(int j, int gt, const float* sz, const float* gp, const float* gq,
                                          HfCon* out, int* over) {
  if (gt == 3) return hfield_native_box(j, sz, gp, gq, out, over);  // (NablaMimic 0013)
  if (gt == 5) return hfield_native_box(j, sz, gp, gq, out, over, 5);  // (NablaMimic 0016) cylinder
  if (gt == 7) return hfield_native_box(j, sz, gp, gq, out, over, 8);  // (NablaMimic 0016) ellipsoid
#if defined(HAS_MESH) && HAS_MESH
  if (gt == MESH_GTYPE) return hfield_native_mesh(j, (int)((sz - c_gsize) / 3), gp, gq, out, over);  // (NablaMimic 0014)
#endif
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float r = sz[0];
  float a[3], d[3], lo[3], hi3[3];
  hf_core(hh, gt, sz, gp, gq, a, d, lo, hi3);
  *over = 0;
  if (lo[0] > hs[0] || hi3[0] < -hs[0] || lo[1] > hs[1] || hi3[1] < -hs[1] || lo[2] > hs[2] || hi3[2] < -hs[3])
    return 0;
  const float xs = 0.5f * float(ncol - 1) / hs[0], ys = 0.5f * float(nrow - 1) / hs[1];
  const int cmin = max(0, int(floorf((lo[0] + hs[0]) * xs))), cmax = min(ncol - 1, int(ceilf((hi3[0] + hs[0]) * xs)));
  const int rmin = max(0, int(floorf((lo[1] + hs[1]) * ys))), rmax = min(nrow - 1, int(ceilf((hi3[1] + hs[1]) * ys)));
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  HfCand cand[HF_MAXCON + HF_MAXCAND];
  HfEmitAll em{cand, 0, 0, 0u};
  for (int rr = rmin; rr < rmax && em.nc < HF_MAXCON; rr++)
    for (int cc = cmin + 1; cc <= cmax && em.nc < HF_MAXCON; cc++) {
      float k[4][3];
      hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
#pragma unroll 1
      for (int i = 0; i < 2 && em.nc < HF_MAXCON; i++) {
        float v[3][3];
        if (!hf_tri(k, i, lo[2], v)) continue;
        em.tag = (unsigned)((rr * ncol + cc) << 1 | i) << 4;
        const int nc0 = em.nc;
        em.cand = cand + nc0;   // (this prism's candidates from cand[nc0]: room for HF_MAXCAND of them)
        em.nc = 0;
        hf_prism(v, -hs[3], a, d, r, em);
        int kb = -1;
        for (int q = 0; q < em.nc; q++) if (kb < 0 || cand[nc0 + q].dist < cand[nc0 + kb].dist) kb = q;
        if (kb > 0) cand[nc0] = cand[nc0 + kb];
        em.cand = cand;
        em.nc = nc0 + (kb >= 0 ? 1 : 0);
      }
    }
  *over = em.over;
  int nc = em.nc;
  if (nc == 0) return 0;
  for (int q = 0; q < nc; q++) hf_con_of(cand[q], a, d, r, out + q);
  return nc;
}

// the adjoint's replay of a native contact: the candidate pid of geom (gt, sz, gp, gq) and heightfield j, recomputed
// from its prism alone (the forward's bits: the same explicitly rounded functions)
__device__ __noinline__ bool hfield_native_one(int j, int gt, const float* sz, const float* gp, const float* gq,
                                               unsigned pid, HfCon* o) {
  if (gt == 3) return hfield_native_box_one(j, sz, gp, gq, pid, o);  // (NablaMimic 0013)
  if (gt == 5) return hfield_native_box_one(j, sz, gp, gq, pid, o, 5);  // (NablaMimic 0016)
  if (gt == 7) return hfield_native_box_one(j, sz, gp, gq, pid, o, 8);  // (NablaMimic 0016)
#if defined(HAS_MESH) && HAS_MESH
  if (gt == MESH_GTYPE) return hfield_native_mesh_one(j, (int)((sz - c_gsize) / 3), gp, gq, pid, o);  // (NablaMimic 0014)
#endif
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float a[3], d[3], lo[3], hi3[3], k[4][3], v[3][3];
  hf_core(hh, gt, sz, gp, gq, a, d, lo, hi3);
  const int cell = (int)(pid >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
  if (rr < 0 || rr + 1 >= nrow || cc < 1 || cc >= ncol) return false;
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  if (!hf_tri(k, i, lo[2], v)) return false;
  HfEmitOne em;
  em.want = (int)(pid & 15u);
  em.found = false;
  hf_prism(v, -hs[3], a, d, sz[0], em);
  if (!em.found) return false;
  em.c.pid = pid;
  hf_con_of(em.c, a, d, sz[0], o);
  return true;
}

// (NablaMimic) the unit direction e (hfield frame) of the edge of candidate pid's prism (heightfield j) whose interior
// holds the prism point q of an HF_POINT contact; false where q is a vertex (or on no edge). The adjoint needs it: an
// edge point slides along its edge as the geom moves (dq/dc = e e'), a vertex does not
__device__ __noinline__ bool hf_point_edge(int j, unsigned pid, const float* q, float* e) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  const int cell = (int)(pid >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
  if (rr < 0 || rr + 1 >= nrow || cc < 1 || cc >= ncol) return false;
  float k[4][3], v[6][3];
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  hf_tri(k, i, -3.4e38f, v);
  for (int t = 0; t < 3; t++) { v[3 + t][0] = v[t][0]; v[3 + t][1] = v[t][1]; v[3 + t][2] = -hs[3]; }
  const int E[9][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 4}, {2, 5}, {3, 4}, {4, 5}, {5, 3}};
  const float tol = 1e-6f * fmaxf(dx, dy);
  for (int s = 0; s < 9; s++) {
    const float *A = v[E[s][0]], *B = v[E[s][1]];
    float ab[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, aq[3] = {q[0] - A[0], q[1] - A[1], q[2] - A[2]};
    const float l2 = dot3(ab, ab);
    if (l2 <= 0.f) continue;
    const float t = dot3(aq, ab) / l2;
    if (t <= 1e-6f || t >= 1.f - 1e-6f) continue;
    float off[3] = {aq[0] - t * ab[0], aq[1] - t * ab[1], aq[2] - t * ab[2]};
    if (dot3(off, off) > tol * tol) continue;
    const float il = 1.f / sqrtf(l2);
    for (int c = 0; c < 3; c++) e[c] = ab[c] * il;
    return true;
  }
  return false;
}
#endif  // TERRAIN_HF_NATIVE

