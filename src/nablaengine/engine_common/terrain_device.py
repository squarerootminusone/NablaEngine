"""Shared terrain collision CUDA device code (boxes, heightfields, native prisms, and hooks)."""

TERRAIN_DEVICE = r"""
// ---- terrain (nablaengine.terrain): static boxes and heightfields in global memory, shared by every world ----
// set by <unit>_set_terrain (terrain.pack's arrays on the device); grid == nullptr: no terrain uploaded
struct TerrainPtrs {
  const float* box;    // (nbox, 15): pos, rot (row major), half sizes
  const float* hfh;    // (nhf, 16): pos, rot, MuJoCo hfield_size (x, y radius, z scale, z bottom)
  const int* hfi;      // (nhf, 4): nrow, ncol, data address, 0
  const float* hfd;    // heights, MuJoCo's normalised data (times hfield_size z)
  const float* grid;   // x0, y0, 1 / cell, nx, ny, nbox
  const int* cstart;   // (nx ny + 1) cell offsets into citems
  const int* citems;   // element indices: box i, or nbox + heightfield j
  const int* ecell;    // (n, 2) each element's first cell
};
__device__ TerrainPtrs g_ter;
// the block's world's object slots (TERRAIN_NOBJ x 15 floats in com after the COM offset; one world per block), set
// by the kernels as they read com
__shared__ const float* dk_obj;
// a box of the terrain (e < OBJ_E0) or the world's object slot e - OBJ_E0
__device__ __forceinline__ const float* ter_box(int e) { return e >= OBJ_E0 ? dk_obj + 15 * (e - OBJ_E0) : g_ter.box + 15 * e; }

// height and upward unit normal of the heightfield triangle below local (x, y) (NablaMimic: cells split along MuJoCo's
// diagonal, (c, r)-(c+1, r+1), as mjc_ConvexHField's prisms, MuJoCo Warp's and mj_rayHfield; it was the other one,
// which on a curved surface moves heights and normals by the cell's twist); false outside the grid
__device__ __forceinline__ bool hfield_surface(const float* hs, const float* hd, int nrow, int ncol, float x, float y,
                                               float* h, float* n) {
  float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float fc = (x + hs[0]) / dx, fr = (y + hs[1]) / dy;
  if (fc < 0.f || fr < 0.f || fc > float(ncol - 1) || fr > float(nrow - 1)) return false;
  int c0 = min(int(floorf(fc)), ncol - 2), r0 = min(int(floorf(fr)), nrow - 2);
  float u = fc - float(c0), v = fr - float(r0);
  float h00 = hd[r0 * ncol + c0] * hs[2], h10 = hd[r0 * ncol + c0 + 1] * hs[2];
  float h01 = hd[(r0 + 1) * ncol + c0] * hs[2], h11 = hd[(r0 + 1) * ncol + c0 + 1] * hs[2];
  float t[3];
  if (v <= u) {  // (the triangle h00 h10 h11)
    *h = h00 + u * (h10 - h00) + v * (h11 - h10);
    t[0] = -dy * (h10 - h00); t[1] = -dx * (h11 - h10); t[2] = dx * dy;
  } else {  // (the triangle h00 h11 h01)
    *h = h00 + u * (h11 - h01) + v * (h01 - h00);
    t[0] = -dy * (h11 - h01); t[1] = -dx * (h01 - h00); t[2] = dx * dy;
  }
  float il = rsqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
  for (int k = 0; k < 3; k++) n[k] = t[k] * il;
  return true;
}

// The terrain contacts' geometry, shared by the forward and the adjoint's replay (adjoint_contact.TERRAIN_DEVICE):
// one __noinline__ copy of each, so the replay computes the forward's bits (the native heightfield contacts instead are
// explicitly rounded and inlined into both: TERRAIN_HF_NATIVE below). A contact's tape slot is k | element << 8
// (k: capsule_box's candidate, or the heightfield sample point; element: box i, or nbox + heightfield j)

// sphere (centre sp, radius r) against terrain box b (15 words): sphere_box with the normal from the box towards the
// sphere
__device__ __noinline__ void terrain_sphere_box(const float* sp, float r, const float* b, float* dist, float* pos,
                                                float* n) {
  sphere_box(sp, r, b, b + 3, b + 12, dist, pos, n);
  for (int k = 0; k < 3; k++) n[k] = -n[k];
}

// centre of capsule_box's candidate sphere at segment parameter seg (capbox_segs), as capsule_box computes it
__device__ __noinline__ void capbox_point(const float* cp, const float* axisw, float hl, const float* b, float seg,
                                          float* ce) {
  const float *bp = b, *R = b + 3;
  float d[3] = {cp[0] - bp[0], cp[1] - bp[1], cp[2] - bp[2]}, pos[3], axis[3], lc[3], t[3];
  mtv3(R, d, pos);
  mtv3(R, axisw, axis);
  for (int k = 0; k < 3; k++) lc[k] = pos[k] + axis[k] * hl * seg;
  mv3(R, lc, t);
  for (int k = 0; k < 3; k++) ce[k] = bp[k] + t[k];
}

// capsule_box's candidate spheres for a terrain box b (capbox_segs) with a fast path for the common case, a capsule
// resting on a box's top: both ends above the box's local +z face and inside its footprint by more than 1 mm. There
// capsule_box's search ends with the lower end (the -1 end on a tie) against that face (no edge is nearer: they are
// at least 1 mm away horizontally), and the second candidate is the other end (its exits from the face's footprint
// lie beyond the segment): segs = (lower, other), the same values as capbox_segs without its edge search
__device__ __noinline__ int terrain_capbox_segs(const float* cp, const float* axisw, float hl, const float* b,
                                                float* segs) {
  const float *bp = b, *R = b + 3, *bs = b + 12;
  float d[3] = {cp[0] - bp[0], cp[1] - bp[1], cp[2] - bp[2]}, pos[3], axis[3], dz[2];
  mtv3(R, d, pos);
  mtv3(R, axisw, axis);
  bool fast = true;
  for (int e = 0; e < 2 && fast; e++) {
    float tip[3];
    for (int j = 0; j < 3; j++) tip[j] = pos[j] + float(2 * e - 1) * (axis[j] * hl);
    fast = fabsf(tip[0]) <= bs[0] - 1e-3f && fabsf(tip[1]) <= bs[1] - 1e-3f && tip[2] > bs[2];
    dz[e] = (bs[2] - tip[2]) * (bs[2] - tip[2]);
  }
  if (!fast) return capbox_segs(cp, axisw, hl, bp, R, bs, segs);
  segs[0] = dz[1] < dz[0] ? 1.f : -1.f;
  segs[1] = -segs[0];
  return 2;
}

// robot geom g (sphere or capsule, pose gx / gq) against terrain box e. Broad phase: the geom's bounding sphere
// against the oriented box (the squared distance from the geom's centre to the box, in the box's frame, against the
// bounding radius squared, with a relative margin of 2e-4 and 1e-6 m^2: conservative, a contact needs the geom to
// touch the box); large boxes (stair treads, platforms) no longer send every geom within their bounding sphere through
// the narrow phase
template <class S>
__device__ void terrain_box(S& s, int pair, int g, int e) {
  const float* b = ter_box(e);
  if (!(b[12] > 0.f)) return;  // an absent object slot
  const float* p = s.gx[g];
  float d[3] = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
  {
    const float rg = c_grbound[g];
    float q2 = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
      const float l = b[3 + i] * d[0] + b[6 + i] * d[1] + b[9 + i] * d[2];  // (R' d)_i
      const float o = fmaxf(fabsf(l) - b[12 + i], 0.f);
      q2 += o * o;
    }
    if (q2 > rg * rg * 1.0002f + 1e-6f) return;
  }
  const float* sz = c_gsize + 3 * g;
  float dist, pos[3], n[3], fr[9];
  if (c_gtype[g] == 1) {
    terrain_sphere_box(p, sz[0], b, &dist, pos, n);
    if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, e << 8, dist, pos, fr); }
  } else if (c_gtype[g] == 2) {
    float axis[3], segs[2], ce[3];
    zaxis_rn(s.gq[g], axis);
    const int ns = terrain_capbox_segs(p, axis, sz[1], b, segs);
    for (int k = 0; k < ns; k++) {
      capbox_point(p, axis, sz[1], b, segs[k], ce);
      terrain_sphere_box(ce, sz[0], b, &dist, pos, n);
      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, k | e << 8, dist, pos, fr); }
    }
  }
}

// sample point k of robot geom g (type gt, size sz, pose gp / gq) against terrain heightfield j: (sphere: the centre;
// capsule: TERRAIN_CAP_PTS points w = -1 .. 1 along the axis) against the plane of the heightfield triangle below it
// (the analytic mode): dist = n_z (q_z - h) - r, pos = q - (r + dist / 2) n, normal nw (world,
// from the terrain towards the geom); false outside the grid
__device__ __noinline__ bool terrain_hfield_point(int j, int gt, const float* sz, const float* gp, const float* gq,
                                                  int k, float* dist, float* pos, float* nw) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float* R = hh + 3;
  float d[3] = {gp[0] - hh[0], gp[1] - hh[1], gp[2] - hh[2]}, q[3], al[3] = {0.f, 0.f, 0.f}, w = 0.f;
  mtv3(R, d, q);  // the geom centre in the heightfield's frame
  if (gt == 2) {
    float axis[3];
    zaxis_rn(gq, axis);
    mtv3(R, axis, al);
    w = TERRAIN_CAP_PTS > 1 ? -1.f + float(k) * 2.f / float(TERRAIN_CAP_PTS - 1) : 0.f;
  }
  for (int i = 0; i < 3; i++) q[i] += w * sz[1] * al[i];
  float h, n[3];
  if (!hfield_surface(hh + 12, g_ter.hfd + hi[2], hi[0], hi[1], q[0], q[1], &h, n)) return false;
  *dist = (q[2] - h) * n[2] - sz[0];
  float posl[3];
  for (int i = 0; i < 3; i++) posl[i] = q[i] - (sz[0] + 0.5f * (*dist)) * n[i];
  mv3(R, posl, pos);
  for (int i = 0; i < 3; i++) pos[i] += hh[i];
  mv3(R, n, nw);
  return true;
}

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
#if HF_DEEP_CCD
    {  // (NablaMimic 0012) MuJoCo C's contact for the deep case: GJK and EPA on the prism and the full shape
      float cd, cn[3], ct;
      if (hfc_deep(P, a, d, r, &cd, cn, &ct)) emit(HF_DEEP, cd, cn, ct, 11);
      return;
    }
#endif
    emit(HF_DEEP, RSUB(-best, r), bu, tdeep, 11);
    return;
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
  const bool tri0 = v[2][0] == v[0][0];  // (hf_tri: triangle 0's v2 is k2, above k0)
  const int ord[3] = {tri0 ? 2 : 0, tri0 ? 0 : 2, 1};
  hfc_f3 pv[6];
  for (int i = 0; i < 3; i++) {
    pv[3 + i] = hfc_mk3(v[ord[i]][0], v[ord[i]][1], v[ord[i]][2]);
    pv[i] = hfc_mk3(v[ord[i]][0], v[ord[i]][1], zb);
  }
  hfc_CGeom g1, g2;
  g1.pos = hfc_mk3(0.f, 0.f, 0.f);
  for (int k = 0; k < 9; k++) g1.R[k] = (k % 4 == 0) ? 1.f : 0.f;
  g1.size = hfc_mk3(0.f, 0.f, 0.f); g1.type = 7; g1.index = -1; g1.pv = pv;
  g2.pos = hfc_mk3(c[0], c[1], c[2]);
  for (int k = 0; k < 9; k++) g2.R[k] = Rl[k];
  g2.size = hfc_mk3(sz[0], sz[1], sz[2]); g2.type = ty; g2.index = -1; g2.pv = 0;
  const bool disc = ty == 3;  // (NablaMimic 0016) MuJoCo C's discreteGeom: box (and the prism), not cylinder or ellipsoid
  hfc_f3 c1 = hfc_mk3(0.f, 0.f, 0.f);
  for (int i = 0; i < 6; i++) c1 = c1 + pv[i];
  c1 = c1 * (1.f / 6.f);
  const float tol = HFC_CCD_TOLERANCE;
  hfc_GJKResult res;
  hfc_cv_gjk(tol, HFC_ITERATIONS, g1, g2, c1, g2.pos, 0.f, disc, res);
  if (res.dist > tol || res.dim < 2 || res.separated) return false;
  hfc_Polytope pt;
  pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0;
  if (res.dim == 2) { hfc_polytope2(pt, res, g1, g2); if (pt.status == -1) res.dim = 3; }
  else if (res.dim == 4) { hfc_polytope4(pt, res); if (pt.status == -1) res.dim = 3; }
  if (res.dim == 3) { pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0; hfc_polytope3(pt, res, g1, g2); }
  if (pt.status) return false;
#if CV_EPA_C
  const int f = hfc_cv_epa_c(tol, HFC_ITERATIONS, pt, g1, g2, disc);
#else
  const int f = hfc_cv_epa(tol, HFC_ITERATIONS, pt, g1, g2, disc);
#endif
  if (f < 0) return false;
  hfc_f3 x1, x2;
  const float dd = hfc_epa_witness(pt, f, &x1, &x2);
  if (feat) {  // (NablaMimic 0015) the final face's support pairs: prism points 0..8, the shape's 9..17 (hfield frame)
    int fv[3];
    hfc_face_verts(pt.face[f], fv);
    for (int k = 0; k < 3; k++) {
      const hfc_f3 a = pt.vert[2 * fv[k]], b = pt.vert[2 * fv[k] + 1];
      feat[3 * k] = a.x; feat[3 * k + 1] = a.y; feat[3 * k + 2] = a.z;
      feat[9 + 3 * k] = b.x; feat[9 + 3 * k + 1] = b.y; feat[9 + 3 * k + 2] = b.z;
    }
  }
  if (!(dd < 0.f)) return false;
  const hfc_f3 nv = hfc_nz3(x1 - x2), pm = 0.5f * (x1 + x2);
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
  const bool tri0 = v[2][0] == v[0][0];
  const int ord[3] = {tri0 ? 2 : 0, tri0 ? 0 : 2, 1};
  hfc_f3 pv[6];
  for (int i = 0; i < 3; i++) {
    pv[3 + i] = hfc_mk3(v[ord[i]][0], v[ord[i]][1], v[ord[i]][2]);
    pv[i] = hfc_mk3(v[ord[i]][0], v[ord[i]][1], zb);
  }
  hfc_CGeom g1;
  g1.pos = hfc_mk3(0.f, 0.f, 0.f);
  for (int k = 0; k < 9; k++) g1.R[k] = (k % 4 == 0) ? 1.f : 0.f;
  g1.size = hfc_mk3(0.f, 0.f, 0.f); g1.type = 7; g1.index = -1; g1.pv = pv; g1.mesh = -1;
  hfc_f3 c1 = hfc_mk3(0.f, 0.f, 0.f);
  for (int i = 0; i < 6; i++) c1 = c1 + pv[i];
  c1 = c1 * (1.f / 6.f);
  const float tol = HFC_CCD_TOLERANCE;
  hfc_GJKResult res;
  hfc_cv_gjk(tol, HFC_ITERATIONS, g1, g2, c1, g2.pos, 0.f, true, res);
  if (res.dist > tol || res.dim < 2 || res.separated) return false;
  hfc_Polytope pt;
  pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0;
  if (res.dim == 2) { hfc_polytope2(pt, res, g1, g2); if (pt.status == -1) res.dim = 3; }
  else if (res.dim == 4) { hfc_polytope4(pt, res); if (pt.status == -1) res.dim = 3; }
  if (res.dim == 3) { pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0; hfc_polytope3(pt, res, g1, g2); }
  if (pt.status) return false;
#if CV_EPA_C
  const int f = hfc_cv_epa_c(tol, HFC_ITERATIONS, pt, g1, g2, true);
#else
  const int f = hfc_cv_epa(tol, HFC_ITERATIONS, pt, g1, g2, true);
#endif
  if (f < 0) return false;
  hfc_f3 x1, x2;
  const float dd = hfc_epa_witness(pt, f, &x1, &x2);
  if (feat) {  // (NablaMimic 0015) the final face's support pairs: prism points 0..8, the shape's 9..17 (hfield frame)
    int fv[3];
    hfc_face_verts(pt.face[f], fv);
    for (int k = 0; k < 3; k++) {
      const hfc_f3 a = pt.vert[2 * fv[k]], b = pt.vert[2 * fv[k] + 1];
      feat[3 * k] = a.x; feat[3 * k + 1] = a.y; feat[3 * k + 2] = a.z;
      feat[9 + 3 * k] = b.x; feat[9 + 3 * k + 1] = b.y; feat[9 + 3 * k + 2] = b.z;
    }
  }
  if (!(dd < 0.f)) return false;
  const hfc_f3 nv = hfc_nz3(x1 - x2), pm = 0.5f * (x1 + x2);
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
        o.pid = ((unsigned)((rr * ncol + cc) << 1 | i) << 4) | 11u | ((unsigned)(w0 + 1) << 17);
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
  hf_mesh_geom(hh, g, gp, gq, (int)(pid >> 17) - 1, g2);
  const int cell = (int)((pid & 0x1FFFFu) >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  hf_tri(k, i, -3.4e38f, v);
  if (!hfc_mesh(v, -hs[3], g2, &o->dist, o->n, o->pos)) return false;
  for (int q = 0; q < 3; q++) o->q[q] = o->pos[q] + 0.5f * o->dist * o->n[q];
  o->t = 0.f; o->type = HF_DEEP; o->pid = pid;
  (void)nrow;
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
  const int cell = (int)((pid & 0x1FFFFu) >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
  hf_cell(hs, hd, ncol, dx, dy, rr, cc, k);
  hf_tri(k, i, -3.4e38f, v);
  (void)nrow;
  if (gt == 3 || gt == 5 || gt == 7) {  // (NablaMimic 0016: cylinders and ellipsoids too)
    float c[3], Rl[9];
    hf_box_local(hh, gp, gq, c, Rl);
    return hfc_box(v, -hs[3], c, Rl, sz, &dist, n, pos, feat, gt == 3 ? 3 : gt == 5 ? 5 : 8);
  }
#if defined(HAS_MESH) && HAS_MESH
  if (gt == 4) {
    hfc_CGeom g2;
    hf_mesh_geom(hh, (int)((sz - c_gsize) / 3), gp, gq, (int)(pid >> 17) - 1, g2);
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
  if (gt == 4) return hfield_native_mesh(j, (int)((sz - c_gsize) / 3), gp, gq, out, over);  // (NablaMimic 0014)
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
  if (gt == 4) return hfield_native_mesh_one(j, (int)((sz - c_gsize) / 3), gp, gq, pid, o);  // (NablaMimic 0014)
#endif
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *hs = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  float a[3], d[3], lo[3], hi3[3], k[4][3], v[3][3];
  hf_core(hh, gt, sz, gp, gq, a, d, lo, hi3);
  const int cell = (int)(pid >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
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
  (void)nrow;
  const float dx = 2.f * hs[0] / float(ncol - 1), dy = 2.f * hs[1] / float(nrow - 1);
  const int cell = (int)(pid >> 5), rr = cell / ncol, cc = cell - rr * ncol, i = (int)((pid >> 4) & 1u);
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

// ---- height scan (torch_ffi.raycast): rays against the terrain, MuJoCo Warp's ray_box / ray_hfield (ray.py) ----
#define TR_MINVAL 1e-15f  // mjMINVAL
__device__ __forceinline__ float tr_div(float x, float y) { return x / (y != 0.f ? y : TR_MINVAL); }

// _ray_quad: the first non-negative solution of a x^2 + 2 b x + c = 0, else -1
__device__ __forceinline__ float tr_quad(float a, float b, float c) {
  float det = b * b - a * c;
  if (det < TR_MINVAL) return -1.f;
  det = sqrtf(det);
  const float den = tr_div(1.f, a), x0 = (-b - det) * den, x1 = (-b + det) * den;
  return x0 >= 0.f ? x0 : (x1 >= 0.f ? x1 : -1.f);
}

// ray_box: box at pos with rotation R (row major) and half sizes sz; all[6]: per side solutions (or -1), nrm: world
__device__ float tr_box(const float* pos, const float* R, const float* sz, const float* pnt, const float* vec, float* all,
                        float* nrm) {
  for (int i = 0; i < 6; i++) all[i] = -1.f;
  for (int k = 0; k < 3; k++) nrm[k] = 0.f;
  float dif[3] = {pnt[0] - pos[0], pnt[1] - pos[1], pnt[2] - pos[2]};
  if (tr_quad(dot3(vec, vec), dot3(vec, dif), dot3(dif, dif) - dot3(sz, sz)) < 0.f) return -1.f;  // bounding sphere
  float lp[3], lv[3];
  mtv3(R, dif, lp);
  mtv3(R, vec, lv);
  float x = -1.f;
  int fa = -1, fs = -1;
  for (int i = 0; i < 3; i++) {
    if (!(fabsf(lv[i]) > TR_MINVAL)) continue;
    for (int side = -1; side < 2; side += 2) {
      const float sol = (float(side) * sz[i] - lp[i]) / lv[i];
      if (sol >= 0.f) {
        const int i0 = i == 0 ? 1 : 0, i1 = i == 2 ? 1 : 2;
        const float p0 = lp[i0] + sol * lv[i0], p1 = lp[i1] + sol * lv[i1];
        if (fabsf(p0) <= sz[i0] && fabsf(p1) <= sz[i1]) {
          if (x < 0.f || sol < x) { x = sol; fa = i; fs = side; }
          all[2 * i + (side + 1) / 2] = sol;
        }
      }
    }
  }
  if (x >= 0.f) {
    float nl[3] = {0.f, 0.f, 0.f};
    nl[fa] = float(fs);
    mv3(R, nl, nrm);
  }
  return x;
}

// _ray_triangle (local frame; b0, b1: _orthogonal_basis of the ray direction)
__device__ float tr_tri(const float* v0, const float* v1, const float* v2, const float* pnt, const float* vec,
                        const float* b0, const float* b1, float* nrm) {
  float d0[3], d1[3], d2[3];
  for (int k = 0; k < 3; k++) { d0[k] = v0[k] - pnt[k]; d1[k] = v1[k] - pnt[k]; d2[k] = v2[k] - pnt[k]; }
  const float p00 = dot3(d0, b0), p01 = dot3(d0, b1), p10 = dot3(d1, b0), p11 = dot3(d1, b1), p20 = dot3(d2, b0),
              p21 = dot3(d2, b1);
  if ((p00 > 0.f && p10 > 0.f && p20 > 0.f) || (p00 < 0.f && p10 < 0.f && p20 < 0.f) ||
      (p01 > 0.f && p11 > 0.f && p21 > 0.f) || (p01 < 0.f && p11 < 0.f && p21 < 0.f))
    return -1.f;
  const float A00 = p00 - p20, A10 = p10 - p20, A01 = p01 - p21, A11 = p11 - p21, bb0 = -p20, bb1 = -p21;
  const float det = A00 * A11 - A10 * A01;
  if (fabsf(det) < TR_MINVAL) return -1.f;
  const float t0 = (A11 * bb0 - A10 * bb1) / det, t1 = (-A01 * bb0 + A00 * bb1) / det;
  if (t0 < 0.f || t1 < 0.f || t0 + t1 > 1.f) return -1.f;
  float e0[3], e1[3], e2[3], n[3];
  for (int k = 0; k < 3; k++) { e0[k] = v0[k] - v2[k]; e1[k] = v1[k] - v2[k]; e2[k] = pnt[k] - v2[k]; }
  cross(e0, e1, n);
  const float den = dot3(vec, n);
  if (fabsf(den) < TR_MINVAL) return -1.f;
  const float dist = -dot3(e2, n) / den, il = rsqrtf(dot3(n, n));
  for (int k = 0; k < 3; k++) nrm[k] = n[k] * il;
  return dist >= 0.f ? dist : -1.f;
}

// ray_hfield: terrain heightfield j (the base box, the top box, the triangles under the ray's part in the top box,
// split along the (c, r)-(c+1, r+1) diagonal as MuJoCo Warp's rays, and the top box's sides under the boundary heights)
__device__ float tr_hfield(int j, const float* pnt, const float* vec, float* nrm) {
  const float* hh = g_ter.hfh + 16 * j;
  const int* hi = g_ter.hfi + 4 * j;
  const float *pos = hh, *R = hh + 3, *size = hh + 12, *hd = g_ter.hfd + hi[2];
  const int nrow = hi[0], ncol = hi[1];
  const float col[3] = {R[2], R[5], R[8]};
  const float bs = size[3] * 0.5f, ts = size[2] * 0.5f;
  float bsz[3] = {size[0], size[1], bs}, tsz[3] = {size[0], size[1], ts}, bpos[3], tpos[3], allb[6], all[6], nb[3],
        nt[3];
  for (int k = 0; k < 3; k++) { bpos[k] = pos[k] - col[k] * bs; tpos[k] = pos[k] + col[k] * ts; }
  float x = tr_box(bpos, R, bsz, pnt, vec, allb, nb);
  const float top = tr_box(tpos, R, tsz, pnt, vec, all, nt);
  if (top < 0.f) { for (int k = 0; k < 3; k++) nrm[k] = nb[k]; return x; }
  float dif[3] = {pnt[0] - pos[0], pnt[1] - pos[1], pnt[2] - pos[2]}, lp[3], lv[3];
  mtv3(R, dif, lp);
  mtv3(R, vec, lv);
  const float sg = lv[2] >= 0.f ? 1.f : -1.f, a = -1.f / (sg + lv[2]), b = lv[0] * lv[1] * a;
  const float b0[3] = {1.f + sg * lv[0] * lv[0] * a, sg * b, -sg * lv[0]}, b1[3] = {b, sg + lv[1] * lv[1] * a, -lv[1]};
  float s0 = 0.f, s1 = top;
  for (int i = 0; i < 6; i++)
    if (all[i] > s1) { s0 = top; s1 = all[i]; }
  const float dx = tr_div(2.f * size[0], float(ncol - 1)), dy = tr_div(2.f * size[1], float(nrow - 1));
  const float SX0 = tr_div(lp[0] + s0 * lv[0] + size[0], dx), SX1 = tr_div(lp[0] + s1 * lv[0] + size[0], dx);
  const float SY0 = tr_div(lp[1] + s0 * lv[1] + size[1], dy), SY1 = tr_div(lp[1] + s1 * lv[1] + size[1], dy);
  const int cmin = max(0, int(floorf(fminf(SX0, SX1)) - 1.f)), cmax = min(ncol - 1, int(ceilf(fmaxf(SX0, SX1)) + 1.f));
  const int rmin = max(0, int(floorf(fminf(SY0, SY1)) - 1.f)), rmax = min(nrow - 1, int(ceilf(fmaxf(SY0, SY1)) + 1.f));
  float nl[3] = {0.f, 0.f, 0.f};
  if (x >= 0.f) mtv3(R, nb, nl);
  for (int r = rmin; r < rmax; r++)
    for (int c = cmin; c < cmax; c++) {
      const float x0 = dx * float(c) - size[0], x1 = dx * float(c + 1) - size[0];
      const float y0 = dy * float(r) - size[1], y1 = dy * float(r + 1) - size[1];
      const float h00 = hd[r * ncol + c] * size[2], h10 = hd[r * ncol + c + 1] * size[2];
      const float h11 = hd[(r + 1) * ncol + c + 1] * size[2], h01 = hd[(r + 1) * ncol + c] * size[2];
      const float va[3] = {x0, y0, h00}, vb[3] = {x1, y0, h10}, vc[3] = {x1, y1, h11}, vd[3] = {x0, y1, h01};
      float nt2[3];
      float sol = tr_tri(va, vb, vc, lp, lv, b0, b1, nt2);
      if (sol >= 0.f && (x < 0.f || sol < x)) { x = sol; for (int k = 0; k < 3; k++) nl[k] = nt2[k]; }
      sol = tr_tri(va, vc, vd, lp, lv, b0, b1, nt2);
      if (sol >= 0.f && (x < 0.f || sol < x)) { x = sol; for (int k = 0; k < 3; k++) nl[k] = nt2[k]; }
    }
  for (int i = 0; i < 4; i++) {
    if (!(all[i] >= 0.f && (all[i] < x || x < 0.f))) continue;
    const float z = tr_div(lp[2] + all[i] * lv[2], size[2]);
    float y, y0, z0, z1;
    if (i < 2) {
      y = tr_div(lp[1] + all[i] * lv[1] + size[1], dy);
      y0 = fmaxf(0.f, fminf(float(nrow - 2), floorf(y)));
      const int k0 = int(rintf(y0)), k1 = int(rintf(y0 + 1.f));
      z0 = i == 1 ? hd[k0 * ncol + ncol - 1] : hd[k0 * ncol];
      z1 = i == 1 ? hd[k1 * ncol + ncol - 1] : hd[k1 * ncol];
    } else {
      y = tr_div(lp[0] + all[i] * lv[0] + size[0], dx);
      y0 = fmaxf(0.f, fminf(float(ncol - 2), floorf(y)));
      const int k0 = int(rintf(y0)), k1 = int(rintf(y0 + 1.f));
      z0 = i == 3 ? hd[k0 + (nrow - 1) * ncol] : hd[k0];
      z1 = i == 3 ? hd[k1 + (nrow - 1) * ncol] : hd[k1];
    }
    if (z < z0 * (y0 + 1.f - y) + z1 * (y - y0)) {
      x = all[i];
      nl[0] = float(i == 1) - float(i == 0); nl[1] = float(i == 3) - float(i == 2); nl[2] = 0.f;
    }
  }
  if (x >= 0.f) mv3(R, nl, nrm);
  else for (int k = 0; k < 3; k++) nrm[k] = 0.f;
  return x;
}

// n rays (origins pnt, unit directions vec, world, 3 floats each) against the terrain: dist (the nearest hit; -1 for
// none or beyond maxd) and nrm (its world normal, 0 for none); the elements in the grid cells along the segment
// pnt .. pnt + maxd vec, row by row from the origin's: in each grid row, the columns the segment crosses in that row's
// band (padded by TR_PAD on every side, so a hit on a cell boundary finds its element), and no further row once the
// nearest hit is nearer than the row's entry (a long slanted ray visits about its length in cells, not its bounding
// box's area); a heightfield is measured once per ray (tr_hfield walks the whole ray over it, whatever the cell)
#define TR_PAD 1e-3f
__global__ void k_terrain_rays(int n, const float* pnt, const float* vec, float maxd, float* dist, float* nrm) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float *p = pnt + 3 * i, *v = vec + 3 * i;
  float best = -1.f, bn[3] = {0.f, 0.f, 0.f};
  if (g_ter.grid != nullptr) {
    const float x0 = g_ter.grid[0], y0 = g_ter.grid[1], ic = g_ter.grid[2], cell = 1.f / ic;
    const int nx = int(g_ter.grid[3]), ny = int(g_ter.grid[4]), nbox = int(g_ter.grid[5]);
    const float ey = p[1] + maxd * v[1];
    const int ra = int(floorf((p[1] - TR_PAD - y0) * ic)), rb = int(floorf((p[1] + TR_PAD - y0) * ic));
    const int ea = int(floorf((ey - TR_PAD - y0) * ic)), eb = int(floorf((ey + TR_PAD - y0) * ic));
    unsigned long long hf_seen[2] = {0ull, 0ull};
    const bool up = v[1] >= 0.f;  // rows in the order the ray passes them
    const int rlo = max(0, min(ra, ea)), rhi = min(ny - 1, max(rb, eb));
    for (int j = 0; j <= rhi - rlo; j++) {
      const int r = up ? rlo + j : rhi - j;
      // the segment's parameters in the padded band of row r, then its x extent there
      const float yb0 = y0 + float(r) * cell - TR_PAD, yb1 = y0 + float(r + 1) * cell + TR_PAD;
      float t0 = 0.f, t1 = maxd;
      if (fabsf(v[1]) > 1e-12f) {
        float ta = (yb0 - p[1]) / v[1], tb = (yb1 - p[1]) / v[1];
        t0 = fmaxf(t0, fminf(ta, tb)); t1 = fminf(t1, fmaxf(ta, tb));
      } else if (p[1] < yb0 || p[1] > yb1) continue;
      if (t0 > t1) continue;
      if (best >= 0.f && best < t0) break;  // every later row is entered beyond the nearest hit
      const float xa = p[0] + t0 * v[0], xb = p[0] + t1 * v[0];
      const int c0 = max(0, int(floorf((fminf(xa, xb) - TR_PAD - x0) * ic)));
      const int c1 = min(nx - 1, int(floorf((fmaxf(xa, xb) + TR_PAD - x0) * ic)));
      for (int c = c0; c <= c1; c++)
        for (int k = g_ter.cstart[r * nx + c]; k < g_ter.cstart[r * nx + c + 1]; k++) {
          const int e = g_ter.citems[k];
          float all[6], nn[3], d;
          if (e < nbox) { const float* b = g_ter.box + 15 * e; d = tr_box(b, b + 3, b + 12, p, v, all, nn); }
          else {  // a heightfield spans many cells: each one is measured once per ray (the first 128 heightfields)
            const int j = e - nbox;
            if (j < 128) {
              const unsigned long long bit = 1ull << (j & 63);
              if (hf_seen[j >> 6] & bit) continue;
              hf_seen[j >> 6] |= bit;
            }
            d = tr_hfield(j, p, v, nn);
          }
          if (d >= 0.f && (best < 0.f || d < best)) { best = d; for (int q = 0; q < 3; q++) bn[q] = nn[q]; }
        }
    }
  }
  if (best > maxd) best = -1.f;
  dist[i] = best;
  for (int q = 0; q < 3; q++) nrm[3 * i + q] = best >= 0.f ? bn[q] : 0.f;
}

// robot geom g against terrain heightfield j (element nbox + j)
template <class S>
__device__ void terrain_hfield(S& s, int pair, int g, int j, int nbox) {
  const float* hh = g_ter.hfh + 16 * j;
  float d[3] = {s.gx[g][0] - hh[0], s.gx[g][1] - hh[1], s.gx[g][2] - hh[2]}, pl[3];
  mtv3(hh + 3, d, pl);
  if (pl[2] - c_grbound[g] > hh[14]) return;  // above the heightfield's top
#if TERRAIN_HF_NATIVE
  HfCon con[HF_MAXCON];
  int over;
  const int nn = hfield_native(j, c_gtype[g], c_gsize + 3 * g, s.gx[g], s.gq[g], con, &over);
  if (over) atomicOr(&s.unsupported, 4);  // candidates dropped (counted as a contact overflow)
  for (int k = 0; k < nn; k++) {
    float pos[3], nw[3], fr[9];
    hf_world_point(hh, con[k].pos, pos);
    hf_mv3(hh + 3, con[k].n, nw);
    make_frame(nw, fr);
    const int c = add_contact_aux(s, pair, k | (nbox + j) << 8, con[k].dist, pos, fr);
    if (c >= 0) s.con_aux[c] = con[k].pid;  // the tape's taux: the adjoint replays this prism candidate only
  }
  return;
#endif
  const int gt = c_gtype[g], npts = gt == 2 ? TERRAIN_CAP_PTS : 1;
  for (int k = 0; k < npts; k++) {
    float dist, pos[3], nw[3], fr[9];
    if (!terrain_hfield_point(j, gt, c_gsize + 3 * g, s.gx[g], s.gq[g], k, &dist, pos, nw) || dist >= 0.f) continue;
    make_frame(nw, fr);
    add_contact(s, pair, k | (nbox + j) << 8, dist, pos, fr);
  }
}

// permutation of a per-contact array: contact c (lanes c, c - 32) moves to rk[c / 32] (terrain_sort_contacts)
template <class T>
__device__ __forceinline__ void con_permute(T* a, int ncon, int lane, const int* rk) {
  const T v0 = a[min(lane, MAXCON - 1)], v1 = a[min(lane + 32, MAXCON - 1)];
  __syncwarp();
  if (lane < ncon) a[rk[0]] = v0;
  if (lane + 32 < ncon) a[rk[1]] = v1;
  __syncwarp();
}
template <int K, class T>
__device__ __forceinline__ void con_permute_k(T (*a)[K], int ncon, int lane, const int* rk) {
  for (int k = 0; k < K; k++) {
    const T v0 = a[min(lane, MAXCON - 1)][k], v1 = a[min(lane + 32, MAXCON - 1)][k];
    __syncwarp();
    if (lane < ncon) a[rk[0]][k] = v0;
    if (lane + 32 < ncon) a[rk[1]][k] = v1;
    __syncwarp();
  }
}

// A terrain build's contact order: sorted by (pair, element, slot), ties (one lane's contacts of one pair and element)
// in their order of arrival. add_contact takes its slots with atomicAdd from divergent lanes, so the arrival order
// depends on the work of the other lanes (e.g. a broad phase that skips more elements): sorted, the order, and hence
// the constraint rows and the solver's bits, depend only on the contact set. A stable rank per contact (lanes c and
// c + 32), then each per-contact array permuted; nothing moves when the contacts arrived sorted
template <class S>
__device__ void terrain_sort_contacts(S& s, int ncon, int lane) {
#if TERRAIN_SORT
  __syncwarp();
  unsigned long long key[2];
  int rk[2] = {0, 0};
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int c = lane + 32 * h;
    key[h] = c < ncon ? (unsigned long long)s.con_pair[c] << 32 | (unsigned long long)s.con_elem[c] << 8 |
                            (unsigned long long)s.con_slot[c]
                      : ~0ull;
  }
  for (int j = 0; j < ncon; j++) {
    const unsigned long long kj = __shfl_sync(0xffffffffu, j < 32 ? key[0] : key[1], j & 31);
#pragma unroll
    for (int h = 0; h < 2; h++) rk[h] += kj < key[h] || (kj == key[h] && j < lane + 32 * h);
  }
  if (!__any_sync(0xffffffffu, (lane < ncon && rk[0] != lane) || (lane + 32 < ncon && rk[1] != lane + 32))) return;
  if (ncon <= 32) {  // (warp-uniform) one contact per lane: every word read, then written at its rank
    int pr = 0, dm = 0;
    unsigned char sl = 0;
    unsigned short el = 0;
    float di = 0.f, mu = 0.f, ps[3] = {0.f, 0.f, 0.f}, fr[9];
#ifdef PW_TORS
    float mus = 0.f;
#endif
#if TERRAIN_HF_NATIVE
    unsigned aux = 0u;
#endif
    if (lane < ncon) {
      pr = s.con_pair[lane]; sl = s.con_slot[lane]; el = s.con_elem[lane]; dm = s.con_dim[lane];
      di = s.con_dist[lane]; mu = s.con_mu[lane];
      for (int k = 0; k < 3; k++) ps[k] = s.con_pos[lane][k];
      for (int k = 0; k < 9; k++) fr[k] = s.con_frame[lane][k];
#ifdef PW_TORS
      mus = s.con_mus[lane];
#endif
#if TERRAIN_HF_NATIVE
      aux = s.con_aux[lane];
#endif
    }
    __syncwarp();
    if (lane < ncon) {
      const int c = rk[0];
      s.con_pair[c] = pr; s.con_slot[c] = sl; s.con_elem[c] = el; s.con_dim[c] = dm;
      s.con_dist[c] = di; s.con_mu[c] = mu;
      for (int k = 0; k < 3; k++) s.con_pos[c][k] = ps[k];
      for (int k = 0; k < 9; k++) s.con_frame[c][k] = fr[k];
#ifdef PW_TORS
      s.con_mus[c] = mus;
#endif
#if TERRAIN_HF_NATIVE
      s.con_aux[c] = aux;
#endif
    }
    __syncwarp();
    return;
  }
  con_permute(s.con_pair, ncon, lane, rk);
  con_permute(s.con_slot, ncon, lane, rk);
  con_permute(s.con_elem, ncon, lane, rk);
  con_permute(s.con_dim, ncon, lane, rk);
  con_permute(s.con_dist, ncon, lane, rk);
  con_permute(s.con_mu, ncon, lane, rk);
#ifdef PW_TORS
  con_permute(s.con_mus, ncon, lane, rk);  // (world_params: foot_torsional)
#endif
#if TERRAIN_HF_NATIVE
  con_permute(s.con_aux, ncon, lane, rk);
#endif
  con_permute_k(s.con_pos, ncon, lane, rk);
  con_permute_k(s.con_frame, ncon, lane, rk);
#endif
}

// the terrain's contacts of the robot geoms (virtual pairs NPAIR .. NPAIR + NTG - 1), one geom per lane
template <class S>
__device__ void collide_terrain(S& s, int lane) {
#if TERRAIN_NOBJ > 0
  for (int t = lane; t < NTG * TERRAIN_NOBJ; t += 32)  // the world's objects (one geom-object pair per lane)
    terrain_box(s, NPAIR + t / TERRAIN_NOBJ, PG2(NPAIR + t / TERRAIN_NOBJ), OBJ_E0 + t % TERRAIN_NOBJ);
#endif
  if (g_ter.grid == nullptr) return;
  const float x0 = g_ter.grid[0], y0 = g_ter.grid[1], ic = g_ter.grid[2];
  const int nx = int(g_ter.grid[3]), ny = int(g_ter.grid[4]), nbox = int(g_ter.grid[5]);
  for (int t = lane; t < NTG; t += 32) {
    int pair = NPAIR + t, g = PG2(pair);
    const float* p = s.gx[g];
    float rb = c_grbound[g];
    int c0 = int(floorf((p[0] - rb - x0) * ic)), c1 = int(floorf((p[0] + rb - x0) * ic));
    int r0 = int(floorf((p[1] - rb - y0) * ic)), r1 = int(floorf((p[1] + rb - y0) * ic));
    if (c1 < 0 || r1 < 0 || c0 >= nx || r0 >= ny) continue;
    c0 = max(c0, 0); r0 = max(r0, 0); c1 = min(c1, nx - 1); r1 = min(r1, ny - 1);
    for (int r = r0; r <= r1; r++)
      for (int c = c0; c <= c1; c++)
        for (int k = g_ter.cstart[r * nx + c]; k < g_ter.cstart[r * nx + c + 1]; k++) {
          int e = g_ter.citems[k];
          if (c != max(c0, g_ter.ecell[2 * e]) || r != max(r0, g_ter.ecell[2 * e + 1])) continue;  // once per element
          if (e < nbox) terrain_box(s, pair, g, e);
          else terrain_hfield(s, pair, g, e - nbox, nbox);
        }
  }
}
"""


def _hf_ccd_text():
    """(NablaMimic 0012) ccd.DEVICE's helpers, support, GJK, polytopes, EPA and witness under the prefix hfc_ (HFC_
    macros; CV_EPA_C shared), with the heightfield prism as CGeom type 7 (MuJoCo C's mjc_prism_support over pv[6],
    bottom 0..2, top 3..5), and hfc_deep: mjc_ccd's deep path for the prism and a sphere or capsule."""
    import re as _re
    from nablaengine import ccd
    src = ccd.DEVICE
    body = src[:src.index("// ------------------------------------------------------------------------------------- multicontact")]
    body = body.replace("  return sp;  // (no meshes in this module)\n}", """  if (g.type == 5) {  // (NablaMimic 0016) cylinder (radius size.x, half length size.y): MuJoCo C's mjc_cylinderSupport
    const f3 ld = rtmul(g.R, dir);
    const float n2 = ld.x * ld.x + ld.y * ld.y;
    const float scl = n2 >= 1e-30f ? g.size.x / sqrtf(n2) : 0.f;
    sp.point = rmul(g.R, mk3(scl * ld.x, scl * ld.y, ld.z >= 0.f ? g.size.y : -g.size.y)) + g.pos;
    sp.vidx = ld.z >= 0.f ? 0 : 1;
    return sp;
  }
  if (g.type == 8) {  // (NablaMimic 0016) ellipsoid (semi-axes size): MuJoCo C's mjc_ellipsoidSupport
    const f3 ld = rtmul(g.R, dir);
    f3 ls = mk3(ld.x * g.size.x, ld.y * g.size.y, ld.z * g.size.z);
    const float norm2 = ls.x * ls.x + ls.y * ls.y + ls.z * ls.z;
    if (norm2 < 1e-30f) { sp.point = rmul(g.R, mk3(g.size.x, 0.f, 0.f)) + g.pos; return sp; }
    const float ni = 1.f / sqrtf(norm2);
    ls = mk3(ls.x * ni * g.size.x, ls.y * ni * g.size.y, ls.z * ni * g.size.z);
    sp.point = rmul(g.R, ls) + g.pos;
    return sp;
  }
  if (g.type == 7) {  // (NablaMimic 0012) heightfield prism: MuJoCo C's mjc_prism_support
    const int i0 = dir.z < 0.f ? 0 : 3;
    int ib = i0;
    float best = dt3(g.pv[i0], dir);
    for (int i = 1; i < 3; i++) { const float x = dt3(g.pv[i0 + i], dir); if (x > best) { ib = i0 + i; best = x; } }
    sp.point = g.pv[ib];
    sp.vidx = -1;  // (MuJoCo C: mjc_prism_support leaves vertindex at -1; EPA's repeat test then sees the other shape's index only)
    return sp;
  }
  return sp;
}""", 1)
    body = body.replace("  int index;  // the support's cached vertex (MuJoCo Warp's geom.index)\n};",
                        "  int index;  // the support's cached vertex (MuJoCo Warp's geom.index)\n"
                        "  const f3* pv;  // (NablaMimic 0012) type 7: the prism's 6 vertices\n};", 1)
    body = body.replace("CV_GJK_HERE", "1")
    body = body.replace("GJK_ITERATIONS", "HFC_ITERATIONS").replace("EPA_ITERATIONS", "HFC_ITERATIONS")
    names = set(_re.findall(r"__device__[^;{(]*?\b(\w+)\s*\(", body)) | set(_re.findall(r"\bstruct\s+(\w+)", body))
    names -= {"operator"}
    macros = set(_re.findall(r"#define\s+(\w+)", body)) - {"CV_EPA_C", "HFC_ITERATIONS"}
    for n in sorted(names, key=len, reverse=True):
        body = _re.sub(r"\b%s\b" % n, "hfc_" + n, body)
    for n in sorted(macros, key=len, reverse=True):
        body = _re.sub(r"\b%s\b" % n, "HFC_" + n, body)
    # MuJoCo C's double build has thresholds of its own (gjk.c, the #else of mjUSESINGLE): as the forest engine's
    # CCD_DOUBLE_THRESHOLDS, here under DK_FP64_UNIT (with the float32 ones EPA stops on a face off the hull)
    for name, d64 in (("HFC_CV_MIN_EPATOL", "1e-15"), ("HFC_CV_MIN_DIST2", "1e-30"), ("HFC_CV_MIN_DIST3", "1e-30"),
                      ("HFC_CV_MIN_DIST4", "1e-30")):
        mt = _re.search(r"#define %s ([^\s]+)" % name, body)
        body = body.replace(mt.group(0), f"#if DK_FP64_UNIT\n#define {name} {d64}\n#else\n{mt.group(0)}\n#endif", 1)
    nvis = body.count("pt.face_norm2[i] > 1e-10f)")
    if nvis != 1:
        raise RuntimeError(f"hfc: the horizon's visibility test found {nvis} times")
    body = body.replace("pt.face_norm2[i] > 1e-10f)", "pt.face_norm2[i] > HFC_VIS_TOL)")
    body = ("#if DK_FP64_UNIT\n#define HFC_VIS_TOL 1e-15\n#else\n#define HFC_VIS_TOL 1e-10f\n#endif\n") + body
    deep = r"""
// (NablaMimic 0012) MuJoCo C's deep path (mjc_ccd: GJK from the centres on the full shapes, then EPA, one contact) for
// the prism P (0..2 top, 3..5 bottom, hf_prism's order; C's order from the cell's triangle: tri0 C = top v2 v0 v1,
// tri1 C = top v0 v2 v1) and the core a + t d (t in [0, 1]; d = 0 a sphere) of radius r, hfield frame: false where C
// finds no contact; else the contact's dist (< 0), normal n (prism to geom) and core parameter t of its position
__device__ __noinline__ bool hfc_deep(const float (*P)[3], const float* a, const float* d, float r, float* dist,
                                      float* n, float* t) {
  const bool tri0 = P[2][0] == P[0][0];  // (hf_tri: triangle 0's v2 is k2, above k0)
  const int ord[3] = {tri0 ? 2 : 0, tri0 ? 0 : 2, 1};
  hfc_f3 pv[6];
  for (int i = 0; i < 3; i++) {
    pv[3 + i] = hfc_mk3(P[ord[i]][0], P[ord[i]][1], P[ord[i]][2]);
    pv[i] = hfc_mk3(P[ord[i]][0], P[ord[i]][1], P[3][2]);
  }
  hfc_CGeom g1, g2;
  g1.pos = hfc_mk3(0.f, 0.f, 0.f);
  for (int k = 0; k < 9; k++) g1.R[k] = (k % 4 == 0) ? 1.f : 0.f;
  g1.size = hfc_mk3(0.f, 0.f, 0.f); g1.type = 7; g1.index = -1; g1.pv = pv;
  const float dl = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  g2.pos = hfc_mk3(a[0] + 0.5f * d[0], a[1] + 0.5f * d[1], a[2] + 0.5f * d[2]);
  g2.index = -1; g2.pv = 0;
  if (dl > 0.f) {  // capsule: R's third column the axis (only it enters the support)
    const hfc_f3 z = hfc_mk3(d[0] / dl, d[1] / dl, d[2] / dl);
    const hfc_f3 h = fabsf(z.x) < 0.9f ? hfc_mk3(1.f, 0.f, 0.f) : hfc_mk3(0.f, 1.f, 0.f);
    const hfc_f3 x = hfc_nz3(hfc_cr3(h, z)), y = hfc_cr3(z, x);
    g2.R[0] = x.x; g2.R[1] = y.x; g2.R[2] = z.x; g2.R[3] = x.y; g2.R[4] = y.y; g2.R[5] = z.y;
    g2.R[6] = x.z; g2.R[7] = y.z; g2.R[8] = z.z;
    g2.size = hfc_mk3(r, 0.5f * dl, 0.f); g2.type = 2;
  } else {
    for (int k = 0; k < 9; k++) g2.R[k] = (k % 4 == 0) ? 1.f : 0.f;
    g2.size = hfc_mk3(r, 0.f, 0.f); g2.type = 1;
  }
  hfc_f3 c1 = hfc_mk3(0.f, 0.f, 0.f);
  for (int i = 0; i < 6; i++) c1 = c1 + pv[i];
  c1 = c1 * (1.f / 6.f);  // (mjc_center: the sum scaled by 1/6)
  const float tol = HFC_CCD_TOLERANCE;
  hfc_GJKResult res;
  hfc_cv_gjk(tol, HFC_ITERATIONS, g1, g2, c1, g2.pos, 0.f, false, res);
  if (res.dist > tol || res.dim < 2 || res.separated) return false;
  hfc_Polytope pt;
  pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0;
  if (res.dim == 2) { hfc_polytope2(pt, res, g1, g2); if (pt.status == -1) res.dim = 3; }
  else if (res.dim == 4) { hfc_polytope4(pt, res); if (pt.status == -1) res.dim = 3; }
  if (res.dim == 3) { pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0; hfc_polytope3(pt, res, g1, g2); }
  if (pt.status) return false;
#if CV_EPA_C
  const int f = hfc_cv_epa_c(tol, HFC_ITERATIONS, pt, g1, g2, false);
#else
  const int f = hfc_cv_epa(tol, HFC_ITERATIONS, pt, g1, g2, false);
#endif
  if (f < 0) return false;
  hfc_f3 x1, x2;
  const float dd = hfc_epa_witness(pt, f, &x1, &x2);
  if (!(dd < 0.f)) return false;
  const hfc_f3 nv = hfc_nz3(x1 - x2), pos = 0.5f * (x1 + x2);
  *dist = dd; n[0] = nv.x; n[1] = nv.y; n[2] = nv.z;
  // the core point whose contact (hf_con_of: x - (r + dist / 2) n) is C's position, projected on the core
  const float s = r + 0.5f * dd;
  const float w[3] = {pos.x + s * nv.x - a[0], pos.y + s * nv.y - a[1], pos.z + s * nv.z - a[2]};
  const float d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  *t = d2 > 0.f ? fminf(fmaxf((w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / d2, 0.f), 1.f) : 0.f;
  return true;
}
"""
    defaults = ("#ifndef HFC_ITERATIONS\n#define HFC_ITERATIONS 50\n#endif\n"
                "#ifndef HFC_CCD_TOLERANCE\n#define HFC_CCD_TOLERANCE 1e-6f\n#endif\n")
    return "#ifndef HFC_DEFINED\n#define HFC_DEFINED\n" + defaults + body + deep + "#endif\n"


_HFC_ANCHOR = "// the candidates of the core a + t d (t in [0, 1]; d = 0: a sphere) with radius r against the prism of top vertices"
TERRAIN_DEVICE = TERRAIN_DEVICE.replace(_HFC_ANCHOR, _hf_ccd_text() + _HFC_ANCHOR, 1)


# (NablaMimic 0014) the copied CCD's mesh support (forest engine, HAS_MESH): forest_engine.convex's, on its tables
_HFC_MESH = r"""#if defined(HAS_MESH) && HAS_MESH
  if (g.type == 4) {  // (NablaMimic 0014) mesh: forest_engine.convex's support (MuJoCo C's hill climb, CV_EXHAUSTIVE 0)
    const int vn = c_mvnum[g.mesh], ga = c_mgadr[g.mesh];
    float max_dist = HFC_CV_FLOAT_MIN;
    hfc_f3 pt = hfc_mk3(0.f, 0.f, 0.f);
    if (HFC_EXHAUSTIVE || ga == -1 || vn < 10) {
      if (g.index > -1) { sp.cached = g.index; pt = hfc_mvert(g.mesh, g.index); max_dist = hfc_dt3(pt, ld); }
      for (int i = 0; i < vn; i++) {
        const hfc_f3 v = hfc_mvert(g.mesh, i);
        const float d = hfc_dt3(v, ld);
        if (d > max_dist) { max_dist = d; pt = v; sp.cached = i; }
      }
      sp.vidx = sp.cached;
    } else {
      const int* gr = c_mgraph + ga;
      const int numvert = gr[0], vert_edgeadr = 2, vert_globalid = 2 + numvert, edge_localid = 2 + 2 * numvert;
      const int cx = (ld.x > 0.4f) - (ld.x < -0.4f) + 1, cy = (ld.y > 0.4f) - (ld.y < -0.4f) + 1,
                cz = (ld.z > 0.4f) - (ld.z < -0.4f) + 1;
      const int seed = c_mextrema[27 * g.mesh + cx * 9 + cy * 3 + cz];
      int prev = -1, imax = seed;
      if (g.index > -1 && !(hfc_dt3(ld, hfc_mvert(g.mesh, gr[vert_globalid + seed]))
                            > hfc_dt3(ld, hfc_mvert(g.mesh, gr[vert_globalid + g.index])))) imax = g.index;
      max_dist = hfc_dt3(ld, hfc_mvert(g.mesh, gr[vert_globalid + imax]));
      while (imax != prev) {
        prev = imax;
        int i = gr[vert_edgeadr + imax];
        int subidx = gr[edge_localid + i];
        while (subidx >= 0) {
          const int idx = gr[vert_globalid + subidx];
          const float d = hfc_dt3(ld, hfc_mvert(g.mesh, idx));
          if (d > max_dist) { imax = subidx; max_dist = d; }
          i++;
          subidx = gr[edge_localid + i];
        }
      }
      sp.cached = imax;
      sp.vidx = gr[vert_globalid + imax];
      pt = hfc_mvert(g.mesh, sp.vidx);
    }
    sp.point = hfc_rmul(g.R, pt) + g.pos;
    return sp;
  }
#endif
"""
_HFC_MESH_HEAD = r"""#if defined(HAS_MESH) && HAS_MESH
#ifdef CV_EXHAUSTIVE
#define HFC_EXHAUSTIVE CV_EXHAUSTIVE
#else
#define HFC_EXHAUSTIVE 1
#endif
"""
TERRAIN_DEVICE = TERRAIN_DEVICE.replace("  if (g.type == 7) {  // (NablaMimic 0012) heightfield prism", _HFC_MESH
                                        + "  if (g.type == 7) {  // (NablaMimic 0012) heightfield prism", 1)
TERRAIN_DEVICE = TERRAIN_DEVICE.replace("  const hfc_f3* pv;  // (NablaMimic 0012) type 7: the prism's 6 vertices\n};",
                                        "  const hfc_f3* pv;  // (NablaMimic 0012) type 7: the prism's 6 vertices\n"
                                        "  int mesh;  // (NablaMimic 0014) type 4: the mesh tables' mesh (c_gmesh)\n};\n"
                                        + _HFC_MESH_HEAD
                                        + "__device__ __forceinline__ hfc_f3 hfc_mvert(int mesh, int i) {\n"
                                        "  const float* v = c_mvert + 3 * (c_mvadr[mesh] + i);\n"
                                        "  return hfc_mk3(__ldg(v), __ldg(v + 1), __ldg(v + 2));\n}\n#endif\n", 1)
assert "hfc_mvert(int mesh" in TERRAIN_DEVICE and "NablaMimic 0014) mesh" in TERRAIN_DEVICE

TERRAIN_HOOKS = (
    ("""template <class S>
__device__ DK_INL_COLLIDE void collide_pair(S& s, int pair) {""",
     None),
    ("""  unsigned char con_slot[MAXCON];  // which contact of its pair (tape): plane-capsule end, parallel capsule-capsule candidate
""",
     """  unsigned char con_slot[MAXCON];  // which contact of its pair (tape): plane-capsule end, parallel capsule-capsule candidate
  unsigned short con_elem[MAXCON];  // terrain builds: the contact's terrain element (add_contact's slot >> 8)
"""),
    ("""  float con_mu[MAXCON];
  unsigned char con_slot[MAXCON];
  float *con_dist""",
     """  float con_mu[MAXCON];
  unsigned char con_slot[MAXCON];
  unsigned short con_elem[MAXCON];
  float *con_dist"""),
    ("""  s.con_slot[c] = (unsigned char)slot;
""",
     """  s.con_slot[c] = (unsigned char)slot;
  s.con_elem[c] = (unsigned short)(slot >> 8);
"""),
    ("""      unsigned e0 = 2 * i < ncon ? (unsigned)s.con_pair[2 * i] | (unsigned)s.con_slot[2 * i] << 9 : TAPE_CON_NONE;
      unsigned e1 = 2 * i + 1 < ncon ? (unsigned)s.con_pair[2 * i + 1] | (unsigned)s.con_slot[2 * i + 1] << 9
                                     : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e0 | e1 << 16));""",
     """      unsigned e0 = 2 * i < ncon ? (unsigned)s.con_pair[2 * i] | (unsigned)s.con_slot[2 * i] << 10 : TAPE_CON_NONE;
      unsigned e1 = 2 * i + 1 < ncon ? (unsigned)s.con_pair[2 * i + 1] | (unsigned)s.con_slot[2 * i + 1] << 10
                                     : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e0 | e1 << 16));
      unsigned x0 = 2 * i < ncon ? (unsigned)s.con_elem[2 * i] : 0u;
      unsigned x1 = 2 * i + 1 < ncon ? (unsigned)s.con_elem[2 * i + 1] : 0u;
      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));"""),
    ("""        if (PPLANE(pr)) {
#if FLOOR_G >= 0""",
     """        if (PPLANE(pr)) {
#if !TERRAIN_FLOOR
          keep = false;
#else
#if FLOOR_G >= 0"""),
    ("""          keep = dot3(dif, n) <= RFMA(c_grbound[g2], 1.f + 1e-5f, 1e-6f);
        } else {""",
     """          keep = dot3(dif, n) <= RFMA(c_grbound[g2], 1.f + 1e-5f, 1e-6f);
#endif
        } else {"""),
    ("""    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);
""",
     """    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);
    collide_terrain(s, lane);
"""),
    ("""  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
  {  // contact Jacobians:""",
     """  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
  terrain_sort_contacts(s, ncon, lane);
  {  // contact Jacobians:"""),
)


TERRAIN_NATIVE_HOOKS = (
    ("""  unsigned short con_elem[MAXCON];  // terrain builds: the contact's terrain element (add_contact's slot >> 8)
""",
     """  unsigned short con_elem[MAXCON];  // terrain builds: the contact's terrain element (add_contact's slot >> 8)
  unsigned con_aux[MAXCON];  // native heightfield contacts: the candidate id (HfCand.pid), else 0
"""),
    ("""  unsigned short con_elem[MAXCON];
  float *con_dist""",
     """  unsigned short con_elem[MAXCON];
  unsigned con_aux[MAXCON];
  float *con_dist"""),
    ("""  s.con_elem[c] = (unsigned short)(slot >> 8);
  s.con_dim[c] = PDIM(pair);
  s.con_dist[c] = dist;
  for (int k = 0; k < 3; k++) s.con_pos[c][k] = pos[k];
  for (int k = 0; k < 9; k++) s.con_frame[c][k] = frame[k];
  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);
  return true;""",
     """  s.con_elem[c] = (unsigned short)(slot >> 8);
  s.con_aux[c] = 0u;
  s.con_dim[c] = PDIM(pair);
  s.con_dist[c] = dist;
  for (int k = 0; k < 3; k++) s.con_pos[c][k] = pos[k];
  for (int k = 0; k < 9; k++) s.con_frame[c][k] = frame[k];
  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);
  return true;"""),
    ("""      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));""",
     """      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));
      __stcs(rec + OFF_TAUX + 2 * i, __uint_as_float(2 * i < ncon ? s.con_aux[2 * i] : 0u));
      if (2 * i + 1 < MAXCON) __stcs(rec + OFF_TAUX + 2 * i + 1, __uint_as_float(2 * i + 1 < ncon ? s.con_aux[2 * i + 1] : 0u));"""),
)
