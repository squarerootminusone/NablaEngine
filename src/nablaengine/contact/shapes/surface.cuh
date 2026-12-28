// @section device
// Smooth surfaces (nablaengine.contact.shapes.surface): the signed distance to a link's skin on a grid that holds the skin and a few
// mm around it, read as a quadratic B-spline, so that distance and normal are continuous. A contact is a point of the other shape
// where that distance is smallest: a point y of a box, or a point c(u) - r e of a capsule's surface (c(u) on its axis, e a direction),
// so also a thick ball needs the grid only next to the skin. It is found from starts, points spread over the skin (seeds) and the
// box's corners and edges, by Newton steps. A contact's slot is the start it was reached from: the adjoint repeats the walk, not the
// search. Every step rounds to nearest, so both passes take the same path.
// Against another surface (TWO) that point lies on the other one's skin, brought back onto it after every step. In a pair of two the
// first geom gives the distance and the second one the points: a thin blade or an edge belongs second, its own distance is shallow.
// A box fixed to the world (a table, a floor) gives the distance too, exactly: a thin tool lying on it is pushed straight up.
#define SURF_MAXC 4       // contacts of a pair, at most
#define SURF_DIRS 32      // the map of the skin's reach by direction has SURF_DIRS^2 cells
#ifndef SURF_WALK
#define SURF_WALK (sizeof(float) > 4 ? 100 : 24)  // Newton steps, at most
#endif
#define SURF_LANES 4      // lanes that search a pair together, each with one walk (surf_lanes)
#define SURF_FEAT 20      // the starts at a box's 8 corners and 12 edges; then the seeds
#define SURF_SAME 3e-3f   // two contacts closer than this are one (m)
#define SURF_APART 8e-3f  // starts are this far apart (m), or a seed gap where that is less
#define SURF_BEND 5.f     // 1/m: least curvature a Newton step assumes
#define SURF_STILL 5e-6f  // along a direction flatter than SURF_BEND a point moves only if that gains this depth (m)
// a search first takes short steps, as on skin bent at least this much: longer ones over bumpy skin end at another point after a
// nudge of 1e-7 m. From its first step under SURF_CLOSE on they are Newton's own
#define SURF_CALM 80.f    // 1/m
#define SURF_STEP 2e-3f   // m, the longest
#define SURF_CLOSE 2e-4f  // m
// where a search ends: a step that wins less than SURF_WIN / 2 (m) or moves less than SURF_MOVE (m), a point this near its skin; in
// double precision it goes on to the end, so that its derivative is that of the smallest distance
#define SURF_WIN (sizeof(float) > 4 ? 1e-15f : 4e-9f)
#define SURF_MOVE (sizeof(float) > 4 ? 1e-10f : 1e-6f)
#define SURF_SKIN (sizeof(float) > 4 ? 1e-9f : 2e-5f)
#define SURF_RASTER 1e-3f // a point on flat skin is held on lines this far apart (m, surf_hold1)
#define SURF_REST (sizeof(float) > 4 ? 1e-10f : 3e-5f)  // a held point is done after a step shorter than this (m); the next one would be about its square
#define SURF_WIDE 2e-4f   // two surfaces: starts this close to touching may be taken for their distance from the others (m),
#ifndef SURF_NEAR
#define SURF_NEAR 1e-3f   // those this close for half of it: the skin next to a start can be lower, as at a claw's tip
#endif
typedef int surf_c;
struct SurfLink { int at, nx, ny, nz; float lx, ly, lz, h, ih, unit; int seed, nseed; float gap; int group, reach; float flip; };
@TABLES@
#define SM(a, b) __fmul_rn(a, b)
#define SA(a, b) __fadd_rn(a, b)
#define SF(a, b, c) __fmaf_rn(a, b, c)
__device__ __forceinline__ float surf_v(float a) { return a; }
template <class T> __device__ __forceinline__ float surf_v(T a) { return a.v; }
__device__ __forceinline__ float surf_dot(const float* a, const float* b) { return SF(a[0], b[0], SF(a[1], b[1], SM(a[2], b[2]))); }
// H (xx, yy, zz, xy, xz, yz) times x
__device__ __forceinline__ void surf_mul(const float* H, const float* x, float* o) {
  o[0] = SF(H[0], x[0], SF(H[3], x[1], SM(H[4], x[2])));
  o[1] = SF(H[3], x[0], SF(H[1], x[1], SM(H[5], x[2])));
  o[2] = SF(H[4], x[0], SF(H[5], x[1], SM(H[2], x[2])));
}

// whether a plane keeps a pair apart: the one through the other shape's point nearest to the geom's centre, across the way to it. The
// skin reaches c_surfr that way (surface.py's _reach: per cell of an octahedral map of directions, in 0.01 mm). x: that point, or a
// capsule's nearest axis point, r its radius
__device__ __forceinline__ float surf_reach(surf_c c, const float* x) {  // the largest product of a point of the skin with x
  const float n = SA(SA(fabsf(x[0]), fabsf(x[1])), fabsf(x[2])), i = __fdiv_rn(1.f, fmaxf(n, 1e-9f));
  float a = SM(x[0], i), b = SM(x[1], i);
  if (x[2] < 0.f) {
    const float t = a;
    a = copysignf(SA(1.f, -fabsf(b)), a);
    b = copysignf(SA(1.f, -fabsf(t)), b);
  }
  const int u = min((int)SM(SA(a, 1.f), 0.5f * SURF_DIRS), SURF_DIRS - 1), v = min((int)SM(SA(b, 1.f), 0.5f * SURF_DIRS), SURF_DIRS - 1);
  return SM(SM(c_surfr[c_surf[c].reach + u * SURF_DIRS + v], 1e-5f), n);
}
__device__ __forceinline__ bool surf_beyond(surf_c c, const float* x, float r) {
  const float l = surf_dot(x, x);
  return SF(-r, __fsqrt_rn(l), l) > surf_reach(c, x);
}
// the 27 grid values around cell i: q[a][b] = the row's first two (16 bits each), then its third. The grid lies in blocks of 2 x 2 x 2
// cells, and a block is one load: 8 loads instead of 27
__device__ __forceinline__ void surf_cells(const SurfLink& G, const int* i, int (*q)[3][2]) {
  const int bz = (G.nz + 1) >> 1, by = ((G.ny + 1) >> 1) * bz, u = i[0] - 1, v = i[1] - 1, w = i[2] - 1;
  const uint4* p = reinterpret_cast<const uint4*>(c_surfw) + G.at + (u >> 1) * by + (v >> 1) * bz + (w >> 1);
  int r[4][4][2];  // the 4 x 4 rows (x, y) of the blocks, z in two halves
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const uint4 c = p[(k >> 2) * by + (k >> 1 & 1) * bz + (k & 1)];
    const int a = 2 * (k >> 2), b = 2 * (k >> 1 & 1), h = k & 1;
    r[a][b][h] = (int)c.x; r[a][b + 1][h] = (int)c.y; r[a + 1][b][h] = (int)c.z; r[a + 1][b + 1][h] = (int)c.w;
  }
  const bool ox = u & 1, oy = v & 1;
  const int oz = (w & 1) << 4;
#pragma unroll
  for (int a = 0; a < 3; a++) {
    int t[4][2];
#pragma unroll
    for (int b = 0; b < 8; b++) t[b >> 1][b & 1] = ox ? r[a + 1][b >> 1][b & 1] : r[a][b >> 1][b & 1];
#pragma unroll
    for (int b = 0; b < 3; b++) {
      const unsigned l = oy ? t[b + 1][0] : t[b][0], h = oy ? t[b + 1][1] : t[b][1];
      q[a][b][0] = (int)__funnelshift_r(l, h, oz);
      q[a][b][1] = (int)(h >> oz);
    }
  }
}

// (no array below is indexed by a number known only at run time, and no address leaves a function that is not inlined: such
// arrays would live in memory)
__device__ __forceinline__ float surf_pick(const float* a, int i) { return i == 0 ? a[0] : i == 1 ? a[1] : a[2]; }
// distance at x (m, the geom's frame on the left hand), its slope g and second derivatives H
__device__ __forceinline__ float surf_at(const SurfLink& G, const float* x, float* g, float* H) {
  const float lo[3] = {G.lx, G.ly, G.lz}, ih = G.ih;
  const int n[3] = {G.nx, G.ny, G.nz};
  int i[3];
  float w[3][3], d[3][3], out = 0.f, e[3];
  for (int k = 0; k < 3; k++) {
    const float f = SM(SA(x[k], -lo[k]), ih), fc = fminf(fmaxf(f, 0.5f), n[k] - 1.501f);  // (outside: the edge's value and the way to it)
    e[k] = SM(SA(f, -fc), G.h);
    out = SF(e[k], e[k], out);
    i[k] = (int)SA(fc, 0.5f);
    const float t = SA(fc, -(float)i[k]), a = SA(0.5f, -t), b = SA(0.5f, t);
    w[k][0] = SM(0.5f, SM(a, a)); w[k][1] = SF(-t, t, 0.75f); w[k][2] = SM(0.5f, SM(b, b));
    d[k][0] = -a; d[k][1] = SM(-2.f, t); d[k][2] = b;
  }
  int c[3][3][2];
  surf_cells(G, i, c);
  float v = 0.f, s[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const float dd[3] = {1.f, -2.f, 1.f};
#pragma unroll
  for (int a = 0; a < 3; a++) {
    float y0 = 0.f, y1 = 0.f, y2 = 0.f, z0 = 0.f, z1 = 0.f, u0 = 0.f;  // over y and z: value; d/dy; d2/dy2; d/dz; d2/dydz; d2/dz2
#pragma unroll
    for (int b = 0; b < 3; b++) {
      const float q0 = (short)c[a][b][0], q1 = c[a][b][0] >> 16, q2 = (short)c[a][b][1];
      const float r0 = SF(q0, w[2][0], SF(q1, w[2][1], SM(q2, w[2][2]))), r1 = SF(q0, d[2][0], SF(q1, d[2][1], SM(q2, d[2][2]))),
                  r2 = SF(-2.f, q1, SA(q0, q2));
      y0 = SF(r0, w[1][b], y0); y1 = SF(r0, d[1][b], y1); y2 = SF(r0, dd[b], y2);
      z0 = SF(r1, w[1][b], z0); z1 = SF(r1, d[1][b], z1); u0 = SF(r2, w[1][b], u0);
    }
    v = SF(y0, w[0][a], v);
    s[0] = SF(y0, d[0][a], s[0]); s[1] = SF(y1, w[0][a], s[1]); s[2] = SF(z0, w[0][a], s[2]);
    s[3] = SF(y0, dd[a], s[3]); s[4] = SF(y2, w[0][a], s[4]); s[5] = SF(u0, w[0][a], s[5]);
    s[6] = SF(y1, d[0][a], s[6]); s[7] = SF(z0, d[0][a], s[7]); s[8] = SF(z1, w[0][a], s[8]);
  }
  const float u1 = SM(G.unit, ih), u2 = SM(u1, ih);
  for (int k = 0; k < 3; k++) g[k] = SM(s[k], u1);
  for (int k = 0; k < 6; k++) H[k] = SM(s[3 + k], u2);
  v = SM(v, G.unit);
  if (out > 0.f) {
    out = __fsqrt_rn(out);
    for (int k = 0; k < 3; k++) g[k] = __fdiv_rn(e[k], out);
    v = SA(v, out);
  }
  return v;
}

// the distance alone, at a point inside the grid
__device__ __forceinline__ float surf_val(const SurfLink& G, const float* x) {
  const float lo[3] = {G.lx, G.ly, G.lz};
  const int n[3] = {G.nx, G.ny, G.nz};
  int i[3];
  float w[3][3], v = 0.f;
  for (int k = 0; k < 3; k++) {
    const float f = fminf(fmaxf(SM(SA(x[k], -lo[k]), G.ih), 0.5f), n[k] - 1.501f);
    i[k] = (int)SA(f, 0.5f);
    const float t = SA(f, -(float)i[k]), a = SA(0.5f, -t), b = SA(0.5f, t);
    w[k][0] = SM(0.5f, SM(a, a)); w[k][1] = SF(-t, t, 0.75f); w[k][2] = SM(0.5f, SM(b, b));
  }
  int c[3][3][2];
  surf_cells(G, i, c);
#pragma unroll
  for (int a = 0; a < 3; a++) {
    float y = 0.f;
#pragma unroll
    for (int b = 0; b < 3; b++) {
      const float q0 = (short)c[a][b][0], q1 = c[a][b][0] >> 16, q2 = (short)c[a][b][1];
      y = SF(SF(q0, w[2][0], SF(q1, w[2][1], SM(q2, w[2][2]))), w[1][b], y);
    }
    v = SF(y, w[0][a], v);
  }
  return SM(v, G.unit);
}

// a fixed box as the link of a pair: a row with h 0 and its half sizes at lx; the distance to it at x, its slope and second derivatives
// (H, if any). Its edges are round (SURF_EDGE): below a sharp one the nearest side changes at once, and with it the direction
#define SURF_EDGE 3e-3f  // m
__device__ __forceinline__ float surf_box(const SurfLink& G, const float* x, float* g, float* H = nullptr) {
  const float r = fminf(SURF_EDGE, SM(0.5f, fminf(G.lx, fminf(G.ly, G.lz))));
  const float q[3] = {SA(SA(fabsf(x[0]), -G.lx), r), SA(SA(fabsf(x[1]), -G.ly), r), SA(SA(fabsf(x[2]), -G.lz), r)}, w = fmaxf(q[0], fmaxf(q[1], q[2]));
  float d = w, i = 0.f;
  if (w <= 0.f) {  // deep inside: the nearest side
    const int a = q[2] == w ? 2 : q[1] == w ? 1 : 0;
    for (int k = 0; k < 3; k++) g[k] = k == a ? copysignf(1.f, x[k]) : 0.f;
  } else {
    for (int k = 0; k < 3; k++) g[k] = fmaxf(q[k], 0.f);
    d = __fsqrt_rn(surf_dot(g, g));
    i = __fdiv_rn(1.f, d);
    for (int k = 0; k < 3; k++) g[k] = copysignf(SM(g[k], i), x[k]);
  }
  if (H) {
    for (int k = 0; k < 3; k++) H[k] = q[k] > 0.f ? SM(i, SA(1.f, -SM(g[k], g[k]))) : 0.f;
    H[3] = -SM(i, SM(g[0], g[1])); H[4] = -SM(i, SM(g[0], g[2])); H[5] = -SM(i, SM(g[1], g[2]));
  }
  return SA(d, -r);
}
__device__ __forceinline__ float surf_link_at(const SurfLink& G, const float* x, float* g, float* H) {
#if SURF_FLATS
  if (G.h == 0.f) return surf_box(G, x, g, H);
#endif
  return surf_at(G, x, g, H);
}
// the other shape in the link: centre P, axes in the columns of M (row 1 turned round on the mirrored hand); a box with half sizes b
// (r 0), or a capsule: its axis is column 2, its half length b[2], its radius r. A point of it: y (box), or y[2] = u and y[3..5] = e
struct SurfPose { float P[3], M[9], b[3], r; };
__device__ __forceinline__ void surf_point(const SurfPose& o, const float* y, float* x) {
  if (o.r > 0.f) {
    for (int i = 0; i < 3; i++) x[i] = SF(-o.r, y[3 + i], SF(o.M[3 * i + 2], y[2], o.P[i]));
    return;
  }
  for (int i = 0; i < 3; i++) x[i] = SF(o.M[3 * i], y[0], SF(o.M[3 * i + 1], y[1], SF(o.M[3 * i + 2], y[2], o.P[i])));
}
__device__ __forceinline__ void surf_into(const SurfPose& o, const float* x, float* y) {
  const float e[3] = {SA(x[0], -o.P[0]), SA(x[1], -o.P[1]), SA(x[2], -o.P[2])};
  for (int k = 0; k < 3; k++) y[k] = SF(o.M[k], e[0], SF(o.M[3 + k], e[1], SM(o.M[6 + k], e[2])));
}
// the shape's point y nearest to the point q of the link, and their distance
__device__ __forceinline__ float surf_near(const SurfPose& o, const float* q, float* y) {
  if (o.r > 0.f) {
    const float e[3] = {SA(o.P[0], -q[0]), SA(o.P[1], -q[1]), SA(o.P[2], -q[2])}, a[3] = {o.M[2], o.M[5], o.M[8]};
    const float u = fminf(fmaxf(-surf_dot(e, a), -o.b[2]), o.b[2]);
    for (int k = 0; k < 3; k++) y[3 + k] = SF(a[k], u, e[k]);
    const float l = __fsqrt_rn(surf_dot(y + 3, y + 3)), i = __fdiv_rn(1.f, fmaxf(l, 1e-9f));
    for (int k = 0; k < 3; k++) y[3 + k] = SM(y[3 + k], i);
    y[0] = y[1] = 0.f; y[2] = u;
    return SA(l, -o.r);
  }
  surf_into(o, q, y);
  float m = -1e9f, l = 0.f;
  int j = 0;
  for (int k = 0; k < 3; k++) {
    const float a = SA(fabsf(y[k]), -o.b[k]);
    if (a > m) { m = a; j = k; }
    if (a > 0.f) l = SF(a, a, l);
  }
  if (m <= 0.f) {
    for (int k = 0; k < 3; k++) if (k == j) y[k] = y[k] < 0.f ? -o.b[k] : o.b[k];
    return m;
  }
  for (int k = 0; k < 3; k++) y[k] = fminf(fmaxf(y[k], -o.b[k]), o.b[k]);
  return __fsqrt_rn(l);
}
// start s: its point y, and for a seed the distance from it to the shape
__device__ __forceinline__ float surf_start(const SurfLink& L, const SurfPose& o, int s, float* y) {
  if (s >= SURF_FEAT) return surf_near(o, c_surfs + 3 * (L.seed + s - SURF_FEAT), y);
  if (s < 8) {
    for (int k = 0; k < 3; k++) y[k] = s >> k & 1 ? o.b[k] : -o.b[k];
  } else {  // an edge along axis a: its point nearest to the link's middle
    float z[3];
    const float mid[3] = {SF(0.5f * (L.nx - 1), L.h, L.lx), SF(0.5f * (L.ny - 1), L.h, L.ly), SF(0.5f * (L.nz - 1), L.h, L.lz)};
    surf_into(o, mid, z);
    const int a = (s - 8) >> 2, u = a == 2 ? 0 : a + 1;
    for (int k = 0; k < 3; k++) y[k] = k == a ? fminf(fmaxf(z[k], -o.b[k]), o.b[k]) : s & (k == u ? 1 : 2) ? o.b[k] : -o.b[k];
  }
  return 0.f;
}
// the inverse (I0, I1; I2 off the diagonal) of the symmetric (A, C; C, B) with its smaller eigenvalue (returned) raised to `least`
__device__ __forceinline__ float surf_inv(float A, float B, float C, float least, float* I) {
  const float h = SM(0.5f, SA(A, -B)), lo = SA(SM(0.5f, SA(A, B)), -__fsqrt_rn(SF(h, h, SM(C, C)))), up = fmaxf(SA(least, -lo), 0.f);
  A = SA(A, up); B = SA(B, up);
  const float d = __fdiv_rn(1.f, SF(A, B, -SM(C, C)));
  I[0] = SM(B, d); I[1] = SM(A, d); I[2] = -SM(C, d);
  return lo;
}
// surf_inv for slopes f along the two directions, each main direction for itself: one with less curvature than `least` counts as
// `least`, or is left out (0) if the way along it gains less than `still`. Returns the smaller curvature
__device__ __forceinline__ float surf_inv2(float A, float B, float C, float least, float still, const float* f, float* I) {
  const float h = SM(0.5f, SA(A, -B)), c = SM(0.5f, SA(A, B)), r = __fsqrt_rn(SF(h, h, SM(C, C)));
  // half the turned part of the matrix over r: the main directions are at 1/2 +- it
  const float i = r > 1e-6f ? __fdiv_rn(0.5f, r) : 0.f, p = SM(h, i), q = SM(C, i);
  const float up = SF(SF(f[0], f[0], -SM(f[1], f[1])), p, SM(SM(2.f, q), SM(f[0], f[1]))), f2 = SM(0.5f, SF(f[0], f[0], SM(f[1], f[1])));
  float v[2];
  for (int k = 0; k < 2; k++) {  // the direction of more curvature (k 0), of less; w: the slope along it, squared
    const float l = k ? SA(c, -r) : SA(c, r), w = fmaxf(k ? SA(f2, -up) : SA(f2, up), 0.f);
    v[k] = l >= least ? __fdiv_rn(1.f, l) : w > SM(still, least) ? __fdiv_rn(1.f, least) : 0.f;
  }
  const float a = SM(0.5f, SA(v[0], v[1])), b = SA(v[0], -v[1]);
  I[0] = SF(b, p, a); I[1] = SF(-b, p, a); I[2] = SM(b, q);
  return SA(c, -r);
}
// what a move of the point costs: the directions it may take in the link (D, at most 3) and the inverse of the second derivatives
// (lo: the least one across a capsule's axis or along a box's free axes, before it is raised)
struct SurfStep { int n, k[3]; float D[3][3], I[3], b[2], s, lo, C[3]; };  // (C: the curvatures; a capsule: C[0], along its axis)
// a box at y: along its free axes (not where the box's side stops the way down, nor those y[3] holds: a bit each); a capsule: along its
// axis and around it. least, still, whole: as for surf_step2
__device__ __forceinline__ void surf_step(const SurfPose& o, const float* y, const float* g, const float* H, float least, float still, SurfStep* S, bool whole = false) {
  float h0[3], h1[3], h2[3];
  S->n = 0; S->s = 0.f; S->lo = 1e9f;
  if (o.r > 0.f) {
    const float *e = y + 3, a[3] = {o.M[2], o.M[5], o.M[8]}, q = surf_dot(g, a);
    const bool m = fabsf(e[0]) < 0.6f;  // two directions across e
    const float em = m ? e[0] : e[1];
    float* t = S->D[0];
    for (int k = 0; k < 3; k++) t[k] = SM(-e[k], em);
    if (m) t[0] = SA(t[0], 1.f); else t[1] = SA(t[1], 1.f);
    const float i = __fdiv_rn(1.f, __fsqrt_rn(surf_dot(t, t)));
    for (int k = 0; k < 3; k++) t[k] = SM(t[k], i);
    float* w = S->D[1];
    w[0] = SF(e[1], t[2], -SM(e[2], t[1])); w[1] = SF(e[2], t[0], -SM(e[0], t[2])); w[2] = SF(e[0], t[1], -SM(e[1], t[0]));
    surf_mul(H, t, h0); surf_mul(H, w, h1);
    const float r = __fdiv_rn(whole ? surf_dot(g, e) : fmaxf(surf_dot(g, e), 0.2f), o.r);
    S->lo = surf_inv(SA(surf_dot(t, h0), r), SA(surf_dot(w, h1), r), surf_dot(t, h1), whole ? least : fminf(least, SM(0.5f, r)), S->I);
    S->n = 2;
    if (o.b[2] > 1e-6f && !((y[2] >= o.b[2] && q <= 0.f) || (y[2] <= -o.b[2] && q >= 0.f))) {
      for (int k = 0; k < 3; k++) S->D[2][k] = a[k];
      surf_mul(H, a, h2);
      const float b0 = surf_dot(a, h0), b1 = surf_dot(a, h1);
      S->b[0] = SF(S->I[0], b0, SM(S->I[2], b1)); S->b[1] = SF(S->I[2], b0, SM(S->I[1], b1));
      const float c = SA(surf_dot(a, h2), -SF(b0, S->b[0], SM(b1, S->b[1]))), f = SA(q, -SF(surf_dot(g, t), S->b[0], SM(surf_dot(g, w), S->b[1])));
      S->C[0] = c;
      S->s = c >= least ? __fdiv_rn(1.f, c) : SM(f, f) > SM(still, least) ? __fdiv_rn(1.f, least) : 0.f;
      S->n = 3;
    }
    return;
  }
  bool to[3];
  const int held = (int)y[3];
  int side = -1;
  float low = 1e9f;
  for (int k = 0; k < 3; k++) {
    const float a[3] = {o.M[k], o.M[3 + k], o.M[6 + k]}, q = surf_dot(g, a), l = fabsf(q);
    to[k] = !(o.b[k] <= 1e-6f || (y[k] >= o.b[k] && q <= 0.f) || (y[k] <= -o.b[k] && q >= 0.f));
    if (fabsf(y[k]) >= o.b[k] && !(held >> k & 1) && l < low) { low = l; side = k; }
  }
  // the point stays on the box's surface where the way down goes on inside it, as when it holds a thin part whole: on the side that pulls least
  if (to[0] && to[1] && to[2]) for (int k = 0; k < 3; k++) if (k == side) to[k] = false;
  for (int k = 0; k < 3; k++) { to[k] = to[k] && !(held >> k & 1); S->n += to[k]; }
  S->k[0] = to[0] ? 0 : to[1] ? 1 : 2; S->k[1] = to[0] && to[1] ? 1 : 2; S->k[2] = 2;
  for (int j = 0; j < 3; j++) { S->D[0][j] = surf_pick(o.M + 3 * j, S->k[0]); S->D[1][j] = surf_pick(o.M + 3 * j, S->k[1]); S->D[2][j] = o.M[3 * j + 2]; }
  const float f[2] = {surf_dot(g, S->D[0]), surf_dot(g, S->D[1])};
  if (S->n == 1) {
    surf_mul(H, S->D[0], h0);
    S->lo = S->C[0] = surf_dot(S->D[0], h0);
    S->I[0] = S->lo >= least ? __fdiv_rn(1.f, S->lo) : SM(f[0], f[0]) > SM(still, least) ? __fdiv_rn(1.f, least) : 0.f; S->I[1] = S->I[2] = 0.f;
  } else if (S->n == 2) {
    surf_mul(H, S->D[0], h0); surf_mul(H, S->D[1], h1);
    S->C[0] = surf_dot(S->D[0], h0); S->C[1] = surf_dot(S->D[1], h1); S->C[2] = surf_dot(S->D[0], h1);
    S->lo = surf_inv2(S->C[0], S->C[1], S->C[2], least, still, f, S->I);
  }
}
// the move t along S->D that takes slopes f along them to zero
template <class T>
__device__ __forceinline__ void surf_solve(const SurfPose& o, const SurfStep& S, const T* f, T* t) {
  T f0 = f[0], f1 = S.n > 1 ? f[1] : T(0.f);
  if (o.r > 0.f && S.n == 3) t[2] = (f[0] * S.b[0] + f[1] * S.b[1] - f[2]) * S.s;
  t[0] = (f0 * S.I[0] + f1 * S.I[2]) * -1.f;
  if (S.n > 1) t[1] = (f0 * S.I[2] + f1 * S.I[1]) * -1.f;
  if (o.r > 0.f && S.n == 3) { t[0] = t[0] - t[2] * S.b[0]; t[1] = t[1] - t[2] * S.b[1]; }
}
// the point z moved by q t (fall: what it gains at first); returns the longest way it went along one direction. Where a side of the box
// (a capsule's end) stops one direction short, the others go to the lowest point for that
__device__ __forceinline__ float surf_move(const SurfPose& o, const SurfStep& S, const float* f, float* t, float q, float least, float most, float* z, float* fall) {
  float move = 0.f, down = 0.f;
  if (o.r > 0.f) {
    const float u = fminf(fmaxf(SF(q, t[2], z[2]), -o.b[2]), o.b[2]), w = __fdiv_rn(-q, o.r);
    if (S.n == 3) {
      const float d = SA(SM(q, t[2]), SA(z[2], -u));
      if (fabsf(d) > SURF_MOVE) for (int k = 0; k < 2; k++) t[k] = SF(__fdiv_rn(d, q), S.b[k], t[k]);
    }
    move = fmaxf(fabsf(SA(u, -z[2])), SM(q, fmaxf(fabsf(t[0]), fabsf(t[1]))));
    down = SF(SA(u, -z[2]), f[2], SM(q, SF(f[0], t[0], SM(f[1], t[1]))));
    z[2] = u;
    for (int k = 0; k < 3; k++) z[3 + k] = SF(w, SF(S.D[0][k], t[0], SM(S.D[1][k], t[1])), z[3 + k]);
    const float i = __fdiv_rn(1.f, __fsqrt_rn(surf_dot(z + 3, z + 3)));
    for (int k = 3; k < 6; k++) z[k] = SM(z[k], i);
  } else {
    float d[2] = {SM(q, t[0]), SM(q, t[1])};
    if (S.n == 2) {
      float c[2];
      for (int j = 0; j < 2; j++) {
        const float v = surf_pick(z, S.k[j]), b = surf_pick(o.b, S.k[j]);
        c[j] = SA(fminf(fmaxf(SA(v, d[j]), -b), b), -v);
      }
      const bool c0 = fabsf(SA(c[0], -d[0])) > SURF_MOVE, c1 = fabsf(SA(c[1], -d[1])) > SURF_MOVE;
      if (c0 && !c1) d[1] = fminf(fmaxf(__fdiv_rn(-SF(S.C[2], c[0], f[1]), fmaxf(S.C[1], least)), -most), most);
      if (c1 && !c0) d[0] = fminf(fmaxf(__fdiv_rn(-SF(S.C[2], c[1], f[0]), fmaxf(S.C[0], least)), -most), most);
    }
    for (int k = 0; k < 3; k++) {
      const int j = S.n > 0 && S.k[0] == k ? 0 : S.n > 1 && S.k[1] == k ? 1 : -1;
      if (j < 0) continue;
      const float n = fminf(fmaxf(SA(z[k], j ? d[1] : d[0]), -o.b[k]), o.b[k]);
      move = fmaxf(move, fabsf(SA(n, -z[k])));
      down = SF(SA(n, -z[k]), surf_pick(f, j), down);
      z[k] = n;
    }
  }
  *fall = down;
  return move;
}
__device__ __forceinline__ void surf_moves(const SurfPose& o, const SurfStep& S, const float* g, float* f, float* t) {  // slopes and Newton's step
  RF F[3], T_[3] = {RF(0.f), RF(0.f), RF(0.f)};
  for (int k = 0; k < 3; k++) { f[k] = k < S.n ? surf_dot(g, S.D[k]) : 0.f; F[k] = RF(f[k]); }
  surf_solve(o, S, F, T_);
  for (int k = 0; k < 3; k++) t[k] = T_[k].v;
}
// (by value: with the point written through a pointer nvcc 12.9 takes it for undefined where the adjoint uses it, and puts NaN there)
struct SurfEnd { float y[6], d; };
#define SURF_ON_RASTER(v) SM(floorf(SF(v, 1.f / SURF_RASTER, 0.5f)), SURF_RASTER)
// where the skin is flat for the other shape, along one direction or both, a point found by a search lies anywhere: its place hangs on
// the whole way there. Once close it goes to the next line of a raster in the shape's frame (flat both ways: to the next crossing) and is held
// there, and so moves with its shape; along the other direction it is again the lowest point. A box: y[3] has a bit for each
// coordinate held (the second one too where the way left is flat); a capsule: held along its axis where it is flat
// (S: the walk's last look at the skin; returns whether there is a way left to go)
__device__ __forceinline__ bool surf_hold1(const SurfPose& o, const SurfStep& S, float* y) {
  if (o.r > 0.f) { y[2] = fminf(fmaxf(SURF_ON_RASTER(y[2]), -o.b[2]), o.b[2]); return true; }
  const int k0 = S.k[0], k1 = S.k[1];
  if (S.n == 0) return false;
  const bool both = S.n == 2 && SA(SA(S.C[0], S.C[1]), -S.lo) < SURF_BEND;
  const float p = SA(S.lo, -S.C[0]), q = SA(S.lo, -S.C[1]);
  const bool big = fabsf(p) > fabsf(q);  // the flat direction: along k0 and k1
  const float e0 = S.n == 1 ? 1.f : big ? S.C[2] : q, e1 = S.n == 1 ? 0.f : big ? p : S.C[2];
  const bool one = fabsf(e0) >= fabsf(e1);
  const int a = one ? k0 : k1, b = one ? k1 : k0;
  const float ya = surf_pick(y, a), ra = SURF_ON_RASTER(ya), ea = one ? e0 : e1, s = fabsf(ea) > 1e-20f ? __fdiv_rn(SA(ra, -ya), ea) : 0.f;
  for (int k = 0; k < 3; k++) {
    float v = y[k];
    if (k == a) v = ra;
    else if (k == b && both) v = SURF_ON_RASTER(v);
    else if (k == b && S.n == 2) v = SF(s, one ? e1 : e0, v);
    y[k] = fminf(fmaxf(v, -o.b[k]), o.b[k]);
  }
  y[3] = (int)y[3] | 1 << a | (both ? 1 << b : 0);
  return S.n == 2 && !both;
}
// from start s down to a smallest distance (returned), its point in y; gives up where it stays far above lim
__device__ __forceinline__ float surf_walk(const SurfLink& G, const SurfPose& o, int s, float lim, float* y) {
  float z[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, best = 1e9f, x[3], g[3], H[6], most = fminf(SURF_STEP, G.gap), fall = 0.f;
  bool close = false, flat = false, held = false, again = false;  // (again: the point did not move, look at it as a close one)
  SurfStep S;
  surf_start(G, o, s, z);
  for (int k = 0; k < 6; k++) y[k] = z[k];
  for (int it = 0; it < SURF_WALK; it++) {
    surf_point(o, z, x);
    const float v = surf_at(G, x, g, H);
    bool end, rest = false;  // done; at rest but for the small step just made
    if (v < best || again) {
      end = it > 0 && !again && SA(best, -v) < 0.25f * SURF_WIN;
      best = v;
      for (int k = 0; k < 6; k++) y[k] = z[k];
    } else {  // too far: back to the lowest point of the parabola through both distances and the slope at the first (fall: along the step)
      most = SM(most, 0.5f);
      end = most < SURF_SKIN;
      if (!end) {
        const float a = fminf(fmaxf(__fdiv_rn(SM(-0.5f, fall), fmaxf(SA(SA(v, -best), -fall), 1e-12f)), 0.1f), 0.6f);
        fall = SM(fall, a);
        for (int k = 0; k < 6; k++) z[k] = SF(a, SA(z[k], -y[k]), y[k]);
        if (o.r > 0.f) {
          const float i = __fdiv_rn(1.f, fmaxf(__fsqrt_rn(surf_dot(z + 3, z + 3)), 1e-9f));
          for (int k = 3; k < 6; k++) z[k] = SM(z[k], i);
        }
        continue;
      }
    }
    if (!end) {
      if (it == 1 && v > SA(lim, 1e-2f)) break;
      float f[3], t[3];
      surf_step(o, z, g, H, close ? SURF_BEND : SURF_CALM, close ? SURF_STILL : SURF_STILL * SURF_BEND / SURF_CALM, &S);
      if (o.r > 0.f && held && S.n == 3) S.n = 2;
      flat = o.r > 0.f ? S.n == 3 && S.C[0] < SURF_BEND : S.lo < SURF_BEND;
      if (!S.n) break;
      surf_moves(o, S, g, f, t);
      const float l = surf_dot(t, t), q = l > SM(most, most) ? __fdiv_rn(most, __fsqrt_rn(l)) : 1.f;
      // no contact in reach: still above lim after four times what this step can win (never for the adjoint, its lim is 1e9)
      if (it > 0 && SF(4.f, surf_dot(f, t), v) > SA(lim, 2e-4f)) break;
      const bool near = l < SURF_CLOSE * SURF_CLOSE, more = !close && near, last = !more && q == 1.f && surf_dot(f, t) > -SURF_WIN;  // (it wins less than 2 nm: not looked at again)
      const float move = surf_move(o, S, f, t, q, close ? SURF_BEND : SURF_CALM, most, z, &fall);
      again = more && move == 0.f;
      if (last) for (int k = 0; k < 6; k++) y[k] = z[k];
      end = last || (!more && move < SURF_MOVE) || (!held && it > SURF_WALK - 5);  // (the last steps are for a held point)
      rest = close && near;
      close = close || more;
    }
    if (flat && (!held || (S.n == 1 && !(o.r > 0.f))) && best < 0.f && (end || rest)) {  // (0, not lim: the adjoint's walk has another lim and must end at the same point)
      if (end) for (int k = 0; k < 6; k++) z[k] = y[k];
      held = close = true;
      end = !surf_hold1(o, S, z);
      for (int k = 0; k < 6; k++) y[k] = z[k];
      if (!end) { best = 1e9f; most = fminf(SURF_STEP, G.gap); }
    }
    if (end) break;
  }
  return best;
}
__device__ __noinline__ SurfEnd surf_walk_from(surf_c c, SurfPose o, int s, float lim) {
  const SurfLink G = c_surf[c];
  SurfEnd e;
  e.d = surf_walk(G, o, s, lim, e.y);
  return e;
}
// two surfaces at the skin's point y (its own frame): the link's slope g and second derivatives H in the link's frame, the skin's q and Q
// in its own, y's distance b from the skin, and mu: what the link's distance gains per way along -q
struct SurfMeet { float g[3], H[6], q[3], Q[6], b, mu; };
__device__ __forceinline__ void surf_turn(const SurfPose& o, const float* v, float* w) {  // from the skin's frame to the link's
  for (int i = 0; i < 3; i++) w[i] = SF(o.M[3 * i], v[0], SF(o.M[3 * i + 1], v[1], SM(o.M[3 * i + 2], v[2])));
}
__device__ __forceinline__ void surf_back(const SurfPose& o, const float* w, float* v) {
  for (int k = 0; k < 3; k++) v[k] = SF(o.M[k], w[0], SF(o.M[3 + k], w[1], SM(o.M[6 + k], w[2])));
}
// the link's distance where its skin passes y (back: y is first brought back onto the skin)
__device__ __forceinline__ float surf_meet(const SurfLink& G, const SurfLink& K, const SurfPose& o, float* y, bool back, SurfMeet* m) {
  float x[3], n[3], i;
  for (int j = 0;; j++) {
    m->b = surf_at(K, y, m->q, m->Q);
    i = __fdiv_rn(1.f, fmaxf(surf_dot(m->q, m->q), 0.25f));
    if (!back || j == (sizeof(float) > 4 ? 9 : 3) || !(fabsf(m->b) > SURF_SKIN)) break;
    for (int k = 0; k < 3; k++) y[k] = SF(-SM(m->b, i), m->q[k], y[k]);
  }
  surf_point(o, y, x);
  const float a = surf_link_at(G, x, m->g, m->H);
  surf_turn(o, m->q, n);
  m->mu = -SM(surf_dot(m->g, n), i);
  return SF(m->mu, m->b, a);
}
// the direction along the skin (its frame) in which its coordinate a stays
__device__ __forceinline__ void surf_held(const SurfMeet& m, int a, float* w) {
  const float x = m.q[0], y = m.q[1], z = m.q[2];
  w[0] = a == 0 ? 0.f : a == 1 ? -z : y; w[1] = a == 0 ? z : a == 1 ? 0.f : -x; w[2] = a == 0 ? -y : a == 1 ? x : 0.f;
  const float i = __fdiv_rn(1.f, fmaxf(__fsqrt_rn(surf_dot(w, w)), 1e-6f));
  for (int k = 0; k < 3; k++) w[k] = SM(w[k], i);
}
// as surf_step: along the skin, whose curvature adds to the link's (whole: also where it takes away, past the middle of a thin part). E: S->D in the skin's frame
__device__ __forceinline__ void surf_step2(const SurfPose& o, const SurfMeet& m, float least, float still, SurfStep* S, float (*E)[3], bool whole = false) {
  float n[3], h0[3], h1[3], q0[3], q1[3];
  surf_turn(o, m.q, n);
  const float l = __fdiv_rn(1.f, fmaxf(__fsqrt_rn(surf_dot(n, n)), 1e-6f)), u = whole ? m.mu : fmaxf(m.mu, 0.f);
  for (int k = 0; k < 3; k++) n[k] = SM(n[k], l);
  const bool a = fabsf(n[0]) < 0.6f;
  const float na = a ? n[0] : n[1];
  float *t = S->D[0], *w = S->D[1];
  for (int k = 0; k < 3; k++) t[k] = SM(-n[k], na);
  if (a) t[0] = SA(t[0], 1.f); else t[1] = SA(t[1], 1.f);
  const float i = __fdiv_rn(1.f, __fsqrt_rn(surf_dot(t, t)));
  for (int k = 0; k < 3; k++) t[k] = SM(t[k], i);
  w[0] = SF(n[1], t[2], -SM(n[2], t[1])); w[1] = SF(n[2], t[0], -SM(n[0], t[2])); w[2] = SF(n[0], t[1], -SM(n[1], t[0]));
  surf_back(o, t, E[0]); surf_back(o, w, E[1]);
  surf_mul(m.H, t, h0); surf_mul(m.H, w, h1); surf_mul(m.Q, E[0], q0); surf_mul(m.Q, E[1], q1);
  const float f[2] = {surf_dot(m.g, t), surf_dot(m.g, w)};
  S->C[0] = SF(u, surf_dot(E[0], q0), surf_dot(t, h0)); S->C[1] = SF(u, surf_dot(E[1], q1), surf_dot(w, h1));
  S->C[2] = SF(u, surf_dot(E[0], q1), surf_dot(t, h1));
  S->n = 2; S->s = 0.f;
  S->lo = surf_inv2(S->C[0], S->C[1], S->C[2], least, still, f, S->I);
}
// surf_hold1 for a point on the skin of K, on a raster in its skin's frame. y[3] says which coordinate is held: its axis + 1, or 4 for
// the whole point (0: none)
// (q: the skin's slope at the walk's last point, S and E: its last step; returns the axis the point then goes back to the skin along, if
// it is held whole)
__device__ __forceinline__ int surf_hold(const SurfStep& S, const float (*E)[3], const float* q, float* y) {
  const float A = S.C[0], B = S.C[1], C = S.C[2];
  if (SA(SA(A, B), -S.lo) < SURF_BEND) {
    const float a0 = fabsf(q[0]), a1 = fabsf(q[1]), a2 = fabsf(q[2]);
    const int c = a0 >= a1 && a0 >= a2 ? 0 : a1 >= a2 ? 1 : 2;
    for (int k = 0; k < 3; k++) if (k != c) y[k] = SURF_ON_RASTER(y[k]);
    y[3] = 4.f;
    return c;
  }
  const float p = SA(S.lo, -A), r = SA(S.lo, -B);
  const bool big = fabsf(p) > fabsf(r);  // the flat direction, in the skin's frame
  float f[3];
  for (int k = 0; k < 3; k++) f[k] = SF(big ? C : r, E[0][k], SM(big ? p : C, E[1][k]));
  const float a0 = fabsf(f[0]), a1 = fabsf(f[1]), a2 = fabsf(f[2]);
  const int a = a0 >= a1 && a0 >= a2 ? 0 : a1 >= a2 ? 1 : 2;
  const float ya = surf_pick(y, a), to = SURF_ON_RASTER(ya);
  const float fa = surf_pick(f, a), s = fabsf(fa) > 1e-20f ? __fdiv_rn(SA(to, -ya), fa) : 0.f;
  for (int k = 0; k < 3; k++) y[k] = k == a ? to : SF(s, f[k], y[k]);
  y[3] = a + 1;
  return 0;
}
// the next step of a held point y; false: it was the last one (c: from surf_hold)
__device__ __forceinline__ bool surf_held_step(const SurfPose& o, const SurfMeet& m, int c, float* y) {
  if (y[3] > 3.5f) {
    const float q = surf_pick(m.q, c), s = -__fdiv_rn(m.b, copysignf(fmaxf(fabsf(q), 0.3f), q));
    for (int k = 0; k < 3; k++) if (k == c) y[k] = SA(y[k], s);
    return !(fabsf(s) < SURF_REST);
  }
  const int a = (int)y[3] - 1;
  float w[3], v[3], h[3], z[3];
  surf_held(m, a, w);
  surf_turn(o, w, v); surf_mul(m.H, v, h); surf_mul(m.Q, w, z);
  const float u = SF(fmaxf(m.mu, 0.f), surf_dot(w, z), surf_dot(v, h));
  const float t = fminf(fmaxf(-__fdiv_rn(surf_dot(m.g, v), fmaxf(u, SURF_BEND)), -5e-4f), 5e-4f);
  const float r = SA(surf_dot(m.q, m.q), -SM(surf_pick(m.q, a), surf_pick(m.q, a)));  // (back to the skin without that coordinate)
  const float i = -__fdiv_rn(SF(SM(0.5f, t), SM(t, surf_dot(w, z)), m.b), fmaxf(r, 0.05f));
  for (int k = 0; k < 3; k++) if (k != a) y[k] = SF(t, w[k], SF(i, m.q[k], y[k]));
  return !(fabsf(t) < SURF_REST && fabsf(m.b) < SURF_REST);
}
// surf_walk along the skin of K, from its seed s; y: 4 numbers
__device__ __forceinline__ float surf_walk2(const SurfLink& G, const SurfLink& K, const SurfPose& o, int s, float lim, float* y) {
  float z[4], best = 1e9f, most = fminf(SURF_STEP, K.gap), fall = 0.f, E[2][3], n[3] = {0.f, 0.f, 0.f};
  bool close = false, flat = false, again = false;
  int held = 0, c = 0;  // steps since the point is held
  SurfStep S;
  for (int k = 0; k < 3; k++) y[k] = z[k] = c_surfs[3 * (K.seed + s - SURF_FEAT) + k];
  y[3] = z[3] = 0.f;
  for (int it = 0; it < SURF_WALK; it++) {
    SurfMeet m;
    const float v = surf_meet(G, K, o, z, held == 0, &m);
    if (held) {
      best = v;
      const bool on = surf_held_step(o, m, c, z);
      for (int k = 0; k < 3; k++) y[k] = z[k];
      if (!on || ++held > (sizeof(float) > 4 ? 12 : 4)) break;
      continue;
    }
    bool end, rest = false;  // (as in surf_walk)
    if (v < best || again) {
      end = it > 0 && !again && SA(best, -v) < 0.25f * SURF_WIN;
      best = v;
      for (int k = 0; k < 3; k++) y[k] = z[k];
    } else {
      most = SM(most, 0.5f);
      end = most < SURF_SKIN;
      if (!end) {
        const float a = fminf(fmaxf(__fdiv_rn(SM(-0.5f, fall), fmaxf(SA(SA(v, -best), -fall), 1e-12f)), 0.1f), 0.6f);
        fall = SM(fall, a);
        for (int k = 0; k < 3; k++) z[k] = SF(a, SA(z[k], -y[k]), y[k]);
        continue;
      }
    }
    if (!end) {
      if (it == 1 && v > SA(lim, 1e-2f)) break;
      float e[3], h[3];
      surf_step2(o, m, close ? SURF_BEND : SURF_CALM, close ? SURF_STILL : SURF_STILL * SURF_BEND / SURF_CALM, &S, E);
      flat = S.lo < SURF_BEND;
      for (int k = 0; k < 3; k++) n[k] = m.q[k];
      const float f0 = surf_dot(m.g, S.D[0]), f1 = surf_dot(m.g, S.D[1]);
      const float t0 = -SF(f0, S.I[0], SM(f1, S.I[2])), t1 = -SF(f0, S.I[2], SM(f1, S.I[1]));
      const float l = SF(t0, t0, SM(t1, t1)), q = l > SM(most, most) ? __fdiv_rn(most, __fsqrt_rn(l)) : 1.f, win = SF(f0, t0, SM(f1, t1));
      if (it > 0 && SF(4.f, win, v) > SA(lim, 2e-4f)) break;
      const bool near = l < SURF_CLOSE * SURF_CLOSE, more = !close && near, last = !more && q == 1.f && win > -SURF_WIN && fabsf(m.b) < SURF_MOVE;
      for (int k = 0; k < 3; k++) e[k] = SM(q, SF(t0, E[0][k], SM(t1, E[1][k])));
      // (back to the skin, which bends away along the step: at most half as far as the step)
      surf_mul(m.Q, e, h);
      const float r = SM(0.5f, __fsqrt_rn(surf_dot(e, e))), b = SA(m.b, fminf(fmaxf(SM(0.5f, surf_dot(e, h)), -r), r)),
                  i = __fdiv_rn(-b, fmaxf(surf_dot(m.q, m.q), 0.25f));
      for (int k = 0; k < 3; k++) z[k] = SA(z[k], SF(i, m.q[k], e[k]));
      fall = SM(q, win);
      again = more && l == 0.f;
      if (last) for (int k = 0; k < 3; k++) y[k] = z[k];
      end = last || (!more && SM(q, fmaxf(fabsf(t0), fabsf(t1))) < SURF_MOVE) || it > SURF_WALK - 5;
      rest = close && near;
      close = close || more;
    }
    if (flat && best < 0.f && (end || rest)) {  // (0: as in surf_walk)
      if (end) for (int k = 0; k < 3; k++) z[k] = y[k];
      c = surf_hold(S, E, n, z);
      held = 1;
      for (int k = 0; k < 4; k++) y[k] = z[k];
      continue;
    }
    if (end) break;
  }
  return best;
}
__device__ __noinline__ SurfEnd surf_walk2_from(surf_c c, surf_c k, SurfPose o, int s, float lim) {
  const SurfLink G = c_surf[c], K = c_surf[k];
  SurfEnd e;
  e.d = surf_walk2(G, K, o, s, lim, e.y);
  e.y[4] = e.y[5] = 0.f;
  return e;
}
template <class T>
__device__ __forceinline__ void surf_pose(surf_c c, int t1, const T* p1, const T* X1, const float* sz1, const T* ps, const T* Rs, T* P, T* M, SurfPose* o) {
  const float f = c_surf[c].flip;
  T e[3] = {p1[0] - ps[0], p1[1] - ps[1], p1[2] - ps[2]};
  t_mtv3(Rs, e, P);
  if (t1 == 3) {
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) M[3 * i + j] = Rs[i] * X1[j] + Rs[3 + i] * X1[3 + j] + Rs[6 + i] * X1[6 + j];
    for (int k = 0; k < 3; k++) o->b[k] = sz1[k];
    o->r = 0.f;
  } else {  // a capsule or ball: only its axis counts, X1
    T a[3];
    t_mtv3(Rs, X1, a);
    for (int i = 0; i < 3; i++) { M[3 * i] = T(0.f); M[3 * i + 1] = T(0.f); M[3 * i + 2] = a[i]; }
    o->b[0] = o->b[1] = 0.f; o->b[2] = t1 == 1 ? 0.f : sz1[1];
    o->r = sz1[0];
  }
  P[1] = P[1] * f;
  for (int j = 0; j < 3; j++) M[3 + j] = M[3 + j] * f;
  for (int k = 0; k < 3; k++) o->P[k] = surf_v(P[k]);
  for (int k = 0; k < 9; k++) o->M[k] = surf_v(M[k]);
}
// the pose of a surface k in the link: its columns are the axes of the grid (turned round on the mirrored hand)
template <class T>
__device__ __forceinline__ void surf_pose2(surf_c c, surf_c k, const T* p1, const T* R1, const T* ps, const T* Rs, T* P, T* M, SurfPose* o) {
  const float none[3] = {0.f, 0.f, 0.f}, f = c_surf[k].flip;
  surf_pose(c, 3, p1, R1, none, ps, Rs, P, M, o);
  for (int i = 0; i < 3; i++) { M[3 * i + 1] = M[3 * i + 1] * f; o->M[3 * i + 1] = surf_v(M[3 * i + 1]); }
}
// in the middle of a thin part the link's distance has no slope, and so no direction, and past it the slope points out on the far side.
// The skin that touches it has one, the same where the distance is smallest: the slope g is raised to 1 against its direction q (made a
// unit vector here), by this much
__device__ __forceinline__ float surf_thin(const float* g, float* q) {
  const float i = __fdiv_rn(1.f, fmaxf(__fsqrt_rn(surf_dot(q, q)), 1e-6f));
  for (int k = 0; k < 3; k++) q[k] = SM(q[k], i);
  return fmaxf(SA(1.f, surf_dot(g, q)), 0.f);
}
template <class D>  // the changes u of the point and t of the slope into x and n, with the slope raised to c against q (its change dq)
__device__ __forceinline__ void surf_raise(float c, const float* g, const float* t, const float* q, const float* dq, D* x, const float* u, D* n) {
  const float b = fmaxf(c + surf_dot(g, q), 0.f), db = b > 0.f ? surf_dot(t, q) + surf_dot(g, dq) : 0.f;
  for (int k = 0; k < 3; k++) { x[k].d = u[k]; n[k].d = t[k] - b * dq[k] - db * q[k]; }
}
// that direction q for a capsule, or for a box's side; at a box's edge or corner the middle one, and the slope is raised to a half
__device__ __forceinline__ float surf_sign(const SurfPose& o, const float* y, int k) {
  const float v = surf_pick(y, k), b = surf_pick(o.b, k);
  return ((int)y[3] >> k & 1) || fabsf(v) < b ? 0.f : v < 0.f ? -1.f : 1.f;
}
__device__ __forceinline__ float surf_sides(const SurfPose& o, const float* y) {
  float n = 0.f;
  for (int k = 0; k < 3; k++) n = SA(n, fabsf(surf_sign(o, y, k)));
  return __fdiv_rn(1.f, __fsqrt_rn(fmaxf(n, 1.f)));
}
__device__ __forceinline__ float surf_side(const SurfPose& o, const float* y, float* q) {  // returns what the slope is raised to
  if (o.r > 0.f) { for (int k = 0; k < 3; k++) q[k] = -y[3 + k]; return 1.f; }
  const float i = surf_sides(o, y);
  for (int k = 0; k < 3; k++) q[k] = SM(i, SF(surf_sign(o, y, 0), o.M[3 * k], SF(surf_sign(o, y, 1), o.M[3 * k + 1], SM(surf_sign(o, y, 2), o.M[3 * k + 2]))));
  return i < 0.99f ? 0.5f : 1.f;
}
// how the point x, the slope n there and the distance move with the pose (the adjoint; nothing in the forward pass): the point slides
// along the other shape's surface as the smallest distance does
__device__ __forceinline__ void surf_slide(const SurfPose&, const float*, const float*, const float*, const RF*, const RF*, RF*, RF*, RF*) {}
template <class D>  // (dual numbers)
__device__ __forceinline__ void surf_slide(const SurfPose& o, const float* y, const float* g, const float* H, const D* P, const D* M, D* x, D* n, D* d) {
  float u[3], h[3], t[3], f[3];
  for (int i = 0; i < 3; i++) u[i] = P[i].d + M[3 * i].d * y[0] + M[3 * i + 1].d * y[1] + M[3 * i + 2].d * y[2];
  d->d = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
  SurfStep S;
  surf_step(o, y, g, H, 0.2f * SURF_BEND, 1e9f, &S, true);
  if (o.r > 0.f && S.n == 3 && S.C[0] < SURF_BEND) S.n = 2;  // (surf_hold1)
  float v[3] = {0.f, 0.f, 0.f};  // the way around a capsule
  if (S.n) {
    surf_mul(H, u, h);
    for (int j = 0; j < S.n; j++) f[j] = surf_dot(h, S.D[j]);
    if (o.r > 0.f) { if (S.n == 3) f[2] += g[0] * M[2].d + g[1] * M[5].d + g[2] * M[8].d; }
    else {
      float a[3];
      for (int k = 0; k < 3; k++) a[k] = g[0] * M[k].d + g[1] * M[3 + k].d + g[2] * M[6 + k].d;
      for (int j = 0; j < S.n; j++) f[j] += surf_pick(a, S.k[j]);
    }
    D F[3], T_[3];
    for (int j = 0; j < S.n; j++) F[j] = D(0.f, f[j]);
    surf_solve(o, S, F, T_);
    for (int j = 0; j < S.n; j++) for (int k = 0; k < 3; k++) { u[k] += S.D[j][k] * T_[j].d; if (j < 2) v[k] += S.D[j][k] * T_[j].d; }
  }
  surf_mul(H, u, t);
  float q[3], dq[3];
  const float c = surf_side(o, y, q), i = c < 1.f ? surf_sides(o, y) : 1.f;
  for (int k = 0; k < 3; k++) {
    dq[k] = 0.f;
    if (o.r > 0.f) dq[k] = v[k] / o.r;
    else for (int j = 0; j < 3; j++) dq[k] += i * surf_sign(o, y, j) * M[3 * k + j].d;
  }
  surf_raise(c, g, t, q, dq, x, u, n);
}
__device__ __forceinline__ void surf_slide2(const SurfPose&, const float*, const SurfMeet&, const RF*, const RF*, RF*, RF*, RF*) {}
template <class D>
__device__ __forceinline__ void surf_slide2(const SurfPose& o, const float* y, const SurfMeet& m, const D* P, const D* M, D* x, D* n, D* d) {
  const float* g = m.g;
  float u[3], h[3], t[3], f[2], E[2][3], a[3], w[3] = {0.f, 0.f, 0.f}, v[3] = {0.f, 0.f, 0.f};
  for (int i = 0; i < 3; i++) u[i] = P[i].d + M[3 * i].d * y[0] + M[3 * i + 1].d * y[1] + M[3 * i + 2].d * y[2];
  d->d = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
  // w: how the point moves along its skin (its frame), v: the same in the link's
  if (y[3] == 0.f || y[3] < 3.5f) {
    surf_mul(m.H, u, h);
    for (int k = 0; k < 3; k++) a[k] = g[0] * M[k].d + g[1] * M[3 + k].d + g[2] * M[6 + k].d;
    if (y[3] == 0.f) {
      SurfStep S;
      surf_step2(o, m, 0.2f * SURF_BEND, 1e9f, &S, E, true);
      for (int j = 0; j < 2; j++) f[j] = surf_dot(h, S.D[j]) + surf_dot(a, E[j]);
      const float t0 = -(f[0] * S.I[0] + f[1] * S.I[2]), t1 = -(f[0] * S.I[2] + f[1] * S.I[1]);
      for (int k = 0; k < 3; k++) { v[k] = S.D[0][k] * t0 + S.D[1][k] * t1; w[k] = E[0][k] * t0 + E[1][k] * t1; }
    } else {  // (surf_hold)
      float z[3];
      surf_held(m, (int)y[3] - 1, w);
      surf_turn(o, w, v); surf_mul(m.Q, w, z);
      const float s = -(surf_dot(h, v) + surf_dot(a, w));
      surf_mul(m.H, v, h);
      const float i = s / fmaxf(m.mu * surf_dot(w, z) + surf_dot(v, h), SURF_BEND);
      for (int k = 0; k < 3; k++) { v[k] = v[k] * i; w[k] = w[k] * i; }
    }
  }
  for (int k = 0; k < 3; k++) u[k] += v[k];
  surf_mul(m.H, u, t);
  float n0[3], dn[3];
  surf_turn(o, m.q, n0);
  const float i = 1.f / fmaxf(sqrtf(surf_dot(n0, n0)), 1e-6f);
  surf_thin(g, n0);
  surf_mul(m.Q, w, h);
  for (int k = 0; k < 3; k++)
    dn[k] = i * (M[3 * k].d * m.q[0] + M[3 * k + 1].d * m.q[1] + M[3 * k + 2].d * m.q[2] + o.M[3 * k] * h[0] + o.M[3 * k + 1] * h[1] + o.M[3 * k + 2] * h[2]);
  const float s = surf_dot(n0, dn);
  for (int k = 0; k < 3; k++) dn[k] -= s * n0[k];
  surf_raise(1.f, g, t, n0, dn, x, u, n);
}
// the contact at y: distance, point (half way between the two surfaces) and direction out of the link, in the world. TWO: the other
// shape is the surface k2
template <bool TWO, class T>
__device__ __forceinline__ void surf_contact(surf_c c, surf_c k2, const SurfPose& o, const float* y, const T* P, const T* M, const T* ps, const T* Rs, T* dist, T* pos, T* nrm) {
  float xv[3], g[3];
  surf_point(o, y, xv);
  const SurfLink G = c_surf[c];
  T d, x[3], n[3], l[3];
  for (int k = 0; k < 3; k++) x[k] = T(xv[k]);
  if constexpr (TWO) {
    const SurfLink K = c_surf[k2];
    SurfMeet m;
    float z[3] = {y[0], y[1], y[2]}, q[3];
    d = T(surf_meet(G, K, o, z, false, &m));
    surf_turn(o, m.q, q);
    const float b = surf_thin(m.g, q);
    for (int k = 0; k < 3; k++) n[k] = T(SF(-b, q[k], m.g[k]));
    surf_slide2(o, y, m, P, M, x, n, &d);
  } else {
    float H[6];
    d = T(surf_at(G, xv, g, H));
    float q[3];
    const float c = surf_side(o, y, q), b = fmaxf(SA(c, surf_dot(g, q)), 0.f);
    for (int k = 0; k < 3; k++) n[k] = T(SF(-b, q[k], g[k]));
    surf_slide(o, y, g, H, P, M, x, n, &d);
  }
  const T w = T(1.f) / t_sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
  for (int k = 0; k < 3; k++) n[k] = n[k] * w;
  for (int k = 0; k < 3; k++) l[k] = x[k] - n[k] * (d * 0.5f);
  const float f = c_surf[c].flip;
  l[1] = l[1] * f; n[1] = n[1] * f;
  t_mv3(Rs, l, pos);
  t_mv3(Rs, n, nrm);
  for (int k = 0; k < 3; k++) pos[k] = pos[k] + ps[k];
  *dist = d;
}
// a contact's point y in 4 words, the forward's from the tape, for its 12 directions (the pooled adjoint)
__device__ const float* g_surfy;  // word 0 of record 0; records are SURF_RW words apart
#define SURF_RW 104  // (= AGP_RW)
// one contact by its slot, for the adjoint; slot + 256 (i + 1): its point is in record i
template <class T, class R, bool TWO = false>
__device__ int surf_slot(surf_c c, int t1, int slot, const T* p1, const T* X1, const float* sz1, const T* ps, const T* Rs, T* dist, T* pos, T* nrm, surf_c k2 = -1) {
  T P[3], M[9];
  SurfPose o;
  float y[6];
  if constexpr (TWO) surf_pose2(c, k2, p1, X1, ps, Rs, P, M, &o);
  else surf_pose(c, t1, p1, X1, sz1, ps, Rs, P, M, &o);
  if (slot >> 8) {
    const float* q = g_surfy + (size_t)((slot >> 8) - 1) * SURF_RW;
    if (o.r > 0.f) { y[0] = y[1] = 0.f; for (int k = 0; k < 4; k++) y[2 + k] = q[k]; }
    else for (int k = 0; k < 6; k++) y[k] = k < 4 ? q[k] : 0.f;
  } else {
    SurfEnd e;
    if constexpr (TWO) e = surf_walk2_from(c, k2, o, slot, 1e9f);
    else e = surf_walk_from(c, o, slot, 1e9f);
    for (int k = 0; k < 6; k++) y[k] = e.y[k];
  }
  surf_contact<TWO>(c, k2, o, y, P, M, ps, Rs, dist, pos, nrm);
  return 1;
}
// start i (its point x, distance d) into the list of the best SURF_MAXC, apart from each other: s, their distances v and places at
__device__ __forceinline__ void surf_offer(float apart, int i, float d, const float* x, int* s, float* v, float (*at)[3]) {
  int w = 0;
  float worst = v[0];
  bool near = false;
#pragma unroll
  for (int j = 0; j < SURF_MAXC; j++) {  // the first one next to it, else the worst: its place
    const float e[3] = {SA(x[0], -at[j][0]), SA(x[1], -at[j][1]), SA(x[2], -at[j][2])};
    const bool by = s[j] >= 0 && surf_dot(e, e) < SM(apart, apart);
    if (!near && (by || v[j] > worst)) { w = j; worst = v[j]; }
    near = near || by;
  }
  if (!(d < worst)) return;
#pragma unroll
  for (int j = 0; j < SURF_MAXC; j++)
    if (j == w) { s[j] = i; v[j] = d; for (int k = 0; k < 3; k++) at[j][k] = x[k]; }
}
// the seeds in reach, of every n-th group of 8 from the u-th; returns whether there are any
__device__ __forceinline__ bool surf_seeds(const SurfLink& L, const SurfPose& o, float lim, int u, int n, int* s, float* v, float (*at)[3]) {
  const float far = SA(lim, L.gap), apart = fminf(SURF_APART, L.gap);
  float y[6], x[3];
  bool any = false;
  for (int j = 0; j < SURF_MAXC; j++) { s[j] = -1; v[j] = 1e9f; }
  for (int g = u; g < L.nseed / 8; g += n) {
    const float* q = c_surfs + 4 * (L.group + g);  // the ball around the group
    if (!(surf_near(o, q, y) < SA(far, q[3]))) continue;
    for (int i = SURF_FEAT + 8 * g; i < SURF_FEAT + 8 * g + 8; i++) {
      const float d = surf_start(L, o, i, y);
      if (!(d < far)) continue;
      any = true;
      surf_point(o, y, x);
      surf_offer(apart, i, d, x, s, v, at);
    }
  }
  return any;
}
// the same with the seeds of the skin K, against the link's distance: outside its grid at least the way to the grid
__device__ __forceinline__ float surf_out(const SurfLink& G, const float* x) {
#if SURF_FLATS
  if (G.h == 0.f) return 0.f;
#endif
  const float lo[3] = {G.lx, G.ly, G.lz};
  const int n[3] = {G.nx, G.ny, G.nz};
  float l = 0.f;
  for (int k = 0; k < 3; k++) {
    const float u = SA(x[k], -lo[k]), e = SA(u, -fminf(fmaxf(u, 0.f), SM(n[k] - 1.f, G.h)));
    l = SF(e, e, l);
  }
  return __fsqrt_rn(l);
}
__device__ __forceinline__ float surf_link_val(const SurfLink& G, const float* x) {
#if SURF_FLATS
  float g[3];
  if (G.h == 0.f) return surf_box(G, x, g);
#endif
  return surf_val(G, x);
}
// close: a bit for each of these seeds closer than SURF_WIDE, and for each other one closer than SURF_NEAR, 64 a word
__device__ __forceinline__ bool surf_seeds2(const SurfLink& G, const SurfLink& K, const SurfPose& o, float lim, int u, int n, int* s, float* v, float (*at)[3], unsigned long long (*close)[2]) {
  const float far = SA(lim, K.gap), apart = fminf(SURF_APART, K.gap);
  float x[3];
  bool any = false;
  for (int j = 0; j < SURF_MAXC; j++) { s[j] = -1; v[j] = 1e9f; }
  for (int g = u, k = 0; g < K.nseed / 8; g += n, k++) {
    if (!(k & 7)) close[k >> 3][0] = close[k >> 3][1] = 0;
    const float *q = c_surfs + 4 * (K.group + g), near = SA(far, q[3]);
    surf_point(o, q, x);
    const float out = surf_out(G, x);
    if (!(out < near) || !(SA(surf_link_val(G, x), -out) < near)) continue;
    for (int i = 8 * g; i < 8 * g + 8; i++) {
      surf_point(o, c_surfs + 3 * (K.seed + i), x);
      const float e = surf_out(G, x);
      if (!(e < far)) continue;
      const float d = SA(surf_link_val(G, x), e);
      if (!(d < far)) continue;
      any = true;
      if (d < SA(lim, SURF_NEAR)) close[k >> 3][d < SA(lim, SURF_WIDE) ? 0 : 1] |= 1ull << (8 * (k & 7) + (i & 7));
      surf_offer(apart, SURF_FEAT + i, d, x, s, v, at);
    }
  }
  return any;
}
// of those seeds the one farthest from the r starts taken (its start; f: that distance, squared): on a flat patch the deepest points
// lie next to each other, and what stands on them rocks
__device__ __forceinline__ int surf_far(const SurfLink& K, const unsigned long long (*close)[2], int words, int u, int n, const int* took, int r, float* f) {
  int best = -1;
  *f = 0.f;
  for (int w = 0; w < 2 * words && u + n * 8 * (w >> 1) < K.nseed / 8; w++)
    for (unsigned long long b = w & 1 ? close[w >> 1][1] : close[w >> 1][0]; b; b &= b - 1) {
      const int k = __ffsll(b) - 1, i = 8 * (u + n * (8 * (w >> 1) + (k >> 3))) + (k & 7);
      const float* q = c_surfs + 3 * (K.seed + i);
      float m = 1e9f;
      for (int j = 0; j < r; j++) {
        const float *t = c_surfs + 3 * (K.seed + took[j] - SURF_FEAT), e[3] = {SA(q[0], -t[0]), SA(q[1], -t[1]), SA(q[2], -t[2])};
        m = fminf(m, surf_dot(e, e));
      }
      if (w & 1) m = SM(m, 0.25f);
      if (m > *f) { *f = m; best = SURF_FEAT + i; }
    }
  return best;
}
// a box's corners and edges that reach into the grid, every n-th from the u-th
__device__ __forceinline__ void surf_feats(const SurfLink& L, const SurfPose& o, float lim, int u, int n, int* s, float* v, float (*at)[3]) {
  const float hi[3] = {SF(L.nx - 1.f, L.h, L.lx), SF(L.ny - 1.f, L.h, L.ly), SF(L.nz - 1.f, L.h, L.lz)};
  float y[6], x[3];
  for (int i = u; i < SURF_FEAT; i += n) {
    surf_start(L, o, i, y);
    surf_point(o, y, x);
    if (x[0] < L.lx || x[1] < L.ly || x[2] < L.lz || x[0] > hi[0] || x[1] > hi[1] || x[2] > hi[2]) continue;
    const float d = surf_val(L, x);
    if (d < SA(lim, 3e-3f)) surf_offer(fminf(SURF_APART, L.gap), i, d, x, s, v, at);
  }
}
// a pair whose contacts are searched by SURF_LANES lanes of a warp next to each other: this lane's contact below lim, if it
// has one (returns 1; sp: its point y). Each lane looks at its share of the starts and walks from one of the best
template <class R, bool TWO = false>
__device__ int surf_lanes(surf_c c, int t1, const float* p1, const float* X1, const float* sz1, const float* ps, const float* Rs_,
                          float lim, int* slot, float* dist, float* pos, float* nrm, float* sp, surf_c k2 = -1) {
  R p[3], X[9], q[3], Rs[9], P[3], M[9];
  for (int k = 0; k < 3; k++) { p[k] = R(p1[k]); q[k] = R(ps[k]); }
  for (int k = 0; k < 9; k++) Rs[k] = R(Rs_[k]);
  for (int k = 0; k < (t1 == 3 ? 9 : 3); k++) X[k] = R(X1[k]);
  SurfPose o;
  if constexpr (TWO) surf_pose2(c, k2, p, X, q, Rs, P, M, &o);
  else surf_pose(c, t1, p, X, sz1, q, Rs, P, M, &o);
  const int n = SURF_LANES, u = threadIdx.x & (n - 1), base = (threadIdx.x & 31) - u;
  const unsigned m = ((1u << n) - 1u) << base;
  const SurfLink G = c_surf[c], K = c_surf[TWO ? k2 : c];  // (K: the seeds' surface)
  const float apart = fminf(SURF_APART, K.gap);
  int s[SURF_MAXC], start = -1;
  float v[SURF_MAXC], at[SURF_MAXC][3], y[6], x[3] = {0.f, 0.f, 0.f}, d = 1e9f;
  // (a contact has a seed in reach, else there is nothing to look for)
  bool any;
  unsigned long long close[1][2];
  int took[SURF_LANES];
  if constexpr (TWO) any = surf_seeds2(G, K, o, lim, u, n, s, v, at, close);
  else any = surf_seeds(G, o, lim, u, n, s, v, at);
  if (!__ballot_sync(m, any)) return 0;
  if (!TWO && t1 == 3) surf_feats(G, o, lim, u, n, s, v, at);
  for (int r = 0; r < n; r++) {  // the best start left on any lane, for lane r; those next to it are out
    int who = u, i = s[0];
    float b = v[0], e[3] = {at[0][0], at[0][1], at[0][2]};
#pragma unroll
    for (int j = 1; j < SURF_MAXC; j++) if (v[j] < b) { b = v[j]; i = s[j]; for (int k = 0; k < 3; k++) e[k] = at[j][k]; }
    for (int h = n >> 1; h; h >>= 1) {
      const float b2 = __shfl_sync(m, b, (base + u) ^ h);
      const int w2 = __shfl_sync(m, who, (base + u) ^ h);
      if (b2 < b || (b2 == b && w2 < who)) { b = b2; who = w2; }
    }
    i = __shfl_sync(m, i, base + who);
    for (int k = 0; k < 3; k++) e[k] = __shfl_sync(m, e[k], base + who);
    if (!(b < 1e8f)) { if constexpr (!TWO) continue; else if (r == 0) continue; }  // (r 0: none at all)
    if constexpr (TWO) {
      if (r > 0) {
        float f;
        int far = surf_far(K, close, 1, u, n, took, r, &f);
        for (int h = n >> 1; h; h >>= 1) {
          const float f2 = __shfl_sync(m, f, (base + u) ^ h);
          const int i2 = __shfl_sync(m, far, (base + u) ^ h);
          if (f2 > f || (f2 == f && i2 < far)) { f = f2; far = i2; }
        }
        if (f > SM(apart, apart)) { i = far; surf_point(o, c_surfs + 3 * (K.seed + i - SURF_FEAT), e); }
        else if (!(b < 1e8f)) { took[r] = took[r - 1]; continue; }
      }
      took[r] = i;
    }
    if (r == u) start = i;
    for (int j = 0; j < SURF_MAXC; j++) {
      const float f[3] = {SA(e[0], -at[j][0]), SA(e[1], -at[j][1]), SA(e[2], -at[j][2])};
      if (s[j] >= 0 && surf_dot(f, f) < SM(apart, apart)) { s[j] = -1; v[j] = 1e9f; }
    }
  }
  if (start >= 0) {
    if constexpr (TWO) d = surf_walk2(G, K, o, start, lim, y);
    else d = surf_walk(G, o, start, lim, y);
    if (d < lim) surf_point(o, y, x); else d = 1e9f;
  }
  if (!__ballot_sync(m, d < 1e8f)) return 0;
  bool drop = !(d < 1e8f);
  for (int r = 0; r < n; r++) {  // walks that ended at one place: the deepest of them
    const float a = __shfl_sync(m, d, base + r), e[3] = {__shfl_sync(m, x[0], base + r), __shfl_sync(m, x[1], base + r), __shfl_sync(m, x[2], base + r)};
    const float f[3] = {SA(e[0], -x[0]), SA(e[1], -x[1]), SA(e[2], -x[2])};
    if (a < 1e8f && r != u && (a < d || (a == d && r < u)) && surf_dot(f, f) < SURF_SAME * SURF_SAME) drop = true;
  }
  if (drop) d = 1e9f;
  if (drop) return 0;
  R e, l[3], g[3];
  surf_contact<TWO>(c, k2, o, y, P, M, q, Rs, &e, l, g);
  if (!(surf_v(e) < lim)) return 0;
  *slot = start; *dist = surf_v(e);
  for (int k = 0; k < 4; k++) sp[k] = y[o.r > 0.f ? 2 + k : k];  // (the point in 4 words: the tape's)
  for (int k = 0; k < 3; k++) { pos[k] = surf_v(l[k]); nrm[k] = surf_v(g[k]); }
  return 1;
}
// all contacts below lim: slots, distances, points, normals (out of the link, world); returns their number
template <class R, bool TWO = false>
__device__ int surf_contacts(surf_c c, int t1, const float* p1, const float* X1, const float* sz1, const float* ps, const float* Rs_,
                             float lim, int* slot, float* dist, float (*pos)[3], float (*nrm)[3], surf_c k2 = -1) {
  R p[3], X[9], q[3], Rs[9], P[3], M[9];
  for (int k = 0; k < 3; k++) { p[k] = R(p1[k]); q[k] = R(ps[k]); }
  for (int k = 0; k < 9; k++) Rs[k] = R(Rs_[k]);
  for (int k = 0; k < (t1 == 3 ? 9 : 3); k++) X[k] = R(X1[k]);
  SurfPose o;
  if constexpr (TWO) surf_pose2(c, k2, p, X, q, Rs, P, M, &o);
  else surf_pose(c, t1, p, X, sz1, q, Rs, P, M, &o);
  int s[SURF_MAXC];
  float v[SURF_MAXC], at[SURF_MAXC][3], y[6], x[3];
  const SurfLink G = c_surf[c];
  if constexpr (TWO) {
    const SurfLink K = c_surf[k2];
    const float apart = fminf(SURF_APART, K.gap);
    unsigned long long close[4][2];
    int took[SURF_MAXC];
    if (!surf_seeds2(G, K, o, lim, 0, 1, s, v, at, close)) return 0;
    for (int r = 0; r < SURF_MAXC; r++) {  // (as surf_lanes)
      int j = 0;
      for (int i = 1; i < SURF_MAXC; i++) if (v[i] < v[j] || (v[i] == v[j] && s[i] >= 0 && s[i] < s[j])) j = i;
      float f = 0.f;
      const int far = r ? surf_far(K, close, 4, 0, 1, took, r, &f) : -1;
      took[r] = f > SM(apart, apart) ? far : v[j] < 1e8f ? s[j] : -1;
      if (took[r] < 0) { for (int i = r; i < SURF_MAXC; i++) took[i] = -1; break; }
      surf_point(o, c_surfs + 3 * (K.seed + took[r] - SURF_FEAT), x);
      for (int i = 0; i < SURF_MAXC; i++) {
        const float e[3] = {SA(x[0], -at[i][0]), SA(x[1], -at[i][1]), SA(x[2], -at[i][2])};
        if (s[i] >= 0 && surf_dot(e, e) < SM(apart, apart)) { s[i] = -1; v[i] = 1e9f; }
      }
    }
    for (int r = 0; r < SURF_MAXC; r++) s[r] = took[r];
  }
  else if (!surf_seeds(G, o, lim, 0, 1, s, v, at)) return 0;
  if (!TWO && t1 == 3) surf_feats(G, o, lim, 0, 1, s, v, at);
  int m = 0;
  for (int j = 0; j < SURF_MAXC; j++) {
    if (s[j] < 0) continue;
    SurfEnd end;
    if constexpr (TWO) end = surf_walk2_from(c, k2, o, s[j], lim);
    else end = surf_walk_from(c, o, s[j], lim);
    if (!(end.d < lim)) continue;
    for (int k = 0; k < 6; k++) y[k] = end.y[k];
    surf_point(o, y, x);
    int same = -1;
    for (int i = 0; i < m; i++) {
      const float e[3] = {SA(x[0], -at[i][0]), SA(x[1], -at[i][1]), SA(x[2], -at[i][2])};
      if (surf_dot(e, e) < SURF_SAME * SURF_SAME) same = i;
    }
    R d, l[3], n[3];
    surf_contact<TWO>(c, k2, o, y, P, M, q, Rs, &d, l, n);
    if (!(surf_v(d) < lim) || (same >= 0 && !(surf_v(d) < dist[same]))) continue;
    const int w = same >= 0 ? same : m++;  // (w <= j: at[w] is read no more as a start)
    slot[w] = s[j]; dist[w] = surf_v(d);
    for (int k = 0; k < 3; k++) { at[w][k] = x[k]; pos[w][k] = surf_v(l[k]); nrm[w][k] = surf_v(n[k]); }
  }
  return m;
}
#define SURF_PAIR(pair) (c_gsurf[PG1(pair)] >= 0 || c_gsurf[PG2(pair)] >= 0)
// two surfaces, or a surface and a fixed box
#define SURF_PAIR2(pair) (SURF_TWO && SURF_PAIR(pair) && (c_gsurf[PG1(pair)] >= 0 || SURF_FLAT_OF(PG1(pair)) >= 0) && (c_gsurf[PG2(pair)] >= 0 || SURF_FLAT_OF(PG2(pair)) >= 0))
#ifndef GSV
#define GSV(g) 0  // (object_size: which of its surfaces the geom has in this world)
#endif
// a surface from its geom's size pointer (-1: another geom)
__device__ __forceinline__ int surf_of(const float* sz) {
  const int g = (int)(sz - c_gsize) / 3;
  return c_gsurf[g] >= 0 ? c_gsurf[g] + GSV(g) : -1;
}
__device__ __forceinline__ int surf_flat(const float* sz) { return SURF_FLAT_OF((int)(sz - c_gsize) / 3); }  // a fixed box's row
// @section pairs
// a pair's parts: the surface that gives the distance (row c, geom g; flats: a fixed box if there is one) and the other shape (geom o;
// with two surfaces its row k, else -1)
struct SurfRole { int c, g, o, k; };
__device__ __forceinline__ SurfRole surf_role(int g1, int g2, bool flats) {
  const int s2 = surf_of(c_gsize + 3 * g2);
  if (s2 >= 0 && !SURF_TWO) return {s2, g2, g1, -1};
  const int s1 = surf_of(c_gsize + 3 * g1);
#if SURF_FLATS
  if (flats && s2 >= 0 && c_gflat[g1] >= 0) return {c_gflat[g1], g1, g2, s2};
  if (flats && s1 >= 0 && c_gflat[g2] >= 0) return {c_gflat[g2], g2, g1, s1};
#endif
  if (s1 >= 0) return {s1, g1, g2, s2};
  return {s2, g2, g1, -1};
}
// capsule-surface or box-surface contacts, or those of two surfaces, into o; the normal from geom 1 to geom 2
__device__ __noinline__ void surf_pair(int g1, const float* p1, const float* q1, int g2, const float* p2, const float* q2, CSink& o) {
  const SurfRole r = surf_role(g1, g2, true);
  const bool first = r.g == g1;
  const int go = r.o, t = c_gtype[go];
  const float *q = first ? q2 : q1, *p = first ? p2 : p1, *ps = first ? p1 : p2, *sz = c_gsize + 3 * go;
  float Rs[9], X[9], dist[SURF_MAXC], pos[SURF_MAXC][3], nrm[SURF_MAXC][3];
  int slot[SURF_MAXC], n;
  quat2mat(first ? q1 : q2, Rs);
  if (t == 2) zaxis_rn(q, X); else quat2mat(q, X);
#if SURF_TWO
  if (r.k >= 0) n = surf_contacts<RF, true>(r.c, t, p, X, sz, ps, Rs, 0.f, slot, dist, pos, nrm, r.k);
  else
#endif
  n = surf_contacts<RF>(r.c, t, p, X, sz, ps, Rs, 0.f, slot, dist, pos, nrm);
  for (int i = 0; i < n; i++) {
    float fr[9];
    if (!first) for (int k = 0; k < 3; k++) nrm[i][k] = -nrm[i][k];
    make_frame(nrm[i], fr);
    add_contact(o, 0, slot[i], dist[i], pos[i], fr);
  }
}
// before a pair is queued: whether surf_beyond keeps it apart; two surfaces also where the plane across the way between their centres does
__device__ __noinline__ bool surf_apart(int g1, const float* p1, const float* q1, int g2, const float* p2, const float* q2) {
  const SurfRole r = surf_role(g1, g2, false);  // (a fixed box: from the surface's side)
  if (r.c < 0) return false;
  const int go = r.o;
  const bool first = r.g == g1, cap = c_gtype[go] == 2;
  const float *ps = first ? p1 : p2, *qs = first ? q1 : q2, *p = first ? p2 : p1, *q = first ? q2 : q1, *sz = c_gsize + 3 * go;
  const float d[3] = {SA(p[0], -ps[0]), SA(p[1], -ps[1]), SA(p[2], -ps[2])};
  float X[9], e[3], x[3];
  if (cap) {
    zaxis_rn(q, X);
    const float u = fminf(fmaxf(-surf_dot(d, X), -sz[1]), sz[1]);
    for (int k = 0; k < 3; k++) e[k] = SF(u, X[k], d[k]);
  } else {
    quat2mat(q, X);
    for (int k = 0; k < 3; k++) e[k] = d[k];
    for (int j = 0; j < 3; j++) {
      const float u = fminf(fmaxf(-SF(d[0], X[j], SF(d[1], X[3 + j], SM(d[2], X[6 + j]))), -sz[j]), sz[j]);
      for (int k = 0; k < 3; k++) e[k] = SF(u, X[3 * k + j], e[k]);
    }
  }
#if SURF_TWO
  float s2 = 0.f;  // how far the other surface reaches towards this one
  if (r.k >= 0) {
    for (int j = 0; j < 3; j++) x[j] = -SF(d[0], X[j], SF(d[1], X[3 + j], SM(d[2], X[6 + j])));
    x[1] = SM(x[1], c_surf[r.k].flip);
    s2 = surf_reach(r.k, x);
  }
#endif
  quat2mat(qs, X);
#if SURF_TWO
  if (r.k >= 0) {
    for (int j = 0; j < 3; j++) x[j] = SF(d[0], X[j], SF(d[1], X[3 + j], SM(d[2], X[6 + j])));
    x[1] = SM(x[1], c_surf[r.c].flip);
    if (surf_dot(d, d) > SA(surf_reach(r.c, x), s2)) return true;
  }
#endif
  for (int j = 0; j < 3; j++) x[j] = SF(e[0], X[j], SF(e[1], X[3 + j], SM(e[2], X[6 + j])));
  x[1] = SM(x[1], c_surf[r.c].flip);
  return surf_beyond(r.c, x, cap ? sz[0] : 0.f);
}
// a pair for k_ccd that SURF_LANES lanes search together: this lane's contact into o, its point into sp
__device__ __noinline__ void surf_ccd(int g1, const float* p1, const float* q1, int g2, const float* p2, const float* q2, CSink& o, float* sp) {
  o.n = 0; o.unsupported = 0;
  const SurfRole r = surf_role(g1, g2, true);
  const bool first = r.g == g1;
  const int go = r.o, t = c_gtype[go];
  const float *q = first ? q2 : q1, *p = first ? p2 : p1, *ps = first ? p1 : p2, *sz = c_gsize + 3 * go;
  float Rs[9], X[9], dist, pos[3], nrm[3], fr[9];
  int slot;
  quat2mat(first ? q1 : q2, Rs);
  if (t == 2) zaxis_rn(q, X); else quat2mat(q, X);
#if SURF_TWO
  if (r.k >= 0) { if (!surf_lanes<RF, true>(r.c, t, p, X, sz, ps, Rs, 0.f, &slot, &dist, pos, nrm, sp, r.k)) return; }
  else
#endif
  if (!surf_lanes<RF>(r.c, t, p, X, sz, ps, Rs, 0.f, &slot, &dist, pos, nrm, sp)) return;
  if (!first) for (int k = 0; k < 3; k++) nrm[k] = -nrm[k];
  make_frame(nrm, fr);
  add_contact(o, 0, slot, dist, pos, fr);
}
// the fused forward's tape: its contacts' points by the same walks again (k_ccd hands the split forward's on)
#ifdef OFF_SPOINT
template <class S>
__device__ __noinline__ void tape_spoint(S& s, float* rec, int lane) {
  for (int c = lane; c < MAXCON; c += 32) {
    const bool on = c < min(s.ncon, MAXCON) && SURF_PAIR(s.con_pair[c]);
    float sp[4] = {0.f, 0.f, 0.f, 0.f};
    if (on) {
      const SurfRole r = surf_role(PG1(s.con_pair[c]), PG2(s.con_pair[c]), true);
      const int go = r.o, t = c_gtype[go];
      float Rs[9], X[9];
      SurfEnd e;
      quat2mat(s.gq[r.g], Rs);
      if (t == 3) quat2mat(s.gq[r.o], X); else zaxis_rn(s.gq[r.o], X);
      RF p[3], A[9], q[3], Q[9], P[3], M[9];
      for (int k = 0; k < 3; k++) { p[k] = RF(s.gx[r.o][k]); q[k] = RF(s.gx[r.g][k]); }
      for (int k = 0; k < 9; k++) Q[k] = RF(Rs[k]);
      for (int k = 0; k < (t == 3 ? 9 : 3); k++) A[k] = RF(X[k]);
      SurfPose o;
#if SURF_TWO
      if (r.k >= 0) {
        surf_pose2(r.c, r.k, p, A, q, Q, P, M, &o);
        e = surf_walk2_from(r.c, r.k, o, s.con_slot[c], 0.f);
      } else
#endif
      {
        surf_pose(r.c, t, p, A, c_gsize + 3 * go, q, Q, P, M, &o);
        e = surf_walk_from(r.c, o, s.con_slot[c], 0.f);
      }
      for (int k = 0; k < 4; k++) sp[k] = e.y[o.r > 0.f ? 2 + k : k];
    }
    for (int k = 0; k < 4; k++) __stcs(rec + OFF_SPOINT + 4 * c + k, sp[k]);
  }
}
#endif
