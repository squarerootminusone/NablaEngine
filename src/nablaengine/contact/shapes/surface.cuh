// @section device
// Smooth surfaces (nablaengine.contact.shapes.surface): the signed distance to a link's skin on a grid that holds the skin and a few
// mm around it, read as a quadratic B-spline, so that distance and normal are continuous. A contact is a point of the other shape
// where that distance is smallest: a point y of a box, or a point c(u) - r e of a capsule's surface (c(u) on its axis, e a direction),
// so also a thick ball needs the grid only next to the skin. It is found from starts, points spread over the skin (seeds) and the
// box's corners and edges, by Newton steps. A contact's slot is the start it was reached from: the adjoint repeats the walk, not the
// search. Every step rounds to nearest, so both passes take the same path.
#define SURF_MAXC 4       // contacts of a pair, at most
#define SURF_DIRS 32      // the map of the skin's reach by direction has SURF_DIRS^2 cells
#ifndef SURF_WALK
#define SURF_WALK 24      // Newton steps, at most
#endif
#define SURF_LANES 4      // lanes that search a pair together, each with one walk (surf_lanes)
#define SURF_FEAT 20      // the starts at a box's 8 corners and 12 edges; then the seeds
#define SURF_SAME 3e-3f   // two contacts closer than this are one (m)
#define SURF_APART 8e-3f  // starts are this far apart (m), or a seed gap where that is less
#define SURF_BEND 5.f     // 1/m: least curvature a Newton step assumes
#define SURF_FLAT 5.f     // 1/m: on flatter skin a contact point slides with the pose as on this one (the adjoint)
#define SURF_CLEAR 0.5f   // the least slope of the distance (1 at the skin, 0 in the middle of a thin part) with a clear way out (the adjoint)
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
__device__ __forceinline__ bool surf_beyond(surf_c c, const float* x, float r) {
  const float n = SA(SA(fabsf(x[0]), fabsf(x[1])), fabsf(x[2])), l = surf_dot(x, x), i = __fdiv_rn(1.f, fmaxf(n, 1e-9f));
  float a = SM(x[0], i), b = SM(x[1], i);
  if (x[2] < 0.f) {
    const float t = a;
    a = copysignf(SA(1.f, -fabsf(b)), a);
    b = copysignf(SA(1.f, -fabsf(t)), b);
  }
  const int u = min((int)SM(SA(a, 1.f), 0.5f * SURF_DIRS), SURF_DIRS - 1), v = min((int)SM(SA(b, 1.f), 0.5f * SURF_DIRS), SURF_DIRS - 1);
  return SF(-r, __fsqrt_rn(l), l) > SM(SM(c_surfr[c_surf[c].reach + u * SURF_DIRS + v], 1e-5f), n);
}
// the 27 grid values around node i, all loaded before the first is used: one wait for memory instead of nine
__device__ __forceinline__ void surf_read(const SurfLink& G, const int* i, float (*q)[3]) {
  const int m = G.at + ((i[0] - 1) * G.ny + i[1] - 1) * G.nz + i[2] - 1;
#pragma unroll
  for (int a = 0; a < 9; a++) {
    const short* p = c_surfg + (m + (a / 3 * G.ny + a % 3) * G.nz);
    q[a][0] = p[0]; q[a][1] = p[1]; q[a][2] = p[2];
  }
}

// (no array below is indexed by a number known only at run time, and no address leaves a function that is not inlined: such
// arrays would live in memory)
__device__ __forceinline__ float surf_pick(const float* a, int i) { return i == 0 ? a[0] : i == 1 ? a[1] : a[2]; }
// distance at x (m, the geom's frame on the left hand), its slope g and second derivatives H: 27 loads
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
  float q[9][3];
  surf_read(G, i, q);
  float v = 0.f, s[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const float dd[3] = {1.f, -2.f, 1.f};
#pragma unroll
  for (int a = 0; a < 3; a++) {
    float y0 = 0.f, y1 = 0.f, y2 = 0.f, z0 = 0.f, z1 = 0.f, u0 = 0.f;  // over y and z: value; d/dy; d2/dy2; d/dz; d2/dydz; d2/dz2
#pragma unroll
    for (int b = 0; b < 3; b++) {
      const float q0 = q[3 * a + b][0], q1 = q[3 * a + b][1], q2 = q[3 * a + b][2];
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
  float q[9][3];
  surf_read(G, i, q);
#pragma unroll
  for (int a = 0; a < 3; a++) {
    float y = 0.f;
#pragma unroll
    for (int b = 0; b < 3; b++) {
      const float* r = q[3 * a + b];
      y = SF(SF(r[0], w[2][0], SF(r[1], w[2][1], SM(r[2], w[2][2]))), w[1][b], y);
    }
    v = SF(y, w[0][a], v);
  }
  return SM(v, G.unit);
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
// what a move of the point costs: the directions it may take in the link (D, at most 3) and the inverse of the second derivatives
// (lo: the least one across a capsule's axis or along a box's free axes, before it is raised)
struct SurfStep { int n, k[3]; float D[3][3], I[3], b[2], s, lo; };
// a box at y: along its free axes (not where the box's side stops the way down); a capsule: along its axis and around it
__device__ __forceinline__ void surf_step(const SurfPose& o, const float* y, const float* g, const float* H, float least, SurfStep* S) {
  float h0[3], h1[3], h2[3];
  S->n = 0; S->s = S->lo = 0.f;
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
    const float r = __fdiv_rn(fmaxf(surf_dot(g, e), 0.2f), o.r);
    S->lo = surf_inv(SA(surf_dot(t, h0), r), SA(surf_dot(w, h1), r), surf_dot(t, h1), fminf(least, SM(0.5f, r)), S->I);
    S->n = 2;
    if (o.b[2] > 1e-6f && !((y[2] >= o.b[2] && q <= 0.f) || (y[2] <= -o.b[2] && q >= 0.f))) {
      for (int k = 0; k < 3; k++) S->D[2][k] = a[k];
      surf_mul(H, a, h2);
      const float b0 = surf_dot(a, h0), b1 = surf_dot(a, h1);
      S->b[0] = SF(S->I[0], b0, SM(S->I[2], b1)); S->b[1] = SF(S->I[2], b0, SM(S->I[1], b1));
      S->s = __fdiv_rn(1.f, fmaxf(SA(surf_dot(a, h2), -SF(b0, S->b[0], SM(b1, S->b[1]))), least));
      S->n = 3;
    }
    return;
  }
  bool to[3];
  for (int k = 0; k < 3; k++) {
    const float a[3] = {o.M[k], o.M[3 + k], o.M[6 + k]}, q = surf_dot(g, a);
    to[k] = !(o.b[k] <= 1e-6f || (y[k] >= o.b[k] && q <= 0.f) || (y[k] <= -o.b[k] && q >= 0.f));
    S->n += to[k];
  }
  S->k[0] = to[0] ? 0 : to[1] ? 1 : 2; S->k[1] = to[0] && to[1] ? 1 : 2; S->k[2] = 2;
  for (int j = 0; j < 3; j++) { S->D[0][j] = surf_pick(o.M + 3 * j, S->k[0]); S->D[1][j] = surf_pick(o.M + 3 * j, S->k[1]); S->D[2][j] = o.M[3 * j + 2]; }
  if (S->n == 1) {
    surf_mul(H, S->D[0], h0);
    S->lo = surf_dot(S->D[0], h0);
    S->I[0] = __fdiv_rn(1.f, fmaxf(S->lo, least)); S->I[1] = S->I[2] = 0.f;
  } else if (S->n == 2) {
    surf_mul(H, S->D[0], h0); surf_mul(H, S->D[1], h1);
    S->lo = surf_inv(surf_dot(S->D[0], h0), surf_dot(S->D[1], h1), surf_dot(S->D[0], h1), least, S->I);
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
// from start s down to a smallest distance (returned), its point in y; gives up where it stays far above lim
__device__ __forceinline__ float surf_walk(const SurfLink& G, const SurfPose& o, int s, float lim, float* y) {
  float z[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, best = 1e9f, x[3], g[3], H[6], most = fminf(1e-2f, G.gap), fall = 0.f;
  surf_start(G, o, s, z);
  for (int k = 0; k < 6; k++) y[k] = z[k];
  for (int it = 0; it < SURF_WALK; it++) {
    surf_point(o, z, x);
    const float v = surf_at(G, x, g, H);
    if (v < best) {
      const bool same = it > 0 && SA(best, -v) < 1e-9f;
      best = v;
      for (int k = 0; k < 6; k++) y[k] = z[k];
      if (same) break;
    } else {  // too far: back to the lowest point of the parabola through both distances and the slope at the first (fall: along the step)
      most = SM(most, 0.5f);
      if (most < 2e-5f) break;
      const float a = fminf(fmaxf(__fdiv_rn(SM(-0.5f, fall), fmaxf(SA(SA(v, -best), -fall), 1e-12f)), 0.1f), 0.6f);
      fall = SM(fall, a);
      for (int k = 0; k < 6; k++) z[k] = SF(a, SA(z[k], -y[k]), y[k]);
      if (o.r > 0.f) {
        const float i = __fdiv_rn(1.f, fmaxf(__fsqrt_rn(surf_dot(z + 3, z + 3)), 1e-9f));
        for (int k = 3; k < 6; k++) z[k] = SM(z[k], i);
      }
      continue;
    }
    if (it == 1 && v > SA(lim, 1e-2f)) break;
    SurfStep S;
    float f[3], t[3] = {0.f, 0.f, 0.f};
    surf_step(o, z, g, H, SURF_BEND, &S);
    if (!S.n) break;
    for (int k = 0; k < 3; k++) f[k] = k < S.n ? surf_dot(g, S.D[k]) : 0.f;
    if (o.r == 0.f && S.n == 3) for (int k = 0; k < 3; k++) t[k] = SM(-4e-3f, f[k]);  // (inside the box)
    else {
      RF F[3], T_[3] = {RF(0.f), RF(0.f), RF(0.f)};
      for (int k = 0; k < 3; k++) F[k] = RF(f[k]);
      surf_solve(o, S, F, T_);
      for (int k = 0; k < 3; k++) t[k] = T_[k].v;
    }
    const float l = surf_dot(t, t), q = l > SM(most, most) ? __fdiv_rn(most, __fsqrt_rn(l)) : 1.f;
    // no contact in reach: still above lim after four times what this step can win (never for the adjoint, its lim is 1e9)
    if (it > 0 && SF(4.f, surf_dot(f, t), v) > SA(lim, 2e-4f)) break;
    const bool last = q == 1.f && surf_dot(f, t) > -4e-9f;  // (it wins less than 2 nm: not looked at again)
    float move = 0.f;
    fall = 0.f;
    if (o.r > 0.f) {
      const float u = fminf(fmaxf(SF(q, t[2], z[2]), -o.b[2]), o.b[2]), w = __fdiv_rn(-q, o.r);
      move = fmaxf(fabsf(SA(u, -z[2])), SM(q, fmaxf(fabsf(t[0]), fabsf(t[1]))));
      fall = SF(SA(u, -z[2]), f[2], SM(q, SF(f[0], t[0], SM(f[1], t[1]))));
      z[2] = u;
      for (int k = 0; k < 3; k++) z[3 + k] = SF(w, SF(S.D[0][k], t[0], SM(S.D[1][k], t[1])), z[3 + k]);
      const float i = __fdiv_rn(1.f, __fsqrt_rn(surf_dot(z + 3, z + 3)));
      for (int k = 3; k < 6; k++) z[k] = SM(z[k], i);
    } else {
      for (int k = 0; k < 3; k++) {
        const int j = S.k[0] == k ? 0 : S.n > 1 && S.k[1] == k ? 1 : S.n > 2 && k == 2 ? 2 : -1;
        if (j < 0) continue;
        const float n = fminf(fmaxf(SF(q, surf_pick(t, j), z[k]), -o.b[k]), o.b[k]);
        move = fmaxf(move, fabsf(SA(n, -z[k])));
        fall = SF(SA(n, -z[k]), surf_pick(f, j), fall);
        z[k] = n;
      }
    }
    if (last) for (int k = 0; k < 6; k++) y[k] = z[k];
    if (last || move < 1e-6f) break;
  }
  return best;
}
__device__ __noinline__ float surf_walk_from(surf_c c, SurfPose o, int s, float lim, float* y) {
  const SurfLink G = c_surf[c];
  float z[6];
  const float d = surf_walk(G, o, s, lim, z);
  for (int k = 0; k < 6; k++) y[k] = z[k];
  return d;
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
// how the point x, the slope n there and the distance move with the pose (the adjoint; nothing in the forward pass): the point slides
// along the other shape's surface as the smallest distance does
__device__ __forceinline__ void surf_slide(const SurfPose&, const float*, const float*, const float*, const RF*, const RF*, RF*, RF*, RF*) {}
template <class D>  // (dual numbers)
__device__ __forceinline__ void surf_slide(const SurfPose& o, const float* y, const float* g, const float* H, const D* P, const D* M, D* x, D* n, D* d) {
  float u[3], h[3], t[3], f[3];
  for (int i = 0; i < 3; i++) u[i] = P[i].d + M[3 * i].d * y[0] + M[3 * i + 1].d * y[1] + M[3 * i + 2].d * y[2];
  d->d = g[0] * u[0] + g[1] * u[1] + g[2] * u[2];
  if (surf_dot(g, g) < SURF_CLEAR * SURF_CLEAR) {  // no clear way out: the point goes with the other shape, the direction stays
    for (int k = 0; k < 3; k++) { x[k].d = u[k]; n[k].d = 0.f; }
    return;
  }
  SurfStep S;
  surf_step(o, y, g, H, SURF_FLAT, &S);
  if (o.r > 0.f && S.n == 3 && S.s * SURF_FLAT > 0.999f) S.n = 2;  // (too flat along the axis, given the way around it)
  if (S.n && S.lo >= 0.f && !(o.r == 0.f && S.n == 3)) {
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
    for (int j = 0; j < S.n; j++) for (int k = 0; k < 3; k++) u[k] += S.D[j][k] * T_[j].d;
  }
  surf_mul(H, u, t);
  for (int k = 0; k < 3; k++) { x[k].d = u[k]; n[k].d = t[k]; }
}
// the contact at y: distance, point (half way between the two surfaces) and direction out of the link, in the world
template <class T>
__device__ __forceinline__ void surf_contact(surf_c c, const SurfPose& o, const float* y, const T* P, const T* M, const T* ps, const T* Rs, T* dist, T* pos, T* nrm) {
  float xv[3], g[3], H[6];
  surf_point(o, y, xv);
  const SurfLink G = c_surf[c];
  T d = T(surf_at(G, xv, g, H)), x[3], n[3], l[3];
  for (int k = 0; k < 3; k++) { x[k] = T(xv[k]); n[k] = T(g[k]); }
  surf_slide(o, y, g, H, P, M, x, n, &d);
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
template <class T, class R>
__device__ int surf_slot(surf_c c, int t1, int slot, const T* p1, const T* X1, const float* sz1, const T* ps, const T* Rs, T* dist, T* pos, T* nrm) {
  T P[3], M[9];
  SurfPose o;
  float y[6];
  surf_pose(c, t1, p1, X1, sz1, ps, Rs, P, M, &o);
  if (slot >> 8) {
    const float* q = g_surfy + (size_t)((slot >> 8) - 1) * SURF_RW;
    if (o.r > 0.f) { y[0] = y[1] = 0.f; for (int k = 0; k < 4; k++) y[2 + k] = q[k]; }
    else for (int k = 0; k < 6; k++) y[k] = k < 3 ? q[k] : 0.f;
  } else {
    volatile float z[6];  // (nvcc 12.9 takes y[0] and y[1] for undefined after the call, and their products for NaN)
    surf_walk_from(c, o, slot, 1e9f, (float*)z);
    for (int k = 0; k < 6; k++) y[k] = z[k];
  }
  surf_contact(c, o, y, P, M, ps, Rs, dist, pos, nrm);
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
template <class R>
__device__ int surf_lanes(surf_c c, int t1, const float* p1, const float* X1, const float* sz1, const float* ps, const float* Rs_,
                          float lim, int* slot, float* dist, float* pos, float* nrm, float* sp) {
  R p[3], X[9], q[3], Rs[9], P[3], M[9];
  for (int k = 0; k < 3; k++) { p[k] = R(p1[k]); q[k] = R(ps[k]); }
  for (int k = 0; k < 9; k++) Rs[k] = R(Rs_[k]);
  for (int k = 0; k < (t1 == 3 ? 9 : 3); k++) X[k] = R(X1[k]);
  SurfPose o;
  surf_pose(c, t1, p, X, sz1, q, Rs, P, M, &o);
  const int n = SURF_LANES, u = threadIdx.x & (n - 1), base = (threadIdx.x & 31) - u;
  const unsigned m = ((1u << n) - 1u) << base;
  const SurfLink G = c_surf[c];
  const float apart = fminf(SURF_APART, G.gap);
  int s[SURF_MAXC], start = -1;
  float v[SURF_MAXC], at[SURF_MAXC][3], y[6], x[3] = {0.f, 0.f, 0.f}, d = 1e9f;
  // (a contact has a seed in reach, else there is nothing to look for)
  if (!__ballot_sync(m, surf_seeds(G, o, lim, u, n, s, v, at))) return 0;
  if (t1 == 3) surf_feats(G, o, lim, u, n, s, v, at);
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
    if (!(b < 1e8f)) continue;
    if (r == u) start = i;
    for (int j = 0; j < SURF_MAXC; j++) {
      const float f[3] = {SA(e[0], -at[j][0]), SA(e[1], -at[j][1]), SA(e[2], -at[j][2])};
      if (s[j] >= 0 && surf_dot(f, f) < SM(apart, apart)) { s[j] = -1; v[j] = 1e9f; }
    }
  }
  if (start >= 0) {
    d = surf_walk(G, o, start, lim, y);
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
  surf_contact(c, o, y, P, M, q, Rs, &e, l, g);
  if (!(surf_v(e) < lim)) return 0;
  *slot = start; *dist = surf_v(e);
  for (int k = 0; k < 4; k++) sp[k] = y[o.r > 0.f ? 2 + k : k];  // (the point in 4 words: the tape's)
  for (int k = 0; k < 3; k++) { pos[k] = surf_v(l[k]); nrm[k] = surf_v(g[k]); }
  return 1;
}
// all contacts below lim: slots, distances, points, normals (out of the link, world); returns their number
template <class R>
__device__ int surf_contacts(surf_c c, int t1, const float* p1, const float* X1, const float* sz1, const float* ps, const float* Rs_,
                             float lim, int* slot, float* dist, float (*pos)[3], float (*nrm)[3]) {
  R p[3], X[9], q[3], Rs[9], P[3], M[9];
  for (int k = 0; k < 3; k++) { p[k] = R(p1[k]); q[k] = R(ps[k]); }
  for (int k = 0; k < 9; k++) Rs[k] = R(Rs_[k]);
  for (int k = 0; k < (t1 == 3 ? 9 : 3); k++) X[k] = R(X1[k]);
  SurfPose o;
  surf_pose(c, t1, p, X, sz1, q, Rs, P, M, &o);
  int s[SURF_MAXC];
  float v[SURF_MAXC], at[SURF_MAXC][3], y[6], x[3];
  const SurfLink G = c_surf[c];
  if (!surf_seeds(G, o, lim, 0, 1, s, v, at)) return 0;
  if (t1 == 3) surf_feats(G, o, lim, 0, 1, s, v, at);
  int m = 0;
  for (int j = 0; j < SURF_MAXC; j++) {
    if (s[j] < 0 || !(surf_walk_from(c, o, s[j], lim, y) < lim)) continue;
    surf_point(o, y, x);
    int same = -1;
    for (int i = 0; i < m; i++) {
      const float e[3] = {SA(x[0], -at[i][0]), SA(x[1], -at[i][1]), SA(x[2], -at[i][2])};
      if (surf_dot(e, e) < SURF_SAME * SURF_SAME) same = i;
    }
    R d, l[3], n[3];
    surf_contact(c, o, y, P, M, q, Rs, &d, l, n);
    if (!(surf_v(d) < lim) || (same >= 0 && !(surf_v(d) < dist[same]))) continue;
    const int w = same >= 0 ? same : m++;  // (w <= j: at[w] is read no more as a start)
    slot[w] = s[j]; dist[w] = surf_v(d);
    for (int k = 0; k < 3; k++) { at[w][k] = x[k]; pos[w][k] = surf_v(l[k]); nrm[w][k] = surf_v(n[k]); }
  }
  return m;
}
#define SURF_PAIR(pair) (c_gsurf[PG1(pair)] >= 0 || c_gsurf[PG2(pair)] >= 0)
// a surface from its geom's size pointer (-1: another geom; object_size's pointers are not in c_gsize)
__device__ __forceinline__ int surf_of(const float* sz) {
  const long long k = sz - &c_gsize[0];
  return k >= 0 && k < 3 * NGEOMC ? c_gsurf[(int)k / 3] : -1;
}
// @section pairs
// capsule-surface (t1 2) or box-surface contacts into o; the normal from geom 1 to geom 2
__device__ __noinline__ void surf_pair(int sc, bool first, int t1, const float* p1, const float* q1, const float* sz1,
                                       const float* ps, const float* qs, CSink& o) {
  float Rs[9], X[9], dist[SURF_MAXC], pos[SURF_MAXC][3], nrm[SURF_MAXC][3];
  int slot[SURF_MAXC];
  quat2mat(qs, Rs);
  if (t1 == 2) zaxis_rn(q1, X); else quat2mat(q1, X);
  const int n = surf_contacts<RF>(sc, t1, p1, X, sz1, ps, Rs, 0.f, slot, dist, pos, nrm);
  for (int i = 0; i < n; i++) {
    float fr[9];
    if (!first) for (int k = 0; k < 3; k++) nrm[i][k] = -nrm[i][k];
    make_frame(nrm[i], fr);
    add_contact(o, 0, slot[i], dist[i], pos[i], fr);
  }
}
// before a pair is queued: whether surf_beyond keeps it apart
__device__ __noinline__ bool surf_apart(int g1, int t1, const float* p1, const float* q1, int g2, const float* p2, const float* q2) {
  const int s2 = surf_of(c_gsize + 3 * g2), sc = s2 >= 0 ? s2 : surf_of(c_gsize + 3 * g1);
  if (sc < 0) return false;
  const float *ps = s2 >= 0 ? p2 : p1, *qs = s2 >= 0 ? q2 : q1, *p = s2 >= 0 ? p1 : p2, *q = s2 >= 0 ? q1 : q2, *sz = s2 >= 0 ? c_gsize + 3 * g1 : c_gsize + 3 * g2;
  const bool cap = s2 >= 0 && t1 == 2;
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
  quat2mat(qs, X);
  for (int j = 0; j < 3; j++) x[j] = SF(e[0], X[j], SF(e[1], X[3 + j], SM(e[2], X[6 + j])));
  x[1] = SM(x[1], c_surf[sc].flip);
  return surf_beyond(sc, x, cap ? sz[0] : 0.f);
}
// a pair for k_ccd that SURF_LANES lanes search together: this lane's contact into o, its point into sp
__device__ __noinline__ void surf_ccd(int g1, int t1, const float* p1, const float* q1, int g2, const float* p2,
                                      const float* q2, CSink& o, float* sp) {
  o.n = 0; o.unsupported = 0;
  const int s2 = surf_of(c_gsize + 3 * g2), sc = s2 >= 0 ? s2 : surf_of(c_gsize + 3 * g1);
  const float *ps = s2 >= 0 ? p2 : p1, *qs = s2 >= 0 ? q2 : q1, *p = s2 >= 0 ? p1 : p2, *q = s2 >= 0 ? q1 : q2, *sz = s2 >= 0 ? c_gsize + 3 * g1 : c_gsize + 3 * g2;
  const int t = s2 >= 0 ? t1 : 3;
  float Rs[9], X[9], dist, pos[3], nrm[3], fr[9];
  int slot;
  quat2mat(qs, Rs);
  if (t == 2) zaxis_rn(q, X); else quat2mat(q, X);
  if (!surf_lanes<RF>(sc, t, p, X, sz, ps, Rs, 0.f, &slot, &dist, pos, nrm, sp)) return;
  if (s2 >= 0) for (int k = 0; k < 3; k++) nrm[k] = -nrm[k];
  make_frame(nrm, fr);
  add_contact(o, 0, slot, dist, pos, fr);
}
// the fused forward's tape: its contacts' points by the same walks again (k_ccd hands the split forward's on)
#ifdef OFF_SPOINT
template <class S>
__device__ __noinline__ void tape_spoint(S& s, float* rec, int lane) {
  for (int c = lane; c < MAXCON; c += 32) {
    const int pair = c < min(s.ncon, MAXCON) ? s.con_pair[c] : 0, g1 = PG1(pair), g2 = PG2(pair);
    const int s2 = surf_of(c_gsize + 3 * g2), sc = c < min(s.ncon, MAXCON) ? (s2 >= 0 ? s2 : surf_of(c_gsize + 3 * g1)) : -1;
    float sp[4] = {0.f, 0.f, 0.f, 0.f};
    if (sc >= 0) {
      const int gs = s2 >= 0 ? g2 : g1, go = s2 >= 0 ? g1 : g2, t = c_gtype[go];
      float Rs[9], X[9], y[6];
      quat2mat(s.gq[gs], Rs);
      if (t == 3) quat2mat(s.gq[go], X); else zaxis_rn(s.gq[go], X);
      RF p[3], A[9], q[3], Q[9], P[3], M[9];
      for (int k = 0; k < 3; k++) { p[k] = RF(s.gx[go][k]); q[k] = RF(s.gx[gs][k]); }
      for (int k = 0; k < 9; k++) Q[k] = RF(Rs[k]);
      for (int k = 0; k < (t == 3 ? 9 : 3); k++) A[k] = RF(X[k]);
      SurfPose o;
      surf_pose(sc, t, p, A, s2 >= 0 ? c_gsize + 3 * g1 : c_gsize + 3 * g2, q, Q, P, M, &o);
      surf_walk_from(sc, o, s.con_slot[c], 0.f, y);
      for (int k = 0; k < 4; k++) sp[k] = y[o.r > 0.f ? 2 + k : k];
    }
    for (int k = 0; k < 4; k++) __stcs(rec + OFF_SPOINT + 4 * c + k, sp[k]);
  }
}
#endif
