// The engine's smooth-surface contacts (contact/shapes/surface.cuh) as a collision function of MuJoCo C, in double precision:
// hoi/surfaces.py writes TAB (the model's tables and the engine's own device text) and compiles this file against it.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#define float double
#define fabsf fabs
#define fminf fmin
#define fmaxf fmax
#define sqrtf sqrt
#define copysignf copysign
#define floorf floor
using std::max; using std::min;
#define __device__
#define __forceinline__ inline
#define __noinline__
#define __align__(n) __attribute__((aligned(n)))
#define DKC static const
#define DK_T_MATH_SCALAR
#define DK_CONTACT_ROLL 0
template <class T> struct dk_roll { static const int n = 0; };
inline void rotmore_of(int, float* r) { for (int k = 0; k < 9; k++) r[k] = 0.; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return sqrt(a); }
inline float __fmaf(float a, float b, float c) { return a * b + c; }
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline float t_fabs(float a) { return fabs(a); }
inline float t_sqrt(float a) { return sqrt(a); }
inline float t_fmin(float a, float b) { return fmin(a, b); }
inline float t_fmax(float a, float b) { return fmax(a, b); }
inline float t_copysign(float a, float b) { return copysign(a, b); }
static struct { unsigned x; } threadIdx;
inline unsigned __ballot_sync(unsigned, bool p) { return p; }
template <class T> inline T __shfl_sync(unsigned, T v, int) { return v; }
struct alignas(16) uint4 { unsigned x, y, z, w; };
inline unsigned __funnelshift_r(unsigned l, unsigned h, int n) { return (unsigned)((((unsigned long long)h << 32) | l) >> (n & 31)); }
inline int __ffsll(long long a) { return __builtin_ffsll(a); }
static float c_gsize[3 * 1024];
#include TAB
#undef float
static mjfCollision old_box, old_capsule;
// surf_lanes with its lanes one after the other: the same starts, walks and rule for walks that end at one place, so that both
// simulators look for a pair's contacts from the same points (surf_contacts, the engine's one-lane version, can pick others)
template <bool TWO>
static int crew(int c, int k2, int t1, const double* p, const double* X, const double* sz, const double* q, const double* Rs, double lim,
                double* dist, double (*pos)[3], double (*nrm)[3]) {
  const int n = SURF_LANES;
  double P[3], M[9], Xc[9], v[n][SURF_MAXC], at[n][SURF_MAXC][3], y[n][6], x[n][3], d[n];
  for (int k = 0; k < (t1 == 3 ? 9 : 3); k++) Xc[k] = X[k];
  SurfPose o;
  if constexpr (TWO) surf_pose2(c, k2, p, Xc, q, Rs, P, M, &o);
  else surf_pose(c, t1, p, Xc, sz, q, Rs, P, M, &o);
  const SurfLink G = c_surf[c], K = c_surf[TWO ? k2 : c];
  const double apart = fmin(SURF_APART, K.gap);
  int s[n][SURF_MAXC], start[n], took[n];
  unsigned long long close[n][1][2];
  bool any = false;
  for (int u = 0; u < n; u++) {
    start[u] = -1;
    if constexpr (TWO) any |= surf_seeds2(G, K, o, lim, u, n, s[u], v[u], at[u], close[u]);
    else any |= surf_seeds(G, o, lim, u, n, s[u], v[u], at[u]);
  }
  if (!any) return 0;
  if (!TWO && t1 == 3) for (int u = 0; u < n; u++) surf_feats(G, o, lim, u, n, s[u], v[u], at[u]);
  for (int r = 0; r < n; r++) {
    int w = 0, j = 0;
    for (int u = 0; u < n; u++) for (int i = 0; i < SURF_MAXC; i++) if (v[u][i] < v[w][j]) { w = u; j = i; }
    const double b = v[w][j];
    int i = s[w][j];
    double e[3] = {at[w][j][0], at[w][j][1], at[w][j][2]};
    if (!(b < 1e8) && (!TWO || r == 0)) continue;
    if constexpr (TWO) {
      if (r > 0) {
        double f = -1.;
        int far = -1;
        for (int u = 0; u < n; u++) {
          double f2;
          const int i2 = surf_far(K, close[u], 1, u, n, took, r, &f2);
          if (f2 > f || (f2 == f && i2 < far)) { f = f2; far = i2; }
        }
        if (f > apart * apart) { i = far; surf_point(o, c_surfs + 3 * (K.seed + i - SURF_FEAT), e); }
        else if (!(b < 1e8)) { took[r] = took[r - 1]; continue; }
      }
      took[r] = i;
    }
    start[r] = i;
    for (int u = 0; u < n; u++)
      for (int a = 0; a < SURF_MAXC; a++) {
        const double f[3] = {e[0] - at[u][a][0], e[1] - at[u][a][1], e[2] - at[u][a][2]};
        if (s[u][a] >= 0 && surf_dot(f, f) < apart * apart) { s[u][a] = -1; v[u][a] = 1e9; }
      }
  }
  for (int r = 0; r < n; r++) {
    d[r] = 1e9;
    for (int k = 0; k < 3; k++) x[r][k] = 0.;
    if (start[r] < 0) continue;
    if constexpr (TWO) d[r] = surf_walk2(G, K, o, start[r], lim, y[r]);
    else d[r] = surf_walk(G, o, start[r], lim, y[r]);
    if (d[r] < lim) surf_point(o, y[r], x[r]); else d[r] = 1e9;
  }
  int m = 0;
  for (int u = 0; u < n; u++) {
    bool drop = !(d[u] < 1e8);
    for (int r = 0; r < n; r++) {
      const double f[3] = {x[r][0] - x[u][0], x[r][1] - x[u][1], x[r][2] - x[u][2]};
      if (d[r] < 1e8 && r != u && (d[r] < d[u] || (d[r] == d[u] && r < u)) && surf_dot(f, f) < SURF_SAME * SURF_SAME) drop = true;
    }
    if (drop) continue;
    RF e, l[3], g[3], P_[3], M_[9], q_[3], Rs_[9];
    for (int k = 0; k < 3; k++) { P_[k] = RF(P[k]); q_[k] = RF(q[k]); }
    for (int k = 0; k < 9; k++) { M_[k] = RF(M[k]); Rs_[k] = RF(Rs[k]); }
    surf_contact<TWO>(c, k2, o, y[u], P_, M_, q_, Rs_, &e, l, g);
    if (!(surf_v(e) < lim)) continue;
    dist[m] = surf_v(e);
    for (int k = 0; k < 3; k++) { pos[m][k] = surf_v(l[k]); nrm[m][k] = surf_v(g[k]); }
    m++;
  }
  return m;
}
static int hook(const mjModel* m, mjData* d, mjPreContact* con, int g1, int g2, mjtNum margin) {
  int c, k = -1, g = g1, o = g2;   // as surf_role: the shape that gives the distance (c, g) and the other one (o; k if a surface)
  const int s1 = c_gsurf[g1], s2 = c_gsurf[g2];
  if (s1 < 0 && s2 < 0) return (m->geom_type[g1] == mjGEOM_BOX ? old_box : old_capsule)(m, d, con, g1, g2, margin);
  if (s2 >= 0 && SURF_FLAT_OF(g1) >= 0) { c = SURF_FLAT_OF(g1); k = s2; }
  else if (s1 >= 0 && SURF_FLAT_OF(g2) >= 0) { c = SURF_FLAT_OF(g2); k = s1; g = g2; o = g1; }
  else if (s1 >= 0) { c = s1; k = s2; }
  else { c = s2; g = g2; o = g1; }
  const int t = m->geom_type[o] == mjGEOM_CAPSULE ? 2 : 3;
  const mjtNum *R = d->geom_xmat + 9 * o, *x = d->geom_xpos + 3 * o;
  const double axis[3] = {R[2], R[5], R[8]};
  double dist[SURF_MAXC], pos[SURF_MAXC][3], nrm[SURF_MAXC][3];
  const double* X = t == 2 ? axis : R;
  const int n = (k >= 0 ? crew<true> : crew<false>)(c, k, t, x, X, m->geom_size + 3 * o, d->geom_xpos + 3 * g, d->geom_xmat + 9 * g, 0., dist, pos, nrm);
  for (int i = 0; i < n; i++) {
    con[i].dist = dist[i];
    for (int j = 0; j < 3; j++) { con[i].pos[j] = pos[i][j]; con[i].normal[j] = g == g1 ? nrm[i][j] : -nrm[i][j]; con[i].tangent[j] = 0; }
  }
  return n;
}
extern "C" void surfaces_install(mjfCollision* table) {   // table: MuJoCo's mjCOLLISIONFUNC
  mjfCollision &b = table[mjGEOM_BOX * mjNGEOMTYPES + mjGEOM_BOX], &c = table[mjGEOM_CAPSULE * mjNGEOMTYPES + mjGEOM_BOX];
  if (b == hook) return;
  old_box = b; old_capsule = c; b = c = hook;
}
