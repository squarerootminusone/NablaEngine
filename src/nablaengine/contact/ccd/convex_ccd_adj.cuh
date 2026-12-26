// @section pairs
namespace cycr {
using Impl = CyCcd<RF, (bool)CY_DOUBLE_TOL, false, false>;
using CGeom = Impl::CGeom;
using Sink = Impl::Sink;
__device__ __forceinline__ void cy_pair(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) { Impl::cy_pair(g1, g2, o, rec, use); }
}  // namespace cycr

namespace cycd {
#ifdef CY_DUAL64
using Impl = CyCcd<DN, true, true, true>;  // (DN over double: cycb's search)
#elif CY_NT > 1
using Impl = CyCcd<DN, (bool)CY_DOUBLE_TOL, true, true>;
#else
using Impl = CyCcd<D1, (bool)CY_DOUBLE_TOL, true, false>;
#endif
using CGeom = Impl::CGeom;
using Sink = Impl::Sink;
using Polytope = Impl::Polytope;
using CyBuf = Impl::CyBuf;
__device__ __forceinline__ void cy_pair(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) { Impl::cy_pair(g1, g2, o, rec, use); }
}  // namespace cycd

#if CY_HAS_DOUBLE
namespace cycb {
using Impl = CyCcd<double, true, false, false>;
using CGeom = Impl::CGeom;
using Sink = Impl::Sink;
__device__ __forceinline__ void cy_pair(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) { Impl::cy_pair(g1, g2, o, rec, use); }
}  // namespace cycb
#endif

#define CY_WS_SLOT_BYTES ((((sizeof(cycd::Polytope) + 255) & ~(size_t)255) + sizeof(cycd::CyBuf) + 255) & ~(size_t)255)

#ifndef CSINK_DEFINED
#define CSINK_DEFINED
#define SINK_MAX 8
struct CSink {
  int n, unsupported;
  int slot[SINK_MAX];
  float dist[SINK_MAX], pos[SINK_MAX][3], fr[SINK_MAX][9];
};
#endif

template <class R>
__device__ __forceinline__ void cyc_geom(int t, const float* p, const float* M, const float* s, R* P, R* Q, R* S) {
  for (int k = 0; k < 3; k++) { P[k] = R(p[k]); S[k] = R(s[k]); }
  for (int k = 0; k < 9; k++) Q[k] = R(M[k]);
}
#if CY_HAS_MESH
#define CY_MESH(g) c_gmesh[g]
#else
#define CY_MESH(g) -1
#endif
template <class NS_GEOM, class R>
__device__ __forceinline__ NS_GEOM cyc_cgeom(int t, int gi, const R* P, const R* Q, const R* S) {
  NS_GEOM c;
  c.mesh = t == 6 ? CY_MESH(gi) : -1;
  c.pos.x = P[0]; c.pos.y = P[1]; c.pos.z = P[2];
  for (int k = 0; k < 9; k++) c.R[k] = Q[k];
  c.size.x = S[0]; c.size.y = S[1]; c.size.z = S[2];
  c.type = t;
  c.index = -1;
#if CY_HAS_MARGIN
  c.gid = gi;
  c.margin = R(0.f);
#endif
  return c;
}

__device__ __noinline__ void cyc_pair_x(int t1, int g1, const float* p1, const float* q1, const float* s1, int t2,
                                        int g2, const float* p2, const float* q2, const float* s2, CSink& o,
                                        CyRec* rec, bool use) {
  float R1[9], R2[9];
  quat2mat(q1, R1);
  quat2mat(q2, R2);
  RF P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
  cyc_geom<RF>(t1, p1, R1, s1, P1, Q1, S1);
  cyc_geom<RF>(t2, p2, R2, s2, P2, Q2, S2);
  cycr::Sink d;
  cycr::cy_pair(cyc_cgeom<cycr::CGeom, RF>(t1, g1, P1, Q1, S1), cyc_cgeom<cycr::CGeom, RF>(t2, g2, P2, Q2, S2), d, rec,
                use);
  o.n = d.n; o.unsupported = d.unsupported;
  for (int i = 0; i < d.n; i++) {
    o.slot[i] = d.slot[i]; o.dist[i] = d.dist[i].v;
    for (int k = 0; k < 3; k++) o.pos[i][k] = d.pos[i][k].v;
    for (int k = 0; k < 9; k++) o.fr[i][k] = d.fr[i][k].v;
  }
}
__device__ __forceinline__ void cyc_pair_r(int t1, int g1, const float* p1, const float* q1, const float* s1, int t2,
                                           int g2, const float* p2, const float* q2, const float* s2, CSink& o) {
  cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, nullptr, false);
}

#if CY_HAS_DOUBLE
__device__ __noinline__ void cyc_pair_xb(int t1, int g1, const float* p1, const float* q1, const float* s1, int t2,
                                         int g2, const float* p2, const float* q2, const float* s2, CSink& o,
                                         CyRec* rec, bool use) {
  float R1[9], R2[9];
  quat2mat(q1, R1);
  quat2mat(q2, R2);
  double P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
  cyc_geom<double>(t1, p1, R1, s1, P1, Q1, S1);
  cyc_geom<double>(t2, p2, R2, s2, P2, Q2, S2);
  cycb::Sink d;
  cycb::cy_pair(cyc_cgeom<cycb::CGeom, double>(t1, g1, P1, Q1, S1), cyc_cgeom<cycb::CGeom, double>(t2, g2, P2, Q2, S2),
                d, rec, use);
  o.n = d.n; o.unsupported = d.unsupported;
  for (int i = 0; i < d.n; i++) {
    o.slot[i] = d.slot[i]; o.dist[i] = (float)d.dist[i];
    for (int k = 0; k < 3; k++) o.pos[i][k] = (float)d.pos[i][k];
    for (int k = 0; k < 9; k++) o.fr[i][k] = (float)d.fr[i][k];
  }
}
__device__ __forceinline__ void cyc_pair_b(int t1, int g1, const float* p1, const float* q1, const float* s1, int t2,
                                           int g2, const float* p2, const float* q2, const float* s2, CSink& o) {
  cyc_pair_xb(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, nullptr, false);
}
#endif
// @section adj
#if defined(CY_FLAT_ADJ) || defined(CY_HELD_MESH)
// (convex_ccd.flat_head) contacts whose points stay on one of the geoms in the derivative: the normal turns with the
// other geom, and the distance follows from both (the envelope theorem: exact). Two cases:
// CY_FLAT_ADJ: a cylinder standing on its flat end on a box face, tilted less than CY_FLAT_ADJ rad: the search ends on
// arbitrary points of the rim, whose derivative is ill-conditioned. The points stay on the cylinder, without its spin.
// CY_HELD_MESH: a mesh against a box or a mesh where the normal is a face normal of one of them. The points stay on the
// other, which is the exact derivative of a corner or an edge on a face: one search without duals.
__device__ __forceinline__ bool cyf_types(int t1, int t2) {
#ifdef CY_FLAT_ADJ
  if ((t1 == 5 && t2 == 3) || (t1 == 3 && t2 == 5)) return true;
#endif
#ifdef CY_HELD_MESH
  if ((t1 == 6 && (t2 == 6 || t2 == 3)) || (t1 == 3 && t2 == 6)) return true;
#endif
  return false;
}
#ifdef CY_HELD_MESH
// whether sign * n is a face normal of geom g (type t: 3 box, 6 mesh)
__device__ __forceinline__ bool cyf_face(int t, int g, const float* R, const float* n, float sign) {
  float u[3];
  for (int k = 0; k < 3; k++) u[k] = sign * (n[0] * R[k] + n[1] * R[3 + k] + n[2] * R[6 + k]);
  if (t != 6) return fmaxf(fabsf(u[0]), fmaxf(fabsf(u[1]), fabsf(u[2]))) > 0.999999f;
  const int a = c_mpadr[CY_MESH(g)], b = a + c_mpnum[CY_MESH(g)];
  for (int q = a; q < b; q++) if (dot3(u, c_mpnorm + 3 * q) > 0.999999f) return true;
  return false;
}
#endif
// The geom that holds the points (0: geom 1, 1: geom 2), -1 where the rule does not apply; n the normal from geom 1 to 2.
__device__ __forceinline__ int cyf_held(int t1, int g1, const float* R1, int t2, int g2, const float* R2, const float* n) {
  if (!cyf_types(t1, t2)) return -1;
#ifdef CY_HELD_MESH
  if (t1 == 6 || t2 == 6) return cyf_face(t1, g1, R1, n, 1.f) ? 1 : cyf_face(t2, g2, R2, n, -1.f) ? 0 : -1;
#endif
#ifdef CY_FLAT_ADJ
  const int c = t1 == 5 ? 0 : 1;
  const float *C = c ? R2 : R1, *B = c ? R1 : R2;
  float face = 0.f;
  for (int k = 0; k < 3; k++) face = fmaxf(face, fabsf(n[0] * B[k] + n[1] * B[3 + k] + n[2] * B[6 + k]));
  const float an = fabsf(n[0] * C[2] + n[1] * C[5] + n[2] * C[8]);
  return face > 0.9999f && an > 1.f - 0.5f * CY_FLAT_ADJ * CY_FLAT_ADJ ? c : -1;
#else
  return -1;
#endif
}
// the contact's (distance, point, normal) along pose direction j (geom j / 6: 3 translations, 3 rotations); round: the
// holding geom c is a cylinder, whose spin does not move the points
__device__ __forceinline__ void cyf_tangent(int c, bool round, const float* p1, const float* R1, const float* p2,
                                            const float* R2, float dist, const float* pos, const float* n, int j,
                                            float* dd, float* dp, float* dn) {
  const int g = j / 6, jj = j % 6;
  const float *C = c ? R2 : R1, *pc = c ? p2 : p1, *pg = g ? p2 : p1;
  const float ax[3] = {C[2], C[5], C[8]};
  float e[3] = {0.f, 0.f, 0.f}, w[3], v[3], x[3], q[3] = {0.f, 0.f, 0.f};
  e[jj % 3] = 1.f;
  for (int k = 0; k < 3; k++) {
    w[k] = pos[k] + (g ? 0.5f : -0.5f) * dist * n[k] - pg[k];  // geom g's surface point
    x[k] = pos[k] + (c ? 0.5f : -0.5f) * dist * n[k] - pc[k];  // the holding geom's
    dn[k] = 0.f;
  }
  if (jj < 3) for (int k = 0; k < 3; k++) v[k] = e[k];
  else cross(e, w, v);
  *dd = (g ? 1.f : -1.f) * dot3(n, v);
  if (g == c) {
    const float s = round ? dot3(e, ax) : 0.f;
    float o[3];
    for (int k = 0; k < 3; k++) o[k] = e[k] - s * ax[k];
    if (jj < 3) for (int k = 0; k < 3; k++) q[k] = e[k];
    else cross(o, x, q);
  } else if (jj >= 3) {
    cross(e, n, dn);
  }
  for (int k = 0; k < 3; k++) dp[k] = q[k] + (c ? -0.5f : 0.5f) * (*dd * n[k] + dist * dn[k]);
}
// the pair's contacts by the forward's own search (its precision: a single precision replay lands on other points of the
// rim), with the rule's tangents along directions j0 .. j0 + CY_NT - 1; false, d untouched, where the rule does not apply
#if CY_NT > 1
#define CYF_T DN
#define CYF_D(x, k) DN_D(x, k)
#else
#define CYF_T D1
#define CYF_D(x, k) ((x).d)
#endif
#if CY_HAS_DOUBLE
#define CYF_PAIR cyc_pair_b
#else
#define CYF_PAIR cyc_pair_r
#endif
__device__ __noinline__ bool cyf_pair(int t1, int g1, const float* p1, const float* q1, const float* s1, int t2, int g2,
                                      const float* p2, const float* q2, const float* s2, int j0, cycd::Sink& d) {
  if (!cyf_types(t1, t2)) return false;
  CSink o;
  CYF_PAIR(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o);
  float R1[9], R2[9];
  quat2mat(q1, R1);
  quat2mat(q2, R2);
  int c = -1;
  for (int i = 0; i < o.n; i++)
    if ((c = cyf_held(t1, g1, R1, t2, g2, R2, o.fr[i])) < 0) return false;
  if (c < 0) return false;
  d.n = o.n; d.unsupported = o.unsupported;
  for (int i = 0; i < o.n; i++) {
    d.slot[i] = o.slot[i]; d.dist[i] = CYF_T(o.dist[i]);
    for (int t = 0; t < 3; t++) { d.pos[i][t] = CYF_T(o.pos[i][t]); d.nrm[i][t] = CYF_T(o.fr[i][t]); }
    for (int t = 0; t < 9; t++) d.fr[i][t] = CYF_T(o.fr[i][t]);
    for (int k = 0; k < CY_NT; k++) {
      float dd, dp[3], dn[3];
      cyf_tangent(c, (c ? t2 : t1) == 5, p1, R1, p2, R2, o.dist[i], o.pos[i], o.fr[i], j0 + k, &dd, dp, dn);
      CYF_D(d.dist[i], k) = dd;
      for (int t = 0; t < 3; t++) { CYF_D(d.pos[i][t], k) = dp[t]; CYF_D(d.nrm[i][t], k) = dn[t]; }
    }
  }
  return true;
}
#endif

// (NablaMimic 0022) a smooth pair's contact differentiated by the implicit function theorem on the support condition
// (an ellipsoid against a sphere, capsule or ellipsoid; Montaut et al. 2023's system, the envelope theorem for the
// depth): n the normal from geom 1 to 2, phi the signed distance, p1 = s1(n), p2 = s2(-n), p2 - p1 = phi n
__device__ __forceinline__ void sp_hess(int t, const float* c, const float* q, const float* sz, const float* u,
                                        float* H) {
  if (t == 7) {
    float R[9];
    quat2mat(q, R);
    float d[3], sd[3];
    for (int k = 0; k < 3; k++) d[k] = R[k] * u[0] + R[3 + k] * u[1] + R[6 + k] * u[2];
    for (int k = 0; k < 3; k++) sd[k] = sz[k] * d[k];
    const float ln = sqrtf(sd[0] * sd[0] + sd[1] * sd[1] + sd[2] * sd[2]);
    float w[3] = {sd[0] / ln, sd[1] / ln, sd[2] / ln}, L[9];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) L[3 * i + j] = sz[i] * ((i == j ? 1.f : 0.f) - w[i] * w[j]) * sz[j] / ln;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        float a = 0.f;
        for (int k = 0; k < 3; k++)
          for (int l = 0; l < 3; l++) a += R[3 * i + k] * L[3 * k + l] * R[3 * j + l];
        H[3 * i + j] = a;
      }
  } else {
    const float r = sz[0];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) H[3 * i + j] = r * ((i == j ? 1.f : 0.f) - u[i] * u[j]);
  }
}
__device__ __forceinline__ void sp_mv(const float* H, const float* x, float* y) {
  for (int i = 0; i < 3; i++) y[i] = H[3 * i] * x[0] + H[3 * i + 1] * x[1] + H[3 * i + 2] * x[2];
}
__device__ __noinline__ bool sp_ift(int t1, const float* c1, const float* q1, const float* s1, int t2, const float* c2,
                                    const float* q2, const float* s2, float dist, const float* pos, const float* fr,
                                    const float* cot, const float* nbar, float* gb) {
  const bool ok1 = t1 == 1 || t1 == 2 || t1 == 7, ok2 = t2 == 1 || t2 == 2 || t2 == 7;
  if (!ok1 || !ok2 || (t1 != 7 && t2 != 7)) return false;
  const float n[3] = {fr[0], fr[1], fr[2]}, phi = dist;
  float w1[3], w2[3];
  for (int k = 0; k < 3; k++) { w1[k] = pos[k] - 0.5f * phi * n[k]; w2[k] = pos[k] + 0.5f * phi * n[k]; }
  const float mn[3] = {-n[0], -n[1], -n[2]};
  int side = -1;
  float ax[3] = {0.f, 0.f, 0.f};
  for (int g = 0; g < 2; g++) {
    if ((g ? t2 : t1) != 2) continue;
    float R[9];
    quat2mat(g ? q2 : q1, R);
    float a[3] = {R[2], R[5], R[8]};
    const float* c = g ? c2 : c1;
    const float* w = g ? w2 : w1;
    const float tt = a[0] * (w[0] - c[0]) + a[1] * (w[1] - c[1]) + a[2] * (w[2] - c[2]);
    if (fabsf(tt) < (g ? s2 : s1)[1] * (1.f - 1e-6f)) { side = g; ax[0] = a[0]; ax[1] = a[1]; ax[2] = a[2]; }
  }
  float H1[9], H2[9];
  sp_hess(t1, c1, q1, s1, n, H1);
  sp_hess(t2, c2, q2, s2, mn, H2);
  if (side >= 0) {
    float* H = side ? H2 : H1;
    const float r = (side ? s2 : s1)[0];
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) H[3 * i + j] = r * ((i == j ? 1.f : 0.f) - ax[i] * ax[j] - n[i] * n[j]);
  }
  float M[9];
  for (int e = 0; e < 9; e++) M[e] = H1[e] + H2[e] + (e % 4 == 0 ? phi : 0.f);
  float b1[3], b2[3];
  if (side >= 0) {
    const float an = dot3(ax, n);
    for (int k = 0; k < 3; k++) b1[k] = ax[k] - an * n[k];
  } else {
    const float e0[3] = {1.f, 0.f, 0.f}, e1[3] = {0.f, 1.f, 0.f};
    const float* e = fabsf(n[0]) < 0.6f ? e0 : e1;
    const float en = dot3(e, n);
    for (int k = 0; k < 3; k++) b1[k] = e[k] - en * n[k];
  }
  const float l1 = sqrtf(dot3(b1, b1));
  for (int k = 0; k < 3; k++) b1[k] /= l1;
  cross(n, b1, b2);
  float Mb1[3], Mb2[3];
  sp_mv(M, b1, Mb1);
  sp_mv(M, b2, Mb2);
  const float m11 = dot3(b1, Mb1), m12 = dot3(b1, Mb2), m21 = dot3(b2, Mb1), m22 = dot3(b2, Mb2);
  const float det = m11 * m22 - m12 * m21, sc = fabsf(m11 * m22) + fabsf(m12 * m21);
  if (side >= 0 ? !(fabsf(m22) > 1e-6f * (fabsf(m11) + fabsf(m22))) : !(fabsf(det) > 1e-6f * sc)) return false;
  for (int j = 0; j < 12; j++) {
    const int g = j / 6, jj = j % 6;
    float dc1[3] = {0.f, 0.f, 0.f}, om1[3] = {0.f, 0.f, 0.f}, dc2[3] = {0.f, 0.f, 0.f}, om2[3] = {0.f, 0.f, 0.f};
    float* dc = g ? dc2 : dc1;
    float* om = g ? om2 : om1;
    if (jj < 3) dc[jj] = 1.f; else om[jj - 3] = 1.f;
    float r1[3], r2[3], x[3], y[3];
    for (int k = 0; k < 3; k++) { x[k] = w1[k] - c1[k]; y[k] = w2[k] - c2[k]; }
    cross(om1, x, r1);
    cross(om2, y, r2);
    for (int k = 0; k < 3; k++) { r1[k] += dc1[k]; r2[k] += dc2[k]; }
    float on1[3], on2[3], h1[3], h2[3];
    cross(om1, n, on1);
    cross(om2, n, on2);
    sp_mv(H1, on1, h1);
    sp_mv(H2, on2, h2);
    float ds1[3], ds2[3], rhs[3];
    for (int k = 0; k < 3; k++) { ds1[k] = r1[k] - h1[k]; ds2[k] = r2[k] + h2[k]; rhs[k] = -(ds1[k] - ds2[k]); }
    const float dphi = dot3(n, r2) - dot3(n, r1);
    const float rb1 = dot3(b1, rhs), rb2 = dot3(b2, rhs);
    float a1, a2;
    if (side >= 0) {
      const float* oc = side ? om2 : om1;
      float oa[3];
      cross(oc, ax, oa);
      a1 = -dot3(n, oa) / l1;
      a2 = (rb2 - a1 * m21) / m22;
    } else {
      a1 = (rb1 * m22 - m12 * rb2) / det;
      a2 = (m11 * rb2 - m21 * rb1) / det;
    }
    if (!(fabsf(a1) < 1e4f && fabsf(a2) < 1e4f)) return false;
    float dn[3], Hd1[3], Hd2[3], dp1[3], dp2[3];
    for (int k = 0; k < 3; k++) dn[k] = a1 * b1[k] + a2 * b2[k];
    sp_mv(H1, dn, Hd1);
    sp_mv(H2, dn, Hd2);
    for (int k = 0; k < 3; k++) { dp1[k] = ds1[k] + Hd1[k]; dp2[k] = ds2[k] - Hd2[k]; }
    if (side == 0) for (int k = 0; k < 3; k++) dp1[k] = dp2[k] - dphi * n[k] - phi * dn[k];
    if (side == 1) for (int k = 0; k < 3; k++) dp2[k] = dp1[k] + dphi * n[k] + phi * dn[k];
    float gj = cot[0] * dphi;
    for (int k = 0; k < 3; k++) gj += cot[1 + k] * 0.5f * (dp1[k] + dp2[k]) + nbar[k] * dn[k];
    if (!isfinite(gj)) return false;
    gb[j] = gj;
  }
  return true;
}
// the forward's contact `slot` of a convex pair with a cylinder (dist, pos, fr: its bits) and, with cot, its VJP onto
// the geoms' poses gb (g1_engine.cylccd): the pair replayed over D1 once per pose direction of each geom
__device__ __noinline__ int cyc_adj(int t1, const float* p1, const float* q1, const float* s1, int t2, const float* p2,
                                    const float* q2, const float* s2, int slot, const float* cot, float* gb,
                                    float* dist, float* pos, float* fr, CyRec* rec) {
  CyRec lrec;
  if (!rec) { rec = &lrec; rec->kind = -1; }
  const int g1 = (int)(s1 - c_gsize) / 3, g2 = (int)(s2 - c_gsize) / 3;
#if defined(CY_FLAT_ADJ) || defined(CY_HELD_MESH)
  {
    cycd::Sink d;
    float nb[3];
    int c = -1;
    if (cyf_pair(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, 0, d))
      for (int i = 0; i < d.n; i++) if (d.slot[i] == slot) c = i;
    if (c >= 0) {
      rec->kind = 0;
      rec->dist = *dist = d.dist[c].v;
      for (int k = 0; k < 3; k++) rec->pos[k] = pos[k] = d.pos[c][k].v;
      for (int k = 0; k < 9; k++) rec->fr[k] = fr[k] = d.fr[c][k].v;
      if (!cot) return 0;
      make_frame_vjp(fr, cot + 4, nb);
      for (int j0 = 0; j0 < 12; j0 += CY_NT) {
        if (j0) cyf_pair(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, j0, d);
        for (int k = 0; k < CY_NT; k++) {
          float gj = cot[0] * CYF_D(d.dist[c], k);
          for (int t = 0; t < 3; t++) gj += cot[1 + t] * CYF_D(d.pos[c][t], k) + nb[t] * CYF_D(d.nrm[c][t], k);
          gb[j0 + k] = gj;
        }
      }
      return 0;
    }
  }
#endif
  if (cot && rec->kind >= 0) {
    *dist = rec->dist;
    for (int k = 0; k < 3; k++) pos[k] = rec->pos[k];
    for (int k = 0; k < 9; k++) fr[k] = rec->fr[k];
  } else {
    CSink o;
#ifdef CY_DUAL64
    cyc_pair_xb(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, false);
#else
    cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, false);
#endif
    int c = -1;
    for (int i = 0; i < o.n; i++) if (o.slot[i] == slot) c = i;
    if (c < 0) { rec->kind = -1; return -1; }
    *dist = o.dist[c];
    for (int k = 0; k < 3; k++) pos[k] = o.pos[c][k];
    for (int k = 0; k < 9; k++) fr[k] = o.fr[c][k];
    if (rec->kind > 0) {  // the record's contact `slot` over RF: the forward's bits, else the full replay
#ifdef CY_DUAL64
      cyc_pair_xb(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, true);
#else
      cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, true);
#endif
      c = -1;
      for (int i = 0; i < o.n; i++) if (o.slot[i] == slot) c = i;
      bool same = c >= 0 && __float_as_int(o.dist[c]) == __float_as_int(*dist);
      for (int k = 0; k < 3; k++) same = same && __float_as_int(o.pos[c][k]) == __float_as_int(pos[k]);
      for (int k = 0; k < 9; k++) same = same && __float_as_int(o.fr[c][k]) == __float_as_int(fr[k]);
      if (!same) rec->kind = 0;
    }
    rec->dist = *dist;
    for (int k = 0; k < 3; k++) rec->pos[k] = pos[k];
    for (int k = 0; k < 9; k++) rec->fr[k] = fr[k];
  }
  if (!cot) return 0;
  const bool use = rec->kind > 0;
  float nbar[3], R1[9], R2[9];
  make_frame_vjp(fr, cot + 4, nbar);
  if (!use && sp_ift(t1, p1, q1, s1, t2, p2, q2, s2, *dist, pos, fr, cot, nbar, gb)) return 0;
  quat2mat(q1, R1);
  quat2mat(q2, R2);
#if CY_NT > 1
  for (int j0 = 0; j0 < 12; j0 += CY_NT) {
    DN P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
    cyc_geom<DN>(t1, p1, R1, s1, P1, Q1, S1);
    cyc_geom<DN>(t2, p2, R2, s2, P2, Q2, S2);
    for (int k = 0; k < CY_NT; k++) {
      const int j = j0 + k, g = j / 6, jj = j % 6;
      const float* R = g == 0 ? R1 : R2;
      float ea[3] = {0.f, 0.f, 0.f};
      ea[jj % 3] = 1.f;
      DN* P = g == 0 ? P1 : P2;
      DN* Q = g == 0 ? Q1 : Q2;
      if (jj < 3) DN_D(P[jj], k) = 1.f;
      else
        for (int cc = 0; cc < 3; cc++) {
          float col[3] = {R[cc], R[3 + cc], R[6 + cc]}, dc[3];
          cross(ea, col, dc);
          for (int r = 0; r < 3; r++) DN_D(Q[3 * r + cc], k) = dc[r];
        }
    }
    cycd::Sink d;
    cycd::cy_pair(cyc_cgeom<cycd::CGeom, DN>(t1, g1, P1, Q1, S1), cyc_cgeom<cycd::CGeom, DN>(t2, g2, P2, Q2, S2), d,
                  use ? rec : nullptr, use);
    int cd = -1;
    for (int i = 0; i < d.n; i++) if (d.slot[i] == slot) cd = i;
    for (int k = 0; k < CY_NT; k++) {
      if (cd < 0) { gb[j0 + k] = 0.f; continue; }
      float gj = cot[0] * DN_D(d.dist[cd], k);
      for (int t = 0; t < 3; t++) gj += cot[1 + t] * DN_D(d.pos[cd][t], k) + nbar[t] * DN_D(d.nrm[cd][t], k);
      gb[j0 + k] = gj;
    }
  }
#else
  for (int j = 0; j < 12; j++) {
    const int g = j / 6, jj = j % 6;
    const float* R = g == 0 ? R1 : R2;
    float ea[3] = {0.f, 0.f, 0.f};
    ea[jj % 3] = 1.f;
    D1 P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
    cyc_geom<D1>(t1, p1, R1, s1, P1, Q1, S1);
    cyc_geom<D1>(t2, p2, R2, s2, P2, Q2, S2);
    D1* P = g == 0 ? P1 : P2;
    D1* Q = g == 0 ? Q1 : Q2;
    if (jj < 3) P[jj].d = 1.f;
    else
      for (int cc = 0; cc < 3; cc++) {
        float col[3] = {R[cc], R[3 + cc], R[6 + cc]}, dc[3];
        cross(ea, col, dc);
        for (int r = 0; r < 3; r++) Q[3 * r + cc].d = dc[r];
      }
    cycd::Sink d;
    cycd::cy_pair(cyc_cgeom<cycd::CGeom, D1>(t1, g1, P1, Q1, S1), cyc_cgeom<cycd::CGeom, D1>(t2, g2, P2, Q2, S2), d,
                  use ? rec : nullptr, use);
    int cd = -1;
    for (int i = 0; i < d.n; i++) if (d.slot[i] == slot) cd = i;
    if (cd < 0) { gb[j] = 0.f; continue; }
    float gj = cot[0] * d.dist[cd].d;
    for (int t = 0; t < 3; t++) gj += cot[1 + t] * d.pos[cd][t].d + nbar[t] * d.nrm[cd][t].d;
    gb[j] = gj;
  }
#endif
  return 0;
}
