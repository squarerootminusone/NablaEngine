// @section tpl
// Shared templated GJK, EPA, support helpers, and multicontact box/polygon geometry
// (MuJoCo Warp 3.17 collision_gjk.py + MuJoCo C 3.17 engine_collision_gjk.c; Copyright 2025 The Newton Developers,
// Apache License 2.0). Single parameterized source instantiated by box-box CCD (sbb/tccd), cylccd (RF/D1/DN/double),
// and native heightfield prism CCD (hfc).

#ifndef DK_T_MATH_SCALAR
#define DK_T_MATH_SCALAR
__device__ __forceinline__ float t_fabs(float a) { return fabsf(a); }
__device__ __forceinline__ double t_fabs(double a) { return fabs(a); }
__device__ __forceinline__ float t_sqrt(float a) { return sqrtf(a); }
__device__ __forceinline__ double t_sqrt(double a) { return sqrt(a); }
__device__ __forceinline__ float t_fmin(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double t_fmin(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ float t_fmax(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double t_fmax(double a, double b) { return fmax(a, b); }
#endif

#ifndef DK_CCD_TPL_DEFINED
#define DK_CCD_TPL_DEFINED

#ifndef CV_EPA_C
#define CV_EPA_C 0  // 1: EPA as MuJoCo C 3.17 (gjk.c epa: adjacency, horizon from closest face, swap-deleting map)
#endif

namespace ccd_tpl {

#define CV_FLOAT_MAX 1e30f
#define CV_FLOAT_MIN (-1e30f)
#define CV_MINVAL 1e-15f
#define CV_MINVAL2 1e-30f
#define CV_INTERSECT_TOL 0.0000003f
#define FACE_DELETED 0x80000000u
#define FACE_INVALID 0x40000000u

template <bool DoubleTol>
struct CcdTol {
  static __device__ __forceinline__ float min_epatol() { return 1e-7f; }
  static __device__ __forceinline__ float min_dist2() { return 1e-10f; }
  static __device__ __forceinline__ float min_dist3() { return 1e-10f; }
  static __device__ __forceinline__ float min_dist4() { return 1e-17f; }
  static __device__ __forceinline__ float vis_tol() { return 1e-10f; }
  static __device__ __forceinline__ float face_tol() { return 0.996f; }
  static __device__ __forceinline__ float edge_tol() { return 0.0888f; }
  static __device__ __forceinline__ float clip_half() { return -1e-10f; }
};
template <>
struct CcdTol<true> {
  static __device__ __forceinline__ double min_epatol() { return 1e-15; }
  static __device__ __forceinline__ double min_dist2() { return 1e-30; }
  static __device__ __forceinline__ double min_dist3() { return 1e-30; }
  static __device__ __forceinline__ double min_dist4() { return 1e-30; }
  static __device__ __forceinline__ double vis_tol() { return 1e-15; }
  static __device__ __forceinline__ double face_tol() { return 0.996; }
  static __device__ __forceinline__ double edge_tol() { return 0.0888; }
  static __device__ __forceinline__ double clip_half() { return -1e-15; }
};

template <class Real>
struct V3 { Real x, y, z; };

template <class Real>
__device__ __forceinline__ V3<Real> mk3(Real x, Real y, Real z) { V3<Real> r; r.x = x; r.y = y; r.z = z; return r; }
template <class Real>
__device__ __forceinline__ V3<Real> ld3(const Real* p) { return mk3<Real>(p[0], p[1], p[2]); }
template <class Real>
__device__ __forceinline__ V3<Real> operator+(V3<Real> a, V3<Real> b) { return mk3<Real>(a.x + b.x, a.y + b.y, a.z + b.z); }
template <class Real>
__device__ __forceinline__ V3<Real> operator-(V3<Real> a, V3<Real> b) { return mk3<Real>(a.x - b.x, a.y - b.y, a.z - b.z); }
template <class Real>
__device__ __forceinline__ V3<Real> operator-(V3<Real> a) { return mk3<Real>(-a.x, -a.y, -a.z); }
template <class S, class Real>
__device__ __forceinline__ V3<Real> operator*(S s, V3<Real> a) { return mk3<Real>(s * a.x, s * a.y, s * a.z); }
template <class Real, class S>
__device__ __forceinline__ V3<Real> operator*(V3<Real> a, S s) { return mk3<Real>(a.x * s, a.y * s, a.z * s); }
template <class Real, class S>
__device__ __forceinline__ V3<Real> operator/(V3<Real> a, S s) { return mk3<Real>(a.x / s, a.y / s, a.z / s); }
template <class Real>
__device__ __forceinline__ Real dt3(V3<Real> a, V3<Real> b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template <class Real>
__device__ __forceinline__ V3<Real> cr3(V3<Real> a, V3<Real> b) {
  return mk3<Real>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
template <class Real>
__device__ __forceinline__ Real nm3(V3<Real> a) { return t_sqrt(dt3(a, a)); }
template <class Real>
__device__ __forceinline__ V3<Real> nz3(V3<Real> a) {
  Real n = nm3(a);
  return n > 0.f ? a / n : mk3<Real>(0.f, 0.f, 0.f);
}
template <class Real>
__device__ __forceinline__ Real cvsign(Real x) { return x < 0.f ? Real(-1.f) : Real(1.f); }
template <class Real>
__device__ __forceinline__ Real cget(V3<Real> a, int i) { return i == 0 ? a.x : (i == 1 ? a.y : a.z); }
template <class Real>
__device__ __forceinline__ void cset(V3<Real>& a, int i, Real v) {
  if (i == 0) a.x = v; else if (i == 1) a.y = v; else a.z = v;
}
template <class Real>
__device__ __forceinline__ V3<Real> rmul(const Real* R, V3<Real> v) {
  return mk3<Real>(R[0] * v.x + R[1] * v.y + R[2] * v.z,
                   R[3] * v.x + R[4] * v.y + R[5] * v.z,
                   R[6] * v.x + R[7] * v.y + R[8] * v.z);
}
template <class Real>
__device__ __forceinline__ V3<Real> rtmul(const Real* R, V3<Real> v) {
  return mk3<Real>(R[0] * v.x + R[3] * v.y + R[6] * v.z,
                   R[1] * v.x + R[4] * v.y + R[7] * v.z,
                   R[2] * v.x + R[5] * v.y + R[8] * v.z);
}

// ---------------------------------------------------------------- shared support helpers
template <class Real>
struct SupportPoint { V3<Real> point; int cached; int vidx; };

template <class Real>
__device__ __forceinline__ SupportPoint<Real> sph_support(V3<Real> pos, Real rad, V3<Real> dir) {
  SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
  sp.point = pos + rad * dir;
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> box_support(V3<Real> pos, const Real* R, V3<Real> size, V3<Real> ld) {
  SupportPoint<Real> sp; sp.cached = -1;
  V3<Real> tmp = mk3<Real>(cvsign(ld.x), cvsign(ld.y), cvsign(ld.z));
  V3<Real> res = mk3<Real>(tmp.x * size.x, tmp.y * size.y, tmp.z * size.z);
  sp.point = rmul(R, res) + pos;
  sp.vidx = (tmp.x > 0.f ? 1 : 0) + (tmp.y > 0.f ? 2 : 0) + (tmp.z > 0.f ? 4 : 0);
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> cap_support(V3<Real> pos, const Real* R, V3<Real> size, V3<Real> ld) {
  SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
  V3<Real> res = size.x * ld;
  res.z = res.z + cvsign(ld.z) * size.y;
  sp.point = rmul(R, res) + pos;
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> cyl_support_warp(V3<Real> pos, const Real* R, V3<Real> size, V3<Real> ld) {
  SupportPoint<Real> sp; sp.cached = -1;
  V3<Real> res = mk3<Real>(0.f, 0.f, 0.f);
  Real d = t_sqrt(ld.x * ld.x + ld.y * ld.y);
  if (d > CV_MINVAL) {
    Real scl = size.x / d;
    res.x = ld.x * scl;
    res.y = ld.y * scl;
  }
  res.z = ld.z >= 0.f ? size.y : -size.y;
  sp.vidx = ld.z >= 0.f ? 0 : 1;
  sp.point = rmul(R, res) + pos;
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> cyl_support_c(V3<Real> pos, const Real* R, V3<Real> size, V3<Real> ld) {
  SupportPoint<Real> sp; sp.cached = -1;
  const Real n2 = ld.x * ld.x + ld.y * ld.y;
  const Real scl = n2 >= 1e-30f ? size.x / t_sqrt(n2) : Real(0.f);
  sp.point = rmul(R, mk3<Real>(scl * ld.x, scl * ld.y, ld.z >= 0.f ? size.y : -size.y)) + pos;
  sp.vidx = ld.z >= 0.f ? 0 : 1;
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> ell_support_warp(V3<Real> pos, const Real* R, V3<Real> size, V3<Real> ld) {
  SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
  V3<Real> res = nz3(mk3<Real>(ld.x * size.x, ld.y * size.y, ld.z * size.z));
  sp.point = rmul(R, mk3<Real>(res.x * size.x, res.y * size.y, res.z * size.z)) + pos;
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> ell_support_c(V3<Real> pos, const Real* R, V3<Real> size, V3<Real> ld) {
  SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
  V3<Real> ls = mk3<Real>(ld.x * size.x, ld.y * size.y, ld.z * size.z);
  const Real norm2 = ls.x * ls.x + ls.y * ls.y + ls.z * ls.z;
  if (norm2 < 1e-30f) { sp.point = rmul(R, mk3<Real>(size.x, 0.f, 0.f)) + pos; return sp; }
  const Real ni = Real(1.f) / t_sqrt(norm2);
  ls = mk3<Real>(ls.x * ni * size.x, ls.y * ni * size.y, ls.z * ni * size.z);
  sp.point = rmul(R, ls) + pos;
  return sp;
}
template <class Real>
__device__ __forceinline__ SupportPoint<Real> prism_support(const V3<Real>* pv, V3<Real> dir) {
  SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
  const int i0 = dir.z < 0.f ? 0 : 3;
  int ib = i0;
  Real best = dt3(pv[i0], dir);
  for (int i = 1; i < 3; i++) {
    const Real x = dt3(pv[i0 + i], dir);
    if (x > best) { ib = i0 + i; best = x; }
  }
  sp.point = pv[ib];
  return sp;
}

template <class Real, bool UseLdg>
__device__ __forceinline__ V3<Real> load_mvert(const float* mvert, int q) {
  const float* v = mvert + 3 * q;
  if constexpr (UseLdg) return mk3<Real>(Real(__ldg(v)), Real(__ldg(v + 1)), Real(__ldg(v + 2)));
  else return mk3<Real>(Real(v[0]), Real(v[1]), Real(v[2]));
}

// Shared convex mesh support (exhaustive or MuJoCo C 3.17 27-cell extrema + graph hill-climb)
template <class Real, bool Exhaustive, bool GlobalCache, bool UseLdg>
__device__ __forceinline__ SupportPoint<Real> mesh_support_core(
    int mesh, int cached_idx, V3<Real> pos, const Real* R, V3<Real> ld,
    const float* mvert, const int* mvadr, const int* mvnum, const int* mgadr,
    const int* mgraph, const int* mextrema) {
  SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
  const int va = mvadr[mesh], vn = mvnum[mesh], ga = mgadr[mesh];
  Real max_dist = Real(CV_FLOAT_MIN);
  V3<Real> pt = mk3<Real>(0.f, 0.f, 0.f);
  if (Exhaustive || ga == -1 || vn < 10) {
    const bool cache_ok = GlobalCache ? (cached_idx >= va && cached_idx < va + vn) : (cached_idx >= 0 && cached_idx < vn);
    if (cache_ok) {
      sp.cached = cached_idx;
      const int q = GlobalCache ? cached_idx : (va + cached_idx);
      pt = load_mvert<Real, UseLdg>(mvert, q);
      max_dist = dt3(pt, ld);
    }
    for (int i = 0; i < vn; i++) {
      V3<Real> v = load_mvert<Real, UseLdg>(mvert, va + i);
      Real d = dt3(v, ld);
      if (d > max_dist) { max_dist = d; pt = v; sp.cached = GlobalCache ? (va + i) : i; }
    }
    sp.vidx = GlobalCache ? (sp.cached - va) : sp.cached;
  } else {
    const int* gr = mgraph + ga;
    const int numvert = gr[0], vert_edgeadr = 2, vert_globalid = 2 + numvert, edge_localid = 2 + 2 * numvert;
    const int cx = (ld.x > 0.4f) - (ld.x < -0.4f) + 1,
              cy = (ld.y > 0.4f) - (ld.y < -0.4f) + 1,
              cz = (ld.z > 0.4f) - (ld.z < -0.4f) + 1;
    const int seed = mextrema[27 * mesh + cx * 9 + cy * 3 + cz];
    int prev = -1, imax = seed;
    int q = va + gr[vert_globalid + seed];
    if (cached_idx >= 0 && cached_idx < numvert) {
      const int qc = va + gr[vert_globalid + cached_idx];
      if (!(dt3(ld, load_mvert<Real, UseLdg>(mvert, q)) > dt3(ld, load_mvert<Real, UseLdg>(mvert, qc)))) {
        imax = cached_idx; q = qc;
      }
    }
    max_dist = dt3(ld, load_mvert<Real, UseLdg>(mvert, q));
    while (imax != prev) {
      prev = imax;
      int i = gr[vert_edgeadr + imax];
      int subidx = gr[edge_localid + i];
      while (subidx >= 0) {
        q = va + gr[vert_globalid + subidx];
        Real d = dt3(ld, load_mvert<Real, UseLdg>(mvert, q));
        if (d > max_dist) { imax = subidx; max_dist = d; }
        i++;
        subidx = gr[edge_localid + i];
      }
    }
    sp.cached = imax;
    sp.vidx = gr[vert_globalid + imax];
    pt = load_mvert<Real, UseLdg>(mvert, va + sp.vidx);
  }
  sp.point = rmul(R, pt) + pos;
  return sp;
}

// ---------------------------------------------------------------- simplex & subdistance
template <bool Track>
struct GjkSubdist {};
template <>
struct GjkSubdist<true> { int ln, lv1[4], lv2[4]; };

template <class Real, bool TrackSubdist>
struct GJKResult : GjkSubdist<TrackSubdist> {
  bool separated;
  Real dist;
  V3<Real> x1, x2;
  int dim;
  V3<Real> simplex[4], simplex1[4], simplex2[4];
  int sidx1[4], sidx2[4];
  int index1, index2;
};

template <class Real>
__device__ __forceinline__ V3<Real> lin_combine(int n, const Real* l, const V3<Real>* m) {
  if (n == 1) return l[0] * m[0];
  if (n == 2) return l[0] * m[0] + l[1] * m[1];
  if (n == 3) return l[0] * m[0] + l[1] * m[1] + l[2] * m[2];
  return l[0] * m[0] + l[1] * m[1] + l[2] * m[2] + l[3] * m[3];
}
template <class Real>
__device__ __forceinline__ Real det3f(V3<Real> a, V3<Real> b, V3<Real> c) { return dt3(a, cr3(b, c)); }
template <class Real>
__device__ __forceinline__ int same_sign(Real a, Real b) {
  if (a > 0.f && b > 0.f) return 1;
  if (a < 0.f && b < 0.f) return -1;
  return 0;
}
template <class Real>
__device__ __forceinline__ V3<Real> proj_origin_line(V3<Real> v1, V3<Real> v2) {
  V3<Real> diff = v2 - v1;
  Real scl = -(dt3(v2, diff) / dt3(diff, diff));
  return v2 + scl * diff;
}
template <class Real>
__device__ __forceinline__ int proj_origin_plane(V3<Real> v1, V3<Real> v2, V3<Real> v3, V3<Real>* r) {
  V3<Real> d21 = v2 - v1, d31 = v3 - v1, d32 = v3 - v2;
  V3<Real> n = cr3(d32, d21);
  Real nv = dt3(n, v2), nn = dt3(n, n);
  if (nn == 0.f) { *r = mk3<Real>(0.f, 0.f, 0.f); return 1; }
  if (nv != 0.f && nn > CV_MINVAL) { *r = (nv / nn) * n; return 0; }
  n = cr3(d21, d31);
  nv = dt3(n, v1); nn = dt3(n, n);
  if (nn == 0.f) { *r = mk3<Real>(0.f, 0.f, 0.f); return 1; }
  if (nv != 0.f && nn > CV_MINVAL) { *r = (nv / nn) * n; return 0; }
  n = cr3(d31, d32);
  nv = dt3(n, v3); nn = dt3(n, n);
  *r = (nv / nn) * n;
  return 0;
}
template <class Real>
__device__ void S1D(V3<Real> s1, V3<Real> s2, Real* l) {
  V3<Real> p_o = proj_origin_line(s1, s2);
  Real mu_max = s1.x - s2.x;
  int index = 0;
  Real mu = s1.y - s2.y;
  if (t_fabs(mu) >= t_fabs(mu_max)) { mu_max = mu; index = 1; }
  mu = s1.z - s2.z;
  if (t_fabs(mu) >= t_fabs(mu_max)) { mu_max = mu; index = 2; }
  Real C1 = cget(p_o, index) - cget(s2, index), C2 = cget(s1, index) - cget(p_o, index);
  if (same_sign(mu_max, C1) && same_sign(mu_max, C2)) { l[0] = C1 / mu_max; l[1] = C2 / mu_max; return; }
  l[0] = Real(0.f); l[1] = Real(1.f);
}
template <class Real>
__device__ void S2D(V3<Real> s1, V3<Real> s2, V3<Real> s3, Real* l) {
  V3<Real> p_o;
  if (proj_origin_plane(s1, s2, s3, &p_o)) { S1D(s1, s2, l); l[2] = Real(0.f); return; }
  Real M_14 = s2.y * s3.z - s2.z * s3.y - s1.y * s3.z + s1.z * s3.y + s1.y * s2.z - s1.z * s2.y;
  Real M_24 = s2.x * s3.z - s2.z * s3.x - s1.x * s3.z + s1.z * s3.x + s1.x * s2.z - s1.z * s2.x;
  Real M_34 = s2.x * s3.y - s2.y * s3.x - s1.x * s3.y + s1.y * s3.x + s1.x * s2.y - s1.y * s2.x;
  Real M_max, a1, a2, b1, b2, c1, c2, p1, p2;
  Real mu1 = t_fabs(M_14), mu2 = t_fabs(M_24), mu3 = t_fabs(M_34);
  if (mu1 >= mu2 && mu1 >= mu3) { M_max = M_14; a1 = s1.y; a2 = s1.z; b1 = s2.y; b2 = s2.z; c1 = s3.y; c2 = s3.z; p1 = p_o.y; p2 = p_o.z; }
  else if (mu2 >= mu3) { M_max = M_24; a1 = s1.x; a2 = s1.z; b1 = s2.x; b2 = s2.z; c1 = s3.x; c2 = s3.z; p1 = p_o.x; p2 = p_o.z; }
  else { M_max = M_34; a1 = s1.x; a2 = s1.y; b1 = s2.x; b2 = s2.y; c1 = s3.x; c2 = s3.y; p1 = p_o.x; p2 = p_o.y; }
  Real C31 = p1 * b2 + p2 * c1 + b1 * c2 - p1 * c2 - p2 * b1 - c1 * b2;
  Real C32 = p1 * c2 + p2 * a1 + c1 * a2 - p1 * a2 - p2 * c1 - a1 * c2;
  Real C33 = p1 * a2 + p2 * b1 + a1 * b2 - p1 * b2 - p2 * a1 - b1 * a2;
  int comp1 = same_sign(M_max, C31), comp2 = same_sign(M_max, C32), comp3 = same_sign(M_max, C33);
  if (comp1 && comp2 && comp3) { l[0] = C31 / M_max; l[1] = C32 / M_max; l[2] = C33 / M_max; return; }
  Real dmin = Real(CV_FLOAT_MAX), sub[2];
  l[0] = l[1] = l[2] = Real(0.f);
  if (!comp1) {
    S1D(s2, s3, sub);
    V3<Real> x = sub[0] * s2 + sub[1] * s3;
    l[0] = Real(0.f); l[1] = sub[0]; l[2] = sub[1];
    dmin = dt3(x, x);
  }
  if (!comp2) {
    S1D(s1, s3, sub);
    V3<Real> x = sub[0] * s1 + sub[1] * s3;
    Real d = dt3(x, x);
    if (d < dmin) { l[0] = sub[0]; l[1] = Real(0.f); l[2] = sub[1]; dmin = d; }
  }
  if (!comp3) {
    S1D(s1, s2, sub);
    V3<Real> x = sub[0] * s1 + sub[1] * s2;
    Real d = dt3(x, x);
    if (d < dmin) { l[0] = sub[0]; l[1] = sub[1]; l[2] = Real(0.f); }
  }
}
template <class Real>
__device__ void S3D(V3<Real> s1, V3<Real> s2, V3<Real> s3, V3<Real> s4, Real* l) {
  Real C41 = -det3f(s2, s3, s4), C42 = det3f(s1, s3, s4), C43 = -det3f(s1, s2, s4), C44 = det3f(s1, s2, s3);
  Real m_det = C41 + C42 + C43 + C44;
  int comp1 = same_sign(m_det, C41), comp2 = same_sign(m_det, C42), comp3 = same_sign(m_det, C43),
      comp4 = same_sign(m_det, C44);
  if (comp1 && comp2 && comp3 && comp4) { l[0] = C41 / m_det; l[1] = C42 / m_det; l[2] = C43 / m_det; l[3] = C44 / m_det; return; }
  l[0] = l[1] = l[2] = l[3] = Real(0.f);
  Real dmin = Real(CV_FLOAT_MAX), sub[3];
  if (!comp1) {
    S2D(s2, s3, s4, sub);
    V3<Real> x = sub[0] * s2 + sub[1] * s3 + sub[2] * s4;
    l[0] = Real(0.f); l[1] = sub[0]; l[2] = sub[1]; l[3] = sub[2];
    dmin = dt3(x, x);
  }
  if (!comp2) {
    S2D(s1, s3, s4, sub);
    V3<Real> x = sub[0] * s1 + sub[1] * s3 + sub[2] * s4;
    Real d = dt3(x, x);
    if (d < dmin) { l[0] = sub[0]; l[1] = Real(0.f); l[2] = sub[1]; l[3] = sub[2]; dmin = d; }
  }
  if (!comp3) {
    S2D(s1, s2, s4, sub);
    V3<Real> x = sub[0] * s1 + sub[1] * s2 + sub[2] * s4;
    Real d = dt3(x, x);
    if (d < dmin) { l[0] = sub[0]; l[1] = sub[1]; l[2] = Real(0.f); l[3] = sub[2]; dmin = d; }
  }
  if (!comp4) {
    S2D(s1, s2, s3, sub);
    V3<Real> x = sub[0] * s1 + sub[1] * s2 + sub[2] * s3;
    Real d = dt3(x, x);
    if (d < dmin) { l[0] = sub[0]; l[1] = sub[1]; l[2] = sub[2]; l[3] = Real(0.f); }
  }
}
template <class Real>
__device__ __forceinline__ void subdistance(int n, const V3<Real>* s, Real* l) {
  if (n == 4) { S3D(s[0], s[1], s[2], s[3], l); return; }
  if (n == 3) { S2D(s[0], s[1], s[2], l); l[3] = Real(0.f); return; }
  if (n == 2) { S1D(s[0], s[1], l); l[2] = l[3] = Real(0.f); return; }
  l[0] = Real(1.f); l[1] = l[2] = l[3] = Real(0.f);
}

// ---------------------------------------------------------------- GJK
#if CV_EPA_C
template <class Real>
__device__ __forceinline__ Real cv_signed_distance(V3<Real>* nrm, V3<Real> v1, V3<Real> v2, V3<Real> v3) {
  V3<Real> n = cr3(v3 - v1, v2 - v1);
  const Real n2 = dt3(n, n);
  if (n2 > CV_MINVAL2 && n2 < 1e20f) { n = n / t_sqrt(n2); *nrm = n; return dt3(n, v1); }
  *nrm = n;
  return Real(CV_FLOAT_MAX);
}
template <class Cfg>
__device__ int cv_gjk_intersect(int iters, typename Cfg::CGeom& g1, typename Cfg::CGeom& g2,
                                V3<typename Cfg::Real>* sx, V3<typename Cfg::Real>* sx1,
                                V3<typename Cfg::Real>* sx2, int* si1, int* si2, int* kk) {
  using Real = typename Cfg::Real;
  using f3 = V3<Real>;
  int s[4] = {0, 1, 2, 3};
  for (int k = *kk; k < iters; k++) {
    f3 nr[4];
    Real d[4];
    d[0] = cv_signed_distance(&nr[0], sx[s[2]], sx[s[1]], sx[s[3]]);
    d[1] = cv_signed_distance(&nr[1], sx[s[0]], sx[s[2]], sx[s[3]]);
    d[2] = cv_signed_distance(&nr[2], sx[s[1]], sx[s[0]], sx[s[3]]);
    d[3] = cv_signed_distance(&nr[3], sx[s[0]], sx[s[1]], sx[s[2]]);
    if (d[3] == 0.f || d[2] == 0.f || d[1] == 0.f || d[0] == 0.f ||
        d[3] >= Real(CV_FLOAT_MAX) || d[2] >= Real(CV_FLOAT_MAX) ||
        d[1] >= Real(CV_FLOAT_MAX) || d[0] >= Real(CV_FLOAT_MAX)) { *kk = k; return -1; }
    int i = d[0] < d[1] ? 0 : 1, j = d[2] < d[3] ? 2 : 3;
    const int index = d[i] < d[j] ? i : j;
    if (d[index] > 0.f) {
      f3 t[4], t1[4], t2[4];
      int u1[4], u2[4];
      for (int m = 0; m < 4; m++) { t[m] = sx[s[m]]; t1[m] = sx1[s[m]]; t2[m] = sx2[s[m]]; u1[m] = si1[s[m]]; u2[m] = si2[s[m]]; }
      for (int m = 0; m < 4; m++) { sx[m] = t[m]; sx1[m] = t1[m]; sx2[m] = t2[m]; si1[m] = u1[m]; si2[m] = u2[m]; }
      *kk = k;
      return 1;
    }
    const int w = s[index];
    SupportPoint<Real> q1 = Cfg::support(g1, nr[index]), q2 = Cfg::support(g2, -nr[index]);
    sx1[w] = q1.point; g1.index = q1.cached; si1[w] = q1.vidx;
    sx2[w] = q2.point; g2.index = q2.cached; si2[w] = q2.vidx;
    sx[w] = q1.point - q2.point;
    if (dt3(nr[index], sx[w]) < 0.f) { *kk = k; return 0; }
    i = (index + 1) & 3; j = (index + 2) & 3;
    const int sw = s[i]; s[i] = s[j]; s[j] = sw;
  }
  *kk = iters;
  return -1;
}
#endif

template <class Cfg>
__device__ void cv_gjk_body(typename Cfg::Real tol, int iters, typename Cfg::CGeom& g1, typename Cfg::CGeom& g2,
                            V3<typename Cfg::Real> x1_0, V3<typename Cfg::Real> x2_0, typename Cfg::Real cutoff,
                            bool disc, GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r) {
  using Real = typename Cfg::Real;
  using f3 = V3<Real>;
  f3 simplex[4], simplex1[4], simplex2[4];
  int si1[4] = {0, 0, 0, 0}, si2[4] = {0, 0, 0, 0};
  for (int i = 0; i < 4; i++) simplex[i] = simplex1[i] = simplex2[i] = mk3<Real>(0.f, 0.f, 0.f);
  int n = 0;
  Real l[4] = {Real(1.f), Real(0.f), Real(0.f), Real(0.f)};
  Real epsilon = disc ? Real(0.f) : 0.5f * tol * tol, min_norm = disc ? Real(CV_MINVAL) : tol;
  f3 x_k = x1_0 - x2_0;
  Real xnorm = t_sqrt(dt3(x_k, x_k)), xnorm_prev = Real(0.f);
#if CV_EPA_C
  bool backup = cutoff == 0.f;
#endif
  for (int it = 0; it < iters; it++) {
    if (xnorm < min_norm || t_fabs(xnorm_prev - xnorm) < CV_MINVAL) break;
    f3 dir_neg = x_k / xnorm;
    if constexpr (!(CV_EPA_C && Cfg::GJK_HERE)) {
      if (disc && xnorm < 1e-4f) {
        if (n == 2) {
          f3 edge = simplex[1] - simplex[0];
          Real e2 = dt3(edge, edge);
          if (e2 > CV_MINVAL2) {
            Real proj = dt3(dir_neg, edge) / e2;
            dir_neg = dir_neg - proj * edge;
            Real dn = nm3(dir_neg);
            if (dn > CV_MINVAL) dir_neg = dir_neg / dn;
          }
        } else if (n == 3) {
          f3 e1 = simplex[1] - simplex[0], e2 = simplex[2] - simplex[0], nrm = cr3(e1, e2);
          Real nn = nm3(nrm);
          if (nn > CV_MINVAL) dir_neg = cvsign(dt3(dir_neg, nrm)) * nrm / nn;
        }
      }
    }
    SupportPoint<Real> sp1 = Cfg::support(g1, -dir_neg), sp2 = Cfg::support(g2, dir_neg);
    simplex1[n] = sp1.point; g1.index = sp1.cached;
    if constexpr (Cfg::TRACK_SUBDIST)
      si1[n] = g1.type == 2 ? (rtmul(g1.R, -dir_neg).z >= 0.f ? -3 : -2) : sp1.vidx;
    else
      si1[n] = sp1.vidx;
    simplex2[n] = sp2.point; g2.index = sp2.cached; si2[n] = sp2.vidx;
    simplex[n] = simplex1[n] - simplex2[n];
    if (dt3(x_k, x_k - simplex[n]) < epsilon) break;
    Real lower = dt3(x_k, simplex[n]);
    if (cutoff == 0.f) {
      if (lower > 0.f) { r.separated = true; r.dim = 0; r.dist = Real(CV_FLOAT_MAX); r.index1 = g1.index; r.index2 = g2.index; return; }
    } else if (cutoff < CV_FLOAT_MAX) {
      if (lower > 0.f && lower >= cutoff * xnorm) {
        r.separated = true; r.dim = 0; r.dist = Real(CV_FLOAT_MAX); r.index1 = g1.index; r.index2 = g2.index; return;
      }
    }
#if CV_EPA_C
    if constexpr (Cfg::GJK_HERE) {
      if (n == 3 && backup) {
        int k = it;
        const int ret = cv_gjk_intersect<Cfg>(iters, g1, g2, simplex, simplex1, simplex2, si1, si2, &k);
        if (ret == 1) {
          r.separated = false; r.dist = Real(0.f); r.dim = 4; r.x1 = x1_0; r.x2 = x2_0;
          for (int i = 0; i < 4; i++) {
            r.simplex[i] = simplex[i]; r.simplex1[i] = simplex1[i]; r.simplex2[i] = simplex2[i];
            if constexpr (Cfg::TRACK_SUBDIST)
              r.sidx1[i] = si1[i] < -1 ? -1 : si1[i];
            else
              r.sidx1[i] = si1[i];
            r.sidx2[i] = si2[i];
          }
          r.index1 = g1.index; r.index2 = g2.index;
          return;
        }
        if (ret == 0) { r.separated = true; r.dim = 0; r.dist = Real(CV_FLOAT_MAX); r.index1 = g1.index; r.index2 = g2.index; return; }
        it = k;
        backup = false;
      }
    }
#endif
    if constexpr (Cfg::TRACK_SUBDIST) {
      r.ln = n + 1;
      for (int i = 0; i <= n; i++) { r.lv1[i] = si1[i]; r.lv2[i] = si2[i]; }
    }
    subdistance(n + 1, simplex, l);
    n = 0;
    for (int i = 0; i < 4; i++) {
      if (l[i] == 0.f) continue;
      simplex[n] = simplex[i]; simplex1[n] = simplex1[i]; simplex2[n] = simplex2[i];
      si1[n] = si1[i]; si2[n] = si2[i]; l[n] = l[i];
      n++;
    }
    if (n < 1) break;
    x_k = lin_combine(n, l, simplex);
    xnorm_prev = xnorm;
    xnorm = t_sqrt(dt3(x_k, x_k));
    if (n == 4) break;
  }
  r.separated = false;
  r.x1 = n == 0 ? x1_0 : lin_combine(n, l, simplex1);
  r.x2 = n == 0 ? x2_0 : lin_combine(n, l, simplex2);
  if (xnorm > 0.f) {
    f3 dir = x_k / xnorm;
    SupportPoint<Real> sp1 = Cfg::support(g1, -dir), sp2 = Cfg::support(g2, dir);
    r.separated = dt3(x_k, sp1.point - sp2.point) > 0.f;
  }
  r.dist = (n == 4 && !r.separated) ? Real(0.f) : xnorm;
  r.dim = n;
  for (int i = 0; i < 4; i++) {
    r.simplex[i] = simplex[i]; r.simplex1[i] = simplex1[i]; r.simplex2[i] = simplex2[i];
    if constexpr (Cfg::TRACK_SUBDIST)
      r.sidx1[i] = si1[i] < -1 ? -1 : si1[i];
    else
      r.sidx1[i] = si1[i];
    r.sidx2[i] = si2[i];
  }
  r.index1 = g1.index;
  r.index2 = g2.index;
}

template <class Cfg>
__device__ __noinline__ void cv_gjk_ool(typename Cfg::Real tol, int iters, typename Cfg::CGeom& g1,
                                        typename Cfg::CGeom& g2, V3<typename Cfg::Real> x1_0,
                                        V3<typename Cfg::Real> x2_0, typename Cfg::Real cutoff, bool disc,
                                        GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r) {
  cv_gjk_body<Cfg>(tol, iters, g1, g2, x1_0, x2_0, cutoff, disc, r);
}
template <class Cfg>
__device__ __forceinline__ void cv_gjk(typename Cfg::Real tol, int iters, typename Cfg::CGeom& g1,
                                       typename Cfg::CGeom& g2, V3<typename Cfg::Real> x1_0,
                                       V3<typename Cfg::Real> x2_0, typename Cfg::Real cutoff, bool disc,
                                       GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r) {
  if constexpr (Cfg::OUTLINE_GJK) cv_gjk_ool<Cfg>(tol, iters, g1, g2, x1_0, x2_0, cutoff, disc, r);
  else cv_gjk_body<Cfg>(tol, iters, g1, g2, x1_0, x2_0, cutoff, disc, r);
}

// ---------------------------------------------------------------- EPA polytope
template <class Real, int EpaIters>
struct Polytope {
  static constexpr int kNV = 10 + 2 * EpaIters;
  static constexpr int kNF = 6 + 5 * EpaIters;
  static constexpr int kNH = 24;
  static constexpr int kNHC = 24 + (EpaIters > 35 ? EpaIters - 35 : 0);
  static constexpr int kSTK = 128;

  V3<Real> vert[kNV];
  int vidx[kNV];
  int nvert;
  V3<Real> center;
  unsigned face[kNF];
  V3<Real> face_pr[kNF];
  Real face_norm2[kNF];
  int nface;
  int horizon[kNH];
  int nhorizon;
  int status;
#if CV_EPA_C
  short adj[kNF][3];
  short findex[kNF];
  short fmap[kNF];
  int nmap;
  short hzf[kNHC];
  signed char hze[kNHC];
  int nhz;
#endif
};

__device__ __forceinline__ void face_verts(unsigned f, int* v) {
  v[0] = f & 0x3FF; v[1] = (f >> 10) & 0x3FF; v[2] = (f >> 20) & 0x3FF;
}
__device__ __forceinline__ bool face_deleted(unsigned f) { return f & FACE_DELETED; }
__device__ __forceinline__ bool face_invalid(unsigned f) { return f & (FACE_DELETED | FACE_INVALID); }

template <class Real, int EpaIters>
__device__ Real attach_face(Polytope<Real, EpaIters>& pt, int idx, int v1, int v2, int v3) {
  if (pt.nface == Polytope<Real, EpaIters>::kNF) return Real(0.f);
  V3<Real> p1 = pt.vert[2 * v1] - pt.vert[2 * v1 + 1],
           p2 = pt.vert[2 * v2] - pt.vert[2 * v2 + 1],
           p3 = pt.vert[2 * v3] - pt.vert[2 * v3 + 1], r;
  if (proj_origin_plane(p3, p2, p1, &r)) return Real(0.f);
  if (dt3(r, p1 - pt.center) < 0.f) r = -r;
  pt.face[idx] = (unsigned)(v1 + (v2 << 10) + (v3 << 20));
  pt.face_pr[idx] = r;
  pt.face_norm2[idx] = dt3(r, r);
  return pt.face_norm2[idx];
}

template <class Cfg>
__device__ void epa_support(Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt, int idx,
                            typename Cfg::CGeom& g1, typename Cfg::CGeom& g2,
                            V3<typename Cfg::Real> dir, int* i1, int* i2) {
  SupportPoint<typename Cfg::Real> sp = Cfg::support(g1, dir);
  pt.vert[2 * idx] = sp.point; pt.vidx[2 * idx] = sp.vidx; *i1 = sp.cached;
  sp = Cfg::support(g2, -dir);
  pt.vert[2 * idx + 1] = sp.point; pt.vidx[2 * idx + 1] = sp.vidx; *i2 = sp.cached;
}

template <class Real, int EpaIters, bool TrackSubdist>
__device__ void replace_simplex3(const Polytope<Real, EpaIters>& pt, int v1, int v2, int v3,
                                 GJKResult<Real, TrackSubdist>& r) {
  const int v[3] = {v1, v2, v3};
  for (int i = 0; i < 3; i++) {
    r.simplex1[i] = pt.vert[2 * v[i]];
    r.simplex2[i] = pt.vert[2 * v[i] + 1];
    r.simplex[i] = r.simplex1[i] - r.simplex2[i];
    r.sidx1[i] = pt.vidx[2 * v[i]];
    r.sidx2[i] = pt.vidx[2 * v[i] + 1];
  }
}

template <class Real>
__device__ void rotmat120(V3<Real> axis, Real* R) {
  Real n = nm3(axis), u1 = axis.x / n, u2 = axis.y / n, u3 = axis.z / n;
  const Real s = Real(0.86602540378f), c = Real(-0.5f);
  R[0] = c + u1 * u1 * (1.f - c); R[1] = u1 * u2 * (1.f - c) - u3 * s; R[2] = u1 * u3 * (1.f - c) + u2 * s;
  R[3] = u2 * u1 * (1.f - c) + u3 * s; R[4] = c + u2 * u2 * (1.f - c); R[5] = u2 * u3 * (1.f - c) - u1 * s;
  R[6] = u1 * u3 * (1.f - c) - u2 * s; R[7] = u2 * u3 * (1.f - c) + u1 * s; R[8] = c + u3 * u3 * (1.f - c);
}

template <class Real>
__device__ int ray_triangle(V3<Real> v1, V3<Real> v2, V3<Real> v3, V3<Real> v4, V3<Real> v5) {
  Real vol1 = det3f(v3 - v1, v4 - v1, v2 - v1),
       vol2 = det3f(v4 - v1, v5 - v1, v2 - v1),
       vol3 = det3f(v5 - v1, v3 - v1, v2 - v1);
  if (vol1 >= 0.f && vol2 >= 0.f && vol3 >= 0.f) return 1;
  if (vol1 <= 0.f && vol2 <= 0.f && vol3 <= 0.f) return -1;
  return 0;
}

template <class Real>
__device__ V3<Real> tri_affine(V3<Real> v1, V3<Real> v2, V3<Real> v3, V3<Real> p) {
  Real M_14 = v2.y * v3.z - v2.z * v3.y - v1.y * v3.z + v1.z * v3.y + v1.y * v2.z - v1.z * v2.y;
  Real M_24 = v2.x * v3.z - v2.z * v3.x - v1.x * v3.z + v1.z * v3.x + v1.x * v2.z - v1.z * v2.x;
  Real M_34 = v2.x * v3.y - v2.y * v3.x - v1.x * v3.y + v1.y * v3.x + v1.x * v2.y - v1.y * v2.x;
  Real M_max;
  int x, y;
  Real mu1 = t_fabs(M_14), mu2 = t_fabs(M_24), mu3 = t_fabs(M_34);
  if (mu1 >= mu2 && mu1 >= mu3) { M_max = M_14; x = 1; y = 2; }
  else if (mu2 >= mu3) { M_max = M_24; x = 0; y = 2; }
  else { M_max = M_34; x = 0; y = 1; }
  Real px = cget(p, x), py = cget(p, y), ax = cget(v1, x), ay = cget(v1, y),
       bx = cget(v2, x), by = cget(v2, y), cx = cget(v3, x), cy = cget(v3, y);
  Real C31 = px * by + py * cx + bx * cy - px * cy - py * bx - cx * by;
  Real C32 = px * cy + py * ax + cx * ay - px * ay - py * cx - ax * cy;
  Real C33 = px * ay + py * bx + ax * by - px * by - py * ax - bx * ay;
  return mk3<Real>(C31 / M_max, C32 / M_max, C33 / M_max);
}

template <class Real>
__device__ bool tri_point_intersect(V3<Real> v1, V3<Real> v2, V3<Real> v3, V3<Real> p) {
  V3<Real> c = tri_affine(v1, v2, v3, p);
  if (c.x < 0.f || c.y < 0.f || c.z < 0.f) return false;
  V3<Real> pr = mk3<Real>(v1.x * c.x + v2.x * c.y + v3.x * c.z,
                          v1.y * c.x + v2.y * c.y + v3.y * c.z,
                          v1.z * c.x + v2.z * c.y + v3.z * c.z);
  return nm3(pr - p) < CV_MINVAL;
}

template <class Real>
__device__ bool same_side(V3<Real> p0, V3<Real> p1, V3<Real> p2, V3<Real> p3) {
  V3<Real> n = cr3(p1 - p0, p2 - p0);
  Real d1 = dt3(n, p3 - p0), d2 = dt3(n, -p0);
  return (d1 > 0.f && d2 > 0.f) || (d1 < 0.f && d2 < 0.f);
}

template <class Real>
__device__ bool test_tetra(V3<Real> p0, V3<Real> p1, V3<Real> p2, V3<Real> p3) {
  return same_side(p0, p1, p2, p3) && same_side(p1, p2, p3, p0) && same_side(p2, p3, p0, p1) && same_side(p3, p0, p1, p2);
}

template <class Real, int EpaIters>
__device__ int add_edge(Polytope<Real, EpaIters>& pt, int e1, int e2) {
  int n = pt.nhorizon;
  if (n < 0) return -1;
  int edge = (min(e1, e2) << 10) | max(e1, e2);
  for (int i = 0; i < n; i++)
    if (edge == pt.horizon[i]) { pt.horizon[i] = pt.horizon[n - 1]; return n - 1; }
  if (n == Polytope<Real, EpaIters>::kNH) return -1;
  pt.horizon[n] = edge;
  return n + 1;
}

template <class Cfg>
__device__ void polytope2_body(Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                               GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r,
                               typename Cfg::CGeom& g1, typename Cfg::CGeom& g2) {
  using Real = typename Cfg::Real;
  using f3 = V3<Real>;
  using Tol = CcdTol<Cfg::DOUBLE_TOL>;
  f3 diff = r.simplex[1] - r.simplex[0];
  pt.center = 0.5f * (r.simplex[0] + r.simplex[1]);
  Real value = Real(CV_FLOAT_MAX);
  int index = 0;
  for (int i = 0; i < 3; i++)
    if (t_fabs(cget(diff, i)) < value) { value = t_fabs(cget(diff, i)); index = i; }
  f3 e = mk3<Real>(0.f, 0.f, 0.f);
  cset(e, index, Real(1.f));
  f3 d1 = cr3(e, diff);
  Real R[9];
  rotmat120(diff, R);
  f3 d2 = rmul(R, d1), d3 = rmul(R, d2);
  pt.vert[0] = r.simplex1[0]; pt.vert[1] = r.simplex2[0]; pt.vert[2] = r.simplex1[1]; pt.vert[3] = r.simplex2[1];
  pt.vidx[0] = r.sidx1[0]; pt.vidx[1] = r.sidx2[0]; pt.vidx[2] = r.sidx1[1]; pt.vidx[3] = r.sidx2[1];
  int i1, i2;
  epa_support<Cfg>(pt, 2, g1, g2, d1 / nm3(d1), &i1, &i2);
#if CV_EPA_C
  g1.index = i1; g2.index = i2;
#endif
  epa_support<Cfg>(pt, 3, g1, g2, d2 / nm3(d2), &i1, &i2);
#if CV_EPA_C
  g1.index = i1; g2.index = i2;
#endif
  epa_support<Cfg>(pt, 4, g1, g2, d3 / nm3(d3), &i1, &i2);
#if CV_EPA_C
  g1.index = i1; g2.index = i2;
#endif
  const int F[6][3] = {{0, 2, 3}, {0, 4, 2}, {0, 3, 4}, {1, 3, 2}, {1, 2, 4}, {1, 4, 3}};
  for (int f = 0; f < 6; f++)
    if (attach_face(pt, f, F[f][0], F[f][1], F[f][2]) < Tol::min_dist2()) {
      pt.status = -1;
      replace_simplex3(pt, F[f][0], F[f][1], F[f][2], r);
      return;
    }
  f3 v2 = pt.vert[4] - pt.vert[5], v3 = pt.vert[6] - pt.vert[7], v4 = pt.vert[8] - pt.vert[9];
  if (!ray_triangle(r.simplex[0], r.simplex[1], v2, v3, v4)) { pt.status = 1; return; }
  pt.nvert = 5; pt.nface = 6; pt.status = 0;
}

template <class Cfg>
__device__ __noinline__ void polytope2_ool(Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                                           GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r,
                                           typename Cfg::CGeom& g1, typename Cfg::CGeom& g2) {
  polytope2_body<Cfg>(pt, r, g1, g2);
}
template <class Cfg>
__device__ __forceinline__ void polytope2(Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                                          GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r,
                                          typename Cfg::CGeom& g1, typename Cfg::CGeom& g2) {
  if constexpr (Cfg::OUTLINE_GJK) polytope2_ool<Cfg>(pt, r, g1, g2);
  else polytope2_body<Cfg>(pt, r, g1, g2);
}

template <class Cfg>
__device__ void polytope3(Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                          const GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r,
                          typename Cfg::CGeom& g1, typename Cfg::CGeom& g2) {
  using Real = typename Cfg::Real;
  using f3 = V3<Real>;
  using Tol = CcdTol<Cfg::DOUBLE_TOL>;
  pt.center = (r.simplex[0] + r.simplex[1] + r.simplex[2]) * (1.f / 3.f);
  f3 n = cr3(r.simplex[1] - r.simplex[0], r.simplex[2] - r.simplex[0]);
  Real norm = nm3(n);
  if (norm < CV_MINVAL) { pt.status = 2; return; }
  n = n / norm;
  for (int i = 0; i < 3; i++) {
    pt.vert[2 * i] = r.simplex1[i]; pt.vert[2 * i + 1] = r.simplex2[i];
    pt.vidx[2 * i] = r.sidx1[i]; pt.vidx[2 * i + 1] = r.sidx2[i];
  }
  int i1, i2;
  epa_support<Cfg>(pt, 3, g1, g2, -n, &i1, &i2);
#if CV_EPA_C
  g1.index = i1; g2.index = i2;
#endif
  epa_support<Cfg>(pt, 4, g1, g2, n, &i1, &i2);
#if CV_EPA_C
  g1.index = i1; g2.index = i2;
#endif
  f3 v1 = r.simplex[0], v2 = r.simplex[1], v3 = r.simplex[2],
     v4 = pt.vert[6] - pt.vert[7], v5 = pt.vert[8] - pt.vert[9];
  if (tri_point_intersect(v1, v2, v3, v4)) { pt.status = 3; return; }
  if (tri_point_intersect(v1, v2, v3, v5)) { pt.status = 4; return; }
#if CV_EPA_C
  if (dt3(n, v5 - v1) < Tol::min_epatol() || dt3(-n, v4 - v1) < Tol::min_epatol()) { pt.status = 5; return; }
#else
  if (r.dist > 1e-5f && !test_tetra(v1, v2, v3, v4) && !test_tetra(v1, v2, v3, v5)) { pt.status = 5; return; }
#endif
  const int F[6][3] = {{4, 0, 1}, {4, 2, 0}, {4, 1, 2}, {3, 1, 0}, {3, 0, 2}, {3, 2, 1}};
  for (int f = 0; f < 6; f++)
    if (attach_face(pt, f, F[f][0], F[f][1], F[f][2]) < Tol::min_dist3()) { pt.status = 6 + f; return; }
  pt.nvert = 5; pt.nface = 6; pt.status = 0;
}

template <class Cfg>
__device__ void polytope4(Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                          GJKResult<typename Cfg::Real, Cfg::TRACK_SUBDIST>& r) {
  using Real = typename Cfg::Real;
  using Tol = CcdTol<Cfg::DOUBLE_TOL>;
  pt.center = 0.25f * (r.simplex[0] + r.simplex[1] + r.simplex[2] + r.simplex[3]);
  for (int i = 0; i < 4; i++) {
    pt.vert[2 * i] = r.simplex1[i]; pt.vert[2 * i + 1] = r.simplex2[i];
    pt.vidx[2 * i] = r.sidx1[i]; pt.vidx[2 * i + 1] = r.sidx2[i];
  }
  const int F[4][3] = {{0, 1, 2}, {0, 3, 1}, {0, 2, 3}, {3, 2, 1}};
  Real dist[4];
  int idx = 0;
  for (int f = 0; f < 4; f++) {
    dist[f] = attach_face(pt, f, F[f][0], F[f][1], F[f][2]);
    if (dist[f] < Tol::min_dist4()) { pt.status = -1; replace_simplex3(pt, F[f][0], F[f][1], F[f][2], r); return; }
    if (f == 1) idx = dist[0] < dist[1] ? 0 : 1;
    else if (f > 1) idx = dist[f] < dist[idx] ? f : idx;
  }
  if (!test_tetra(r.simplex[0], r.simplex[1], r.simplex[2], r.simplex[3])) {
    if (CV_EPA_C || dist[idx] > CV_MINVAL) { pt.status = 12; return; }
    pt.status = -1;
    replace_simplex3(pt, F[idx][0], F[idx][1], F[idx][2], r);
    return;
  }
  pt.nvert = 4; pt.nface = 4; pt.status = 0;
}

template <class Cfg>
__device__ int cv_epa(typename Cfg::Real tol, int iters, Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                      typename Cfg::CGeom& g1, typename Cfg::CGeom& g2, bool disc) {
  using Real = typename Cfg::Real;
  using f3 = V3<Real>;
  using Tol = CcdTol<Cfg::DOUBLE_TOL>;
  using PT = Polytope<Real, Cfg::EPA_ITERS>;
  Real upper = Real(CV_FLOAT_MAX), upper2 = Real(CV_FLOAT_MAX);
  int idx = -1, pidx = -1;
  Real epsilon = disc ? Real(Tol::min_epatol()) : tol;
  int nvalid = pt.nface;
  iters = min(iters, 1000);
  for (int it = 0; it < iters; it++) {
    pidx = idx;
    idx = -1;
    Real lower2 = Real(CV_FLOAT_MAX);
    for (int i = 0; i < pt.nface; i++)
      if (!face_invalid(pt.face[i]) && pt.face_norm2[i] < lower2) { idx = i; lower2 = pt.face_norm2[i]; }
    if (lower2 > upper2 || idx < 0) { idx = pidx; break; }
    if (lower2 <= 0.f) break;
    Real lower = t_sqrt(lower2);
    int wi = pt.nvert;
    if (2 * wi + 1 >= PT::kNV) break;
    f3 face_pr = pt.face_pr[idx];
    int i1, i2;
    epa_support<Cfg>(pt, wi, g1, g2, face_pr / lower, &i1, &i2);
    f3 w = pt.vert[2 * wi] - pt.vert[2 * wi + 1];
    g1.index = i1; g2.index = i2;
    pt.nvert++;
    Real upper_k = dt3(face_pr, w) / lower;
    if (upper_k < upper) { upper = upper_k; upper2 = upper * upper; }
    if (upper - lower < epsilon) break;
    if (disc) {
      bool rep = false;
      for (int i = 0; i < pt.nvert - 1; i++)
        if (pt.vidx[2 * i] == pt.vidx[2 * wi] && pt.vidx[2 * i + 1] == pt.vidx[2 * wi + 1]) { rep = true; break; }
      if (rep) break;
    }
    nvalid--;
    pt.face[idx] |= FACE_DELETED;
    int fv[3];
    face_verts(pt.face[idx], fv);
    pt.nhorizon = add_edge(pt, fv[0], fv[1]);
    pt.nhorizon = add_edge(pt, fv[1], fv[2]);
    pt.nhorizon = add_edge(pt, fv[2], fv[0]);
    if (pt.nhorizon == -1) { idx = -1; break; }
    for (int i = 0; i < pt.nface; i++) {
      if (face_deleted(pt.face[i])) continue;
      if (dt3(pt.face_pr[i], w) - pt.face_norm2[i] > Tol::vis_tol()) {
        if (!face_invalid(pt.face[i])) nvalid--;
        pt.face[i] |= FACE_DELETED;
        face_verts(pt.face[i], fv);
        pt.nhorizon = add_edge(pt, fv[0], fv[1]);
        pt.nhorizon = add_edge(pt, fv[1], fv[2]);
        pt.nhorizon = add_edge(pt, fv[2], fv[0]);
        if (pt.nhorizon == -1) { idx = -1; break; }
      }
    }
    for (int i = 0; i < pt.nhorizon && idx != -1; i++) {
      int e0 = pt.horizon[i] & 0x3FF, e1 = (pt.horizon[i] >> 10) & 0x3FF;
      Real d2 = attach_face(pt, pt.nface, wi, e0, e1);
      if (d2 == 0.f) { idx = -1; break; }
      pt.nface++;
      if (d2 >= lower2 && d2 <= upper2) nvalid++;
      else pt.face[pt.nface - 1] |= FACE_INVALID;
    }
    if (nvalid == 0 || idx == -1) break;
    pt.nhorizon = 0;
  }
  return idx;
}

#if CV_EPA_C
template <class Real, int EpaIters>
__device__ void epa_c_start(Polytope<Real, EpaIters>& pt) {
  const short A6[6][3] = {{1, 3, 2}, {2, 4, 0}, {0, 5, 1}, {5, 0, 4}, {3, 1, 5}, {4, 2, 3}};
  const short A4[4][3] = {{1, 3, 2}, {2, 3, 0}, {0, 3, 1}, {2, 0, 1}};
  for (int f = 0; f < pt.nface; f++) {
    for (int k = 0; k < 3; k++) pt.adj[f][k] = pt.nface == 6 ? A6[f][k] : A4[f][k];
    pt.fmap[f] = (short)f;
    pt.findex[f] = (short)f;
  }
  pt.nmap = pt.nface;
  pt.nhz = 0;
}
template <class Real, int EpaIters>
__device__ __forceinline__ void epa_c_delete(Polytope<Real, EpaIters>& pt, int f) {
  const int i = pt.findex[f];
  if (i >= 0) {
    pt.fmap[i] = pt.fmap[--pt.nmap];
    pt.findex[pt.fmap[i]] = (short)i;
  }
  pt.findex[f] = -2;
}
template <class Real, int EpaIters>
__device__ __forceinline__ int epa_c_get_edge(const Polytope<Real, EpaIters>& pt, int f, int vertex) {
  int v[3];
  face_verts(pt.face[f], v);
  return v[0] == vertex ? 0 : (v[1] == vertex ? 1 : 2);
}
template <class Real, int EpaIters>
__device__ __forceinline__ int epa_c_add_edge(Polytope<Real, EpaIters>& pt, int f, int e) {
  const int i = pt.nhz++;
  if (i < Polytope<Real, EpaIters>::kNHC) { pt.hzf[i] = (short)f; pt.hze[i] = (signed char)e; return 1; }
  return 0;
}
template <class Real, int EpaIters>
__device__ int epa_c_horizon(Polytope<Real, EpaIters>& pt, int face, V3<Real> w) {
  using PT = Polytope<Real, EpaIters>;
  short sf[PT::kSTK];
  signed char se[PT::kSTK], spos[PT::kSTK], sret[PT::kSTK], si[PT::kSTK], sedge[PT::kSTK];
  int sv[PT::kSTK][3];
  int sp = 0;
  epa_c_delete(pt, face);
  sf[0] = (short)face; se[0] = -1; spos[0] = 0; sret[0] = 0;
  face_verts(pt.face[face], sv[0]);
  sp = 1;
  while (sp > 0) {
    const int t = sp - 1;
    const int n = se[t] < 0 ? 3 : 2;
    if (spos[t] == n) {
      const int r = sret[t];
      if (--sp == 0) return r;
      const int p = sp - 1;
      if (r < 0) sret[p] = -1;
      spos[p]++;
      continue;
    }
    const int i = se[t] < 0 ? spos[t] : (se[t] + 1 + spos[t]) % 3;
    const int a = pt.adj[sf[t]][i];
    if (pt.findex[a] <= -2) { spos[t]++; continue; }
    const int ae = epa_c_get_edge(pt, a, sv[t][(i + 1) % 3]);
    if (dt3(pt.face_pr[a], w) - pt.face_norm2[a] > CV_MINVAL) {
      if (sp == PT::kSTK) return -1;
      si[t] = (signed char)i; sedge[t] = (signed char)ae;
      epa_c_delete(pt, a);
      sf[sp] = (short)a; se[sp] = (signed char)ae; spos[sp] = 0; sret[sp] = 1;
      face_verts(pt.face[a], sv[sp]);
      sp++;
    } else {
      if (!epa_c_add_edge(pt, a, ae)) sret[t] = -1;
      spos[t]++;
    }
  }
  return 0;
}
template <class Cfg>
__device__ int cv_epa_c(typename Cfg::Real tol, int iters, Polytope<typename Cfg::Real, Cfg::EPA_ITERS>& pt,
                        typename Cfg::CGeom& g1, typename Cfg::CGeom& g2, bool disc) {
  using Real = typename Cfg::Real;
  using f3 = V3<Real>;
  using Tol = CcdTol<Cfg::DOUBLE_TOL>;
  using PT = Polytope<Real, Cfg::EPA_ITERS>;
  epa_c_start(pt);
  Real upper = Real(CV_FLOAT_MAX), upper2 = Real(CV_FLOAT_MAX);
  int face = -1, pface = -1;
  const Real tolerance = disc ? Real(Tol::min_epatol()) : tol;
  const int kmax = iters < 1000 ? iters : 1000;
  for (int k = 0; k < kmax; k++) {
    pface = face;
    face = -1;
    Real lower2 = Real(CV_FLOAT_MAX);
    for (int i = 0; i < pt.nmap; i++)
      if (pt.face_norm2[pt.fmap[i]] < lower2) { face = pt.fmap[i]; lower2 = pt.face_norm2[face]; }
    if (lower2 > upper2 || face < 0) { face = pface; break; }
    if (lower2 <= 0.f) break;
    const Real lower = t_sqrt(lower2);
    const int wi = pt.nvert;
    if (2 * wi + 1 >= PT::kNV) break;
    int i1, i2;
    epa_support<Cfg>(pt, wi, g1, g2, pt.face_pr[face] / lower, &i1, &i2);
    g1.index = i1; g2.index = i2;
    pt.nvert++;
    const f3 w = pt.vert[2 * wi] - pt.vert[2 * wi + 1];
    const Real upper_k = dt3(pt.face_pr[face], w) / lower;
    if (upper_k < upper) { upper = upper_k; upper2 = upper * upper; }
    if (upper - lower < tolerance) {
      if (k == 0 && upper < lower - 1e-10f) { face = -1; pt.status = 1; }
      break;
    }
    if (disc) {
      int i = 0;
      const int nv = pt.nvert - 1;
      for (; i < nv; i++)
        if (pt.vidx[2 * i] == pt.vidx[2 * wi] && pt.vidx[2 * i + 1] == pt.vidx[2 * wi + 1]) break;
      if (i != nv) break;
    }
    if (epa_c_horizon(pt, face, w) < 0) { face = -1; break; }
    if (pt.nhz < 3) { face = -1; break; }
    const int nfaces = pt.nface, nedges = pt.nhz;
    if (nedges > PT::kNF - nfaces) break;
    bool bad = false;
    for (int e = 0; e < nedges; e++) {
      const int cur = nfaces + e, prev = e == 0 ? nfaces + nedges - 1 : cur - 1, next = nfaces + (e + 1) % nedges;
      const int hf = pt.hzf[e], he = pt.hze[e];
      int hv[3];
      face_verts(pt.face[hf], hv);
      const int v1 = hv[he], v2 = hv[(he + 1) % 3];
      pt.adj[hf][he] = (short)cur;
      const Real d2 = attach_face(pt, cur, wi, v2, v1);
      pt.nface++;
      pt.adj[cur][0] = (short)prev; pt.adj[cur][1] = (short)hf; pt.adj[cur][2] = (short)next;
      pt.findex[cur] = -1;
      if (d2 == 0.f) { bad = true; break; }
      if (d2 >= lower2 && d2 <= upper2) {
        const int m = pt.nmap++;
        pt.fmap[m] = (short)cur;
        pt.findex[cur] = (short)m;
      }
    }
    if (bad) { face = -1; break; }
    pt.nhz = 0;
    if (!pt.nmap || face < 0) break;
  }
  return face;
}
#endif

template <class Real, int EpaIters>
__device__ Real epa_witness(const Polytope<Real, EpaIters>& pt, int idx, V3<Real>* x1, V3<Real>* x2) {
  int fv[3];
  face_verts(pt.face[idx], fv);
  V3<Real> v1 = pt.vert[2 * fv[0]] - pt.vert[2 * fv[0] + 1],
           v2 = pt.vert[2 * fv[1]] - pt.vert[2 * fv[1] + 1],
           v3 = pt.vert[2 * fv[2]] - pt.vert[2 * fv[2] + 1];
  V3<Real> c = tri_affine(v1, v2, v3, pt.face_pr[idx]);
  v1 = pt.vert[2 * fv[0] + 1]; v2 = pt.vert[2 * fv[1] + 1]; v3 = pt.vert[2 * fv[2] + 1];
  *x2 = mk3<Real>(v1.x * c.x + v2.x * c.y + v3.x * c.z, v1.y * c.x + v2.y * c.y + v3.y * c.z, v1.z * c.x + v2.z * c.y + v3.z * c.z);
  v1 = pt.vert[2 * fv[0]]; v2 = pt.vert[2 * fv[1]]; v3 = pt.vert[2 * fv[2]];
  *x1 = mk3<Real>(v1.x * c.x + v2.x * c.y + v3.x * c.z, v1.y * c.x + v2.y * c.y + v3.y * c.z, v1.z * c.x + v2.z * c.y + v3.z * c.z);
  return -t_sqrt(pt.face_norm2[idx]);
}

// ---------------------------------------------------------------- shared multicontact geometry
template <class Real, int EpaIters>
__device__ int feature_dim(const int* fv, const Polytope<Real, EpaIters>& pt, int off, int* fi, V3<Real>* fx) {
  int v1i = pt.vidx[2 * fv[0] + off], v2i = pt.vidx[2 * fv[1] + off], v3i = pt.vidx[2 * fv[2] + off];
  fi[0] = v1i; fi[1] = v2i; fi[2] = v3i;
  fx[0] = pt.vert[2 * fv[0] + off]; fx[1] = pt.vert[2 * fv[1] + off]; fx[2] = pt.vert[2 * fv[2] + off];
  if (v1i != v2i) return (v3i == v1i || v3i == v2i) ? 2 : 3;
  fi[1] = v3i;
  fx[1] = pt.vert[2 * fv[2] + off];
  return v1i != v3i ? 2 : 1;
}

template <class Real>
__device__ __forceinline__ V3<Real> box_fn(int i) {
  return mk3<Real>(i == 0 ? Real(1.f) : (i == 1 ? Real(-1.f) : Real(0.f)),
                   i == 2 ? Real(1.f) : (i == 3 ? Real(-1.f) : Real(0.f)),
                   i == 4 ? Real(1.f) : (i == 5 ? Real(-1.f) : Real(0.f)));
}

template <class Real, bool DoubleTol>
__device__ int box_normals2(const Real* R, V3<Real> n, V3<Real>* nout, int* iout) {
  V3<Real> ln = nz3(rtmul(R, n));
  for (int i = 0; i < 6; i++)
    if (dt3(ln, box_fn<Real>(i)) > CcdTol<DoubleTol>::face_tol()) {
      nout[0] = rmul(R, box_fn<Real>(i)); iout[0] = i; return 1;
    }
  return 0;
}

template <class Real, bool DoubleTol>
__device__ int box_normals(int dim, const int* fi, const Real* R, V3<Real> dir, V3<Real>* nout, int* iout) {
  int v1 = fi[0], v2 = fi[1], v3 = fi[2];
  if (dim == 3) {
    int c = 0;
    Real x = Real(float((v1 & 1) && (v2 & 1) && (v3 & 1))) - Real(float(!(v1 & 1) && !(v2 & 1) && !(v3 & 1)));
    Real y = Real(float((v1 & 2) && (v2 & 2) && (v3 & 2))) - Real(float(!(v1 & 2) && !(v2 & 2) && !(v3 & 2)));
    Real z = Real(float((v1 & 4) && (v2 & 4) && (v3 & 4))) - Real(float(!(v1 & 4) && !(v2 & 4) && !(v3 & 4)));
    nout[0] = rmul(R, mk3<Real>(x, y, z));
    Real sgn = x + y + z;
    if (x != 0.f) iout[c++] = 0;
    if (y != 0.f) iout[c++] = 2;
    if (z != 0.f) iout[c++] = 4;
    if (sgn == -1.f) iout[0] = iout[0] + 1;
    if (c == 1) return 1;
    return box_normals2<Real, DoubleTol>(R, dir, nout, iout);
  }
  if (dim == 2) {
    int c = 0;
    Real x = Real(float((v1 & 1) && (v2 & 1))) - Real(float(!(v1 & 1) && !(v2 & 1)));
    Real y = Real(float((v1 & 2) && (v2 & 2))) - Real(float(!(v1 & 2) && !(v2 & 2)));
    Real z = Real(float((v1 & 4) && (v2 & 4))) - Real(float(!(v1 & 4) && !(v2 & 4)));
    if (x != 0.f) { nout[c] = rmul(R, mk3<Real>(x, 0.f, 0.f)); iout[c] = x > 0.f ? 0 : 1; c++; }
    if (y != 0.f) { nout[c] = rmul(R, mk3<Real>(0.f, y, 0.f)); iout[c] = y > 0.f ? 2 : 3; c++; }
    if (z != 0.f) { nout[c] = rmul(R, mk3<Real>(0.f, 0.f, z)); iout[c] = z > 0.f ? 4 : 5; c++; }
    if (c == 1 || c == 2) return c;
    return box_normals2<Real, DoubleTol>(R, dir, nout, iout);
  }
  if (dim == 1) {
    Real x = (v1 & 1) ? Real(1.f) : Real(-1.f),
         y = (v1 & 2) ? Real(1.f) : Real(-1.f),
         z = (v1 & 4) ? Real(1.f) : Real(-1.f);
    nout[0] = rmul(R, mk3<Real>(x, 0.f, 0.f)); nout[1] = rmul(R, mk3<Real>(0.f, y, 0.f)); nout[2] = rmul(R, mk3<Real>(0.f, 0.f, z));
    iout[0] = x > 0.f ? 0 : 1; iout[1] = y > 0.f ? 2 : 3; iout[2] = z > 0.f ? 4 : 5;
    return 3;
  }
  return 0;
}

template <class Real, class Geom>
__device__ int box_face(const Geom& g, int idx, V3<Real>* f) {
  const Real sx = g.size.x, sy = g.size.y, sz = g.size.z;
  V3<Real> c[4];
  if (idx == 0) { c[0] = mk3<Real>(sx, sy, sz); c[1] = mk3<Real>(sx, sy, -sz); c[2] = mk3<Real>(sx, -sy, -sz); c[3] = mk3<Real>(sx, -sy, sz); }
  else if (idx == 1) { c[0] = mk3<Real>(-sx, sy, -sz); c[1] = mk3<Real>(-sx, sy, sz); c[2] = mk3<Real>(-sx, -sy, sz); c[3] = mk3<Real>(-sx, -sy, -sz); }
  else if (idx == 2) { c[0] = mk3<Real>(-sx, sy, -sz); c[1] = mk3<Real>(sx, sy, -sz); c[2] = mk3<Real>(sx, sy, sz); c[3] = mk3<Real>(-sx, sy, sz); }
  else if (idx == 3) { c[0] = mk3<Real>(-sx, -sy, sz); c[1] = mk3<Real>(sx, -sy, sz); c[2] = mk3<Real>(sx, -sy, -sz); c[3] = mk3<Real>(-sx, -sy, -sz); }
  else if (idx == 4) { c[0] = mk3<Real>(-sx, sy, sz); c[1] = mk3<Real>(sx, sy, sz); c[2] = mk3<Real>(sx, -sy, sz); c[3] = mk3<Real>(-sx, -sy, sz); }
  else if (idx == 5) { c[0] = mk3<Real>(sx, sy, -sz); c[1] = mk3<Real>(-sx, sy, -sz); c[2] = mk3<Real>(-sx, -sy, -sz); c[3] = mk3<Real>(sx, -sy, -sz); }
  else return 0;
  for (int i = 0; i < 4; i++) f[i] = rmul(g.R, c[i]) + g.pos;
  return 4;
}

template <class Real>
__device__ __forceinline__ Real area4(V3<Real> a, V3<Real> b, V3<Real> c, V3<Real> d) {
  return 0.5f * nm3(cr3(a - c, b - d));
}

template <class Real>
__device__ void polygon_quad(const V3<Real>* p, int np, int* q) {
  int b = 1, c = 2, d = 3;
  q[0] = 0; q[1] = b; q[2] = c; q[3] = d;
  Real m = area4(p[0], p[b], p[c], p[d]);
  for (int a = 0; a < np; a++) {
    while (true) {
      Real m_next = area4(p[a], p[b], p[c], p[(d + 1) % np]);
      if (m_next <= m) break;
      m = m_next; d = (d + 1) % np; q[0] = a; q[1] = b; q[2] = c; q[3] = d;
      while (true) {
        m_next = area4(p[a], p[b], p[(c + 1) % np], p[d]);
        if (m_next <= m) break;
        m = m_next; c = (c + 1) % np; q[0] = a; q[1] = b; q[2] = c; q[3] = d;
      }
      while (true) {
        m_next = area4(p[a], p[(b + 1) % np], p[c], p[d]);
        if (m_next <= m) break;
        m = m_next; b = (b + 1) % np; q[0] = a; q[1] = b; q[2] = c; q[3] = d;
      }
    }
    if (b == a) {
      b = (b + 1) % np;
      if (c == b) {
        c = (c + 1) % np;
        if (d == c) d = (d + 1) % np;
      }
    }
  }
}

}  // namespace ccd_tpl
#endif  // DK_CCD_TPL_DEFINED
// @section boxbox
// Box-box native CCD (MuJoCo Warp ccd_kernel + MultiBuf provenance for ccd_box_box_vjp).
// Included at file scope (g1_engine) or inside namespace sbb / tccd (forest_engine).

using f3 = ccd_tpl::V3<float>;
using ccd_tpl::mk3;
using ccd_tpl::ld3;
using ccd_tpl::dt3;
using ccd_tpl::cr3;
using ccd_tpl::nm3;
using ccd_tpl::nz3;
using ccd_tpl::rmul;
using ccd_tpl::rtmul;

struct SbbCfg {
  using Real = float;
  static constexpr int EPA_ITERS = EPA_ITERATIONS;
  static constexpr bool DOUBLE_TOL = false;
  static constexpr bool GJK_HERE = false;
  static constexpr bool TRACK_SUBDIST = false;
  static constexpr bool OUTLINE_GJK = false;
  struct CGeom {
    f3 pos;
    float R[9];
    f3 size;
    int type;
    int index;
  };
  static __device__ __forceinline__ ccd_tpl::SupportPoint<float> support(const CGeom& g, f3 dir) {
    if (g.type == 1) return ccd_tpl::sph_support(g.pos, g.size.x, dir);
    f3 ld = rtmul(g.R, dir);
    if (g.type == 3) return ccd_tpl::box_support(g.pos, g.R, g.size, ld);
    if (g.type == 2) return ccd_tpl::cap_support(g.pos, g.R, g.size, ld);
    ccd_tpl::SupportPoint<float> sp; sp.cached = -1; sp.vidx = -1;
    return sp;
  }
};
using CGeom = SbbCfg::CGeom;
using GJKResult = ccd_tpl::GJKResult<float, false>;
using Polytope = ccd_tpl::Polytope<float, EPA_ITERATIONS>;

struct MultiBuf {
  f3 polygon[2 * NPOLYMAX], clipped[2 * NPOLYMAX], pnormal[NPOLYMAX];
  float pdist[NPOLYMAX];
  int idx1[NMESHDEG], idx2[NMESHDEG];
  f3 n1[NMESHDEG], n2[NMESHDEG], endvert[NMESHDEG], face1[NPOLYMAX], face2[NPOLYMAX];
  unsigned char ptag[2 * NPOLYMAX][2], ctag[2 * NPOLYMAX][2], pin[2 * NPOLYMAX], cin[2 * NPOLYMAX];
  unsigned char otag[4][2];
  int mcase, mi, mj;
};

__device__ int aligned_faces(const f3* a, int la, const f3* b, int lb, int* res) {
  for (int i = 0; i < la; i++)
    for (int j = 0; j < lb; j++)
      if (dt3(a[i], b[j]) < -ccd_tpl::CcdTol<false>::face_tol()) { res[0] = i; res[1] = j; return 1; }
  return 0;
}
__device__ int aligned_face_edge(const f3* edge, int nedge, const f3* face, int nface, int* res) {
  for (int i = 0; i < nface; i++)
    for (int j = 0; j < nedge; j++)
      if (fabsf(dt3(edge[j], face[i])) < ccd_tpl::CcdTol<false>::edge_tol()) { res[0] = j; res[1] = i; return 1; }
  return 0;
}
__device__ int box_edge_normals(int dim, const CGeom& g, f3 v1, f3 v2, int v1i, f3* nout, f3* eout) {
  if (dim == 2) { eout[0] = v2; nout[0] = nz3(v2 - v1); return 1; }
  if (dim == 1) {
    float x = (v1i & 1) ? g.size.x : -g.size.x, y = (v1i & 2) ? g.size.y : -g.size.y, z = (v1i & 4) ? g.size.z : -g.size.z;
    eout[0] = rmul(g.R, mk3(-x, y, z)) + g.pos; nout[0] = nz3(eout[0] - v1);
    eout[1] = rmul(g.R, mk3(x, -y, z)) + g.pos; nout[1] = nz3(eout[1] - v1);
    eout[2] = rmul(g.R, mk3(x, y, -z)) + g.pos; nout[2] = nz3(eout[2] - v1);
    return 3;
  }
  return 0;
}
__device__ __forceinline__ void witness_on_face(f3 v, f3 p, f3 n, f3 dir, f3* w1, f3* w2, float* d) {
  float dist = dt3(v - p, n);
  *w1 = v - fabsf(dist) * dir;
  *w2 = v;
  *d = dist;
}
__device__ int polygon_clip(MultiBuf& mb, const f3* face1, int nface1, const f3* face2, int nface2, f3 n, f3 dir,
                            f3* w1o, f3* w2o, float* dists) {
  if (nface1 < 3) return 0;
  for (int i = 0; i < nface1; i++) {
    f3 a = face1[i], b = face1[(i + 1) % nface1];
    f3 v3 = a + n, res = cr3(b - a, v3 - a);
    mb.pdist[i] = dt3(res, a);
    mb.pnormal[i] = res;
  }
  f3* poly = mb.polygon;
  f3* clip = mb.clipped;
  unsigned char (*ptag)[2] = mb.ptag;
  unsigned char (*ctag)[2] = mb.ctag;
  unsigned char* pin = mb.pin;
  unsigned char* cin = mb.cin;
  int npoly = nface2, nclip = 0;
  for (int i = 0; i < nface2; i++) {
    poly[i] = face2[i];
    if (nface2 == 2) { ptag[i][0] = 24; ptag[i][1] = (unsigned char)(16 + i); pin[i] = 24; }
    else { ptag[i][0] = (unsigned char)((i + nface2 - 1) % nface2); ptag[i][1] = (unsigned char)i;
           pin[i] = (unsigned char)((i + nface2 - 1) % nface2); }
  }
  for (int e = 0; e < nface1; e++) {
    for (int i = 0; i < npoly; i++) {
      const int iq = (i + 1) % npoly;
      f3 P = poly[i], Q = poly[iq];
      const unsigned char li = pin[iq];
      bool in1 = dt3(P - face1[e], mb.pnormal[e]) > -1e-10f, in2 = dt3(Q - face1[e], mb.pnormal[e]) > -1e-10f;
      if (!in1 && !in2) continue;
      if (in1 && in2) {
        if (nclip < 2 * NPOLYMAX) { clip[nclip] = Q; ctag[nclip][0] = ptag[iq][0]; ctag[nclip][1] = ptag[iq][1];
                                    cin[nclip] = li; nclip++; }
        continue;
      }
      float dot = dt3(mb.pnormal[e], Q - P), t = fabsf(dot) < 1e-10f ? CV_FLOAT_MAX : (mb.pdist[e] - dt3(mb.pnormal[e], P)) / dot;
      if (t > -CV_INTERSECT_TOL && t < 1.f + CV_INTERSECT_TOL) {
        t = fminf(fmaxf(t, 0.f), 1.f);
        if (nclip < 2 * NPOLYMAX) { clip[nclip] = P + t * (Q - P); ctag[nclip][0] = li;
                                    ctag[nclip][1] = (unsigned char)(8 + e); cin[nclip] = in1 ? li : (unsigned char)(8 + e);
                                    nclip++; }
      }
      if (in2 && nclip < 2 * NPOLYMAX) { clip[nclip] = Q; ctag[nclip][0] = ptag[iq][0]; ctag[nclip][1] = ptag[iq][1];
                                         cin[nclip] = li; nclip++; }
    }
    f3* tmp = poly; poly = clip; clip = tmp;
    unsigned char (*tt)[2] = ptag; ptag = ctag; ctag = tt;
    unsigned char* ti = pin; pin = cin; cin = ti;
    npoly = nclip;
    nclip = 0;
  }
  int m = npoly;
  npoly = 0;
  for (int i = 0; i < m; i++)
    if (dt3(poly[i] - face1[0], n) <= 0.f) {
      if (npoly != i) { poly[npoly] = poly[i]; ptag[npoly][0] = ptag[i][0]; ptag[npoly][1] = ptag[i][1]; }
      npoly++;
    }
  if (npoly < 1) return 0;
  if (nface2 == 2 && npoly > 2) {
    int b1 = 0, b2 = 1;
    float max_d = 0.f;
    for (int i = 0; i < npoly; i++)
      for (int j = i + 1; j < npoly; j++) {
        f3 df = poly[j] - poly[i];
        float d2 = dt3(df, df);
        if (d2 > max_d) { max_d = d2; b1 = i; b2 = j; }
      }
    witness_on_face(poly[b1], face1[0], n, dir, &w1o[0], &w2o[0], &dists[0]);
    witness_on_face(poly[b2], face1[0], n, dir, &w1o[1], &w2o[1], &dists[1]);
    mb.otag[0][0] = ptag[b1][0]; mb.otag[0][1] = ptag[b1][1]; mb.otag[1][0] = ptag[b2][0]; mb.otag[1][1] = ptag[b2][1];
    return 2;
  }
  if (npoly > 4) {
    int q[4];
    ccd_tpl::polygon_quad(poly, npoly, q);
    for (int i = 0; i < 4; i++) {
      witness_on_face(poly[q[i]], face1[0], n, dir, &w1o[i], &w2o[i], &dists[i]);
      mb.otag[i][0] = ptag[q[i]][0]; mb.otag[i][1] = ptag[q[i]][1];
    }
    return 4;
  }
  for (int i = 0; i < npoly; i++) {
    witness_on_face(poly[i], face1[0], n, dir, &w1o[i], &w2o[i], &dists[i]);
    mb.otag[i][0] = ptag[i][0]; mb.otag[i][1] = ptag[i][1];
  }
  return npoly;
}

__device__ int multicontact(MultiBuf& mb, const Polytope& pt, int fidx, f3 x1, f3 x2, const CGeom& g1,
                            const CGeom& g2, f3* w1, f3* w2, float* dists) {
  w1[0] = x1; w2[0] = x2;
  mb.mcase = 0;
  int fv[3], fi1[3], fi2[3];
  f3 fx1[3], fx2[3];
  ccd_tpl::face_verts(pt.face[fidx], fv);
  int nface1 = ccd_tpl::feature_dim(fv, pt, 0, fi1, fx1), nface2 = ccd_tpl::feature_dim(fv, pt, 1, fi2, fx2);
  f3 dir = x2 - x1, dir_neg = -dir;
  int nn1 = ccd_tpl::box_normals<float, false>(nface1, fi1, g1.R, dir_neg, mb.n1, mb.idx1);
  int nn2 = ccd_tpl::box_normals<float, false>(nface2, fi2, g2.R, dir, mb.n2, mb.idx2);
  int edge1 = 0, edge2 = 0, res[2] = {0, 0};
  int nres = aligned_faces(mb.n1, nn1, mb.n2, nn2, res);
  if (!nres) {
    if (nface1 < 3 && nface1 <= nface2) {
      nn1 = box_edge_normals(nface1, g1, fx1[0], fx1[1], fi1[0], mb.n1, mb.endvert);
      nres = aligned_face_edge(mb.n1, nn1, mb.n2, nn2, res);
      if (!nres) return 1;
      edge1 = 1;
    } else if (nface2 < 3) {
      nn2 = box_edge_normals(nface2, g2, fx2[0], fx2[1], fi2[0], mb.n2, mb.endvert);
      nres = aligned_face_edge(mb.n2, nn2, mb.n1, nn1, res);
      if (!nres) return 1;
      edge2 = 1;
    } else {
      return 1;
    }
  }
  int i = res[0], j = res[1], nf1, nf2;
  mb.mcase = edge1 ? 3 : (edge2 ? 2 : 1); mb.mi = i; mb.mj = j;
  if (edge1) { mb.face1[0] = pt.vert[2 * fv[0]]; mb.face1[1] = mb.endvert[i]; nf1 = 2; }
  else {
    int ind = edge2 ? mb.idx1[j] : mb.idx1[i];
    nf1 = ccd_tpl::box_face<float>(g1, ind, mb.face1);
  }
  if (edge2) { mb.face2[0] = pt.vert[2 * fv[0] + 1]; mb.face2[1] = mb.endvert[i]; nf2 = 2; }
  else nf2 = ccd_tpl::box_face<float>(g2, mb.idx2[j], mb.face2);
  if (edge1) {
    f3 c1[4], c2[4];
    int n = polygon_clip(mb, mb.face2, nf2, mb.face1, nf1, mb.n2[j], -mb.n2[j], c1, c2, dists);
    for (int k = 0; k < n; k++) { w1[k] = c2[k]; w2[k] = c1[k]; }
    return n;
  }
  if (edge2) return polygon_clip(mb, mb.face1, nf1, mb.face2, nf2, mb.n1[j], -mb.n1[j], w1, w2, dists);
  return polygon_clip(mb, mb.face1, nf1, mb.face2, nf2, mb.n1[i], mb.n2[j], w1, w2, dists);
}

#ifndef CSINK_DEFINED
#define CSINK_DEFINED
#define SINK_MAX 8
struct CSink {
  int n, unsupported;
  int slot[SINK_MAX];
  float dist[SINK_MAX], pos[SINK_MAX][3], fr[SINK_MAX][9];
};
#endif
__device__ __forceinline__ void sink_put(CSink& o, int slot, float dist, f3 pc, const float* frame) {
  if (o.n >= SINK_MAX) { o.unsupported |= 4; return; }
  o.slot[o.n] = slot; o.dist[o.n] = dist;
  o.pos[o.n][0] = pc.x; o.pos[o.n][1] = pc.y; o.pos[o.n][2] = pc.z;
  for (int k = 0; k < 9; k++) o.fr[o.n][k] = frame[k];
  o.n++;
}

__device__ __forceinline__ CGeom cgeom_box(const float* p, const float* R, const float* s) {
  CGeom c;
  c.pos = ld3(p);
  for (int k = 0; k < 9; k++) c.R[k] = R[k];
  c.size = ld3(s);
  c.type = 3;
  c.index = -1;
  return c;
}

struct CcdWit {
  int kind;
  f3 v, g[3];
  int own[3];
  f3 nd, xd, dir;
  int od, odir;
  float nsgn;
  f3 a1, e1, a2, e2, c1, c2;
};

__device__ __forceinline__ void tag_plane(int t, int sel, const f3* subj, int nsubj, f3 nsub, int osub, const f3* cf,
                                          int ncf, f3 ncl, int ocl, const CGeom& gs, f3* g, int* own) {
  if (t < 8) { *g = cr3(subj[(t + 1) % nsubj] - subj[t], nsub); *own = osub; return; }
  if (t < 16) { const int e = t - 8; *g = cr3(cf[(e + 1) % ncf] - cf[e], ncl); *own = ocl; return; }
  if (t < 24) { *g = subj[1] - subj[0]; *own = osub; return; }
  f3 d = subj[1] - subj[0];
  float c[3];
  for (int k = 0; k < 3; k++) c[k] = fabsf(gs.R[k] * d.x + gs.R[3 + k] * d.y + gs.R[6 + k] * d.z);
  int ax = (c[0] >= c[1] && c[0] >= c[2]) ? 0 : (c[1] >= c[2] ? 1 : 2);
  const int k = (ax + 1 + sel) % 3;
  *g = mk3(gs.R[k], gs.R[3 + k], gs.R[6 + k]);
  *own = osub;
}

__device__ __noinline__ void ccd_box_box(const float* p1, const float* R1, const float* s1, const float* p2,
                                         const float* R2, const float* s2, CSink& o, int slot = -1,
                                         CcdWit* wit = nullptr) {
  o.n = 0; o.unsupported = 0;
  CGeom g1 = cgeom_box(p1, R1, s1), g2 = cgeom_box(p2, R2, s2);
  const float tol = CCD_TOLERANCE;
  f3 origin = g1.pos;
  g1.pos = mk3(0.f, 0.f, 0.f);
  g2.pos = g2.pos - origin;
  GJKResult r;
  ccd_tpl::cv_gjk<SbbCfg>(tol, GJK_ITERATIONS, g1, g2, g1.pos, g2.pos, 0.f, true, r);
  g1.index = r.index1; g2.index = r.index2;
  if (r.dist > tol || r.dim < 2 || r.separated) return;
  Polytope pt;
  pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0;
  if (r.dim == 2) { ccd_tpl::polytope2<SbbCfg>(pt, r, g1, g2); if (pt.status == -1) r.dim = 3; }
  else if (r.dim == 4) { ccd_tpl::polytope4<SbbCfg>(pt, r); if (pt.status == -1) r.dim = 3; }
  if (r.dim == 3) { pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; ccd_tpl::polytope3<SbbCfg>(pt, r, g1, g2); }
  if (pt.status) return;
#if CV_EPA_C
  const int fidx = ccd_tpl::cv_epa_c<SbbCfg>(tol, EPA_ITERATIONS, pt, g1, g2, true);
#else
  const int fidx = ccd_tpl::cv_epa<SbbCfg>(tol, EPA_ITERATIONS, pt, g1, g2, true);
#endif
  if (fidx == -1) return;
  f3 x1, x2;
  const float dist = ccd_tpl::epa_witness(pt, fidx, &x1, &x2);
  if (!(dist < 0.f)) return;
  f3 w1[4], w2[4];
  float dists[4] = {0.f, 0.f, 0.f, 0.f};
  MultiBuf mb;
  int nc = multicontact(mb, pt, fidx, x1, x2, g1, g2, w1, w2, dists);
  const bool clipped = nc >= 1 && mb.mcase != 0;
  if (nc < 1) { nc = 1; w1[0] = x1; w2[0] = x2; }
  float nrm[3], fr[9];
  f3 nv = nz3(w1[0] - w2[0]);
  nrm[0] = nv.x; nrm[1] = nv.y; nrm[2] = nv.z;
  make_frame(nrm, fr);
  for (int i = 0; i < nc; i++) {
    const float di = nc > 1 ? dists[i] : dist;
    if (di < 0.f) sink_put(o, i, di, 0.5f * (w1[i] + w2[i]) + origin, fr);
  }
  if (!wit || slot < 0 || slot >= nc) return;
  CcdWit& W = *wit;
  W.c1 = g1.pos; W.c2 = g2.pos;
  if (clipped) {
    const int cs = mb.mcase, i = mb.mi, j = mb.mj;
    const f3* cf = cs == 3 ? mb.face2 : mb.face1;
    const f3* sb = cs == 3 ? mb.face1 : mb.face2;
    const int ocl = cs == 3 ? 1 : 0, osub = 1 - ocl, nsub = cs == 1 ? 4 : 2;
    const f3 ncl = cs == 1 ? mb.n1[i] : (cs == 2 ? mb.n1[j] : mb.n2[j]);
    const f3 nsb = cs == 1 ? mb.n2[j] : mk3(0.f, 0.f, 0.f);
    const CGeom& gs = osub ? g2 : g1;
    W.kind = 1;
    W.v = cs == 3 ? w1[slot] : w2[slot];
    const int t0 = mb.otag[slot][0], t1 = mb.otag[slot][1];
    if (cs == 1) {
      W.g[0] = nsb; W.own[0] = osub;
      tag_plane(t0, 0, sb, nsub, nsb, osub, cf, 4, ncl, ocl, gs, &W.g[1], &W.own[1]);
      tag_plane(t1, 0, sb, nsub, nsb, osub, cf, 4, ncl, ocl, gs, &W.g[2], &W.own[2]);
    } else {
      tag_plane(24, 0, sb, nsub, nsb, osub, cf, 4, ncl, ocl, gs, &W.g[0], &W.own[0]);
      tag_plane(24, 1, sb, nsub, nsb, osub, cf, 4, ncl, ocl, gs, &W.g[1], &W.own[1]);
      tag_plane(t0 == 24 ? t1 : t0, 0, sb, nsub, nsb, osub, cf, 4, ncl, ocl, gs, &W.g[2], &W.own[2]);
    }
    W.nd = ncl; W.xd = cf[0]; W.od = ocl;
    W.dir = cs == 1 ? mb.n2[j] : -ncl;
    W.odir = cs == 1 ? 1 : ocl;
    W.nsgn = cs == 3 ? 1.f : -1.f;
    return;
  }
  int fv[3], fi1[3], fi2[3];
  f3 fx1[3], fx2[3];
  ccd_tpl::face_verts(pt.face[fidx], fv);
  const int d1 = ccd_tpl::feature_dim(fv, pt, 0, fi1, fx1), d2 = ccd_tpl::feature_dim(fv, pt, 1, fi2, fx2);
  f3 nn[3];
  int ii[3];
  if (d1 == 3 && d2 == 1 && ccd_tpl::box_normals<float, false>(3, fi1, g1.R, x1 - x2, nn, ii) >= 1) {
    W.kind = 2; W.v = fx2[0]; W.own[0] = 1; W.nd = nn[0]; W.xd = fx1[0]; W.od = 0;
    W.dir = -nn[0]; W.odir = 0; W.nsgn = -1.f;
  } else if (d1 == 1 && d2 == 3 && ccd_tpl::box_normals<float, false>(3, fi2, g2.R, x2 - x1, nn, ii) >= 1) {
    W.kind = 2; W.v = fx1[0]; W.own[0] = 0; W.nd = nn[0]; W.xd = fx2[0]; W.od = 1;
    W.dir = -nn[0]; W.odir = 1; W.nsgn = 1.f;
  } else if (d1 == 2 && d2 == 2) {
    W.kind = 3; W.a1 = fx1[0]; W.e1 = fx1[1] - fx1[0]; W.a2 = fx2[0]; W.e2 = fx2[1] - fx2[0];
  } else {
    W.kind = 4; W.a1 = x1; W.a2 = x2;
  }
}
