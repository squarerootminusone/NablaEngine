// @section support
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

// @section faces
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
