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

