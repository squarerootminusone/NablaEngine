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

