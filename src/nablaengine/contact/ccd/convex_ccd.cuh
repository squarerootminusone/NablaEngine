template <class RealT, bool DoubleTol, bool UseWs, bool OutlineDn>
struct CyCcd {
  using Real = RealT;
  using f3 = ccd_tpl::V3<Real>;
  using Tol = ccd_tpl::CcdTol<DoubleTol>;

  struct CGeom {
    f3 pos;
    Real R[9];
    f3 size;
    int type;
    int index;
    int mesh;
#if CY_HAS_MARGIN
    Real margin;
    int gid;
#endif
  };

  struct Cfg {
    using Real = RealT;
    using CGeom = CyCcd::CGeom;
    static constexpr int EPA_ITERS = CY_EPA_ITERATIONS;
    static constexpr bool DOUBLE_TOL = DoubleTol;
    static constexpr bool GJK_HERE = true;
    static constexpr bool TRACK_SUBDIST = true;
    static constexpr bool OUTLINE_GJK = OutlineDn;

    static __device__ ccd_tpl::SupportPoint<Real> support0(const CGeom& g, f3 dir) {
      if (g.type == 1) return ccd_tpl::sph_support(g.pos, g.size.x, dir);
      f3 ld = ccd_tpl::rtmul(g.R, dir);
      if (g.type == 3) return ccd_tpl::box_support(g.pos, g.R, g.size, ld);
      if (g.type == 2) return ccd_tpl::cap_support(g.pos, g.R, g.size, ld);
#if CY_HAS_MESH
      if (g.type == 6)
        return ccd_tpl::mesh_support_core<Real, false, true, false>(
            g.mesh, g.index, g.pos, g.R, ld, c_mvert, c_mvadr, c_mvnum, c_mgadr, c_mgraph, c_mextrema);
#endif
#if CY_HAS_ELLIPSOID
      if (g.type == 7) return ccd_tpl::ell_support_warp(g.pos, g.R, g.size, ld);
#endif
      if (g.type == 5) return ccd_tpl::cyl_support_warp(g.pos, g.R, g.size, ld);
      ccd_tpl::SupportPoint<Real> sp; sp.cached = -1; sp.vidx = -1;
      return sp;
    }

    static __device__ ccd_tpl::SupportPoint<Real> support(const CGeom& g, f3 dir) {
#if CY_HAS_MARGIN
      if (g.type == 1) return ccd_tpl::sph_support(g.pos, g.size.x + 0.5f * g.margin, dir);
      ccd_tpl::SupportPoint<Real> sp = support0(g, dir);
      if (g.margin > 0.f) sp.point = sp.point + dir * (0.5f * g.margin);
      return sp;
#else
      return support0(g, dir);
#endif
    }
  };

  using GJKResult = ccd_tpl::GJKResult<Real, true>;
  using Polytope = ccd_tpl::Polytope<Real, CY_EPA_ITERATIONS>;

  struct Sink {
    int n, unsupported;
    int slot[CY_SINK_MAX];
    Real dist[CY_SINK_MAX], pos[CY_SINK_MAX][3], nrm[CY_SINK_MAX][3], fr[CY_SINK_MAX][9];
  };

  struct CyBuf {
    f3 polygon[2 * CY_NPOLY], clipped[2 * CY_NPOLY], pnormal[CY_NPOLY];
    Real pdist[CY_NPOLY];
    int idx1[CY_NDEG], idx2[CY_NDEG];
    f3 n1[CY_NDEG], n2[CY_NDEG], endvert[CY_NDEG], face1[CY_NPOLY], face2[CY_NPOLY];
    f3 cdir;
    int cset;
#if CY_HAS_MARGIN
    Real marg;
#endif
  };

  static __device__ __forceinline__ bool is_discrete(int t1, int t2) {
    return (t1 == 3 || t1 == 6) && (t2 == 3 || t2 == 6);
  }
  static __device__ __forceinline__ bool cy_disc(const CGeom& a, const CGeom& b) {
#if CY_HAS_MARGIN
    return is_discrete(a.type, b.type) && a.margin == 0.f && b.margin == 0.f;
#else
    return is_discrete(a.type, b.type);
#endif
  }

  static __device__ __forceinline__ void make_frame(const Real* n, Real* fr) {
    Real b[3] = {Real(0.f), Real(0.f), Real(0.f)};
    if (-0.5f < n[1] && n[1] < 0.5f) b[1] = Real(1.f); else b[2] = Real(1.f);
    Real d = n[0] * b[0] + n[1] * b[1] + n[2] * b[2];
    for (int k = 0; k < 3; k++) b[k] = b[k] - n[k] * d;
    Real bn = t_sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    for (int k = 0; k < 3; k++) b[k] = b[k] / bn;
    Real c[3] = {n[1] * b[2] - n[2] * b[1], n[2] * b[0] - n[0] * b[2], n[0] * b[1] - n[1] * b[0]};
    for (int k = 0; k < 3; k++) { fr[k] = n[k]; fr[3 + k] = b[k]; fr[6 + k] = c[k]; }
  }

  static __device__ __forceinline__ void sink_put(Sink& o, int slot, Real dist, f3 pc, const Real* nrm, const Real* frame) {
    if (o.n >= CY_SINK_MAX) { o.unsupported |= 4; return; }
    o.slot[o.n] = slot; o.dist[o.n] = dist;
    o.pos[o.n][0] = pc.x; o.pos[o.n][1] = pc.y; o.pos[o.n][2] = pc.z;
    for (int k = 0; k < 3; k++) o.nrm[o.n][k] = nrm[k];
    for (int k = 0; k < 9; k++) o.fr[o.n][k] = frame[k];
    o.n++;
  }

  static __device__ __forceinline__ f3 cy_col(const Real* R, int c) {
    return ccd_tpl::mk3<Real>(R[c], R[3 + c], R[6 + c]);
  }

  static __device__ int cy_aligned_faces(const f3* a, int la, const f3* b, int lb, f3 dir, int* res) {
    Real dir_tol = Tol::edge_tol() * ccd_tpl::nm3(dir);
    Real best = Real(-Tol::face_tol());
    int found = 0;
    for (int i = 0; i < la; i++) {
      if (ccd_tpl::dt3(a[i], dir) >= -dir_tol) continue;
      for (int j = 0; j < lb; j++) {
        if (ccd_tpl::dt3(b[j], dir) <= dir_tol) continue;
        Real d = ccd_tpl::dt3(a[i], b[j]);
        if (d < best) { best = d; res[0] = i; res[1] = j; found = 1; }
      }
    }
    return found;
  }

  static __device__ int cy_aligned_face_edge(const f3* edge, int nedge, const f3* face, int nface, f3 dir, int* res) {
    for (int i = 0; i < nface; i++) {
      if (ccd_tpl::dt3(face[i], dir) <= CV_MINVAL) continue;
      for (int j = 0; j < nedge; j++)
        if (t_fabs(ccd_tpl::dt3(edge[j], face[i])) < Tol::edge_tol()) { res[0] = j; res[1] = i; return 1; }
    }
    return 0;
  }

  static __device__ int cy_box_edge_normals(int dim, const CGeom& g, int v1i, int v2i, f3* nout, f3* eout, f3* v) {
    Real x = (v1i & 1) ? g.size.x : -g.size.x, y = (v1i & 2) ? g.size.y : -g.size.y, z = (v1i & 4) ? g.size.z : -g.size.z;
    f3 v1 = ccd_tpl::rmul(g.R, ccd_tpl::mk3<Real>(x, y, z)) + g.pos;
    *v = v1;
    if (dim == 2) {
      Real x2 = (v2i & 1) ? g.size.x : -g.size.x, y2 = (v2i & 2) ? g.size.y : -g.size.y, z2 = (v2i & 4) ? g.size.z : -g.size.z;
      f3 v2 = ccd_tpl::rmul(g.R, ccd_tpl::mk3<Real>(x2, y2, z2)) + g.pos;
      eout[0] = v2;
      nout[0] = ccd_tpl::nz3(v2 - v1);
      return 1;
    }
    if (dim == 1) {
      eout[0] = ccd_tpl::rmul(g.R, ccd_tpl::mk3<Real>(-x, y, z)) + g.pos; nout[0] = ccd_tpl::nz3(eout[0] - v1);
      eout[1] = ccd_tpl::rmul(g.R, ccd_tpl::mk3<Real>(x, -y, z)) + g.pos; nout[1] = ccd_tpl::nz3(eout[1] - v1);
      eout[2] = ccd_tpl::rmul(g.R, ccd_tpl::mk3<Real>(x, y, -z)) + g.pos; nout[2] = ccd_tpl::nz3(eout[2] - v1);
      return 3;
    }
    return 0;
  }

  static __device__ int cy_cylinder_normals(int dim, const int* fi, const Real* R, f3* nout, int* iout) {
    if (dim == 1) {
      Real sgn = fi[0] != 0 ? Real(-1.f) : Real(1.f);
      nout[0] = cy_col(R, 2) * sgn;
      iout[0] = fi[0];
      return 1;
    }
    return 0;
  }

  static __device__ int cy_cylinder_edge_normals(int dim, const CGeom& g, f3 v, int v1i, f3* nout, f3* eout, f3* vout) {
    *vout = v;
    if (dim == 1 || dim == 2) {
      Real sgn = v1i != 0 ? Real(1.f) : Real(-1.f);
#if CY_HAS_MARGIN
      if (g.margin > 0.f) {
        f3 diff = v - g.pos;
        Real l0 = ccd_tpl::dt3(cy_col(g.R, 0), diff), l1 = ccd_tpl::dt3(cy_col(g.R, 1), diff);
        Real n2 = l0 * l0 + l1 * l1;
        Real scl = n2 >= CV_MINVAL * CV_MINVAL ? g.size.x / t_sqrt(n2) : Real(0.f);
        v = ccd_tpl::rmul(g.R, ccd_tpl::mk3<Real>(scl * l0, scl * l1, -sgn * g.size.y)) + g.pos;
        *vout = v;
      }
#endif
      f3 res = cy_col(g.R, 2) * sgn;
      nout[0] = res;
      eout[0] = v + res * (2.f * g.size.y);
      return 1;
    }
    return 0;
  }

  static __device__ int cy_cylinder_face(const CGeom& g, int idx, f3* f) {
    Real sgn = idx != 0 ? Real(-1.f) : Real(1.f);
    f3 center = cy_col(g.R, 2) * (sgn * g.size.y) + g.pos;
    f3 col0 = cy_col(g.R, 0) * g.size.x;
    f3 col1 = cy_col(g.R, 1) * (g.size.x * sgn);
    for (int i = 0; i < 16; i++) {
      float c, s;
      cy_cs16(i, &c, &s);
      f[i] = col0 * c - col1 * s + center;
    }
    return 16;
  }

#if CY_HAS_MESH
  static __device__ __forceinline__ f3 cy_mvert(int q) {
    return ccd_tpl::mk3<Real>(Real(c_mvert[3 * q]), Real(c_mvert[3 * q + 1]), Real(c_mvert[3 * q + 2]));
  }
  static __device__ __forceinline__ f3 cy_mpnorm(int q) {
    return ccd_tpl::mk3<Real>(Real(c_mpnorm[3 * q]), Real(c_mpnorm[3 * q + 1]), Real(c_mpnorm[3 * q + 2]));
  }
  static __device__ int cy_mesh_normals(int dim, const int* fi, const CGeom& g, f3* nout, int* iout) {
    const int va = c_mvadr[g.mesh], pa = c_mpadr[g.mesh];
    if (dim == 3) {
      int edgeset[2], faceset[2];
      int n = cy_intersect1(c_mpmadr[va + fi[0]], c_mpmadr[va + fi[1]], c_mpmnum[va + fi[0]], c_mpmnum[va + fi[1]], edgeset);
      if (n == 0) return 0;
      n = cy_intersect2(edgeset, c_mpmadr[va + fi[2]], n, c_mpmnum[va + fi[2]], faceset);
      if (n == 0) return 0;
      nout[0] = ccd_tpl::rmul(g.R, cy_mpnorm(pa + faceset[0]));
      iout[0] = faceset[0];
      return 1;
    }
    if (dim == 2) {
      int edgeset[2];
      int n = cy_intersect1(c_mpmadr[va + fi[0]], c_mpmadr[va + fi[1]], c_mpmnum[va + fi[0]], c_mpmnum[va + fi[1]], edgeset);
      if (n == 0) return 0;
      for (int i = 0; i < n; i++) { nout[i] = ccd_tpl::rmul(g.R, cy_mpnorm(pa + edgeset[i])); iout[i] = edgeset[i]; }
      return n;
    }
    if (dim == 1) {
      const int adr = c_mpmadr[va + fi[0]], num = c_mpmnum[va + fi[0]];
      for (int i = 0; i < num && i < CY_NDEG; i++) {
        const int index = c_mpmap[adr + i];
        nout[i] = ccd_tpl::rmul(g.R, cy_mpnorm(pa + index));
        iout[i] = index;
      }
      return num < CY_NDEG ? num : CY_NDEG;
    }
    return 0;
  }
  static __device__ int cy_mesh_edge_normals(int dim, const CGeom& g, int v1i, int v2i, f3* nout, f3* eout, f3* v) {
    const int va = c_mvadr[g.mesh], pa = c_mpadr[g.mesh];
    f3 v1 = ccd_tpl::rmul(g.R, cy_mvert(va + v1i)) + g.pos;
    *v = v1;
    if (dim == 2) {
      f3 v2 = ccd_tpl::rmul(g.R, cy_mvert(va + v2i)) + g.pos;
      eout[0] = v2;
      nout[0] = ccd_tpl::nz3(v2 - v1);
      return 1;
    }
    if (dim == 1) {
      const int adr1 = c_mpmadr[va + v1i], num1 = c_mpmnum[va + v1i];
      for (int i = 0; i < num1 && i < CY_NDEG; i++) {
        const int idx = c_mpmap[adr1 + i], adr = c_mpvadr[pa + idx], nvert = c_mpvnum[pa + idx];
        for (int j = 0; j < nvert; j++)
          if (c_mpvert[adr + j] == v1i) {
            const int k = j == 0 ? nvert - 1 : j - 1;
            eout[i] = ccd_tpl::rmul(g.R, cy_mvert(va + c_mpvert[adr + k])) + g.pos;
            nout[i] = ccd_tpl::nz3(eout[i] - v1);
          }
      }
      return num1 < CY_NDEG ? num1 : CY_NDEG;
    }
    return 0;
  }
  static __device__ int cy_mesh_face(const CGeom& g, int idx, f3* f) {
    const int va = c_mvadr[g.mesh], pa = c_mpadr[g.mesh];
    const int adr = c_mpvadr[pa + idx], nvert = c_mpvnum[pa + idx];
    int j = 0;
    for (int i = nvert - 1; i >= 0; i--) f[j++] = ccd_tpl::rmul(g.R, cy_mvert(va + c_mpvert[adr + i])) + g.pos;
    return nvert;
  }
#else
  static __device__ __forceinline__ int cy_mesh_normals(int, const int*, const CGeom&, f3*, int*) { return 0; }
  static __device__ __forceinline__ int cy_mesh_edge_normals(int, const CGeom&, int, int, f3*, f3*, f3*) { return 0; }
  static __device__ __forceinline__ int cy_mesh_face(const CGeom&, int, f3*) { return 0; }
#endif

  static __device__ int cy_capsule_edge_normals(const CGeom& g, f3 w, f3* nout, f3* eout, f3* vout) {
    f3 res = cy_col(g.R, 2);
    Real pr = ccd_tpl::dt3(w - g.pos, res);
    Real len = g.size.y;
    nout[0] = res;
    *vout = w + res * (-pr - len);
    eout[0] = w + res * (-pr + len);
    return 1;
  }

  static __device__ __forceinline__ void cy_witness_on_face(f3 v, f3 p, f3 n, f3 dir, f3* w1, f3* w2, Real* d) {
    f3 dd = v - p;
    f3 a = v - ccd_tpl::dt3(dd, n) * n;
    Real dist = ccd_tpl::dt3(a - v, dir);
    *w1 = a;
    *w2 = a - dist * dir;
    *d = dist;
  }

  static __device__ int cy_polygon_clip(CyBuf& mb, const f3* face1, int nface1, const f3* face2, int nface2,
                                        f3 n, f3 dir, f3* w1o, f3* w2o, Real* dists) {
    if (nface1 < 3) return 0;
    mb.cdir = dir; mb.cset = 1;
    for (int i = 0; i < nface1; i++) {
      f3 a = face1[i], b = face1[(i + 1) % nface1];
      f3 v3 = a + n, res = ccd_tpl::cr3(b - a, v3 - a);
      mb.pdist[i] = ccd_tpl::dt3(res, a);
      mb.pnormal[i] = res;
    }
    f3* poly = mb.polygon;
    f3* clip = mb.clipped;
    int npoly = nface2, nclip = 0, over = 0;
    for (int i = 0; i < nface2; i++) poly[i] = face2[i];
    for (int e = 0; e < nface1; e++) {
      for (int i = 0; i < npoly; i++) {
        f3 P = poly[i], Q = poly[(i + 1) % npoly];
        bool in1 = ccd_tpl::dt3(P - face1[e], mb.pnormal[e]) > Tol::clip_half(),
             in2 = ccd_tpl::dt3(Q - face1[e], mb.pnormal[e]) > Tol::clip_half();
        if (!in1 && !in2) continue;
        if (in1 && in2) {
          if (nclip < 2 * CY_NPOLY) clip[nclip++] = Q; else over = 1;
          continue;
        }
        Real dot = ccd_tpl::dt3(mb.pnormal[e], Q - P);
        Real t;
        bool ok_t;
        if constexpr (DoubleTol) {
          t = dot == 0.0 ? Real(CV_FLOAT_MAX) : (mb.pdist[e] - ccd_tpl::dt3(mb.pnormal[e], P)) / dot;
          ok_t = (t >= 0.0 && t <= 1.0);
        } else {
          t = t_fabs(dot) < 1e-10f ? Real(CV_FLOAT_MAX) : (mb.pdist[e] - ccd_tpl::dt3(mb.pnormal[e], P)) / dot;
          ok_t = (t > -CV_INTERSECT_TOL && t < 1.f + CV_INTERSECT_TOL);
        }
        if (ok_t) {
          t = t_fmin(t_fmax(t, Real(0.f)), Real(1.f));
          if (nclip < 2 * CY_NPOLY) clip[nclip++] = P + t * (Q - P); else over = 1;
        }
        if (in2) { if (nclip < 2 * CY_NPOLY) clip[nclip++] = Q; else over = 1; }
      }
      f3* tmp = poly; poly = clip; clip = tmp;
      npoly = nclip;
      nclip = 0;
    }
    if (over) mb.cset = 2;
    int m = npoly;
    npoly = 0;
    for (int i = 0; i < m; i++)
#if CY_HAS_MARGIN
      if (ccd_tpl::dt3(poly[i] - face1[0], n) <= mb.marg) {
#else
      if (ccd_tpl::dt3(poly[i] - face1[0], n) <= 0.f) {
#endif
        if (npoly != i) poly[npoly] = poly[i];
        npoly++;
      }
    if (npoly < 1) return 0;
    if (nface2 == 2 && npoly > 2) {
      int b1 = 0, b2 = 1;
      Real max_d = Real(0.f);
      for (int i = 0; i < npoly; i++)
        for (int j = i + 1; j < npoly; j++) {
          f3 df = poly[j] - poly[i];
          Real d2 = ccd_tpl::dt3(df, df);
          if (d2 > max_d) { max_d = d2; b1 = i; b2 = j; }
        }
      cy_witness_on_face(poly[b1], face1[0], n, dir, &w1o[0], &w2o[0], &dists[0]);
      cy_witness_on_face(poly[b2], face1[0], n, dir, &w1o[1], &w2o[1], &dists[1]);
      return 2;
    }
    if (npoly > 4) {
      int q[4];
      ccd_tpl::polygon_quad(poly, npoly, q);
      for (int i = 0; i < 4; i++) cy_witness_on_face(poly[q[i]], face1[0], n, dir, &w1o[i], &w2o[i], &dists[i]);
      return 4;
    }
    for (int i = 0; i < npoly; i++) cy_witness_on_face(poly[i], face1[0], n, dir, &w1o[i], &w2o[i], &dists[i]);
    return npoly;
  }

  static __device__ int cy_multicontact(CyBuf& mb, const Polytope& pt, int fidx, f3 x1, f3 x2, const CGeom& g1,
                                        const CGeom& g2, f3* w1, f3* w2, Real* dists) {
    w1[0] = x1; w2[0] = x2;
    mb.cset = 0;
    int fv[3], fi1[3], fi2[3];
    f3 fx1[3], fx2[3];
    ccd_tpl::face_verts(pt.face[fidx], fv);
    int nface1 = ccd_tpl::feature_dim(fv, pt, 0, fi1, fx1), nface2 = ccd_tpl::feature_dim(fv, pt, 1, fi2, fx2);
    f3 v1 = fx1[0], v2 = fx2[0];
    f3 dir = x2 - x1, dir_neg = -dir;
    int nn1 = 0, nn2 = 0;
    if (g1.type == 3) nn1 = ccd_tpl::box_normals<Real, DoubleTol>(nface1, fi1, g1.R, dir_neg, mb.n1, mb.idx1);
    else if (g1.type == 6) nn1 = cy_mesh_normals(nface1, fi1, g1, mb.n1, mb.idx1);
    else if (g1.type == 5) nn1 = cy_cylinder_normals(nface1, fi1, g1.R, mb.n1, mb.idx1);
    if (g2.type == 3) nn2 = ccd_tpl::box_normals<Real, DoubleTol>(nface2, fi2, g2.R, dir, mb.n2, mb.idx2);
    else if (g2.type == 6) nn2 = cy_mesh_normals(nface2, fi2, g2, mb.n2, mb.idx2);
    else if (g2.type == 5) nn2 = cy_cylinder_normals(nface2, fi2, g2.R, mb.n2, mb.idx2);
    int edge1 = 0, edge2 = 0, res[2] = {0, 0};
    int nres = cy_aligned_faces(mb.n1, nn1, mb.n2, nn2, dir, res);
    if (!nres) {
      if (nface1 < 3 && nn2 && (nface1 <= nface2 || !nn1)) {
        nn1 = 0;
        if (g1.type == 3) nn1 = cy_box_edge_normals(nface1, g1, fi1[0], fi1[1], mb.n1, mb.endvert, &v1);
        else if (g1.type == 6) nn1 = cy_mesh_edge_normals(nface1, g1, fi1[0], fi1[1], mb.n1, mb.endvert, &v1);
        else if (g1.type == 5) nn1 = cy_cylinder_edge_normals(nface1, g1, fx1[0], fi1[0], mb.n1, mb.endvert, &v1);
        else if (g1.type == 2) nn1 = cy_capsule_edge_normals(g1, x1, mb.n1, mb.endvert, &v1);
        nres = cy_aligned_face_edge(mb.n1, nn1, mb.n2, nn2, dir, res);
        if (!nres) return 1;
        edge1 = 1;
      } else if (nface2 < 3) {
        nn2 = 0;
        if (g2.type == 3) nn2 = cy_box_edge_normals(nface2, g2, fi2[0], fi2[1], mb.n2, mb.endvert, &v2);
        else if (g2.type == 6) nn2 = cy_mesh_edge_normals(nface2, g2, fi2[0], fi2[1], mb.n2, mb.endvert, &v2);
        else if (g2.type == 5) nn2 = cy_cylinder_edge_normals(nface2, g2, fx2[0], fi2[0], mb.n2, mb.endvert, &v2);
        else if (g2.type == 2) nn2 = cy_capsule_edge_normals(g2, x2, mb.n2, mb.endvert, &v2);
        nres = cy_aligned_face_edge(mb.n2, nn2, mb.n1, nn1, dir_neg, res);
        if (!nres) return 1;
        edge2 = 1;
      } else {
        return 1;
      }
    }
    const int i = res[0], j = res[1];
    int nf1 = 0, nf2 = 0;
    if (edge1) { mb.face1[0] = v1; mb.face1[1] = mb.endvert[i]; nf1 = 2; }
    else {
      const int ind = edge2 ? mb.idx1[j] : mb.idx1[i];
      if (g1.type == 3) nf1 = ccd_tpl::box_face<Real>(g1, ind, mb.face1);
      else if (g1.type == 6) nf1 = cy_mesh_face(g1, ind, mb.face1);
      else if (g1.type == 5) nf1 = cy_cylinder_face(g1, ind, mb.face1);
    }
    if (edge2) { mb.face2[0] = v2; mb.face2[1] = mb.endvert[i]; nf2 = 2; }
    else {
      if (g2.type == 3) nf2 = ccd_tpl::box_face<Real>(g2, mb.idx2[j], mb.face2);
      else if (g2.type == 6) nf2 = cy_mesh_face(g2, mb.idx2[j], mb.face2);
      else if (g2.type == 5) nf2 = cy_cylinder_face(g2, mb.idx2[j], mb.face2);
    }
#if CY_HAS_MARGIN
    const Real cm1 = g1.type != 2 ? Real(0.5f * g1.margin) : Real(0.f),
               cm2 = g2.type != 2 ? Real(0.5f * g2.margin) : Real(0.f);
    mb.marg = cm1 + cm2;
#endif
    int nc;
    if (edge1) {
      f3 c1[4], c2[4];
      nc = cy_polygon_clip(mb, mb.face2, nf2, mb.face1, nf1, mb.n2[j], -mb.n2[j], c1, c2, dists);
      for (int k = 0; k < nc; k++) { w1[k] = c2[k]; w2[k] = c1[k]; }
    } else if (edge2) {
      nc = cy_polygon_clip(mb, mb.face1, nf1, mb.face2, nf2, mb.n1[j], -mb.n1[j], w1, w2, dists);
    } else {
      nc = cy_polygon_clip(mb, mb.face1, nf1, mb.face2, nf2, mb.n1[i], mb.n2[j], w1, w2, dists);
    }
    if (nc < 1) { mb.cset = mb.cset == 2 ? 2 : 0; return 1; }
#if CY_HAS_MARGIN
    if (cm1 != 0.f || cm2 != 0.f) {
      const f3 nrm = edge2 ? mb.n1[j] : -mb.n2[j];
      for (int k = 0; k < nc; k++) {
        if (cm1 != 0.f) w1[k] = w1[k] + cm1 * nrm;
        if (cm2 != 0.f) w2[k] = w2[k] - cm2 * nrm;
        dists[k] = dists[k] - mb.marg;
      }
    }
#endif
    return nc;
  }

  static __device__ f3 cy_vertex(const CGeom& g, int v) {
    if (g.type == 3) {
      f3 tmp = ccd_tpl::mk3<Real>((v & 1) ? Real(1.f) : Real(-1.f), (v & 2) ? Real(1.f) : Real(-1.f), (v & 4) ? Real(1.f) : Real(-1.f));
      f3 res = ccd_tpl::mk3<Real>(tmp.x * g.size.x, tmp.y * g.size.y, tmp.z * g.size.z);
      return ccd_tpl::rmul(g.R, res) + g.pos;
    }
#if CY_HAS_MESH
    if (g.type == 6) {
      const int q = c_mvadr[g.mesh] + v;
      f3 pt = ccd_tpl::mk3<Real>(Real(c_mvert[3 * q]), Real(c_mvert[3 * q + 1]), Real(c_mvert[3 * q + 2]));
      return ccd_tpl::rmul(g.R, pt) + g.pos;
    }
#endif
    f3 dir = ccd_tpl::mk3<Real>(0.f, 0.f, 1.f);
    if (g.type == 2) dir = ccd_tpl::mk3<Real>(Real(cy_val(g.R[2])), Real(cy_val(g.R[5])), Real(cy_val(g.R[8]))) * (v == -3 ? Real(1.f) : Real(-1.f));
    return Cfg::support(g, dir).point;
  }

  static __device__ void cy_gjk_rec_body(const CyRec& rc, CGeom& g1, CGeom& g2, GJKResult& r) {
    f3 simplex[4], simplex1[4], simplex2[4];
    int si1[4] = {0, 0, 0, 0}, si2[4] = {0, 0, 0, 0};
    for (int i = 0; i < 4; i++) simplex[i] = simplex1[i] = simplex2[i] = ccd_tpl::mk3<Real>(0.f, 0.f, 0.f);
    Real l[4] = {Real(1.f), Real(0.f), Real(0.f), Real(0.f)};
    int n = rc.n;
    for (int i = 0; i < n; i++) {
      simplex1[i] = cy_vertex(g1, rc.v1[i]); si1[i] = rc.v1[i];
      simplex2[i] = cy_vertex(g2, rc.v2[i]); si2[i] = rc.v2[i];
      simplex[i] = simplex1[i] - simplex2[i];
    }
    ccd_tpl::subdistance(n, simplex, l);
    n = 0;
    for (int i = 0; i < 4; i++) {
      if (l[i] == 0.f) continue;
      simplex[n] = simplex[i]; simplex1[n] = simplex1[i]; simplex2[n] = simplex2[i];
      si1[n] = si1[i]; si2[n] = si2[i]; l[n] = l[i];
      n++;
    }
    f3 x_k = ccd_tpl::lin_combine(n, l, simplex);
    Real xnorm = t_sqrt(ccd_tpl::dt3(x_k, x_k));
    r.separated = false;
    r.x1 = ccd_tpl::lin_combine(n, l, simplex1);
    r.x2 = ccd_tpl::lin_combine(n, l, simplex2);
    r.dist = xnorm;
    r.dim = n;
    for (int i = 0; i < 4; i++) {
      r.simplex[i] = simplex[i]; r.simplex1[i] = simplex1[i]; r.simplex2[i] = simplex2[i];
      r.sidx1[i] = si1[i] < -1 ? -1 : si1[i]; r.sidx2[i] = si2[i];
    }
    r.index1 = g1.index;
    r.index2 = g2.index;
  }
  static __device__ __noinline__ void cy_gjk_rec_ool(const CyRec& rc, CGeom& g1, CGeom& g2, GJKResult& r) {
    cy_gjk_rec_body(rc, g1, g2, r);
  }
  static __device__ __forceinline__ void cy_gjk_rec(const CyRec& rc, CGeom& g1, CGeom& g2, GJKResult& r) {
    if constexpr (OutlineDn) cy_gjk_rec_ool(rc, g1, g2, r);
    else cy_gjk_rec_body(rc, g1, g2, r);
  }

  static __device__ void cy_record_gjk(CyRec& rc, const GJKResult& r, const CGeom& g1, const CGeom& g2) {
    if (!((g1.type == 1 || g1.type == 2) && (g2.type == 3 || g2.type == 6)) || r.dim < 1 || r.dim > 3) return;
    rc.kind = 2;
    rc.n = r.ln;
    for (int i = 0; i < r.ln; i++) { rc.v1[i] = r.lv1[i]; rc.v2[i] = r.lv2[i]; }
  }

  static __device__ int cy_face_rec(const CyRec& rc, CGeom& g1, CGeom& g2, Polytope& pt) {
    for (int k = 0; k < 3; k++) {
      pt.vert[2 * rc.fv[k]] = cy_vertex(g1, rc.v1[k]); pt.vidx[2 * rc.fv[k]] = rc.v1[k];
      pt.vert[2 * rc.fv[k] + 1] = cy_vertex(g2, rc.v2[k]); pt.vidx[2 * rc.fv[k] + 1] = rc.v2[k];
    }
    pt.center = ccd_tpl::mk3<Real>(Real(rc.c[0]), Real(rc.c[1]), Real(rc.c[2]));
    ccd_tpl::attach_face(pt, rc.n, rc.fv[0], rc.fv[1], rc.fv[2]);
    return rc.n;
  }

  static __device__ bool cy_gjk_phase(Real tol, int iters, CGeom& g1, CGeom& g2, Real* dist, f3* x1, f3* x2,
                                      GJKResult& r, f3* gn, CyRec* rec, bool use) {
    const f3 s1 = g1.size, s2 = g2.size;
#if CY_HAS_MARGIN
    const Real om1 = g1.margin, om2 = g2.margin;
    Real fm1 = Real(0.f), fm2 = Real(0.f);
    const bool fc1 = g1.type == 3 || g1.type == 5 || g1.type == 6,
               fc2 = g2.type == 3 || g2.type == 5 || g2.type == 6;
    const bool hnm = ((fc1 && fc2) || (g1.type == 2 && fc2) || (fc1 && g2.type == 2)) && (om1 > 0.f || om2 > 0.f);
    if (g1.type == 1 || g1.type == 2) { fm1 = g1.size.x + 0.5f * om1; g1.margin = Real(0.f); g1.size.x = Real(0.f); }
    else if (hnm) { fm1 = 0.5f * om1; g1.margin = Real(0.f); }
    if (g2.type == 1 || g2.type == 2) { fm2 = g2.size.x + 0.5f * om2; g2.margin = Real(0.f); g2.size.x = Real(0.f); }
    else if (hnm) { fm2 = 0.5f * om2; g2.margin = Real(0.f); }
#else
    Real fm1 = Real(0.f), fm2 = Real(0.f);
    if (g1.type == 1 || g1.type == 2) { fm1 = g1.size.x; g1.size.x = Real(0.f); }
    if (g2.type == 1 || g2.type == 2) { fm2 = g2.size.x; g2.size.x = Real(0.f); }
#endif
    if (fm1 + fm2 > 0.f) {
      if (use && rec->kind == 2) cy_gjk_rec(*rec, g1, g2, r);
      else ccd_tpl::cv_gjk<Cfg>(tol, iters, g1, g2, g1.pos, g2.pos, fm1 + fm2, cy_disc(g1, g2), r);
      g1.index = r.index1; g2.index = r.index2;
      if (r.dist > tol) {
#if CY_HAS_MARGIN
        if (rec && !use && r.dist != CV_FLOAT_MAX && g1.margin == 0.f && g2.margin == 0.f) cy_record_gjk(*rec, r, g1, g2);
        g1.size = s1; g2.size = s2; g1.margin = om1; g2.margin = om2;
#else
        if (rec && !use && r.dist != CV_FLOAT_MAX) cy_record_gjk(*rec, r, g1, g2);
        g1.size = s1; g2.size = s2;
#endif
        if (r.dist == CV_FLOAT_MAX) { *dist = r.dist; *x1 = r.x1; *x2 = r.x2; r.dim = 0; return false; }
        f3 n = ccd_tpl::nz3(r.x2 - r.x1);
        f3 a = r.x1, b = r.x2;
        if (fm1 > 0.f) a = a + fm1 * n;
        if (fm2 > 0.f) b = b - fm2 * n;
        *dist = r.dist - (fm1 + fm2);
        *x1 = a; *x2 = b;
        *gn = -n;
        return false;
      }
#if CY_HAS_MARGIN
      g1.size = s1; g2.size = s2; g1.margin = om1; g2.margin = om2;
#else
      g1.size = s1; g2.size = s2;
#endif
    }
    ccd_tpl::cv_gjk<Cfg>(tol, iters, g1, g2, g1.pos, g2.pos, Real(0.f), cy_disc(g1, g2), r);
    g1.index = r.index1; g2.index = r.index2;
    *dist = r.dist; *x1 = r.x1; *x2 = r.x2;
    if (r.dist > tol || r.dim < 2 || r.separated) { r.dim = 0; return false; }
    return true;
  }

  static __device__ void cy_simplex_to_epa(const GJKResult& r, Polytope& pt) {
    const int i2 = r.dim > 1 ? 1 : 0, i3 = r.dim > 2 ? 2 : 0;
    pt.vert[0] = r.simplex1[0]; pt.vert[1] = r.simplex2[0];
    pt.vert[2] = r.simplex1[i2]; pt.vert[3] = r.simplex2[i2];
    pt.vert[4] = r.simplex1[i3]; pt.vert[5] = r.simplex2[i3];
    pt.vidx[0] = r.sidx1[0]; pt.vidx[1] = r.sidx2[0];
    pt.vidx[2] = r.sidx1[i2]; pt.vidx[3] = r.sidx2[i2];
    pt.vidx[4] = r.sidx1[i3]; pt.vidx[5] = r.sidx2[i3];
    pt.face[0] = 0u | (1u << 10) | (2u << 20);
  }

  static __device__ void cy_pair_core(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use, Polytope& pt, CyBuf& mb) {
    o.n = 0; o.unsupported = 0;
    if (rec && !use) rec->kind = 0;
#if CY_HAS_MARGIN
    g1.margin = g2.margin = Real(cvm_margin(g1.gid, g2.gid));
#endif
    const bool face_rec = use && rec->kind == 1;
    const Real tol = Real(CY_CCD_TOLERANCE);
    const f3 origin = g1.pos;
    g1.pos = ccd_tpl::mk3<Real>(0.f, 0.f, 0.f);
    g2.pos = g2.pos - origin;
    GJKResult r;
    Real dist;
    f3 x1, x2, gn = ccd_tpl::mk3<Real>(0.f, 0.f, 0.f);
    const bool needs_epa = face_rec || cy_gjk_phase(tol, CY_GJK_ITERATIONS, g1, g2, &dist, &x1, &x2, r, &gn, rec, use);
    pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0;
    int midx = -1, efid = -1, tsrc = needs_epa ? 0 : 2;
    if (needs_epa) {
      if (face_rec) {}
      else if (r.dim == 2) { ccd_tpl::polytope2<Cfg>(pt, r, g1, g2); if (pt.status == -1) r.dim = 3; }
      else if (r.dim == 4) { ccd_tpl::polytope4<Cfg>(pt, r); if (pt.status == -1) r.dim = 3; }
      if (!face_rec && r.dim == 3) { pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; ccd_tpl::polytope3<Cfg>(pt, r, g1, g2); }
      if (pt.status) {
        dist = r.dist; x1 = r.x1; x2 = r.x2;
      } else {
        midx = face_rec ? cy_face_rec(*rec, g1, g2, pt) :
#if CV_EPA_C
               ccd_tpl::cv_epa_c<Cfg>(tol, CY_EPA_ITERATIONS, pt, g1, g2, cy_disc(g1, g2));
#else
               ccd_tpl::cv_epa<Cfg>(tol, CY_EPA_ITERATIONS, pt, g1, g2, cy_disc(g1, g2));
#endif
        if (midx == -1) dist = Real(CV_FLOAT_MAX);
        else dist = ccd_tpl::epa_witness(pt, midx, &x1, &x2);
        efid = midx;
        if (rec && !use && midx > -1 && cy_disc(g1, g2)) {
          int fv[3];
          ccd_tpl::face_verts(pt.face[midx], fv);
          rec->kind = 1;
          rec->n = midx;
          for (int k = 0; k < 3; k++) {
            rec->v1[k] = pt.vidx[2 * fv[k]]; rec->v2[k] = pt.vidx[2 * fv[k] + 1]; rec->fv[k] = fv[k];
          }
          rec->c[0] = cy_val(pt.center.x); rec->c[1] = cy_val(pt.center.y); rec->c[2] = cy_val(pt.center.z);
        }
      }
    }
    if (!(dist < 0.f)) return;
#if CY_HAS_MARGIN
    dist = dist + g1.margin;
#endif
    const bool f1 = g1.type == 3 || g1.type == 5 || g1.type == 6,
               f2 = g2.type == 3 || g2.type == 5 || g2.type == 6;
    if (!((g1.type == 3 && g2.type == 3) || (CY_MULTICCD && ((f1 && f2) || (g1.type == 2 && f2) || (f1 && g2.type == 2))))) midx = -1;
#if CY_HAS_MARGIN
    else if (!needs_epa && dist < g1.margin && r.dim > 0) {
#else
    else if (!needs_epa && r.dim > 0) {
#endif
      cy_simplex_to_epa(r, pt);
      midx = 0;
    }
    f3 w1[4], w2[4];
    Real dists[4] = {Real(0.f), Real(0.f), Real(0.f), Real(0.f)};
    int nc = 1;
    w1[0] = x1; w2[0] = x2;
    mb.cset = 0;
    if (midx > -1) {
      nc = cy_multicontact(mb, pt, midx, x1, x2, g1, g2, w1, w2, dists);
      if (nc < 1) { nc = 1; w1[0] = x1; w2[0] = x2; }
      if (mb.cset == 2) o.unsupported |= 8;
      if (nc > 1 || mb.cset) tsrc = mb.cset ? 1 : tsrc;
    }
    f3 nv = ccd_tpl::nz3(w1[0] - w2[0]);
    f3 tn = nv;
    if (tsrc == 1) tn = mb.cdir;
    else if (tsrc == 2) tn = gn;
    else {
      int fq[3];
      ccd_tpl::face_verts(pt.face[efid], fq);
      f3 m0 = pt.vert[2 * fq[0]] - pt.vert[2 * fq[0] + 1],
         m1 = pt.vert[2 * fq[1]] - pt.vert[2 * fq[1] + 1],
         m2 = pt.vert[2 * fq[2]] - pt.vert[2 * fq[2] + 1];
      tn = ccd_tpl::nz3(ccd_tpl::cr3(m1 - m0, m2 - m0));
    }
    nv = cy_clean_impl(nv, tn);
    Real nrm[3] = {nv.x, nv.y, nv.z}, fr[9];
    make_frame(nrm, fr);
    for (int i = 0; i < nc; i++) {
#if CY_HAS_MARGIN
      const Real di = nc > 1 || mb.cset == 1 ? dists[i] + g1.margin : dist;
      if (di < g1.margin) sink_put(o, i, di, 0.5f * (w1[i] + w2[i]) + origin, nrm, fr);
#else
      const Real di = nc > 1 || mb.cset == 1 ? dists[i] : dist;
      if (di < 0.f) sink_put(o, i, di, 0.5f * (w1[i] + w2[i]) + origin, nrm, fr);
#endif
    }
  }

  static __device__ void cy_pair_body(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) {
#if CY_WS
    if constexpr (UseWs) {
      CyWsSlot ws_;
      Polytope& pt = *reinterpret_cast<Polytope*>(ws_.p);
      CyBuf& mb = *reinterpret_cast<CyBuf*>(ws_.p + ((sizeof(Polytope) + 255) & ~(size_t)255));
      cy_pair_core(g1, g2, o, rec, use, pt, mb);
      return;
    }
#endif
    Polytope pt;
    CyBuf mb;
    cy_pair_core(g1, g2, o, rec, use, pt, mb);
  }
  static __device__ __noinline__ void cy_pair_ool(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) {
    cy_pair_body(g1, g2, o, rec, use);
  }
  static __device__ __forceinline__ void cy_pair(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) {
    if constexpr (OutlineDn) cy_pair_ool(g1, g2, o, rec, use);
    else cy_pair_body(g1, g2, o, rec, use);
  }
};

