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
