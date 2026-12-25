// @section dev
// Unified templated convex CCD (MuJoCo Warp 3.17 collision_convex.py + collision_gjk.py; Copyright 2025 The Newton
// Developers, Apache License 2.0) over RF (cycr), D1/DN (cycd), and double (cycb), sharing ccd_tpl GJK/EPA/geometry.

#ifndef CY_SMOOTH_IFT
#define CY_SMOOTH_IFT 1
#endif
#ifndef CY_NPOLY
#define CY_NPOLY 16
#endif
#ifndef CY_NDEG
#define CY_NDEG 3
#endif
#ifndef CY_HAS_MESH
#define CY_HAS_MESH 0
#endif
#ifndef CY_HAS_ELLIPSOID
#define CY_HAS_ELLIPSOID 0
#endif
#ifndef CY_HAS_MARGIN
#define CY_HAS_MARGIN 0
#endif
#ifndef CY_MULTICCD
#define CY_MULTICCD 1
#endif
#ifndef CY_DOUBLE_TOL
#define CY_DOUBLE_TOL 0
#endif
#ifndef CY_HAS_DOUBLE
#define CY_HAS_DOUBLE 0
#endif
#ifndef CY_WS
#define CY_WS 1
#endif

struct CyRec {
  int kind, n;
  int v1[4], v2[4], fv[3];
  float c[3];
  float dist, pos[3], fr[9];
};

#if CY_WS
__device__ unsigned char* g_cy_ws;
__device__ unsigned int* g_cy_ws_used;
__device__ int g_cy_ws_nsm, g_cy_ws_words;
__device__ unsigned long long g_cy_ws_slot;
struct CyWsSlot {
  unsigned int* word;
  unsigned int bit;
  unsigned char* p;
  // Each warp starts at a word of its own and each lane at its own bit, so that a warp gets its 32 slots at once and its
  // lanes stay together. (All lanes trying the lowest free bit got theirs one after the other and ran on alone from
  // there: 1 of 32 lanes active, the backward pass of cyl_ccd.xml 12 times slower, S1's 3.5 times)
  __device__ CyWsSlot() {
    unsigned int sm, wp;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(wp));
    sm %= (unsigned int)g_cy_ws_nsm;
    unsigned int* u = g_cy_ws_used + (size_t)sm * g_cy_ws_words;
    const int lane = threadIdx.x & 31;
    for (int i = wp % g_cy_ws_words;; i = i + 1 < g_cy_ws_words ? i + 1 : 0) {
      const unsigned int w = *(volatile unsigned int*)&u[i];
      if (w == 0xffffffffu) continue;
      const int b = (w >> lane) & 1u ? __ffs(~w) - 1 : lane;
      if (!(atomicOr(&u[i], 1u << b) & (1u << b))) {
        __threadfence();
        word = &u[i]; bit = 1u << b;
        p = g_cy_ws + ((size_t)sm * g_cy_ws_words * 32 + (size_t)i * 32 + b) * g_cy_ws_slot;
        return;
      }
    }
  }
  __device__ ~CyWsSlot() { __threadfence(); atomicAnd(word, ~bit); }
};
#endif

#if CY_HAS_DOUBLE
#ifndef DK_CCD_DOUBLE_MATH
#define DK_CCD_DOUBLE_MATH
__device__ __forceinline__ double t_fmin(double a, float b) { return fmin(a, (double)b); }
__device__ __forceinline__ double t_fmin(float a, double b) { return fmin((double)a, b); }
__device__ __forceinline__ double t_fmax(double a, float b) { return fmax(a, (double)b); }
__device__ __forceinline__ double t_fmax(float a, double b) { return fmax((double)a, b); }
#endif
#endif

__device__ __forceinline__ float cy_val(float x) { return x; }
__device__ __forceinline__ float cy_val(double x) { return (float)x; }
__device__ __forceinline__ float cy_val(RF x) { return x.v; }
__device__ __forceinline__ float cy_val(D1 x) { return x.v; }
#if CY_NT > 1
__device__ __forceinline__ float cy_val(DN x) { return x.v; }
#endif

template <class Real>
__device__ __forceinline__ ccd_tpl::V3<Real> cy_clean_impl(ccd_tpl::V3<Real> nv, ccd_tpl::V3<Real>) { return nv; }
__device__ __forceinline__ ccd_tpl::V3<D1> cy_clean_impl(ccd_tpl::V3<D1> nv, ccd_tpl::V3<D1> tn) {
  const int sg = (nv.x * tn.x + nv.y * tn.y + nv.z * tn.z).v < 0.f ? -1 : 1;
  nv.x.d = sg * tn.x.d; nv.y.d = sg * tn.y.d; nv.z.d = sg * tn.z.d;
  return nv;
}
#if CY_NT > 1
__device__ __forceinline__ ccd_tpl::V3<DN> cy_clean_impl(ccd_tpl::V3<DN> nv, ccd_tpl::V3<DN> tn) {
  const int sg = (nv.x * tn.x + nv.y * tn.y + nv.z * tn.z).v < 0.f ? -1 : 1;
  DN_SIGNED_TANGENTS(nv.x, sg, tn.x); DN_SIGNED_TANGENTS(nv.y, sg, tn.y); DN_SIGNED_TANGENTS(nv.z, sg, tn.z);
  return nv;
}
#endif

__device__ __forceinline__ void cy_cs16(int i, float* c, float* s) {
#if defined(DK_FP64_UNIT) && DK_FP64_UNIT
  const double C[16] = {1.0, 0.9238795325112867, 0.7071067811865476, 0.3826834323650898,
                        6.123233995736766e-17, -0.3826834323650897, -0.7071067811865475, -0.9238795325112867,
                        -1.0, -0.9238795325112868, -0.7071067811865477, -0.3826834323650899,
                        -1.8369701987210297e-16, 0.3826834323650896, 0.7071067811865474, 0.9238795325112866};
  const double S[16] = {0.0, 0.3826834323650898, 0.7071067811865475, 0.9238795325112867,
                        1.0, 0.9238795325112867, 0.7071067811865476, 0.3826834323650899,
                        1.2246467991473532e-16, -0.3826834323650897, -0.7071067811865475, -0.9238795325112867,
                        -1.0, -0.9238795325112868, -0.7071067811865477, -0.3826834323650895};
#else
  const float C[16] = {1.0f, 0.923879504f, 0.707106769f, 0.382683426f, 6.12323426e-17f, -0.382683426f,
                       -0.707106769f, -0.923879504f, -1.0f, -0.923879504f, -0.707106769f, -0.382683426f,
                       -1.83697015e-16f, 0.382683426f, 0.707106769f, 0.923879504f};
  const float S[16] = {0.0f, 0.382683426f, 0.707106769f, 0.923879504f, 1.0f, 0.923879504f, 0.707106769f,
                       0.382683426f, 1.22464685e-16f, -0.382683426f, -0.707106769f, -0.923879504f, -1.0f,
                       -0.923879504f, -0.707106769f, -0.382683426f};
#endif
  *c = C[i]; *s = S[i];
}

#if CY_HAS_MESH
__device__ int cy_intersect1(int s1, int s2, int l1, int l2, int* res) {
  int count = 0;
  for (int i = s1; i < s1 + l1; i++)
    for (int j = s2; j < s2 + l2; j++)
      if (c_mpmap[i] == c_mpmap[j]) { res[count++] = c_mpmap[i]; if (count == 2) return 2; }
  return count;
}
__device__ int cy_intersect2(const int* a1, int s2, int l1, int l2, int* res) {
  int count = 0;
  for (int i = 0; i < l1; i++)
    for (int j = s2; j < s2 + l2; j++)
      if (a1[i] == c_mpmap[j]) { res[count++] = a1[i]; if (count == 2) return 2; }
  return count;
}
#endif

#define CY_SINK_MAX 4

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

namespace cycr {
using Impl = CyCcd<RF, (bool)CY_DOUBLE_TOL, false, false>;
using CGeom = Impl::CGeom;
using Sink = Impl::Sink;
__device__ __forceinline__ void cy_pair(CGeom g1, CGeom g2, Sink& o, CyRec* rec, bool use) { Impl::cy_pair(g1, g2, o, rec, use); }
}  // namespace cycr

namespace cycd {
#if CY_NT > 1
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

#if CY_WS
#define CY_WS_SLOT_BYTES ((((sizeof(cycd::Polytope) + 255) & ~(size_t)255) + sizeof(cycd::CyBuf) + 255) & ~(size_t)255)
#endif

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
  if (cot && rec->kind >= 0) {
    *dist = rec->dist;
    for (int k = 0; k < 3; k++) pos[k] = rec->pos[k];
    for (int k = 0; k < 9; k++) fr[k] = rec->fr[k];
  } else {
    CSink o;
    cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, false);
    int c = -1;
    for (int i = 0; i < o.n; i++) if (o.slot[i] == slot) c = i;
    if (c < 0) { rec->kind = -1; return -1; }
    *dist = o.dist[c];
    for (int k = 0; k < 3; k++) pos[k] = o.pos[c][k];
    for (int k = 0; k < 9; k++) fr[k] = o.fr[c][k];
    if (rec->kind > 0) {  // the record's contact `slot` over RF: the forward's bits, else the full replay
      cyc_pair_x(t1, g1, p1, q1, s1, t2, g2, p2, q2, s2, o, rec, true);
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
#if CY_SMOOTH_IFT
  if (!use && sp_ift(t1, p1, q1, s1, t2, p2, q2, s2, *dist, pos, fr, cot, nbar, gb)) return 0;
#endif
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
