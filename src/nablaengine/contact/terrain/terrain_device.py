"""Shared terrain collision CUDA device code (boxes, heightfields, native prisms, and hooks)."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

TERRAIN_DEVICE = (_cu.section("terrain_device.cuh", "geometry") + _cu.load("terrain_native.cuh")
                  + _cu.load("terrain_rays.cuh").replace("@@RAY_PRIMS@@\n", _cu.load("ray_prims.cuh"), 1)
                  + _cu.section("terrain_device.cuh", "collide"))


def _hf_ccd_text():
    """Heightfield prism CCD backed by the shared ccd_tpl template (box_box_ccd.TPL): HfcCfg, unified
    hfc_prism_run for hfc_box / hfc_mesh / hfc_deep, and hfc_deep for sphere/capsule deep contacts."""
    from nablaengine.contact.ccd import box_box_ccd as ccd
    hfc = r"""#ifndef HFC_DEFINED
#define HFC_DEFINED
#ifndef HFC_ITERATIONS
#define HFC_ITERATIONS 50
#endif
#ifndef HFC_CCD_TOLERANCE
#define HFC_CCD_TOLERANCE 1e-6f
#endif
#if defined(HAS_MESH) && HAS_MESH
#ifdef CV_EXHAUSTIVE
#define HFC_EXHAUSTIVE CV_EXHAUSTIVE
#else
#define HFC_EXHAUSTIVE 1
#endif
#endif

using hfc_f3 = ccd_tpl::V3<float>;
using hfc_SupportPoint = ccd_tpl::SupportPoint<float>;
__device__ __forceinline__ hfc_f3 hfc_mk3(float x, float y, float z) { return ccd_tpl::mk3<float>(x, y, z); }
__device__ __forceinline__ float hfc_cget(hfc_f3 a, int i) { return ccd_tpl::cget(a, i); }

struct HfcCfg {
  using Real = float;
  static constexpr int EPA_ITERS = HFC_ITERATIONS;
#if defined(DK_FP64_UNIT) && DK_FP64_UNIT
  static constexpr bool DOUBLE_TOL = true;
#else
  static constexpr bool DOUBLE_TOL = false;
#endif
  static constexpr bool GJK_HERE = true;
  static constexpr bool TRACK_SUBDIST = false;
  static constexpr bool OUTLINE_GJK = false;
  struct CGeom {
    hfc_f3 pos;
    float R[9];
    hfc_f3 size;
    int type;
    int index;
    const hfc_f3* pv;
    int mesh;
  };
  static __device__ hfc_SupportPoint support(const CGeom& g, hfc_f3 dir) {
    if (g.type == 1) return ccd_tpl::sph_support(g.pos, g.size.x, dir);
    if (g.type == 7) return ccd_tpl::prism_support(g.pv, dir);
    hfc_f3 ld = ccd_tpl::rtmul(g.R, dir);
    if (g.type == 3) return ccd_tpl::box_support(g.pos, g.R, g.size, ld);
    if (g.type == 2) return ccd_tpl::cap_support(g.pos, g.R, g.size, ld);
    if (g.type == 5) return ccd_tpl::cyl_support_c(g.pos, g.R, g.size, ld);
    if (g.type == 8) return ccd_tpl::ell_support_c(g.pos, g.R, g.size, ld);
#if defined(HAS_MESH) && HAS_MESH
    if (g.type == 4)
      return ccd_tpl::mesh_support_core<float, (bool)HFC_EXHAUSTIVE, false, true>(
          g.mesh, g.index, g.pos, g.R, ld, c_mvert, c_mvadr, c_mvnum, c_mgadr, c_mgraph, c_mextrema);
#endif
    hfc_SupportPoint sp; sp.cached = -1; sp.vidx = -1;
    return sp;
  }
};
using hfc_CGeom = HfcCfg::CGeom;
__device__ __forceinline__ hfc_SupportPoint hfc_cv_support(const hfc_CGeom& g, hfc_f3 dir) {
  return HfcCfg::support(g, dir);
}

// Shared heightfield prism GJK -> polytope2/3/4 -> EPA -> witness pipeline (hfc_box, hfc_mesh, hfc_deep)
__device__ bool hfc_prism_run(const float (*v)[3], float zb, hfc_CGeom& g2, bool disc, float* dist,
                              hfc_f3* x1, hfc_f3* x2, float* feat = nullptr) {
  const bool tri0 = v[2][0] == v[0][0];
  const int ord[3] = {tri0 ? 2 : 0, tri0 ? 0 : 2, 1};
  hfc_f3 pv[6];
  for (int i = 0; i < 3; i++) {
    pv[3 + i] = hfc_mk3(v[ord[i]][0], v[ord[i]][1], v[ord[i]][2]);
    pv[i] = hfc_mk3(v[ord[i]][0], v[ord[i]][1], zb);
  }
  hfc_CGeom g1;
  g1.pos = hfc_mk3(0.f, 0.f, 0.f);
  for (int k = 0; k < 9; k++) g1.R[k] = (k % 4 == 0) ? 1.f : 0.f;
  g1.size = hfc_mk3(0.f, 0.f, 0.f); g1.type = 7; g1.index = -1; g1.pv = pv; g1.mesh = -1;
  hfc_f3 c1 = hfc_mk3(0.f, 0.f, 0.f);
  for (int i = 0; i < 6; i++) c1 = c1 + pv[i];
  c1 = c1 * (1.f / 6.f);
  const float tol = HFC_CCD_TOLERANCE;
  ccd_tpl::GJKResult<float, false> res;
  ccd_tpl::cv_gjk<HfcCfg>(tol, HFC_ITERATIONS, g1, g2, c1, g2.pos, 0.f, disc, res);
  if (res.dist > tol || res.dim < 2 || res.separated) return false;
  ccd_tpl::Polytope<float, HFC_ITERATIONS> pt;
  pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0;
  if (res.dim == 2) { ccd_tpl::polytope2<HfcCfg>(pt, res, g1, g2); if (pt.status == -1) res.dim = 3; }
  else if (res.dim == 4) { ccd_tpl::polytope4<HfcCfg>(pt, res); if (pt.status == -1) res.dim = 3; }
  if (res.dim == 3) { pt.nface = 0; pt.nvert = 0; pt.nhorizon = 0; pt.status = 0; ccd_tpl::polytope3<HfcCfg>(pt, res, g1, g2); }
  if (pt.status) return false;
#if CV_EPA_C
  const int f = ccd_tpl::cv_epa_c<HfcCfg>(tol, HFC_ITERATIONS, pt, g1, g2, disc);
#else
  const int f = ccd_tpl::cv_epa<HfcCfg>(tol, HFC_ITERATIONS, pt, g1, g2, disc);
#endif
  if (f < 0) return false;
  const float dd = ccd_tpl::epa_witness(pt, f, x1, x2);
  if (feat) {
    int fv[3];
    ccd_tpl::face_verts(pt.face[f], fv);
    for (int k = 0; k < 3; k++) {
      const hfc_f3 a = pt.vert[2 * fv[k]], b = pt.vert[2 * fv[k] + 1];
      feat[3 * k] = a.x; feat[3 * k + 1] = a.y; feat[3 * k + 2] = a.z;
      feat[9 + 3 * k] = b.x; feat[9 + 3 * k + 1] = b.y; feat[9 + 3 * k + 2] = b.z;
    }
  }
  if (!(dd < 0.f)) return false;
  *dist = dd;
  return true;
}

__device__ __noinline__ bool hfc_deep(const float (*P)[3], const float* a, const float* d, float r, float* dist,
                                      float* n, float* t) {
  hfc_CGeom g2;
  const float dl = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  g2.pos = hfc_mk3(a[0] + 0.5f * d[0], a[1] + 0.5f * d[1], a[2] + 0.5f * d[2]);
  g2.index = -1; g2.pv = 0; g2.mesh = -1;
  if (dl > 0.f) {
    const hfc_f3 z = hfc_mk3(d[0] / dl, d[1] / dl, d[2] / dl);
    const hfc_f3 h = fabsf(z.x) < 0.9f ? hfc_mk3(1.f, 0.f, 0.f) : hfc_mk3(0.f, 1.f, 0.f);
    const hfc_f3 x = ccd_tpl::nz3(ccd_tpl::cr3(h, z)), y = ccd_tpl::cr3(z, x);
    g2.R[0] = x.x; g2.R[1] = y.x; g2.R[2] = z.x; g2.R[3] = x.y; g2.R[4] = y.y; g2.R[5] = z.y;
    g2.R[6] = x.z; g2.R[7] = y.z; g2.R[8] = z.z;
    g2.size = hfc_mk3(r, 0.5f * dl, 0.f); g2.type = 2;
  } else {
    for (int k = 0; k < 9; k++) g2.R[k] = (k % 4 == 0) ? 1.f : 0.f;
    g2.size = hfc_mk3(r, 0.f, 0.f); g2.type = 1;
  }
  float dd;
  hfc_f3 x1, x2;
  if (!hfc_prism_run(P, P[3][2], g2, false, &dd, &x1, &x2)) return false;
  const hfc_f3 nv = ccd_tpl::nz3(x1 - x2), pos = 0.5f * (x1 + x2);
  *dist = dd; n[0] = nv.x; n[1] = nv.y; n[2] = nv.z;
  const float s = r + 0.5f * dd;
  const float w[3] = {pos.x + s * nv.x - a[0], pos.y + s * nv.y - a[1], pos.z + s * nv.z - a[2]};
  const float d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
  *t = d2 > 0.f ? fminf(fmaxf((w[0] * d[0] + w[1] * d[1] + w[2] * d[2]) / d2, 0.f), 1.f) : 0.f;
  return true;
}
#endif
"""
    return ccd.TPL + hfc


_HFC_ANCHOR = "// the candidates of the core a + t d (t in [0, 1]; d = 0: a sphere) with radius r against the prism of top vertices"
TERRAIN_DEVICE = TERRAIN_DEVICE.replace(_HFC_ANCHOR, _hf_ccd_text() + _HFC_ANCHOR, 1)

TERRAIN_HOOKS = (
    ("""template <class S>
__device__ DK_INL_COLLIDE void collide_pair(S& s, int pair) {""",
     None),
    ("""  unsigned char con_slot[MAXCON];  // which contact of its pair (tape): plane-capsule end, parallel capsule-capsule candidate
""",
     """  unsigned char con_slot[MAXCON];  // which contact of its pair (tape): plane-capsule end, parallel capsule-capsule candidate
  unsigned short con_elem[MAXCON];  // terrain builds: the contact's terrain element (add_contact's slot >> 8)
"""),
    ("""  float con_mu[MAXCON];
  unsigned char con_slot[MAXCON];
  float *con_dist""",
     """  float con_mu[MAXCON];
  unsigned char con_slot[MAXCON];
  unsigned short con_elem[MAXCON];
  float *con_dist"""),
    ("""  s.con_slot[c] = (unsigned char)slot;
""",
     """  s.con_slot[c] = (unsigned char)slot;
  s.con_elem[c] = (unsigned short)(slot >> 8);
"""),
    ("""      unsigned e0 = 2 * i < ncon ? (unsigned)s.con_pair[2 * i] | (unsigned)s.con_slot[2 * i] << 9 : TAPE_CON_NONE;
      unsigned e1 = 2 * i + 1 < ncon ? (unsigned)s.con_pair[2 * i + 1] | (unsigned)s.con_slot[2 * i + 1] << 9
                                     : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e0 | e1 << 16));""",
     """      unsigned e0 = 2 * i < ncon ? (unsigned)s.con_pair[2 * i] | (unsigned)s.con_slot[2 * i] << 10 : TAPE_CON_NONE;
      unsigned e1 = 2 * i + 1 < ncon ? (unsigned)s.con_pair[2 * i + 1] | (unsigned)s.con_slot[2 * i + 1] << 10
                                     : TAPE_CON_NONE;
      __stcs(rec + OFF_CON + i, __uint_as_float(e0 | e1 << 16));
      unsigned x0 = 2 * i < ncon ? (unsigned)s.con_elem[2 * i] : 0u;
      unsigned x1 = 2 * i + 1 < ncon ? (unsigned)s.con_elem[2 * i + 1] : 0u;
      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));"""),
    ("""        if (PPLANE(pr)) {
#if FLOOR_G >= 0""",
     """        if (PPLANE(pr)) {
#if !TERRAIN_FLOOR
          keep = false;
#else
#if FLOOR_G >= 0"""),
    ("""          keep = dot3(dif, n) <= RFMA(c_grbound[g2], 1.f + 1e-5f, 1e-6f);
        } else {""",
     """          keep = dot3(dif, n) <= RFMA(c_grbound[g2], 1.f + 1e-5f, 1e-6f);
#endif
        } else {"""),
    ("""    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);
""",
     """    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);
    collide_terrain(s, lane);
"""),
    ("""  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
  {  // contact Jacobians:""",
     """  int ncon = uniform_int(min(s.ncon, MAXCON), 7);
  terrain_sort_contacts(s, ncon, lane);
  {  // contact Jacobians:"""),
)


TERRAIN_NATIVE_HOOKS = (
    ("""  unsigned short con_elem[MAXCON];  // terrain builds: the contact's terrain element (add_contact's slot >> 8)
""",
     """  unsigned short con_elem[MAXCON];  // terrain builds: the contact's terrain element (add_contact's slot >> 8)
  unsigned con_aux[MAXCON];  // native heightfield contacts: the candidate id (HfCand.pid), else 0
"""),
    ("""  unsigned short con_elem[MAXCON];
  float *con_dist""",
     """  unsigned short con_elem[MAXCON];
  unsigned con_aux[MAXCON];
  float *con_dist"""),
    ("""  s.con_elem[c] = (unsigned short)(slot >> 8);
  s.con_dim[c] = PDIM(pair);
  s.con_dist[c] = dist;
  for (int k = 0; k < 3; k++) s.con_pos[c][k] = pos[k];
  for (int k = 0; k < 9; k++) s.con_frame[c][k] = frame[k];
  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);
  return true;""",
     """  s.con_elem[c] = (unsigned short)(slot >> 8);
  s.con_aux[c] = 0u;
  s.con_dim[c] = PDIM(pair);
  s.con_dist[c] = dist;
  for (int k = 0; k < 3; k++) s.con_pos[c][k] = pos[k];
  for (int k = 0; k < 9; k++) s.con_frame[c][k] = frame[k];
  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);
  return true;"""),
    ("""      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));""",
     """      __stcs(rec + OFF_TELEM + i, __uint_as_float(x0 | x1 << 16));
      __stcs(rec + OFF_TAUX + 2 * i, __uint_as_float(2 * i < ncon ? s.con_aux[2 * i] : 0u));
      if (2 * i + 1 < MAXCON) __stcs(rec + OFF_TAUX + 2 * i + 1, __uint_as_float(2 * i + 1 < ncon ? s.con_aux[2 * i + 1] : 0u));"""),
)

