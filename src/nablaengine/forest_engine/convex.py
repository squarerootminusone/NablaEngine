"""Convex mesh table helpers, OBB culling, and dual sink primitives for the forest engine.

All mesh pair narrow-phase and adjoint collisions are routed to g1_engine.mesh (plane-mesh) and
g1_engine.cylccd (convex pairs) by forest_engine.model_hooks; this module provides the shared mesh
table declarations, f3 vector helpers, OBB broad-phase cull, and the cvd:: dual sink helpers."""
import mujoco

MESH = 4
from nablaengine.g1_engine.mesh_tables import MESH_LAYOUT, constants, layout, mesh_tables  # noqa: F401 (convex.constants / layout: callers use them here)


def header(m, geoms):
    """#defines and declarations of the convex collision code (HAS_MESH 0 without mesh collision geoms)."""
    mt = mesh_tables(m, geoms)
    if mt is None:
        return "#define HAS_MESH 0\n"
    s = mt["sizes"]
    epa_it = int(m.opt.ccd_iterations)
    decl = "".join(f"DKC {'int' if k == 'i' else 'float'} {sym}[{s[n]}];\n" for sym, k, n in MESH_LAYOUT)
    multiccd = int(not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD))
    return (f"#define HAS_MESH 1\n#define CCD_ITERATIONS {epa_it}\n#define CCD_TOLERANCE {float(m.opt.ccd_tolerance):.9g}f\n"
            f"#define MULTICCD {multiccd}\n#define NPOLYMAX {max(mt['poly_max'], 4)}\n"
            f"#define NMESHDEG {max(mt['deg_max'], 3)}\n" + decl)


COMMON = r"""
// vector helpers (forest_engine.convex) and the OBB test of the pairs the split forward computes in k_ccd
struct f3 { float x, y, z; };
__device__ __forceinline__ f3 mk3(float x, float y, float z) { f3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ f3 ld3(const float* p) { return mk3(p[0], p[1], p[2]); }
__device__ __forceinline__ f3 operator+(f3 a, f3 b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ f3 operator-(f3 a, f3 b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ f3 operator-(f3 a) { return mk3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ f3 operator*(float s, f3 a) { return mk3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ f3 operator*(f3 a, float s) { return mk3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ f3 operator/(f3 a, float s) { return mk3(a.x / s, a.y / s, a.z / s); }
__device__ __forceinline__ float dt3(f3 a, f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ f3 cr3(f3 a, f3 b) { return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ float nm3(f3 a) { return sqrtf(dt3(a, a)); }
__device__ __forceinline__ f3 nz3(f3 a) { float n = nm3(a); return n > 0.f ? a / n : mk3(0.f, 0.f, 0.f); }  // wp.normalize
__device__ __forceinline__ float cvsign(float x) { return x < 0.f ? -1.f : 1.f; }  // wp.sign
__device__ __forceinline__ float cget(f3 a, int i) { return i == 0 ? a.x : (i == 1 ? a.y : a.z); }
__device__ __forceinline__ void cset(f3& a, int i, float v) { if (i == 0) a.x = v; else if (i == 1) a.y = v; else a.z = v; }
// R (row-major 3x3) times v, and its transpose
__device__ __forceinline__ f3 rmul(const float* R, f3 v) {
  return mk3(R[0] * v.x + R[1] * v.y + R[2] * v.z, R[3] * v.x + R[4] * v.y + R[5] * v.z, R[6] * v.x + R[7] * v.y + R[8] * v.z);
}
__device__ __forceinline__ f3 rtmul(const float* R, f3 v) {
  return mk3(R[0] * v.x + R[3] * v.y + R[6] * v.z, R[1] * v.x + R[4] * v.y + R[7] * v.z, R[2] * v.x + R[5] * v.y + R[8] * v.z);
}

// the geoms' oriented bounding boxes (MuJoCo's geom_aabb in the geom frames) are separated: a separating-axis test on
// the 15 axes with a slack of 1e-6 (+1e-6 on |R|: parallel edges), conservative, so a pair it drops has no contact
__device__ bool obb_separated(int g1, const float* p1, const float* q1, int g2, const float* p2, const float* q2) {
  float R1[9], R2[9];
  quat2mat(q1, R1);
  quat2mat(q2, R2);
  const float* a1 = c_gaabb + 6 * g1;
  const float* a2 = c_gaabb + 6 * g2;
  f3 c1 = ld3(p1) + rmul(R1, ld3(a1)), c2 = ld3(p2) + rmul(R2, ld3(a2));
  const float h1[3] = {a1[3], a1[4], a1[5]}, h2[3] = {a2[3], a2[4], a2[5]};
  f3 tw = c2 - c1;
  float t[3] = {R1[0] * tw.x + R1[3] * tw.y + R1[6] * tw.z, R1[1] * tw.x + R1[4] * tw.y + R1[7] * tw.z,
                R1[2] * tw.x + R1[5] * tw.y + R1[8] * tw.z};  // in frame 1
  float R[3][3], A[3][3];  // R = R1' R2: R[i][j] = axis i of 1 . axis j of 2
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      R[i][j] = R1[i] * R2[j] + R1[3 + i] * R2[3 + j] + R1[6 + i] * R2[6 + j];
      A[i][j] = fabsf(R[i][j]) + 1e-6f;
    }
  const float slack = 1e-6f;
  for (int i = 0; i < 3; i++)
    if (fabsf(t[i]) > h1[i] + h2[0] * A[i][0] + h2[1] * A[i][1] + h2[2] * A[i][2] + slack) return true;
  for (int j = 0; j < 3; j++)
    if (fabsf(t[0] * R[0][j] + t[1] * R[1][j] + t[2] * R[2][j]) > h1[0] * A[0][j] + h1[1] * A[1][j] + h1[2] * A[2][j] + h2[j] + slack)
      return true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      float ra = h1[i1] * A[i2][j] + h1[i2] * A[i1][j], rb = h2[j1] * A[i][j2] + h2[j2] * A[i][j1];
      if (fabsf(t[i2] * R[i1][j] - t[i1] * R[i2][j]) > ra + rb + slack) return true;
    }
  return false;
}

"""

# Fallback stubs for CV_PAIR / CV_PLANE; model_hooks.plane_mesh_hooks and model_hooks.convex_mj_hooks replace
# these macros with plane_mesh_mj and convex_pair_mj whenever the corresponding pair classes are present.
DEVICE = r"""
#if HAS_MESH
__device__ __forceinline__ void convex_pair(int, int, const float*, const float*, int, int, const float*, const float*,
                                            CSink& o) { o.n = 0; o.unsupported = 0; }
__device__ __forceinline__ void plane_mesh(const float*, const float*, int, const float*, const float*,
                                           CSink& o) { o.n = 0; o.unsupported = 0; }
#define CV_PAIR convex_pair
#define CV_PLANE plane_mesh
#endif
"""


def instantiate(ns="cvd", real="D1"):
    """Dual sink and frame helpers in namespace ns (real: D1) for model_hooks' mesh adjoint (ADJ_MESH)."""
    head = r"""
namespace @NS@ {  // forest_engine.convex dual sink helpers (model_hooks.convex_dual_source)
using real = @REAL@;
struct DSink {
  int n, unsupported;
  int slot[SINK_MAX];
  real dist[SINK_MAX], pos[SINK_MAX][3], fr[SINK_MAX][9];
};
__device__ __forceinline__ bool add_contact(DSink& o, int, int slot, real dist, const real* pos, const real* frame) {
  if (o.n >= SINK_MAX) { o.unsupported |= 4; return false; }
  o.slot[o.n] = slot;
  o.dist[o.n] = dist;
  for (int k = 0; k < 3; k++) o.pos[o.n][k] = pos[k];
  for (int k = 0; k < 9; k++) o.fr[o.n][k] = frame[k];
  o.n++;
  return true;
}
__device__ __forceinline__ void flag_unsupported(DSink& o, int bits) { o.unsupported |= bits; }
__device__ __forceinline__ void make_frame(const real* n, real* fr) {  // (as step.py's, without explicit roundings)
  real b[3] = {0.f, 0.f, 0.f};
  if (-0.5f < n[1] && n[1] < 0.5f) b[1] = 1.f; else b[2] = 1.f;
  real d = n[0] * b[0] + n[1] * b[1] + n[2] * b[2];
  for (int k = 0; k < 3; k++) b[k] = b[k] - n[k] * d;
  real bn = t_sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
  for (int k = 0; k < 3; k++) b[k] = b[k] / bn;
  real c[3] = {n[1] * b[2] - n[2] * b[1], n[2] * b[0] - n[0] * b[2], n[0] * b[1] - n[1] * b[0]};
  for (int k = 0; k < 3; k++) { fr[k] = n[k]; fr[3 + k] = b[k]; fr[6 + k] = c[k]; }
}
__device__ __forceinline__ void convex_pair(int, int, const real*, const real*, int, int, const real*, const real*,
                                            DSink& o) { o.n = 0; o.unsupported = 0; }
__device__ __forceinline__ void plane_mesh(const real*, const real*, int, const real*, const real*,
                                           DSink& o) { o.n = 0; o.unsupported = 0; }
}  // namespace @NS@
"""
    return ("#if HAS_MESH\n" + head + "#endif\n").replace("@NS@", ns).replace("@REAL@", real)
