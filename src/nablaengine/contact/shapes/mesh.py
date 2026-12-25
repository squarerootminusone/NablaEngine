"""Mesh collision geoms of the G1 engine (model_hooks): plane-mesh contacts, MuJoCo Warp 3.17's plane_convex
(mujoco_warp/_src/collision_primitive.py plane_convex, _hull4, _area4; Copyright 2025 The Newton Developers, Apache
License 2.0) in its order of operations: the mesh's deepest vertex along the plane's normal (exhaustive search below
10 vertices, else hill climbing on the convex hull's graph), then the incident polygon most anti-aligned with the
normal, pruned to at most four vertices keeping the deepest (MuJoCo's hull4), each a contact unless it lies above the
mesh's centre; up to 4 contacts, slots 0 .. 3."""
import mujoco
import numpy as np
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

GEOM = 6


def _geoms(m):
    from nablaengine.engine.assembly.helpers import collision_geoms
    return collision_geoms(m)


def tables(m):
    """g1_engine.mesh_tables.mesh_tables of the collision geoms (None without a mesh among them)."""
    from nablaengine.contact.shapes import mesh_tables as convex
    return convex.mesh_tables(m, _geoms(m))


def layout(m):
    """[(symbol, kind, length)] of the mesh arrays (empty without mesh collision geoms)."""
    from nablaengine.contact.shapes import mesh_tables as convex
    return convex.layout(m, _geoms(m))


def constants(m):
    """The mesh arrays in layout() order (float32; ints as values)."""
    from nablaengine.contact.shapes import mesh_tables as convex
    return [a.astype(np.float32) for a in convex.constants(m, _geoms(m))]


def header(m):
    """The mesh arrays' declarations."""
    from nablaengine.contact.shapes import mesh_tables as convex
    mt = tables(m)
    s = mt["sizes"]
    return "".join(f"DKC {'int' if k == 'i' else 'float'} {sym}[{s[n]}];  // (g1_engine.mesh)\n"
                   for sym, k, n in convex.MESH_LAYOUT)


def pairs(m):
    """(model m has a pair with a mesh, every such pair is one the engine has: plane-mesh here, a mesh with a sphere,
    capsule, cylinder, box or mesh in g1_engine.cylccd)."""
    G = mujoco.mjtGeom
    mesh = int(G.mjGEOM_MESH)
    ok = {tuple(sorted((int(t), mesh))) for t in (G.mjGEOM_PLANE, G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER,
                                                  G.mjGEOM_BOX, G.mjGEOM_MESH)}
    with_mesh = [tuple(sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]]))))
                 for p in range(m.npair)]
    with_mesh = [t for t in with_mesh if mesh in t]
    return bool(with_mesh), all(t in ok for t in with_mesh)


DEVICE = _cu.section("mesh_prim.cuh", "dev")

FWD = """    else if (t2 == 6) {  // plane-mesh (g1_engine.mesh)
      float fr[9], d4[4], p4[12];
      msh_plane(p1, n, c_gmesh[g2], p2, q2, d4, p4);
      make_frame(n, fr);
      for (int i = 0; i < 4; i++)
        if (d4[i] < 0.f) add_contact(s, pair, i, d4[i], p4 + 3 * i, fr);
    }
"""

ADJ = _cu.section("mesh_prim.cuh", "adj")


SEARCH_ONCE = (
    ("__device__ int msh_plane_t(const T* pp, const T* n, int mi, const T* p2, const T* R2, T* dist, T* pos) {\n",
     "__device__ int msh_plane_t(const T* pp, const T* n, int mi, const T* p2, const T* R2, T* dist, T* pos,\n"
     "                           int* vid) {  // vid[slot]: the slot's vertex (g1_engine.mesh)\n"),
    ("  T dist0 = msh_dot(n, d0);\n  dist[0] = dist0;\n",
     "  T dist0 = msh_dot(n, d0);\n  dist[0] = dist0;\n  vid[0] = vertindex;\n"),
    ("    T vd = msh_dot(n, dp);\n    dist[ncon] = vd;\n",
     "    T vd = msh_dot(n, dp);\n    dist[ncon] = vd;\n    vid[ncon] = vi;\n"),
    ("__device__ __noinline__ void msh_plane(const float* pp, const float* n, int mi, const float* p2, const float* q2,\n"
     "                                       float* dist, float* pos) {\n",
     "__device__ __noinline__ void msh_plane(const float* pp, const float* n, int mi, const float* p2, const float* q2,\n"
     "                                       float* dist, float* pos, int* vid) {\n"),
    ("  msh_plane_t<RF>(P, N, mi, X, R, D, Q);\n", "  msh_plane_t<RF>(P, N, mi, X, R, D, Q, vid);\n"),
    ("      float fr[9], d4[4], p4[12];\n      msh_plane(p1, n, c_gmesh[g2], p2, q2, d4, p4);\n",
     "      float fr[9], d4[4], p4[12];\n      int vid_[4];\n      msh_plane(p1, n, c_gmesh[g2], p2, q2, d4, p4, vid_);\n"),
    ("// the forward's and the replay's single copy (over RF): dist[4], pos[12] as floats\n",
     "// one contact's distance and position from its vertex vi (g1_engine.mesh: msh_plane_t's expressions for slot 0 and the\n"
     "// polygon's slots, the same operations in the same order)\n"
     "template <class T>\n"
     "__device__ __forceinline__ void msh_slot_t(const T* pp, const T* n, int va, int vi, const T* p2, const T* R2, T* dist,\n"
     "                                           T* pos) {\n"
     "  T v[3], pt[3], dp[3];\n"
     "  msh_vert<T>(va + vi, v);\n"
     "  for (int k = 0; k < 3; k++) pt[k] = p2[k] + (R2[3 * k] * v[0] + R2[3 * k + 1] * v[1] + R2[3 * k + 2] * v[2]);\n"
     "  for (int k = 0; k < 3; k++) dp[k] = pt[k] - pp[k];\n"
     "  T vd = msh_dot(n, dp);\n"
     "  *dist = vd;\n"
     "  for (int k = 0; k < 3; k++) pos[k] = pt[k] - 0.5f * vd * n[k];\n"
     "}\n"
     "// the forward's and the replay's single copy (over RF): dist[4], pos[12] as floats\n"),
    ("      float d4[4], p4[12], R2[9];\n      msh_plane(p1, n, mi, p2, q2, d4, p4);\n",
     "      float d4[4], p4[12], R2[9];\n      int vid[4] = {0, 0, 0, 0};\n      msh_plane(p1, n, mi, p2, q2, d4, p4, vid);\n"),
    ("          D1 X[3], R[9], dd[4], pp[12];\n", "          D1 X[3], R[9], dd[4], pp[12];  // (g1_engine.mesh: slot `slot` only)\n"),
    ("          msh_plane_t<D1>(P, N, mi, X, R, dd, pp);\n",
     "          msh_slot_t<D1>(P, N, c_mvadr[mi], vid[slot], X, R, dd + slot, pp + 3 * slot);\n"),
    ("                                             float* dist, float* pos, float* fr, float* nu, const float* cot,\n"
     "                                             float* gb) {\n  int br = 0;\n",
     "                                             float* dist, float* pos, float* fr, float* nu, const float* cot,\n"
     "                                             float* gb, int* mvid) {  // mvid: a mesh slot's vertex (g1_engine.mesh)\n  int br = 0;\n"),
    ("      int vid[4] = {0, 0, 0, 0};\n      msh_plane(p1, n, mi, p2, q2, d4, p4, vid);\n"
     "      *dist = d4[slot];\n      for (int k = 0; k < 3; k++) pos[k] = p4[3 * slot + k];\n",
     "      int vid[4] = {0, 0, 0, 0};\n"
     "      if (cot && *mvid >= 0) {  // the contact's replay ran on this lane: its vertex (dist, pos are not read here)\n"
     "        vid[slot] = *mvid;\n        *dist = 0.f;\n        for (int k = 0; k < 3; k++) pos[k] = 0.f;\n"
     "      } else {\n        msh_plane(p1, n, mi, p2, q2, d4, p4, vid);\n        *mvid = vid[slot];\n"
     "        *dist = d4[slot];\n        for (int k = 0; k < 3; k++) pos[k] = p4[3 * slot + k];\n      }\n"),
    ("__device__ __forceinline__ int adj_pair_geom(int pair, int slot, const float (*gx)[3], const float (*gq)[4],\n"
     "                                             float* dist, float* pos, float* fr, float* nu, const float* cot,\n"
     "                                             float* gb) {\n",
     "__device__ __forceinline__ int adj_pair_geom(int pair, int slot, const float (*gx)[3], const float (*gq)[4],\n"
     "                                             float* dist, float* pos, float* fr, float* nu, const float* cot,\n"
     "                                             float* gb, int* mvid) {\n"),
    ("                          c_gsize + 3 * g2, dist, pos, fr, nu, cot, gb);\n",
     "                          c_gsize + 3 * g2, dist, pos, fr, nu, cot, gb, mvid);\n"),
    ("  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr);\n",
     "  int mvid = -1;  // (g1_engine.mesh: the replay's vertex for the VJP's call)\n"
     "  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr, &mvid);\n"),
    ("    adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb);\n",
     "    adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb, &mvid);\n"),
)


def hooks(m):
    """The (anchor, replacement, count) edits of the engine text for models with mesh collision geoms: the mesh arrays'
    declarations (with the device code: after DKC's definition, before g1_engine.cylccd's) and the plane-mesh pairs."""
    from nablaengine.engine.assembly.dual import DUAL_DEVICE, RF_DEVICE
    plane_anchor = "#if HAS_BOX\n    else if (t2 == 3) {\n"
    dev_anchor = "// box-box (MuJoCo Warp's box_box, margin 0): separating-axis test, then face-vertex or edge-edge clipping\n"
    dev = header(m) + DUAL_DEVICE + "#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n" + RF_DEVICE + "#endif\n" + DEVICE
    return ((plane_anchor, FWD + plane_anchor, 1),
            (dev_anchor, dev + dev_anchor, 1),
            ("    if (t2 != 2) return -1;\n", ADJ + "    if (t2 != 2) return -1;\n", 1)) + tuple((a, b, 1) for a, b in SEARCH_ONCE)
