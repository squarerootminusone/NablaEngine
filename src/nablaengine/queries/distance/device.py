"""CUDA source of the forest engine's distance queries (nablaengine.dist_query is the interface)."""
import mujoco
import numpy as np
from nablaengine.model import topology as _topology
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

QTYPE = {int(mujoco.mjtGeom.mjGEOM_PLANE): 0, int(mujoco.mjtGeom.mjGEOM_SPHERE): 1,
         int(mujoco.mjtGeom.mjGEOM_CAPSULE): 2, int(mujoco.mjtGeom.mjGEOM_BOX): 3, int(mujoco.mjtGeom.mjGEOM_MESH): 4,
         int(mujoco.mjtGeom.mjGEOM_CYLINDER): 5, int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): 6}
TERRAIN_GEOM = -1


def _arr(name, kind, vals):
    vals = list(vals) or [0]
    if kind == "f":
        body = ", ".join(repr(float(np.float32(v))) + "f" for v in vals)
        return f"__device__ const float {name}[{len(vals)}] = {{{body}}};\n"
    return f"__device__ const int {name}[{len(vals)}] = {{{', '.join(str(int(v)) for v in vals)}}};\n"


def _fixture_of(m):
    from nablaengine.engine.forward import step
    table = _topology.collision_geoms(m)
    out = {}
    for i, f in enumerate(step.fixture_groups(m)):
        for g in f["geoms"]:
            out[table[g]] = i
    return out


def tables(m, slots, terrain=False, extra_pairs=()):
    """#defines and __device__ const arrays of the query geoms and the slots (lists of model geom id pairs). terrain:
    a terrain build (TERRAIN_GEOM in a pair: the terrain query geom DST_TG, the last query geom). extra_pairs: more
    model geom id pairs whose geoms join the query geom table (not queried by the slots; a library built on this one
    may use them). Returns (the header text, the query geoms' model ids in table order)."""
    allg = {g for s in slots for pr in s for g in pr} | {g for pr in extra_pairs for g in pr}
    ter = TERRAIN_GEOM in allg
    if ter:
        if not terrain:
            raise ValueError("a terrain query pair needs a terrain build (init(terrain=...))")
        for pr in [pr for s in slots for pr in s] + list(extra_pairs):
            if pr[0] == TERRAIN_GEOM or (pr[1] == TERRAIN_GEOM and (
                    int(m.geom_bodyid[pr[0]]) == 0 or int(m.geom_type[pr[0]]) == mujoco.mjtGeom.mjGEOM_PLANE)):
                raise ValueError(f"terrain pair {pr}: (a moving non-plane geom, the terrain), the terrain second")
    geoms = sorted(allg - {TERRAIN_GEOM})
    gid = {g: i for i, g in enumerate(geoms)}
    if ter:
        gid[TERRAIN_GEOM] = len(geoms)
    for g in geoms:
        if int(m.geom_type[g]) not in QTYPE:
            raise ValueError(f"geom {g} ({m.geom(g).name}): type {int(m.geom_type[g])} is not supported by the queries")
    for s in slots:
        for a, b in s:
            if int(m.geom_type[a]) == mujoco.mjtGeom.mjGEOM_PLANE and int(m.geom_type[b]) == mujoco.mjtGeom.mjGEOM_PLANE:
                raise ValueError("a query pair of two planes")
    fix = _fixture_of(m)
    meshes = sorted({int(m.geom_dataid[g]) for g in geoms if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH})
    mid = {k: i for i, k in enumerate(meshes)}
    mv, vadr, vnum, eadr, ea, nbadr, nb = [], [], [], [], [], [], []
    for k in meshes:
        va, vn, ga = int(m.mesh_vertadr[k]), int(m.mesh_vertnum[k]), int(m.mesh_graphadr[k])
        vadr.append(len(mv) // 3)
        if ga >= 0:
            g = m.mesh_graph
            nh, nf = int(g[ga]), int(g[ga + 1])
            edgeadr = g[ga + 2:ga + 2 + nh]
            globalid = g[ga + 2 + nh:ga + 2 + 2 * nh]
            local = g[ga + 2 + 2 * nh:ga + 2 + 2 * nh + nh + 3 * nf]
            mv += list(m.mesh_vert[va + globalid].ravel())
            vnum.append(nh)
            eadr.append(len(ea))
            ea += [int(x) for x in edgeadr]
            nbadr.append(len(nb))
            nb += [int(x) for x in local]
        else:
            mv += list(m.mesh_vert[va:va + vn].ravel())
            vnum.append(vn)
            eadr.append(-1)
            nbadr.append(0)
    pairs = [pr for s in slots for pr in s]
    start = np.cumsum([0] + [len(s) for s in slots])
    h = (f"#define DST_NG {len(geoms) + ter}  // query geoms (dist_device.tables)\n"
         f"#define DST_NS {len(slots)}  // slots\n"
         f"#define DST_NP {len(pairs)}  // the slots' geom pairs\n#define DST_NMESH {len(meshes)}\n")
    tg = [0] if ter else []
    if terrain:
        h += (f"#define DST_TG {len(geoms) if ter else -2}  // the terrain query geom\n"
              "#define DST_FW 4  // query face words\n")
    h += _arr("c_hq_body", "i", [m.geom_bodyid[g] for g in geoms] + tg)
    h += _arr("c_hq_fix", "i", [fix.get(g, -1) for g in geoms] + [-1] * len(tg))
    h += _arr("c_hq_type", "i", [QTYPE[int(m.geom_type[g])] for g in geoms] + [7] * len(tg))
    h += _arr("c_hq_mesh", "i", [mid[int(m.geom_dataid[g])] if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_MESH else -1
                                 for g in geoms] + [-1] * len(tg))
    h += _arr("c_hq_size", "f", list(np.asarray(m.geom_size[geoms]).ravel()) + [0.0] * 3 * len(tg))
    h += _arr("c_hq_pos", "f", list(np.asarray(m.geom_pos[geoms]).ravel()) + [0.0] * 3 * len(tg))
    h += _arr("c_hq_quat", "f", list(np.asarray(m.geom_quat[geoms]).ravel()) + [1.0, 0.0, 0.0, 0.0] * len(tg))
    h += _arr("c_hq_rb", "f", [1e30 if int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_PLANE else m.geom_rbound[g]
                               for g in geoms] + [1e30] * len(tg))
    h += _arr("c_hp_g", "i", [gid[g] for pr in pairs for g in pr])
    h += _arr("c_hs_start", "i", start)
    h += _arr("c_hm_v", "f", mv)
    h += _arr("c_hm_vadr", "i", vadr)
    h += _arr("c_hm_vnum", "i", vnum)
    h += _arr("c_hm_eadr", "i", eadr)
    h += _arr("c_hm_ea", "i", ea)
    h += _arr("c_hm_nbadr", "i", nbadr)
    h += _arr("c_hm_nb", "i", nb)
    return h, geoms


DEVICE = _cu.section("device.cuh", "dev")

QUERY_KERNELS = _cu.section("device.cuh", "kernels")


TER_DEVICE = _cu.section("device.cuh", "terrain")

TER_EDITS = (
    ("struct HGeom { float c[3], R[9], s[3]; int type, mesh, cache; };",
     "struct HGeom { float c[3], R[9], s[3]; int type, mesh, cache; float v[6][3]; };  // v: a t"
     "errain prism's"),
    ("__device__ void dst_support(HGeom& G, const float* d, float* p) {\n",
     "__device__ void dst_support(HGeom& G, const float* d, float* p) {\n"
     "  if (G.type == 7) {  // a terrain prism: the vertex farthest along d (world)\n    int i = 0;\n"
     "    float best = hq_dot(d, G.v[0]);\n    for (int j = 1; j < 6; j++) {\n"
     "      const float t = hq_dot(d, G.v[j]);\n      if (t > best) { best = t; i = j; }\n    }\n"
     "    for (int k = 0; k < 3; k++) p[k] = G.v[i][k];\n    return;\n  }\n"),
    ("template <class S>\n"
     "__device__ float dst_distance(const S& s, int g1, int g2, float* p1, float* p2, float* n) {\n"
     "  HGeom A, B;\n  dst_geom(s, g1, A);\n  dst_geom(s, g2, B);\n",
     "__device__ __noinline__ float dst_gdist(HGeom& A, HGeom& B, float* p1, float* p2, float* n,\n"
     "                                        bool want_depth = true) {\n"),
    ("  } else {\n    float depth = 0.f;\n",
     "  } else {\n"
     "    if (!want_depth) {  // overlapping cores: d <= 0, its depth not needed (want_depth false)\n"
     "      for (int k = 0; k < 3; k++) { p1[k] = A.c[k]; p2[k] = B.c[k]; n[k] = k == 2 ? 1.f : 0.f; }\n"
     "      return -1.f;\n    }\n    float depth = 0.f;\n"),
    ("  return dc - r1 - r2;\n}\n",
     "  return dc - r1 - r2;\n}\ntemplate <class S>\n"
     "__device__ float dst_distance(const S& s, int g1, int g2, float* p1, float* p2, float* n) {\n"
     "  HGeom A, B;\n  dst_geom(s, g1, A);\n  dst_geom(s, g2, B);\n  return dst_gdist(A, B, p1, p2, n);\n}\n"
     "@TER_DEVICE@"),
    ("int* b1, int* b2, int* gp = nullptr) {\n",
     "int* b1, int* b2, int* gp = nullptr,\n                     float reach = 0.f, HTer* T = nullptr) {\n"),
    ("    const float di = dst_distance(s, g1, g2, a1, a2, an);\n    if (di < d) {\n",
     "    HTer t;\n    const float di = dst_distance_r(s, g1, g2, reach, a1, a2, an, T ? &t : nullptr);\n"
     "    if (di < d || i == c_hs_start[k]) {  // (the first pair always: a terrain pair may fin"
     "d no element)\n      if (T) *T = t;\n"),
    ("    const float d = dst_slot(s, k, p1, p2, n, &b1, &b2, gp);\n",
     "    HTer T;\n    T.e = T.tri = -1;\n"
     "    const float d = dst_slot(s, k, p1, p2, n, &b1, &b2, gp, dmax, &T);\n"),
    ("      face[2 * o] = dst_face_id(G, n);\n      dst_geom(s, gp[1], G);\n"
     "      face[2 * o + 1] = dst_face_id(G, mn);\n",
     "      face[DST_FW * o] = dst_face_id(G, n);\n"
     "      if (gp[1] == DST_TG) {  // the terrain: a box's face, the element\n"
     "        face[DST_FW * o + 1] = T.e >= 0 && T.tri < 0 ? dst_face_id(T.B, mn) : -1;\n"
     "        face[DST_FW * o + 2] = T.e;\n        face[DST_FW * o + 3] = T.tri;\n      } else {\n"
     "        dst_geom(s, gp[1], G);\n        face[DST_FW * o + 1] = dst_face_id(G, mn);\n"
     "        face[DST_FW * o + 2] = face[DST_FW * o + 3] = -1;\n      }\n"),
    ("    const float d = dst_slot(s, k, p1, p2, n, &b1, &b2);\n",
     "    const float d = dst_slot(s, k, p1, p2, n, &b1, &b2, nullptr, dmax);\n"),
)


def terrain_text(device, kernels):
    """DEVICE and QUERY_KERNELS of a terrain build (TER_EDITS, TER_DEVICE)."""
    t = device + "@@KER@@" + kernels
    for a, b in TER_EDITS:
        n = t.count(a)
        if n != 1:
            raise RuntimeError(f"dist_device: terrain anchor found {n} times: {a[:60]!r}")
        t = t.replace(a, b)
    t = t.replace("@TER_DEVICE@", TER_DEVICE)
    device, kernels = t.split("@@KER@@")
    return device, kernels


def apply(engine, m, slots, terrain=False):
    """The engine text (adjoint.cuda_source's, include removed) followed by the query tables, the distance code and
    the query kernels. terrain: a terrain build's engine text (the terrain query geom, TER_DEVICE; the pairs may hold
    TERRAIN_GEOM as geom 2). Returns (text, query geom ids)."""
    head, geoms = tables(m, slots, terrain)
    dev, ker = DEVICE, QUERY_KERNELS
    if terrain:
        dev, ker = terrain_text(dev, ker)
    return engine + head + dev + ker, geoms
