"""Contact margins on the forest engine's convex pairs (forest_engine.margin's second part, MuJoCo Warp 3.17's margin
path; mujoco_warp/_src/collision_gjk.py, collision_convex.py, collision_primitive.py, Copyright 2025 The Newton
Developers, Apache License 2.0)."""
import numpy as np

from nablaengine.contact.margin import margin as _margin
from nablaengine.codegen.text import patch as _patch


def _pairs(m):
    from nablaengine.model import topology as step
    geoms = step.collision_geoms(m)
    gid = {g: i for i, g in enumerate(geoms)}
    out = []
    for p in range(m.npair):
        mg = float(m.pair_margin[p])
        if mg == 0 or _margin.pair_types(m, p) not in _margin.CONVEX:
            continue
        g1, g2 = step.pair_order(m, int(m.pair_geom1[p]), int(m.pair_geom2[p]))
        out.append((p, gid[g1], gid[g2], mg))
    return out


def active(m):
    """A convex pair with a nonzero margin (this module's edits)."""
    return _margin.convex_active(m)


def problems(m):
    """[(pair name, reason)] of the convex-pair margins this module does not take."""
    import mujoco
    if not active(m):
        return []
    out = []
    G = mujoco.mjtGeom
    from nablaengine.model import topology as model_hooks
    bb = (int(G.mjGEOM_BOX), int(G.mjGEOM_BOX))
    sbb = None
    seen = {}
    for p in range(m.npair):
        mg = float(m.pair_margin[p])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) or str(p)
        key = tuple(sorted((int(m.pair_geom1[p]), int(m.pair_geom2[p]))))
        if key in seen and seen[key] != np.float32(mg) and _margin.pair_types(m, p) in _margin.CONVEX:
            out.append((name, "two pairs of the same geoms with different margins"))
        seen[key] = np.float32(mg)
        if mg != 0 and _margin.pair_types(m, p) == bb and not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD):
            if sbb is None:
                sbb = model_hooks.sbb_boxbox(m)
            if sbb:
                out.append((name, "box-box margin on a G1-class model (nablaengine.ccd's box-box path: no margin)"))
    return out


def constants(m):
    """([c_cvmk, c_cvmv] as float32 arrays, their layout entries) or None without convex-pair margins."""
    if not active(m):
        return None
    from nablaengine.model import topology as step
    ng = len(step.collision_geoms(m))
    kv = {}
    for _, g1, g2, mg in _pairs(m):
        for a, b in ((g1, g2), (g2, g1)):
            kv[a * ng + b] = np.float32(mg)
    keys = sorted(kv)
    assert keys[-1] < (1 << 24), "forest_engine.margin_convex: geom keys beyond float32's integers"
    k = np.asarray(keys, np.float64).astype(np.float32)
    v = np.asarray([kv[x] for x in keys], np.float32)
    return [k, v], [("c_cvmk", "i", len(keys), 1), ("c_cvmv", "f", len(keys), 1)]


def _pmesh_max(m):
    import mujoco
    G = mujoco.mjtGeom
    t = (int(G.mjGEOM_PLANE), int(G.mjGEOM_MESH))
    return max([float(np.float32(m.pair_margin[p])) for p in range(m.npair) if _margin.pair_types(m, p) == t]
               + [0.0])


def decl(m):
    """The declarations and cvm_margin (inserted after forest_engine.margin's)."""
    from nablaengine.model import topology as step
    ng = len(step.collision_geoms(m))
    n = 2 * len(_pairs(m))
    pm = f"{np.float32(_pmesh_max(m)):.9g}"
    pm = pm if ("." in pm or "e" in pm) else pm + ".0"
    return (f"#define CY_HAS_MARGIN 1\n#define CVM_N {n}\n#define CVM_NG {ng}\n#define CVM_PMESH_MAX {pm}f\n"
            "DKC int c_cvmk[CVM_N];    // the convex pairs' geom keys g1 * CVM_NG + g2, both orders, sorted\n"
            "DKC float c_cvmv[CVM_N];  // their margins (forest_engine.margin_convex)\n"
            "// the margin of the pair of collision geoms g1, g2 (0: none)\n"
            "__device__ __forceinline__ float cvm_margin(int g1, int g2) {\n"
            "  const int key = g1 * CVM_NG + g2;\n"
            "  int lo = 0, hi = CVM_N - 1;\n"
            "  while (lo < hi) {\n"
            "    const int mid = (lo + hi) >> 1;\n"
            "    if (c_cvmk[mid] < key) lo = mid + 1; else hi = mid;\n"
            "  }\n"
            "  return c_cvmk[lo] == key ? c_cvmv[lo] : 0.f;\n"
            "}\n"
            "#define CVM_SZ(sz) ((int)((sz) - c_gsize) / 3)  // a collision geom's row from its size pointer\n")


_OBB = "  const float h1[3] = {a1[3], a1[4], a1[5]}, h2[3] = {a2[3], a2[4], a2[5]};\n"
_OBB_NEW = ("  const float om = 0.5f * cvm_margin(g1, g2);  // (forest_engine.margin_convex: the boxes widened by M / 2)\n"
            "  const float h1[3] = {a1[3] + om, a1[4] + om, a1[5] + om}, h2[3] = {a2[3] + om, a2[4] + om, a2[5] + om};\n")
_CB = "    if (dd.v < 0.f) {\n      float pos[3] = {pp[0].v, pp[1].v, pp[2].v}, n[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];"
_CB_NEW = ("    if (dd.v < cvm_margin(CVM_SZ(sz1), CVM_SZ(sz2))) {  // (forest_engine.margin_convex)\n"
           "      float pos[3] = {pp[0].v, pp[1].v, pp[2].v}, n[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];")
_BB_FWD = (("    const int nb = bb_box_box_t<RF>(P1, Q1, s1, P2, Q2, s2, 0.f, cd, cp, cn);",
            "    const float mgb = cvm_margin(CVM_SZ(s1), CVM_SZ(s2));  // (forest_engine.margin_convex)\n"
            "    const int nb = bb_box_box_t<RF>(P1, Q1, s1, P2, Q2, s2, mgb, cd, cp, cn);"),
           ("        if (cd[i].v < 0.f) {", "        if (cd[i].v < mgb) {"))
_BB_SLOT = (("  const int n = bb_box_box_t(p1, R1, s1, p2, R2, s2, 0.f, cd, cp, nrm);\n"
             "  if (slot < 0 || slot >= n || !(cd[slot] < 0.f)) return 0;",
             "  const float mgb = cvm_margin(CVM_SZ(s1), CVM_SZ(s2));  // (forest_engine.margin_convex)\n"
             "  const int n = bb_box_box_t(p1, R1, s1, p2, R2, s2, mgb, cd, cp, nrm);\n"
             "  if (slot < 0 || slot >= n || !(cd[slot] < mgb)) return 0;"),)
_PM_EARLY = "  if (c_mpnum[mi] <= 0 || dist0 > 0.f) return 1;  // (margin 0)"
_PM_EARLY_NEW = "  if (c_mpnum[mi] <= 0 || dist0 > CVM_PMESH_MAX) return 1;  // (forest_engine.margin_convex)"
_PM_HEAD = ("__device__ __noinline__ void plane_mesh_mj(const float* pp, const float* n, int g2i, const float* p2, "
            "const float* q2,\n                                           CSink& o) {")
_PM_HEAD_NEW = ("__device__ __noinline__ void plane_mesh_mj(const float* pp, const float* n, int g2i, const float* p2, "
                "const float* q2,\n                                           CSink& o, int g1i) {  // (g1i: "
                "forest_engine.margin_convex)")
_PM_FWD = "    if (d4[i] < 0.f) add_contact(o, 0, i, d4[i], p4 + 3 * i, fr);"
_PM_FWD_NEW = "    if (d4[i] < cvm_margin(g1i, g2i)) add_contact(o, 0, i, d4[i], p4 + 3 * i, fr);"
_PM_ADJ = "          if (d4[i] < 0.f) cvd::add_contact(o, 0, i, d4[i], p4 + 3 * i, f9);"
_PM_ADJ_NEW = "          if (d4[i] < cvm_margin(g1i, g2i)) cvd::add_contact(o, 0, i, d4[i], p4 + 3 * i, f9);"
_PM_CALL = "      CV_PLANE(p1, n, g2, p2, q2, o);\n"
_PM_CALL_HOST = "      CV_PLANE(g.gx[g1], n, g2, g.gx[g2], g.gq[g2], o);\n"
_HOST_DIST = "    g.con_dist[c] = o.dist[j];\n"


def _has(m, *pairs):
    import mujoco
    G = mujoco.mjtGeom
    want = {tuple(sorted((int(getattr(G, "mjGEOM_" + a)), int(getattr(G, "mjGEOM_" + b))))) for a, b in pairs}
    return any(float(m.pair_margin[p]) != 0 and _margin.pair_types(m, p) in want for p in range(m.npair))


def _nativeccd_off(m):
    import mujoco
    return bool(m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD)


def engine(src, m):
    """The final engine text with the convex pairs' margins (forest_engine.margin.engine, last); unchanged without
    them."""
    if not active(m):
        return src
    src = _patch.sub(src, _margin.DECL, _margin.DECL + decl(m), what="declarations")
    ccd = _has(m, ("CAPSULE", "CYLINDER"), ("CYLINDER", "CYLINDER"), ("CYLINDER", "BOX"), ("SPHERE", "ELLIPSOID"),
               ("CAPSULE", "ELLIPSOID"), ("ELLIPSOID", "ELLIPSOID"), ("ELLIPSOID", "CYLINDER"), ("ELLIPSOID", "BOX"),
               *[(t, "MESH") for t in ("SPHERE", "CAPSULE", "ELLIPSOID", "CYLINDER", "BOX", "MESH")]) \
        or (_has(m, ("BOX", "BOX")) and not _nativeccd_off(m))
    if ccd and "namespace cycr {" not in src:
        raise RuntimeError("forest_engine.margin_convex: native CCD pairs with margins but no cylccd text")
    if "__device__ bool obb_separated(" in src:
        src = _patch.sub(src, _OBB, _OBB_NEW, src.count(_OBB) or 1, what="obb_separated")
    if src.count(_CB):
        src = _patch.sub(src, _CB, _CB_NEW, 1, what="cb_contacts")
    elif _has(m, ("SPHERE", "BOX"), ("CAPSULE", "BOX")):
        raise RuntimeError("forest_engine.margin_convex: sphere-box / capsule-box margins without cb_contacts")
    if "bb_box_box_t<RF>(P1, Q1, s1, P2, Q2, s2, 0.f, cd, cp, cn);" in src:
        for a, b in _BB_FWD:
            src = _patch.sub(src, a, b, what="box_box's primitive")
        for a, b in _BB_SLOT:
            src = _patch.sub(src, a, b, src.count(a) or 1, what="bb_slot_t")
    elif _has(m, ("BOX", "BOX")) and _nativeccd_off(m):
        raise RuntimeError("forest_engine.margin_convex: box-box primitive margins without bb_box_box_t")
    if _PM_HEAD in src:
        src = _patch.sub(src, _PM_EARLY, _PM_EARLY_NEW, src.count(_PM_EARLY) or 1, what="plane_convex's early out")
        src = _patch.sub(src, _PM_HEAD, _PM_HEAD_NEW, what="plane_mesh_mj")
        src = _patch.sub(src, _PM_FWD, _PM_FWD_NEW, what="plane_mesh_mj's contacts")
        src = _patch.sub(src, _PM_ADJ, _PM_ADJ_NEW, what="adj_mesh_geom's plane-mesh contacts")
        src = _patch.sub(src, _PM_CALL, _PM_CALL.replace("o);", "o, g1);"), what="collide_pair's plane-mesh")
    elif _has(m, ("PLANE", "MESH")):
        raise RuntimeError("forest_engine.margin_convex: plane-mesh margins without plane_mesh_mj")
    return src


def host(text, m):
    """The host kernels' text (host.KERNEL) with the split forward's k_ccd storing d - M (add_contact's) and its
    plane-mesh call with the plane's geom; unchanged without convex-pair margins."""
    if not active(m):
        return text
    text = _patch.sub(text, _HOST_DIST, "    g.con_dist[c] = RSUB(o.dist[j], PMARGIN(pair));  // (forest_engine.margin_convex: "
                "d - includemargin)\n", what="k_ccd's distance")
    return _patch.sub(text, _PM_CALL_HOST, _PM_CALL_HOST.replace("o);", "o, g1);"), what="k_ccd's plane-mesh")
