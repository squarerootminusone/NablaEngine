"""Ellipsoid contacts of the forest engine (model_hooks): every pair MuJoCo 3.17 collides with an ellipsoid among the
forest engine's geom types.

- plane-ellipsoid (1 contact): MuJoCo Warp's primitive (mujoco_warp/_src/collision_primitive_core.py plane_ellipsoid;
  Copyright 2025 The Newton Developers, Apache License 2.0) in its order of operations, written once as a template
  over the scalar type: the forward and the adjoint's replay call the same __noinline__ float instance (ell_plane, the
  rotation matrix from ell_mat: the replay computes the forward's bits), the VJP replays the contact over duals
  (nablaengine.dual D1) along the ellipsoid's 6 pose directions (position; rotation about the world axes about its
  centre), as g1_engine.cylinder's plane-cylinder.
- sphere-, capsule-, ellipsoid-, cylinder-, box- and mesh-ellipsoid (1 contact): MuJoCo Warp 3.17's convex collision
  (GJK, EPA; an ellipsoid has neither faces nor edges, so no multicontact) as g1_engine.cylccd ports it, with MuJoCo
  Warp's ellipsoid support (collision_gjk.py support: R normalize(size * R'd) * size + pos; not discrete) added to its
  text: the forward over RF past the oriented-bounding-box test, the adjoint's replay over D1 (cyc_adj, the full
  replay: the support is smooth). mesh-ellipsoid is one of model_hooks.convex_mj_hooks' mesh pairs (CV_PAIR, ADJ_CCD);
  the others get the forward branch here and widen ADJ_CCD's condition."""
import mujoco
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

GEOM = 7

CCD_COND = "((t2 == 7 && (t1 == 1 || t1 == 2 || t1 == 7)) || (t1 == 7 && (t2 == 5 || t2 == 3)))"


def _types(m):
    return [tuple(sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]]))))
            for p in range(m.npair)]


def has_ellipsoid(m):
    """An ellipsoid in a contact pair."""
    ell = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
    return any(ell in t for t in _types(m))


def has_plane(m):
    """A plane-ellipsoid pair."""
    G = mujoco.mjtGeom
    return (int(G.mjGEOM_PLANE), int(G.mjGEOM_ELLIPSOID)) in _types(m)


def ccd_pairs(m):
    """A sphere-, capsule-, ellipsoid-, cylinder- or box-ellipsoid pair (MuJoCo's convex collision, CCD_COND)."""
    G = mujoco.mjtGeom
    ell = int(G.mjGEOM_ELLIPSOID)
    want = {tuple(sorted((ell, int(t)))) for t in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_ELLIPSOID,
                                                    G.mjGEOM_CYLINDER, G.mjGEOM_BOX)}
    return any(t in want for t in _types(m))


def check(m):
    """The ellipsoid pairs of model m the engine has none of (empty: all are supported): an ellipsoid against a geom
    type other than a plane, sphere, capsule, ellipsoid, cylinder, box or mesh."""
    G = mujoco.mjtGeom
    ell = int(G.mjGEOM_ELLIPSOID)
    ok = {tuple(sorted((int(t), ell))) for t in (G.mjGEOM_PLANE, G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_ELLIPSOID,
                                                  G.mjGEOM_CYLINDER, G.mjGEOM_BOX, G.mjGEOM_MESH)}
    return sorted({t for t in _types(m) if ell in t and t not in ok})


DEVICE = _cu.section("ellipsoid.cuh", "device")
FWD_PLANE = _cu.section("ellipsoid.cuh", "fwd_plane")
ADJ_PLANE = _cu.section("ellipsoid.cuh", "adj_plane")

def fwd_ccd(fn="cyc_pair_r"):
    """The forward's branch for CCD_COND (collide_pair): past the OBB test (forest_engine.convex), the contact of
    cylccd's forward (fn: its RF wrapper)."""
    return ("  if " + CCD_COND + " {  // sphere-, capsule-, ellipsoid-, cylinder-, box-ellipsoid (forest_engine.ellipsoid:\n"
            "    // g1_engine.cylccd's MuJoCo Warp 3.17 CCD), past the OBB test\n"
            "    if (obb_separated(g1, p1, q1, g2, p2, q2)) return;\n"
            "    CSink o;\n"
            f"    {fn}(t1, g1, p1, q1, sz1, t2, g2, p2, q2, sz2, o);\n"
            "    sink_flush(s, pair, o);\n"
            "    return;\n  }\n")


def hooks(m, part, fn="cyc_pair_r"):
    """The (anchor, replacement, count) edits of the forest text of model m (part "engine" or "forward") for its
    ellipsoid pairs (none without an ellipsoid in a pair): plane-ellipsoid's forward and adjoint, the CCD pairs'
    forward branch (fwd_ccd; their device code, the support and the adjoint: model_hooks.convex_mj_hooks)."""
    if part not in ("engine", "forward") or not has_ellipsoid(m):
        return ()
    bad = check(m)
    if bad:
        raise ValueError(f"ellipsoid pairs the forest engine does not have (MuJoCo geom types): {bad}")
    out = ()
    if has_plane(m):
        from nablaengine.engine.assembly.dual import DUAL_DEVICE
        plane_anchor = "#if HAS_BOX\n    else if (t2 == 3) {\n"
        dev_anchor = ("// box-box (MuJoCo Warp's box_box, margin 0): separating-axis test, then face-vertex or edge-edge "
                      "clipping\n")
        out += ((plane_anchor, FWD_PLANE + plane_anchor, 1), (dev_anchor, DUAL_DEVICE + DEVICE + dev_anchor, 1))
        if part == "engine":
            out += (("    if (t2 != 2) return -1;\n", ADJ_PLANE + "    if (t2 != 2) return -1;\n", 1),)
    if ccd_pairs(m):
        anchor = "  atomicOr(&s.unsupported, 1);  // other type combinations do not occur in the G1 model\n"
        out += ((anchor, fwd_ccd(fn) + anchor, 1),)
    return out
