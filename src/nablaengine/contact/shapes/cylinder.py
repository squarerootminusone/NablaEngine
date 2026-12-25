"""Cylinder contacts: plane-cylinder and sphere-cylinder primitives (MuJoCo Warp's order of operations) plus CCD
dispatch for capsule/cylinder/box-cylinder pairs."""
import mujoco
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

GEOM = 5

DEVICE = _cu.section("cyl_prim.cuh", "dev")
FWD_PLANE = """    else if (t2 == 5) {  // plane-cylinder (g1_engine.cylinder)
      float axis[3], xax[3], fr[9], d4[4], p4[12];
      zaxis_rn(q2, axis);
      cyl_xaxis(q2, xax);
      cyl_plane(p1, n, p2, axis, xax, sz2[0], sz2[1], d4, p4);
      make_frame(n, fr);
      for (int i = 0; i < 4; i++)
        if (d4[i] < 0.f) add_contact(s, pair, i, d4[i], p4 + 3 * i, fr);
    }
"""
FWD_SPHERE = """  if (t1 == 1 && t2 == 5) {  // sphere-cylinder (g1_engine.cylinder)
    float axis[3], dist, pos[3], n[3];
    zaxis_rn(q2, axis);
    float nu = cyl_sphere(p1, sz1[0], p2, axis, sz2[0], sz2[1], &dist, pos, n);
    if (dist < 0.f) add_sphere_contact(s, pair, 0, nu, dist, pos, n);
    return;
  }
"""
ADJ_PLANE = _cu.section("cyl_prim.cuh", "adj_plane")
ADJ_SPHERE = _cu.section("cyl_prim.cuh", "adj_sphere")

CCD_COND = "((t1 == 2 && t2 == 5) || (t1 == 5 && (t2 == 5 || t2 == 3)))"


def _prim_hooks():
    """The (anchor, replacement, count) edits of the engine text for primitive cylinder pairs."""
    from nablaengine.contact.ccd.dual import DUAL_DEVICE
    plane_anchor = "#if HAS_BOX\n    else if (t2 == 3) {\n"
    sphere_anchor = "  atomicOr(&s.unsupported, 1);  // other type combinations do not occur in the G1 model\n"
    dev_anchor = "// box-box (MuJoCo Warp's box_box, margin 0): separating-axis test, then face-vertex or edge-edge clipping\n"
    return ((plane_anchor, FWD_PLANE + plane_anchor, 1),
            (sphere_anchor, FWD_SPHERE + sphere_anchor, 1),
            (dev_anchor, DUAL_DEVICE + DEVICE + dev_anchor, 1),
            ("    if (t2 != 2) return -1;\n", ADJ_PLANE + "    if (t2 != 2) return -1;\n", 1),
            ("  if (t1 != 2 || t2 != 2) return -1;\n", ADJ_SPHERE + "  if (t1 != 2 || t2 != 2) return -1;\n", 1))


from nablaengine.model.topology import pair_geom_types as _types


def has_cylinder(m):
    """A cylinder in a contact pair."""
    cyl = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    return any(cyl in t for t in _types(m))


def ccd_pairs(m):
    """A capsule-cylinder, cylinder-cylinder or cylinder-box pair (MuJoCo's convex collision, CCD_COND)."""
    G = mujoco.mjtGeom
    cyl = int(G.mjGEOM_CYLINDER)
    want = {tuple(sorted((cyl, int(t)))) for t in (G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER, G.mjGEOM_BOX)}
    return any(t in want for t in _types(m))


def ccd_with_cylinder(m):
    """A convex (CCD) pair with a cylinder, a mesh included: the multicontact's polygon buffers hold its 16-gon caps."""
    G = mujoco.mjtGeom
    return ccd_pairs(m) or tuple(sorted((int(G.mjGEOM_CYLINDER), int(G.mjGEOM_MESH)))) in _types(m)


def check(m):
    """The cylinder pairs of model m the engine has none of (empty: all are supported): a cylinder against a geom type
    other than a plane, sphere, capsule, ellipsoid (forest_engine.ellipsoid), cylinder, box or mesh."""
    G = mujoco.mjtGeom
    cyl = int(G.mjGEOM_CYLINDER)
    ok = {tuple(sorted((int(t), cyl))) for t in (G.mjGEOM_PLANE, G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_ELLIPSOID,
                                                  G.mjGEOM_CYLINDER, G.mjGEOM_BOX, G.mjGEOM_MESH)}
    return sorted({t for t in _types(m) if cyl in t and t not in ok})


def fwd_ccd(fn="cyc_pair_r"):
    """The forward's branch for CCD_COND (collide_pair): past the OBB test (forest_engine.convex), the contacts of
    cylccd's forward (fn: its RF wrapper)."""
    return ("  if " + CCD_COND + " {  // capsule-, cylinder-, box-cylinder (forest_engine.cylinder: g1_engine.cylccd's "
            "MuJoCo Warp 3.17\n    // CCD), past the OBB test\n"
            "    if (obb_separated(g1, p1, q1, g2, p2, q2)) return;\n"
            "    CSink o;\n"
            f"    {fn}(t1, g1, p1, q1, sz1, t2, g2, p2, q2, sz2, o);\n"
            "    sink_flush(s, pair, o);\n"
            "    return;\n  }\n")


def hooks(m, part, fn="cyc_pair_r"):
    """The (anchor, replacement, count) edits of the forest text of model m (part "engine" or "forward") for its
    cylinder pairs (none without a cylinder in a pair): the primitives' forward and adjoint (g1_engine.cylinder), the
    CCD pairs' forward branch (fwd_ccd; its device code and adjoint: model_hooks.convex_mj_hooks)."""
    if part not in ("engine", "forward") or not has_cylinder(m):
        return ()
    bad = check(m)
    if bad:
        raise ValueError(f"cylinder pairs the forest engine does not have (MuJoCo geom types): {bad}")
    prim = _prim_hooks()
    out = prim[:3] + (prim[3:] if part == "engine" else ())
    if ccd_pairs(m):
        anchor = "  atomicOr(&s.unsupported, 1);  // other type combinations do not occur in the G1 model\n"
        out += ((anchor, fwd_ccd(fn) + anchor, 1),)
    return out
