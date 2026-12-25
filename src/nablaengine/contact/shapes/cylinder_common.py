"""Cylinder contacts of the G1 engine (model_hooks): plane-cylinder and sphere-cylinder, MuJoCo Warp's primitives
(mujoco_warp/_src/collision_primitive_core.py plane_cylinder, sphere_cylinder; Copyright 2025 The Newton Developers,
Apache License 2.0) in their order of operations, so that the contacts agree with MuJoCo Warp's up to float rounding."""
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


def pairs(m):
    """(model m has a pair with a cylinder, every such pair is one the engine has: with a plane or a sphere (this
    module), a capsule, a cylinder or a box (g1_engine.cylccd))."""
    G = mujoco.mjtGeom
    cyl = int(G.mjGEOM_CYLINDER)
    ok = {tuple(sorted((int(t), cyl))) for t in (G.mjGEOM_PLANE, G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER,
                                                  G.mjGEOM_BOX, G.mjGEOM_MESH)}
    with_cyl = [tuple(sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]]))))
                for p in range(m.npair)]
    with_cyl = [t for t in with_cyl if cyl in t]
    return bool(with_cyl), all(t in ok for t in with_cyl)


def hooks():
    """The (anchor, replacement, count) edits of the engine text for cylinder pairs."""
    from nablaengine.engine.assembly.dual import DUAL_DEVICE
    plane_anchor = "#if HAS_BOX\n    else if (t2 == 3) {\n"
    sphere_anchor = "  atomicOr(&s.unsupported, 1);  // other type combinations do not occur in the G1 model\n"
    dev_anchor = "// box-box (MuJoCo Warp's box_box, margin 0): separating-axis test, then face-vertex or edge-edge clipping\n"
    return ((plane_anchor, FWD_PLANE + plane_anchor, 1),
            (sphere_anchor, FWD_SPHERE + sphere_anchor, 1),
            (dev_anchor, DUAL_DEVICE + DEVICE + dev_anchor, 1),
            ("    if (t2 != 2) return -1;\n", ADJ_PLANE + "    if (t2 != 2) return -1;\n", 1),
            ("  if (t1 != 2 || t2 != 2) return -1;\n", ADJ_SPHERE + "  if (t1 != 2 || t2 != 2) return -1;\n", 1))
