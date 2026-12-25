"""MuJoCo Warp's general convex collision for box-box pairs (native CCD: GJK, EPA and multicontact by polygon
clipping), backed by the shared templated GJK/EPA/geometry core in ccd_geom.cuh, gjk.cuh and epa.cuh
(mujoco_warp/_src/collision_gjk.py
and collision_convex.py, Copyright 2025 The Newton Developers, Apache License 2.0)."""

from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)


def header(m):
    """#defines of the box-box CCD (the model's ccd_iterations and ccd_tolerance; MuJoCo Warp's EPA runs 16 iterations
    when every convex pair is box-box, else ccd_iterations: engine_common.cylccd's pairs)."""
    from nablaengine.contact.ccd import convex_ccd
    epa = int(m.opt.ccd_iterations) if convex_ccd.pairs(m) else 16
    return (f"#define GJK_ITERATIONS {int(m.opt.ccd_iterations)}\n#define EPA_ITERATIONS {epa}\n"
            f"#define CCD_TOLERANCE {float(m.opt.ccd_tolerance):.9g}f\n#define NPOLYMAX 4\n#define NMESHDEG 3\n")


TPL = (_cu.section("ccd_geom.cuh", "support") + _cu.load("gjk.cuh") + _cu.load("epa.cuh")
       + _cu.section("ccd_geom.cuh", "faces"))
BOXBOX = _cu.load("box_box_ccd.cuh")
DEVICE = TPL + BOXBOX
ADJ_DEVICE = _cu.load("box_box_ccd_adj.cuh")
