"""MuJoCo Warp's general convex collision for box-box pairs (native CCD: GJK, EPA and multicontact by polygon
clipping), translated to CUDA for one thread per pair (mujoco_warp/_src/collision_gjk.py and collision_convex.py,
Copyright 2025 The Newton Developers, Apache License 2.0; their order of operations, so that the contacts agree with
MuJoCo Warp's up to float rounding). Used by the G1 engine for models with box-box pairs (g1_engine.model_hooks)."""

from nablaengine import cuda_src as _cu


def header(m):
    """#defines of the box-box CCD (the model's ccd_iterations and ccd_tolerance; MuJoCo Warp's EPA runs 16 iterations
    when every convex pair is box-box, else ccd_iterations: engine_common.cylccd's pairs)."""
    from nablaengine.engine_common import cylccd
    epa = int(m.opt.ccd_iterations) if cylccd.pairs(m) else 16
    return (f"#define GJK_ITERATIONS {int(m.opt.ccd_iterations)}\n#define EPA_ITERATIONS {epa}\n"
            f"#define CCD_TOLERANCE {float(m.opt.ccd_tolerance):.9g}f\n#define NPOLYMAX 4\n#define NMESHDEG 3\n")


def core_body():
    """Return the shared GJK / polytope / EPA / epa_witness core of DEVICE (up to multicontact)."""
    return DEVICE[:DEVICE.index("// ------------------------------------------------------------------------------------- multicontact")]


DEVICE = _cu.load("ccd_core.cuh")
ADJ_DEVICE = _cu.load("ccd_adj.cuh")
