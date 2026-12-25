# The collision-primitive VJPs here differentiate the primitives step.py translated from MuJoCo Warp
# (mujoco_warp/_src/collision_primitive_core.py, math.make_frame; Copyright 2025 The Newton Developers, Apache License
# 2.0), and follow the conventions of MuJoCo Warp's adjoint (google-deepmind/mujoco_warp pull request 1535:
# collision_adjoint.py, adjoint_util.py, constraint_adjoint.py) so that they can be checked against it; the derivations
# are this engine's.
"""CUDA device functions of the forest engine's contact adjoint, derived from g1_engine.adjoint_contact.DEVICE
with forest-specific condim-4 support and MuJoCo C's 1e-6 plane-capsule fallback threshold."""

import mujoco

from nablaengine.codegen.text import cuh as _cuh
from nablaengine.model import topology
_cu = _cuh.here(__file__)


def check_model(m):
    """Collision geoms are supported types and planes sit on the world body."""
    types = {int(m.geom_type[g]) for g in topology.collision_geoms(m)}
    assert {topology.GEOM_TYPE[t] for t in types} <= {0, 1, 2, 3, 4, 5, 7}, \
        "collision geoms other than plane / sphere / capsule / box / mesh / cylinder / ellipsoid"
    planes = [g for g in topology.collision_geoms(m) if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)]
    assert all(int(m.geom_bodyid[g]) == 0 for g in planes), "a plane not on the world body (it gets no cotangent)"


def header(m):
    """#defines and checks of the contact adjoint for model m (asserts check_model); after step.step_header(m)."""
    check_model(m)
    return r"""
#ifndef DK_ADJ_NORMAL  // default 3: frozen below eps (finite gradients, no 1 / nu singularity)
#define DK_ADJ_NORMAL 3  // normal derivative of the sphere core: 0 exact (MuJoCo Warp), 1 frozen frame,
#endif                   // 2 regularized kappa = 1 / max(nu, eps), 3 frozen below eps (kappa = nu < eps ? 0 : 1 / nu)
#ifndef DK_ADJ_NORMAL_EPS
#define DK_ADJ_NORMAL_EPS 1e-3f  // m, the eps of DK_ADJ_NORMAL 2 and 3 (strict <)
#endif
#ifndef DK_ADJ_PARALLEL  // near-parallel capsule-capsule with both segment parameters free: 1 holds the
#define DK_ADJ_PARALLEL (DK_ADJ_NORMAL != 0)  // parameters constant where sin^2(theta) < DK_ADJ_PARALLEL_EPS (finite);
#endif                                        // 0 exact (MuJoCo Warp). Default: on with a normal option, so the exact
                                              // gradient mode (DK_ADJ_NORMAL 0) stays exact
#ifndef DK_ADJ_PARALLEL_EPS
#define DK_ADJ_PARALLEL_EPS 1.2e-3f  // sin^2(theta) = |a1 x a2|^2 / (|a1|^2 |a2|^2) of DK_ADJ_PARALLEL 1 (strict <):
#endif                               // ~sin^2(2 degrees) (theta < 1.99 degrees)
static_assert(NFLOSS == 0, "(the forest engine: the contact adjoint is not used, DK_ADJ_CONTACTS 0)");
// adj_contact_geom's branch bits (its return value; -1: a type combination without a VJP)
#define ADJ_BR_FREE1 1      // capsule-capsule: segment parameter x1 free (inside, not clamped)
#define ADJ_BR_FREE2 2      // capsule-capsule x2 / sphere-capsule t free
#define ADJ_BR_PARALLEL 4   // capsule-capsule parallel branch (|det| < 1e-15), the tape's slot = the candidate
#define ADJ_BR_FALLBACK 8   // plane-capsule: the projected axis is shorter than 1e-6, the frame uses make_frame's basis
#define ADJ_BR_FRAME_Z 16   // the frame's basis vector is e_z (|n_y| >= 0.5), else e_y
"""


DEVICE = _cu.render("adjoint_contact.cuh", "dev", FOREST=True)
TERRAIN_DEVICE = _cu.section("adjoint_contact.cuh", "terrain")


def source(m):
    """header(m) + DEVICE: the contact adjoint's device code for model m, to place after step.STEP_DEVICE."""
    return header(m) + DEVICE
