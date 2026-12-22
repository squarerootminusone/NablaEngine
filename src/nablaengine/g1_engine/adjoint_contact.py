# The collision-primitive VJPs here differentiate the primitives step.py translated from MuJoCo Warp
# (mujoco_warp/_src/collision_primitive_core.py, math.make_frame; Copyright 2025 The Newton Developers, Apache License
# 2.0), and follow the conventions of MuJoCo Warp's adjoint (google-deepmind/mujoco_warp pull request 1535:
# collision_adjoint.py, adjoint_util.py, constraint_adjoint.py) so that they can be checked against it; the derivations
# are this engine's.
"""CUDA device functions of the contact side of the analytic adjoint: impedance derivatives, the joint-limit row VJP,
the contact row VJP Psi_c, the per-dof pose cotangents of a contact Jacobian column, and the collision-primitive VJPs
of the mjlab model (plane-sphere, plane-capsule, sphere-sphere, sphere-capsule, capsule-capsule) with make_frame, the
normal option DK_ADJ_NORMAL and the near-parallel capsule option DK_ADJ_PARALLEL."""

import mujoco

from nablaengine.g1_engine import step


def check_model(m):
    """The contact adjoint is for the mjlab model only: collision geoms are planes, spheres and capsules
    (no boxes), and no dof has a frictionloss row."""
    types = {int(m.geom_type[g]) for g in step.collision_geoms(m)}
    from nablaengine.g1_engine import model_hooks
    has_box, box_ok, _ = model_hooks.box_pairs(m)
    assert not has_box or box_ok, "the adjoint has box contacts with planes, spheres, capsules and boxes (model_hooks)"
    from nablaengine.g1_engine import cylinder
    has_cyl, cyl_ok = cylinder.pairs(m)
    assert not has_cyl or cyl_ok, "cylinder contacts with planes, spheres, capsules, cylinders and boxes only"
    from nablaengine.g1_engine import mesh
    has_mesh, mesh_ok = mesh.pairs(m)
    assert not has_mesh or mesh_ok, "mesh contacts with planes, spheres, capsules, cylinders, boxes and meshes only"
    assert {step.GEOM_TYPE[t] for t in types} <= {0, 1, 2, 3, 5, 6}, ("collision geoms other than plane / sphere / "
                                                                      "capsule / box / cylinder / mesh")
    planes = [g for g in step.collision_geoms(m) if int(m.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE)]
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
static_assert(!HAS_BOX && NFLOSS == 0, "the contact adjoint is for the mjlab model: no boxes, no frictionloss rows");
// adj_contact_geom's branch bits (its return value; -1: a type combination without a VJP)
#define ADJ_BR_FREE1 1      // capsule-capsule: segment parameter x1 free (inside, not clamped)
#define ADJ_BR_FREE2 2      // capsule-capsule x2 / sphere-capsule t free
#define ADJ_BR_PARALLEL 4   // capsule-capsule parallel branch (|det| < 1e-15), the tape's slot = the candidate
#define ADJ_BR_FALLBACK 8   // plane-capsule: the projected axis is shorter than 0.5, the frame uses make_frame's basis
#define ADJ_BR_FRAME_Z 16   // the frame's basis vector is e_z (|n_y| >= 0.5), else e_y
"""


from nablaengine.engine_common.adjoint_contact import DEVICE, TERRAIN_DEVICE  # noqa: F401

def source(m):
    """header(m) + DEVICE: the contact adjoint's device code for model m, to place after step.STEP_DEVICE."""
    return header(m) + DEVICE
