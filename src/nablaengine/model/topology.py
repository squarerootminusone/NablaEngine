"""Pure MuJoCo MjModel topology/option queries and layout constants shared across engine, contact, and components.

Kept free of CUDA codegen and engine imports so contact/ and components/ can inspect MjModel without depending back
on engine/.
"""
import warnings
import weakref

import mujoco
import numpy as np

from nablaengine import config

TAPE_ALIGN = 32
GROUP_PAIRS = 2048
MESH_CODE = 4

GEOM_TYPE = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): 0,
    int(mujoco.mjtGeom.mjGEOM_SPHERE): 1,
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): 2,
    int(mujoco.mjtGeom.mjGEOM_BOX): 3,
    int(mujoco.mjtGeom.mjGEOM_MESH): MESH_CODE,
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): 5,
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): 7,
}


def collision_geoms(m):
    """The geoms that appear in a contact pair, in model order (index into the geom table)."""
    return sorted(set(int(g) for g in m.pair_geom1) | set(int(g) for g in m.pair_geom2))


def maxcon_override(default):
    """Return $DK_MAXCON override (with RuntimeWarning) or default."""
    if config.env.get("DK_MAXCON"):
        warnings.warn(
            f"DK_MAXCON={config.env['DK_MAXCON']} overrides the contact capacity (default {default}) of the "
            "engine builds and the FFI library (an experiment switch)",
            RuntimeWarning,
            stacklevel=3,
        )
        return int(config.env["DK_MAXCON"])
    return default


def maxcon(m):
    """Contact capacity per world: 32 up to 64 pairs, 64 up to 4096 pairs, 255 beyond. $DK_MAXCON overrides it."""
    return maxcon_override(32 if m.npair <= 64 else 64 if m.npair <= 4096 else 255)


def pair_order(m, g1, g2):
    """The pair's geoms (g1, g2) in MuJoCo's collision-table order (by MuJoCo geom type)."""
    return (g2, g1) if int(m.geom_type[g1]) > int(m.geom_type[g2]) else (g1, g2)


def _has_pair(m, a, b):
    want = sorted((int(getattr(mujoco.mjtGeom, "mjGEOM_" + a)), int(getattr(mujoco.mjtGeom, "mjGEOM_" + b))))
    return any(
        sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]]))) == want
        for p in range(m.npair)
    )


def has_sphere_box(m):
    """A sphere-box contact pair."""
    return _has_pair(m, "SPHERE", "BOX")


def has_capsule_box(m):
    """A capsule-box contact pair."""
    return _has_pair(m, "CAPSULE", "BOX")


def is_g1_class(m):
    """Body 1 has a free joint and every other body descends from it."""
    if m.nbody < 2 or m.body_jntnum[1] != 1 or m.jnt_type[m.body_jntadr[1]] != mujoco.mjtJoint.mjJNT_FREE:
        return False
    return all(int(m.body_rootid[b]) == 1 for b in range(1, m.nbody))


_NO_COM_BODY = weakref.WeakSet()  # (weak: a new model at a freed one's address is not in it)


def no_com_body(m):
    """Build model m without the COM-offset body a G1-class model gets by default (torso_link); init(com_body=) still
    sets one. Call it before init()."""
    _NO_COM_BODY.add(m)


def has_default_com_body(m):
    """Whether model m gets the default COM-offset body: G1-class models without no_com_body(m)."""
    return is_g1_class(m) and m not in _NO_COM_BODY


def box_pairs(m):
    """(there is a pair with a box, every such pair is plane-box or box-box, there is a box-box pair)."""
    box, plane = int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_PLANE)
    pairs = [(int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]])) for p in range(m.npair)]
    with_box = [t for t in pairs if box in t]
    return bool(with_box), all(plane in t or t == (box, box) for t in with_box), (box, box) in with_box


def box_prim(m):
    """A box-box pair collided by the separating-axis primitive (NATIVECCD disabled)."""
    return box_pairs(m)[2] and bool(m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD)


def sbb_boxbox(m):
    """Single-tree G1-class models use exact box-box CCD VJP instead of 12-direction dual replay."""
    return is_g1_class(m)


def has_spring(m):
    """A hinge / slide joint with stiffness."""
    return bool((m.jnt_stiffness > 0).any())


def integrator(m):
    """The engine's integrator for model m: 'implicitfast', 'euler', or 'explicit'."""
    I = mujoco.mjtIntegrator
    if m.opt.integrator == I.mjINT_IMPLICITFAST:
        return "implicitfast"
    assert m.opt.integrator == I.mjINT_EULER, (
        f"integrator {I(int(m.opt.integrator)).name}: the forest engine has implicitfast and Euler"
    )
    damp = not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP) and bool((m.dof_damping > 0).any())
    return "euler" if damp else "explicit"


def soft_joint_constants(m):
    """(c_k3, c_eta) per dof from the hinge / slide joints' user words 0 and 1 (0 elsewhere)."""
    k3, eta = np.zeros(m.nv), np.zeros(m.nv)
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (2, 3):  # slide, hinge
            k3[m.jnt_dofadr[j]], eta[m.jnt_dofadr[j]] = m.jnt_user[j, 0], m.jnt_user[j, 1]
    return k3, eta


def disabled(m, bit):
    """Whether MuJoCo disable-flag bit `bit` is set on model m."""
    return bool(int(m.opt.disableflags) & int(bit))


def chain_dofs(m, b):
    """DOF indices along body b's kinematic chain to the world body."""
    out = []
    while b > 0:
        out += range(int(m.body_dofadr[b]), int(m.body_dofadr[b]) + int(m.body_dofnum[b]))
        b = int(m.body_parentid[b])
    return out


def pair_geom_types(m):
    """Sorted MuJoCo geom-type pairs for every contact pair in model m."""
    return [tuple(sorted((int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]]))))
            for p in range(m.npair)]


def has_floss(m):
    """Whether any DOF has nonzero dry joint friction (dof_frictionloss)."""
    return bool((m.dof_frictionloss > 0).any())


def has_mesh(m):
    """Whether any contact pair involves a mesh geom."""
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    return any(int(m.geom_type[g]) == mesh for p in range(m.npair) for g in (m.pair_geom1[p], m.pair_geom2[p]))


def soft_joint(m):
    """DK_SOFT_JOINT=1 and a hinge / slide joint with user words (k3, eta) not both 0."""
    if (config.env.get("DK_SOFT_JOINT") or "").strip() != "1":
        return False
    if m.nuser_jnt < 2:
        raise ValueError('DK_SOFT_JOINT=1: the model has no joint user words (<size nuser_jnt="2"/>, user="k3 eta")')
    k3, eta = soft_joint_constants(m)
    if not ((k3 != 0).any() or (eta != 0).any()):
        return False
    if (k3 < 0).any() or (eta < 0).any():
        raise ValueError("DK_SOFT_JOINT: k3 and eta must be >= 0")
    if (eta > 0).any() and not (m.dof_frictionloss[eta > 0] > 0).all():
        raise ValueError("DK_SOFT_JOINT: a joint with eta > 0 needs frictionloss > 0 (its row)")
    if not has_spring(m):
        raise ValueError("DK_SOFT_JOINT: needs joint stiffness (the spring hook)")
    if int(m.opt.noslip_iterations) > 0:
        raise ValueError("DK_SOFT_JOINT: not with noslip (its frictionloss bound is the constant one)")
    if integrator(m) != "implicitfast":
        raise ValueError("DK_SOFT_JOINT: implicitfast only (the soft spring's implicit damping is in its Q)")
    return True
