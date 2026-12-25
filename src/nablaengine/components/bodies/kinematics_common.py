"""CUDA source of the G1 engine's kinematics outputs and their VJP: body poses, COM velocities and subtree COMs of a
state (qpos, qvel) with the per-world torso COM offset com, as MuJoCo MJX's mjx.kinematics + smooth.com_pos +
smooth.com_vel (mujoco 3.17.0, mujoco/mjx/_src/smooth.py) compute them (qpos, xpos, xquat, cvel, subtree_com), and the
VJP of that map. nablaengine.jax_ffi runs it after the step's last
substep (step(..., kinematics=True): the output state's) and on its own (jax_ffi.kinematics)."""

import mujoco
import numpy as np
from nablaengine.codegen.shared import shapes  # noqa: F401 (also this module's API)

KIN_WPB = 4
OUTPUTS = ("qpos_n", "xpos", "xquat", "cvel", "subtree_com")


def check_model(m, max_nbody=63):
    """Assert what the kernels assume of the model (beyond source.constants: free root body 1, hinges at the body
    origins): MJX's world body at the origin, massless, with body 1 its only child; one hinge per body after the root,
    with qpos0 = 0 (MJX's angle is qpos - qpos0, the engine's qpos); no mocap bodies; every subtree mass >= mjMINVAL
    (MJX's fallback to xipos unused); one kinematic tree (body_rootid 1 for b >= 1). The capability checker's
    kinematics scope (nablaengine.model.capability: H1, H6, H7, H8, H25, H31) runs first and raises its UnsupportedModel
    (an AssertionError) with the codes; the asserts below are the same conditions. A jointless (welded) body has
    body_jntadr -1 (which would index the last joint): body_jntnum is checked first."""
    from nablaengine.model import capability
    capability.require(m, None, None, "kinematics", "kinematics outputs")
    assert m.nbody <= max_nbody and m.nmocap == 0
    assert not np.any(m.body_pos[0]) and np.array_equal(m.body_quat[0], [1.0, 0.0, 0.0, 0.0]) and m.body_mass[0] == 0
    assert [b for b in range(1, m.nbody) if m.body_parentid[b] == 0] == [1]
    assert all(int(m.body_rootid[b]) == 1 for b in range(1, m.nbody)) and int(m.body_rootid[0]) == 0
    for b in range(2, m.nbody):
        assert m.body_jntnum[b] == 1 and m.body_jntadr[b] >= 0, f"body {b}: one joint (a jointless body has none)"
        j = m.body_jntadr[b]
        assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.qpos0[m.jnt_qposadr[j]] == 0.0
    sub = np.array(m.body_mass, np.float64)
    for b in range(m.nbody - 1, 0, -1):
        sub[m.body_parentid[b]] += sub[b]
    assert sub.min() >= mujoco.mjMINVAL, "a subtree mass below mjMINVAL (MJX would use xipos)"


from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

KIN_DEVICE = _cu.load("kinematics.cuh")
