"""CUDA source of kinematics outputs (qpos_n, xpos, xquat, cvel, subtree_com) and their VJP,
plus MASS_GUARD for light-subtree COM fallback (mj_comPos)."""
import mujoco
import numpy as np

from nablaengine.codegen.text import cuh as _cuh, patch as _patch
from nablaengine.model.shared import shapes  # noqa: F401
_cu = _cuh.here(__file__)

KIN_WPB = 4
OUTPUTS = ("qpos_n", "xpos", "xquat", "cvel", "subtree_com")


def check_model(m, max_nbody=64):
    """Assert what the single-tree kinematics kernels assume of the model."""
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


KIN_DEVICE = _patch.sub(
    _cu.load("kinematics.cuh"),
    "  if (lane < 3) s.com[lane] = com[(size_t)w * 3 + lane];",
    "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];  // (fixtures: not in the kinematics outputs)",
    what="forest kinematics com stride",
)

MASS_GUARD = (
    ("  float S3[3] = {0.f, 0.f, 0.f}, Mb = 0.f;\n",
     "  float S3[3] = {0.f, 0.f, 0.f}, Mb = 0.f, XI3[3] = {0.f, 0.f, 0.f};  // (+ xipos: the light-subtree fallback)\n",
     1),
    ("    for (int k = 0; k < 3; k++) { S3[k] = (s.X[b][k] + c[k]) * Mb; s.C[b][k] = S3[k]; }\n",
     "    for (int k = 0; k < 3; k++) { XI3[k] = s.X[b][k] + c[k]; S3[k] = XI3[k] * Mb; s.C[b][k] = S3[k]; }\n", 1),
    ("    for (int k = 0; k < 3; k++) s.C[b][k] = S3[k] / Mb;\n",
     "    for (int k = 0; k < 3; k++) s.C[b][k] = Mb >= KIN_MINVAL ? S3[k] / Mb : XI3[k];  // (mj_comPos)\n", 1),
    ("  float fb[3] = {0.f, 0.f, 0.f}, tb[3] = {0.f, 0.f, 0.f}, gr[3] = {0.f, 0.f, 0.f}, gS[3] = {0.f, 0.f, 0.f};\n",
     "  float fb[3] = {0.f, 0.f, 0.f}, tb[3] = {0.f, 0.f, 0.f}, gr[3] = {0.f, 0.f, 0.f}, gS[3] = {0.f, 0.f, 0.f};\n"
     "  float dX[3] = {0.f, 0.f, 0.f};  // a light subtree: its COM's cotangent on xipos\n", 1),
    ("      gS[k] = (b == 1 ? gS[k] + gsc[(size_t)w * NB * 3 + k] + gc1[k] : gS[k]) / s.Mt[b];\n",
     "      {\n"
     "        const float cb = b == 1 ? gS[k] + gsc[(size_t)w * NB * 3 + k] + gc1[k] : gS[k];\n"
     "        const bool heavy = s.Mt[b] >= KIN_MINVAL;\n"
     "        gS[k] = heavy ? cb / s.Mt[b] : 0.f;\n"
     "        dX[k] = heavy ? 0.f : cb;\n"
     "      }\n", 1),
    ("    for (int k = 0; k < 3; k++) { g[k] = m * gS[k]; fb[k] += g[k]; }\n",
     "    for (int k = 0; k < 3; k++) { g[k] = s.Mt[b] >= KIN_MINVAL ? m * gS[k] : m * gS[k] + dX[k]; fb[k] += g[k]; }\n",
     1),
)
MASS_GUARD_DEFINE = "#define KIN_MINVAL 1e-15f  // mjMINVAL (kinematics.MASS_GUARD)\n"


def mass_guard(src):
    """src (the kinematics text after world_params' mass edits) with MASS_GUARD."""
    for a, b, n in MASS_GUARD:
        src = _patch.sub(src, a, b, n, what="forest kinematics mass guard")
    i = src.find("struct KinF {")
    if i < 0:
        raise RuntimeError("forest kinematics: struct KinF not found (mass guard)")
    return src[:i] + MASS_GUARD_DEFINE + src[i:]
