"""Kinematics outputs (qpos_n, xpos, xquat, cvel, subtree_com) and their VJP for the forest engine.

Derives directly from g1_engine.kinematics (identical CUDA kernels except COM_WORDS stride for fixtures)
plus MASS_GUARD for light-subtree COM fallback (mj_comPos)."""

from nablaengine.codegen.text import patch as _patch
from nablaengine.codegen.shared import shapes  # noqa: F401
from nablaengine.components.bodies import kinematics_common as _g1_kin

KIN_WPB = _g1_kin.KIN_WPB
OUTPUTS = _g1_kin.OUTPUTS


def check_model(m):
    return _g1_kin.check_model(m, max_nbody=64)


KIN_DEVICE = _patch.sub(
    _g1_kin.KIN_DEVICE,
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
