"""Cholesky and packed-triangular linear-algebra CUDA primitives."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)


def tri(i, j):
    """TRI(i, j): the packed lower triangle's index, j <= i."""
    return i * (i + 1) // 2 + j


CHOL_WARP_REG_COMPACT = _cu.section("linalg_chol.cuh", "warp_reg_compact")
CHOL_SOLVE_WARP = _cu.section("linalg_chol.cuh", "solve_warp")


def chol_bcast_device():
    """Broadcast Cholesky factor+solve (32 < NV <= 35) and blocked resolve (chol_back32, chol_solve_bcast,
    chol_resolve), including the CHOL_BCAST_WIDE guards for 36 <= NV <= 48."""
    head = (
        "// Broadcast variant (same contract, plus cb: 72 floats of 16-byte aligned shared scratch), for 32 < NV <= 35.\n"
        "// CHOL_BCAST_WIDE: chol_solve_bcast_wide (below) for 36 <= NV <= 48; with it chol_back32 / chol_resolve (NEWTON_REUSE_WIDE)\n"
        "#ifndef CHOL_BCAST_WIDE\n"
        "#if FEAT_CHOL_BLK && NV <= 48\n"
        "#define CHOL_BCAST_WIDE 0  // (DK_FOREST_CHOL_BLK)\n"
        "#else\n"
        "#define CHOL_BCAST_WIDE (NV >= 36 && NV <= 48)\n"
        "#endif\n"
        "#endif\n"
        "#if NV > 32 && NV <= 35 || CHOL_BCAST_WIDE\n"
    )
    resolve_sig = (
        "#if CHOL_BCAST_WIDE\n"
        "__device__ __forceinline__ void chol_resolve(const float* L, float* b, int lane, float* cb) {\n"
        "#else\n"
        "__device__ __noinline__ void chol_resolve(const float* L, float* b, int lane, float* cb) {\n"
        "#endif\n"
    )
    return (
        _cu.load("linalg_bcast.cuh")
        .replace("@@HEAD@@", head, 1)
        .replace("@@BCAST_OPEN@@", "#if NV <= 35\n", 1)
        .replace("@@BCAST_CLOSE@@", "#endif  // NV <= 35\n", 1)
        .replace("@@RESOLVE_SIG@@", resolve_sig, 1)
    )


def adj_tri_device():
    """Adjoint packed-triangular solver (LANE_BOUND, rcp_step, div_fast, tri_solve_packed, tri_mul_llt)."""
    wide_guard = (
        "#ifndef DK_ADJ_TRI_BLOCKED_WIDE\n"
        "#define DK_ADJ_TRI_BLOCKED_WIDE (NV >= 36 && NV <= 48)\n"
        "#endif\n"
        "#if DK_ADJ_TRI_BLOCKED || DK_ADJ_TRI_BLOCKED_WIDE\n"
        "#if DK_ADJ_TRI_BLOCKED_WIDE && NV >= 36\n"
        'static_assert(NV <= 48, "rows 0..31 on the lanes, a tail of 4..16 rows on every lane");\n'
        "#else\n"
        'static_assert(NV > 32 && NV <= 35, "rows 0..31 on the lanes, a tail of 1..3 rows on every lane");\n'
        "#endif\n"
    )
    return _cu.load("linalg_adj_tri.cuh").replace("@@WIDE_GUARD@@", wide_guard, 1)
