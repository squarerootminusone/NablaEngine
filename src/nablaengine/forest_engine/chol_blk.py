"""Opt-in: the register-blocked dense factor of forest_engine.nv128 (dense_blk) for forest-engine models with
44 <= nv <= 64 ($DK_FOREST_CHOL_BLK=1; default 0: off)."""
from nablaengine import _patch
from nablaengine import config

VAR = "DK_FOREST_CHOL_BLK"
W = 8
NV_MIN, NV_MAX = 44, 64


def on():
    """$DK_FOREST_CHOL_BLK: 0 (default) or 1."""
    v = (config.env.get(VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: must be 0 or 1")
    return v == "1"


def enabled(m):
    from nablaengine.forest_engine import tree_chol
    return on() and NV_MIN <= m.nv <= NV_MAX and tree_chol.stages(m) is None


def functions(nv, W):
    """chol_solve_blk(A, L, b, lane) (nv128.dense_blk's text, renamed) and chol_resolve_blk(L, b, lane) (its solves)."""
    from nablaengine.forest_engine import nv128
    txt = nv128.dense_blk(nv, W)
    assert txt.count(nv128.DENSE_FN) == 1
    txt = txt.replace("// (nv128 stage 6) chol_solve_dense, register-blocked: see forest_engine.nv128.dense_blk",
                      f"// (DK_FOREST_CHOL_BLK) chol_solve_blk: nv128.dense_blk for NV = {nv}, blocks of {W} dofs "
                      "(forest_engine.chol_blk)")
    txt = txt.replace(nv128.DENSE_FN, nv128.DENSE_FN.replace("chol_solve_dense(", "chol_solve_blk("))
    head, body = txt.split("  float y[", 1)
    tail = "#undef BFMS\n#undef BMUL\n"
    assert head.count("__device__") == 1 and body.endswith(tail)
    hdr = head[:head.index("__device__")]
    res = (hdr.replace("chol_solve_blk: nv128.dense_blk", "chol_resolve_blk: the solves of nv128.dense_blk")
           + "// inlined: k_post calls it from its SimN and its Hand::big path; as a call (as chol_resolve was in an\n"
           + "// earlier revision) ptxas 12.9 left registers live at one site holding values recomputed for the other (sm_120)\n"
           + "__device__ __forceinline__ void chol_resolve_blk(const float* L, float* b, int lane) {\n"
           + "  __syncwarp();\n  float y[" + body)
    return txt + res


def apply(src, m):
    """adjoint.cuda_source's text with chol_solve_blk for M and the Newton Hessian (FEAT_CHOL_BLK: its uses are in
    forest_engine.source and step) where enabled(m); else src."""
    if not enabled(m):
        return src
    return _patch.slot(_patch.feature(src, "CHOL_BLK"), "chol_blk", functions(m.nv, W))
