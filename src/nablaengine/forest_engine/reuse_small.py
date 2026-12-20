"""Opt-in: Newton factor re-use for chol_solve_small (forest engine, NV <= 32) with a bitwise re-solve
($DK_FOREST_REUSE_SMALL=1; default 0: off). Experimental. Its code is in forest_engine.source and step under
#if FEAT_REUSE_SMALL / NEWTON_REUSE_SMALL."""
import warnings
from nablaengine import _patch
from nablaengine import config

VAR = "DK_FOREST_REUSE_SMALL"


def on():
    v = (config.env.get(VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: 0 or 1")
    return v == "1"


FN = "__device__ __noinline__ void chol_solve_small(const float* A, float* L, float* b, int lane, float* cb) {\n"
FN_END = "  if (own) b[r] = y;\n  __syncwarp();\n}\n"


def copy_of(src):
    """chol_solve_small's text in src as chol_solve_small_r (returning lane k's inv_k): forest_engine.source holds this
    copy under FEAT_REUSE_SMALL, and the re-solve is bitwise only while the two stay the same."""
    i = src.index(FN)
    body = src[i:src.index(FN_END, i) + len(FN_END)]
    return (body.replace(FN, FN.replace("void chol_solve_small(", "float chol_solve_small_r("))
            .replace(FN_END, "  if (own) b[r] = y;\n  __syncwarp();\n  return myinv;\n}\n"))


def apply(src, m):
    """adjoint.cuda_source's text with the bitwise re-use (FEAT_REUSE_SMALL) where on() and m.nv <= 32; else src."""
    if not on():
        return src
    from nablaengine.forest_engine import tree_chol
    st = tree_chol.stages(m)
    if m.nv > 32 or (st and st["newton"]):
        warnings.warn(f"${VAR}=1: no effect on this model (" + ("more than 32 dofs" if m.nv > 32 else
                      "DK_FOREST_TREE_CHOL's Newton factor") + ")", RuntimeWarning, stacklevel=2)
        return src
    if src.count(copy_of(src)) != 1:
        raise _patch.PatchError("reuse_small: chol_solve_small_r in forest_engine.source is no longer chol_solve_small's "
                                "text (edit both)")
    return _patch.feature(src, "REUSE_SMALL")
