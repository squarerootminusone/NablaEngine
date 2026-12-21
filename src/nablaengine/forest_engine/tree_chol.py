"""Opt-in: the tree engine's tree-sparse Cholesky (g1_engine.source.tree_chol_device: chol_tree_factor,
chol_tree_solve, A = R' R on M's tree pattern, no fill) in the forest engine ($DK_FOREST_TREE_CHOL; default 0: the
text unchanged). Experimental."""
import warnings
from nablaengine import _patch
from nablaengine import config

VAR = "DK_FOREST_TREE_CHOL"


def mode():
    """$DK_FOREST_TREE_CHOL: 0 (default), mass or 1."""
    v = (config.env.get(VAR) or "0").strip()
    if v not in ("0", "mass", "1"):
        raise ValueError(f"${VAR}={v!r}: 0, mass or 1")
    return v


def hessian_ok(m):
    """Whether the Newton Hessian M + J' D J keeps M's tree pattern: every contact pair is with a world geom or between
    two bodies on one root-to-leaf chain (g1_engine.step.tree_hessian), and no equality or tendon rows. False for a
    model without pairs (nothing to gain)."""
    from nablaengine.g1_engine import step as gstep
    return m.neq == 0 and m.ntendon == 0 and gstep.tree_hessian(m)


def _reason(m):
    from nablaengine.forest_engine import nv128
    if m.nv > 64:
        return "more than 64 dofs (nv128's tree factor applies)"
    if sum(1 for p in m.dof_parentid if int(p) < 0) != 1:
        return "the dofs are not one kinematic tree"
    if not nv128.tree_ok(m):
        return "M leaves the tree pattern (noslip or a tendon across chains)"
    return None


def stages(m):
    """None (off or not applicable), or {"mass": True, "newton": bool} (jax_ffi info "tree_chol")."""
    md = mode()
    if md == "0" or _reason(m) is not None:
        return None
    return {"mass": True, "newton": md == "1" and hessian_ok(m)}


def apply(src, m):
    """adjoint.cuda_source's text with the tree-sparse factors where stages(m) (FEAT_TREE_CHOL, and FEAT_TREE_CHOL_NEWTON
    for the Newton Hessian: their code is in forest_engine.source, step and adjoint); else src (a warning when the switch
    is set but the model does not qualify)."""
    md = mode()
    if md == "0":
        return src
    why = _reason(m)
    if why is not None:
        warnings.warn(f"${VAR}={md}: no effect on this model ({why})", RuntimeWarning, stacklevel=2)
        return src
    st = stages(m)
    from nablaengine.g1_engine import source as gsrc
    src = _patch.slot(src, "tree_chol", "// (DK_FOREST_TREE_CHOL: forest_engine.tree_chol)\n" + gsrc.tree_chol_device(m))
    # (also the calls an earlier edit added, BAM's: not a fixed site in the kernel text)
    src = src.replace("tri_mul_llt(s.L, ", "tri_mul_rtr(s.L, ")
    src = _patch.feature(src, "TREE_CHOL")
    return _patch.feature(src, "TREE_CHOL_NEWTON") if st["newton"] else src
