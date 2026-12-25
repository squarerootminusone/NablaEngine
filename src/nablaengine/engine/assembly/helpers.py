"""Small model and CUDA source helpers shared by forest_engine and g1_engine."""

COM_BODY = "torso_link"

ADJ_BOUNDS_BLOCK = """// ADJ_MAXNREG (defined and > 0): k_adjoint's register cap as __maxnreg__(N) (nvcc 12.4+); this block is inserted
// only where the build target sets it (nablaengine.cuda.adjoint_defines: sm_103 120; tree_adj_cap_defines: sm_90 168 on
// terrain builds). Register allocation only: the
// gradients are bitwise those of the uncapped build.
#if defined(ADJ_MAXNREG) && ADJ_MAXNREG > 0
#if __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1204
#error "ADJ_MAXNREG: __maxnreg__ needs nvcc 12.4 or newer"
#endif
#define ADJ_BOUNDS __maxnreg__(ADJ_MAXNREG)
#else
#define ADJ_BOUNDS
#endif
"""
ADJ_KERNEL_DECL = "__global__ void k_adjoint("


def with_adj_bounds(src):
    """src (a unit's text with k_adjoint) with ADJ_BOUNDS_BLOCK before k_adjoint and k_adjoint declared with
    ADJ_BOUNDS (its register cap under -DADJ_MAXNREG=N). Only for the units that get that define (cuda.adjoint_defines)."""
    assert src.count(ADJ_KERNEL_DECL) == 1, "with_adj_bounds: one k_adjoint definition expected"
    return src.replace(ADJ_KERNEL_DECL, ADJ_BOUNDS_BLOCK + "__global__ void ADJ_BOUNDS k_adjoint(")


from nablaengine.contact.terrain.capbox_dual import capbox_segs_source  # noqa: F401
from nablaengine.model.topology import collision_geoms  # noqa: F401


def has_damping(m):
    """True where a dof has joint damping."""
    return bool((m.dof_damping != 0).any())
