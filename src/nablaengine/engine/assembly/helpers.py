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


def collision_geoms(m):
    """The geoms that appear in a contact pair, in model order (index into the geom table)."""
    return sorted(set(int(g) for g in m.pair_geom1) | set(int(g) for g in m.pair_geom2))


def has_damping(m):
    """True where a dof has joint damping (model_hooks.py: c_damp; the G1 has none)."""
    return bool((m.dof_damping != 0).any())


def capbox_segs_source(text=None):
    """capsule_box's witness search (STEP_DEVICE, or text holding the same capsule_box: the forest engine's) as a
    function of its own: capbox_segs(...) -> the number of candidate spheres (0..2) and their segment parameters segs[]
    (MuJoCo Warp's capsule_box_witness), for the terrain."""
    if text is None:
        from nablaengine.engine.assembly.cuda_shared import PRIM_COLLIDE_DEVICE
        text = PRIM_COLLIDE_DEVICE
    i = text.index("// capsule-box (MuJoCo Warp's capsule_box_witness")
    j = text.index("  for (int e = 0; e < 2; e++) {\n    if (e == 1 && !(second > -3.f)) break;", i)
    src = text[i:j]
    reps = (("// capsule-box (MuJoCo Warp's capsule_box_witness + capsule_box): up to two sphere-box contacts along the "
             "segment\ntemplate <class S>\n__device__ void capsule_box(S& s, int pair, const float* cp, const float* "
             "axisw, float cr, float hl, const float* bp,\n                            const float* R, const float* bs) {",
             "// capsule_box's candidate spheres (generated from it by step.capbox_segs_source)\n"
             "__device__ __noinline__ int capbox_segs(const float* cp, const float* axisw, float hl, const float* bp,\n"
             "                                        const float* R, const float* bs, float* segs) {"),
            ("  if (cltype == -4) return;\n", "  if (cltype == -4) return 0;\n"))
    for a, b in reps:
        if src.count(a) != 1:
            raise RuntimeError(f"capbox_segs_source: {a[:60]!r}")
        src = src.replace(a, b)
    if "return;" in src:
        raise RuntimeError("capbox_segs_source: a bare return left")
    return src + "  segs[0] = bestseg;\n  if (!(second > -3.f)) return 1;\n  segs[1] = bestseg + second;\n  return 2;\n}\n"
