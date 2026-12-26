"""The register-blocked dense factor of forest_engine.nv128 (dense_blk) for forest-engine models with 49 <= nv <= 64
($DK_FOREST_CHOL_BLK=0: off, 1: from 44 dofs). From 49 dofs bitwise the factor and solve it replaces (chol_solve_reg,
chol_solve_compact): both form every entry with the same FMAs in the same order, and the solves divide by the pivots as
those do (_as_default)."""
from nablaengine.codegen.text import patch as _patch
from nablaengine import config

VAR = "DK_FOREST_CHOL_BLK"
W = 8
NV_MIN, NV_MAX = {"auto": 49, "1": 44}, 64


def enabled(m):
    """$DK_FOREST_CHOL_BLK: auto (default: 49 to 64 dofs, where the results do not change), 1 (from 44 dofs) or 0."""
    v = (config.env.get(VAR) or "auto").strip()
    if v not in ("auto", "0", "1"):
        raise ValueError(f"${VAR}={v!r}: must be auto, 0 or 1")
    return v != "0" and NV_MIN[v] <= m.nv <= NV_MAX


def _as_default(txt):
    """dense_blk's text with the pivots' reciprocals of the factor written to cb and, where the default is chol_solve_reg
    (from Ampere on, CHOL_COMPACT 0), used by the solves, which multiply by them as chol_solve_reg does; dense_blk's
    solves form the exact quotients, as chol_solve_compact."""
    def sub(a, b, n=1):
        nonlocal txt
        assert txt.count(a) == n, (txt.count(a), a)
        txt = txt.replace(a, b)
    newton = "      inv = BMUL(inv, BFMS(BMUL(BMUL(0.5f, dkk), inv), inv, 1.5f));  // one Newton step\n"
    parts = txt.split(newton)
    txt = parts[0] + "".join(f"{newton}      if (lane == 0) cb[{k}] = inv;\n{p}" for k, p in enumerate(parts[1:]))
    sub("    rc[t] = __frcp_rn(L[rb[t] + rc_]);\n",
        "#if CHOL_COMPACT\n    rc[t] = __frcp_rn(L[rb[t] + rc_]);\n#else\n    rc[t] = cb[rc_];\n#endif\n")
    for v in ("yk", "xk"):
        q = f"    const float q = BMUL(a, r), {v} = __fmaf_rn(r, __fmaf_rn(-d, q, a), q);"
        n = txt.count(q)
        assert n
        sub(q, f"    const float q = BMUL(a, r), {v} = CHOL_COMPACT ? __fmaf_rn(r, __fmaf_rn(-d, q, a), q) : q;", n)
    return txt


def functions(nv, W):
    """chol_solve_blk(A, L, b, lane, cb) (nv128.dense_blk's text, renamed, its solves as _as_default) and
    chol_resolve_blk(L, b, lane, rinv) (its solves; rinv: the reciprocal pivots lane and lane + 32, which k_post keeps in
    registers from chol_solve_blk's cb, the line search overwrites cb)."""
    from nablaengine.engine.capacity import nv128
    txt = _as_default(nv128.dense_blk(nv, W))
    assert txt.count(nv128.DENSE_FN) == 1
    txt = txt.replace("// (nv128 stage 6) chol_solve_dense, register-blocked: see forest_engine.nv128.dense_blk",
                      f"// (DK_FOREST_CHOL_BLK) chol_solve_blk: nv128.dense_blk for NV = {nv}, blocks of {W} dofs "
                      "(forest_engine.chol_blk)")
    txt = txt.replace(nv128.DENSE_FN, nv128.DENSE_FN.replace("chol_solve_dense(", "chol_solve_blk(")
                      .replace("int lane)", "int lane, float* cb)"))
    head, body = txt.split("  float y[", 1)
    tail = "#undef BFMS\n#undef BMUL\n"
    assert head.count("__device__") == 1 and body.endswith(tail) and body.count("rc[t] = cb[rc_];") == 1
    assert (nv + 31) // 32 == 2  # (rinv's size in k_post)
    hdr = head[:head.index("__device__")]
    res = (hdr.replace("chol_solve_blk: nv128.dense_blk", "chol_resolve_blk: the solves of nv128.dense_blk")
           + "// inlined: k_post calls it from its SimN and its Hand::big path; as a call (as chol_resolve was in an\n"
           + "// earlier revision) ptxas 12.9 left registers live at one site holding values recomputed for the other (sm_120)\n"
           + "__device__ __forceinline__ void chol_resolve_blk(const float* L, float* b, int lane,\n"
           + "                                                 const float* rinv) {\n"
           + "  __syncwarp();\n  float y[" + body.replace("rc[t] = cb[rc_];", "rc[t] = rinv[t];"))
    return txt + res


def apply(src, m):
    """adjoint.cuda_source's text with chol_solve_blk for M and the Newton Hessian (FEAT_CHOL_BLK: its uses are in
    forest_engine.source and step) where enabled(m); else src."""
    if not enabled(m):
        return src
    return _patch.slot(_patch.feature(src, "CHOL_BLK"), "chol_blk", functions(m.nv, W))
