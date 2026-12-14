"""DK_FP64=1: the whole engine in double precision, for checking the float32 engine against MuJoCo C (float64).

The engine's CUDA is generated as float32 text. transform() rewrites a generated unit to double before nvcc: the float
types and literals, the float intrinsics and math functions, the two approximate PTX instructions (rsqrt.approx,
rcp.approx: exact double rsqrt and division instead), and the float bit casts. A bit cast either round-trips an
integer through a float slot of the tape or contact table (now a double slot: 64-bit casts) or orders non-negative
floats as integers for atomicMin (min_nu_bits, an int: kept on the float32 value, a diagnostic only). The FFI unit's
buffers become F64, so the JAX side passes float64 arrays (jax_ffi.real_dtype(); needs jax_enable_x64).

A validation tool, not a product: the build is slower and needs about twice the shared memory per world."""
import contextlib
import os
import re

PRELUDE = r"""
// forest_engine.fp64 (DK_FP64=1): this unit was rewritten from float32 to double
#define DK_FP64_UNIT 1
#define CV_EXHAUSTIVE 0  // mesh support by MuJoCo C's hill climb (forest_engine.convex): ties on a face go its way
#ifndef CV_EPA_C
#define CV_EPA_C 1  // GJK's end (gjkIntersect) and EPA as MuJoCo C 3.17 (ccd.cv_epa_c; DK_FP64_DEFINES=CV_EPA_C=0: Warp's)
#endif
static __device__ __forceinline__ unsigned long long dk64_d2u(double x) { return (unsigned long long)__double_as_longlong(x); }
static __device__ __forceinline__ double dk64_u2d(unsigned long long u) { return __longlong_as_double((long long)u); }
static __device__ __forceinline__ long long dk64_d2i(double x) { return __double_as_longlong(x); }
static __device__ __forceinline__ double dk64_i2d(long long u) { return __longlong_as_double(u); }
static __device__ __forceinline__ int dk32_d2i(double x) { return __float_as_int((float)x); }
static __device__ __forceinline__ double dk32_i2d(int u) { return (double)__int_as_float(u); }
#define DK64_INF __longlong_as_double(0x7ff0000000000000LL)
"""

FUNCS = {
    "__fmul_rn": "__dmul_rn", "__fadd_rn": "__dadd_rn", "__fsub_rn": "__dsub_rn", "__fdiv_rn": "__ddiv_rn",
    "__fmaf_rn": "__fma_rn", "__fsqrt_rn": "__dsqrt_rn", "__frcp_rn": "__drcp_rn", "__fdividef": "__ddiv_rn",
    "sqrtf": "sqrt", "rsqrtf": "rsqrt", "sincosf": "sincos", "sinf": "sin", "cosf": "cos", "tanf": "tan",
    "expf": "exp", "logf": "log", "powf": "pow", "fabsf": "fabs", "fminf": "fmin", "fmaxf": "fmax",
    "copysignf": "copysign", "fmaf": "fma", "floorf": "floor", "ceilf": "ceil", "atan2f": "atan2", "acosf": "acos",
    "asinf": "asin", "atanf": "atan", "truncf": "trunc", "roundf": "round", "hypotf": "hypot", "cbrtf": "cbrt",
    "__expf": "exp", "__logf": "log", "__sinf": "sin", "__cosf": "cos", "__powf": "pow", "__saturatef": "__saturate_dk64",
    "make_float2": "make_double2", "make_float3": "make_double3", "make_float4": "make_double4",
    "float2": "double2", "float3": "double3", "float4": "double4", "float": "double",
    "F32": "F64",
    "__float_as_uint": "dk64_d2u", "__uint_as_float": "dk64_u2d", "__float_as_int": "dk64_d2i",
    "__int_as_float": "dk64_i2d",
}

# float literals: 1.5f, 1.f, .5f, 3e-7f, 2f (not hex 0x1f: the look-behind refuses a preceding word character)
_LIT = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)[fF]\b")
_ASM = [
    (re.compile(r'asm\("rsqrt\.approx\.ftz\.f32 %0, %1;" : "=f"\((\w+)\) : "f"\((\w+)\)\);'), r"\1 = rsqrt(\2);"),
    (re.compile(r'asm\("rcp\.approx\.ftz\.f32 %0, %1;" : "=f"\((\w+)\) : "f"\((\w+)\)\);'), r"\1 = 1.0 / (\2);"),
]
# min_nu_bits stays an int ordered by float32 bits (atomicMin); +inf literals become the double +inf
_SPECIAL = [
    ("atomicMin(&s.min_nu_bits, __float_as_int(nu))", "atomicMin(&s.min_nu_bits, dk32_d2i(nu))"),
    ("__int_as_float(s.min_nu_bits)", "dk32_i2d(s.min_nu_bits)"),
    ("__int_as_float(0x7f800000)", "DK64_INF"),
]
_WORD = re.compile(r"\b(" + "|".join(sorted(map(re.escape, FUNCS), key=len, reverse=True)) + r")\b")


_SIG = re.compile(r"^(__device__ __forceinline__ [\w:<>]+ \w+)\(([^)]*)\)\s*\{")


def _sig(line):
    """A one-line device function's name and parameter types, or None."""
    mm = _SIG.match(line)
    if not mm:
        return None
    types = tuple(" ".join(p.split()[:-1]) for p in mm.group(2).split(",") if p.strip())
    return mm.group(1), types


def _rewrite(text):
    """Literals and names to double, line by line. A one-line device function whose double signature repeats one of
    the previous 40 lines while its float signature did not (a float / double pair of the same helper, t_fabs(float)
    and t_fabs(double), or a mixed overload t_fmin(double, float)) is dropped: the double one already exists."""
    out, recent = [], []
    for line in text.split("\n"):
        new = _WORD.sub(lambda mm: FUNCS[mm.group(1)], _LIT.sub(r"\1", line))
        so, sn = _sig(line), _sig(new)
        if sn is not None:
            if any(sn == rn and so != ro for rn, ro, _ in recent):
                continue
            recent.append((sn, so, len(out)))
        recent = [r for r in recent if len(out) - r[2] < 40]
        out.append(new)
    return "\n".join(out)


def enabled():
    return os.environ.get("DK_FP64", "1").strip() not in ("", "0")  # float64 by default; DK_FP64=0: float32


@contextlib.contextmanager
def wide_numpy():
    """numpy.float32 as float64 while the library's sources and constants are generated (jax_ffi.build_plan): the
    model constants (adjoint.engine_constants packs them with .astype(np.float32)) and the model literals written
    through np.float32 (repr(float(np.float32(x))) + "f", which transform() turns into a double literal) keep the
    model's double values instead of a float32-rounded copy of the model. Integer fields are packed as values, not
    bit patterns, so they are unchanged."""
    import numpy
    f32 = numpy.float32
    numpy.float32 = numpy.float64
    try:
        yield
    finally:
        numpy.float32 = f32


def transform(text, name=""):
    """A generated CUDA unit rewritten to double (see the module docstring). Raises if an inline PTX f32 instruction or
    a float-only construct is left that the rewrite does not know."""
    for a, b in _SPECIAL:
        text = text.replace(a, b)
    for pat, rep in _ASM:
        text = pat.sub(rep, text)
    left = re.findall(r'asm[^;]*\.f32[^;]*;', text)
    if left:
        raise RuntimeError(f"forest_engine.fp64: {name}: inline PTX on f32 left: {left[:3]}")
    # the mixed float / double overloads under DK_CCD_DOUBLE_MATH all repeat the double ones: keep only the #define
    text = re.sub(r"(#ifndef DK_CCD_DOUBLE_MATH\n#define DK_CCD_DOUBLE_MATH[^\n]*\n)(?:__device__[^\n]*\n)+(#endif)",
                  r"\1\2", text)
    # a float32 variable named fmax (the servo's force limit in the soft-limit code) would shadow fmax(), the double
    # name of fmaxf, once rewritten: rename the variable first (the float32 text calls only fmaxf)
    text = re.sub(r"\bfmax\b(?!\s*\()", "fmax_lim", text)
    text = _rewrite(text)
    # the constant upload copies the model's float arrays with byte counts written out (4 per word): 8 per word now
    def _bytes(mm):
        n, w = int(mm.group(2)), int(mm.group(3))
        if n != 4 * w:
            raise RuntimeError(f"forest_engine.fp64: {name}: upload of {mm.group(1)}: {n} bytes for {w} words")
        return f"cudaMemcpyToSymbolAsync({mm.group(1)}, p, {8 * w}, 0, cudaMemcpyHostToDevice, st); p += {w};"
    text = re.sub(r"cudaMemcpyToSymbolAsync\((\w+), p, (\d+), 0, cudaMemcpyHostToDevice, st\); p \+= (\d+);", _bytes, text)
    # k_kin / k_kin_vjp keep their worlds in static shared memory (48 KB): half as many worlds per block
    text = text.replace("#define KIN_WPB 4", "#define KIN_WPB 2")
    for bad in ("CUDART_INF_F", "FLT_MAX", "FLT_EPSILON", "FLT_MIN", '"=f"', "__saturate_dk64"):
        if bad in text:
            raise RuntimeError(f"forest_engine.fp64: {name}: {bad} has no double rewrite yet")
    # the prelude after the unit's leading #include / #pragma block (nvcc's runtime headers are implicit anyway)
    lines = text.split("\n")
    i = 0
    while i < len(lines) and (lines[i].startswith("#include") or lines[i].startswith("#pragma") or not lines[i].strip()
                              or lines[i].startswith("//")):
        i += 1
    # DK_FP64_DEFINES="A=1 B": debug #defines ahead of the unit (e.g. DK_SPLIT_ORDER=0, DK_SPLIT_ALL_BIG)
    extra = "".join(f"#define {d.partition('=')[0]} {d.partition('=')[2]}\n"
                    for d in os.environ.get("DK_FP64_DEFINES", "").split())
    out = "\n".join(lines[:i] + [extra + PRELUDE] + lines[i:])  # (extra first: it can preset PRELUDE's #ifndef defaults)
    return epa_probe(out)


def epa_probe(out):
    """DK_EPA_PROBE (hoi.epaprobe; double and float32 builds): print the GJK end, EPA's last face and the multicontact's
    count in cylccd's pair routine. "n1,n2": mesh pairs whose meshes have n1 and n2 vertices; "cyl": cylinder pairs."""
    pr = os.environ.get("DK_EPA_PROBE", "")
    if not pr:
        return out
    if pr == "cyl":
        cond = "g1.type == 5 && g2.type == 5"
        guard, end = "#if 1\n", "#endif\n"
    else:
        n1, n2 = (int(x) for x in pr.split(","))
        cond = f"g1.type == 6 && g2.type == 6 && c_mvnum[g1.mesh] == {n1} && c_mvnum[g2.mesh] == {n2}"
        guard, end = "#if CY_HAS_MESH\n", "#endif\n"
    a0 = "    if (pt.status) {\n      dist = r.dist; x1 = r.x1; x2 = r.x2;"
    p0 = (guard + "    if (" + cond + ") printf(\"EPAPROBE gjk dim %d dist %.9g sep %d status %d g2pos %.6g %.6g %.6g\\n\", "
          "r.dim, (double)cy_val(r.dist), (int)r.separated, pt.status, (double)cy_val(g2.pos.x), (double)cy_val(g2.pos.y), "
          "(double)cy_val(g2.pos.z));\n" + end)
    a1 = "      efid = midx;\n"
    p1 = (guard + "      if (" + cond + ") { if (midx > -1) { int fv_[3]; face_verts(pt.face[midx], fv_); "
          'printf("EPAPROBE face dim %d nvert %d nface %d dist %.9g g1 %d %d %d g2 %d %d %d\\n", r.dim, pt.nvert, pt.nface, '
          "(double)cy_val(dist), pt.vidx[2 * fv_[0]], pt.vidx[2 * fv_[1]], pt.vidx[2 * fv_[2]], pt.vidx[2 * fv_[0] + 1], "
          'pt.vidx[2 * fv_[1] + 1], pt.vidx[2 * fv_[2] + 1]); } else printf("EPAPROBE face none nvert %d nface %d\\n", '
          "pt.nvert, pt.nface); }\n" + end)
    a2 = "    nc = cy_multicontact(mb, pt, midx, x1, x2, g1, g2, w1, w2, dists);\n"
    p2 = guard + "    if (" + cond + ') printf("EPAPROBE multicontact %d cset %d\\n", nc, mb.cset);\n' + end
    if a0 in out or a1 in out or a2 in out:
        out = ("#include <cstdio>\n" + out.replace(a0, p0 + a0).replace(a1, a1 + p1).replace(a2, a2 + p2))
    return out
