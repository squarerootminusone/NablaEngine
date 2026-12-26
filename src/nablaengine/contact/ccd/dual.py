"""Forward-mode duals for the engines' adjoints (device code): D1, a float value with one directional derivative, its
arithmetic (the value explicitly rounded: __fadd_rn, ...), the t_ math (t_fabs, t_sqrt, t_fmin, t_fmax; float and
double overloads too) and 3x3 helpers over any scalar (t_mv3, t_mtv3, t_mm3, t_mmt3, t_dot3, t_safe_div, t_rotmore_of).
A collision routine generated over D1 from its float text and replayed once per pose direction, with its branches fixed
by the values, gives the exact derivative of its outputs (forest_engine.model_hooks: box-box, meshes; g1_engine:
capsule-box terrain contacts)."""

import re

from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)
from nablaengine.contact.shapes.box_box import ROLL_DEVICE as _ROLL_DEVICE

DUAL_DEVICE = _ROLL_DEVICE + _cu.section("dual.cuh", "d1")
RF_DEVICE = _cu.section("dual.cuh", "rf")


def dn_device(ks=(1, 2, 3, 4, 6, 12), double=False):
    """DN: a float value with DN_K directional derivatives (DN_K, a compile-time constant set by the includer, one of
    ks), the tangents scalar members d0, d1, ... (explicit per-tangent statements, no loops or arrays), each by D1's
    expression, the value explicitly rounded once: a routine generated over DN computes in one pass the values and the
    DN_K tangents of DN_K D1 runs, with the branches fixed by the values. The operators are D1's text (constructor
    form), but the tangents are D1's bits only where nvcc contracts them into FMAs alike, which depends on the code
    around them (g1_engine.cylccd.NT_HEAD). DN_D(x, k): tangent k (k a runtime index). double: value and tangents in
    double precision."""
    def each(k, f):
        return " ".join(f(f"d{i}") for i in range(k))
    def binop(op, vop, tan):
        return lambda k: (f"__device__ __forceinline__ DN operator{op} {{ return DN({vop}, "
                          + ", ".join(tan(f"d{i}") for i in range(k)) + "); }\n")
    ops = [
        binop("+(DN a, DN b)", "__fadd_rn(a.v, b.v)", lambda d: f"a.{d} + b.{d}"),
        binop("-(DN a, DN b)", "__fsub_rn(a.v, b.v)", lambda d: f"a.{d} - b.{d}"),
        binop("*(DN a, DN b)", "__fmul_rn(a.v, b.v)", lambda d: f"a.{d} * b.v + a.v * b.{d}"),
        binop("/(DN a, DN b)", "__fdiv_rn(a.v, b.v)", lambda d: f"(a.{d} * b.v - a.v * b.{d}) / (b.v * b.v)"),
        binop("-(DN a)", "-a.v", lambda d: f"-a.{d}"),
        binop("+(DN a, float b)", "__fadd_rn(a.v, b)", lambda d: f"a.{d}"),
        binop("+(float a, DN b)", "__fadd_rn(a, b.v)", lambda d: f"b.{d}"),
        binop("-(DN a, float b)", "__fsub_rn(a.v, b)", lambda d: f"a.{d}"),
        binop("-(float a, DN b)", "__fsub_rn(a, b.v)", lambda d: f"-b.{d}"),
        binop("*(DN a, float b)", "__fmul_rn(a.v, b)", lambda d: f"a.{d} * b"),
        binop("*(float a, DN b)", "__fmul_rn(a, b.v)", lambda d: f"a * b.{d}"),
        binop("/(DN a, float b)", "__fdiv_rn(a.v, b)", lambda d: f"a.{d} / b"),
        binop("/(float a, DN b)", "__fdiv_rn(a, b.v)", lambda d: f"-a * b.{d} / (b.v * b.v)"),
    ]
    out = ["#ifndef DK_DN_DEVICE\n#define DK_DN_DEVICE\n"]
    for k in ks:
        out.append(f"#{'if' if k == ks[0] else 'elif'} DN_K == {k}\n")
        out.append("struct DN {\n  float v, " + ", ".join(f"d{i}" for i in range(k)) + ";\n  __device__ DN() {}\n"
                   "  __device__ DN(float x) : v(x), " + ", ".join(f"d{i}(0.f)" for i in range(k)) + " {}\n"
                   "  __device__ DN(float x, " + ", ".join(f"float y{i}" for i in range(k)) + ") : v(x), "
                   + ", ".join(f"d{i}(y{i})" for i in range(k)) + " {}\n};\n")
        out.append("__device__ __forceinline__ float& DN_D(DN& x, int k) {\n  switch (k) {\n"
                   + "".join(f"    case {i}: return x.d{i};\n" for i in range(1, k)) + "    default: return x.d0;\n  }\n}\n")
        out.append("__device__ __forceinline__ float DN_D(const DN& x, int k) {\n  switch (k) {\n"
                   + "".join(f"    case {i}: return x.d{i};\n" for i in range(1, k)) + "    default: return x.d0;\n  }\n}\n")
        out += [f(k) for f in ops]
        out.append("__device__ __forceinline__ DN t_sqrt(DN a) { float r = __fsqrt_rn(a.v); return DN(r, "
                   + ", ".join(f"r > 0.f ? 0.5f * a.d{i} / r : 0.f" for i in range(k)) + "); }\n")
        out.append("#define DN_SIGNED_TANGENTS(o, s, x) do { "
                   + each(k, lambda d: f"(o).{d} = (s) * (x).{d};") + " } while (0)\n")
    out.append(f"#else\n#error \"DN_K: one of {', '.join(map(str, ks))}\"\n#endif\n")
    out.append(r"""__device__ __forceinline__ DN& operator+=(DN& a, DN b) { a = a + b; return a; }
__device__ __forceinline__ DN& operator-=(DN& a, DN b) { a = a - b; return a; }
__device__ __forceinline__ DN& operator*=(DN& a, DN b) { a = a * b; return a; }
__device__ __forceinline__ DN& operator/=(DN& a, DN b) { a = a / b; return a; }
__device__ __forceinline__ bool operator<(DN a, DN b) { return a.v < b.v; }
__device__ __forceinline__ bool operator>(DN a, DN b) { return a.v > b.v; }
__device__ __forceinline__ bool operator<=(DN a, DN b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>=(DN a, DN b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator<(DN a, float b) { return a.v < b; }
__device__ __forceinline__ bool operator>(DN a, float b) { return a.v > b; }
__device__ __forceinline__ bool operator<(float a, DN b) { return a < b.v; }
__device__ __forceinline__ bool operator>(float a, DN b) { return a > b.v; }
__device__ __forceinline__ bool operator!=(DN a, float b) { return a.v != b; }
__device__ __forceinline__ bool operator==(DN a, float b) { return a.v == b; }
__device__ __forceinline__ bool operator==(DN a, DN b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(DN a, DN b) { return a.v != b.v; }
__device__ __forceinline__ bool operator<=(DN a, float b) { return a.v <= b; }
__device__ __forceinline__ bool operator>=(DN a, float b) { return a.v >= b; }
__device__ __forceinline__ bool operator<=(float a, DN b) { return a <= b.v; }
__device__ __forceinline__ bool operator>=(float a, DN b) { return a >= b.v; }
__device__ __forceinline__ DN t_fabs(DN a) { return a.v < 0.f ? -a : a; }
__device__ __forceinline__ DN t_fmin(DN a, DN b) { return b.v < a.v ? b : a; }
__device__ __forceinline__ DN t_fmax(DN a, DN b) { return b.v > a.v ? b : a; }
__device__ __forceinline__ DN t_fmin(DN a, float b) { return b < a.v ? DN(b) : a; }
__device__ __forceinline__ DN t_fmax(DN a, float b) { return b > a.v ? DN(b) : a; }
__device__ __forceinline__ DN t_fmin(float a, DN b) { return t_fmin(b, a); }
__device__ __forceinline__ DN t_fmax(float a, DN b) { return t_fmax(b, a); }
#endif  // DK_DN_DEVICE
""")
    text = "".join(out)
    if double:
        text = re.sub(r"\bfloat\b", "double", re.sub(r"__f(add|sub|mul|div|sqrt)_rn", r"__d\1_rn", text))
        text = re.sub(r"\b0\.(5?)f\b", r"0.\g<1>0", text)
    return text
