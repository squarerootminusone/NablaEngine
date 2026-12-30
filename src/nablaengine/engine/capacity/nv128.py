"""More than 64 dofs in the forest engine (capability H4: at most 128; the dense factor: a dense correctness
baseline, at most 64 bodies)."""
import re
from nablaengine.codegen.text import patch as _patch
from nablaengine import config

NOTE = "  // (nv128: NV > 64)"


def needed(m):
    return m.nv > 64


DEVICE = r"""
#define NDL ((NV + 31) / 32)  // (nv128: NV > 64) dofs per lane: lane l holds the dofs l, l + 32, ..
// (nv128: NV > 64) chol_solve_dense: CHOL_SOLVE's contract (A, L packed lower triangles TRI(i, j) in shared memory, L
// may alias A; b, a shared NV vector, solved in place; L keeps the true diagonal) for any NV (nv128.dense_blk)
// @slot nv128_dense
"""

DENSE_FN = "__device__ __noinline__ void chol_solve_dense(const float* A, float* L, float* b, int lane) {\n"


def dchol(nv):
    """$DK_NV128_DCHOL_W at source generation (more than 64 dofs): the block width of chol_solve_dense (dense_blk), the
    dense Newton factor (and the dense CHOL_SOLVE / surrogate H_mu uses); default 8 up to 72 dofs and 12 beyond.
    Microbenchmark (V100, cycles per factor + solve, W = 8 / 12 / 16): nv 65 42k / 41k / 48k, 77 46k / 45k / 43k, 89
    57k / 53k / 51k, 101 71k / 67k / 65k, 113 87k / 81k / 84k, 128 106k / 100k / 110k; in the engine (k_post, forward
    call) S1 107 / 97 ms (W 8 / 12), S3 19.1 / 21.2 ms (W 8 / 16)."""
    w = int(config.env.get("DK_NV128_DCHOL_W", "") or (8 if nv <= 72 else 12))
    if not 1 <= w <= 32:
        raise ValueError(f"DK_NV128_DCHOL_W={w}: 1 .. 32")
    return w

def dense_blk(nv, W):
    """chol_solve_dense as a register-blocked factor with chol_solve_dense's contract and the operations of the
    left-looking (Crout) factor it replaced, in the same order (bitwise the same L and x). Block columns of W dofs,
    left-looking: the rows j0 .. NV - 1 of block
    column [j0, j0 + W) in registers (lane l: rows j0 + l + 32 t, a<t>_<c>: column j0 + c), first the update by the
    finished columns 0 .. j0 - 1 (a loop over p: the lane's L[i][p], the broadcast L[j0 + c][p], one FMA per register,
    p ascending as the Crout dot products), then right-looking inside the block with shuffles (the pivot from lane c,
    the scaled column entry of row j0 + c' from lane c'), then the block stored. Every entry (i, k) gets
    e = A_ik - sum_j L_ij L_kj with j ascending and the same FMA operands as the Crout form, the pivot formula is
    chol_solve_dense's. The two triangular solves form y / L_kk as RN(1 / L_kk) refined by one residual step
    (Markstein: the correctly rounded quotient, = __fdiv_rn barring over- / underflow), the reciprocals before the
    chains, the pivots by 32-row segments (the pivot's register a compile-time index). Microbenchmark (V100, dense SPD,
    4096 worlds; cycles per factor + solve): nv 113 392k -> 81k (W = 12), nv 65 153k -> 42k (W = 8)."""
    ndl = (nv + 31) // 32
    F = "0xffffffffu"
    o = ["// (nv128 stage 6) chol_solve_dense, register-blocked: see forest_engine.nv128.dense_blk",
         "#define BFMS(a, b, c) __fmaf_rn(-(a), (b), (c))", "#define BMUL(a, b) __fmul_rn((a), (b))",
         "__device__ __noinline__ void chol_resolve_dense(const float* L, float* b, int lane) {",
         f"  float y[{ndl}], rc[{ndl}];", f"  int rb[{ndl}];  // the lane's rows' starts TRI(r, 0) (clamped)",
         "#pragma unroll", f"  for (int t = 0; t < {ndl}; t++) {{",
         "    const int r = lane + 32 * t, rc_ = min(r, NV - 1);", "    y[t] = r < NV ? b[r] : 0.f;",
         "    rb[t] = TRI(rc_, 0);", "    rc[t] = __frcp_rn(L[rb[t] + rc_]);", "  }"]
    for s in range(ndl):
        o.append(f"  for (int k = {32 * s}; k < {min(32 * s + 32, nv)}; k++) {{  // forward: L y = b, pivots {32 * s} ..")
        o.append(f"    const float a = __shfl_sync({F}, y[{s}], k & 31), r = __shfl_sync({F}, rc[{s}], k & 31), "
                 "d = L[TRI(k, k)];")
        o.append("    const float q = BMUL(a, r), yk = __fmaf_rn(r, __fmaf_rn(-d, q, a), q);  // (= a / d)")
        for t in range(s, ndl):
            if t == s:
                o.append(f"    {{ const float u = BFMS(L[rb[{t}] + min(k, lane + {32 * t})], yk, y[{t}]);\n"
                         f"      y[{t}] = lane + {32 * t} == k ? yk : (lane + {32 * t} > k && lane + {32 * t} < NV ? u : y[{t}]); }}")
            else:
                o.append(f"    {{ const float u = BFMS(L[rb[{t}] + k], yk, y[{t}]);\n"
                         f"      y[{t}] = lane + {32 * t} < NV ? u : y[{t}]; }}")
        o.append("  }")
    for s in reversed(range(ndl)):
        o.append(f"  for (int k = {min(32 * s + 31, nv - 1)}; k >= {32 * s}; k--) {{  // backward: L' x = y, pivots .. {32 * s}")
        o.append(f"    const float a = __shfl_sync({F}, y[{s}], k & 31), r = __shfl_sync({F}, rc[{s}], k & 31), "
                 "d = L[TRI(k, k)];")
        o.append("    const float q = BMUL(a, r), xk = __fmaf_rn(r, __fmaf_rn(-d, q, a), q);")
        o.append("    const int tk = TRI(k, 0);")
        for t in range(s + 1):
            if t == s:
                o.append(f"    {{ const float u = BFMS(L[tk + min(k, lane + {32 * t})], xk, y[{t}]);\n"
                         f"      y[{t}] = lane + {32 * t} == k ? xk : (lane + {32 * t} < k ? u : y[{t}]); }}")
            else:
                o.append(f"    y[{t}] = BFMS(L[tk + lane + {32 * t}], xk, y[{t}]);")
        o.append("  }")
    o += ["  __syncwarp();", "#pragma unroll", f"  for (int t = 0; t < {ndl}; t++) {{",
          "    const int r = lane + 32 * t;", "    if (r < NV) b[r] = y[t];", "  }", "  __syncwarp();", "}",
          DENSE_FN.rstrip("\n"),
          "  if (A != L) {\n    __syncwarp();\n    for (int e = lane; e < NTRI; e += 32) L[e] = A[e];\n  }",
          "  __syncwarp();"]
    for J in range((nv + W - 1) // W):
        j0, nj = W * J, min(W, nv - W * J)
        NT = (nv - j0 + 31) // 32
        o.append(f"  {{  // block column {J}: columns {j0} .. {j0 + nj - 1}, rows {j0} .. NV - 1")
        for t in range(NT):
            o.append(f"    const int i{t} = {j0 + 32 * t} + lane, t{t} = TRI(min(i{t}, NV - 1), 0);")
        regs = [f"a{t}_{c} = {f'i{t} < NV' if t else f'lane >= {c}'} ? L[t{t} + {j0 + c}] : 0.f"
                for t in range(NT) for c in range(nj)]
        o.append("    float " + ", ".join(regs) + ";")
        if j0:
            o.append("#pragma unroll 2")
            o.append(f"    for (int p = 0; p < {j0}; p++) {{  // the finished columns")
            o.append("      " + " ".join(f"const float x{t} = L[t{t} + p];" for t in range(NT)))
            for c in range(nj):
                o.append(f"      {{ const float l = L[{(j0 + c) * (j0 + c + 1) // 2} + p]; "
                         + " ".join(f"a{t}_{c} = BFMS(x{t}, l, a{t}_{c});" for t in range(NT)) + " }")
            o.append("    }")
        for c in range(nj):
            o.append(f"    {{ const float dkk = fmaxf(__shfl_sync({F}, a0_{c}, {c}), 1e-30f);  // pivot {j0 + c}")
            o.append("      float inv;")
            o.append('      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(dkk));')
            o.append("      inv = BMUL(inv, BFMS(BMUL(BMUL(0.5f, dkk), inv), inv, 1.5f));  // one Newton step")
            o.append("      " + " ".join(f"const float x{t} = BMUL(a{t}_{c}, inv);" for t in range(NT)))
            o.append(f"      a0_{c} = lane == {c} ? BMUL(dkk, inv) : x0;"
                     + "".join(f" a{t}_{c} = x{t};" for t in range(1, NT)))
            for c2 in range(c + 1, nj):
                o.append(f"      {{ const float l = __shfl_sync({F}, x0, {c2}); "
                         + " ".join(f"a{t}_{c2} = BFMS(x{t}, l, a{t}_{c2});" for t in range(NT)) + " }")
            o.append("    }")
        for t in range(NT):
            for c in range(nj):
                o.append(f"    if ({f'i{t} < NV' if t else f'lane >= {c} && i0 < NV'}) L[t{t} + {j0 + c}] = a{t}_{c};")
        o.append("    __syncwarp();")
        o.append("  }")
    o += ["  chol_resolve_dense(L, b, lane);", "}",
          "#undef BFMS", "#undef BMUL"]
    return "\n".join(o) + "\n"


def _dense_swap(src, nv):
    return _patch.slot(src, "nv128_dense", dense_blk(nv, dchol(nv)))


COPY_DEV = r"""// (nv128 stage 6) L = M (NTRI entries; entry e by lane e mod 32, as the plain loop) with 8 loads in flight per lane:
// M is in Hand (global memory) in the split forward, and the loop's one load at a time made the copy 0.5M cycles per
// world-substep of S1 (nv 113)
__device__ __forceinline__ void nv128_copy(float* L, const float* M, int lane) {
  for (int e0 = 0; e0 < NTRI; e0 += 256) {
    float v[8];
#pragma unroll
    for (int u = 0; u < 8; u++) v[u] = e0 + 32 * u + lane < NTRI ? M[e0 + 32 * u + lane] : 0.f;
#pragma unroll
    for (int u = 0; u < 8; u++)
      if (e0 + 32 * u + lane < NTRI) L[e0 + 32 * u + lane] = v[u];
  }
}
"""
COPY_SITES = (
    ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];  // (nv128: L = M, entry e by lane e mod 32, unstaged)\n",
     "  nv128_copy(s.L, s.M, lane);  // (nv128: L = M, entry e by lane e mod 32; stage 6: loads in flight)\n"),
    ("  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];\n  __syncwarp();\n",
     "  nv128_copy(s.L, s.M, lane);  // (nv128 stage 6)\n  __syncwarp();\n"),
    ("  for (int q = lane; q < NNZ_LH; q += 32) s.L.v[q] = s.M[nvc_tri[q]];  // (nv128 stage 5: L = M on the closure)\n",
     "  for (int q0 = 0; q0 < NNZ_LH; q0 += 256) {  // (nv128 stage 5: L = M on the closure; stage 6: loads in flight)\n"
     "    float v_[8];\n#pragma unroll\n"
     "    for (int u = 0; u < 8; u++) v_[u] = q0 + 32 * u + lane < NNZ_LH ? s.M[nvc_tri[q0 + 32 * u + lane]] : 0.f;\n"
     "#pragma unroll\n    for (int u = 0; u < 8; u++)\n"
     "      if (q0 + 32 * u + lane < NNZ_LH) s.L.v[q0 + 32 * u + lane] = v_[u];\n  }\n"),
)
NDL_LINE = "#define NDL ((NV + 31) / 32)  // (nv128: NV > 64) dofs per lane: lane l holds the dofs l, l + 32, ..\n"


def _copy_swap(src):
    if src.count(NDL_LINE) != 1:
        raise RuntimeError("nv128: NDL's definition not found once")
    src = src.replace(NDL_LINE, NDL_LINE + COPY_DEV)
    for a, b in COPY_SITES:
        src = src.replace(a, b)
    return src


def tri_solve(ndl):
    """tri_solve_packed with ndl entries per lane, written as the two-entry form (for its two entries the same text:
    scalar registers y0 .., rows clamped to a valid one, selects, #pragma unroll 5), the entries 2, 3 likewise. (A form
    with arrays y[NDL] matched it bitwise in a standalone test, but forced onto the nv 59 control scene it gave wrong
    position gradients in 3 of 256 worlds inside k_adjoint; not understood.)"""
    T = range(ndl)
    rows = "\n".join(f"  const int r{t} = min(lane + {32 * t}, NV - 1);  // (clamped to a valid row)" if t else
                     "  const int r0 = lane;" for t in T)
    has = "\n".join(f"  const bool has{t} = lane + {32 * t} < NV;" for t in T if t)
    starts = "  const int " + ", ".join(f"t{t} = TRI(r{t}, 0)" for t in T) + ";  // the rows' starts"
    init = "  float " + ", ".join("y0 = b[r0]" if t == 0 else f"y{t} = has{t} ? b[r{t}] : 0.f" for t in T) + ";"
    sel = " : ".join([f"k < {32 * (u + 1)} ? y{u}" for u in range(ndl - 1)] + [f"y{ndl - 1}"])

    def step(var, cmp):
        return "\n".join(f"    y{t} = r{t} == k ? {var} : ({'' if t == 0 else f'has{t} && '}r{t} {cmp} k ? y{t} - l{t} * {var} : "
                         f"y{t});" for t in T)
    lf = ", ".join(f"l{t} = L[t{t} + min(k, r{t})]" for t in T)
    lb = ", ".join(f"l{t} = L[tk + min(r{t}, k)]" for t in T)
    store = "\n".join("  b[r0] = y0;" if t == 0 else f"  if (has{t}) b[r{t}] = y{t};" for t in T)
    return f"""__device__ __noinline__ void tri_solve_packed(const float* L, float* b, int lane) {{
  static_assert(NV <= {32 * ndl}, "{ndl} entries per lane (nv128)");
{rows}
{has}
{starts}
  __syncwarp();
{init}
#pragma unroll 5
  for (int k = 0; k < NV; k++) {{  // forward: L y = b
    const float d = L[TRI(k, k)], {lf};
    const float yk = div_fast(__shfl_sync(0xffffffffu, {sel}, k & 31), d, rcp_step(d));
{step("yk", ">")}
  }}
#pragma unroll 5
  for (int k = NV - 1; k >= 0; k--) {{  // backward: L' x = y
    const int tk = TRI(k, 0);
    const float d = L[tk + k], {lb};
    const float xk = div_fast(__shfl_sync(0xffffffffu, {sel}, k & 31), d, rcp_step(d));
{step("xk", "<")}
  }}
  __syncwarp();
{store}
  __syncwarp();
}}
#endif
"""


TRI_START = ('__device__ __noinline__ void tri_solve_packed(const float* L, float* b, int lane) {\n'
             '  static_assert(NV <= 64, "two entries per lane");\n')
TRI_END = "  if (has1) b[r1] = y1;\n  __syncwarp();\n}\n#endif\n"

SUPPORT_RE = re.compile(r"__device__ __forceinline__ unsigned long long support_mask\((unsigned(?: long long)? x)\) \{"
                        r"[^\n]*\n#if DOF_BODY_ROOT6\n.*?\n#endif\n\}\n", re.S)

FORWARD = (
    ("#ifndef NEWTON_REUSE\n#define NEWTON_REUSE (NV > 32 && NV <= 35)\n#endif\n",
     "#ifndef NEWTON_REUSE\n#define NEWTON_REUSE (NV > 32 && NV <= 35)\n#endif\n"
     "struct DofMask { unsigned w[NDL]; };  // (nv128) dof bits: bit i of word w is dof 32 w + i\n", 1),
    ("  unsigned long long con_mask[MAXCON];  // the support as dof bits (bit i: dof i; con_dof[c][k] is the k-th set "
     "bit)\n",
     "  DofMask con_mask[MAXCON];  // the support as dof bits (nv128: NDL words; con_dof[c][k] is the k-th set bit)\n", 1),
    ("  unsigned long long con_mask[MAXCON];\n", "  DofMask con_mask[MAXCON];" + NOTE + "\n", 1),
    ("  const unsigned long long* con_mask;\n", "  const DofMask* con_mask;" + NOTE + "\n", 1),
    ("  unsigned long long* con_mask;\n", "  DofMask* con_mask;" + NOTE + "\n", 1),
    ("  float M[NTRI], L[NTRI];  // overlap share storage (unions), the read-only ones the loop seldom reads stay in Hand\n",
     "  const float* M;  // (nv128: in Hand; SimN within the 48 KB of dynamic shared memory k_post gets without an opt-in)\n"
     "  float L[NTRI];  // overlap share storage (unions), the read-only ones the loop seldom reads stay in Hand\n", 1),
    ('    static_assert(NV <= 64 && MAXCON <= MAXCON_CAP, "two dofs per lane; contact counts fit header width");\n',
     '    static_assert(NV <= 128 && MAXCON <= MAXCON_CAP, "NDL dofs per lane (nv128); contact counts fit header width");\n', 1),
    ("    float dw[2][3], dv[2][3], dO[2][3];\n    int dbody[2];\n",
     "    float dw[NDL][3], dv[NDL][3], dO[NDL][3];" + NOTE + "\n    int dbody[NDL];\n", 1),
    ("    for (int h = 0; h < 2; h++) {\n      int i = lane + 32 * h;\n      dbody[h] = ",
     "    for (int h = 0; h < NDL; h++) {" + NOTE + "\n      int i = lane + 32 * h;\n      dbody[h] = ", 1),
    ("      for (int h = 0; h < 2; h++) {\n        int i = lane + 32 * h, bi = dbody[h];\n",
     "      for (int h = 0; h < NDL; h++) {" + NOTE + "\n        int i = lane + 32 * h, bi = dbody[h];\n", 1),
    ("  float acc[2];\n#pragma unroll\n  for (int t = 0; t < 2; t++) {\n    const int i = lane + 32 * t;\n",
     "  float acc[NDL];" + NOTE + "\n#pragma unroll\n  for (int t = 0; t < NDL; t++) {\n    const int i = lane + 32 * t;\n",
     1),
    ("    unsigned glo = 0u, ghi = 0u;\n    if (c0 + lane < ncon) {\n      con_force(s, f, c0 + lane, g);\n"
     "      const unsigned long long m = s.con_mask[c0 + lane];\n      glo = (unsigned)m; ghi = (unsigned)(m >> 32);\n"
     "    }\n",
     "    unsigned glo = 0u, gw[NDL] = {};  // (nv128: the support's words; glo = word 0)\n"
     "    if (c0 + lane < ncon) {\n      con_force(s, f, c0 + lane, g);\n"
     "      const DofMask m = s.con_mask[c0 + lane];\n#pragma unroll\n      for (int t = 0; t < NDL; t++) gw[t] = m.w[t];\n"
     "      glo = gw[0];\n    }\n", 1),
    ("    if (NV > 32)\n      for (unsigned hm = __ballot_sync(0xffffffffu, ghi != 0u); hm; hm &= hm - 1u) {\n"
     "        const int i = __ffs(hm) - 1;\n"
     "        const unsigned lo = __shfl_sync(0xffffffffu, glo, i), hi = __shfl_sync(0xffffffffu, ghi, i);\n",
     "#pragma unroll\n    for (int t = 1; t < NDL; t++)  // (nv128: the dofs 32 t .. from word t, the words below it give "
     "the offset)\n      for (unsigned hm = __ballot_sync(0xffffffffu, gw[t] != 0u); hm; hm &= hm - 1u) {\n"
     "        const int i = __ffs(hm) - 1;\n        int kb = 0;\n#pragma unroll\n"
     "        for (int u = 0; u < t; u++) kb += __popc(__shfl_sync(0xffffffffu, gw[u], i));\n"
     "        const unsigned hi = __shfl_sync(0xffffffffu, gw[t], i);\n", 1),
    ("          const int k = __popc(lo) + __popc(hi & below);\n          acc[1] += ",
     "          const int k = kb + __popc(hi & below);\n          acc[t] += ", 1),
    ("  float mv[(NTRI + 31) / 32];  // L = M: all loads first (entry e by lane e mod 32)\n#pragma unroll\n"
     "  for (int k = 0; k < (NTRI + 31) / 32; k++) if (lane + 32 * k < NTRI) mv[k] = s.M[lane + 32 * k];\n", "", 1),
    ("#pragma unroll\n  for (int k = 0; k < (NTRI + 31) / 32; k++) if (lane + 32 * k < NTRI) s.L[lane + 32 * k] = mv[k];\n",
     "  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];  // (nv128: L = M, entry e by lane e mod 32, unstaged)\n",
     1),
    ("  const int ndof = uniform_int(s.nefc_dof, 8);\n",
     "  const int ndof = uniform_int(s.nefc_dof, 9);  // (nv128: up to 2 NV dof rows)\n", 1),
    ("#ifndef CHOL_INLINE\n", "#if NV <= 64  // (nv128: two rows per lane; NV > 64: chol_solve_dense)\n#ifndef CHOL_INLINE\n", 1),
    ("\n// Broadcast variant (same contract", "#endif  // (nv128)\n" + DEVICE + "\n// Broadcast variant (same contract", 1),
    ("#elif CHOL_COMPACT\n#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_compact(A, L, b, lane)\n#else\n"
     "#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_reg(A, L, b, lane)\n#endif\n",
     "#else\n#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_dense(A, L, b, lane)  // (nv128: NV > 64)\n#endif\n", 1),
    ("      unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 18\n"
     "                    | (unsigned)min(it, 255) << 24;\n",
     "      unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)min(it, 255) << 24;  // (nv128: nlim in the "
     "reserved word)\n", 1),
    ("      __stcs(rec + OFF_RESERVED, 0.f);\n",
     "      __stcs(rec + OFF_RESERVED, __uint_as_float((unsigned)(s.nefc_dof - NFLOSS)));  // (nv128: nlim)\n", 1),
)

ADJOINT = (
    ("  int hdr;  // the record's header: ncon | nefc << 8 | nlim << 18 | niter << 24\n",
     "  int hdr;  // the record's header: ncon | nefc << 8 | niter << 24 (nv128: nlim 0)\n"
     "  int nlimw;  // (nv128) the record's active limit rows (its reserved word)\n", 1),
    ("    s.hdr = (int)hd;\n",
     "    s.hdr = (int)hd;\n    s.nlimw = (int)__float_as_uint(__ldcs(rec + OFF_RESERVED));  // (nv128)\n", 1),
)
# contact_coop's cy_pool pre pass (cyp_pre) loads the header itself, so it needs the limit row count too
PRE_HDR = "  if (lane == 0) s.hdr = (int)__float_as_uint(__ldcs(rec + OFF_HDR));\n"
PRE_NLIM = "  if (lane == 0) s.nlimw = (int)__float_as_uint(__ldcs(rec + OFF_RESERVED));  // (nv128)\n"
NLIM_RE = re.compile(r"\(\(unsigned\)s\.hdr >> 18\) & 63u?")

SURROGATE = (
    ("    chol_solve_compact(s.L, s.L, s.lam, lane);\n", "    chol_solve_dense(s.L, s.L, s.lam, lane);" + NOTE + "\n", 1),
    ("    float h[2] = {0.f, 0.f};\n    for (int t = 0; t < 2; t++) {\n      const int j = lane + 32 * t;\n",
     "    float h[NDL] = {};" + NOTE + "\n    for (int t = 0; t < NDL; t++) {\n      const int j = lane + 32 * t;\n", 1),
    ("    for (int t = 0; t < 2; t++) {\n      const int j = lane + 32 * t;\n      if (j <= i) s.L[TRI(i, j)] = h[t];\n",
     "    for (int t = 0; t < NDL; t++) {\n      const int j = lane + 32 * t;\n      if (j <= i) s.L[TRI(i, j)] = h[t];\n", 1),
)


HOST = (
    ("  for (int i = lane; i < NTRI; i += 32) s.M[i] = g.M[i];\n",
     "  if (lane == 0) s.M = g.M;  // (nv128: M stays in Hand)\n", 1),
)


WPSM_SPLIT = ("                                           size_t smem_pre = sizeof(SimP), size_t smem_post = sizeof(SimN)) {\n",
              "                                           size_t smem_pre = nv128_smem(0), size_t smem_post = nv128_smem(1)) {"
              "  // (nv128 stage 6)\n")
WPSM_DEV = r"""// (nv128 stage 6) k_pre's / k_post's dynamic shared memory: sizeof(SimP) / sizeof(SimN), or, with a cap of
// NV128_PRE_WPSM / NV128_POST_WPSM worlds per SM (> 0; nv128.wpsm), more, so that at most that many are resident
// (the SM's shared memory / cap - the 1 KB the runtime reserves per block; at most 48 KB: no opt-in)
#ifndef NV128_PRE_WPSM
#define NV128_PRE_WPSM 0
#endif
#ifndef NV128_POST_WPSM
#define NV128_POST_WPSM 0
#endif
// (nv128) a per-world state above the 48 KB launch default (SimN at about 120 dofs with 255 contacts) needs the
// kernels' opt-in to more dynamic shared memory (cudaFuncAttributeMaxDynamicSharedMemorySize; at most the device's
// per-block limit, e.g. 96 KB on V100); set once per process and device, before the first launch
static void nv128_optin(int k, size_t bytes) {
  static bool done[2][64] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64 || done[k][dev]) return;
  done[k][dev] = true;
  if (k) {
    cudaFuncSetAttribute(k_post, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
  } else {
    cudaFuncSetAttribute(k_pre, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
#if CV_DEFER
    cudaFuncSetAttribute(k_pre_a, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
#endif
  }
}
static size_t nv128_smem(int k) {
  const size_t base = k ? sizeof(SimN) : sizeof(SimP);
  const int cap = k ? NV128_POST_WPSM : NV128_PRE_WPSM;
  if (base > 48 * 1024) nv128_optin(k, base);  // (a failed opt-in leaves the launch's error to report)
  if (cap <= 0) return base;
  int dev = 0, sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
  size_t s = (size_t)sm / (size_t)cap;
  s = s > 1024 ? (s - 1024) & ~(size_t)127 : 0;
  if (s > 48 * 1024) s = 48 * 1024;
  return s > base ? s : base;
}
"""


def wpsm():
    """$DK_NV128_PRE_WPSM / $DK_NV128_POST_WPSM at source generation (more than 64 dofs): caps on the resident worlds per
    SM of k_pre / k_post through their dynamic shared memory (0 / unset: none, the default)."""
    out = []
    for k in ("PRE", "POST"):
        v = int(config.env.get(f"DK_NV128_{k}_WPSM", "") or 0)
        if v < 0:
            raise ValueError(f"DK_NV128_{k}_WPSM={v}: >= 0")
        out.append(v)
    return tuple(out)


def host(src, m):
    """host.KERNEL (the split forward's k_pre / k_post) with the edits for more than 64 dofs (SimN's M as a pointer into
    Hand; the launches' dynamic shared memory through nv128_smem, wpsm); unchanged for at most 64."""
    if not needed(m):
        return src
    src = _patch.apply(src, HOST + (WPSM_SPLIT + (1,),))
    pre, post = wpsm()
    dev = (f"#define NV128_PRE_WPSM {pre}\n#define NV128_POST_WPSM {post}\n" if pre or post else "") + WPSM_DEV
    a = "static inline cudaError_t dk_forward_split("
    if src.count(a) != 1:
        raise RuntimeError("nv128: dk_forward_split not found once")
    return src.replace(a, dev + a)


def apply(src, m):
    """src (adjoint.cuda_source's text after every other edit, nb64's included) with the edits for more than 64
    dofs; unchanged for at most 64."""
    if not needed(m):
        return src
    assert m.nv <= 128, "nv128: at most 128 dofs (four per lane)"
    if len(SUPPORT_RE.findall(src)) != 1:
        raise RuntimeError("nv128: support_mask not found once")
    src = SUPPORT_RE.sub(lambda mt: (
        f"__device__ __forceinline__ DofMask support_mask({mt.group(1)}) {{{NOTE}\n"
        "  DofMask m = {};\n  for (int i = 0; i < NV; i++)\n"
        "    if ((x >> c_dofbody[i]) & 1u) m.w[i >> 5] |= 1u << (i & 31);\n  return m;\n}\n"), src)
    src = _patch.apply(src, FORWARD)
    src = _dense_swap(src, m.nv)
    a = "  for (int t = 0; t < 2; t++)\n    if (lane + 32 * t < NV) "
    src = _patch.sub(src, a, "  for (int t = 0; t < NDL; t++)  // (nv128)\n    if (lane + 32 * t < NV) ", 2, "rows_jtf's per-dof loops")
    if "__global__ void k_adjoint(" in src:
        if src.count(TRI_START) != 1:
            raise RuntimeError("nv128: tri_solve_packed (two entries per lane) not found once")
        i = src.index(TRI_START)
        j = src.index(TRI_END, i) + len(TRI_END)
        src = src[:i] + tri_solve((m.nv + 31) // 32) + src[j:]
        src = _patch.apply(src, ADJOINT)
        n = len(NLIM_RE.findall(src))
        if n < 2:
            raise RuntimeError(f"nv128: the adjoint's reads of the header's nlim found {n} times, expected >= 2")
        if "void cyp_pre(" in src:
            src = _patch.sub(src, PRE_HDR, PRE_HDR + PRE_NLIM, what="cy_pool's pre pass")
        src = NLIM_RE.sub("s.nlimw", src)
        if _patch.is_on(src, "SURROGATE"):
            src = _patch.apply(src, SURROGATE)
    if re.search(r"\bunsigned long long con_mask\b|\bglo\b.*\bghi\b|acc\[2\]|mv\[k\]", src):
        raise RuntimeError("nv128: a two-dofs-per-lane site left in the text")
    if not sparse(m):
        src = _dense_reuse(src)
        return _copy_swap(src)
    st = storage(m)
    if st["lh"] and _patch.is_on(src, "SURROGATE"):
        raise ValueError("nv128: the contact surrogate rebuilds H from a dense L_H; this model's records hold L_H on the "
                         "closure of P_H: build it with DK_NV128_HCHOL=dense")
    src = apply_sparse(src, m, st)
    done = False
    if hchol() != "dense" and not _patch.is_on(src, "SURROGATE"):
        info = hpattern(m)
        if hsparse(m, src, info):
            src, done = apply_hsparse(src, m, info, st), True
    assert done or not st["lh"], "nv128: L_H on the closure without the sparse Newton factor"
    if not done:
        src = _dense_reuse(src)
    return _copy_swap(src)


def _dense_reuse(src):
    """Reuse the cached dense Cholesky factor s.L in substep_post when no constraint row changed its zone (zsame)."""
    if H_REUSE not in src:
        return src
    rep = ("#if !CHOL_COMPS\n"
           "    if (UNIFORM(zsame && !refact)) {  // (nv128) no row changed its zone in the last step: H and its factor "
           "in s.L are the same\n"
           "      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];\n"
           "      __syncwarp();\n"
           "      chol_resolve_dense(s.L, s.p, lane);\n"
           "    } else\n"
           "#endif\n")
    return _patch.sub(src, H_REUSE, rep, 1, "nv128 dense Newton factor reuse")



from nablaengine.engine.capacity.nv128_sparse import (  # noqa: E402, F401
    HREG_BUDGET, H_REUSE, M_SOLVE, S5_LH, S5_LH_LOAD, S5_LQ, S5_LQ_ADJ,
    _HP_CACHE, _cbase, _chol_loop_emit, _fingerprint, _hpattern, _mk_div, _ptri, _tree_data, _tri,
    apply_hsparse, apply_lq, apply_sparse, clayout, hchol, hpattern, hsparse,
    ktree, lh_compact, lq_compact, perm_chol_loop, perm_solve_loop, s5_header,
    sparse, storage, tlayout, tree, tree_chol_loop, tree_ok, tree_solve_t, tri_mul_rtr_t,
)
