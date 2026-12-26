"""CUDA FFI shim templates, diagnostic kernel source, and variant/flag constants."""
from nablaengine.codegen.text import cuh as _cuh

VARIANTS = tuple((kv, n) for kv in (0, 1, 2) for n in (0, 1, 2, 3))
FWD_VARIANT = (1, 3)   # the interface's default (clamp_kv, normal); its unit also holds the forward (no forward unit)
FWD_UNIT = "dk_fwd"
NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT = 1, 2, 4, 8
NONFINITE_SHIFT = 16
DIAG = ("fwd_calls", "fwd_worlds", "fwd_unsupported_worlds", "fwd_iteration_limit_worlds", "tape_records",
        "refact_records", "nonconv_records", "singular_records", "bwd_calls", "bwd_rows", "nonfinite_rows",
        "nonfinite_qpos_rows", "nonfinite_qvel_rows", "nonfinite_ctrl_rows", "nonfinite_cotangent_rows",
        "replay_mismatch_worlds", "fwd_contact_overflow_worlds", "fwd_row_overflow_worlds", "noslip_dependent_worlds")
OVERFLOW_CONTACTS, OVERFLOW_ROWS = 4, 16
LAST = ("worlds", "contacts", "contacts_max", "rows_max")
NSLOT = 16
MAX_DEVICES = 64
UPLOAD_ERR_SMEM = -1
FOREST_FWD_ATTR = ("  if (cudaFuncSetAttribute(k_substep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Sim)) != "
                   "cudaSuccess)\n    (void)cudaGetLastError();  // (the fused forward unavailable: the split one only)")


def _ns_dep():
    """forest_engine.noslip.ADJ_NOSLIP_DEPENDENT (info bit of a world whose noslip adjoint is not valid)."""
    from nablaengine.contact.friction.noslip import ADJ_NOSLIP_DEPENDENT
    return ADJ_NOSLIP_DEPENDENT


# one counter += the block's sum of v (warp shuffles, then one integer atomic per warp: exact in any order)
def diag_kernels_source(prefix="k_diag", param_ptr=False, between=""):
    """Generate the shared forward/backward diagnostic CUDA kernels for jax_ffi (g_diag) and torch_ffi (param d)."""
    dp = "unsigned long long* d, " if param_ptr else ""
    da = "d, " if param_ptr else ""
    arr = "d" if param_ptr else "g_diag"
    return (
        f"__device__ __forceinline__ void diag_add({dp}int k, unsigned v) {{\n"
        f"  __syncwarp();\n"
        f"  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n"
        f"  if ((threadIdx.x & 31) == 0 && v) atomicAdd(&{arr}[k], (unsigned long long)v);\n"
        f"}}\n"
        f"__global__ void {prefix}_fwd({dp}int nw, int nsub, int iterations, const int* info, const float* tape) {{\n"
        f"  unsigned unsup = 0, lim = 0, refact = 0, nonconv = 0, sing = 0, ocon = 0, orow = 0;\n"
        f"  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {{\n"
        f"#if FEAT_CAPACITY_DIAG\n"
        f"    unsup += info[6 * w + 3] != 0;\n"
        f"    ocon += (info[6 * w + 3] & OVERFLOW_CONTACTS) != 0; orow += (info[6 * w + 3] & OVERFLOW_ROWS) != 0;\n"
        f"    lim += info[6 * w] >= iterations;\n"
        f"#else\n"
        f"    unsup += info[4 * w + 3] != 0;\n"
        f"    ocon += (info[4 * w + 3] & OVERFLOW_CONTACTS) != 0; orow += (info[4 * w + 3] & OVERFLOW_ROWS) != 0;\n"
        f"    lim += info[4 * w] >= iterations;\n"
        f"#endif\n"
        f"    if (tape)\n"
        f"      for (int k = 0; k < nsub; k++) {{\n"
        f"        unsigned f = __float_as_uint(tape[((size_t)w * nsub + k) * REC_WORDS + OFF_FLAGS]);\n"
        f"        refact += (f & TAPE_REFACT) != 0; nonconv += (f & TAPE_NONCONV) != 0; sing += (f & TAPE_SINGULAR) != 0;\n"
        f"      }}\n"
        f"  }}\n"
        f"  diag_add({da}D_FWD_UNSUPPORTED_WORLDS, unsup); diag_add({da}D_FWD_ITERATION_LIMIT_WORLDS, lim);\n"
        f"  diag_add({da}D_REFACT_RECORDS, refact); diag_add({da}D_NONCONV_RECORDS, nonconv);\n"
        f"  diag_add({da}D_SINGULAR_RECORDS, sing);\n"
        f"  diag_add({da}D_FWD_CONTACT_OVERFLOW_WORLDS, ocon); diag_add({da}D_FWD_ROW_OVERFLOW_WORLDS, orow);\n"
        f"  if (blockIdx.x == 0 && threadIdx.x == 0) {{\n"
        f"    atomicAdd(&{arr}[D_FWD_CALLS], 1ull); atomicAdd(&{arr}[D_FWD_WORLDS], (unsigned long long)nw);\n"
        f"    if (tape) atomicAdd(&{arr}[D_TAPE_RECORDS], (unsigned long long)nw * nsub);\n"
        f"  }}\n"
        f"}}\n"
        + between
        + "__device__ __forceinline__ bool all_finite(const float* x, int n, int lane) {  // (the warp's lanes share x)\n"
        "  bool ok = true;\n"
        "  for (int i = lane; i < n; i += 32) ok &= isfinite(x[i]);\n"
        "  return __all_sync(0xffffffffu, ok);\n"
        "}\n"
        f"__global__ void {prefix}_bwd({dp}int nw, const float* gq, const float* gv, const float* gu,\n"
        f"                            const float* cq, const float* cv, int* info) {{\n"
        f"  unsigned rows = 0, rq = 0, rv = 0, ru = 0, rc = 0, rm = 0, nd = 0;\n"
        f"  const int lane = threadIdx.x & 31;  // one warp per world\n"
        f"  for (int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; w < nw; w += (gridDim.x * blockDim.x) >> 5) {{\n"
        f"    unsigned b = (all_finite(gq + (size_t)w * NQ, NQ, lane) ? 0u : (unsigned)NONFINITE_QPOS)\n"
        f"                 | (all_finite(gv + (size_t)w * NV, NV, lane) ? 0u : (unsigned)NONFINITE_QVEL)\n"
        f"                 | (all_finite(gu + (size_t)w * NU, NU, lane) ? 0u : (unsigned)NONFINITE_CTRL)\n"
        f"                 | (all_finite(cq + (size_t)w * NQ, NQ, lane) && all_finite(cv + (size_t)w * NV, NV, lane) ? 0u\n"
        f"                                                                                                : (unsigned)NONFINITE_COT);\n"
        f"    if (lane) continue;\n"
        f"    int f = info[w];\n"
        f"    info[w] = f | (int)(b << NONFINITE_SHIFT);\n"
        f"    rows += (b & 7u) != 0; rq += (b & NONFINITE_QPOS) != 0; rv += (b & NONFINITE_QVEL) != 0;\n"
        f"    ru += (b & NONFINITE_CTRL) != 0; rc += (b & NONFINITE_COT) != 0; rm += (f & ADJ_REPLAY_MISMATCH) != 0;\n"
        f"    nd += (f & ADJ_NOSLIP_DEPENDENT) != 0;  // (forest_engine.noslip: the noslip adjoint's gradient is not valid)\n"
        f"  }}\n"
        f"  diag_add({da}D_NONFINITE_ROWS, rows); diag_add({da}D_NONFINITE_QPOS_ROWS, rq); diag_add({da}D_NONFINITE_QVEL_ROWS, rv);\n"
        f"  diag_add({da}D_NONFINITE_CTRL_ROWS, ru); diag_add({da}D_NONFINITE_COTANGENT_ROWS, rc);\n"
        f"  diag_add({da}D_REPLAY_MISMATCH_WORLDS, rm); diag_add({da}D_NOSLIP_DEPENDENT_WORLDS, nd);\n"
        f"  if (blockIdx.x == 0 && threadIdx.x == 0) {{\n"
        f"    atomicAdd(&{arr}[D_BWD_CALLS], 1ull); atomicAdd(&{arr}[D_BWD_ROWS], (unsigned long long)nw);\n"
        f"  }}\n"
        f"}}\n"
    )


_cu = _cuh.here(__file__)

VARIANT_UNIT = _cu.section("ffi_shims.cuh", "variant_unit")
FWD_SHIM = _cu.section("ffi_shims.cuh", "fwd_shim")
FFI_UNIT = (
    _cu.section("ffi_shims.cuh", "ffi_head")
    + diag_kernels_source(prefix="k_diag", param_ptr=False, between=_cu.section("ffi_shims.cuh", "ffi_last_fwd"))
    + _cu.section("ffi_shims.cuh", "ffi_body")
)
FFI_SURROGATE = _cu.section("ffi_shims.cuh", "ffi_surrogate")
FFI_TERRAIN = _cu.section("ffi_shims.cuh", "ffi_terrain")


def surrogate_units(units, ffi_unit="dk_ffi.cu"):
    """A contact_surrogate build's edits of the library's units (in place): every variant unit's <unit>_adjoint takes
    cone_mu, impulse_clip after clamp_soft and passes them to k_adjoint; the FFI unit's declarations, bwd_impl (the
    existing handlers pass the surrogates off) and the handlers FFI_SURROGATE (absent: the PyTorch library)."""
    sig = "int* info, const float* ctrl, float clamp_soft) {"
    for u in list(units):
        t = units[u]
        if sig in t:
            assert t.count(sig) == 1 and t.count("ADJ_SOFT_ARG(clamp_soft));") == 1
            units[u] = (t.replace(sig, "int* info, const float* ctrl, float clamp_soft, float cone_mu, float impulse_clip) {")
                        .replace("ADJ_SOFT_ARG(clamp_soft));", "ADJ_SOFT_ARG(clamp_soft), cone_mu, impulse_clip);"))
    if ffi_unit in units:
        t = units[ffi_unit]
        n = t.count("int*, const float*, float);")
        assert n == 1 + len(VARIANTS), n
        t = t.replace("int*, const float*, float);", "int*, const float*, float, float, float);")
        a = "ffi::ScratchAllocator* scratch = nullptr) {"
        b = "               clamp_soft);\n  if (rc) return cuda_error((cudaError_t)rc, \"k_adjoint launch\");"
        assert t.count(a) == 1 and t.count(b) == 1
        t = t.replace(a, "ffi::ScratchAllocator* scratch = nullptr, float cone_mu = 0.f,\n"
                         "                           float impulse_clip = INFINITY) {  // (the surrogates: off)")
        t = t.replace(b, b.replace("clamp_soft);", "clamp_soft, cone_mu, impulse_clip);"))
        units[ffi_unit] = t + FFI_SURROGATE
