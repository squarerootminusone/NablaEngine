"""The step library's generated source, without JAX: the translation units (library_sources, build_plan), their
variants, the XLA FFI unit's text and the build options that shape them. jax_ffi re-exports every name here."""

import re

import mujoco

from nablaengine import cuda
from nablaengine import engines
from nablaengine.g1_engine import adjoint, kinematics as g1_kin
from nablaengine import config

__all__ = ("VARIANTS", "FWD_VARIANT", "FWD_UNIT", "NONFINITE_QPOS", "NONFINITE_QVEL", "NONFINITE_CTRL",
           "NONFINITE_COT", "NONFINITE_SHIFT", "DIAG", "OVERFLOW_CONTACTS", "OVERFLOW_ROWS", "_ns_dep", "LAST",
           "NSLOT", "MAX_DEVICES", "UPLOAD_ERR_SMEM", "FOREST_FWD_ATTR", "UPLOAD_ERR_FUSED_SMEM", "FUSED_FWD_ATTR",
           "FUSED_READY", "VARIANT_UNIT", "FWD_SHIM", "FFI_UNIT", "FFI_SURROGATE", "surrogate_units", "FFI_TERRAIN",
           "_tag", "_tree_chol_info", "adj_stage_default", "adj_stage", "com_layout", "con_words", "contact_spec",
           "contact_info", "con_width", "LATENCY_VAR", "latency_mode", "PRE2W_VAR", "PRE2W_MINB_VAR", "ADJ2W_VAR",
           "pre2w_mode", "pre2w_minb", "adj2w_mode", "FUSED_VAR", "fused_mode", "fused_check",
           "capacity", "_warn_rows", "library_sources", "_muscle_build", "_act_info", "_gain_tape_words",
           "_iw_tape_words", "_iw_hoist", "_bam_tape_words", "_noslip_pairs", "build_plan", "_anchor_words")  # (re-exported by jax_ffi)

VARIANTS = tuple((kv, n) for kv in (0, 1, 2) for n in (0, 1, 2, 3))
FWD_VARIANT = (0, 3)
FWD_UNIT = "dk_fwd"
NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT = 1, 2, 4, 8
NONFINITE_SHIFT = 16
DIAG = ("fwd_calls", "fwd_worlds", "fwd_unsupported_worlds", "fwd_iteration_limit_worlds", "tape_records",
        "refact_records", "nonconv_records", "singular_records", "bwd_calls", "bwd_rows", "nonfinite_rows",
        "nonfinite_qpos_rows", "nonfinite_qvel_rows", "nonfinite_ctrl_rows", "nonfinite_cotangent_rows",
        "replay_mismatch_worlds", "fwd_contact_overflow_worlds", "fwd_row_overflow_worlds", "noslip_dependent_worlds")
OVERFLOW_CONTACTS, OVERFLOW_ROWS = 4, 16


def _ns_dep():
    """forest_engine.noslip.ADJ_NOSLIP_DEPENDENT (info bit of a world whose noslip adjoint is not valid)."""
    from nablaengine.forest_engine.noslip import ADJ_NOSLIP_DEPENDENT
    return ADJ_NOSLIP_DEPENDENT


LAST = ("worlds", "contacts", "contacts_max", "rows_max")
NSLOT = 16
MAX_DEVICES = 64
UPLOAD_ERR_SMEM = -1
FOREST_FWD_ATTR = ("  if (cudaFuncSetAttribute(k_substep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Sim)) != "
                   "cudaSuccess)\n    (void)cudaGetLastError();  // (the fused forward unavailable: the split one only)")
UPLOAD_ERR_FUSED_SMEM = -2
FUSED_FWD_ATTR = ("  if (cudaFuncSetAttribute(k_substep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Sim)) != "
                  "cudaSuccess) {\n    (void)cudaGetLastError();\n    return @UPLOAD_ERR_FUSED_SMEM@;  // (DK_FOREST_FUSED: "
                  "struct Sim above the device's shared memory per block)\n  }")
FUSED_READY = ("    if (rc == UPLOAD_ERR_SMEM)\n",
               "    if (rc == UPLOAD_ERR_FUSED_SMEM)  // (DK_FOREST_FUSED)\n"
               "      return ffi::Error::Internal(\"nablaengine.jax_ffi: DK_FOREST_FUSED=1: the fused forward's struct Sim \"\n"
               "                                  \"(init()'s info['sizeof_sim'] bytes) exceeds this GPU's shared memory per \"\n"
               "                                  \"block; unset DK_FOREST_FUSED (the split forward)\");\n"
               "    if (rc == UPLOAD_ERR_SMEM)\n")
VARIANT_UNIT = r"""
#include <cuda_runtime.h>
namespace {  // internal linkage: every variant's kernels, device functions and DKC constants are its own
@ENGINE@
// per device: k_adjoint's dynamic shared memory, adj_launch_smem()'s production choice for that GPU (on V100 more
// than sizeof(Adj), so that at most 4 worlds share an SM); 0 until the device's upload
size_t g_adj_smem[@MAX_DEVICES@];
// per device: the CCD replay's workspace (g1_engine.cylccd WS_HEAD), allocated by the upload when the unit has one
unsigned char* g_cy_ws_dev[@MAX_DEVICES@];
}  // namespace

// the packed model constants -> this unit's DKC arrays, and k_adjoint's launch configuration on the current device;
// returns a cudaError_t, or UPLOAD_ERR_SMEM if adj_launch_smem() failed (returned 0)
extern "C" int @PFX@_upload(const float* p, cudaStream_t st) {
@LOAD_CONSTS@
  int dev = -1;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return (int)e;
  if (dev < 0 || dev >= @MAX_DEVICES@) return (int)cudaErrorInvalidDevice;
  const size_t smem = adj_launch_smem();  // also sets k_adjoint's shared-memory opt-in to it
  if (smem == 0) return @UPLOAD_ERR_SMEM@;
  g_adj_smem[dev] = smem;
#ifdef CY_WS_SLOT_BYTES
  if (!g_cy_ws_dev[dev]) {  // one slot per thread k_adjoint can keep resident (launch: 32 threads, smem)
    int nb = 0, nsm = 0;
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_adjoint, 32, smem);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (e != cudaSuccess) return (int)e;
    const int words = nb < 1 ? 1 : nb;  // 32 slots (one block) per 32-bit word
    const unsigned long long slot = (unsigned long long)CY_WS_SLOT_BYTES;
    unsigned char* ws = nullptr;
    unsigned int* used = nullptr;
    e = cudaMalloc((void**)&ws, (size_t)nsm * words * 32 * slot);
    if (e == cudaSuccess) e = cudaMalloc((void**)&used, (size_t)nsm * words * sizeof(unsigned int));
    if (e == cudaSuccess) e = cudaMemset(used, 0, (size_t)nsm * words * sizeof(unsigned int));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_cy_ws, &ws, sizeof(ws));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_cy_ws_used, &used, sizeof(used));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_cy_ws_nsm, &nsm, sizeof(int));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_cy_ws_words, &words, sizeof(int));
    if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_cy_ws_slot, &slot, sizeof(slot));
    if (e != cudaSuccess) return (int)e;
    g_cy_ws_dev[dev] = ws;
  }
#endif
@FWD_ATTR@
  return (int)cudaGetLastError();
}
// ctrl, clamp_soft: the soft clamp's (DK_ADJ_CLAMP_KV=2: the step's ctrl, required, and delta); the other units ignore
// them (their k_adjoint gets nullptr as before and has no delta argument)
extern "C" int @PFX@_adjoint(cudaStream_t st, int nw, int nsub, const float* tape, const float* fric, const float* com,
                           const float* gq_out, const float* gv_out, float* gq_in, float* gv_in, float* gctrl,
                           int* info, const float* ctrl, float clamp_soft) {
  int dev = -1;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return (int)e;
  if (dev < 0 || dev >= @MAX_DEVICES@ || g_adj_smem[dev] == 0)  // ensure_ready() uploads before the first launch
    return (int)cudaErrorInvalidConfiguration;
  if (DK_ADJ_CLAMP_KV == 2 && !ctrl) return (int)cudaErrorInvalidValue;
  (void)clamp_soft;
  k_adjoint<<<nw, 32, g_adj_smem[dev], st>>>(nw, nsub, tape, fric, com, gq_out, gv_out, gq_in, gv_in, gctrl, info,
                                             nullptr, DK_ADJ_CLAMP_KV == 2 ? ctrl : nullptr ADJ_SOFT_ARG(clamp_soft));
  return (int)cudaGetLastError();
}
// the launch on device dev (after its upload): o[0] the dynamic shared memory, o[1] the resident worlds per SM
extern "C" int @PFX@_launch(int dev, long long* o) {
  o[0] = dev >= 0 && dev < @MAX_DEVICES@ ? (long long)g_adj_smem[dev] : 0;
  o[1] = 0;
  if (!o[0]) return 0;
  int old = -1, n = 0;
  cudaGetDevice(&old);
  cudaSetDevice(dev);
  cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_adjoint, 32, (size_t)o[0]);
  cudaSetDevice(old);
  o[1] = n;
  return (int)e;
}
extern "C" void @PFX@_sizes(long long* o) {  // checked by the Python side against tape.py and the model
  o[0] = (long long)sizeof(Sim); o[1] = (long long)sizeof(Adj); o[2] = REC_WORDS; o[3] = NQ; o[4] = NV; o[5] = MAXCON;
  o[6] = DK_ADJ_CLAMP_KV; o[7] = DK_ADJ_NORMAL; o[8] = OFF_FLAGS;
}
@FWD_SHIM@
"""
FWD_SHIM = r"""
// the forward (host.KERNEL, DK_SPLIT): the split kernels with work memory of @PFX@_work_bytes(nw) bytes (the handler's
// scratch memory), or k_substep (none)
extern "C" long long @PFX@_work_bytes(int nw) { return DK_SPLIT ? (long long)dk_work_bytes(nw) : 0; }
extern "C" int @PFX@_forward(cudaStream_t st, int nw, const float* qpos, const float* qvel, const float* warm,
                           const float* ctrl, const float* fric, const float* com, int iterations, int nsub, float* oq,
                           float* ov, float* ow, int* info, float* ocon, float* tape, void* work) {
#if DK_SPLIT
  return (int)dk_forward_split(st, nw, qpos, qvel, warm, ctrl, fric, com, iterations, nsub, oq, ov, ow, info, ocon,
                               tape, work);
#else
  (void)work;
  k_substep<<<nw, 32, sizeof(Sim), st>>>(nw, qpos, qvel, warm, ctrl, fric, com, iterations, nsub, oq, ov, ow, info, ocon,
                                         tape);
  return (int)cudaGetLastError();
#endif
}
// the kinematics outputs of a state (g1_engine.kinematics.KIN_DEVICE), and their VJP (gq_in / gv_in: null, or
// added to the result last)
extern "C" int @PFX@_kinematics(cudaStream_t st, int nw, const float* qpos, const float* qvel, const float* com,
                              float* qn, float* xpos, float* xquat, float* cvel, float* sc) {
  k_kin<<<kin_grid(nw), 32 * KIN_WPB, 0, st>>>(nw, qpos, qvel, com, qn, xpos, xquat, cvel, sc);
  return (int)cudaGetLastError();
}
extern "C" int @PFX@_kinematics_vjp(cudaStream_t st, int nw, const float* qpos, const float* qvel, const float* com,
                                  const float* gqn, const float* gxpos, const float* gxquat, const float* gcvel,
                                  const float* gsc, const float* gq_in, const float* gv_in, float* gq, float* gv) {
  k_kin_vjp<<<kin_grid(nw), 32 * KIN_WPB, 0, st>>>(nw, qpos, qvel, com, gqn, gxpos, gxquat, gcvel, gsc, gq_in, gv_in,
                                                   gq, gv);
  return (int)cudaGetLastError();
}
"""
FFI_UNIT = r"""
#include <cuda_runtime.h>
#include <climits>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;

@DEFINES@
typedef int (*UploadFn)(const float*, cudaStream_t);
typedef int (*AdjointFn)(cudaStream_t, int, int, const float*, const float*, const float*, const float*, const float*,
                         float*, float*, float*, int*, const float*, float);
typedef int (*ForwardFn)(cudaStream_t, int, const float*, const float*, const float*, const float*, const float*,
                         const float*, int, int, float*, float*, float*, int*, float*, float*, void*);
typedef int (*LaunchFn)(int, long long*);
typedef int (*KinFn)(cudaStream_t, int, const float*, const float*, const float*, float*, float*, float*, float*,
                     float*);
typedef int (*KinVjpFn)(cudaStream_t, int, const float*, const float*, const float*, const float*, const float*,
                        const float*, const float*, const float*, const float*, const float*, float*, float*);
@DECLS@

__device__ unsigned long long g_diag[NDIAG];  // the diagnostic counters (jax_ffi.DIAG), zero at module load
// the last forward call's high-water marks (jax_ffi.LAST; EnginePhysics.stats): slot 0 of any batch size, slot s > 0 of
// the batch size g_slot_B[s]; overwritten by every forward call, read without reset
__device__ unsigned g_last[NSLOT][NLAST];

// one counter += the block's sum of v (warp shuffles, then one integer atomic per warp: exact in any order); every
// thread of the block calls it (no early exit before it), so the full-mask shuffle is in converged control flow
__device__ __forceinline__ void diag_add(int k, unsigned v) {
  __syncwarp();
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0 && v) atomicAdd(&g_diag[k], (unsigned long long)v);
}

// after the forward: info (nw, 4) of k_substep, the tape (null for dk_step) for its records' flags
__global__ void k_diag_fwd(int nw, int nsub, int iterations, const int* info, const float* tape) {
  unsigned unsup = 0, lim = 0, refact = 0, nonconv = 0, sing = 0, ocon = 0, orow = 0;
  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {
    unsup += info[4 * w + 3] != 0;
    ocon += (info[4 * w + 3] & OVERFLOW_CONTACTS) != 0; orow += (info[4 * w + 3] & OVERFLOW_ROWS) != 0;
    lim += info[4 * w] >= iterations;
    if (tape)
      for (int k = 0; k < nsub; k++) {
        unsigned f = __float_as_uint(tape[((size_t)w * nsub + k) * REC_WORDS + OFF_FLAGS]);
        refact += (f & TAPE_REFACT) != 0; nonconv += (f & TAPE_NONCONV) != 0; sing += (f & TAPE_SINGULAR) != 0;
      }
  }
  diag_add(D_FWD_UNSUPPORTED_WORLDS, unsup); diag_add(D_FWD_ITERATION_LIMIT_WORLDS, lim);
  diag_add(D_REFACT_RECORDS, refact); diag_add(D_NONCONV_RECORDS, nonconv); diag_add(D_SINGULAR_RECORDS, sing);
  diag_add(D_FWD_CONTACT_OVERFLOW_WORLDS, ocon); diag_add(D_FWD_ROW_OVERFLOW_WORLDS, orow);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&g_diag[D_FWD_CALLS], 1ull); atomicAdd(&g_diag[D_FWD_WORLDS], (unsigned long long)nw);
    if (tape) atomicAdd(&g_diag[D_TAPE_RECORDS], (unsigned long long)nw * nsub);
  }
}

// after the forward, one block: the call's record (worlds, contacts summed over the worlds, contacts and constraint rows
// of the most loaded world; info's counts are the last substep's, as MuJoCo Warp's nacon / nefc after its last step)
// into slot 0 and slot (0 < slot < NSLOT, else only slot 0)
__global__ void k_last_fwd(int nw, const int* info, int slot) {
  __shared__ unsigned sm[3][32];
  unsigned sum = 0, cmax = 0, rmax = 0;
  for (int w = threadIdx.x; w < nw; w += blockDim.x) {
    unsigned c = (unsigned)max(info[4 * w + 1], 0), r = (unsigned)max(info[4 * w + 2], 0);
    sum += c; cmax = max(cmax, c); rmax = max(rmax, r);
  }
  for (int o = 16; o > 0; o >>= 1) {
    sum += __shfl_down_sync(0xffffffffu, sum, o);
    cmax = max(cmax, __shfl_down_sync(0xffffffffu, cmax, o));
    rmax = max(rmax, __shfl_down_sync(0xffffffffu, rmax, o));
  }
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nwarp = blockDim.x >> 5;
  if (lane == 0) { sm[0][wid] = sum; sm[1][wid] = cmax; sm[2][wid] = rmax; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < nwarp; i++) { sum += sm[0][i]; cmax = max(cmax, sm[1][i]); rmax = max(rmax, sm[2][i]); }
    const unsigned rec[NLAST] = {(unsigned)nw, sum, cmax, rmax};
    for (int k = 0; k < NLAST; k++) {
      g_last[0][k] = rec[k];
      if (slot > 0 && slot < NSLOT) g_last[slot][k] = rec[k];
    }
  }
}
__global__ void k_last_read(unsigned* out) {  // (NSLOT, NLAST)
  for (int k = threadIdx.x; k < NSLOT * NLAST; k += blockDim.x) out[k] = g_last[k / NLAST][k % NLAST];
}

__device__ __forceinline__ bool all_finite(const float* x, int n) {
  bool ok = true;
  for (int i = 0; i < n; i++) ok &= isfinite(x[i]);
  return ok;
}
// after the adjoint: per world which gradients (and incoming cotangents) are non-finite, into info's bits 16-19
__global__ void k_diag_bwd(int nw, const float* gq, const float* gv, const float* gu, const float* cq, const float* cv,
                           int* info) {
  unsigned rows = 0, rq = 0, rv = 0, ru = 0, rc = 0, rm = 0, nd = 0;
  for (int w = blockIdx.x * blockDim.x + threadIdx.x; w < nw; w += gridDim.x * blockDim.x) {
    unsigned b = (all_finite(gq + (size_t)w * NQ, NQ) ? 0u : (unsigned)NONFINITE_QPOS)
                 | (all_finite(gv + (size_t)w * NV, NV) ? 0u : (unsigned)NONFINITE_QVEL)
                 | (all_finite(gu + (size_t)w * NU, NU) ? 0u : (unsigned)NONFINITE_CTRL)
                 | (all_finite(cq + (size_t)w * NQ, NQ) && all_finite(cv + (size_t)w * NV, NV) ? 0u
                                                                                                : (unsigned)NONFINITE_COT);
    int f = info[w];
    info[w] = f | (int)(b << NONFINITE_SHIFT);
    rows += (b & 7u) != 0; rq += (b & NONFINITE_QPOS) != 0; rv += (b & NONFINITE_QVEL) != 0;
    ru += (b & NONFINITE_CTRL) != 0; rc += (b & NONFINITE_COT) != 0; rm += (f & ADJ_REPLAY_MISMATCH) != 0;
    nd += (f & ADJ_NOSLIP_DEPENDENT) != 0;  // (forest_engine.noslip: the noslip adjoint's gradient is not valid)
  }
  diag_add(D_NONFINITE_ROWS, rows); diag_add(D_NONFINITE_QPOS_ROWS, rq); diag_add(D_NONFINITE_QVEL_ROWS, rv);
  diag_add(D_NONFINITE_CTRL_ROWS, ru); diag_add(D_NONFINITE_COTANGENT_ROWS, rc);
  diag_add(D_REPLAY_MISMATCH_WORLDS, rm); diag_add(D_NOSLIP_DEPENDENT_WORLDS, nd);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&g_diag[D_BWD_CALLS], 1ull); atomicAdd(&g_diag[D_BWD_ROWS], (unsigned long long)nw);
  }
}
__global__ void k_diag_read(unsigned* out, int reset) {  // (NDIAG, 2) low / high words
  for (int k = threadIdx.x; k < NDIAG; k += blockDim.x) {
    unsigned long long v = g_diag[k];
    out[2 * k] = (unsigned)v; out[2 * k + 1] = (unsigned)(v >> 32);
    if (reset) g_diag[k] = 0ull;
  }
}
static unsigned diag_grid(long long nw) { long long g = (nw + 255) / 256; return (unsigned)(g < 1 ? 1 : g > 160 ? 160 : g); }

static std::vector<float> g_consts;  // the packed model constants (dk_set_constants, once per process)
static std::mutex g_mu;
static bool g_ready[MAX_DEVICES];  // per device: constants uploaded and shared-memory limits set in every unit
static long long g_slot_B[NSLOT];  // the batch size of each last-forward slot > 0 (0: free); under g_mu

extern "C" int dk_set_constants(const float* p, long long n) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (n != NCONST) return 1;
  std::vector<float> c(p, p + n);
  if (!g_consts.empty() && c != g_consts) return 2;  // another model: the units were uploaded with this one
  g_consts.swap(c);
  return 0;
}
extern "C" void dk_sizes(long long* o) {  // variant order of the units (VARIANTS), then their sizes
  for (int v = 0; v < NVARIANT; v++) kSizes[v](o + 9 * v);
}
// per variant (VARIANTS order) k_adjoint's launch on device dev: (dynamic shared memory, resident worlds per SM); zeros
// before the device's first call
extern "C" int dk_launch_info(int dev, long long* o) {
  int rc = 0;
  for (int v = 0; v < NVARIANT; v++) rc |= kLaunch[v](dev, o + 2 * v);
  return rc;
}
extern "C" void dk_last_slots(long long* o) {  // the batch size of each last-forward slot (slot 0: any)
  std::lock_guard<std::mutex> lock(g_mu);
  for (int s = 0; s < NSLOT; s++) o[s] = g_slot_B[s];
}
static int last_slot(long long B) {  // the slot of batch size B (a new one on its first call; 0 when all are taken)
  std::lock_guard<std::mutex> lock(g_mu);
  for (int s = 1; s < NSLOT; s++)
    if (g_slot_B[s] == B) return s;
  for (int s = 1; s < NSLOT; s++)
    if (g_slot_B[s] == 0) { g_slot_B[s] = B; return s; }
  return 0;
}

static ffi::Error cuda_error(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("nablaengine.jax_ffi: ") + what + ": " + cudaGetErrorString(e));
}
// before the first call on a device: every unit's constants, its kernels' dynamic shared-memory limit and k_adjoint's
// launch configuration (adj_launch_smem), on XLA's stream (then synchronized once)
static ffi::Error ensure_ready(cudaStream_t st) {
  int dev = -1;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return cuda_error(e, "cudaGetDevice");
  std::lock_guard<std::mutex> lock(g_mu);
  if (dev < 0 || dev >= MAX_DEVICES) return ffi::Error::Internal("nablaengine.jax_ffi: device ordinal out of range");
  if (g_ready[dev]) return ffi::Error::Success();
  if ((long long)g_consts.size() != NCONST)
    return ffi::Error::Internal("nablaengine.jax_ffi: no model constants (dk_set_constants; use jax_ffi.init())");
  for (int v = 0; v < NVARIANT; v++) {
    int rc = kUpload[v](g_consts.data(), st);
    if (rc == UPLOAD_ERR_SMEM)
      return ffi::Error::Internal("nablaengine.jax_ffi: k_adjoint's launch configuration failed (adj_launch_smem "
                                  "returned 0)");
    if (rc) return cuda_error((cudaError_t)rc, "constant upload");
  }
  e = cudaStreamSynchronize(st);
  if (e != cudaSuccess) return cuda_error(e, "constant upload (synchronize)");
  g_ready[dev] = true;
  return ffi::Error::Success();
}

template <class B> static bool dims_are(const B& b, std::initializer_list<int64_t> want) {  // rank and every dimension
  auto d = b.dimensions();
  if (d.size() != want.size()) return false;
  size_t i = 0;
  for (int64_t n : want)
    if (d[i++] != n) return false;
  return true;
}
static ffi::Error bad(const std::string& m) { return ffi::Error::InvalidArgument("nablaengine.jax_ffi: " + m); }

typedef ffi::Buffer<ffi::F32> BufF;
typedef ffi::Result<ffi::Buffer<ffi::F32>> RetF;
// the kinematics outputs (or their cotangents) of B worlds: qpos_n (B, nq), xpos (B, nbody, 3), xquat (B, nbody,
// 4), cvel (B, nbody, 6), subtree_com (B, nbody, 3)
static bool kin_shapes(int64_t B, const BufF& qn, const BufF& xp, const BufF& xq, const BufF& cv, const BufF& sc) {
  return dims_are(qn, {B, NQ}) && dims_are(xp, {B, NB, 3}) && dims_are(xq, {B, NB, 4}) && dims_are(cv, {B, NB, 6})
         && dims_are(sc, {B, NB, 3});
}
#define KIN_SHAPES "qpos_n (B, nq), xpos (B, nbody, 3), xquat (B, nbody, 4), cvel (B, nbody, 6), subtree_com (B, nbody, 3)"

// outputs con: k_substep's contacts of the last substep (B, MAXCON * 8), not used by the interface (XLA's buffer); tape:
// null for dk_step; scratch: the split forward's work memory (B records of struct Hand, freed when the handler returns,
// in stream order); kin: null, or the five kinematics outputs of the output state (k_kin after the last k_post).
// Every buffer's rank and dimensions are checked before any is read or written
static ffi::Error forward_impl(cudaStream_t st, ffi::ScratchAllocator& scratch, ffi::Buffer<ffi::F32> qpos,
                               ffi::Buffer<ffi::F32> qvel,
                               ffi::Buffer<ffi::F32> warm, ffi::Buffer<ffi::F32> ctrl, ffi::Buffer<ffi::F32> fric,
                               ffi::Buffer<ffi::F32> com, int32_t iterations, int32_t substeps,
                               ffi::Result<ffi::Buffer<ffi::F32>> qo, ffi::Result<ffi::Buffer<ffi::F32>> vo,
                               ffi::Result<ffi::Buffer<ffi::F32>> wo, ffi::Result<ffi::Buffer<ffi::S32>> info,
                               ffi::Result<ffi::Buffer<ffi::F32>> con, ffi::Result<ffi::Buffer<ffi::F32>>* tape,
                               RetF* kin = nullptr) {
  auto d = qpos.dimensions();
  if (d.size() != 2 || d[1] != NQ) return bad("qpos must be (B, nq) float32");
  const int64_t B = d[0];
  if (!dims_are(qvel, {B, NV}) || !dims_are(warm, {B, NV}) || !dims_are(ctrl, {B, NU}) || !dims_are(fric, {B})
      || !dims_are(com, {B, 3}))
    return bad("shapes: qpos (B, nq), qvel (B, nv), warm (B, nv), ctrl (B, nu), friction (B,), com (B, 3)");
  if (substeps < 1 || iterations < 0) return bad("substeps >= 1 and iterations >= 0");
  if (!dims_are(*qo, {B, NQ}) || !dims_are(*vo, {B, NV}) || !dims_are(*wo, {B, NV}) || !dims_are(*info, {B, 4}))
    return bad("outputs: qpos' (B, nq), qvel' (B, nv), warm' (B, nv) float32, info (B, 4) int32");
  if (!dims_are(*con, {B, MAXCON * 8})) return bad("contact output must be (B, MAXCON * 8) float32");
  if (tape && !dims_are(**tape, {B, (int64_t)substeps * REC_WORDS}))
    return bad("tape must be (B, substeps * REC_WORDS) float32");
  if (kin && !kin_shapes(B, *kin[0], *kin[1], *kin[2], *kin[3], *kin[4]))
    return bad("kinematics outputs: " KIN_SHAPES " float32");
  if (B > INT_MAX) return bad("B too large");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  float* tp = tape ? (*tape)->typed_data() : nullptr;
  void* work = nullptr;
  if (const long long wb = kWorkBytes((int)B)) {  // (XLA's scratch allocator takes alignments up to 16)
    std::optional<void*> a = scratch.Allocate((size_t)wb, 16);
    if (!a) return ffi::Error::Internal("nablaengine.jax_ffi: no scratch memory for the forward's work buffer");
    work = *a;
  }
  int rc = kForward(st, (int)B, qpos.typed_data(), qvel.typed_data(), warm.typed_data(), ctrl.typed_data(),
                    fric.typed_data(), com.typed_data(), iterations, substeps, qo->typed_data(), vo->typed_data(),
                    wo->typed_data(), info->typed_data(), con->typed_data(), tp, work);
  if (rc) return cuda_error((cudaError_t)rc, "k_substep launch");
  if (kin) {  // the output state's kinematics (the outputs are complete after the last k_post, in stream order)
    rc = kKin(st, (int)B, qo->typed_data(), vo->typed_data(), com.typed_data(), kin[0]->typed_data(),
              kin[1]->typed_data(), kin[2]->typed_data(), kin[3]->typed_data(), kin[4]->typed_data());
    if (rc) return cuda_error((cudaError_t)rc, "k_kin launch");
  }
  k_diag_fwd<<<diag_grid(B), 256, 0, st>>>((int)B, substeps, iterations, info->typed_data(), tp);
  ffi::Error rd = cuda_error(cudaGetLastError(), "k_diag_fwd launch");
  if (rd.failure()) return rd;
  k_last_fwd<<<1, 1024, 0, st>>>((int)B, info->typed_data(), last_slot(B));
  return cuda_error(cudaGetLastError(), "k_last_fwd launch");
}

static ffi::Error step_impl(cudaStream_t st, ffi::ScratchAllocator scratch, ffi::Buffer<ffi::F32> qpos,
                            ffi::Buffer<ffi::F32> qvel, ffi::Buffer<ffi::F32> warm, ffi::Buffer<ffi::F32> ctrl,
                            ffi::Buffer<ffi::F32> fric, ffi::Buffer<ffi::F32> com, int32_t iterations, int32_t substeps,
                            ffi::Result<ffi::Buffer<ffi::F32>> qo, ffi::Result<ffi::Buffer<ffi::F32>> vo,
                            ffi::Result<ffi::Buffer<ffi::F32>> wo, ffi::Result<ffi::Buffer<ffi::S32>> info,
                            ffi::Result<ffi::Buffer<ffi::F32>> con) {
  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,
                      nullptr);
}

static ffi::Error step_fwd_impl(cudaStream_t st, ffi::ScratchAllocator scratch, ffi::Buffer<ffi::F32> qpos,
                                ffi::Buffer<ffi::F32> qvel, ffi::Buffer<ffi::F32> warm, ffi::Buffer<ffi::F32> ctrl,
                                ffi::Buffer<ffi::F32> fric, ffi::Buffer<ffi::F32> com, int32_t iterations,
                                int32_t substeps,
                                ffi::Result<ffi::Buffer<ffi::F32>> qo, ffi::Result<ffi::Buffer<ffi::F32>> vo,
                                ffi::Result<ffi::Buffer<ffi::F32>> wo, ffi::Result<ffi::Buffer<ffi::S32>> info,
                                ffi::Result<ffi::Buffer<ffi::F32>> con, ffi::Result<ffi::Buffer<ffi::F32>> tape) {
  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,
                      &tape);
}

// dk_step / dk_step_fwd with the output state's kinematics (qpos_n, xpos, xquat, cvel, subtree_com) as five more
// outputs
static ffi::Error step_kin_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,
                                BufF ctrl, BufF fric, BufF com, int32_t iterations, int32_t substeps, RetF qo, RetF vo,
                                RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF con, RetF qn, RetF xp, RetF xq,
                                RetF cv, RetF sc) {
  RetF kin[5] = {qn, xp, xq, cv, sc};
  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,
                      nullptr, kin);
}
static ffi::Error step_fwd_kin_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,
                                    BufF ctrl, BufF fric, BufF com, int32_t iterations, int32_t substeps, RetF qo,
                                    RetF vo, RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF con, RetF tape,
                                    RetF qn, RetF xp, RetF xq, RetF cv, RetF sc) {
  RetF kin[5] = {qn, xp, xq, cv, sc};
  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,
                      &tape, kin);
}

// the step's backward with its kinematics outputs: the output state (qpos', qvel') and the cotangents of qpos_n,
// xpos, xquat, cvel, subtree_com, pulled back onto (qpos', qvel') by k_kin_vjp and added to their cotangents before
// k_adjoint
struct KinBwd {
  const BufF *q1, *v1, *gqn, *gxp, *gxq, *gcv, *gsc;
};

// ctrl: the control step's (B, nu) for clamp_kv 2 (dk_step_bwd_soft), null for 0 / 1 (dk_step_bwd); clamp_soft: 2's
// delta; kin (with scratch): null, or the kinematics outputs' VJP inputs (the combined cotangents in scratch memory)
static ffi::Error bwd_impl(cudaStream_t st, ffi::Buffer<ffi::F32> tape, ffi::Buffer<ffi::F32> fric,
                           ffi::Buffer<ffi::F32> com, const ffi::Buffer<ffi::F32>* ctrl, ffi::Buffer<ffi::F32> gq_out,
                           ffi::Buffer<ffi::F32> gv_out, int32_t substeps, int32_t clamp_kv, int32_t normal,
                           float clamp_soft, ffi::Result<ffi::Buffer<ffi::F32>> gq,
                           ffi::Result<ffi::Buffer<ffi::F32>> gv, ffi::Result<ffi::Buffer<ffi::F32>> gu,
                           ffi::Result<ffi::Buffer<ffi::S32>> info, const KinBwd* kin = nullptr,
                           ffi::ScratchAllocator* scratch = nullptr) {
  auto d = tape.dimensions();
  if (substeps < 1 || d.size() != 2 || d[1] != (int64_t)substeps * REC_WORDS)
    return bad("tape must be (B, substeps * REC_WORDS) float32");
  const int64_t B = d[0];
  if (!dims_are(fric, {B}) || !dims_are(com, {B, 3}) || !dims_are(gq_out, {B, NQ}) || !dims_are(gv_out, {B, NV}))
    return bad("shapes: friction (B,), com (B, 3), g_qpos (B, nq), g_qvel (B, nv)");
  if (ctrl && !dims_are(*ctrl, {B, NU})) return bad("ctrl must be (B, nu) float32");
  if (kin && (!dims_are(*kin->q1, {B, NQ}) || !dims_are(*kin->v1, {B, NV})
              || !kin_shapes(B, *kin->gqn, *kin->gxp, *kin->gxq, *kin->gcv, *kin->gsc)))
    return bad("kinematics: qpos' (B, nq), qvel' (B, nv) and the cotangents of " KIN_SHAPES " float32");
  if (!dims_are(*gq, {B, NQ}) || !dims_are(*gv, {B, NV}) || !dims_are(*gu, {B, NU}) || !dims_are(*info, {B}))
    return bad("outputs: g_qpos (B, nq), g_qvel (B, nv), g_ctrl (B, nu) float32, info (B,) int32");
  if (clamp_kv < 0 || clamp_kv > 2 || normal < 0 || normal > 3) return bad("clamp_kv in {0, 1, 2}, normal in 0..3");
  if ((clamp_kv == 2) != (ctrl != nullptr))
    return bad("clamp_kv 2 (the soft clamp) through dk_step_bwd_soft with ctrl, 0 and 1 through dk_step_bwd");
  if (ctrl && !(clamp_soft >= 0.f && clamp_soft < INFINITY)) return bad("clamp_soft must be finite and >= 0");
  AdjointFn adj = kAdjoint[clamp_kv][normal];
  if (!adj) return bad("this adjoint variant was not built");
  if (B > INT_MAX) return bad("B too large");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  const float *cq = gq_out.typed_data(), *cv = gv_out.typed_data();  // the cotangents of (qpos', qvel')
  if (kin) {  // + the kinematics outputs' pulled back onto (qpos', qvel'), in scratch memory (freed in stream order)
    std::optional<void*> a = scratch->Allocate((size_t)B * (NQ + NV) * sizeof(float), 16);
    if (!a) return ffi::Error::Internal("nablaengine.jax_ffi: no scratch memory for the combined cotangents");
    float* sq = static_cast<float*>(*a);
    float* sv = sq + (size_t)B * NQ;
    int rk = kKinVjp(st, (int)B, kin->q1->typed_data(), kin->v1->typed_data(), com.typed_data(),
                     kin->gqn->typed_data(), kin->gxp->typed_data(), kin->gxq->typed_data(), kin->gcv->typed_data(),
                     kin->gsc->typed_data(), cq, cv, sq, sv);
    if (rk) return cuda_error((cudaError_t)rk, "k_kin_vjp launch");
    cq = sq;
    cv = sv;
  }
  int rc = adj(st, (int)B, substeps, tape.typed_data(), fric.typed_data(), com.typed_data(), cq, cv, gq->typed_data(),
               gv->typed_data(), gu->typed_data(), info->typed_data(), ctrl ? ctrl->typed_data() : nullptr,
               clamp_soft);
  if (rc) return cuda_error((cudaError_t)rc, "k_adjoint launch");
  k_diag_bwd<<<diag_grid(B), 256, 0, st>>>((int)B, gq->typed_data(), gv->typed_data(), gu->typed_data(), cq, cv,
                                            info->typed_data());
  return cuda_error(cudaGetLastError(), "k_diag_bwd launch");
}

static ffi::Error step_bwd_impl(cudaStream_t st, ffi::Buffer<ffi::F32> tape, ffi::Buffer<ffi::F32> fric,
                                ffi::Buffer<ffi::F32> com, ffi::Buffer<ffi::F32> gq_out, ffi::Buffer<ffi::F32> gv_out,
                                int32_t substeps, int32_t clamp_kv, int32_t normal,
                                ffi::Result<ffi::Buffer<ffi::F32>> gq, ffi::Result<ffi::Buffer<ffi::F32>> gv,
                                ffi::Result<ffi::Buffer<ffi::F32>> gu, ffi::Result<ffi::Buffer<ffi::S32>> info) {
  return bwd_impl(st, tape, fric, com, nullptr, gq_out, gv_out, substeps, clamp_kv, normal, 0.f, gq, gv, gu, info);
}

// clamp_kv 2: the soft clamp's backward, with the step's ctrl (B, nu) and delta (attribute clamp_soft, float32)
static ffi::Error step_bwd_soft_impl(cudaStream_t st, ffi::Buffer<ffi::F32> tape, ffi::Buffer<ffi::F32> fric,
                                     ffi::Buffer<ffi::F32> com, ffi::Buffer<ffi::F32> ctrl,
                                     ffi::Buffer<ffi::F32> gq_out, ffi::Buffer<ffi::F32> gv_out, int32_t substeps,
                                     int32_t normal, float clamp_soft, ffi::Result<ffi::Buffer<ffi::F32>> gq,
                                     ffi::Result<ffi::Buffer<ffi::F32>> gv, ffi::Result<ffi::Buffer<ffi::F32>> gu,
                                     ffi::Result<ffi::Buffer<ffi::S32>> info) {
  return bwd_impl(st, tape, fric, com, &ctrl, gq_out, gv_out, substeps, 2, normal, clamp_soft, gq, gv, gu, info);
}

// dk_step_bwd / dk_step_bwd_soft of a step with kinematics outputs: + the output state q1, v1 and the cotangents
// of qpos_n, xpos, xquat, cvel, subtree_com
static ffi::Error step_bwd_kin_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF tape, BufF fric, BufF com,
                                    BufF q1, BufF v1, BufF gq_out, BufF gv_out, BufF gqn, BufF gxp, BufF gxq,
                                    BufF gcv, BufF gsc, int32_t substeps, int32_t clamp_kv, int32_t normal, RetF gq,
                                    RetF gv, RetF gu, ffi::Result<ffi::Buffer<ffi::S32>> info) {
  const KinBwd k{&q1, &v1, &gqn, &gxp, &gxq, &gcv, &gsc};
  return bwd_impl(st, tape, fric, com, nullptr, gq_out, gv_out, substeps, clamp_kv, normal, 0.f, gq, gv, gu, info, &k,
                  &scratch);
}
static ffi::Error step_bwd_soft_kin_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF tape, BufF fric,
                                         BufF com, BufF ctrl, BufF q1, BufF v1, BufF gq_out, BufF gv_out, BufF gqn,
                                         BufF gxp, BufF gxq, BufF gcv, BufF gsc, int32_t substeps, int32_t normal,
                                         float clamp_soft, RetF gq, RetF gv, RetF gu,
                                         ffi::Result<ffi::Buffer<ffi::S32>> info) {
  const KinBwd k{&q1, &v1, &gqn, &gxp, &gxq, &gcv, &gsc};
  return bwd_impl(st, tape, fric, com, &ctrl, gq_out, gv_out, substeps, 2, normal, clamp_soft, gq, gv, gu, info, &k,
                  &scratch);
}

// jax_ffi.kinematics: the kinematics outputs of a state (qpos, qvel, com), and their VJP (the cotangents of the
// five outputs -> of qpos and qvel)
static ffi::Error kin_state_dims(const BufF& qpos, const BufF& qvel, const BufF& com, int64_t* B) {
  auto d = qpos.dimensions();
  if (d.size() != 2 || d[1] != NQ) return bad("qpos must be (B, nq) float32");
  *B = d[0];
  if (!dims_are(qvel, {*B, NV}) || !dims_are(com, {*B, 3})) return bad("shapes: qpos (B, nq), qvel (B, nv), com (B, 3)");
  if (*B > INT_MAX) return bad("B too large");
  return ffi::Error::Success();
}
static ffi::Error kin_impl(cudaStream_t st, BufF qpos, BufF qvel, BufF com, RetF qn, RetF xp, RetF xq, RetF cv,
                           RetF sc) {
  int64_t B = 0;
  ffi::Error e = kin_state_dims(qpos, qvel, com, &B);
  if (e.failure()) return e;
  if (!kin_shapes(B, *qn, *xp, *xq, *cv, *sc)) return bad("outputs: " KIN_SHAPES " float32");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = kKin(st, (int)B, qpos.typed_data(), qvel.typed_data(), com.typed_data(), qn->typed_data(), xp->typed_data(),
                xq->typed_data(), cv->typed_data(), sc->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_kin launch") : ffi::Error::Success();
}
static ffi::Error kin_bwd_impl(cudaStream_t st, BufF qpos, BufF qvel, BufF com, BufF gqn, BufF gxp, BufF gxq, BufF gcv,
                               BufF gsc, RetF gq, RetF gv) {
  int64_t B = 0;
  ffi::Error e = kin_state_dims(qpos, qvel, com, &B);
  if (e.failure()) return e;
  if (!kin_shapes(B, gqn, gxp, gxq, gcv, gsc)) return bad("cotangents: " KIN_SHAPES " float32");
  if (!dims_are(*gq, {B, NQ}) || !dims_are(*gv, {B, NV})) return bad("outputs: g_qpos (B, nq), g_qvel (B, nv) float32");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = kKinVjp(st, (int)B, qpos.typed_data(), qvel.typed_data(), com.typed_data(), gqn.typed_data(),
                   gxp.typed_data(), gxq.typed_data(), gcv.typed_data(), gsc.typed_data(), nullptr, nullptr,
                   gq->typed_data(), gv->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_kin_vjp launch") : ffi::Error::Success();
}

static ffi::Error diag_impl(cudaStream_t st, ffi::RemainingArgs, int32_t reset, ffi::Result<ffi::Buffer<ffi::U32>> out) {
  if (!dims_are(*out, {NDIAG, 2})) return bad("diagnostics output must be (NDIAG, 2) uint32");
  k_diag_read<<<1, 32, 0, st>>>(out->typed_data(), reset);
  return cuda_error(cudaGetLastError(), "k_diag_read launch");
}

static ffi::Error last_impl(cudaStream_t st, ffi::RemainingArgs, ffi::Result<ffi::Buffer<ffi::U32>> out) {
  if (!dims_are(*out, {NSLOT, NLAST})) return bad("last-forward output must be (NSLOT, NLAST) uint32");
  k_last_read<<<1, 64, 0, st>>>(out->typed_data());
  return cuda_error(cudaGetLastError(), "k_last_read launch");
}

#define FWD_BIND(B) B.Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()                        \
    .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()                          \
    .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()                          \
    .Attr<int32_t>("iterations").Attr<int32_t>("substeps")                                                           \
    .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::S32>>() \
    .Ret<ffi::Buffer<ffi::F32>>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStep, step_impl, FWD_BIND(ffi::Ffi::Bind()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepFwd, step_fwd_impl, FWD_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::F32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwd, step_bwd_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
                                  .Attr<int32_t>("substeps").Attr<int32_t>("clamp_kv").Attr<int32_t>("normal")
                                  .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
                                  .Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdSoft, step_bwd_soft_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
                                  .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()
                                  .Attr<int32_t>("substeps").Attr<int32_t>("normal").Attr<float>("clamp_soft")
                                  .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()
                                  .Ret<ffi::Buffer<ffi::S32>>());
#define F32ARG .Arg<ffi::Buffer<ffi::F32>>()
#define F32RET .Ret<ffi::Buffer<ffi::F32>>()
#define KIN5(X) X X X X X  // the five kinematics outputs (or their cotangents)
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepKin, step_kin_impl, FWD_BIND(ffi::Ffi::Bind()) KIN5(F32RET));
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepFwdKin, step_fwd_kin_impl, FWD_BIND(ffi::Ffi::Bind()) F32RET KIN5(F32RET));
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdKin, step_bwd_kin_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG KIN5(F32ARG)
                                  .Attr<int32_t>("substeps").Attr<int32_t>("clamp_kv").Attr<int32_t>("normal")
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdSoftKin, step_bwd_soft_kin_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG KIN5(F32ARG)
                                  .Attr<int32_t>("substeps").Attr<int32_t>("normal").Attr<float>("clamp_soft")
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkKin, kin_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() F32ARG F32ARG F32ARG
                                  KIN5(F32RET));
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkKinBwd, kin_bwd_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() F32ARG F32ARG F32ARG
                                  KIN5(F32ARG) F32RET F32RET);
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkDiag, diag_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs()
                                  .Attr<int32_t>("reset").Ret<ffi::Buffer<ffi::U32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkLast, last_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs()
                                  .Ret<ffi::Buffer<ffi::U32>>());
"""
FFI_SURROGATE = r"""
static ffi::Error sur_check(float cone_mu, float impulse_clip) {
  if (!(cone_mu >= 0.f && cone_mu < INFINITY)) return bad("cone_mu must be finite and >= 0");
  if (!(impulse_clip > 0.f)) return bad("impulse_clip must be > 0 (+inf: off)");
  return ffi::Error::Success();
}
static ffi::Error step_bwd_sur_impl(cudaStream_t st, BufF tape, BufF fric, BufF com, BufF ctrl, BufF gq_out,
                                    BufF gv_out, int32_t substeps, int32_t clamp_kv, int32_t normal, float clamp_soft,
                                    float cone_mu, float impulse_clip, RetF gq, RetF gv, RetF gu,
                                    ffi::Result<ffi::Buffer<ffi::S32>> info) {
  ffi::Error e = sur_check(cone_mu, impulse_clip);
  if (e.failure()) return e;
  return bwd_impl(st, tape, fric, com, clamp_kv == 2 ? &ctrl : nullptr, gq_out, gv_out, substeps, clamp_kv, normal,
                  clamp_soft, gq, gv, gu, info, nullptr, nullptr, cone_mu, impulse_clip);
}
static ffi::Error step_bwd_sur_kin_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF tape, BufF fric, BufF com,
                                        BufF ctrl, BufF q1, BufF v1, BufF gq_out, BufF gv_out, BufF gqn, BufF gxp,
                                        BufF gxq, BufF gcv, BufF gsc, int32_t substeps, int32_t clamp_kv,
                                        int32_t normal, float clamp_soft, float cone_mu, float impulse_clip, RetF gq,
                                        RetF gv, RetF gu, ffi::Result<ffi::Buffer<ffi::S32>> info) {
  ffi::Error e = sur_check(cone_mu, impulse_clip);
  if (e.failure()) return e;
  const KinBwd k{&q1, &v1, &gqn, &gxp, &gxq, &gcv, &gsc};
  return bwd_impl(st, tape, fric, com, clamp_kv == 2 ? &ctrl : nullptr, gq_out, gv_out, substeps, clamp_kv, normal,
                  clamp_soft, gq, gv, gu, info, &k, &scratch, cone_mu, impulse_clip);
}
#define SUR_ATTRS .Attr<int32_t>("substeps").Attr<int32_t>("clamp_kv").Attr<int32_t>("normal") \
                  .Attr<float>("clamp_soft").Attr<float>("cone_mu").Attr<float>("impulse_clip")
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdSur, step_bwd_sur_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG SUR_ATTRS
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdSurKin, step_bwd_sur_kin_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG KIN5(F32ARG) SUR_ATTRS
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>());
"""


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


FFI_TERRAIN = r"""
extern "C" int @FWD@_terrain_rays(cudaStream_t, int, const float*, const float*, float, float*, float*);
static ffi::Error rays_impl(cudaStream_t st, BufF pnt, BufF vec, float maxd, RetF dist, RetF nrm) {
  auto d = pnt.dimensions();
  if (d.size() != 3 || d[2] != 3) return bad("ray origins must be (B, N, 3) float32");
  const int64_t B = d[0], N = d[1];
  if (!dims_are(vec, {B, N, 3}) || !dims_are(*dist, {B, N}) || !dims_are(*nrm, {B, N, 3}))
    return bad("shapes: origins, directions (B, N, 3), distances (B, N), normals (B, N, 3)");
  if (B * N > INT_MAX) return bad("too many rays");
  if (B * N == 0) return ffi::Error::Success();
  int rc = @FWD@_terrain_rays(st, (int)(B * N), pnt.typed_data(), vec.typed_data(), maxd, dist->typed_data(),
                              nrm->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_terrain_rays launch") : ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkTerrainRays, rays_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>() F32ARG F32ARG
                                  .Attr<float>("max_distance") F32RET F32RET);
"""


def _tag(v):
    return f"dk_kv{v[0]}_n{v[1]}"


def _tree_chol_info(E, m):
    if E.forest:
        from nablaengine._optional import FOREST, load
        return load("nablaengine.forest_engine", FOREST, "tree_chol").stages(m)
    return E.step.tree_chol_stages(m)


def adj_stage_default(E):
    """The engine E's (engines.modules) default DK_ADJ_STAGE: its adjoint text's #define."""
    import inspect
    hit = re.search(r"#ifndef DK_ADJ_STAGE\n#define DK_ADJ_STAGE (\d)", inspect.getsource(E.adjoint))
    return int(hit.group(1))


def adj_stage(E, m=None):
    """The adjoint stage a build of engine E gets (info["adj_stage"]): $DK_ADJ_STAGE, else the engine's default
    (adj_stage_default; docs/configuration.md). auto: on the forest engine 2 where model m has no contact pair between
    two moving bodies (this part then differentiates every contact: bitwise the tree factor's gradients), else 3; the G1
    engine's default."""
    v = (config.env.get("DK_ADJ_STAGE") or "").strip()
    if v == "auto":
        if E.forest and m is not None:
            from nablaengine._optional import FOREST, load
            return load("nablaengine.forest_engine", FOREST, "adjoint").auto_stage(m)
        return adj_stage_default(E)
    if v and v not in ("1", "2", "3"):
        raise ValueError(f"DK_ADJ_STAGE={v!r}: 1, 2, 3 or auto")
    return int(v) if v else adj_stage_default(E)


def com_layout(m, terrain=None, params=None):
    """{name: (offset, width)} of the com input's words per world (info["com_layout"]; their sum is
    info["com_words"]): com_offset (0, 3), the COM offset of the COM-offset body (info["com_body"]; none on the forest
    engine by default, the words are then read and ignored); then the engine's extras: fixtures (the forest engine:
    7 words per fixture group, translation and quaternion relative to the exported placement) or objects (a terrain
    build's object slots, nablaengine.terrain); then each per-world parameter field (params.<field>,
    nablaengine.params)."""
    out, o = {"com_offset": (0, 3)}, 3
    if engines.is_forest(m):
        from nablaengine._optional import FOREST, load
        fstep = load("nablaengine.forest_engine", FOREST, "step")
        nfix = fstep.com_words(m) - 3
        if nfix:
            out["fixtures"], o = (3, nfix), 3 + nfix
    if terrain is not None and terrain.com_words() > 3:
        from nablaengine import terrain as _terrain
        nobj = _terrain.OBJ_WORDS * int(terrain.objects)
        out["objects"], o = (o, nobj), o + nobj
        nvel = terrain.com_words() - 3 - nobj - terrain.material_words()
        if nvel:
            out["object_velocity"], o = (o, nvel), o + nvel
        if terrain.material_words():
            out["object_material"], o = (o, terrain.material_words()), o + terrain.material_words()
    if params:
        for f, (off, w) in params.layout(m.nv).items():
            out[f"params.{f}"] = (o + off, w)
    return out


def con_words(m, contact_forces=False):
    """Words per contact of the contact table (info["con_words"]): 12 with the forces (the forest engine's table, or
    the G1 engine's with contact_forces=True: g1_engine.contact_forces), else 8."""
    from nablaengine.g1_engine import contact_forces as _cf
    if isinstance(contact_forces, _cf.Spec):
        return int(contact_forces.con_words)
    if engines.is_forest(m):
        from nablaengine._optional import FOREST, load
        fstep = load("nablaengine.forest_engine", FOREST, "step")
        return int(fstep.CON_WORDS)
    if contact_forces:
        return int(_cf.CON_WORDS)
    return 8


def contact_spec(m, contact_forces=False, foot_wrench=None, contact_frame=False, terrain=None, foot_normal=False):
    """The G1 engine's contact-force options (g1_engine.contact_forces.Spec; None: the build without them) of init()'s
    contact_forces ("last" / True, "substeps"), foot_wrench (True: the G1's ankle-roll links, or body names / ids) and
    contact_frame; terrain: the build's TerrainConfig; foot_normal: the foot contacts' foot and toe-weight words
    (Spec.foot_split; the forest engine with foot_offset). The forest engine's table always has the forces: there the
    plain opt-in (True / "last" without foot_wrench / contact_frame) gives None, the default build byte for byte, and
    the other options a Spec for forest_engine.contact_forces."""
    from nablaengine.g1_engine import contact_forces as _cf
    if isinstance(contact_forces, _cf.Spec):
        return contact_forces
    if engines.is_forest(m):
        if (contact_forces in (False, None, True, "last") and foot_wrench in (None, False) and not contact_frame
                and not foot_normal and not (terrain is not None and contact_forces in (True, "last"))):
            return None
        spec = _cf.as_spec(contact_forces, foot_wrench, contact_frame, terrain is not None, m, bool(foot_normal),
                           bool(foot_normal) and bool(getattr(terrain, "terrain_sand", False)))
        from nablaengine._optional import FOREST, load
        load("nablaengine.forest_engine", FOREST, "contact_forces").check(m, spec)
        return spec
    return _cf.as_spec(contact_forces, foot_wrench, contact_frame, terrain is not None, m, bool(foot_normal))


def contact_info(m, spec):
    """info["contact_forces"]: None, or dict(mode, feet (body ids), foot_bodies (names), frame, terrain, con_layout;
    foot_split: True with foot_normal)."""
    if spec is None:
        return None
    out = dict(mode=spec.mode, feet=list(spec.feet),
               foot_bodies=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.feet],
               frame=spec.frame, terrain=spec.terrain, con_layout={k: list(v) for k, v in spec.layout().items()})
    if spec.foot_split:
        out["foot_split"] = True
    if spec.foot_sand:
        out["foot_sand"] = True
    return out


def con_width(info, substeps):
    """Words per world of forward / step's contact output (contacts=True) for `substeps` substeps."""
    cf, mc, cw = info.get("contact_forces"), int(info["maxcon"]), int(info.get("con_words", 8))
    if not cf:
        return mc * cw
    nf = len(cf["feet"])
    return (int(substeps) if cf["mode"] == "substeps" else 1) * mc * cw + (int(substeps) * nf * 6 + nf if nf else 0)


LATENCY_VAR = "DK_FOREST_LATENCY"


def latency_mode():
    """$DK_FOREST_LATENCY: "1" builds the forest engine's latency mode (small batches: k_pre with two warps per world,
    warp 0 the smooth dynamics, warp 1 the collision; the same bits; forest_engine.host DK_PRE2W), "0" or unset not.
    Part of the build (the forward unit's -D options), so it keys the library cache."""
    v = (config.env.get(LATENCY_VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${LATENCY_VAR}={v!r}: 0 or 1")
    return v == "1"


PRE2W_VAR = "DK_PRE2W"
PRE2W_MINB_VAR = "DK_PRE2W_MINB"
ADJ2W_VAR = "DK_ADJ2W"


def _switch01(var, v):
    v = (v or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${var}={v!r}: 0 or 1")
    return v == "1"


def pre2w_mode():
    """$DK_PRE2W: "1" builds only the forward half of the latency mode (k_pre with two warps per world: warp 0 the
    kinematics and the smooth dynamics, warp 1 the collision, Jacobians and rows; the same bits), with the one-warp
    k_adjoint; "0" or unset not. $DK_FOREST_LATENCY=1 implies it. Part of the build (the forward unit's -D options)."""
    return _switch01(PRE2W_VAR, config.env.get(PRE2W_VAR))


def pre2w_minb():
    """$DK_PRE2W_MINB: n > 0 fits the two-warp k_pre ($DK_PRE2W or $DK_FOREST_LATENCY) to n worlds per SM
    (__launch_bounds__(64, n), forest_engine.host SPLIT_PRE2W_MINB); 0 or unset: no occupancy target (the registers
    the code wants). The worlds per SM a batch needs in one wave: ceil(worlds / SMs), e.g. 8 for 1024 worlds on a
    132-SM H100 / GH200, where n = 8 gives the 128 registers of the one-warp k_pre's sm_90 cap (SPLIT_PRE_MINB 16).
    Register caps do not change the results."""
    v = (config.env.get(PRE2W_MINB_VAR) or "0").strip()
    if not v.isdigit() or int(v) > 32:
        raise ValueError(f"${PRE2W_MINB_VAR}={v!r}: 0 .. 32")
    return int(v)


def adj2w_mode():
    """$DK_ADJ2W: "1" builds only the backward half of the latency mode (k_adjoint with two warps per world: warp 1
    the poses while warp 0 runs the integrator VJP and the two solves; the same bits); $DK_FOREST_LATENCY=1 implies
    it."""
    return _switch01(ADJ2W_VAR, config.env.get(ADJ2W_VAR))


FUSED_VAR = "DK_FOREST_FUSED"


def fused_mode():
    """$DK_FOREST_FUSED: "1" builds the forest engine's FFI forward as the fused kernel k_substep (one launch per
    control step, all substeps with the world's state in shared memory, struct Sim; forest_engine.host DK_SPLIT=0) in
    place of the split forward (k_pre / k_post per substep, dk_forward_split), for small batches; "0" or unset the
    split forward. Not bitwise the split forward's results (float32 rounding). Part of the build (the forward unit's -D
    options), so it keys the library cache; fused_check() lists what it refuses."""
    v = (config.env.get(FUSED_VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${FUSED_VAR}={v!r}: 0 or 1")
    return v == "1"


def fused_check(E, m, noslip_pairs=None):
    """ValueError where $DK_FOREST_FUSED=1 cannot build model m (engine modules E): the tree engine, the latency mode,
    noslip (k_substep does not run the pass), more than 64 dofs (forest_engine.nv128 edits only the split kernels)."""
    what = f"${FUSED_VAR}=1 (the fused forward)"
    if not E.forest:
        raise ValueError(f"{what}: the forest engine only (this model goes to the tree engine; route it with "
                         "nablaengine.engines.prefer_forest or DK_ENGINE=forest, or unset it)")
    if latency_mode() or pre2w_mode() or adj2w_mode():
        raise ValueError(f"{what}: not with ${LATENCY_VAR}=1, ${PRE2W_VAR}=1 or ${ADJ2W_VAR}=1 (the split forward's "
                         "latency mode or its halves); set one of them")
    if int(m.opt.noslip_iterations) > 0 or noslip_pairs is not None:
        raise ValueError(f"{what}: not with noslip (opt.noslip_iterations > 0: the fused forward does not run the "
                         "noslip pass); unset it")
    if m.nv > 64:
        raise ValueError(f"{what}: at most 64 dofs (this model has {m.nv}; forest_engine.nv128 builds the split "
                         "forward only); unset it")


def capacity(m, terrain=None, max_contacts=None, max_rows=None):
    """A build's capacities per world: (max_contacts, max_rows) as the engine generators take them (None: their
    defaults; a terrain build's TerrainConfig.maxcon when max_contacts is None) and the resulting (contacts, rows).
    Raises ValueError where they do not fit the model's engine (step.check_capacity: G1 class 64 contacts, forest
    engine 255; both 1023 rows) or contradict TerrainConfig.maxcon."""
    E = engines.modules(m)
    tmc = terrain.maxcon if terrain is not None and terrain.maxcon else None
    if tmc is not None and max_contacts is not None and int(max_contacts) != int(tmc):
        raise ValueError(f"max_contacts={max_contacts} but the terrain configuration's maxcon={tmc}")
    mc_in = int(max_contacts) if max_contacts is not None else tmc
    mr_in = int(max_rows) if max_rows is not None else None
    if E.forest:
        E.step.check_capacity(m, mc_in, mr_in)
        mc = mc_in or E.step.maxcon(m)
        out = mc_in, mr_in, mc, E.step.nefc(mc, m, mr_in)
    else:
        E.step.check_capacity(m, mc_in, mr_in, None)
        out = mc_in, mr_in, mc_in or E.step.maxcon(m), E.step.nefc(mr_in)
    _warn_rows(m, *out)
    return out


def _warn_rows(m, mc_in, mr_in, mc, nefc):
    from nablaengine.forest_engine import step as fstep
    if mc_in is None and mr_in is None and engines.is_g1_class(m):
        return
    need = fstep.rows_needed(mc, m)
    if nefc < need:
        import warnings
        reserve = fstep.rows_needed(0, m)
        per = (need - reserve) // mc
        warnings.warn(f"constraint rows {nefc} < {need} that {mc} contacts can take ({per} per contact, {reserve} for "
                      f"the dofs): with the dof rows all in use the rows fill at {max(0, nefc - reserve) // per} "
                      "contacts and the rows beyond are dropped (their forces lost; diagnostics: row overflow). "
                      + (f"Raise max_rows to {need} or lower max_contacts" if need <= fstep.MAX_ROWS_BIG else
                         f"The rows stop at {fstep.MAX_ROWS_BIG}: max_contacts <= {(fstep.MAX_ROWS_BIG - reserve) // per} "
                         "keeps every contact's rows"), RuntimeWarning, stacklevel=3)


def library_sources(m, foot_pairs, forward_unit=False, target=None, terrain=None, com_body=None, params=None,
                    max_contacts=None, max_rows=None, motor=None, contact_forces=False, bam=None, surrogate=False,
                    contact_grad=False, noslip_pairs=None, capacity_diag=False):
    """({file name: CUDA source} of the library's translation units, the packed constants, the per-unit -D options).
    forward_unit: the forward and kinematics kernels in a unit of their own, FWD_UNIT.cu (the text of FWD_VARIANT's unit,
    built with other architecture flags: cuda.arch_flags('forward')), every adjoint variant's unit without them. target:
    the build target (default cuda.arch()), whose forward-unit -D options (cuda.unit_defines: the register caps on
    sm_90) the unit with the forward kernels gets. terrain: a nablaengine.terrain.TerrainConfig (a terrain build: every
    unit gets <unit>_set_terrain; the PyTorch interface's library only). com_body: the COM-offset body. params: a
    nablaengine.params.PhysicsParams (per-world parameters in the com rows; none: the text unchanged). max_contacts,
    max_rows: the capacities per world (capacity(); None: the engine's defaults, the text unchanged). motor:
    actuator torque-speed limits (nablaengine.motor.as_motor's argument; None: the text unchanged). contact_forces:
    the contact table with the forces, 12 words per contact (con_words(); the G1 engine's opt-in,
    g1_engine.contact_forces; False: the text unchanged; the forest engine's table always has them). bam: a
    nablaengine.actuators.Bam, the BAM servo model (the tree engine: g1_engine.bam_hooks; the forward entry and the
    FFI handlers dk_step_act / dk_step_fwd_act take the state rows; None: the text unchanged). surrogate: the
    backward-only contact-gradient surrogates (the forest engine: forest_engine.surrogate, surrogate_units; False: the
    text unchanged). contact_grad: the contact output's VJP (the forest engine: forest_engine.contact_vjp, a Spec in
    contact_forces; False: the text unchanged). capacity_diag: the forward's per-world capacity counts in info's words
    4, 5 (the forest engine: forest_engine.capacity_diag, info (B, 6); False: the text unchanged)."""
    from nablaengine.params import as_params
    from nablaengine.g1_engine import world_params
    from nablaengine.motor import as_motor
    params, motor = as_params(params), as_motor(motor)
    E = engines.modules(m)
    if E.forest:
        from nablaengine._optional import FOREST, load
        world_params = load("nablaengine.forest_engine", FOREST, "world_params")
        world_params.check(m, params, foot_pairs, com_body)
        load("nablaengine.forest_engine", FOREST, "actuator_gains").check_build(params, motor, bam)
        body_params = load("nablaengine.forest_engine", FOREST, "body_params")
        body_params.check(m, params, foot_pairs, com_body, terrain, surrogate)
        params = body_params.resolve(m, params, foot_pairs)
        foot_offset = load("nablaengine.forest_engine", FOREST, "foot_offset")
        if foot_offset.active(params):
            from nablaengine import terrain as _tr
            foot_offset.check(m, params, foot_pairs, (terrain, _tr.robot_terrain_geoms(m, foot_pairs, terrain.geoms))
                              if terrain is not None else None, surrogate)
        params = foot_offset.resolve(m, params)
        if "object_size" in params.fields:
            object_size = load("nablaengine.forest_engine", FOREST, "object_size")
            object_size.check(m, params, com_body, terrain)
            params = object_size.resolve(m, params, com_body)
            m = object_size.bound_model(m, params)
    elif ({"object_size", "gravity", "xfrc", "body_inertial", "sole_thickness", "foot_offset", "dof_frictionloss",
           "frictionloss_solref", "frictionloss_solimp", "actuator_kp", "actuator_kv"} & set(params.fields)
          or getattr(params, "invweight0", "model") != "model"):
        bad = [f for f in params.fields if f in ("object_size", "gravity", "xfrc", "body_inertial", "sole_thickness",
                                                 "foot_offset", "dof_frictionloss", "frictionloss_solref",
                                                 "frictionloss_solimp", "actuator_kp", "actuator_kv")]
        bad += [f"invweight0={params.invweight0!r}"] if params.invweight0 != "model" else []
        raise ValueError(f"PhysicsParams {bad}: the forest engine only (this model goes to the G1 engine; route it "
                         "with nablaengine.engines.prefer_forest)")
    fused = fused_mode()
    if fused:
        fused_check(E, m, noslip_pairs)
    adjoint, host, model_hooks, g1_kin, g1_step, g1_tape = E.adjoint, E.host, E.model_hooks, E.kinematics, E.step, E.tape
    ter = None
    cspec = contact_spec(m, contact_forces, terrain=terrain)
    if cspec is not None and cspec.terrain != (terrain is not None):
        raise ValueError("contact_forces: the Spec's terrain flag must match the build")
    if terrain is not None:
        from nablaengine import terrain as _terrain
        if getattr(terrain, "object_velocity", False) and bam is not None:
            raise ValueError("TerrainConfig.object_velocity: not with the BAM servo model")
        if getattr(terrain, "terrain_material", False) and not E.forest:
            raise ValueError("TerrainConfig.terrain_material: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        if getattr(terrain, "terrain_material", False) and bam is not None:
            raise ValueError("TerrainConfig.terrain_material: not with the BAM servo model")
        if getattr(terrain, "terrain_sand", False) and not (E.forest and params and "foot_offset" in params.fields):
            raise ValueError("TerrainConfig.terrain_sand: the forest engine with the foot_offset parameter "
                             "(PhysicsParams((\"foot_offset\", ...)): the sand elements scale its offsets)")
        if getattr(terrain, "object_material", False) and not E.forest:
            raise ValueError("TerrainConfig.object_material: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        if getattr(terrain, "object_material", False) and bam is not None:
            raise ValueError("TerrainConfig.object_material: not with the BAM servo model")
        if getattr(terrain, "object_velocity", False) and not E.forest:
            raise ValueError("TerrainConfig.object_velocity: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        ter = (terrain, _terrain.robot_terrain_geoms(m, foot_pairs, terrain.geoms))
    consts, lays, sizes = (adjoint.engine_constants(m, foot_pairs, com_body, **({"terrain": ter} if ter else {}))
                           if E.forest else adjoint.engine_constants(m, foot_pairs, ter, com_body))
    load = host.loader(lays, sizes)
    load = re.sub(r"cudaMemcpyToSymbol\(([^;]*)\);", r"cudaMemcpyToSymbolAsync(\1, 0, cudaMemcpyHostToDevice, st);", load)
    assert "cudaMemcpyToSymbol(" not in load
    mc_in, mr_in, mc, _ = capacity(m, terrain, max_contacts, max_rows)
    kw = {"params": params} if params else {}
    if mr_in is not None:
        kw["max_rows"] = mr_in
    if motor is not None:
        kw["motor"] = motor
    if bam is not None:
        kw["bam"] = bam
    if surrogate:
        if not E.forest:
            raise ValueError("contact_surrogate: the forest engine only (this model goes to the G1 engine)")
        if terrain is not None and getattr(terrain, "object_material", False):
            raise ValueError("contact_surrogate: not with TerrainConfig.object_material")
        if terrain is not None and terrain.object_velocity:
            raise ValueError("contact_surrogate: not with TerrainConfig.object_velocity (the surrogate's contact VJP "
                             "has no slot velocity)")
        kw["surrogate"] = True
    if noslip_pairs is not None:
        if not E.forest:
            raise ValueError("noslip_pairs: the forest engine only (this model goes to the G1 engine)")
        kw["noslip_pairs"] = noslip_pairs
    if E.forest and params and int(m.opt.noslip_iterations) > 0:
        from nablaengine._optional import FOREST, load as _ld
        _ld("nablaengine.forest_engine", FOREST, "noslip").check_foot(m, params, foot_pairs, noslip_pairs)
    engine = adjoint.cuda_source(m, mc_in, ter, **kw)
    pw_off = (g1_step.com_words(m) if E.forest else 3) + (terrain.com_words() - 3 if terrain is not None else 0)
    assert engine.count("#include <cuda_runtime.h>\n") == 1 and engine.count("#include") == 1, \
        "the engine source may only include cuda_runtime.h (it is wrapped in a namespace)"
    engine = engine.replace("#include <cuda_runtime.h>\n", "")
    host_kernel = host.KERNEL
    if E.forest:
        from nablaengine._optional import FOREST, load as _load
        host_kernel = _load("nablaengine.forest_engine", FOREST, "nv128").host(host_kernel, m)
        host_kernel = _load("nablaengine.forest_engine", FOREST, "margin_convex").host(host_kernel, m)
        host_kernel = _load("nablaengine.forest_engine", FOREST, "defer_cyl").host(host_kernel, m)
    if cspec is not None:
        from nablaengine.g1_engine import contact_forces as _cf
        if E.forest:
            from nablaengine._optional import FOREST, load as _load
            _fcf = _load("nablaengine.forest_engine", FOREST, "contact_forces")
            engine, host_kernel = _fcf.engine(engine, cspec), _fcf.host(host_kernel, cspec)
            if cspec.foot_split:
                if "foot_offset" not in params.fields:
                    raise ValueError("foot_normal: needs the foot_offset parameter in the build (PhysicsParams; its "
                                     "feet, heel / toe line and axis define the split)")
                host_kernel = foot_offset.host_split(host_kernel, **({"sand": True} if cspec.foot_sand else {}))
        else:
            engine, host_kernel = _cf.engine(engine, cspec), _cf.host(host_kernel, cspec)
    _cvjp = None
    if contact_grad:
        if not E.forest:
            raise ValueError("contact_grad: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        from nablaengine._optional import FOREST, load as _load
        _cvjp = _load("nablaengine.forest_engine", FOREST, "contact_vjp")
        _cvjp.check(m, cspec, ter, surrogate, bam)
        engine = _cvjp.engine(engine, cspec, m)
        if cspec.foot_split:
            engine = foot_offset.engine_split(engine)
    act_hooks, act_n = None, None
    if bam is not None:
        from nablaengine._optional import BAM, load as _load_opt
        act_hooks = _load_opt("nablaengine.forest_engine" if E.forest else "nablaengine.g1_engine", BAM, "bam_hooks")
        act_n = m.nv
        host_kernel = act_hooks.host(host_kernel)
    elif E.forest and _muscle_build(m):
        from nablaengine._optional import FOREST, load as _load
        act_hooks, act_n = _load("nablaengine.forest_engine", FOREST, "muscle"), int(m.na)
        host_kernel = act_hooks.host(host_kernel)
    _capd = None
    if capacity_diag:
        if not E.forest:
            raise ValueError("capacity_diag: the forest engine only (this model goes to the G1 engine; "
                             "engines.prefer_forest or DK_ENGINE=forest)")
        from nablaengine._optional import FOREST, load as _load
        _capd = _load("nablaengine.forest_engine", FOREST, "capacity_diag")
        engine = _capd.engine(engine)
    units, defines = {}, {}

    def osz_host(text):
        text = object_size.host(text, engine) if "object_size" in params.fields else text
        return _capd.host(text) if _capd is not None else text

    def unit(v, fwd, pfx):
        src = (VARIANT_UNIT.replace("@FWD_SHIM@", FWD_SHIM if fwd else "")
               .replace("@FWD_ATTR@", (FUSED_FWD_ATTR if fused else FOREST_FWD_ATTR if E.forest else
                                       "  cudaFuncSetAttribute(k_substep, cudaFuncAttributeMaxDynamicSharedMemorySize, "
                                       "(int)sizeof(Sim));") if fwd else "")
               .replace("@PFX@", pfx).replace("@MAX_DEVICES@", str(MAX_DEVICES))
               .replace("@UPLOAD_ERR_SMEM@", str(UPLOAD_ERR_SMEM)).replace("@LOAD_CONSTS@", load)
               .replace("@UPLOAD_ERR_FUSED_SMEM@", str(UPLOAD_ERR_FUSED_SMEM))
               .replace("@ENGINE@", engine + (osz_host(world_params.apply(g1_step.object_hooks(
                                                  host_kernel, g1_step.OBJECT_HOST_HOOKS, ter,
                                                  **({"m": m} if E.forest else {})), m, params, "host", pw_off))
                                              + world_params.apply(model_hooks.apply(g1_step.object_hooks(
                                                  g1_kin.KIN_DEVICE, g1_step.OBJECT_KIN_HOOKS, ter), m, "kinematics"),
                                                  m, params, "kinematics", pw_off)
                                              if fwd else "")))
        if ter is not None:
            src += (f'extern "C" int {pfx}_set_terrain(int dev, const void* p) {{\n'
                    f'  int old = 0;\n  cudaGetDevice(&old);\n  cudaError_t e = cudaSetDevice(dev);\n'
                    f'  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_ter, p, sizeof(TerrainPtrs));\n'
                    + (f'  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_tmat, (const void* const*)p + 8, '
                       f'sizeof(const float*));  // (TerrainConfig.terrain_material: the elements\' materials)\n'
                       if getattr(terrain, "terrain_material", False) or getattr(terrain, "terrain_sand", False)
                       else '')
                    + f'  cudaSetDevice(old);\n  return (int)e;\n}}\n'
                    f'extern "C" int {pfx}_terrain_rays(cudaStream_t st, int n, const float* pnt, const float* vec, '
                    f'float maxd, float* dist, float* nrm) {{\n'
                    f'  if (n > 0) k_terrain_rays<<<(n + 127) / 128, 128, 0, st>>>(n, pnt, vec, maxd, dist, nrm);\n'
                    f'  return (int)cudaGetLastError();\n}}\n')
        units[f"{pfx}.cu"] = src
        defines[f"{pfx}.cu"] = [f"-DDK_ADJ_CLAMP_KV={v[0]}", f"-DDK_ADJ_NORMAL={v[1]}"]
        if config.env.get("DK_ADJ_STAGE") and (E.forest or adj_stage(E, m) != adj_stage_default(E)):
            defines[f"{pfx}.cu"].append(f"-DDK_ADJ_STAGE={adj_stage(E, m)}")

    for v in VARIANTS:
        unit(v, v == FWD_VARIANT and not forward_unit, _tag(v))
    if forward_unit:
        unit(FWD_VARIANT, True, FWD_UNIT)
    fp = FWD_UNIT if forward_unit else _tag(FWD_VARIANT)
    if act_hooks is not None:
        units[f"{fp}.cu"] = act_hooks.fwd_shim(units[f"{fp}.cu"])
        for u in list(units):
            units[u] = act_hooks.adj_unit(units[u])
    defines[f"{fp}.cu"] += cuda.unit_defines("forward", target, defines[f"{fp}.cu"],
                                             forest=E.forest)
    if fused:
        defines[f"{fp}.cu"] += ["-DDK_SPLIT=0"]
    if E.forest and (latency_mode() or pre2w_mode()):
        defines[f"{fp}.cu"] += ["-DDK_PRE2W=1"] + (["-DCV_DEFER=0"] if E.step.has_defer(m) else [])
        if pre2w_minb():
            defines[f"{fp}.cu"] += [f"-DSPLIT_PRE2W_MINB={pre2w_minb()}"]
    if E.forest and (latency_mode() or adj2w_mode()):
        for u in units:
            units[u] = units[u].replace("k_adjoint<<<nw, 32,", "k_adjoint<<<nw, 64,").replace(
                "cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_adjoint, 32,",
                "cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_adjoint, 64,")
            defines[u] = defines.get(u, []) + ["-DDK_ADJ_WARPS=2"]
    from nablaengine.g1_engine.adjoint import with_adj_bounds
    light = E.forest and cuda.forest_adj_light(m)
    for v in VARIANTS:
        u = f"{_tag(v)}.cu"
        caps = cuda.adjoint_defines(target, defines[u], forest=E.forest, light=light)
        caps += cuda.tree_adj_cap_defines(target, defines[u] + caps, forest=E.forest, terrain=ter is not None)
        if caps:
            units[u] = with_adj_bounds(units[u])
            defines[u] += caps
        defines[u] += cuda.capbox_coop_defines(target, units[u], defines[u], forest=E.forest)
    if E.forest:
        for u in units:
            defines.setdefault(u, [])
            defines[u] += cuda.forest_hold_defines(target, units[u], defines[u])
    defs = [f"#define {k} {val}" for k, val in (
        ("NQ", m.nq), ("NV", m.nv), ("NU", m.nu), ("NB", m.nbody), ("MAXCON", mc),
        ("REC_WORDS", g1_tape.rec_words(m, mc, g1_tape.kind(ter), mr_in, **({"motor": True} if motor else {}))
         + (_bam_tape_words(m) if bam is not None else 0) + _gain_tape_words(m, params) + _iw_tape_words(m, params)),
        ("OFF_FLAGS", g1_tape.layout(m)["flags"][0]), ("TAPE_REFACT", f"{g1_tape.FLAG_REFACT}u"),
        ("TAPE_NONCONV", f"{g1_tape.FLAG_NONCONV}u"), ("TAPE_SINGULAR", f"{g1_tape.FLAG_SINGULAR}u"),
        ("ADJ_REPLAY_MISMATCH", adjoint.ADJ_REPLAY_MISMATCH), ("NONFINITE_QPOS", NONFINITE_QPOS),
        ("ADJ_NOSLIP_DEPENDENT", f"{_ns_dep()}u"),
        ("NONFINITE_QVEL", NONFINITE_QVEL), ("NONFINITE_CTRL", NONFINITE_CTRL), ("NONFINITE_COT", NONFINITE_COT),
        ("NONFINITE_SHIFT", NONFINITE_SHIFT), ("NCONST", len(consts)), ("NVARIANT", len(VARIANTS)),
        ("NDIAG", len(DIAG)), ("MAX_DEVICES", MAX_DEVICES), ("NSLOT", NSLOT), ("NLAST", len(LAST)),
        ("UPLOAD_ERR_SMEM", UPLOAD_ERR_SMEM), ("OVERFLOW_CONTACTS", OVERFLOW_CONTACTS),
        ("OVERFLOW_ROWS", OVERFLOW_ROWS))]
    defs += [f"#define D_{name.upper()} {i}" for i, name in enumerate(DIAG)]
    decls = []
    for v in VARIANTS:
        t = _tag(v)
        decls.append(f'extern "C" int {t}_upload(const float*, cudaStream_t);')
        decls.append(f'extern "C" int {t}_adjoint(cudaStream_t, int, int, const float*, const float*, const float*, '
                     f'const float*, const float*, float*, float*, float*, int*, const float*, float);')
        decls.append(f'extern "C" void {t}_sizes(long long*);')
        decls.append(f'extern "C" int {t}_launch(int, long long*);')
    decls.append(f'extern "C" int {fp}_forward(cudaStream_t, int, const float*, const float*, '
                 f'const float*, const float*, const float*, const float*, int, int, float*, float*, float*, int*, '
                 f'float*, float*, void*);')
    decls.append(f'extern "C" long long {fp}_work_bytes(int);')
    decls.append(f'extern "C" int {fp}_kinematics(cudaStream_t, int, const float*, const float*, '
                 f'const float*, float*, float*, float*, float*, float*);')
    decls.append(f'extern "C" int {fp}_kinematics_vjp(cudaStream_t, int, const float*, const float*, '
                 f'const float*, const float*, const float*, const float*, const float*, const float*, const float*, '
                 f'const float*, float*, float*);')
    decls.append(f"static const KinFn kKin = {fp}_kinematics;")
    decls.append(f"static const KinVjpFn kKinVjp = {fp}_kinematics_vjp;")
    upload = [f"{_tag(v)}_upload" for v in VARIANTS]
    if forward_unit:
        t = _tag(FWD_VARIANT)
        decls.append(f'extern "C" int {FWD_UNIT}_upload(const float*, cudaStream_t);')
        decls.append(f"static int {t}_upload_fwd(const float* p, cudaStream_t st) {{ const int rc = {t}_upload(p, st); "
                     f"return rc ? rc : {FWD_UNIT}_upload(p, st); }}")
        upload[VARIANTS.index(FWD_VARIANT)] = f"{t}_upload_fwd"
    decls.append("static const UploadFn kUpload[NVARIANT] = {" + ", ".join(upload) + "};")
    decls.append("typedef void (*SizesFn)(long long*);")
    decls.append("static const SizesFn kSizes[NVARIANT] = {" + ", ".join(f"{_tag(v)}_sizes" for v in VARIANTS) + "};")
    decls.append("static const LaunchFn kLaunch[NVARIANT] = {" + ", ".join(f"{_tag(v)}_launch" for v in VARIANTS)
                 + "};")
    adj = [[f"{_tag((kv, n))}_adjoint" if (kv, n) in VARIANTS else "nullptr" for n in range(4)] for kv in range(3)]
    decls.append("static const AdjointFn kAdjoint[3][4] = {" + ", ".join("{" + ", ".join(r) + "}" for r in adj) + "};")
    decls.append(f"static const ForwardFn kForward = {fp}_forward;")
    decls.append(f"static long long (*const kWorkBytes)(int) = {fp}_work_bytes;")
    units["dk_ffi.cu"] = FFI_UNIT.replace("@DEFINES@", "\n".join(defs)).replace("@DECLS@", "\n".join(decls))
    if fused:
        assert units["dk_ffi.cu"].count(FUSED_READY[0]) == 1
        units["dk_ffi.cu"] = units["dk_ffi.cu"].replace(
            *FUSED_READY).replace("#define UPLOAD_ERR_SMEM ", f"#define UPLOAD_ERR_FUSED_SMEM {UPLOAD_ERR_FUSED_SMEM}\n"
                                  "#define UPLOAD_ERR_SMEM ", 1)
    if act_hooks is not None:
        units["dk_ffi.cu"] = act_hooks.ffi(units["dk_ffi.cu"], act_n)
    if ter is not None:
        units["dk_ffi.cu"] += FFI_TERRAIN.replace("@FWD@", fp)
    if cspec is not None:
        units["dk_ffi.cu"] = _cf.ffi(units["dk_ffi.cu"], cspec)
    elif con_words(m, contact_forces) != 8:
        u = units["dk_ffi.cu"]
        assert u.count("MAXCON * 8") >= 2
        units["dk_ffi.cu"] = u.replace("MAXCON * 8", f"MAXCON * {con_words(m, contact_forces)}")
    nov = terrain.velocity_words() + terrain.material_words() if terrain is not None else 0
    if params or nov:
        u, gw = units["dk_ffi.cu"], m.nu + (params.width(m.nv) + 1 if params else 0) + nov
        assert u.count("dims_are(*gu, {B, NU})") == 1 and u.count("all_finite(gu + (size_t)w * NU, NU)") == 1
        units["dk_ffi.cu"] = (u.replace("dims_are(*gu, {B, NU})", f"dims_are(*gu, {{B, {gw}}})")
                              .replace("all_finite(gu + (size_t)w * NU, NU)", f"all_finite(gu + (size_t)w * {gw}, {gw})"))
    if (ter is not None and terrain.objects) or params or (E.forest and g1_step.com_words(m) != 3):
        cw = pw_off + params.width(m.nv)
        u = units["dk_ffi.cu"]
        assert u.count("dims_are(com, {B, 3})") == 2 and u.count("dims_are(com, {*B, 3})") == 1
        u = u.replace("dims_are(com, {B, 3})", f"dims_are(com, {{B, {cw}}})").replace("dims_are(com, {*B, 3})", f"dims_are(com, {{*B, {cw}}})")
        units["dk_ffi.cu"] = u
    if surrogate:
        surrogate_units(units)
    if _cvjp is not None:
        _cvjp.units(units, cspec, len(VARIANTS))
    if _capd is not None:
        units["dk_ffi.cu"] = _capd.ffi(units["dk_ffi.cu"])
    if E.forest and any("#define CY_POOL 1" in u for u in units.values()):  # ($DK_CY_POOL=1: contact_coop cy_pool)
        from nablaengine.forest_engine import contact_coop as _cc
        for u in list(units):
            if u != "dk_ffi.cu" and (_cc.LAUNCH in units[u] or _cc.LAUNCH.replace("<<<nw, 32,", "<<<nw, 64,") in units[u]):
                units[u] = _cc.pool_unit(units[u])
        units["dk_ffi.cu"] += _cc.FFI_POOL
    if E.forest and _iw_hoist(m, params):  # ($DK_IW_HOIST=1: the parameter-cotangent flag in substeps' bit 16)
        if fused:
            raise ValueError("DK_IW_HOIST=1 needs the split forward (k_iw writes the tape); unset DK_FOREST_FUSED")
        units["dk_ffi.cu"] = body_params.hoist_ffi(units["dk_ffi.cu"])
    from nablaengine import ffi_cmdbuf
    if ffi_cmdbuf.enabled():  # ($DK_FFI_CMDBUF=1: handlers XLA may record into CUDA graphs)
        units["dk_ffi.cu"] = ffi_cmdbuf.ffi_unit(units["dk_ffi.cu"])
    defines["dk_ffi.cu"] = []
    return units, consts, defines


def _muscle_build(m):
    try:
        from nablaengine.forest_engine import muscle
    except ImportError:
        return False
    return muscle.applies(m)


def _act_info(m, bam):
    if bam is None:
        if engines.is_forest(m) and _muscle_build(m):
            return dict(act_words=int(m.na), act_layout="mujoco_act", bam=None)
        return dict(act_words=0, act_layout=None, bam=None)
    from nablaengine._optional import BAM, load
    _bam = load("nablaengine.actuators", BAM, "bam")
    return dict(act_words=_bam.act_words(m.nv), act_layout=_bam.layout(m.nv),
                bam=dict(key=bam.key(), **{k: v for k, v in _bam.servo(bam).items()}))


def _gain_tape_words(m, params):
    if not (params and "actuator_kp" in params.fields):
        return 0
    from nablaengine._optional import FOREST, load as _load
    return _load("nablaengine.forest_engine", FOREST, "actuator_gains").tape_words(m, params)


def _iw_tape_words(m, params):
    if not params or not engines.is_forest(m):
        return 0
    from nablaengine._optional import FOREST, load as _load
    return _load("nablaengine.forest_engine", FOREST, "body_params").iw_tape_words(m, params)


def _iw_hoist(m, params):
    return _iw_tape_words(m, params) > 0


def _bam_tape_words(m):
    from nablaengine._optional import BAM, load
    _bam = load("nablaengine.actuators", BAM, "bam")
    return _bam.tape_words(m.nv)


def _noslip_pairs(m, foot_pairs, spec):
    if spec is None:
        return None
    from nablaengine._optional import FOREST, load
    return load("nablaengine.forest_engine", FOREST, "noslip").resolve_pairs(m, spec)


def build_plan(m, foot_pairs, arch, terrain=None, com_body=None, params=None, max_contacts=None, max_rows=None,
               motor=None, contact_forces=False, bam=None, surrogate=False, contact_grad=False, noslip_pairs=None,
               capacity_diag=False):
    """How init() builds the library for build target arch: dict(units, consts, defines (library_sources), unit_arch
    ({unit: architecture flags} where they are not -arch=<arch>: every unit on sm_120 by default, the forward unit only
    with $DK_SM120_FRONTEND=split; cuda.arch_flags), arch_flags (forward, adjoint), split (the forward / kinematics
    kernels in a unit of their own, FWD_UNIT), forward_unit (the prefix of the forward / kinematics entries),
    forward_defines (the -D options the forward unit gets for the target: cuda.unit_defines)). Also the build plan of
    scripts/identity_gate.py."""
    fwd_flags = cuda.arch_flags("forward", arch)
    adj_flags = cuda.arch_flags(None, arch)
    split = fwd_flags != adj_flags
    cap = {k: v for k, v in (("max_contacts", max_contacts), ("max_rows", max_rows), ("motor", motor))
           if v is not None}
    if contact_forces:
        cap["contact_forces"] = contact_forces
    if bam is not None:
        cap["bam"] = bam
    if surrogate:
        cap["surrogate"] = True
    if contact_grad:
        cap["contact_grad"] = True
    if noslip_pairs is not None:
        cap["noslip_pairs"] = noslip_pairs
    if capacity_diag:
        cap["capacity_diag"] = True
    from nablaengine.forest_engine import fp64 as _fp64
    import contextlib
    with (_fp64.wide_numpy() if _fp64.enabled() else contextlib.nullcontext()):
        units, consts, defines = library_sources(m, foot_pairs, forward_unit=split, target=arch, terrain=terrain,
                                                  com_body=com_body, **({"params": params} if params else {}), **cap)
    fu = FWD_UNIT if split else _tag(FWD_VARIANT)
    fwd_defines = [d for d in defines[f"{fu}.cu"]
                   if not d.startswith(("-DDK_ADJ_CLAMP_KV=", "-DDK_ADJ_NORMAL="))]
    unit_arch = {n: f for n, f in ((n, fwd_flags if split and n == f"{FWD_UNIT}.cu" else adj_flags) for n in units)
                 if f != [f"-arch={arch}"]}
    return dict(units=units, consts=consts, defines=defines, unit_arch=unit_arch,
                arch_flags=dict(forward=fwd_flags, adjoint=adj_flags), split=split, forward_unit=fu,
                forward_defines=fwd_defines)


def _anchor_words(maxcon):
    """The friction anchors' table in the warm buffer (forest_engine.anchor, DK_ANCHOR): words per world, 0 when off."""
    from nablaengine.forest_engine import anchor as _anchor
    return _anchor.words(maxcon) if _anchor.enabled() else 0
