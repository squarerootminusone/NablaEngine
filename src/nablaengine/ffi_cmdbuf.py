"""$DK_FFI_CMDBUF=1: FFI handlers that XLA may record into its command buffers (CUDA graphs).

XLA records an FFI custom call into a command buffer (--xla_gpu_enable_command_buffer=...,+CUSTOM_CALL; with +WHILE a
whole while-loop body) only when the handler declares xla::ffi::Traits::kCmdBufferCompatible. The handler then runs
under stream capture, once per new set of buffer addresses, and the captured kernels are replayed. What that needs here:

- No host synchronization under capture: the per-device constant upload (ensure_ready: cudaMemcpyToSymbolAsync +
  cudaStreamSynchronize) runs eagerly in dk_prepare(device), which jax_ffi.init() calls for every JAX GPU device;
  a handler that finds its device unprepared while its stream is capturing fails with a message instead of breaking
  the capture.
- No runtime device allocations: the split forward's work memory (dk_forward_split: B records of struct Hand and the
  deferred CCD queue) comes from one more result buffer of the forward handlers (uint8, dk_cmdbuf_work_bytes(B)
  bytes, allocated by XLA and dropped by jax_ffi.forward) instead of the FFI scratch allocator, whose memory is freed
  when the handler returns and so may belong to another buffer when the graph is replayed.
- Host-side state per call: last_slot(B) (the last-forward slot of batch size B) is a pure function of B after the
  first call, so the slot baked into a captured k_last_fwd stays right; the diagnostics are device counters.

The handlers marked: dk_step, dk_step_fwd, dk_step_bwd, dk_step_bwd_soft, dk_kin, dk_kin_bwd, dk_diag, dk_last. The
*_kin step handlers (G1 engine kinematics outputs), the BAM / muscle, contact-gradient and surrogate handlers keep
the scratch allocator and stay unmarked (XLA runs them as ordinary thunks). Kernels, launch order and arguments are
the default build's: results are bitwise the same. Part of the build (the FFI unit's text), so it keys the library
cache."""

from nablaengine import _patch
from nablaengine import config

VAR = "DK_FFI_CMDBUF"
TRAITS = ", {ffi::Traits::kCmdBufferCompatible}"
MARKED = ("DkStepBwd", "DkStepBwdSoft", "DkKin", "DkKinBwd", "DkDiag", "DkLast")


def enabled(bam=None, *, act=False):
    """$DK_FFI_CMDBUF (default 1); unset in a build with friction anchors (DK_ANCHOR): 0, since anchor builds broke
    under command buffers (19 Dec 2026, not yet diagnosed), and in a build with BAM or muscle actuators, whose
    handlers have their own signature."""
    v = (config.env.get(VAR) or "").strip()
    if v not in ("", "0", "1"):
        raise ValueError(f"${VAR}={v!r}: 0 or 1")
    has_act = bam is not None or bool(act)
    if v == "1" and has_act:
        raise ValueError(f"${VAR}=1: not with BAM or muscle actuators")
    if v:
        return v == "1"
    if has_act:
        return False
    from nablaengine.forest_engine.features import anchor
    return not anchor.enabled()


READY_OLD = """  if (g_ready[dev]) return ffi::Error::Success();
  if ((long long)g_consts.size() != NCONST)"""
READY_NEW = """  if (g_ready[dev]) return ffi::Error::Success();
  {  // (DK_FFI_CMDBUF: no upload and synchronization under graph capture; dk_prepare() does it eagerly at init)
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone)
      return ffi::Error::Internal("nablaengine.jax_ffi: DK_FFI_CMDBUF=1: first engine call on a device inside a CUDA "
                                  "graph capture; jax_ffi.init() prepares every JAX GPU device (dk_prepare)");
  }
  if ((long long)g_consts.size() != NCONST)"""

WORK_OLD = """  if (const long long wb = kWorkBytes((int)B)) {  // (XLA's scratch allocator takes alignments up to 16)
    std::optional<void*> a = scratch.Allocate((size_t)wb, 16);
    if (!a) return ffi::Error::Internal("nablaengine.jax_ffi: no scratch memory for the forward's work buffer");
    work = *a;
  }"""
WORK_NEW = """  if (const long long wb = kWorkBytes((int)B)) {  // (DK_FFI_CMDBUF: XLA's result buffer wk, not scratch memory;
    if (wk) {                                       // the unmarked *_kin handlers keep the scratch allocator)
      if ((long long)(*wk)->element_count() < wb) return bad("the work output is smaller than dk_cmdbuf_work_bytes(B)");
      work = (*wk)->typed_data();
    } else {
      std::optional<void*> a = scratch.Allocate((size_t)wb, 16);
      if (!a) return ffi::Error::Internal("nablaengine.jax_ffi: no scratch memory for the forward's work buffer");
      work = *a;
    }
  }"""

SIG_OLD = """                               ffi::Result<ffi::Buffer<ffi::F32>> con, ffi::Result<ffi::Buffer<ffi::F32>>* tape,
                               RetF* kin = nullptr) {"""
SIG_NEW = """                               ffi::Result<ffi::Buffer<ffi::F32>> con, ffi::Result<ffi::Buffer<ffi::F32>>* tape,
                               RetF* kin = nullptr, ffi::Result<ffi::Buffer<ffi::U8>>* wk = nullptr) {"""

HANDLERS_OLD = """XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStep, step_impl, FWD_BIND(ffi::Ffi::Bind()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepFwd, step_fwd_impl, FWD_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::F32>>());"""
HANDLERS_NEW = """// DK_FFI_CMDBUF: the forward with its work memory as the last result (uint8, dk_cmdbuf_work_bytes(B) bytes)
typedef ffi::Result<ffi::Buffer<ffi::U8>> RetU8;
static ffi::Error step_cb_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,
                               BufF ctrl, BufF fric, BufF com, int32_t iterations, int32_t substeps, RetF qo, RetF vo,
                               RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF con, RetU8 wk) {
  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,
                      nullptr, nullptr, &wk);
}
static ffi::Error step_fwd_cb_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,
                                   BufF ctrl, BufF fric, BufF com, int32_t iterations, int32_t substeps, RetF qo,
                                   RetF vo, RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF con, RetF tape,
                                   RetU8 wk) {
  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,
                      &tape, nullptr, &wk);
}
extern "C" long long dk_cmdbuf_work_bytes(long long B) { return B > 0 && B <= INT_MAX ? kWorkBytes((int)B) : 0; }
// the eager part of the first call on device dev (ensure_ready: the constant upload, the kernels' shared-memory
// opt-ins), on a stream of its own, synchronized; jax_ffi.init() calls it for every JAX GPU device
extern "C" int dk_prepare(int dev) {
  int old = -1;
  cudaError_t e = cudaGetDevice(&old);
  if (e != cudaSuccess) return (int)e;
  e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  cudaStream_t s = nullptr;
  e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  int rc = (int)e;
  if (e == cudaSuccess) {
    ffi::Error r = ensure_ready(s);
    rc = r.failure() ? -1 : 0;
    cudaStreamDestroy(s);
  }
  cudaSetDevice(old);
  return rc;
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStep, step_cb_impl, FWD_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::U8>>(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepFwd, step_fwd_cb_impl,
                              FWD_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::U8>>(),
                              {ffi::Traits::kCmdBufferCompatible});"""


def _mark(t, sym):
    """XLA_FFI_DEFINE_HANDLER_SYMBOL(sym, ...); -> the same with the command-buffer trait (the definition's closing
    ');' is the first after its start)."""
    head = f"XLA_FFI_DEFINE_HANDLER_SYMBOL({sym},"
    assert t.count(head) == 1, (sym, t.count(head))
    i = t.index(head)
    j = t.index(");", i)
    return t[:j] + TRAITS + t[j:]


def ffi_unit(t):
    """The FFI unit's text (jax_ffi.FFI_UNIT after the build's other edits) -> the command-buffer-safe one."""
    t = _patch.sub(t, READY_OLD, READY_NEW)
    t = _patch.sub(t, SIG_OLD, SIG_NEW)
    t = _patch.sub(t, WORK_OLD, WORK_NEW)
    t = _patch.sub(t, HANDLERS_OLD, HANDLERS_NEW)
    for s in MARKED:
        t = _mark(t, s)
    return t
