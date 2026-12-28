// @section ffi

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
@DEFINES@
extern "C" int dq_upload(const float*, cudaStream_t);
extern "C" int dq_dynamics(cudaStream_t, int, const float*, const float*, const float*, float*, float*);
extern "C" int dq_jacobian(cudaStream_t, int, int, const float*, const int*, const float*, float*, float*);
extern "C" int dq_jacobian_vjp(cudaStream_t, int, int, const float*, const int*, const float*, const float*,
                               const float*, float*, float*);
extern "C" int dq_kinematics(cudaStream_t, int, const float*, const float*, const float*, float*, float*, float*,
                             float*, float*);
extern "C" int dq_kinematics_vjp(cudaStream_t, int, const float*, const float*, const float*, const float*,
                                 const float*, const float*, const float*, const float*, const float*, const float*,
                                 float*, float*);
static std::vector<float> g_consts;
static std::mutex g_mu;
static bool g_ready[64];
extern "C" int dq_set_constants(const float* p, long long n) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (n != NCONST) return 1;
  g_consts.assign(p, p + n);
  for (int d = 0; d < 64; d++) g_ready[d] = false;
  return 0;
}
static ffi::Error cuda_error(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("nablaengine.dyn_query: ") + what + ": " + cudaGetErrorString(e));
}
static ffi::Error bad(const std::string& m) { return ffi::Error::InvalidArgument("nablaengine.dyn_query: " + m); }
static ffi::Error ensure_ready(cudaStream_t st) {
  int dev = -1;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return cuda_error(e, "cudaGetDevice");
  std::lock_guard<std::mutex> lock(g_mu);
  if (dev < 0 || dev >= 64) return ffi::Error::Internal("nablaengine.dyn_query: device ordinal out of range");
  if (g_ready[dev]) return ffi::Error::Success();
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;  // (no upload under graph capture: dq_prepare does it before)
  if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone)
    return ffi::Error::Internal("nablaengine.dyn_query: first call on a device inside a CUDA graph capture (dq_prepare)");
  if ((long long)g_consts.size() != NCONST) return ffi::Error::Internal("nablaengine.dyn_query: no constants (init)");
  int rc = dq_upload(g_consts.data(), st);
  if (rc) return cuda_error((cudaError_t)rc, "constant upload");
  e = cudaStreamSynchronize(st);
  if (e != cudaSuccess) return cuda_error(e, "constant upload (synchronize)");
  g_ready[dev] = true;
  return ffi::Error::Success();
}
// ensure_ready for device dev on a stream of its own, so that XLA may record the handlers into its command buffers
// (kCmdBufferCompatible, codegen/ffi_cmdbuf.py); init() calls it for every JAX GPU device
extern "C" int dq_prepare(int dev) {
  int old = -1;
  cudaError_t e = cudaGetDevice(&old);
  if (e == cudaSuccess) e = cudaSetDevice(dev);
  if (e != cudaSuccess) return (int)e;
  cudaStream_t s = nullptr;
  e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  int rc = (int)e;
  if (e == cudaSuccess) {
    rc = ensure_ready(s).failure() ? -1 : 0;
    cudaStreamDestroy(s);
  }
  cudaSetDevice(old);
  return rc;
}
template <class B> static bool dims_are(const B& b, std::initializer_list<int64_t> want) {
  auto d = b.dimensions();
  if (d.size() != want.size()) return false;
  size_t i = 0;
  for (int64_t n : want)
    if (d[i++] != n) return false;
  return true;
}
typedef ffi::Buffer<ffi::F32> BufF;
typedef ffi::Buffer<ffi::S32> BufI;
typedef ffi::Result<ffi::Buffer<ffi::F32>> RetF;
static ffi::Error batch(const BufF& qpos, int64_t* B) {
  auto d = qpos.dimensions();
  if (d.size() != 2 || d[1] != NQ) return bad("qpos must be (B, nq) float32");
  *B = d[0];
  if (*B > INT_MAX) return bad("B too large");
  return ffi::Error::Success();
}
static ffi::Error dyn_impl(cudaStream_t st, BufF qpos, BufF qvel, BufF com, RetF M, RetF bias) {
  int64_t B = 0;
  ffi::Error e = batch(qpos, &B);
  if (e.failure()) return e;
  if (!dims_are(qvel, {B, NV}) || !dims_are(com, {B, COMW})) return bad("shapes: qvel (B, nv), com (B, com_words)");
  if (!dims_are(*M, {B, NV, NV}) || !dims_are(*bias, {B, NV})) return bad("outputs: M (B, nv, nv), bias (B, nv)");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = dq_dynamics(st, (int)B, qpos.typed_data(), qvel.typed_data(), com.typed_data(), M->typed_data(),
                       bias->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dq_dyn launch") : ffi::Error::Success();
}
static ffi::Error jac_dims(const BufF& qpos, const BufI& bodies, const BufF& pts, int64_t* B, int64_t* P) {
  ffi::Error e = batch(qpos, B);
  if (e.failure()) return e;
  auto d = bodies.dimensions();
  if (d.size() != 2 || d[0] != *B) return bad("bodies must be (B, P) int32");
  *P = d[1];
  if (*P > INT_MAX / 4) return bad("P too large");
  if (!dims_are(pts, {*B, *P, 3})) return bad("points must be (B, P, 3) float32");
  return ffi::Error::Success();
}
static ffi::Error jac_impl(cudaStream_t st, BufF qpos, BufI bodies, BufF pts, RetF jacp, RetF jacr) {
  int64_t B = 0, P = 0;
  ffi::Error e = jac_dims(qpos, bodies, pts, &B, &P);
  if (e.failure()) return e;
  if (!dims_are(*jacp, {B, P, 3, NV}) || !dims_are(*jacr, {B, P, 3, NV}))
    return bad("outputs: jacp, jacr (B, P, 3, nv)");
  if (B == 0 || P == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = dq_jacobian(st, (int)B, (int)P, qpos.typed_data(), bodies.typed_data(), pts.typed_data(),
                       jacp->typed_data(), jacr->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dq_jac launch") : ffi::Error::Success();
}
static ffi::Error jac_vjp_impl(cudaStream_t st, BufF qpos, BufI bodies, BufF pts, BufF gjacp, BufF gjacr, RetF gq,
                               RetF gpts) {
  int64_t B = 0, P = 0;
  ffi::Error e = jac_dims(qpos, bodies, pts, &B, &P);
  if (e.failure()) return e;
  if (!dims_are(gjacp, {B, P, 3, NV}) || !dims_are(gjacr, {B, P, 3, NV}))
    return bad("cotangents: jacp, jacr (B, P, 3, nv)");
  if (!dims_are(*gq, {B, NQ}) || !dims_are(*gpts, {B, P, 3})) return bad("outputs: g_qpos (B, nq), g_points (B, P, 3)");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = dq_jacobian_vjp(st, (int)B, (int)P, qpos.typed_data(), bodies.typed_data(), pts.typed_data(),
                           gjacp.typed_data(), gjacr.typed_data(), gq->typed_data(), gpts->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dq_jac_vjp launch") : ffi::Error::Success();
}
static bool kin_shapes(int64_t B, const BufF& qn, const BufF& xp, const BufF& xq, const BufF& cv, const BufF& sc) {
  return dims_are(qn, {B, NQ}) && dims_are(xp, {B, NB, 3}) && dims_are(xq, {B, NB, 4}) && dims_are(cv, {B, NB, 6})
         && dims_are(sc, {B, NB, 3});
}
#define KIN_SHAPES "qpos_n (B, nq), xpos (B, nbody, 3), xquat (B, nbody, 4), cvel (B, nbody, 6), subtree_com (B, nbody, 3)"
static ffi::Error kin_impl(cudaStream_t st, BufF qpos, BufF qvel, BufF com, RetF qn, RetF xp, RetF xq, RetF cv,
                           RetF sc) {
  int64_t B = 0;
  ffi::Error e = batch(qpos, &B);
  if (e.failure()) return e;
  if (!dims_are(qvel, {B, NV}) || !dims_are(com, {B, COMW})) return bad("shapes: qvel (B, nv), com (B, com_words)");
  if (!kin_shapes(B, *qn, *xp, *xq, *cv, *sc)) return bad("outputs: " KIN_SHAPES);
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = dq_kinematics(st, (int)B, qpos.typed_data(), qvel.typed_data(), com.typed_data(), qn->typed_data(),
                         xp->typed_data(), xq->typed_data(), cv->typed_data(), sc->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dq_kin launch") : ffi::Error::Success();
}
static ffi::Error kin_vjp_impl(cudaStream_t st, BufF qpos, BufF qvel, BufF com, BufF gqn, BufF gxp, BufF gxq,
                               BufF gcv, BufF gsc, RetF gq, RetF gv) {
  int64_t B = 0;
  ffi::Error e = batch(qpos, &B);
  if (e.failure()) return e;
  if (!dims_are(qvel, {B, NV}) || !dims_are(com, {B, COMW})) return bad("shapes: qvel (B, nv), com (B, com_words)");
  if (!kin_shapes(B, gqn, gxp, gxq, gcv, gsc)) return bad("cotangents: " KIN_SHAPES);
  if (!dims_are(*gq, {B, NQ}) || !dims_are(*gv, {B, NV})) return bad("outputs: g_qpos (B, nq), g_qvel (B, nv)");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = dq_kinematics_vjp(st, (int)B, qpos.typed_data(), qvel.typed_data(), com.typed_data(), gqn.typed_data(),
                             gxp.typed_data(), gxq.typed_data(), gcv.typed_data(), gsc.typed_data(), nullptr, nullptr,
                             gq->typed_data(), gv->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dq_kin_vjp launch") : ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(DqKin, kin_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufF>()
                                  .Arg<BufF>().Ret<BufF>().Ret<BufF>().Ret<BufF>().Ret<BufF>().Ret<BufF>(), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(DqKinVjp, kin_vjp_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufF>()
                                  .Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>()
                                  .Ret<BufF>().Ret<BufF>(), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(DqDyn, dyn_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufF>()
                                  .Arg<BufF>().Ret<BufF>().Ret<BufF>(), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(DqJac, jac_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufI>()
                                  .Arg<BufF>().Ret<BufF>().Ret<BufF>(), {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(DqJacVjp, jac_vjp_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufI>()
                                  .Arg<BufF>().Arg<BufF>().Arg<BufF>().Ret<BufF>().Ret<BufF>(), {ffi::Traits::kCmdBufferCompatible});
