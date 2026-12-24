// @section unit

#include <cuda_runtime.h>
namespace {
@ENGINE@
}  // namespace
extern "C" int @PFX@_upload(const float* p, cudaStream_t st) {
@LOAD_CONSTS@
  return (int)cudaGetLastError();
}
extern "C" int @PFX@_query(cudaStream_t st, int nw, const float* qpos, const float* com, float dmax, float* dist,
                         float* pts, float* nrm, int* far, int* face) {
  if (nw > 0) k_dst_query<<<(nw + DST_WPB - 1) / DST_WPB, 32 * DST_WPB, 0, st>>>(nw, qpos, com, dmax, dist, pts, nrm, far,
                                                                                     face);
  return (int)cudaGetLastError();
}
extern "C" int @PFX@_query_vjp(cudaStream_t st, int nw, const float* qpos, const float* com, float dmax,
                             const float* gd, const float* gp, float* gq) {
  if (nw > 0) k_dst_query_vjp<<<(nw + DST_WPB - 1) / DST_WPB, 32 * DST_WPB, 0, st>>>(nw, qpos, com, dmax, gd, gp, gq);
  return (int)cudaGetLastError();
}
extern "C" void @PFX@_sizes(long long* o) {
  o[0] = (long long)sizeof(DstS); o[1] = NQ; o[2] = NV; o[3] = DST_NS; o[4] = COM_WORDS;
}
// @section ffi

#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <cmath>
#include <mutex>
#include <string>
#include <vector>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
@DEFINES@
typedef int (*UploadFn)(const float*, cudaStream_t);
typedef int (*QueryFn)(cudaStream_t, int, const float*, const float*, float, float*, float*, float*, int*, int*);
typedef int (*QueryVjpFn)(cudaStream_t, int, const float*, const float*, float, const float*, const float*, float*);
@DECLS@
static std::vector<float> g_consts;
static std::mutex g_mu;
static bool g_ready[64];
extern "C" int dst_set_constants(const float* p, long long n) {
  std::lock_guard<std::mutex> lock(g_mu);
  if (n != NCONST) return 1;
  g_consts.assign(p, p + n);
  for (int d = 0; d < 64; d++) g_ready[d] = false;
  return 0;
}
static ffi::Error cuda_error(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("nablaengine.dist_query: ") + what + ": " + cudaGetErrorString(e));
}
static ffi::Error bad(const std::string& m) { return ffi::Error::InvalidArgument("nablaengine.dist_query: " + m); }
static ffi::Error ensure_ready(cudaStream_t st) {
  int dev = -1;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return cuda_error(e, "cudaGetDevice");
  std::lock_guard<std::mutex> lock(g_mu);
  if (dev < 0 || dev >= 64) return ffi::Error::Internal("nablaengine.dist_query: device ordinal out of range");
  if (g_ready[dev]) return ffi::Error::Success();
  if ((long long)g_consts.size() != NCONST) return ffi::Error::Internal("nablaengine.dist_query: no constants (dist_query.init)");
  for (int v = 0; v < NVAR; v++) {
    int rc = kUpload[v](g_consts.data(), st);
    if (rc) return cuda_error((cudaError_t)rc, "constant upload");
  }
  e = cudaStreamSynchronize(st);
  if (e != cudaSuccess) return cuda_error(e, "constant upload (synchronize)");
  g_ready[dev] = true;
  return ffi::Error::Success();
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
typedef ffi::Result<ffi::Buffer<ffi::F32>> RetF;
typedef ffi::Result<ffi::Buffer<ffi::S32>> RetI;
static ffi::Error query_impl(cudaStream_t st, BufF qpos, BufF com, float dmax, RetF dist, RetF pts, RetF nrm, RetI far,
                             RetI face) {
  auto d = qpos.dimensions();
  if (d.size() != 2 || d[1] != NQ) return bad("qpos must be (B, nq) float32");
  const int64_t B = d[0];
  if (B > INT_MAX) return bad("B too large");
  if (!dims_are(com, {B, COMW})) return bad("com must be (B, com_words) float32");
  if (!dims_are(*dist, {B, NS}) || !dims_are(*pts, {B, NS, 2, 3}) || !dims_are(*nrm, {B, NS, 3}) || !dims_are(*far, {B, NS})
      || !dims_are(*face, {B, NS, 2}))
    return bad("outputs: dist (B, S), points (B, S, 2, 3), normal (B, S, 3), far (B, S), face (B, S, 2)");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = kQuery(st, (int)B, qpos.typed_data(), com.typed_data(), dmax, dist->typed_data(), pts->typed_data(),
                  nrm->typed_data(), far->typed_data(), face->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dst_query launch") : ffi::Error::Success();
}
static ffi::Error query_vjp_impl(cudaStream_t st, BufF qpos, BufF com, BufF gd, BufF gp, float dmax, RetF gq) {
  auto d = qpos.dimensions();
  if (d.size() != 2 || d[1] != NQ) return bad("qpos must be (B, nq) float32");
  const int64_t B = d[0];
  if (B > INT_MAX) return bad("B too large");
  if (!dims_are(com, {B, COMW}) || !dims_are(gd, {B, NS}) || !dims_are(gp, {B, NS, 2, 3}) || !dims_are(*gq, {B, NQ}))
    return bad("shapes: com (B, com_words), g_dist (B, S), g_points (B, S, 2, 3), out (B, nq)");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  int rc = kQueryVjp(st, (int)B, qpos.typed_data(), com.typed_data(), dmax, gd.typed_data(), gp.typed_data(),
                     gq->typed_data());
  return rc ? cuda_error((cudaError_t)rc, "k_dst_query_vjp launch") : ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(DstQuery, query_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufF>()
                                  .Attr<float>("dmax").Ret<BufF>().Ret<BufF>().Ret<BufF>().Ret<ffi::Buffer<ffi::S32>>()
                                  .Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DstQueryVjp, query_vjp_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<BufF>().Arg<BufF>()
                                  .Arg<BufF>().Arg<BufF>().Attr<float>("dmax").Ret<BufF>());
// @section terrain_unit
extern "C" int @PFX@_set_terrain(int dev, const void* p) {
  int old = 0;
  cudaGetDevice(&old);
  cudaError_t e = cudaSetDevice(dev);
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_ter, p, sizeof(TerrainPtrs));
  cudaSetDevice(old);
  return (int)e;
}
