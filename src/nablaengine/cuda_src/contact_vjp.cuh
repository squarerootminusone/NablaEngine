// @section dev

// ---- contact_vjp (forest_engine.contact_vjp): the VJP of the contact output. gcon per world: the contact output's
// cotangent (forest_engine.contact_forces' layout: CG_T tables of MAXCON * CON_WORDS words, then CF_NFOOT wrenches
// per substep)
#define CG_T(nsub) (CF_SUB ? (size_t)(nsub) : (size_t)1)
__device__ __forceinline__ size_t cg_stride(int nsub) {
  return CG_T(nsub) * MAXCON * CON_WORDS + (CF_NFOOT ? (size_t)nsub * CF_NFOOT * 6 + CF_NFOOT : 0);
}
#if CF_NFOOT
__device__ __forceinline__ int cg_foot(int i) {
  constexpr int fb[CF_NFOOT] = CF_FEET;
  return fb[i];
}
#endif
// substep k's cotangents: its table's (null where the build writes no table for k) and its wrenches' (null without feet)
__device__ __forceinline__ void cg_set(Adj& s, const float* gcon, int w, int k, int nsub, int lane) {
  if (lane == 0) {
    const float* b = gcon ? gcon + (size_t)w * cg_stride(nsub) : nullptr;
    s.cgt = b && (CF_SUB || k == nsub - 1) ? b + (CF_SUB ? (size_t)k * MAXCON * CON_WORDS : (size_t)0) : nullptr;
    s.cgw = b && CF_NFOOT ? b + CG_T(nsub) * MAXCON * CON_WORDS + (size_t)k * CF_NFOOT * 6 : nullptr;
  }
  __syncwarp();
}
// contact c (pair, condim dim, friction mu, frame fr, point p): the cotangent of its world force F (Ft: the table's
// force words, and on a foot sg (wrench force bar + moment bar x (p - X_foot))), of its frame forces (phib: normal,
// t1, t2; the force_normal word's on the normal) and of its pyramid rows' forces (fbe: phib_0 +- mu phib_t; condim 1:
// phib_0)
__device__ __forceinline__ void cg_row(const Adj& s, int c, int pair, int dim, float mu, const float* fr,
                                       const float* p, float* fbe, float* Ft, float* phib) {
  float fnb = 0.f;
  for (int k = 0; k < 3; k++) Ft[k] = 0.f;
  if (s.cgt) {
    const float* t = s.cgt + (size_t)c * CON_WORDS;
    for (int k = 0; k < 3; k++) Ft[k] = t[8 + k];
    fnb = t[11];
  }
#if CF_NFOOT
  if (s.cgw) {
    const int b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
    for (int i = 0; i < CF_NFOOT; i++) {
      const int fb = cg_foot(i);
      const float sg = b2 == fb ? 1.f : (b1 == fb ? -1.f : 0.f);  // (cf_finish: + on geom 2)
      if (sg == 0.f) continue;
      const float* g = s.cgw + 6 * i;
      const float r[3] = {p[0] - s.X[fb][0], p[1] - s.X[fb][1], p[2] - s.X[fb][2]};
      float mr[3];
      cross(g + 3, r, mr);
      for (int k = 0; k < 3; k++) Ft[k] += sg * (g[k] + mr[k]);
    }
  }
#endif
  for (int j = 0; j < 3; j++) phib[j] = dot3(fr + 3 * j, Ft);
  phib[0] += fnb;
  for (int e = 0; e < 4; e++) {
    const int t = 1 + (e >> 1);
    fbe[e] = dim >= 3 ? phib[0] + ((e & 1) ? -mu : mu) * phib[t] : (e == 0 ? phib[0] : 0.f);
  }
}
// the pre-pass's contact vector w = -D sum_e fbe_e u_e over the quadratic rows (u_e = n +- mu t; condim 1: n)
__device__ __forceinline__ void cg_wa(const float* fr, float mu, int dim, unsigned zone, float D, const float* fbe,
                                      float* w) {
  float a[3] = {0.f, 0.f, 0.f};
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    a[0] += fbe[e];
    if (dim >= 3) a[t] += ((e & 1) ? -mu : mu) * fbe[e];
  }
  for (int k = 0; k < 3; k++) w[k] = -D * (a[0] * fr[k] + a[1] * fr[3 + k] + a[2] * fr[6 + k]);
}
// the explicit geometry terms of contact c into its geometry cotangent cot (d bar, p bar, frame bar; the adjoint's sign:
// minus the loss's derivative) and the feet's origin cotangents cgx (the adjoint's sign: + sg F x m bar): the table's
// dist / pos / normal / t1 words, F's rotation by the frame (fr_j bar += phi_j F bar) and the moments' arm. The frame
// forces phi from the row forces f_e = -D x_e at the solution (V_v, V_a: the contact point's motions as
// contact_psi_vjp's). Returns the loss's explicit derivative by the friction mu: phib_1 (f_0 - f_1) + phib_2 (f_2 - f_3)
__device__ __forceinline__ float cg_geom(const Adj& s, int c, int pair, int dim, float mu, unsigned zone,
                                         const float* fr, const float* p, const float* Vv, const float* Va, float d,
                                         float D, float k, float b, float imp, const float* Ft, const float* phib,
                                         float* cot, float* cgx) {
  float vf[3], af[3], f[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); }
  const float g = k * imp * d;
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    const float sm = dim >= 3 ? ((e & 1) ? -mu : mu) : 0.f;
    f[e] = -D * (af[0] + sm * af[t] + g + b * (vf[0] + sm * vf[t]));
  }
  const float phi[3] = {f[0] + f[1] + f[2] + f[3], dim >= 3 ? mu * (f[0] - f[1]) : 0.f,
                        dim >= 3 ? mu * (f[2] - f[3]) : 0.f};
  if (s.cgt) {
    const float* t = s.cgt + (size_t)c * CON_WORDS;
    cot[0] -= t[1];
    for (int q = 0; q < 3; q++) { cot[1 + q] -= t[2 + q]; cot[4 + q] -= t[5 + q]; }
#if CF_FRAME
    for (int q = 0; q < 3; q++) cot[7 + q] -= t[CF_T1 + q];
#endif
  }
  for (int j = 0; j < 3; j++)
    for (int q = 0; q < 3; q++) cot[4 + 3 * j + q] -= phi[j] * Ft[q];
#if CF_NFOOT
  if (s.cgw) {
    const int b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
    float F[3];
    for (int q = 0; q < 3; q++) F[q] = phi[0] * fr[q] + phi[1] * fr[3 + q] + phi[2] * fr[6 + q];
    for (int i = 0; i < CF_NFOOT; i++) {
      const int fb = cg_foot(i);
      const float sg = b2 == fb ? 1.f : (b1 == fb ? -1.f : 0.f);
      if (sg == 0.f) continue;
      float x[3];
      cross(F, s.cgw + 6 * i + 3, x);
      for (int q = 0; q < 3; q++) { cot[1 + q] -= sg * x[q]; cgx[3 * i + q] += sg * x[q]; }
    }
  }
#endif
  (void)pair;
  return dim >= 3 ? phib[1] * (f[0] - f[1]) + phib[2] * (f[2] - f[3]) : 0.f;
}
// @section pre

// (contact_vjp) the contacts' a* bar term into s.cga (zeros without cotangents)
__device__ __noinline__ void cg_pre(Adj& s, int lane) {
  LANE_BOUND(lane);
  for (int i = lane; i < NV; i += 32) s.cga[i] = 0.f;
  __syncwarp();
  if (!(s.cgt || s.cgw)) return;
@GEOM_POSES@
  __syncwarp();
  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;
  const unsigned below = (1u << lane) - 1u;
  float acc[(NV + 31) / 32];
  for (int t = 0; t < (NV + 31) / 32; t++) acc[t] = 0.f;
  int ntri = 0, nquad = 0;
  (void)nquad;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane, nb = min(32, ncon - c0);
    const bool on = c < ncon;
    const unsigned e = on ? s.con[c] : 0u;
@PAIR_SLOT@
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);
@ROW0@
    ntri += __popc(b3);
    const int r0x = r0;
    const bool use = on && DK_ADJ_CONTACTS && (DK_ADJ_STAGE >= 3 || c_gbody[PG1(pair)] == 0 || c_gbody[PG2(pair)] == 0)
                     && !PFROZEN(pair);
    unsigned zone = 0u;
    if (use && r0x < NEFC) {
      const int nr = min(dim >= 3 ? 4 : 1, NEFC - r0x), w = r0x >> 5;
      unsigned long long zz = s.zone[w];
      if (w + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[w + 1] << 32;
      zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);
    }
    int cb = -1;
    float cw[CS_N];
#pragma unroll
    for (int k = 0; k < 6; k++) cw[k] = 0.f;
    if (use && zone) {
      float cgx_[CF_NFOOT ? 3 * CF_NFOOT : 1];
@PP_DECL@
      if (adj_contact_one<true>(s, c, pair, slot, zone, cw, nullptr, cgx_@PP_ARG@) < 0.f)
        cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;
    }
#pragma unroll 1
    for (int j = 0; j < nb; j++) {
      const int cj = __shfl_sync(0xffffffffu, cb, j);
      if (UNIFORM(cj < 0)) continue;
      const int b1 = cj & 255, b2 = cj >> 8;
      float w[6];
#pragma unroll
      for (int k = 0; k < 6; k++) w[k] = __shfl_sync(0xffffffffu, cw[k], j);
      const auto m1 = c_ancmask[b1], m2 = c_ancmask[b2];
      for (int t = 0; t < (NV + 31) / 32; t++) {
        const int i = lane + 32 * t;
        if (i >= NV) break;
        const int bi = c_dofbody[i];
        if (!(((m1 ^ m2) >> bi) & 1u)) continue;
        const float sg = ((m2 >> bi) & 1u) ? 1.f : -1.f;
        const int jt = JT_OF(bi), kk = i - c_dadr[bi];
        float col[3];
        if (jt == JFREE && kk < 3) {
          for (int q = 0; q < 3; q++) col[q] = q == kk ? 1.f : 0.f;
        } else {
          float z[3];
          if (jt == JFREE) {
            const float ek[3] = {kk == 3 ? 1.f : 0.f, kk == 4 ? 1.f : 0.f, kk == 5 ? 1.f : 0.f};
            qrot(s.Q[bi], ek, z);
          } else {
            qrot(s.Q[bi], c_axis + 3 * bi, z);
          }
          if (jt == JSLIDE) {
            for (int q = 0; q < 3; q++) col[q] = z[q];
          } else {
            const float r[3] = {w[3] - s.X[bi][0], w[4] - s.X[bi][1], w[5] - s.X[bi][2]};
            cross(z, r, col);
          }
        }
        acc[t] += sg * dot3(col, w);
      }
    }
  }
  for (int t = 0; t < (NV + 31) / 32; t++) {
    const int i = lane + 32 * t;
    if (i < NV) s.cga[i] = acc[t];
  }
  __syncwarp();
}
// @section ffi

// contact_grad builds (forest_engine.contact_vjp): the backward with the contact output's cotangent gcon (B, width),
// ctrl read for clamp_kv 2 only; with and without the kinematics outputs
static ffi::Error step_bwd_con_impl(cudaStream_t st, BufF tape, BufF fric, BufF com, BufF ctrl, BufF gq_out,
                                    BufF gv_out, BufF gcon, int32_t substeps, int32_t clamp_kv, int32_t normal,
                                    float clamp_soft, RetF gq, RetF gv, RetF gu, ffi::Result<ffi::Buffer<ffi::S32>> info) {
  return bwd_impl(st, tape, fric, com, clamp_kv == 2 ? &ctrl : nullptr, gq_out, gv_out, substeps, clamp_kv, normal,
                  clamp_soft, gq, gv, gu, info, nullptr, nullptr, &gcon);
}
static ffi::Error step_bwd_con_kin_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF tape, BufF fric, BufF com,
                                        BufF ctrl, BufF q1, BufF v1, BufF gq_out, BufF gv_out, BufF gqn, BufF gxp,
                                        BufF gxq, BufF gcv, BufF gsc, BufF gcon, int32_t substeps, int32_t clamp_kv,
                                        int32_t normal, float clamp_soft, RetF gq, RetF gv, RetF gu,
                                        ffi::Result<ffi::Buffer<ffi::S32>> info) {
  const KinBwd k{&q1, &v1, &gqn, &gxp, &gxq, &gcv, &gsc};
  return bwd_impl(st, tape, fric, com, clamp_kv == 2 ? &ctrl : nullptr, gq_out, gv_out, substeps, clamp_kv, normal,
                  clamp_soft, gq, gv, gu, info, &k, &scratch, &gcon);
}
#define CON_ATTRS .Attr<int32_t>("substeps").Attr<int32_t>("clamp_kv").Attr<int32_t>("normal").Attr<float>("clamp_soft")
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdCon, step_bwd_con_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG CON_ATTRS
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdConKin, step_bwd_con_kin_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG KIN5(F32ARG) F32ARG CON_ATTRS
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>());
