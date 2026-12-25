// Unified templated convex CCD (MuJoCo Warp 3.17 collision_convex.py + collision_gjk.py; Copyright 2025 The Newton
// Developers, Apache License 2.0) over RF (cycr), D1/DN (cycd), and double (cycb), sharing ccd_tpl GJK/EPA/geometry.

#ifndef CY_SMOOTH_IFT
#define CY_SMOOTH_IFT 1
#endif
#ifndef CY_NPOLY
#define CY_NPOLY 16
#endif
#ifndef CY_NDEG
#define CY_NDEG 3
#endif
#ifndef CY_HAS_MESH
#define CY_HAS_MESH 0
#endif
#ifndef CY_HAS_ELLIPSOID
#define CY_HAS_ELLIPSOID 0
#endif
#ifndef CY_HAS_MARGIN
#define CY_HAS_MARGIN 0
#endif
#ifndef CY_MULTICCD
#define CY_MULTICCD 1
#endif
#ifndef CY_DOUBLE_TOL
#define CY_DOUBLE_TOL 0
#endif
#ifndef CY_HAS_DOUBLE
#define CY_HAS_DOUBLE 0
#endif
#ifndef CY_WS
#define CY_WS 1
#endif

struct CyRec {
  int kind, n;
  int v1[4], v2[4], fv[3];
  float c[3];
  float dist, pos[3], fr[9];
};

#if CY_WS
__device__ unsigned char* g_cy_ws;
__device__ unsigned int* g_cy_ws_used;
__device__ int g_cy_ws_nsm, g_cy_ws_words;
__device__ unsigned long long g_cy_ws_slot;
struct CyWsSlot {
  unsigned int* word;
  unsigned int bit;
  unsigned char* p;
  // Each warp starts at a word of its own and each lane at its own bit, so that a warp gets its 32 slots at once and its
  // lanes stay together. (All lanes trying the lowest free bit got theirs one after the other and ran on alone from
  // there: 1 of 32 lanes active, the backward pass of cyl_ccd.xml 12 times slower, S1's 3.5 times)
  __device__ CyWsSlot() {
    unsigned int sm, wp;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    asm volatile("mov.u32 %0, %%warpid;" : "=r"(wp));
    sm %= (unsigned int)g_cy_ws_nsm;
    unsigned int* u = g_cy_ws_used + (size_t)sm * g_cy_ws_words;
    const int lane = threadIdx.x & 31;
    for (int i = wp % g_cy_ws_words;; i = i + 1 < g_cy_ws_words ? i + 1 : 0) {
      const unsigned int w = *(volatile unsigned int*)&u[i];
      if (w == 0xffffffffu) continue;
      const int b = (w >> lane) & 1u ? __ffs(~w) - 1 : lane;
      if (!(atomicOr(&u[i], 1u << b) & (1u << b))) {
        __threadfence();
        word = &u[i]; bit = 1u << b;
        p = g_cy_ws + ((size_t)sm * g_cy_ws_words * 32 + (size_t)i * 32 + b) * g_cy_ws_slot;
        return;
      }
    }
  }
  __device__ ~CyWsSlot() { __threadfence(); atomicAnd(word, ~bit); }
};
#endif

#if CY_HAS_DOUBLE
#ifndef DK_CCD_DOUBLE_MATH
#define DK_CCD_DOUBLE_MATH
__device__ __forceinline__ double t_fmin(double a, float b) { return fmin(a, (double)b); }
__device__ __forceinline__ double t_fmin(float a, double b) { return fmin((double)a, b); }
__device__ __forceinline__ double t_fmax(double a, float b) { return fmax(a, (double)b); }
__device__ __forceinline__ double t_fmax(float a, double b) { return fmax((double)a, b); }
#endif
#endif

__device__ __forceinline__ float cy_val(float x) { return x; }
__device__ __forceinline__ float cy_val(double x) { return (float)x; }
__device__ __forceinline__ float cy_val(RF x) { return x.v; }
__device__ __forceinline__ float cy_val(D1 x) { return x.v; }
#if CY_NT > 1
__device__ __forceinline__ float cy_val(DN x) { return x.v; }
#endif

template <class Real>
__device__ __forceinline__ ccd_tpl::V3<Real> cy_clean_impl(ccd_tpl::V3<Real> nv, ccd_tpl::V3<Real>) { return nv; }
__device__ __forceinline__ ccd_tpl::V3<D1> cy_clean_impl(ccd_tpl::V3<D1> nv, ccd_tpl::V3<D1> tn) {
  const int sg = (nv.x * tn.x + nv.y * tn.y + nv.z * tn.z).v < 0.f ? -1 : 1;
  nv.x.d = sg * tn.x.d; nv.y.d = sg * tn.y.d; nv.z.d = sg * tn.z.d;
  return nv;
}
#if CY_NT > 1
__device__ __forceinline__ ccd_tpl::V3<DN> cy_clean_impl(ccd_tpl::V3<DN> nv, ccd_tpl::V3<DN> tn) {
  const int sg = (nv.x * tn.x + nv.y * tn.y + nv.z * tn.z).v < 0.f ? -1 : 1;
  DN_SIGNED_TANGENTS(nv.x, sg, tn.x); DN_SIGNED_TANGENTS(nv.y, sg, tn.y); DN_SIGNED_TANGENTS(nv.z, sg, tn.z);
  return nv;
}
#endif

__device__ __forceinline__ void cy_cs16(int i, float* c, float* s) {
#if defined(DK_FP64_UNIT) && DK_FP64_UNIT
  const double C[16] = {1.0, 0.9238795325112867, 0.7071067811865476, 0.3826834323650898,
                        6.123233995736766e-17, -0.3826834323650897, -0.7071067811865475, -0.9238795325112867,
                        -1.0, -0.9238795325112868, -0.7071067811865477, -0.3826834323650899,
                        -1.8369701987210297e-16, 0.3826834323650896, 0.7071067811865474, 0.9238795325112866};
  const double S[16] = {0.0, 0.3826834323650898, 0.7071067811865475, 0.9238795325112867,
                        1.0, 0.9238795325112867, 0.7071067811865476, 0.3826834323650899,
                        1.2246467991473532e-16, -0.3826834323650897, -0.7071067811865475, -0.9238795325112867,
                        -1.0, -0.9238795325112868, -0.7071067811865477, -0.3826834323650895};
#else
  const float C[16] = {1.0f, 0.923879504f, 0.707106769f, 0.382683426f, 6.12323426e-17f, -0.382683426f,
                       -0.707106769f, -0.923879504f, -1.0f, -0.923879504f, -0.707106769f, -0.382683426f,
                       -1.83697015e-16f, 0.382683426f, 0.707106769f, 0.923879504f};
  const float S[16] = {0.0f, 0.382683426f, 0.707106769f, 0.923879504f, 1.0f, 0.923879504f, 0.707106769f,
                       0.382683426f, 1.22464685e-16f, -0.382683426f, -0.707106769f, -0.923879504f, -1.0f,
                       -0.923879504f, -0.707106769f, -0.382683426f};
#endif
  *c = C[i]; *s = S[i];
}

#if CY_HAS_MESH
__device__ int cy_intersect1(int s1, int s2, int l1, int l2, int* res) {
  int count = 0;
  for (int i = s1; i < s1 + l1; i++)
    for (int j = s2; j < s2 + l2; j++)
      if (c_mpmap[i] == c_mpmap[j]) { res[count++] = c_mpmap[i]; if (count == 2) return 2; }
  return count;
}
__device__ int cy_intersect2(const int* a1, int s2, int l1, int l2, int* res) {
  int count = 0;
  for (int i = 0; i < l1; i++)
    for (int j = s2; j < s2 + l2; j++)
      if (a1[i] == c_mpmap[j]) { res[count++] = a1[i]; if (count == 2) return 2; }
  return count;
}
#endif

#define CY_SINK_MAX 4

