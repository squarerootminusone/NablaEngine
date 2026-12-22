// @section d1

#ifndef DK_DUAL_DEVICE  // (included once: the forward's CV_ROUNDED mesh collision may bring it first)
#define DK_DUAL_DEVICE
struct D1 {
  float v, d;
  __device__ D1() {}
  __device__ D1(float x) : v(x), d(0.f) {}
  __device__ D1(float x, float y) : v(x), d(y) {}
};
__device__ __forceinline__ D1 operator+(D1 a, D1 b) { return D1(__fadd_rn(a.v, b.v), a.d + b.d); }
__device__ __forceinline__ D1 operator-(D1 a, D1 b) { return D1(__fsub_rn(a.v, b.v), a.d - b.d); }
__device__ __forceinline__ D1 operator*(D1 a, D1 b) { return D1(__fmul_rn(a.v, b.v), a.d * b.v + a.v * b.d); }
__device__ __forceinline__ D1 operator/(D1 a, D1 b) { return D1(__fdiv_rn(a.v, b.v), (a.d * b.v - a.v * b.d) / (b.v * b.v)); }
__device__ __forceinline__ D1 operator-(D1 a) { return D1(-a.v, -a.d); }
__device__ __forceinline__ D1 operator+(D1 a, float b) { return D1(__fadd_rn(a.v, b), a.d); }
__device__ __forceinline__ D1 operator+(float a, D1 b) { return D1(__fadd_rn(a, b.v), b.d); }
__device__ __forceinline__ D1 operator-(D1 a, float b) { return D1(__fsub_rn(a.v, b), a.d); }
__device__ __forceinline__ D1 operator-(float a, D1 b) { return D1(__fsub_rn(a, b.v), -b.d); }
__device__ __forceinline__ D1 operator*(D1 a, float b) { return D1(__fmul_rn(a.v, b), a.d * b); }
__device__ __forceinline__ D1 operator*(float a, D1 b) { return D1(__fmul_rn(a, b.v), a * b.d); }
__device__ __forceinline__ D1 operator/(D1 a, float b) { return D1(__fdiv_rn(a.v, b), a.d / b); }
__device__ __forceinline__ D1 operator/(float a, D1 b) { return D1(__fdiv_rn(a, b.v), -a * b.d / (b.v * b.v)); }
__device__ __forceinline__ D1& operator+=(D1& a, D1 b) { a = a + b; return a; }
__device__ __forceinline__ D1& operator-=(D1& a, D1 b) { a = a - b; return a; }
__device__ __forceinline__ D1& operator*=(D1& a, D1 b) { a = a * b; return a; }
__device__ __forceinline__ D1& operator/=(D1& a, D1 b) { a = a / b; return a; }
__device__ __forceinline__ bool operator<(D1 a, D1 b) { return a.v < b.v; }
__device__ __forceinline__ bool operator>(D1 a, D1 b) { return a.v > b.v; }
__device__ __forceinline__ bool operator<=(D1 a, D1 b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>=(D1 a, D1 b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator<(D1 a, float b) { return a.v < b; }
__device__ __forceinline__ bool operator>(D1 a, float b) { return a.v > b; }
__device__ __forceinline__ bool operator<(float a, D1 b) { return a < b.v; }
__device__ __forceinline__ bool operator>(float a, D1 b) { return a > b.v; }
__device__ __forceinline__ bool operator!=(D1 a, float b) { return a.v != b; }
__device__ __forceinline__ bool operator==(D1 a, float b) { return a.v == b; }
__device__ __forceinline__ bool operator==(D1 a, D1 b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(D1 a, D1 b) { return a.v != b.v; }
__device__ __forceinline__ bool operator<=(D1 a, float b) { return a.v <= b; }
__device__ __forceinline__ bool operator>=(D1 a, float b) { return a.v >= b; }
__device__ __forceinline__ bool operator<=(float a, D1 b) { return a <= b.v; }
__device__ __forceinline__ bool operator>=(float a, D1 b) { return a >= b.v; }
// the math the generated text calls (t_ names: the float builtins stay unshadowed)
#ifndef DK_T_MATH_SCALAR
#define DK_T_MATH_SCALAR
__device__ __forceinline__ float t_fabs(float a) { return fabsf(a); }
__device__ __forceinline__ double t_fabs(double a) { return fabs(a); }
__device__ __forceinline__ float t_sqrt(float a) { return sqrtf(a); }
__device__ __forceinline__ double t_sqrt(double a) { return sqrt(a); }
__device__ __forceinline__ float t_fmin(float a, float b) { return fminf(a, b); }
__device__ __forceinline__ double t_fmin(double a, double b) { return fmin(a, b); }
__device__ __forceinline__ float t_fmax(float a, float b) { return fmaxf(a, b); }
__device__ __forceinline__ double t_fmax(double a, double b) { return fmax(a, b); }
#endif
__device__ __forceinline__ D1 t_fabs(D1 a) { return a.v < 0.f ? -a : a; }
__device__ __forceinline__ D1 t_sqrt(D1 a) { float r = __fsqrt_rn(a.v); return D1(r, r > 0.f ? 0.5f * a.d / r : 0.f); }
__device__ __forceinline__ D1 t_fmin(D1 a, D1 b) { return b.v < a.v ? b : a; }
__device__ __forceinline__ D1 t_fmax(D1 a, D1 b) { return b.v > a.v ? b : a; }
__device__ __forceinline__ D1 t_fmin(D1 a, float b) { return b < a.v ? D1(b) : a; }
__device__ __forceinline__ D1 t_fmax(D1 a, float b) { return b > a.v ? D1(b) : a; }
__device__ __forceinline__ D1 t_fmin(float a, D1 b) { return t_fmin(b, a); }
__device__ __forceinline__ D1 t_fmax(float a, D1 b) { return t_fmax(b, a); }
template <class A, class V, class O>
__device__ __forceinline__ void t_mv3(const A* M, const V* v, O* o) {
  for (int i = 0; i < 3; i++) o[i] = M[3 * i] * v[0] + M[3 * i + 1] * v[1] + M[3 * i + 2] * v[2];
}
template <class A, class V, class O>
__device__ __forceinline__ void t_mtv3(const A* M, const V* v, O* o) {
  for (int i = 0; i < 3; i++) o[i] = M[i] * v[0] + M[3 + i] * v[1] + M[6 + i] * v[2];
}
template <class A, class B, class C>
__device__ __forceinline__ void t_mm3(const A* M, const B* N, C* o) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) o[3 * i + j] = M[3 * i] * N[j] + M[3 * i + 1] * N[3 + j] + M[3 * i + 2] * N[6 + j];
}
template <class A, class B, class C>
__device__ __forceinline__ void t_mmt3(const A* M, const B* N, C* o) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      o[3 * i + j] = M[3 * i] * N[3 * j] + M[3 * i + 1] * N[3 * j + 1] + M[3 * i + 2] * N[3 * j + 2];
}
template <class A, class B>
__device__ __forceinline__ A t_dot3(const A* a, const B* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
template <class X, class T>
__device__ __forceinline__ T t_safe_div(X x, T y) { return x / (y != 0.f ? y : T(1e-15f)); }
template <class T>
__device__ __forceinline__ void t_rotmore_of(int f, T* r) {
  float rf[9];
  rotmore_of(f, rf);
  for (int k = 0; k < 9; k++) r[k] = T(rf[k]);
}
template <>  // (boxbox.ROLL_DEVICE: DK_CONTACT_ROLL 1 rolls the contact routines' loops over D1 only)
struct dk_roll<D1> { static const int n = DK_CONTACT_ROLL >= 1 ? 1 : 0; };
#endif  // DK_DUAL_DEVICE
// @section rf

struct RF {
  float v;
  __device__ RF() {}
  __device__ RF(float x) : v(x) {}
};
// RF's division: __fdiv_rn inline, or with -DDK_RF_DIV_OOL=1 ($DK_RF_DIV_OOL) one out-of-line copy per unit (the same
// correctly rounded quotient; less machine code where many divisions sit in hot divergent code: the contact routines)
#ifndef DK_RF_DIV_OOL
#define DK_RF_DIV_OOL 0
#endif
#if DK_RF_DIV_OOL
__device__ __noinline__ float rf_div(float a, float b) { return __fdiv_rn(a, b); }
#else
__device__ __forceinline__ float rf_div(float a, float b) { return __fdiv_rn(a, b); }
#endif
__device__ __forceinline__ RF operator+(RF a, RF b) { return RF(__fadd_rn(a.v, b.v)); }
__device__ __forceinline__ RF operator-(RF a, RF b) { return RF(__fsub_rn(a.v, b.v)); }
__device__ __forceinline__ RF operator*(RF a, RF b) { return RF(__fmul_rn(a.v, b.v)); }
__device__ __forceinline__ RF operator/(RF a, RF b) { return RF(rf_div(a.v, b.v)); }
__device__ __forceinline__ RF operator-(RF a) { return RF(-a.v); }
__device__ __forceinline__ RF operator+(RF a, float b) { return RF(__fadd_rn(a.v, b)); }
__device__ __forceinline__ RF operator+(float a, RF b) { return RF(__fadd_rn(a, b.v)); }
__device__ __forceinline__ RF operator-(RF a, float b) { return RF(__fsub_rn(a.v, b)); }
__device__ __forceinline__ RF operator-(float a, RF b) { return RF(__fsub_rn(a, b.v)); }
__device__ __forceinline__ RF operator*(RF a, float b) { return RF(__fmul_rn(a.v, b)); }
__device__ __forceinline__ RF operator*(float a, RF b) { return RF(__fmul_rn(a, b.v)); }
__device__ __forceinline__ RF operator/(RF a, float b) { return RF(rf_div(a.v, b)); }
__device__ __forceinline__ RF operator/(float a, RF b) { return RF(rf_div(a, b.v)); }
__device__ __forceinline__ RF& operator+=(RF& a, RF b) { a = a + b; return a; }
__device__ __forceinline__ RF& operator-=(RF& a, RF b) { a = a - b; return a; }
__device__ __forceinline__ RF& operator*=(RF& a, RF b) { a = a * b; return a; }
__device__ __forceinline__ RF& operator/=(RF& a, RF b) { a = a / b; return a; }
__device__ __forceinline__ bool operator<(RF a, RF b) { return a.v < b.v; }
__device__ __forceinline__ bool operator>(RF a, RF b) { return a.v > b.v; }
__device__ __forceinline__ bool operator<=(RF a, RF b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>=(RF a, RF b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator<(RF a, float b) { return a.v < b; }
__device__ __forceinline__ bool operator>(RF a, float b) { return a.v > b; }
__device__ __forceinline__ bool operator<(float a, RF b) { return a < b.v; }
__device__ __forceinline__ bool operator>(float a, RF b) { return a > b.v; }
__device__ __forceinline__ bool operator!=(RF a, float b) { return a.v != b; }
__device__ __forceinline__ bool operator==(RF a, float b) { return a.v == b; }
__device__ __forceinline__ bool operator==(RF a, RF b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(RF a, RF b) { return a.v != b.v; }
__device__ __forceinline__ bool operator<=(RF a, float b) { return a.v <= b; }
__device__ __forceinline__ bool operator>=(RF a, float b) { return a.v >= b; }
__device__ __forceinline__ bool operator<=(float a, RF b) { return a <= b.v; }
__device__ __forceinline__ bool operator>=(float a, RF b) { return a >= b.v; }
__device__ __forceinline__ RF t_fabs(RF a) { return a.v < 0.f ? -a : a; }
__device__ __forceinline__ RF t_sqrt(RF a) { return RF(__fsqrt_rn(a.v)); }
__device__ __forceinline__ RF t_fmin(RF a, RF b) { return b.v < a.v ? b : a; }
__device__ __forceinline__ RF t_fmax(RF a, RF b) { return b.v > a.v ? b : a; }
__device__ __forceinline__ RF t_fmin(RF a, float b) { return b < a.v ? RF(b) : a; }
__device__ __forceinline__ RF t_fmax(RF a, float b) { return b > a.v ? RF(b) : a; }
__device__ __forceinline__ RF t_fmin(float a, RF b) { return t_fmin(b, a); }
__device__ __forceinline__ RF t_fmax(float a, RF b) { return t_fmax(b, a); }
#if defined(DK_ROLL_DEVICE) && !defined(DK_ROLL_RF)  // (boxbox.ROLL_DEVICE came first: RF's dk_roll here)
#define DK_ROLL_RF
template <>
struct dk_roll<RF> { static const int n = DK_CONTACT_ROLL >= 2 ? 1 : 0; };
#endif
