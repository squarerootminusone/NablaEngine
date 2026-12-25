// @section dev

// cylinder contacts (g1_engine.cylinder): MuJoCo Warp's plane_cylinder and sphere_cylinder over a scalar type
template <class T>
__device__ __forceinline__ T cyl_dot(const T* a, const T* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
template <class T>
__device__ __forceinline__ T cyl_safe_div(T x, T y) { return x / (y != 0.f ? y : T(1e-15f)); }

__device__ __forceinline__ float cyl_const(float x) { return x; }
__device__ __forceinline__ D1 cyl_const(D1 x) { return D1(x.v); }

// plane (point pp, unit normal n) and cylinder (centre c, unit axis, local x axis xax, radius r, half height hh):
// dist[4], pos[4][3]. The direction of the lowest rim point follows MuJoCo C (engine_collision_primitive.c
// mjc_PlaneCylinder): the tilt direction down to a tilt of 1e-15, the cylinder's x axis below. MuJoCo Warp switches
// to the world's x axis below a tilt of 1e-6, which turns the three support points of a cylinder standing on its cap.
template <class T>
__device__ void cyl_plane_t(const T* pp, const T* n, const T* c, const T* axis_in, const T* xax, T r, T hh, T* dist,
                            T* pos) {
  T ax[3] = {axis_in[0], axis_in[1], axis_in[2]};
  T prjaxis = cyl_dot(n, ax);
  if (prjaxis > 0.f) {  // the axis towards the plane
    for (int k = 0; k < 3; k++) ax[k] = -ax[k];
    prjaxis = -prjaxis;
  }
  T dc[3] = {c[0] - pp[0], c[1] - pp[1], c[2] - pp[2]};
  T dist0 = cyl_dot(dc, n);
  // -n without its axis component, ax (ax . n) - n, as ax x (ax x n): in float32 the first form loses the tilt to
  // rounding (its normal component is c * c - 1) once the axis is within 1e-3 of the normal
#ifdef DK_FP64_UNIT  // the double build checks against MuJoCo C: its order, vec = ax (ax . n) - n
  T vec[3] = {ax[0] * prjaxis - n[0], ax[1] * prjaxis - n[1], ax[2] * prjaxis - n[2]};
#else
  T w[3] = {ax[1] * n[2] - ax[2] * n[1], ax[2] * n[0] - ax[0] * n[2], ax[0] * n[1] - ax[1] * n[0]};
  T vec[3] = {ax[1] * w[2] - ax[2] * w[1], ax[2] * w[0] - ax[0] * w[2], ax[0] * w[1] - ax[1] * w[0]};
#endif
  T len_sqr = cyl_dot(vec, vec);
  if (len_sqr >= 1e-30f) {
    T s = cyl_safe_div(r, t_sqrt(len_sqr));
    for (int k = 0; k < 3; k++) vec[k] = vec[k] * s;
    // below a tilt of 1e-6 the direction's derivative (of order r / tilt) is dropped, as on MuJoCo Warp's branch
    if (!(len_sqr >= 1e-12f)) for (int k = 0; k < 3; k++) vec[k] = cyl_const(vec[k]);
  } else {  // the axis along the normal: the cylinder's x axis
    for (int k = 0; k < 3; k++) vec[k] = xax[k] * r;
  }
  T prjvec = cyl_dot(vec, n);
  for (int k = 0; k < 3; k++) ax[k] = ax[k] * hh;
  prjaxis = prjaxis * hh;
  dist[0] = dist0 + prjaxis + prjvec;  // the nearer cap's rim
  for (int k = 0; k < 3; k++) pos[k] = c[k] + vec[k] + ax[k] - n[k] * (dist[0] * 0.5f);
  dist[1] = dist0 - prjaxis + prjvec;  // the farther cap's rim
  for (int k = 0; k < 3; k++) pos[3 + k] = c[k] + vec[k] - ax[k] - n[k] * (dist[1] * 0.5f);
  T prjvec1 = -prjvec * 0.5f;
  T dist3 = dist0 + prjaxis + prjvec1;
  T vec1[3] = {vec[1] * ax[2] - vec[2] * ax[1], vec[2] * ax[0] - vec[0] * ax[2], vec[0] * ax[1] - vec[1] * ax[0]};
  T l1 = t_sqrt(cyl_dot(vec1, vec1));  // wp.normalize, then scaled by r sqrt(3) / 2
  T s1 = r * t_sqrt(3.f) * 0.5f;
  for (int k = 0; k < 3; k++) vec1[k] = (l1 > 0.f ? vec1[k] / l1 : T(0.f)) * s1;
  dist[2] = dist3;
  for (int k = 0; k < 3; k++) pos[6 + k] = c[k] + vec1[k] + ax[k] - vec[k] * 0.5f - n[k] * (dist3 * 0.5f);
  dist[3] = dist3;
  for (int k = 0; k < 3; k++) pos[9 + k] = c[k] - vec1[k] + ax[k] - vec[k] * 0.5f - n[k] * (dist3 * 0.5f);
}

// sphere (centre sp, radius sr) and cylinder (centre c, unit axis, radius cr, half height hh): dist, pos, normal n
// (sphere to cylinder); returns the centre distance of the sphere core (the tape's min_nu), infinity on a cap
template <class T>
__device__ T cyl_sphere_t(const T* sp, T sr, const T* c, const T* axis, T cr, T hh, T* dist, T* pos, T* n) {
  T vec[3] = {sp[0] - c[0], sp[1] - c[1], sp[2] - c[2]};
  T x = cyl_dot(vec, axis);
  T a_proj[3], p_proj[3];
  for (int k = 0; k < 3; k++) { a_proj[k] = axis[k] * x; p_proj[k] = vec[k] - a_proj[k]; }
  T p_proj_sqr = cyl_dot(p_proj, p_proj);
  bool side = t_fabs(x) < hh, cap = p_proj_sqr < cr * cr;
  if (side && cap) {
    T dist_cap = hh - t_fabs(x), dist_radius = cr - t_sqrt(p_proj_sqr);
    if (dist_cap < dist_radius) side = false; else cap = false;
  }
  T target[3], r2;
  if (side) {  // the axis point level with the sphere, radius cr
    for (int k = 0; k < 3; k++) target[k] = c[k] + a_proj[k];
    r2 = cr;
  } else if (cap) {  // plane_sphere on the cap's plane, the normal flipped
    T sg = x > 0.f ? T(1.f) : T(-1.f);
    T pc[3], pn[3];
    for (int k = 0; k < 3; k++) { pn[k] = axis[k] * sg; pc[k] = c[k] + axis[k] * (sg * hh); }
    T d[3] = {sp[0] - pc[0], sp[1] - pc[1], sp[2] - pc[2]};
    *dist = cyl_dot(d, pn) - sr;
    for (int k = 0; k < 3; k++) { pos[k] = sp[k] - pn[k] * (sr + 0.5f * *dist); n[k] = -pn[k]; }
    return T(__int_as_float(0x7f800000));
  } else {  // the rim's corner
    T inv_len = cyl_safe_div(T(1.f), t_sqrt(p_proj_sqr));
    T sx = x < 0.f ? T(-1.f) : T(1.f);  // wp.sign
    for (int k = 0; k < 3; k++) {
      p_proj[k] = p_proj[k] * (cr * inv_len);
      target[k] = c[k] + axis[k] * (sx * hh) + p_proj[k];
    }
    r2 = T(0.f);
  }
  T dir[3] = {target[0] - sp[0], target[1] - sp[1], target[2] - sp[2]};  // sphere_sphere(sp, sr, target, r2)
  T d = t_sqrt(cyl_dot(dir, dir));
  if (d == 0.f) { n[0] = T(1.f); n[1] = T(0.f); n[2] = T(0.f); }
  else for (int k = 0; k < 3; k++) n[k] = dir[k] / d;
  *dist = d - (sr + r2);
  for (int k = 0; k < 3; k++) pos[k] = sp[k] + n[k] * (sr + 0.5f * *dist);
  return d;
}

// the forward's and the replay's single float copies
__device__ __noinline__ void cyl_plane(const float* pp, const float* n, const float* c, const float* axis,
                                       const float* xax, float r, float hh, float* dist, float* pos) {
  cyl_plane_t<float>(pp, n, c, axis, xax, r, hh, dist, pos);
}
__device__ __forceinline__ void cyl_xaxis(const float* q, float* a) {  // a = q e_x (q = w, x, y, z), no contraction
  a[0] = __fsub_rn(1.f, __fmul_rn(2.f, __fadd_rn(__fmul_rn(q[2], q[2]), __fmul_rn(q[3], q[3]))));
  a[1] = __fmul_rn(2.f, __fadd_rn(__fmul_rn(q[1], q[2]), __fmul_rn(q[0], q[3])));
  a[2] = __fmul_rn(2.f, __fsub_rn(__fmul_rn(q[1], q[3]), __fmul_rn(q[0], q[2])));
}
__device__ __noinline__ float cyl_sphere(const float* sp, float sr, const float* c, const float* axis, float cr,
                                         float hh, float* dist, float* pos, float* n) {
  return cyl_sphere_t<float>(sp, sr, c, axis, cr, hh, dist, pos, n);
}

// @section adj_plane
    if (t2 == 5) {  // plane-cylinder (g1_engine.cylinder): the forward's contact `slot`, then its VJP over duals (the
      // cylinder's 6 pose directions; the frame is the plane's)
      float axis[3], xax[3], d4[4], p4[12];
      zaxis_rn(q2, axis);
      cyl_xaxis(q2, xax);
      cyl_plane(p1, n, p2, axis, xax, sz2[0], sz2[1], d4, p4);
      *dist = d4[slot];
      for (int k = 0; k < 3; k++) pos[k] = p4[3 * slot + k];
      make_frame(n, fr);
      if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
      if (cot) {
        D1 P[3], N[3];
        for (int t = 0; t < 3; t++) { P[t] = D1(p1[t]); N[t] = D1(n[t]); }
        for (int j = 0; j < 6; j++) {
          float ea[3] = {0.f, 0.f, 0.f}, ta[3], tx[3];
          ea[j % 3] = 1.f;
          cross(ea, axis, ta);
          cross(ea, xax, tx);
          D1 C[3], A[3], X[3], dd[4], pp[12];
          for (int t = 0; t < 3; t++) {
            C[t] = D1(p2[t], j < 3 && t == j ? 1.f : 0.f);
            A[t] = D1(axis[t], j >= 3 ? ta[t] : 0.f);
            X[t] = D1(xax[t], j >= 3 ? tx[t] : 0.f);
          }
          cyl_plane_t<D1>(P, N, C, A, X, D1(sz2[0]), D1(sz2[1]), dd, pp);
          float gj = cot[0] * dd[slot].d;
          for (int t = 0; t < 3; t++) gj += cot[1 + t] * pp[3 * slot + t].d;
          gb[6 + j] = gj;
        }
      }
      return br;
    }
// @section adj_sphere
  if (t1 == 1 && t2 == 5) {  // sphere-cylinder (g1_engine.cylinder): the forward's contact, then its VJP over duals
    // (the sphere's 3 and the cylinder's 6 pose directions)
    float axis[3], cn[3];
    zaxis_rn(q2, axis);
    *nu = cyl_sphere(p1, sz1[0], p2, axis, sz2[0], sz2[1], dist, pos, cn);
    make_frame(cn, fr);
    if (!(-0.5f < cn[1] && cn[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    if (cot) {
      float nbar[3];
      make_frame_vjp(fr, cot + 4, nbar);
      for (int j = 0; j < 12; j++) {
        const int g = j / 6, jj = j % 6;  // geom g (0: the sphere, 1: the cylinder), direction jj
        if (g == 0 && jj >= 3) continue;  // (a sphere's rotation moves nothing)
        float ea[3] = {0.f, 0.f, 0.f}, ta[3];
        ea[jj % 3] = 1.f;
        cross(ea, axis, ta);
        D1 S[3], C[3], A[3], dd, pp[3], nn[3];
        for (int t = 0; t < 3; t++) {
          S[t] = D1(p1[t], g == 0 && t == jj ? 1.f : 0.f);
          C[t] = D1(p2[t], g == 1 && jj < 3 && t == jj ? 1.f : 0.f);
          A[t] = D1(axis[t], g == 1 && jj >= 3 ? ta[t] : 0.f);
        }
        cyl_sphere_t<D1>(S, D1(sz1[0]), C, A, D1(sz2[0]), D1(sz2[1]), &dd, pp, nn);
        float gj = cot[0] * dd.d;
        for (int t = 0; t < 3; t++) gj += cot[1 + t] * pp[t].d + nbar[t] * nn[t].d;
        gb[j] = gj;
      }
    }
    return br;
  }
