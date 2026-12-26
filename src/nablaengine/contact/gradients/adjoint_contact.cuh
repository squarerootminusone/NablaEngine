// @section dev

// ---------------------------------------------------------------- impedance

// kbimp with the derivative of the impedance: k, b, imp from the forward's kbimp() itself (bitwise the same), and
// dimp = d imp / d pos on the branch kbimp took: sign(pos) imp_x / width, imp_x = (dmax - dmin) p y^(p-1) / m^(p-1)
// with (y, m) = (x, mid) for x <= mid and (1 - x, 1 - mid) above (x = |pos| / width); 0 where imp is constant (x <= 0,
// x >= 1, dmin == dmax) and where the forward's clamp to [dmin, dmax] changes the value (raw outside [dmin, dmax]; it
// only guards rounding). MuJoCo Warp's wp.clamp also drops the gradient when its float32 raw equals dmax, which happens
// for x within about 5e-4 of 1 (mjlab solimp; there imp_x is below 1e-3 of its peak): that float32 artifact is not
// copied. pow_imp: no powf for p = 1, 2
__device__ __forceinline__ void kbimp_d(const float* solref, const float* solimp, float pos, float h, float* k,
                                        float* b, float* imp, float* dimp) {
  kbimp(solref, solimp, pos, h, k, b, imp);
  float dmin = fminf(fmaxf(solimp[0], 1e-4f), 0.9999f), dmax = fminf(fmaxf(solimp[1], 1e-4f), 0.9999f);
  float width = fmaxf(1e-15f, solimp[2]), mid = fminf(fmaxf(solimp[3], 1e-4f), 0.9999f), power = fmaxf(1.f, solimp[4]);
  float x = fabsf(pos) / width, d = 0.f;
  if (!(dmin == dmax || solimp[2] <= 1e-15f) && x > 0.f && x < 1.f) {
    if (power == 1.f) d = dmax - dmin;
    else {
      bool lo = x <= mid;  // the forward's raw (unclamped) value on this branch, for the clamp test
      float raw = imp_raw(x, dmin, dmax, mid, power, lo);
      // 1 - x as (width - |pos|) / width: no cancellation of x's rounding near x = 1 (the derivative only)
      float y = lo ? x : (width - fabsf(pos)) / width, ym = lo ? mid : 1.f - mid;
      if (raw >= dmin && raw <= dmax) d = power * pow_imp(y, power - 1.f) / pow_imp(ym, power - 1.f) * (dmax - dmin);
    }
  }
  *dimp = (pos < 0.f ? -d : d) / width;
}

// row impedance D = 1 / max(R, 1e-15), R = invw (1 - imp) / imp (the forward's expression in substep_pre), and its
// derivative dD = dimp / (invw (1 - imp)^2) (0 where the floor acts): with kbimp_d's dimp, dD = dD / dpos
__device__ __forceinline__ void efc_D_d(float invw, float imp, float dimp, float* D, float* dD) {
  float R = invw * (1.f - imp) / imp, om = 1.f - imp;
  *D = efc_D(invw, imp);  // the forward's (step.py)
  *dD = R > 1e-15f ? dimp / (invw * om * om) : 0.f;
}

// ---------------------------------------------------------------- joint limits

// one joint-limit row of hinge dof i in its quadratic zone (the tape's zone bit; inactive rows contribute nothing).
// sigma = +1 at the lower limit (pos = q_i - lo, J = +e_i), -1 at the upper (pos = hi - q_i, J = -e_i); a, v, lam: the
// dof's a*, qvel and lambda; k, b, imp, dimp from kbimp_d(c_jsolref, c_jsolimp, pos), D, dD from
// efc_D_d(c_dinvw[i], ...). x = J a* - aref = sigma a + k imp pos + b sigma v, Psi_e = D x sigma lam. Out: the row's
// terms of P_phi,i = dPsi_e / dq_i (through pos; MuJoCo Warp's res_dof of the row) and P_v,i = dPsi_e / dv_i (res_qvel)
__device__ __forceinline__ void limit_row_vjp(float sigma, float pos, float a, float v, float lam, float k, float b,
                                              float imp, float dimp, float D, float dD, float* Pphi, float* Pv) {
  float x = sigma * a + k * imp * pos + b * (sigma * v);
  *Pphi = lam * (dD * x + D * (k * (imp + dimp * pos)));
  *Pv = D * b * lam;
}

// ---------------------------------------------------------------- contact rows

// Psi_c VJP of one contact. In: the contact point's motions V_v = J_p v, V_a = J_p a*, V_lam = J_p lam (world, body 2
// relative to body 1), the frame fr (rows n, t1, t2), friction mu, condim dim (1 or 3), zone (bit e: row e on its
// quadratic zone, the tape's bits of the contact's rows), the distance d and its rows' impedance (one D for all rows of
// a contact): k, b, imp, dimp from kbimp_d(PSOLREF, PSOLIMP, d), D, dD from efc_D_d(invw_c, ...).
// Psi_c = sum_{e in zone} D x_e (u_e . V_lam), x_e = u_e . V_a + k imp d + b u_e . V_v.
// Out: W_v, W_a, W_lam = dPsi_c / dV_* (W_v = b W_a),
// dbar = dPsi_c / dd = sum_e (u_e . V_lam) [dD x_e + D k (imp + dimp d)], frbar = dPsi_c / dfr (rows nbar, t1bar,
// t2bar; from ubar_e = D x_e V_lam + D (u_e . V_lam)(V_a + b V_v)). A contact with no row in its zone has Psi_c = 0 and
// all outputs zero (MuJoCo Warp's _contact_any_active).
__device__ __forceinline__ void contact_psi_vjp(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                float mu, int dim, unsigned zone, float d, float D, float dD, float k,
                                                float b, float imp, float dimp, float* Wv, float* Wa, float* Wl,
                                                float* dbar, float* frbar
#if HAS_CONDIM4
                                                , const float* Ov, const float* Oa, const float* Ol, float mus,
                                                float* AWv, float* AWa, float* AWl
#endif
                                                ) {
  float vf[3], af[3], lf[3];  // frame components
#pragma unroll
  for (int j = 0; j < 3; j++) {
    vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl);
  }
  float g = k * imp * d, gd = k * (imp + dimp * d);  // the reference acceleration's position term and its d-derivative
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f}, db = 0.f;  // frame components of W_lam, W_a
#pragma unroll
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    float sm = (e & 1) ? -mu : mu;  // u_e = n + sm t_t (condim 1: n)
    float uv = vf[0], ua = af[0], ul = lf[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; ul += sm * lf[t]; }
    float x = ua + g + b * uv, Dx = D * x, Dl = D * ul;
    cl[0] += Dx; ca[0] += Dl;
    if (dim >= 3) { cl[t] += sm * Dx; ca[t] += sm * Dl; }
    db += ul * (dD * x + D * gd);
  }
#if HAS_CONDIM4
  // condim 4: the spin rows u = n +- mus r (rows 4, 5), r the normal's angular row: on the contact's relative angular
  // motions Om (n . Om_v, n . Om_a, n . Om_lam); their weights on the angular columns AW = (aw n) and n's cotangent
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
#pragma unroll
    for (int e = 4; e < 6; e++) {
      if (!((zone >> e) & 1u)) continue;
      const float sm = (e & 1) ? -mus : mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl;
      const float x = ua + g + b * uv, Dx = D * x, Dl = D * ul;
      cl[0] += Dx; ca[0] += Dl;
      awl += sm * Dx; awa += sm * Dl;
      db += ul * (dD * x + D * gd);
    }
  }
#pragma unroll
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
#pragma unroll
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
#pragma unroll
  for (int j = 0; j < 3; j++)
#pragma unroll
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
#pragma unroll
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = db;
}

#if HAS_CONDIM6 && !defined(ELLIPTIC)
// rolling row e (6 .. 9: u = n +- mur r_t, r_t the angular row of tangent t = (e - 4) / 2) of a condim-6 contact on its
// motions V and relative angular motions Om (contact_psi_vjp): u . V_v, u . V_a, u . V_lam into uu; returns +-mur
__device__ __forceinline__ float roll_row(int e, float mur, const float* fr, const float* Vv, const float* Va,
                                          const float* Vl, const float* Ov, const float* Oa, const float* Ol, float* uu) {
  const float* r = fr + 3 * ((e >> 1) - 2);
  const float sm = (e & 1) ? -mur : mur;
  uu[0] = dot3(fr, Vv) + sm * dot3(r, Ov);
  uu[1] = dot3(fr, Va) + sm * dot3(r, Oa);
  uu[2] = dot3(fr, Vl) + sm * dot3(r, Ol);
  return sm;
}
// contact_psi_vjp's terms of the rolling rows, added to its outputs (the rows are independent: the pyramid's Psi_c is
// their sum)
__device__ __forceinline__ void contact_roll_vjp(const float* Vv, const float* Va, const float* Vl, const float* Ov,
                                                 const float* Oa, const float* Ol, const float* fr, float mur,
                                                 unsigned zone, float d, float D, float dD, float k, float b, float imp,
                                                 float dimp, float* Wv, float* Wa, float* Wl, float* AWv, float* AWa,
                                                 float* AWl, float* dbar, float* frbar) {
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  float cl = 0.f, ca = 0.f, rl[2] = {0.f, 0.f}, ra[2] = {0.f, 0.f}, db = 0.f;  // on n, on the tangents' angular rows
#pragma unroll
  for (int e = 6; e < 10; e++) {
    if (!((zone >> e) & 1u)) continue;
    float uu[3];
    const float sm = roll_row(e, mur, fr, Vv, Va, Vl, Ov, Oa, Ol, uu);
    const float x = uu[1] + g + b * uu[0], Dx = D * x, Dl = D * uu[2];
    cl += Dx; ca += Dl;
    rl[(e >> 1) - 3] += sm * Dx; ra[(e >> 1) - 3] += sm * Dl;
    db += uu[2] * (dD * x + D * gd);
  }
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const float al = rl[0] * fr[3 + i] + rl[1] * fr[6 + i], aa = ra[0] * fr[3 + i] + ra[1] * fr[6 + i];
    Wl[i] += cl * fr[i]; Wa[i] += ca * fr[i]; Wv[i] += b * ca * fr[i];
    AWl[i] += al; AWa[i] += aa; AWv[i] += b * aa;
    const float oab = Oa[i] + b * Ov[i];
    frbar[i] += cl * Vl[i] + ca * (Va[i] + b * Vv[i]);
    frbar[3 + i] += rl[0] * Ol[i] + ra[0] * oab;
    frbar[6 + i] += rl[1] * Ol[i] + ra[1] * oab;
  }
  *dbar += db;
}
#endif
#if HAS_CONDIM6 && defined(ELLIPTIC)
// an elliptic contact's frame rows j (n, t1, t2 on its motions V; n, t1, t2 on its relative angular motions Om) in a
// condim-6 build: x = J a* - aref, l = J lam, the frictions f; the rows the contact lacks have x = l = 0. mur 0: none
// of the rolling rows. Returns the row count
__device__ __forceinline__ int ell6_rows(const float* Vv, const float* Va, const float* Vl, const float* fr, float fric,
                                         int dim, float d, float k, float b, float imp, const float* Ov, const float* Oa,
                                         const float* Ol, float f3, float mur, float* x, float* l, float* f) {
  const int nr = dim < 3 ? 1 : (dim == 4 ? (mur > 0.f ? 6 : 4) : 3);
#pragma unroll
  for (int j = 0; j < 6; j++) {
    const float *r = fr + 3 * (j % 3), *Mv = j < 3 ? Vv : Ov, *Ma = j < 3 ? Va : Oa, *Ml = j < 3 ? Vl : Ol;
    x[j] = j < nr ? dot3(r, Ma) + b * dot3(r, Mv) : 0.f;
    l[j] = j < nr ? dot3(r, Ml) : 0.f;
    f[j] = j == 0 ? 0.f : (j < 3 ? fric : (j == 3 ? f3 : mur));
  }
  x[0] += k * imp * d;
  return nr;
}
#endif

// one support dof i of a contact: s = +1 on body 2's chain, -1 on body 1's (the dofs on exactly one chain); col = the
// dof's point-Jacobian column at the contact point p (rotational dof: z x (p - x), z its world axis, x its anchor: the
// origin X_b(i) of its body, X_1 for the three root rotations; root translation k: e_k, rot = false); v, a, lam: the
// dof's qvel, a* and lambda; W_* from contact_psi_vjp. Returns the dof's P_v term s col . W_v. With
// G = s (v W_v + a W_a + lam W_lam) = dPsi_c / dcol (MuJoCo Warp's _contact_scatter G), a rotational dof adds the pose
// cotangents of its body (root rotations: body 1) fbar += z x G, tbar += z x ((p - x) x G), and pbar += G x z (the
// contact point's cotangent through the Jacobian; contact_pbar_motion gives its sum over the support in closed form)
__device__ __forceinline__ float contact_dof_vjp(float s, const float* col, float v, float a, float lam,
                                                 const float* Wv, const float* Wa, const float* Wl, bool rot,
                                                 const float* z, const float* x, const float* p, float* fbar,
                                                 float* tbar, float* pbar) {
  if (rot) {
    float G[3], r[3], u[3], w[3], t[3];
#pragma unroll
    for (int k = 0; k < 3; k++) { G[k] = s * (v * Wv[k] + a * Wa[k] + lam * Wl[k]); r[k] = p[k] - x[k]; }
    cross(z, G, u);
    cross(r, G, w);
    cross(z, w, t);
#pragma unroll
    for (int k = 0; k < 3; k++) { fbar[k] += u[k]; tbar[k] += t[k]; pbar[k] -= u[k]; }
  }
  return s * dot3(col, Wv);
}

// the contact point's cotangent through the Jacobian, summed over the support: sum_i G_i x z_i = W_v x Om_v
// + W_a x Om_a + W_lam x Om_lam with Om_* = sum over the rotational support dofs of s_i z_i (v_i, a*_i, lam_i): the
// angular parts of the contact's relative spatial motions (MuJoCo Warp's contact_V / A / Z top); adds to pbar
__device__ __forceinline__ void contact_pbar_motion(const float* Wv, const float* Wa, const float* Wl, const float* Omv,
                                                    const float* Oma, const float* Oml, float* pbar) {
  float u[3];
  cross(Wv, Omv, u);
  for (int k = 0; k < 3; k++) pbar[k] += u[k];
  cross(Wa, Oma, u);
  for (int k = 0; k < 3; k++) pbar[k] += u[k];
  cross(Wl, Oml, u);
  for (int k = 0; k < 3; k++) pbar[k] += u[k];
}

// ---------------------------------------------------------------- collision geometry

// kappa(nu) of the sphere core's normal derivative kappa (I - n n') (DK_ADJ_NORMAL)
__device__ __forceinline__ float adj_kappa(float nu) {
#if DK_ADJ_NORMAL == 0
  return 1.f / nu;  // exact: (I - n n') / nu, MuJoCo Warp
#elif DK_ADJ_NORMAL == 1
  return 0.f;  // frame frozen in the backward (distance and contact point keep their derivatives)
#elif DK_ADJ_NORMAL == 2
  return 1.f / fmaxf(nu, DK_ADJ_NORMAL_EPS);  // regularized: exact for nu >= eps, continuous in nu
#else
  return nu < DK_ADJ_NORMAL_EPS ? 0.f : 1.f / nu;  // frozen below eps only
#endif
}

// kappa(nu) nu: the factor of the normal's derivative where it is written without 1 / nu (capsule-capsule, both
// parameters free); 1 for the exact derivative
__device__ __forceinline__ float adj_kappa_nu(float nu) {
#if DK_ADJ_NORMAL == 0
  return 1.f;
#elif DK_ADJ_NORMAL == 1
  return 0.f;
#elif DK_ADJ_NORMAL == 2
  return nu / fmaxf(nu, DK_ADJ_NORMAL_EPS);
#else
  return nu < DK_ADJ_NORMAL_EPS ? 0.f : 1.f;
#endif
}

// make_frame VJP: fr = make_frame(n) (rows n, b, c; b = normalize(e - n (n . e)), e = e_y if -0.5 < n_y < 0.5 else e_z,
// c = n x b; n a unit vector), frbar = dL/d(n, b, c) -> nbar = dL/dn (the frame's own n row included):
// nbar = nbar_0 + b x cbar, btot = bbar + cbar x n, bt = (I - b b') btot / beta, nbar -= (n . e) bt + e (n . bt)
__device__ __forceinline__ void make_frame_vjp(const float* fr, const float* frbar, float* nbar) {
  const float *n = fr, *b = fr + 3, *cb = frbar + 6;
  bool ey = -0.5f < n[1] && n[1] < 0.5f;  // the forward's test
  float ne = ey ? n[1] : n[2], bt[3] = {-n[0] * ne, (ey ? 1.f : 0.f) - n[1] * ne, (ey ? 0.f : 1.f) - n[2] * ne};
  float beta = sqrtf(dot3(bt, bt)), u[3], w[3];
  cross(cb, n, u);
  for (int k = 0; k < 3; k++) u[k] += frbar[3 + k];  // btot
  float bu = dot3(b, u);
  for (int k = 0; k < 3; k++) bt[k] = (u[k] - b[k] * bu) / beta;
  cross(b, cb, w);
  float nb = dot3(n, bt);
  for (int k = 0; k < 3; k++) nbar[k] = frbar[k] + w[k] - ne * bt[k];
  nbar[ey ? 1 : 2] -= nb;
}

// sphere core VJP: (dist, pos, n) = sphere_sphere(c1, r1, c2, r2), i.e. nu = |c2 - c1|, n = (c2 - c1) / nu,
// dist = nu - r1 - r2, pos = c1 + n (r1 + dist / 2). In: n, nu, dist, r1 and the cotangents dbar, pbar, nbar (nbar: the
// normal's own, e.g. make_frame_vjp's). Adds c1bar, c2bar: v = c2 - c1, vbar = n dtot + kappa(nu) (I - n n') ntot with
// ntot = nbar + (r1 + dist / 2) pbar, dtot = dbar + (n . pbar) / 2; c2bar += vbar, c1bar += pbar - vbar. nu = 0
// (n = e_x): no derivative through v (MuJoCo Warp's safe_sqrt)
__device__ __forceinline__ void sphere_core_vjp(const float* n, float nu, float dist, float r1, float dbar,
                                                const float* pbar, const float* nbar, float* c1bar, float* c2bar) {
  float hp = r1 + 0.5f * dist, vb[3] = {0.f, 0.f, 0.f};
  if (nu > 0.f) {
    float nt[3], dt = dbar + 0.5f * dot3(n, pbar), kap = adj_kappa(nu);
    for (int k = 0; k < 3; k++) nt[k] = nbar[k] + hp * pbar[k];
    float nn = dot3(n, nt);
    for (int k = 0; k < 3; k++) vb[k] = n[k] * dt + kap * (nt[k] - n[k] * nn);
  }
  for (int k = 0; k < 3; k++) { c2bar[k] += vb[k]; c1bar[k] += pbar[k] - vb[k]; }
}

// One contact's geometry from the two geoms' world poses (geom_poses: s.gx, s.gq): the replay and, with cot, its VJP.
// t1 <= t2: engine geom types of the pair's geoms g1, g2 (0 plane, 1 sphere, 2 capsule; c_gtype[PG1 / PG2]), sz1, sz2
// their sizes (c_gsize + 3 g), slot: the tape's (plane-capsule end 0: +axis, 1: -axis; parallel capsule-capsule
// candidate 0..3; else 0). Replay (always): dist, pos[3], fr[9] = the forward's (collide_pair) bitwise, and nu = the
// sphere core's centre distance |c2 - c1| before the radii (the tape's min_nu; +inf for plane contacts): by collide_pair's
// own functions (step.py: zaxis_rn, plane_point, plane_capsule_frame, capsule_end, segment_point, capcap_*,
// sphere_sphere, make_frame; explicit roundings, so the same bits in this kernel as in the forward's). The primitive's
// branches are decided again here, on that arithmetic (sphere-capsule t clamp, capsule-capsule clamp cascade with its
// free set, plane-capsule frame fallback, make_frame's basis), as MuJoCo Warp's _narrowphase_recompute does. cot (null:
// replay only) = (dbar, pbar[3], frbar[9]) = dL/d(dist, pos, frame rows); then gb[12] = (xbar1, tbar1,
// xbar2, tbar2): the geoms' pose cotangents (world; torque form, see the module docstring); the plane's are 0. The
// normal derivative of the sphere core follows DK_ADJ_NORMAL. Returns the ADJ_BR_* branch bits, -1 for a type
// combination without a VJP (boxes; the replay outputs are then undefined). One copy of the code: called twice per
// contact by the adjoint (replay before the row VJPs, VJP after)
__device__ __noinline__ int adj_contact_geom(int t1, int t2, int slot, const float* p1, const float* q1,
                                             const float* sz1, const float* p2, const float* q2, const float* sz2,
                                             float* dist, float* pos, float* fr, float* nu, const float* cot,
                                             float* gb) {
  int br = 0;
  *nu = __int_as_float(0x7f800000);
  if (cot)
    for (int k = 0; k < 12; k++) gb[k] = 0.f;
  if (t1 == 0) {  // plane (the floor, static): normal = its z axis; the frame does not depend on the other geom...
    float n[3];
    zaxis_rn(q1, n);
    if (t2 == 1) {  // plane-sphere
      *dist = plane_point(p1, n, p2, sz2[0], pos);
      make_frame(n, fr);
      if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
      if (cot) {  // xbar_s = pbar + n (dbar - (n . pbar) / 2); the frame is constant
        float pn = dot3(n, cot + 1);
        for (int k = 0; k < 3; k++) gb[6 + k] = cot[1 + k] + n[k] * (cot[0] - 0.5f * pn);
      }
      return br;
    }
    if (t2 != 2) return -1;
    // plane-capsule: ...except here, where t1 follows the capsule axis projected on the plane (fallback when short)
    float axis[3];
    zaxis_rn(q2, axis);
    const float bn = plane_capsule_frame(n, axis, fr), *b = fr + 3;
    if (bn < 1e-6f) {  // the forward's test (plane_capsule_frame)
      br |= ADJ_BR_FALLBACK;
      if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    }
    float sg = slot == 0 ? 1.f : -1.f, ce[3];  // the end slot (the forward's e)
    capsule_end(p2, axis, sz2[1], slot, ce);
    *dist = plane_point(p1, n, ce, sz2[0], pos);
    if (cot) {  // end ce = x_c + sg l a: cbar = pbar + n (dbar - (n . pbar) / 2); abar = sg l cbar + frame part
      float pn = dot3(n, cot + 1), ab[3], u[3];
      for (int k = 0; k < 3; k++) {
        gb[6 + k] = cot[1 + k] + n[k] * (cot[0] - 0.5f * pn);
        ab[k] = sg * sz2[1] * gb[6 + k];
      }
      if (!(br & ADJ_BR_FALLBACK)) {  // t1 = normalize(a - n (n . a)), t2 = n x t1: btot = t1bar + t2bar x n, then
        cross(cot + 10, n, u);       // abar += (I - n n') (I - t1 t1') btot / beta
        for (int k = 0; k < 3; k++) u[k] += cot[7 + k];
        float bu = dot3(b, u);
        for (int k = 0; k < 3; k++) u[k] -= b[k] * bu;
        float un = dot3(n, u);
        for (int k = 0; k < 3; k++) ab[k] += (u[k] - n[k] * un) / bn;
      }
      cross(axis, ab, gb + 9);
    }
    return br;
  }
  float n[3], c1b[3] = {0.f, 0.f, 0.f}, c2b[3] = {0.f, 0.f, 0.f}, nb[3];
  if (t1 == 1 && t2 == 1) {  // sphere-sphere: the core on the centres
    *nu = sphere_sphere(p1, sz1[0], p2, sz2[0], dist, pos, n);
    make_frame(n, fr);
    if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    if (cot) {
      make_frame_vjp(fr, cot + 4, nb);
      sphere_core_vjp(n, *nu, *dist, sz1[0], cot[0], cot + 1, nb, gb, gb + 6);
    }
    return br;
  }
  if (t1 == 1 && t2 == 2) {  // sphere-capsule: closest point A + t B of the segment, then the core
    float axis[3], a[3], ab[3], ap[3], pt[3], gam, t;  // gam: MuJoCo Warp's 1e-6 regularizer (kept)
    zaxis_rn(q2, axis);
    const float raw = segment_point(p1, p2, axis, sz2[1], a, ab, ap, &gam, &t, pt);
    *nu = sphere_sphere(p1, sz1[0], pt, sz2[0], dist, pos, n);
    make_frame(n, fr);
    if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    bool free_t = raw >= 0.f && raw < 1.f;  // wp.clamp passes the gradient for lo <= raw < hi
    if (free_t) br |= ADJ_BR_FREE2;
    if (cot) {
      make_frame_vjp(fr, cot + 4, nb);
      sphere_core_vjp(n, *nu, *dist, sz1[0], cot[0], cot + 1, nb, gb, c2b);  // c2b = ptbar
      float Ab[3], Bb[3], tb = dot3(ab, c2b);
      for (int k = 0; k < 3; k++) { Ab[k] = c2b[k]; Bb[k] = t * c2b[k]; }
      if (free_t) {  // t = (x_s - A) . B / gam: alpha bar, gam bar
        float al = tb / gam, gm = -t * tb / gam;
        for (int k = 0; k < 3; k++) {
          gb[k] += al * ab[k]; Ab[k] -= al * ab[k]; Bb[k] += al * ap[k] + 2.f * gm * ab[k];
        }
      }
      float abar[3];  // A = x_c - l a, B = 2 l a
      for (int k = 0; k < 3; k++) { gb[6 + k] = Ab[k]; abar[k] = sz2[1] * (2.f * Bb[k] - Ab[k]); }
      cross(axis, abar, gb + 9);
    }
    return br;
  }
  if (t1 != 2 || t2 != 2) return -1;
  // capsule-capsule: segment parameters (x1, x2) by the forward's clamp cascade (or the parallel candidate `slot`); the
  // free ones solve their rows of G x = h, G = [ma mb; mb mc], h = (u, v), the others are fixed at +-1
  CapCap cc;
  capcap_setup(p1, q1, sz1[1], p2, q2, sz2[1], cc);
  const float *a1 = cc.a1, *a2 = cc.a2, *dif = cc.dif;
  const float ma = cc.ma, mb = cc.mb, mc = cc.mc, det = cc.det;
  float x1, x2, raw;
  bool f1, f2;  // a clamp to [-1, 1] leaves x free for -1 <= raw < 1 (wp.clamp's gradient rule)
  if (fabsf(det) >= 1e-15f) capcap_params(cc, &x1, &x2, &f1, &f2, &raw);
  else {  // parallel: candidate e = slot of the forward's loop
    br |= ADJ_BR_PARALLEL;
    capcap_candidate(cc, slot, &x1, &x2, &f1, &f2, &raw);
  }
  (void)raw;
  if (f1) br |= ADJ_BR_FREE1;
  if (f2) br |= ADJ_BR_FREE2;
  *nu = capcap_core(p1, p2, cc, x1, x2, sz1[0], sz2[0], dist, pos, n);
  make_frame(n, fr);
  if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
  if (cot) {
    make_frame_vjp(fr, cot + 4, nb);
    // c_k = x_k + s_k x_k: xbar_k += cbar_k, sbar_k += x_k cbar_k, x_k bar = s_k . cbar_k (free ones only); then
    // z = G_FF^-1 xbar_F (0 off F), hbar = z, Gbar = -z x' (sym.): mabar = -z1 x1, mbbar = -(z1 x2 + z2 x1),
    // mcbar = -z2 x2
    float s1b[3], s2b[3], xb1, xb2, w[3];
    cross(a1, a2, w);
    float ww = dot3(w, w);  // = det = ma mc - mb^2 without its cancellation
    // exactly parallel float32 axes can still take the non-parallel branch (det is FMA rounding noise, >= 1e-15): w
    // is then 0, so below sin^2(theta) = 1e-12 the general chain runs and G is inverted with the forward's det, as
    // MuJoCo Warp does (large but finite)
    bool wok = ww > 1e-12f * ma * mc;
#if DK_ADJ_PARALLEL
    // near parallel with both parameters free (DK_ADJ_PARALLEL): the closest points slide along the axes
    // with derivatives of order nu / sin^2(theta) (a tilt of one axis against the other), the normal n = sg w / |w|
    // turns with 1 / sin(theta). Below the threshold x1, x2 are held constant (no z through G^-1, the general chain
    // below): the contact moves with the two material points p_k + a_k x_k, its frame by the sphere core's
    // kappa(nu) (I - n n'). By the envelope theorem the distance's derivative stays the exact one (d dist / dx = 0 at
    // the interior minimum); what is approximated is the contact point's sliding and the normal's turning
    if (f1 && f2 && ww < DK_ADJ_PARALLEL_EPS * ma * mc) f1 = f2 = false;
#endif
    if (f1 && f2 && *nu > 0.f && wok) {
      // both parameters free (C0): c2 - c1 is normal to both axes, so n = sg w / |w| exactly and the normal's
      // derivative goes to the axes alone, dn = sg (I - n n') dw / |w|. The general chain (sphere_core_vjp, then x
      // through G) gives the same in exact arithmetic but as a sum of terms of order 1/nu that cancel to order 1
      // (relative errors up to 1e-3 at nu = 5 mm in float32); here no 1/nu appears. DK_ADJ_NORMAL scales the normal
      // path by kappa(nu) nu
      const float* pb = cot + 1;
      float hp = sz1[0] + 0.5f * (*dist), dt = cot[0] + 0.5f * dot3(n, pb), t[3], u1[3], u2[3];
      for (int k = 0; k < 3; k++) t[k] = nb[k] + hp * pb[k];
      float nt = dot3(n, t), f = adj_kappa_nu(*nu) * rsqrtf(ww);
      if (dot3(n, w) < 0.f) f = -f;
      for (int k = 0; k < 3; k++) t[k] = f * (t[k] - n[k] * nt);  // sg (I - n n') ntot / |w|
      cross(a2, t, u1);
      cross(t, a1, u2);
      for (int k = 0; k < 3; k++) {  // radial: dnu = n . (dc2 - dc1) with n . s_k dx_k = 0; pos = c1 + n (r1 + d / 2)
        c2b[k] = n[k] * dt; c1b[k] = pb[k] - c2b[k];
        s1b[k] = x1 * c1b[k] + u1[k]; s2b[k] = x2 * c2b[k] + u2[k];
      }
      xb1 = dot3(a1, pb); xb2 = 0.f;  // only pos moves with x1 (c1); the distance and the normal are stationary in x
    } else {
      sphere_core_vjp(n, *nu, *dist, sz1[0], cot[0], cot + 1, nb, c1b, c2b);
      for (int k = 0; k < 3; k++) { s1b[k] = x1 * c1b[k]; s2b[k] = x2 * c2b[k]; }
      xb1 = f1 ? dot3(a1, c1b) : 0.f; xb2 = f2 ? dot3(a2, c2b) : 0.f;
    }
    float z1 = 0.f, z2 = 0.f;
    float gd = wok ? ww : det;
    if (f1 && f2) { z1 = (mc * xb1 - mb * xb2) / gd; z2 = (ma * xb2 - mb * xb1) / gd; }
    else if (f1) z1 = xb1 / ma;
    else if (f2) z2 = xb2 / mc;
    float mab = -z1 * x1, mbb = -(z1 * x2 + z2 * x1), mcb = -z2 * x2, db[3];
    for (int k = 0; k < 3; k++) {  // ma = s1.s1, mb = -s1.s2, mc = s2.s2, u = -s1.dif, v = s2.dif, dif = x_1 - x_2
      s1b[k] += 2.f * mab * a1[k] - mbb * a2[k] - z1 * dif[k];
      s2b[k] += 2.f * mcb * a2[k] - mbb * a1[k] + z2 * dif[k];
      db[k] = -z1 * a1[k] + z2 * a2[k];
      gb[k] = c1b[k] + db[k];
      gb[6 + k] = c2b[k] - db[k];
    }
    cross(a1, s1b, gb + 3);  // s_k = l_k R_k e_z: tbar_k = s_k x sbar_k
    cross(a2, s2b, gb + 9);
  }
  return br;
}

// adj_contact_geom for contact (pair, slot) of the engine's pair table, from the collision geoms' world poses
// gx[NGEOMC][3], gq[NGEOMC][4] (struct Sim's gx / gq layout, or the adjoint's copy)
__device__ __forceinline__ int adj_pair_geom(int pair, int slot, const float (*gx)[3], const float (*gq)[4],
                                             float* dist, float* pos, float* fr, float* nu, const float* cot,
                                             float* gb) {
  int g1 = PG1(pair), g2 = PG2(pair);
  return adj_contact_geom(c_gtype[g1], c_gtype[g2], slot, gx[g1], gq[g1], c_gsize + 3 * g1, gx[g2], gq[g2],
                          c_gsize + 3 * g2, dist, pos, fr, nu, cot, gb);
}

// a geom's pose cotangent (xbar, tbar = gb + 6 j of adj_contact_geom) onto its body's:
// x_g = X_b + R_b g0, R_g = R_b R_g0, so fbar_b += xbar, tbar_b += tbar + (x_g - X_b) x xbar; xg, Xb: the geom's centre
// and the body origin (the world body takes no cotangent: skip it)
__device__ __forceinline__ void geom_to_body_vjp(const float* xg, const float* Xb, const float* xbar, const float* tbar,
                                                 float* fbar_b, float* tbar_b) {
  float r[3] = {xg[0] - Xb[0], xg[1] - Xb[1], xg[2] - Xb[2]}, u[3];
  cross(r, xbar, u);
  for (int k = 0; k < 3; k++) { fbar_b[k] += xbar[k]; tbar_b[k] += tbar[k] + u[k]; }
}
// @section terrain

// A terrain contact (virtual pair NPAIR + t: geom 1 the static terrain, geom 2 the robot geom of type gt, size sz, pose
// p2 / q2) with tape slot k | element << 8 (aux: a native heightfield contact's candidate, the tape's taux): the replay (dist, pos, fr: the forward's bits, by the same __noinline__
// geometry, step.TERRAIN_DEVICE) and, with cot = (dbar, pbar, frbar), gb[6..11] = the robot geom's pose cotangents
// (gb[0..5] = 0). The contact's point on the robot geom is a material point c = p2 + w l axis: the sphere centre (w = 0),
// a capsule_box candidate (w: its segment parameter) or a heightfield sample point (w fixed); w is held constant (exact
// at the segment ends and for the distance at an interior minimum, by the envelope theorem; the candidate's sliding
// along the axis is left out). Box: dist = |c_l - clamp(c_l)| - r with the normal u = (c_l - cl) / |.| (outside, in the
// box frame; its derivative (I - u u') P / |.| on the clamped axes P, scaled as the sphere core's: adj_kappa), or the
// nearest face's constant normal (inside); heightfield: the triangle's plane, dist = n . c - const, constant normal.
// Either way pos = c - n (r + dist / 2) up to the clamped part. Returns the ADJ_BR_* bits (-1: not a contact)
// (NablaMimic 0015) a contact from an EPA face's support pairs (world): prism points P (fixed), the shape's S
__device__ __forceinline__ bool hf_face_contact(const float (*P)[3], const float (*S)[3], float* dist, float* pos,
                                                float* n, float* sig) {
  float w[3][3], e1[3], e2[3], nf[3], fp[3];
  for (int k = 0; k < 3; k++)
    for (int t = 0; t < 3; t++) w[k][t] = P[k][t] - S[k][t];
  for (int t = 0; t < 3; t++) { e1[t] = w[1][t] - w[0][t]; e2[t] = w[2][t] - w[0][t]; }
  cross(e1, e2, nf);
  const float nn = dot3(nf, nf);
  if (!(nn > 1e-30f)) return false;
  const float s = dot3(nf, w[0]) / nn;
  for (int t = 0; t < 3; t++) fp[t] = nf[t] * s;  // the origin's projection on the face
  float v2[3];
  for (int t = 0; t < 3; t++) v2[t] = fp[t] - w[0][t];
  const float d00 = dot3(e1, e1), d01 = dot3(e1, e2), d11 = dot3(e2, e2), d20 = dot3(v2, e1), d21 = dot3(v2, e2);
  const float den = d00 * d11 - d01 * d01;
  if (!(den > 1e-6f * d00 * d11)) return false;  // (a face near a line: its weights ill-conditioned)
  const float l1 = (d11 * d20 - d01 * d21) / den, l2 = (d00 * d21 - d01 * d20) / den, l0 = 1.f - l1 - l2;
  float x1[3], x2[3];
  for (int t = 0; t < 3; t++) {
    x1[t] = l0 * P[0][t] + l1 * P[1][t] + l2 * P[2][t];
    x2[t] = l0 * S[0][t] + l1 * S[1][t] + l2 * S[2][t];
  }
  // x1 - x2 = fp = nf s: n = sign(s) nf / |nf|, dist = -|s| |nf|; the sign held from the unperturbed face (sig), so
  // that a barely penetrating contact stays smooth when the difference moves the origin across the face
  const float il = 1.f / sqrtf(nn);
  if (*sig == 0.f) *sig = s >= 0.f ? 1.f : -1.f;
  *dist = -(*sig) * s * nn * il;
  for (int t = 0; t < 3; t++) { n[t] = (*sig) * nf[t] * il; pos[t] = 0.5f * (x1[t] + x2[t]); }
  return true;
}
__device__ __noinline__ int adj_terrain_geom(int slot, unsigned aux, int gt, const float* sz, const float* p2,
                                             const float* q2, float* dist, float* pos, float* fr, float* nu,
                                             const float* cot, float* gb) {
  const int k = slot & 255, e = slot >> 8, nbox = g_ter.grid ? int(g_ter.grid[5]) : 0;
  const bool box = e < nbox || e >= OBJ_E0;  // a terrain box or a per-world object slot (ter_box)
  *nu = __int_as_float(0x7f800000);
  if (cot)
    for (int t = 0; t < 12; t++) gb[t] = 0.f;
  float n[3], c[3] = {p2[0], p2[1], p2[2]}, axis[3] = {0.f, 0.f, 0.f}, w = 0.f, qp[3];
  bool point_n = false;  // native heightfield HF_POINT: n = (c - qp) / |c - qp|
  bool edge_q = false;    // (NablaMimic) qp on a prism edge's interior, direction ew (world): it slides as c moves
  float ew[3] = {0.f, 0.f, 0.f}, slide_ab[3] = {0.f, 0.f, 0.f};  // (and the axis cotangent of the slides)
  if (gt == 2) zaxis_rn(q2, axis);
  if (box) {
    const float* b = ter_box(e);
    if (gt == 2) {
      float segs[2];
      terrain_capbox_segs(p2, axis, sz[1], b, segs);
      w = segs[k];
      capbox_point(p2, axis, sz[1], b, w, c);
    }
    terrain_sphere_box(c, sz[0], b, dist, pos, n);
  } else {
#if TERRAIN_HF_NATIVE
    // the native contact: its candidate (aux: the tape's taux, HfCand.pid) recomputed from its prism alone
    (void)k;
    HfCon con[1];
    if (!hfield_native_one(e - nbox, gt, sz, p2, q2, aux, con)) return -1;
    const int k1 = 0;
    const float* hh = g_ter.hfh + 16 * (e - nbox);
    *dist = con[k1].dist;
    hf_world_point(hh, con[k1].pos, pos);
    hf_mv3(hh + 3, con[k1].n, n);
    if (gt == 2) w = 2.f * con[k1].t - 1.f;
#ifndef MESH_GTYPE
#define MESH_GTYPE 4
#endif
    if (gt == 3 || gt == MESH_GTYPE || gt == 5 || gt == 7)  // (NablaMimic 0013, 0014, 0016) box, mesh, cylinder, ellipsoid: EPA witness, a material point
      for (int t = 0; t < 3; t++) c[t] = pos[t] + 0.5f * (*dist) * n[t];
    if (con[k1].type == HF_POINT) {  // normal from the fixed prism point q to the core point
      hf_world_point(hh, con[k1].q, qp);
      point_n = true;
      float el[3];
      if (hf_point_edge(e - nbox, aux, con[k1].q, el)) { hf_mv3(hh + 3, el, ew); edge_q = true; }
    }
#else
    if (!terrain_hfield_point(e - nbox, gt, sz, p2, q2, k, dist, pos, n)) return -1;
    if (gt == 2) w = TERRAIN_CAP_PTS > 1 ? -1.f + float(k) * 2.f / float(TERRAIN_CAP_PTS - 1) : 0.f;
#endif
  }
  make_frame(n, fr);
  const int br = (-0.5f < n[1] && n[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  if (!cot) return br;
  const float* pb = cot + 1;
  float cb[3];  // the material point's cotangent (world)
#if TERRAIN_HF_NATIVE
  if (!box && (gt == 5 || gt == 7)) {  // (NablaMimic 0017, 0018) an ellipsoid or a cylinder: the prism's GJK and EPA replayed at the shifted pose
    const int jh = e - nbox;
    const float* hh = g_ter.hfh + 16 * jh;
    float nbar[3];
    make_frame_vjp(fr, cot + 4, nbar);
#if DK_FP64_UNIT
    const float h = fmaxf(1e-6f, sqrtf(HFC_CCD_TOLERANCE));
#else
    const float h = fmaxf(1e-3f, sqrtf(HFC_CCD_TOLERANCE));
#endif
    bool ok = true;
    const float vc = cot[0] * (*dist) + dot3(pb, pos) + dot3(nbar, n);  // value at the unshifted pose (already replayed above)
    float s_h, c_h;
    sincosf(0.5f * h, &s_h, &c_h);
    for (int dir = 0; dir < 6 && ok; dir++) {
      float val[2] = {0.f, 0.f};
      for (int sg = 0; sg < 2 && ok; sg++) {
        const float hs = sg ? -h : h;
        float gp[3] = {p2[0], p2[1], p2[2]}, gq[4] = {q2[0], q2[1], q2[2], q2[3]};
        if (dir < 3) gp[dir] += hs;
        else {  // a rotation by hs about world axis dir - 3, about the centre: dq q
          float dq[4] = {c_h, 0.f, 0.f, 0.f};
          dq[dir - 2] = sg ? -s_h : s_h;
          qmul(dq, q2, gq);
        }
        HfCon o[1];
        ok = hfield_native_one(jh, gt, sz, gp, gq, aux, o);
        if (!ok) break;
        float pp[3], nn[3];
        hf_world_point(hh, o[0].pos, pp);
        hf_mv3(hh + 3, o[0].n, nn);
        val[sg] = cot[0] * o[0].dist + dot3(pb, pp) + dot3(nbar, nn);
      }
      const float dp = (val[0] - vc) / h, dm = (vc - val[1]) / h;  // (NablaMimic 0019) one-sided: where they disagree,
      // the smaller (a jump inflates one side by its size over h, a smooth slope changes by about h times the curvature)
      gb[6 + dir] = fabsf(dp - dm) > 0.1f * (fabsf(dp) + fabsf(dm)) + 1e-12f ? (fabsf(dp) < fabsf(dm) ? dp : dm)
                                                                             : (val[0] - val[1]) / (2.f * h);
    }
    if (ok) return br;
    for (int t = 0; t < 12; t++) gb[t] = 0.f;
  }
  if (!box && (gt == 3 || gt == MESH_GTYPE || gt == 5)) {  // (NablaMimic 0015; a cylinder reaches it only where the replay fails) the EPA face's features held: central differences along
    // the shape's translations and rotations (about p2)
    float feat[18];
    if (hfield_native_feat(e - nbox, gt, sz, p2, q2, aux, feat)) {
      const float* hh = g_ter.hfh + 16 * (e - nbox);
      float P[3][3], S0[3][3], nbar[3];
      for (int k = 0; k < 3; k++) { hf_world_point(hh, feat + 3 * k, P[k]); hf_world_point(hh, feat + 9 + 3 * k, S0[k]); }
      make_frame_vjp(fr, cot + 4, nbar);
#if DK_FP64_UNIT
      const float h = 1e-6f;
#else
      const float h = 1e-3f;
#endif
      // the features must give the replay's contact back (else 0013's form): depth, point and normal
      float d0, p0[3], n0[3];
      float sig = 0.f;
      bool ok = hf_face_contact(P, S0, &d0, p0, n0, &sig);
      if (ok) {
        float ep = 0.f, en = 0.f;
        for (int t = 0; t < 3; t++) { ep = fmaxf(ep, fabsf(p0[t] - pos[t])); en = fmaxf(en, fabsf(n0[t] - n[t])); }
#if DK_FP64_UNIT
        ok = fabsf(d0 - *dist) <= 1e-9f + 1e-6f * fabsf(*dist) && ep <= 1e-8f && en <= 1e-6f;
#else
        const float pscale = fmaxf(1.f, fmaxf(fabsf(pos[0]), fmaxf(fabsf(pos[1]), fabsf(pos[2]))));
        ok = fabsf(d0 - *dist) <= 1e-5f + 1e-4f * fabsf(*dist) && ep <= 1e-4f * pscale && en <= 1e-4f;
#endif
      }
      for (int dir = 0; dir < 6 && ok; dir++) {
        float val[2] = {0.f, 0.f};
        for (int sg = 0; sg < 2 && ok; sg++) {
          const float hs = sg ? -h : h;
          float S[3][3], dd, pp[3], nn[3];
          for (int k = 0; k < 3; k++) {
            float r[3] = {S0[k][0] - p2[0], S0[k][1] - p2[1], S0[k][2] - p2[2]}, u[3] = {0.f, 0.f, 0.f};
            if (dir < 3) u[dir] = 1.f;
            else { float a[3] = {0.f, 0.f, 0.f}; a[dir - 3] = 1.f; cross(a, r, u); }
            for (int t = 0; t < 3; t++) S[k][t] = S0[k][t] + hs * u[t];
          }
          ok = hf_face_contact(P, S, &dd, pp, nn, &sig);
          val[sg] = cot[0] * dd + dot3(pb, pp) + dot3(nbar, nn);
        }
        gb[6 + dir] = (val[0] - val[1]) / (2.f * h);
      }
      if (ok) return br;
      for (int t = 0; t < 12; t++) gb[t] = 0.f;
    }
  }
#endif
  bool fixed_n = !box;
  if (box) {
    const float *b = ter_box(e), *R = b + 3, *bs = b + 12;
    float d[3] = {c[0] - b[0], c[1] - b[1], c[2] - b[2]}, cl[3], u[3], P[3], pbl[3], cbl[3];
    mtv3(R, d, cl);
    for (int t = 0; t < 3; t++) {
      float q = fmaxf(-bs[t], fminf(bs[t], cl[t]));
      u[t] = cl[t] - q;
      P[t] = q != cl[t] ? 1.f : 0.f;
    }
    float dd = sqrtf(dot3(u, u));
    if (dd <= 1e-15f) fixed_n = true;  // inside: the nearest face's normal
    else {
      float nbar[3], nbl[3], ub[3];
      mtv3(R, pb, pbl);
      make_frame_vjp(fr, cot + 4, nbar);
      mtv3(R, nbar, nbl);
      for (int t = 0; t < 3; t++) { u[t] /= dd; ub[t] = nbl[t] - 0.5f * sz[0] * pbl[t]; }
      const float uu = dot3(u, ub), kap = adj_kappa(dd);
      for (int t = 0; t < 3; t++)
        cbl[t] = u[t] * cot[0] + 0.5f * (2.f - P[t]) * pbl[t] + P[t] * kap * (ub[t] - u[t] * uu);
      mv3(R, cbl, cb);
    }
  }
  if (point_n) {  // the sphere core on (qp, c): nu = |c - qp| = dist + r
    float nbar[3], qb[3] = {0.f, 0.f, 0.f};
    make_frame_vjp(fr, cot + 4, nbar);
    for (int t = 0; t < 3; t++) cb[t] = 0.f;
    sphere_core_vjp(n, *dist + sz[0], *dist, 0.f, cot[0], pb, nbar, qb, cb);
    const float tq = (w + 1.f) * 0.5f;
    if (gt == 2 && tq > 0.f && tq < 1.f) {
      // (NablaMimic) a capsule's core point inside its segment: it slides along the axis a as the geom moves, as the
      // prism point slides along its edge e (or stays, at a vertex). Their parameters (w, s) keep g = c - q normal to a
      // (and to e): L dw - (a.e) ds = -(a.dp) - (g.da), L (a.e) dw - ds = -(e.dp) - w L (e.da), with c = p + w L a,
      // L the half length. The cotangents of the slides, lw = L (a.cbar) and ls = e.qbar, go back through that system:
      // mu = M^-T (lw, ls), then pbar -= mu1 a + mu2 e and abar -= mu1 g + mu2 w L e (abar: as w L cbar, a torque below)
      const float L = sz[1], lw = L * dot3(axis, cb), ls = edge_q ? dot3(ew, qb) : 0.f, hg = *dist + sz[0];
      float mu1 = 0.f, mu2 = 0.f;
      bool ok = true;
      if (edge_q) {
        const float ae = dot3(axis, ew), den = L * (1.f - ae * ae);
        if (den > 1e-9f * L) { mu1 = (lw + L * ae * ls) / den; mu2 = -ls - ae * mu1; }
        else ok = false;  // (axis parallel to the edge: no unique pair; held as before)
      } else {
        mu1 = lw / L;
      }
      if (ok) {
        for (int t = 0; t < 3; t++) {  // (cb feeds abar as w L cb below: the slides' own pbar is taken out of it)
          const float pe = -(mu1 * axis[t] + mu2 * ew[t]);
          cb[t] += pe;
          slide_ab[t] = -(mu1 * n[t] * hg + mu2 * w * L * ew[t]) - w * L * pe;
        }
      } else if (edge_q) {
        const float eq = dot3(ew, qb);
        for (int t = 0; t < 3; t++) cb[t] += ew[t] * eq;
      }
    } else if (edge_q) {  // q = a + e e'(c - a) on the edge: cbar += e (e . qbar) (NablaMimic; it was held fixed, as a vertex)
      const float eq = dot3(ew, qb);
      for (int t = 0; t < 3; t++) cb[t] += ew[t] * eq;
    }
    fixed_n = false;
  }
  if (fixed_n) {  // dist = n . c - const, pos = c - n (r + dist / 2): cbar = pbar - n (n . pbar) / 2 + n dbar
    const float pn = dot3(n, pb);
    for (int t = 0; t < 3; t++) cb[t] = pb[t] - 0.5f * n[t] * pn + n[t] * cot[0];
  }
  for (int t = 0; t < 3; t++) gb[6 + t] = cb[t];
  if (gt == 2) {  // c = p2 + w l axis: axis bar = w l cbar, as a torque
    float ab[3];
    for (int t = 0; t < 3; t++) ab[t] = w * sz[1] * cb[t] + slide_ab[t];
    cross(axis, ab, gb + 9);
  }
  if ((gt == MESH_GTYPE || gt == 5 || gt == 7) && !box) {  // (NablaMimic 0014, 0016) the witness c = x + R c_l: tbar = (c - x) x cbar
    float rc[3] = {c[0] - p2[0], c[1] - p2[1], c[2] - p2[2]};
    cross(rc, cb, gb + 9);
  }
  return br;
}

