#endif
// A1 / A2, from abar = a_adv bar: y = Q^-1 a_adv bar (L_Q), abar = a* bar = M y = a_adv bar - h kv y (Q = M + h
// diag(kv) and Q y = a_adv bar; exact to rounding, unlike the product form L_Q (L_Q' y) - h kv y, whose float32 error
// grows with cond(Q) ~ 4e3), ny = -y, lam = H^-1 a* bar (L_H). rec: the substep's record
// (the factors, read once: streaming loads)
#if FEAT_SURROGATE  // the backward-only contact-gradient surrogates (forest_engine.surrogate)

// ---------------------------------------------------------------- contact-gradient surrogates (surrogate.py)
#define DK_ADJ_SURR 1
// the central-path slope weight of a row at x = J a* - aref: w = (1 - x / sqrt(x^2 + 4 mu)) / 2
__device__ __forceinline__ float sur_weight(float x, float mu) { return 0.5f * (1.f - x / sqrtf(x * x + 4.f * mu)); }

// contact_psi_vjp with the surrogates' row weights: the force-value terms (W_lam, the frame through u_e . V_lam,
// dD x) take the zone bit z_e, the slope terms (W_a, W_v, the frame through x_e, D dx / dd) w_e (smu > 0: sur_weight;
// smu = 0: z_e, the exact partials). Returns |F|, the contact's force vector's norm from the forward's rows
// (sum over the rows on their zone of -D x_e u_e)
__device__ __forceinline__ float contact_psi_vjp_sur(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                     float mu, int dim, unsigned zone, float d, float D, float dD,
                                                     float k, float b, float imp, float dimp, float* Wv, float* Wa,
                                                     float* Wl, float* dbar, float* frbar, float smu
#if HAS_CONDIM4
                                                     , const float* Ov, const float* Oa, const float* Ol, float mus,
                                                     float* AWv, float* AWa, float* AWl
#endif
                                                     ) {
  float vf[3], af[3], lf[3];
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  const float g = k * imp * d, gd = k * (imp + dimp * d);
  float cl[3] = {0.f, 0.f, 0.f}, ca[3] = {0.f, 0.f, 0.f}, db = 0.f, F[3] = {0.f, 0.f, 0.f};
  for (int e = 0; e < 4; e++) {
    if (e > 0 && dim < 3) continue;
    const int t = 1 + (e >> 1);
    const float sm = (e & 1) ? -mu : mu;
    float uv = vf[0], ua = af[0], ul = lf[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; ul += sm * lf[t]; }
    const float x = ua + g + b * uv, zf = ((zone >> e) & 1u) ? 1.f : 0.f, wz = smu > 0.f ? sur_weight(x, smu) : zf;
    const float Dx = D * x, Dl = D * ul;
    cl[0] += zf * Dx; ca[0] += wz * Dl; F[0] -= zf * Dx;
    if (dim >= 3) { cl[t] += sm * (zf * Dx); ca[t] += sm * (wz * Dl); F[t] -= sm * (zf * Dx); }
    db += ul * (zf * (dD * x) + wz * (D * gd));
  }
#if HAS_CONDIM4
  float awl = 0.f, awa = 0.f;
  if (dim == 4) {
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
    for (int e = 4; e < 6; e++) {
      const float sm = (e & 1) ? -mus : mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl;
      const float x = ua + g + b * uv, zf = ((zone >> e) & 1u) ? 1.f : 0.f, wz = smu > 0.f ? sur_weight(x, smu) : zf;
      const float Dx = D * x, Dl = D * ul;
      cl[0] += zf * Dx; ca[0] += wz * Dl; F[0] -= zf * Dx;
      awl += sm * (zf * Dx); awa += sm * (wz * Dl);
      db += ul * (zf * (dD * x) + wz * (D * gd));
    }
  }
  for (int i = 0; i < 3; i++) { AWl[i] = awl * fr[i]; AWa[i] = awa * fr[i]; AWv[i] = b * AWa[i]; }
#endif
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = b * Wa[i];
  }
  const float ab[3] = {Va[0] + b * Vv[0], Va[1] + b * Vv[1], Va[2] + b * Vv[2]};
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
#if HAS_CONDIM4
  for (int i = 0; i < 3; i++) frbar[i] += awl * Ol[i] + awa * (Oa[i] + b * Ov[i]);
#endif
  *dbar = db;
  return sqrtf(F[0] * F[0] + F[1] * F[1] + F[2] * F[2]);  // (the frame is orthonormal)
}
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
__device__ __noinline__ void adj_sur_hessian(Adj& s, int lane);  // (surrogate.py)
#endif
#endif
__device__ __noinline__ void adj_solves(Adj& s, const float* rec, int lane) {
  LANE_BOUND(lane);
  const float h = c_misc[0];
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LQ + e);
  for (int i = lane; i < NV; i += 32) s.y[i] = s.abar[i];
  tri_solve_packed(s.L, s.y, lane);
  for (int i = lane; i < NV; i += 32) {  // Q = M + h (kv + damping), kv off at the actuator forcerange (the record's)
    const float kv = ((s.kvoff[i >> 5] >> (i & 31)) & 1u) ? 0.f : c_kv[i];
    s.abar[i] -= h * (kv + c_damp[i]) * s.y[i];
    s.ny[i] = -s.y[i];
  }
  __syncwarp();
  APROF(APROF_SOLVE_Q);
#ifdef DK_ADJ_DEBUG
  {  // |M a*| for the residual check's scale
    tri_mul_llt(s.L, s.a, s.tmp, s.did, lane);
    float acc = 0.f;
    for (int i = lane; i < NV; i += 32) { float x = s.did[i] - h * c_kv[i] * s.a[i]; acc += x * x; }
    acc = warp_sum(acc);
    if (lane == 0) s.ma_norm = sqrtf(acc);
    __syncwarp();
  }
#endif
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);
  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];
#if FEAT_SURROGATE
#if DK_ADJ_STAGE >= 2 && DK_ADJ_CONTACTS
  if (s.sur_mu > 0.f) {  // the cone relaxation: lambda = H_mu^-1 a* bar (surrogate.py)
    __syncwarp();
    adj_sur_hessian(s, lane);
    chol_solve_compact(s.L, s.L, s.lam, lane);
    return;
  }
#endif
#endif
  tri_solve_packed(s.L, s.lam, lane);
}

// lam on the dofs whose actuator force is not clamped (the record's mask; MuJoCo Warp's actuator_lam), 0 elsewhere
__device__ __forceinline__ float lam_unclamped(const Adj& s, int i) {
  return ACT_OF(i) >= 0 && !((s.clamp[i >> 5] >> (i & 31)) & 1u) ? s.lam[i] : 0.f;
}

#if DK_ADJ_CLAMP_KV == 2
// the soft clamp's lam~ (DK_ADJ_CLAMP_KV=2): lam on an unclamped dof (lam_unclamped's value),
// w lam on a clamped one (the record's mask), w = exp(-o / delta), o = max((|f| - tau_max) / tau_max, 0) the relative
// overshoot of the unclamped PD force f = kp (u - q) - kv v at the substep's input (the forward's expression; the
// model's clamp is per dof: jnt_actfrcrange of the dof's hinge, symmetric, one gear-1 actuator per hinge,
// source.constants asserts it), delta = s.soft. A dof clamped by the tape whose recomputed f rounds to within its
// bound gets o = 0, w = 1 (the derivative is continuous at the bound, so the FMA contraction of f does not matter as
// it would for the mask). delta <= 0, or w underflowing to 0, gives 0: the build with DK_ADJ_CLAMP_KV=1 bitwise
__device__ __forceinline__ float lam_soft(const Adj& s, int i) {
  const int a = ACT_OF(i);
  if (a < 0) return 0.f;
  if (!((s.clamp[i >> 5] >> (i & 31)) & 1u)) return s.lam[i];
  if (!(s.soft > 0.f)) return 0.f;
  // (the forest engine: the affine force at the clamped ctrl, the tighter of the actuator and joint force limits)
  const float u = fminf(fmaxf(s.u[a], c_ctrlr[2 * i]), c_ctrlr[2 * i + 1]);
  const float f = c_kp[i] * u - c_kq[i] * s.q[DQADR(i)] - c_kv[i] * s.v[i], fmax = fminf(c_afrc[i], c_frclim[i]);
  const float w = expf(-fmaxf((fabsf(f) - fmax) / fmax, 0.f) / s.soft);
  return w > 0.f ? w * s.lam[i] : 0.f;
}
#define LAM_ACT(s, i) lam_soft(s, i)
#else
#define LAM_ACT(s, i) lam_unclamped(s, i)
#endif

// A8: the actuator's part of P (P_q += kp lam~, P_v += kv lam (DK_ADJ_CLAMP_KV: kv lam~), u bar +=
// kp lam~; DK_ADJ_CLAMP_KV=2: lam~ of lam_soft), then the substep's input cotangents q bar = q bar_dir -
// dof_to_qpos(P_q; xi_k) (MuJoCo Warp's _dof_to_qpos: 2 xi (0, P_rot), xi not normalized) and v bar = v' bar - P_v
__device__ void adj_compose(Adj& s, int lane) {
#if FEAT_WORLD_PARAMS
  {  // the parameters' cotangents of this substep (world_params)
    const float h = c_misc[0];
    for (int i = lane; i < NV; i += 32) {
      const float y = -s.ny[i], aadv = s.a[i] - s.at[i];
      (void)y; (void)aadv; (void)h;
      if (PW_DAMP >= 0) s.gpw[(PW_DAMP >= 0 ? PW_DAMP : 0) + i] += -s.v[i] * s.lam[i] - (PW_DAMP_Q ? h * y * aadv : 0.f);
      if (PW_ARM >= 0) s.gpw[(PW_ARM >= 0 ? PW_ARM : 0) + i] += y * s.at[i] - s.a[i] * s.lam[i];
    }
  }
#endif
#if FEAT_FREE_GYRO
  fg_adj_compose(s, lane);
#endif
  for (int i = lane; i < NV; i += 32) {  // force = kp u - kq q - kv v (unclamped dofs), passive -damping v
    const int a = ACT_OF(i);
    s.Pv[i] += c_damp[i] * s.lam[i];
    if (a < 0) continue;
    float lt = LAM_ACT(s, i);
    s.Pq[i] += c_kq[i] * lt;
    s.Pv[i] += c_kv[i] * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]);
    if (!((s.uclamp[i >> 5] >> (i & 31)) & 1u)) s.ubar[a] += c_kp[i] * lt;  // ctrl at its ctrlrange: none
  }
  __syncwarp();
  for (int i = lane; i < NV; i += 32) s.vbar[i] -= s.Pv[i];
#ifdef JT_FREE_DOF  // (source.joint_header) the hinge / slide dofs one per lane, then the free bodies
  for (int i = lane; i < NV; i += 32)
    if (!JT_FREE_DOF(i)) s.qbar[DQADR(i)] -= s.Pq[i];
  for (int b = 1 + lane; b < NB; b += 32) {
    if (!JT_FREE_B(b)) continue;
    const int qa = c_qadr[b], d0 = c_dadr[b];
#else
  for (int b = 1 + lane; b < NB; b += 32) {  // dof tangent to qpos: one lane per body
    const int qa = c_qadr[b], d0 = c_dadr[b];
    if (JT_OF(b) != JFREE) {
      s.qbar[qa] -= s.Pq[d0];
      continue;
    }
#endif
    for (int k = 0; k < 3; k++) s.qbar[qa + k] -= s.Pq[d0 + k];
    float g[4] = {0.f, s.Pq[d0 + 3], s.Pq[d0 + 4], s.Pq[d0 + 5]}, t[4];
    qmul(s.q + qa + 3, g, t);
    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] -= 2.f * t[k];
  }
  __syncwarp();
}

#if DK_ADJ_STAGE >= 2
// kbimp_d and efc_D_d of one row in a single non-inlined copy for the limit rows and the contacts (their solimp power
// branch inlines powf): out = (k, b, imp, dimp, D, dD) of the row with impedance parameters solref, solimp at pos and
// invweight invw, the forward's expressions (substep_pre). ADJ_SOLIMP_POWER (header(m): the model's rows share one
// power, 2 for mjlab's G1) replaces solimp[4] by that constant, the same value: kbimp's and kbimp_d's branches on the
// power fold at compile time and powf is not compiled for the powers 1 and 2 (1324 -> 310 SASS instructions)
