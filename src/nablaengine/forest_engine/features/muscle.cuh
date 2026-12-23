
// ---------------------------------------------------------------- general actuators (forest_engine.muscle)
#define MU_MINVAL 1e-15f
#define TS_ACT (NTEN + NTEN * KTEN + 2 * NTACT)  // the activation state in the tendon storage
#define OFF_MDER (OFF_TACT + 2 * NTACT)  // the record's slopes, 5 words per tendon actuator
// the muscle's length curve FL and its derivative (util_misc.muscle_gain_length / _deriv)
__device__ __forceinline__ float mu_fl(float L, float lmin, float lmax, float* d) {
  if (lmin > L || L > lmax) { *d = 0.f; return 0.f; }
  const float a = 0.5f * (lmin + 1.f), b = 0.5f * (1.f + lmax);
  if (L <= a) { const float w = fmaxf(MU_MINVAL, a - lmin), x = (L - lmin) / w; *d = x / w; return 0.5f * x * x; }
  if (L <= 1.f) { const float w = fmaxf(MU_MINVAL, 1.f - a), x = (1.f - L) / w; *d = x / w; return 1.f - 0.5f * x * x; }
  if (L <= b) { const float w = fmaxf(MU_MINVAL, b - 1.f), x = (L - 1.f) / w; *d = -x / w; return 1.f - 0.5f * x * x; }
  const float w = fmaxf(MU_MINVAL, lmax - b), x = (lmax - L) / w;
  *d = -x / w;
  return 0.5f * x * x;
}
// the muscle's active force -F0 FL(l) FV(v) and its derivatives in length, velocity (util_misc.muscle_gain, p the
// gainprm with F0 resolved, lr the lengthrange)
__device__ float mu_gain(const float* p, const float* lr, float len, float vel, float* dl, float* dv) {
  const float F = p[2], vmax = p[6], fvmax = p[8];
  const float L0 = (lr[1] - lr[0]) / fmaxf(MU_MINVAL, p[1] - p[0]);
  const float L = p[0] + (len - lr[0]) / fmaxf(MU_MINVAL, L0);
  const float V = vel / fmaxf(MU_MINVAL, L0 * vmax);
  float dFL;
  const float FL = mu_fl(L, p[4], p[5], &dFL);
  const float y = fvmax - 1.f;
  float FV, dFV;
  if (V <= -1.f) { FV = 0.f; dFV = 0.f; }
  else if (V <= 0.f) { FV = (V + 1.f) * (V + 1.f); dFV = 2.f * V + 2.f; }
  else if (V <= y) { FV = fvmax - (y - V) * (y - V) / fmaxf(MU_MINVAL, y); dFV = (-2.f * V + 2.f * y) / fmaxf(MU_MINVAL, y); }
  else { FV = fvmax; dFV = 0.f; }
  *dl = -F * dFL * FV / fmaxf(MU_MINVAL, L0);
  *dv = -F * FL * dFV / fmaxf(MU_MINVAL, L0 * vmax);
  return -F * FL * FV;
}
// the muscle's passive force -F0 FP(l) and its derivative in length (util_misc.muscle_bias)
__device__ float mu_bias(const float* p, const float* lr, float len, float* dl) {
  const float F = p[2], lmax = p[5], fpmax = p[7];
  const float L0 = (lr[1] - lr[0]) / fmaxf(MU_MINVAL, p[1] - p[0]);
  const float L = p[0] + (len - lr[0]) / fmaxf(MU_MINVAL, L0);
  const float b = 0.5f * (1.f + lmax), w = fmaxf(MU_MINVAL, b - 1.f);
  if (L <= 1.f) { *dl = 0.f; return 0.f; }
  if (L <= b) {
    const float x = (L - 1.f) / w;
    *dl = -F * fpmax * (x / w) / fmaxf(MU_MINVAL, L0);
    return -F * fpmax * 0.5f * x * x;
  }
  const float x = (L - b) / w;
  *dl = -F * fpmax * (1.f / w) / fmaxf(MU_MINVAL, L0);
  return -F * fpmax * (0.5f + x);
}
// the muscle's activation dynamics (util_misc.muscle_dynamics, p = dynprm: tau_act, tau_deact, tausmooth) and the
// derivatives of act_dot in act and in u (the ctrl after ctrlrange: 0 where clamp(u, 0, 1) is active)
__device__ float mu_dyn(float u, float act, const float* p, float* da, float* du) {
  const float uc = fminf(fmaxf(u, 0.f), 1.f), ac = fminf(fmaxf(act, 0.f), 1.f);
  const float c = 0.5f + 1.5f * ac;
  const float ta = p[0] * c, td = p[1] / c;
  const bool ain = act >= 0.f && act <= 1.f;  // (at 0 / 1 the one-sided slope inside [0, 1], where act stays)
  const float dta = ain ? 1.5f * p[0] : 0.f, dtd = ain ? -1.5f * p[1] / (c * c) : 0.f;
  const float sw = p[2], dctrl = uc - act;
  float tau, tac, tad;  // tau, d tau / d ac, d tau / d dctrl
  if (sw < MU_MINVAL) {
    const bool on = dctrl > 0.f;
    tau = on ? ta : td; tac = on ? dta : dtd; tad = 0.f;
  } else {
    const float x = dctrl / sw + 0.5f;
    float S = 0.f, Sd = 0.f;
    if (x >= 1.f) S = 1.f;
    else if (x > 0.f) { S = x * x * x * (3.f * x * (2.f * x - 5.f) + 10.f); Sd = 30.f * x * x * (x - 1.f) * (x - 1.f); }
    tau = td + (ta - td) * S; tac = dtd + (dta - dtd) * S; tad = (ta - td) * Sd / sw;
  }
  const float tm = fmaxf(MU_MINVAL, tau);
  const float r = dctrl / tm;
  const bool lim = !(tau > MU_MINVAL);
  *da = lim ? -1.f / tm : (-tm - dctrl * (tac - tad)) / (tm * tm);
  *du = (u > 0.f && u < 1.f) ? (lim ? 1.f / tm : (tm - dctrl * tad) / (tm * tm)) : 0.f;
  return r;
}
// the tendon actuators (lane per actuator, after sp_compute): the affine ones as sp_actuators, the general ones
// (c_tgen) with their activation (T[TS_ACT + c_tmadr], advanced in place) and, with a record, their slopes (OFF_MDER:
// dF/ds, dF/dlength, dF/dvelocity, d act'/d act, d act'/d u); force (times gear) and flags (bit 0 force at its
// forcerange, bit 1 ctrl at its ctrlrange, bit 2 act' at its actrange) into the storage and the tape
__device__ void mu_actuators(const float* qvel, const float* ctrl, float* T, float* rec, int lane) {
  const float h = c_misc[0];
  for (int k = lane; k < NTACT; k += 32) {
    const int t = c_tat[k], a = c_taa[k];
    const unsigned char* d = c_tdof + KTEN * t;
    const float* J = T + NTEN + KTEN * t;
    float jv = 0.f;
    for (int q = 0; q < c_tnd[t]; q++) jv = RFMA(J[q], qvel[d[q]], jv);
    if (!c_tgen[k]) {
      const float u = fminf(fmaxf(ctrl[a], c_tactr[2 * k]), c_tactr[2 * k + 1]);
      float f = RFMS(c_takv[k], jv, RFMS(c_takq[k], T[t], RMUL(c_takp[k], u)));
      const bool fc = f <= -c_tafrc[k] || f >= c_tafrc[k];
      f = fminf(fmaxf(f, -c_tafrc[k]), c_tafrc[k]);
      const int fl = (fc ? 1 : 0) | (u != ctrl[a] ? 2 : 0);
      T[NTEN + NTEN * KTEN + k] = f;
      T[NTEN + NTEN * KTEN + NTACT + k] = __int_as_float(fl);
      if (rec) { __stcs(rec + OFF_TACT + k, f); __stcs(rec + OFF_TACT + NTACT + k, __int_as_float(fl)); }
      continue;
    }
    const float g = c_tgear[k];
    const float u = fminf(fmaxf(ctrl[a], c_tmcr[2 * k]), c_tmcr[2 * k + 1]);
    int fl = u != ctrl[a] ? 2 : 0;
    float s = u, Na = 0.f, Nu = (fl & 2) ? 0.f : 1.f;  // (no dynamics: Nu = d s / d u)
    const int dyn = c_tdyn[k];
    if (dyn) {
      float* A = T + TS_ACT + c_tmadr[k];
      const float act = *A;
      const float* dp = c_tmdp + 3 * k;
      float adot, dda = 0.f, ddu = 0.f;
      if (dyn == 1) { adot = u; ddu = 1.f; }
      else if (dyn == 4) adot = mu_dyn(u, act, dp, &dda, &ddu);
      else { const float tau = fmaxf(dp[0], MU_MINVAL); adot = (u - act) / tau; dda = -1.f / tau; ddu = 1.f / tau; }
      float nx, sc;
      if (dyn == 3) {
        const float tau = fmaxf(MU_MINVAL, dp[0]);
        sc = tau * (1.f - expf(-h / tau));
        nx = act + adot * tau * (1.f - expf(-h / tau));
      } else {
        sc = h;
        nx = act + adot * h;
      }
      Na = 1.f + sc * dda;
      Nu = (fl & 2) ? 0.f : sc * ddu;
      if (c_tmfl[k] & 2) {
        const float cl = fminf(fmaxf(nx, c_tmar[2 * k]), c_tmar[2 * k + 1]);
        if (cl != nx) { Na = 0.f; Nu = 0.f; fl |= 4; }
        nx = cl;
      }
      s = (c_tmfl[k] & 1) ? nx : act;
      *A = nx;
    }
    const float len = g * T[t], vel = g * jv;
    const float* gp = c_tmgp + 9 * k;
    const float* bp = c_tmbp + 9 * k;
    const float* lr = c_tmlr + 2 * k;
    float gain, gl = 0.f, gv = 0.f, bias = 0.f, bl = 0.f, bv = 0.f;
    const int gt = c_tgt[k], bt = c_tbt[k];
    if (gt == 0) gain = gp[0];
    else if (gt == 1) { gain = gp[0] + gp[1] * len + gp[2] * vel; gl = gp[1]; gv = gp[2]; }
    else gain = mu_gain(gp, lr, len, vel, &gl, &gv);
    if (bt == 1) { bias = bp[0] + bp[1] * len + bp[2] * vel; bl = bp[1]; bv = bp[2]; }
    else if (bt == 2) bias = mu_bias(bp, lr, len, &bl);
    float f = gain * s + bias;
    const bool fc = f <= c_tmfr[2 * k] || f >= c_tmfr[2 * k + 1];
    f = fminf(fmaxf(f, c_tmfr[2 * k]), c_tmfr[2 * k + 1]);
    fl |= fc ? 1 : 0;
    const float gf = g * f;
    T[NTEN + NTEN * KTEN + k] = gf;
    T[NTEN + NTEN * KTEN + NTACT + k] = __int_as_float(fl);
    if (rec) {
      __stcs(rec + OFF_TACT + k, gf); __stcs(rec + OFF_TACT + NTACT + k, __int_as_float(fl));
      float* r = rec + OFF_MDER + 5 * k;
      __stcs(r, fc ? 0.f : gain); __stcs(r + 1, fc ? 0.f : gl * s + bl); __stcs(r + 2, fc ? 0.f : gv * s + bv);
      __stcs(r + 3, Na); __stcs(r + 4, Nu);
    }
  }
}
