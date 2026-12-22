// @section adj_math
__device__ __forceinline__ float dot4(const float* a, const float* b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}
__device__ __forceinline__ float adj_sinc(float x) { return x * x < 1e-4f ? 1.f - x * x / 6.f : sinf(x) / x; }
__device__ __forceinline__ float adj_dsinc_x(float x) {  // sinc'(x) / x = (x cos x - sin x) / x^3, smooth and even
  return x * x < 1e-4f ? -1.f / 3.f + x * x / 30.f : (x * cosf(x) - sinf(x)) / (x * x * x);
}

// MuJoCo Warp's _adj_quat_integrate: VJP of q' = normalize(normalize(q) rho)
__device__ void quat_integrate_vjp(const float* q, const float* w, float h, const float* g, float* qbar, float* wbar) {
  float nq2 = dot4(q, q);
  if (nq2 == 0.f) {
    for (int k = 0; k < 4; k++) qbar[k] = 0.f;
    for (int k = 0; k < 3; k++) wbar[k] = 0.f;
    return;
  }
  const float hh = 0.5f * h, x = hh * sqrtf(dot3(w, w)), x2 = x * x;
  float sx, cx;
  sincosf(x, &sx, &cx);
  const float sc = x2 < 1e-4f ? 1.f - x2 / 6.f : sx / x;
  const float dsx = x2 < 1e-4f ? -1.f / 3.f + x2 / 30.f : (x * cx - sx) / (x2 * x);
  const float sh = hh * sc, inv_nq = 1.f / sqrtf(nq2);
  float rho[4] = {cx, sh * w[0], sh * w[1], sh * w[2]}, qn[4], u[4], gu[4], gqn[4], gr[4];
  for (int k = 0; k < 4; k++) qn[k] = q[k] * inv_nq;
  qmul(qn, rho, u);
  const float inv_nu = 1.f / sqrtf(dot4(u, u));
  float od = 0.f;
  for (int k = 0; k < 4; k++) od += u[k] * inv_nu * g[k];
  for (int k = 0; k < 4; k++) gu[k] = (g[k] - u[k] * inv_nu * od) * inv_nu;  // the final normalize
  float rc[4] = {rho[0], -rho[1], -rho[2], -rho[3]}, qc[4] = {qn[0], -qn[1], -qn[2], -qn[3]};
  qmul(gu, rc, gqn);  // u = qn rho: the transposes of left / right multiplication are products with the conjugates
  qmul(qc, gu, gr);
  float qd = dot4(qn, gqn);
  for (int k = 0; k < 4; k++) qbar[k] = (gqn[k] - qn[k] * qd) * inv_nq;  // qn = normalize(q)
  // rho's dependence on w through x collapses to smooth even functions of x times w (no w / |w|)
  float coef = hh * hh * (-gr[0] * sc + hh * dot3(w, gr + 1) * dsx);
  for (int k = 0; k < 3; k++) wbar[k] = sh * gr[1 + k] + coef * w[k];
}
// @section body_local_vjp
// o = I x for the body inertia I = R_i diag(d) R_i' (qi: the inertia frame), as body_force
__device__ __forceinline__ void inert_mul(const float* qi, const float* d, const float* x, float* o) {
  float l[3];
  qrot_inv(qi, x, l);
  for (int k = 0; k < 3; k++) l[k] *= d[k];
  qrot(qi, l, o);
}

// A4 for body b alone: RNE forces about X_b in both channels and VJP of virtual work psi_b
__device__ void body_local_vjp(int b, const float* Q, const float* ipos, const float* W, const float* AL, const float* A,
                               const float* AL2, const float* A2, const float* Wl, const float* Vl, const float* Wy,
                               const float* Vy, float* bW, float* bAL, float* bA, float* bAL2, float* bA2, float* bWl,
                               float* bVl, float* bWy, float* bVy, float* tb) {
  float c[3], qi[4], t[3], u[3], v3[3];
  qrot(Q, ipos, c);
  qmul(Q, c_iquat + 4 * b, qi);
  const float* d = c_inert + 3 * b;
  const float m = c_mass[b];
  float Is[6], IW[3], IL[3], IL2[3], IWl[3], IWy[3], X[3], IX[3];
  sym3_from_qd(qi, d, Is);
  sym3_mul(Is, W, IW);
  sym3_mul(Is, AL, IL);
  sym3_mul(Is, AL2, IL2);
  sym3_mul(Is, Wl, IWl);
  sym3_mul(Is, Wy, IWy);
  cross(Wl, W, X);  // Wl x W
  sym3_mul(Is, X, IX);
  // forces (bVl = F1, bWl = N1, bVy = F2, bWy = N2)
  float wc[3], wwc[3], F1[3], F2[3];
  cross(W, c, wc);
  cross(W, wc, wwc);
  cross(AL, c, t);
@@F1_LINE@@  cross(AL2, c, t);
  for (int k = 0; k < 3; k++) F2[k] = m * (A2[k] + t[k]);
  cross(W, IW, t);
  cross(c, F1, u);
  for (int k = 0; k < 3; k++) { bVl[k] = F1[k]; bWl[k] = IL[k] + t[k] + u[k]; }
  cross(c, F2, u);
  for (int k = 0; k < 3; k++) { bVy[k] = F2[k]; bWy[k] = IL2[k] + u[k]; }
  // channel 1: g = m (Vl + Wl x c) is the cotangent of F1 (Vl directly, Wl through c x F1)
  float g[3], gw[3], cb[3], tau[3];
  cross(Wl, c, t);
  for (int k = 0; k < 3; k++) g[k] = m * (Vl[k] + t[k]);
  cross(c, g, t);
  for (int k = 0; k < 3; k++) { bA[k] = g[k]; bAL[k] = t[k] + IWl[k]; }
  cross(g, W, gw);
  cross(wc, g, t);
  cross(c, gw, u);
  cross(IW, Wl, v3);
  for (int k = 0; k < 3; k++) bW[k] = t[k] + u[k] + v3[k] + IX[k];
  cross(F1, Wl, t);  // c bar
  cross(g, AL, u);
  cross(gw, W, v3);
  for (int k = 0; k < 3; k++) cb[k] = t[k] + u[k] + v3[k];
  cross(IL, Wl, t);  // rotation of I: (I x) x y bar - x x (I y bar) for each I x
  cross(AL, IWl, u);
  for (int k = 0; k < 3; k++) tau[k] = t[k] - u[k];
  cross(IW, X, t);
  cross(W, IX, u);
  for (int k = 0; k < 3; k++) tau[k] += t[k] - u[k];
  // channel 2 (twist -y): g2 = m (Vy + Wy x c)
  cross(Wy, c, t);
  for (int k = 0; k < 3; k++) g[k] = m * (Vy[k] + t[k]);
  cross(c, g, t);
  for (int k = 0; k < 3; k++) { bA2[k] = g[k]; bAL2[k] = t[k] + IWy[k]; }
  cross(F2, Wy, t);
  cross(g, AL2, u);
  for (int k = 0; k < 3; k++) cb[k] += t[k] + u[k];
  cross(IL2, Wy, t);
  cross(AL2, IWy, u);
  for (int k = 0; k < 3; k++) tau[k] += t[k] - u[k];
  cross(c, cb, t);  // c = R_b ipos rotates with the body
  for (int k = 0; k < 3; k++) tb[k] = tau[k] + t[k];
}
// @section adj_limits
__device__ __noinline__ void adj_row_impedance(const float* solref, const float* solimp, float pos, float invw,
                                               float* out) {
#ifdef ADJ_SOLIMP_POWER
  const float si[5] = {solimp[0], solimp[1], solimp[2], solimp[3], ADJ_SOLIMP_POWER};
  kbimp_d(solref, si, pos, c_misc[0], out, out + 1, out + 2, out + 3);
#else
  kbimp_d(solref, solimp, pos, c_misc[0], out, out + 1, out + 2, out + 3);
#endif
  efc_D_d(invw, out[2], out[3], out + 4, out + 5);
}

// A5 / A6, joint limits, one lane per dof: replay forward limit_dists test and accumulate Pq, Pv on active rows
template <bool DBG>
__device__ __noinline__ void adj_limits(Adj& s, int lane, float* dbg_in) {
  LANE_BOUND(lane);
  float* const dbg = DBG ? dbg_in : nullptr;
  (void)dbg;  // no debug entries without -DDK_ADJ_DEBUG
  const unsigned below = (1u << lane) - 1u;
  int nl = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch (as the forward)
    float dmin, dmax;
    limit_dists(i, s.q[@@Q_IDX@@], &dmin, &dmax);  // the forward's test (step.py)
    const bool on = @@ON_COND@@;
    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      const int r = nl + __popc(bal & below);
      const float pos = fminf(dmin, dmax), sg = dmin < dmax ? 1.f : -1.f;  // lower limit: J = +e_i, upper: -e_i
      const bool act = (s.zone[r >> 5] >> (r & 31)) & 1u;
      float ri[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, pq, pv;
      if (act || dbg) adj_row_impedance(c_jsolref, c_jsolimp, pos, c_dinvw[i], ri);
      const float k = ri[0], b = ri[1], imp = ri[2], dimp = ri[3], D = ri[4], dD = ri[5];
      if (act) {
        limit_row_vjp(sg, pos, s.a[i], s.v[i], s.lam[i], k, b, imp, dimp, D, dD, &pq, &pv);
        s.Pq[i] += pq;
        s.Pv[i] += pv;
      }
#ifdef DK_ADJ_DEBUG
      if (dbg) {
        const float ja = sg * s.a[i], aref = -k * imp * pos - b * (sg * s.v[i]), x = ja - aref;
        dbg[DBG_LIM_X + i] = x;
        dbg[DBG_LIM_FORCE + i] = act ? -D * x : 0.f;
        dbg[DBG_LIM_KINK + i] = fabsf(x) / fmaxf(fabsf(ja) + fabsf(aref), 1e-30f);
      }
#endif
    }
#ifdef DK_ADJ_DEBUG
    else if (dbg && i0 + lane < NV) {
      dbg[DBG_LIM_X + i0 + lane] = 0.f; dbg[DBG_LIM_FORCE + i0 + lane] = 0.f; dbg[DBG_LIM_KINK + i0 + lane] = DBG_NO_ROW;
    }
#endif
    nl += __popc(bal);
  }
  if (lane == 0 && nl != (int)(@@HDR_EXPR@@)) s.flags |= (int)ADJ_REPLAY_MISMATCH;
  __syncwarp();
  APROF_COUNT(APROF_COUNT_LIMIT_ROWS, nl);
  APROF(APROF_LIMITS);
}
// @section adj_debug
__device__ void dbg_put(float* dst, const float* src, int n, float sg, int lane) {
  for (int i = lane; i < n; i += 32) dst[i] = sg * src[i];
}
// dst = sg dof_to_qpos(P; xi) (NQ words)
__device__ void dbg_qpos(float* dst, const float* P, const float* q, float sg, int lane) {
  for (int i = lane; i < NV; i += 32) {
    if (i < 3) dst[i] = sg * P[i];
    else if (i >= 6) dst[i + 1] = sg * P[i];
  }
  if (lane == 0) {
    float g[4] = {0.f, P[3], P[4], P[5]}, t[4];
    qmul(q + 3, g, t);
    for (int k = 0; k < 4; k++) dst[3 + k] = sg * 2.f * t[k];
  }
}
// the built-in check of the solves: r(a*) = ID(q, v, a*) + arm a* - tau - J'f from the bodies' channel-1 forces
__device__ void adj_residual(Adj& s, const float* ctrl, float* dbg, int lane) {
  const int b = lane, d = b < NB ? c_depth[b] : -1;
  if (b >= 1 && b < NB)
    for (int k = 0; k < 3; k++) { s.dF[b][k] = s.bVl[b][k]; s.dN[b][k] = s.bWl[b][k]; }
  __syncwarp();
  for (int L = MAXD - 1; L >= 1; L--) {
    if (d == L)
      for (int i = 0; i < c_nchild[b]; i++) {
        int c = c_child[@@STRIDE@@ * b + i];
        accumulate(s.X[b], s.X[c], s.dF[c], s.dN[c], s.dF[b], s.dN[b]);
      }
    __syncwarp();
  }
  if (b >= 1 && b < NB) torques(b, s.Q[b], s.dF[b], s.dN[b], s.did);
  __syncwarp();
  float rr = 0.f, tt = 0.f, ii = 0.f, ff = 0.f;
  for (int i = lane; i < NV; i += 32) {
    float tau = 0.f;
    if (i >= 6 && ctrl) {
      tau = c_kp[i] * (ctrl[i - 6] - s.q[i + 1]) - c_kv[i] * s.v[i];
      tau = fminf(fmaxf(tau, -c_frclim[i]), c_frclim[i]);
    }
    float r = s.did[i] + c_armature[i] * s.a[i] - tau - s.jtf[i];
    dbg[DBG_RESID + i] = r;
    rr += r * r; tt += tau * tau; ii += s.did[i] * s.did[i]; ff += s.jtf[i] * s.jtf[i];
  }
  rr = warp_sum(rr); tt = warp_sum(tt); ii = warp_sum(ii); ff = warp_sum(ff);
  if (lane == 0) {
    dbg[DBG_RESID_NORM] = sqrtf(rr); dbg[DBG_TAU_NORM] = sqrtf(tt); dbg[DBG_ID_NORM] = sqrtf(ii);
    dbg[DBG_MA_NORM] = s.ma_norm; dbg[DBG_JTF_NORM] = sqrtf(ff);
  }
  __syncwarp();
}
