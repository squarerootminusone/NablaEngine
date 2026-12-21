"""Shared rigid-body, solver, adjoint, and split-ordering CUDA primitives for forest_engine and g1_engine."""


def body_force_device(gravcomp=False):
    """body_force: Newton-Euler force F and moment N about the body origin for body b."""
    force_lines = (
        "  float m = c_mass[b], gc = c_gcomp[b];  // gravcomp: the force m (a - g) + gc m g (A holds a - g)\n"
        "  for (int k = 0; k < 3; k++) F[k] = m * (A[k] + u[k] + u2[k] + gc * c_grav[k]);\n"
    ) if gravcomp else (
        "  float m = c_mass[b];\n"
        "  for (int k = 0; k < 3; k++) F[k] = m * (A[k] + u[k] + u2[k]);\n"
    )
    return (
        "// force F and moment N about the body origin that body b alone needs (Newton-Euler at its COM)\n"
        "__device__ __forceinline__ void body_force(int b, const float* Q, const float* W, const float* AL, const float* A,\n"
        "                                           const float* ipos, float* F, float* N) {\n"
        "  float cvec[3], u[3], u2[3], wc[3];\n"
        "  qrot(Q, ipos, cvec);\n"
        "  cross(AL, cvec, u);\n"
        "  cross(W, cvec, wc);\n"
        "  cross(W, wc, u2);\n"
        + force_lines
        + "  float qi[4], l[3], Iw[3], Ia[3], cf[3];\n"
        "  qmul(Q, c_iquat + 4 * b, qi);\n"
        "  qrot_inv(qi, W, l);\n"
        "  for (int k = 0; k < 3; k++) l[k] *= c_inert[3 * b + k];\n"
        "  qrot(qi, l, Iw);\n"
        "  qrot_inv(qi, AL, l);\n"
        "  for (int k = 0; k < 3; k++) l[k] *= c_inert[3 * b + k];\n"
        "  qrot(qi, l, Ia);\n"
        "  cross(W, Iw, u);\n"
        "  cross(cvec, F, cf);\n"
        "  for (int k = 0; k < 3; k++) N[k] = Ia[k] + u[k] + cf[k];\n"
        "}\n"
    )


ACCUMULATE_DEVICE = r"""__device__ __forceinline__ void accumulate(const float* Xb, const float* Xc, const float* Fc, const float* Nc, float* F,
                                           float* N) {
  float r[3] = {Xc[0] - Xb[0], Xc[1] - Xb[1], Xc[2] - Xb[2]}, u[3];
  cross(r, Fc, u);
  for (int k = 0; k < 3; k++) { F[k] += Fc[k]; N[k] += Nc[k] + u[k]; }
}
"""

BODY_INERTIA_DEVICE = r"""// spatial inertia of body b about the point O, packed as J (xx yy zz xy xz yz), h = m c (3), m; c = com - O
__device__ __forceinline__ void body_inertia(int b, const float* Q, const float* X, const float* O, const float* ipos,
                                             float* J) {
  float qi[4], R[9], c[3], t[3];
  qmul(Q, c_iquat + 4 * b, qi);
  for (int k = 0; k < 3; k++) {
    float e[3] = {0.f, 0.f, 0.f};
    e[k] = 1.f;
    qrot(qi, e, R + 3 * k);  // column k of the inertia frame
  }
  const float* I = c_inert + 3 * b;
  J[0] = I[0] * R[0] * R[0] + I[1] * R[3] * R[3] + I[2] * R[6] * R[6];
  J[1] = I[0] * R[1] * R[1] + I[1] * R[4] * R[4] + I[2] * R[7] * R[7];
  J[2] = I[0] * R[2] * R[2] + I[1] * R[5] * R[5] + I[2] * R[8] * R[8];
  J[3] = I[0] * R[0] * R[1] + I[1] * R[3] * R[4] + I[2] * R[6] * R[7];
  J[4] = I[0] * R[0] * R[2] + I[1] * R[3] * R[5] + I[2] * R[6] * R[8];
  J[5] = I[0] * R[1] * R[2] + I[1] * R[4] * R[5] + I[2] * R[7] * R[8];
  qrot(Q, ipos, t);
  for (int k = 0; k < 3; k++) c[k] = X[k] + t[k] - O[k];
  float m = c_mass[b], cc = dot3(c, c);
  J[0] += m * (cc - c[0] * c[0]); J[1] += m * (cc - c[1] * c[1]); J[2] += m * (cc - c[2] * c[2]);
  J[3] -= m * c[0] * c[1]; J[4] -= m * c[0] * c[2]; J[5] -= m * c[1] * c[2];
  J[6] = m * c[0]; J[7] = m * c[1]; J[8] = m * c[2]; J[9] = m;
}

// (n, f) = I (w, v) for a packed spatial inertia about O; n = J w + h x v, f = m v - h x w
__device__ __forceinline__ void apply_inertia(const float* J, const float* w, const float* v, float* n, float* f) {
  float hv[3], hw[3];
  cross(J + 6, v, hv);
  cross(J + 6, w, hw);
  n[0] = J[0] * w[0] + J[3] * w[1] + J[4] * w[2] + hv[0];
  n[1] = J[3] * w[0] + J[1] * w[1] + J[5] * w[2] + hv[1];
  n[2] = J[4] * w[0] + J[5] * w[1] + J[2] * w[2] + hv[2];
  for (int k = 0; k < 3; k++) f[k] = J[9] * v[k] - hw[k];
}
"""

BODY_IPOS_DEVICE = r"""// COM offset of body b in its frame, with the per-world torso offset (domain randomization) applied
__device__ __forceinline__ void body_ipos(int b, const float* com, float* out) {
  for (int k = 0; k < 3; k++) out[k] = c_ipos[3 * b + k] + (b == (int)c_misc[1] ? com[k] : 0.f);
}
"""

ADJ_MATH_DEVICE = r"""__device__ __forceinline__ float dot4(const float* a, const float* b) {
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
  float hh = 0.5f * h, x = hh * sqrtf(dot3(w, w)), sc = adj_sinc(x), sh = hh * sc, nq = sqrtf(nq2);
  float rho[4] = {cosf(x), sh * w[0], sh * w[1], sh * w[2]}, qn[4], u[4], gu[4], gqn[4], gr[4];
  for (int k = 0; k < 4; k++) qn[k] = q[k] / nq;
  qmul(qn, rho, u);
  float nu = sqrtf(dot4(u, u)), od = 0.f;
  for (int k = 0; k < 4; k++) od += u[k] / nu * g[k];
  for (int k = 0; k < 4; k++) gu[k] = (g[k] - u[k] / nu * od) / nu;  // the final normalize
  float rc[4] = {rho[0], -rho[1], -rho[2], -rho[3]}, qc[4] = {qn[0], -qn[1], -qn[2], -qn[3]};
  qmul(gu, rc, gqn);  // u = qn rho: the transposes of left / right multiplication are products with the conjugates
  qmul(qc, gu, gr);
  float qd = dot4(qn, gqn);
  for (int k = 0; k < 4; k++) qbar[k] = (gqn[k] - qn[k] * qd) / nq;  // qn = normalize(q)
  // rho's dependence on w through x collapses to smooth even functions of x times w (no w / |w|)
  float coef = hh * hh * (-gr[0] * sc + hh * dot3(w, gr + 1) * adj_dsinc_x(x));
  for (int k = 0; k < 3; k++) wbar[k] = sh * gr[1 + k] + coef * w[k];
}
"""


def body_local_vjp_device(gravcomp=False):
    """inert_mul + body_local_vjp (A4 per-body RNE VJP)."""
    f1_line = (
        "  for (int k = 0; k < 3; k++) F1[k] = m * (A[k] + t[k] + wwc[k] + c_gcomp[b] * c_grav[k]);  // (gravcomp: body_force)\n"
    ) if gravcomp else (
        "  for (int k = 0; k < 3; k++) F1[k] = m * (A[k] + t[k] + wwc[k]);\n"
    )
    return (
        r"""// o = I x for the body inertia I = R_i diag(d) R_i' (qi: the inertia frame), as body_force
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
  float IW[3], IL[3], IL2[3], IWl[3], IWy[3], X[3], IX[3];
  inert_mul(qi, d, W, IW);
  inert_mul(qi, d, AL, IL);
  inert_mul(qi, d, AL2, IL2);
  inert_mul(qi, d, Wl, IWl);
  inert_mul(qi, d, Wy, IWy);
  cross(Wl, W, X);  // Wl x W
  inert_mul(qi, d, X, IX);
  // forces (bVl = F1, bWl = N1, bVy = F2, bWy = N2)
  float wc[3], wwc[3], F1[3], F2[3];
  cross(W, c, wc);
  cross(W, wc, wwc);
  cross(AL, c, t);
"""
        + f1_line
        + r"""  cross(AL2, c, t);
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
"""
    )


def adj_limits_device(forest=False):
    """adj_row_impedance + adj_limits<DBG>."""
    q_idx = "DQADR(i)" if forest else "i + 1"
    on_cond = (
        "i0 + lane < NV && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f"
        if forest else
        "i0 + lane < NV && i >= 6 && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f"
    )
    hdr_expr = "((unsigned)s.hdr >> 18) & 63u" if forest else "((unsigned)s.hdr >> 16) & 255u"
    return (
        r"""__device__ __noinline__ void adj_row_impedance(const float* solref, const float* solimp, float pos, float invw,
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
"""
        + f"    limit_dists(i, s.q[{q_idx}], &dmin, &dmax);  // the forward's test (step.py)\n"
        + f"    const bool on = {on_cond};\n"
        + r"""    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      const int r = nl + __popc(bal & below);
      const float pos = fminf(dmin, dmax), sg = dmin < dmax ? 1.f : -1.f;  // lower limit: J = +e_i, upper: -e_i
      const bool act = (s.zone[r >> 5] >> (r & 31)) & 1u;
      float ri[6], pq, pv;
      adj_row_impedance(c_jsolref, c_jsolimp, pos, c_dinvw[i], ri);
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
"""
        + f"  if (lane == 0 && nl != (int)({hdr_expr})) s.flags |= (int)ADJ_REPLAY_MISMATCH;\n"
        + r"""  __syncwarp();
  APROF_COUNT(APROF_COUNT_LIMIT_ROWS, nl);
  APROF(APROF_LIMITS);
}
"""
    )


def adj_debug_device(forest=False):
    """dbg_put, dbg_qpos, adj_residual under #ifdef DK_ADJ_DEBUG."""
    stride = "NCH" if forest else "3"
    return (
        r"""__device__ void dbg_put(float* dst, const float* src, int n, float sg, int lane) {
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
"""
        + f"        int c = c_child[{stride} * b + i];\n"
        + r"""        accumulate(s.X[b], s.X[c], s.dF[c], s.dN[c], s.dF[b], s.dN[b]);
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
"""
    )


STEP_IMPEDANCE_DEVICE = r"""// impedance (k, b, imp) at pos_imp with refsafe (timeconst >= 2 h); explicit roundings: the adjoint's kbimp_d calls it
__device__ __forceinline__ void kbimp(const float* solref, const float* solimp, float pos_imp, float h, float* k,
                                      float* b, float* imp) {
  float tc = fmaxf(solref[0], RMUL(2.f, h)), dr = solref[1];
  float dmin = fminf(fmaxf(solimp[0], 1e-4f), 0.9999f), dmax = fminf(fmaxf(solimp[1], 1e-4f), 0.9999f);
  float width = fmaxf(1e-15f, solimp[2]), mid = fminf(fmaxf(solimp[3], 1e-4f), 0.9999f);
  const float power = SOLIMP_POW2 ? 2.f : fmaxf(1.f, solimp[4]);  // a constant: pow_imp folds to x * x and mid
  *k = 1.f / fmaxf(1e-15f, RMUL(RMUL(RMUL(RMUL(RMUL(dmax, dmax), tc), tc), dr), dr));
  *b = 2.f / fmaxf(1e-15f, RMUL(dmax, tc));
  float x = fabsf(pos_imp) / width;
  if (dmin == dmax || solimp[2] <= 1e-15f) *imp = RMUL(0.5f, RADD(dmin, dmax));
  else if (x <= 0.f) *imp = dmin;
  else if (x >= 1.f) *imp = dmax;
  else if (power == 1.f) *imp = RFMA(x, RSUB(dmax, dmin), dmin);
  else *imp = fminf(fmaxf(imp_raw(x, dmin, dmax, mid, power, x <= mid), dmin), dmax);
}

// the distances of hinge dof i at angle q to its lower and upper limit (the limit rows' test and pos: one IEEE
// subtraction each; the adjoint's adj_limits replays the test)
__device__ __forceinline__ void limit_dists(int i, float q, float* dmin, float* dmax) {
  *dmin = RSUB(q, c_jrange[2 * i]);
  *dmax = RSUB(c_jrange[2 * i + 1], q);
}
"""


def con_jv_device(forest=False):
    """efc_D, dk_is_ptr, and con_jv (contact Jacobian-vector product)."""
    cd = "CD" if forest else "3"
    return (
        r"""// a row's D = 1 / max(R, 1e-15), R = invw (1 - imp) / imp
__device__ __forceinline__ float efc_D(float iw, float imp) { return 1.f / fmaxf(RMUL(iw, RSUB(1.f, imp)) / imp, 1e-15f); }

template <class T> struct dk_is_ptr { static constexpr bool value = false; };
template <class T> struct dk_is_ptr<T*> { static constexpr bool value = true; };

// con_dot[c][d] = J_c,d v for every contact and frame direction (one lane per pair; v a shared NV vector)
template <class S>
__device__ void con_jv(S& s, const float* v, int lane) {
  int ncon = min(s.ncon, MAXCON);
"""
        + f"  for (int q = lane; q < {cd} * ncon; q += 32) {{\n"
        + f"    int c = q / {cd}, nd = s.con_nd[c];\n"
        + f"    const float* J = s.con_J[c][q % {cd}];\n"
        + r"""    const unsigned char* dof = s.con_dof[c];
    float a0 = 0.f, a1 = 0.f;  // even / odd support entries (unrolled and predicated: the loads are independent)
#if DK_JV_VEC && KDOF == 16
    if constexpr (dk_is_ptr<decltype(s.con_J)>::value) {
      const uint4 dw = *reinterpret_cast<const uint4*>(dof);  // the KDOF support dofs, 4 per word
      const unsigned dws[4] = {dw.x, dw.y, dw.z, dw.w};
#pragma unroll
      for (int k4 = 0; k4 < KDOF; k4 += 4) {
        float4 j4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k4 < nd) j4 = *reinterpret_cast<const float4*>(J + k4);
        const float jk[4] = {j4.x, j4.y, j4.z, j4.w};
#pragma unroll
        for (int t = 0; t < 4; t += 2) {
          const int k = k4 + t;
          if (k < nd) a0 += jk[t] * v[(dws[k4 >> 2] >> (8 * t)) & 255u];
          if (k + 1 < nd) a1 += jk[t + 1] * v[(dws[k4 >> 2] >> (8 * t + 8)) & 255u];
        }
      }
    } else
#endif
    {
#pragma unroll
      for (int k = 0; k < KDOF; k += 2) {
        if (k < nd) a0 += J[k] * v[dof[k]];
        if (k + 1 < nd) a1 += J[k + 1] * v[dof[k + 1]];
      }
    }
"""
        + f"    s.con_dot[c][q % {cd}] = a0 + a1;\n"
        + "  }\n"
        + "  __syncwarp();\n"
        + "}\n"
    )


ROW_EVAL_DEVICE = r"""// The piece of row r's cost at x (0 inactive, 1 quadratic, 2 / 3 the linear frictionloss pieces), with the cost
// derivative s'(x) and the curvature (D on the quadratic piece, else 0); D the row's, F its frictionloss bound.
__device__ __forceinline__ int row_piece(int r, float x, float D, float F, float* ds, float* dd) {
  if (NFLOSS > 0 && r < NFLOSS) {
    float R = 1.f / D;
    if (x <= -R * F) { *ds = -F; *dd = 0.f; return 2; }
    if (x >= R * F) { *ds = F; *dd = 0.f; return 3; }
    *ds = D * x; *dd = D; return 1;
  }
  if (x < 0.f) { *ds = D * x; *dd = D; return 1; }
  *ds = 0.f; *dd = 0.f; return 0;
}
__device__ __forceinline__ float row_cost(int z, float x, float D, float F) {  // the row's cost s(x) on piece z
  if (NFLOSS > 0 && z >= 2) { float R = 1.f / D; return (z == 2 ? -F * x : F * x) - 0.5f * R * F * F; }
  return z == 1 ? 0.5f * D * x * x : 0.f;
}
template <class S>
__device__ __forceinline__ float row_floss(const S& s, int r) {  // frictionloss bound of row r (0 for the others)
  return NFLOSS > 0 && r < NFLOSS ? c_floss[s.efc_a[r]] : 0.f;
}

// row cost derivative s'(x), curvature (D on the quadratic zone, else 0) and cost s(x)
template <class S>
__device__ __forceinline__ void row_eval(const S& s, int r, float x, float* ds, float* dd, float* cost) {
  float D = s.efc_D[r], F = row_floss(s, r);
  *cost = row_cost(row_piece(r, x, D, F, ds, dd), x, D, F);
}
"""


def newton_common_device(forest=False):
    """row_zone, zone_word, tape_put, newton_grad, matvec."""
    efc_bits = "EFC_BITS" if forest else "8"
    return (
        r"""// zone of row r at x (the piece of its cost): 0 inactive, 1 quadratic, 2 / 3 the linear frictionloss pieces
template <class S>
__device__ __forceinline__ int row_zone(const S& s, int r, float x) {
  float ds, dd;
  return row_piece(r, x, s.efc_D[r], row_floss(s, r), &ds, &dd);
}

// tape: the rows on their quadratic zone at the current jar, as bits (lane j returns rows 32 j .. 32 j + 31)
template <class S>
__device__ __noinline__ unsigned zone_word(const S& s, int lane) {
  unsigned z = 0u;
"""
        + f"  const int nefc = uniform_int(s.nefc, {efc_bits});\n"
        + r"""  for (int r0 = 0; r0 < nefc; r0 += 32) {
    int r = r0 + lane;
    unsigned b = __ballot_sync(0xffffffffu, r < nefc && row_zone(s, r, s.efc_jar[r]) == 1);
    if (lane == r0 >> 5) z = b;
  }
  return z;
}

// tape: n words from shared memory into the record and zeros up to word end, lane-strided streaming stores
__device__ __noinline__ void tape_put(float* dst, const float* src, int n, int end, int lane) {
  for (int i = lane; i < end; i += 32) __stcs(dst + i, i < n ? src[i] : 0.f);
}

// constraint forces at the current jar, J^T f into tmp and grad = M qacc - qfrc_smooth - J^T f; returns |grad|
template <class S>
#if DK_GRAD_COST
__device__ DK_INL_GRAD float2 newton_grad(S& s, int lane, bool forces = true, float extra = 0.f) {
#else
__device__ DK_INL_GRAD float newton_grad(S& s, int lane, bool forces = true) {
#endif
  if (forces)
    for (int r = lane; r < s.nefc; r += 32) {
      float ds, dd, c;
      row_eval(s, r, s.efc_jar[r], &ds, &dd, &c);
      s.efc_jv[r] = -ds;  // the line search's J p is not needed any more
    }
  __syncwarp();
  SUBPROF(20);
  rows_jtf(s, s.efc_jv, s.tmp, lane);
  float gn = 0.f;
  for (int i = lane; i < NV; i += 32) { float g = s.Ma[i] - s.qsm[i] - s.tmp[i]; s.grad[i] = g; gn += g * g; }
  __syncwarp();
#if DK_GRAD_COST
  for (int o = 16; o > 0; o >>= 1) {  // warp_sum of both (the same sums, interleaved)
    gn += __shfl_xor_sync(0xffffffffu, gn, o);
    extra += __shfl_xor_sync(0xffffffffu, extra, o);
  }
  return make_float2(sqrtf(gn), extra);
#else
  return sqrtf(warp_sum(gn));
#endif
}

// out = A v for a symmetric shared NV x NV matrix stored as its packed lower triangle
__device__ DK_INL_MATVEC void matvec(const float* A, const float* v, float* out, int lane) {
  for (int i = lane; i < NV; i += 32) {  // one trip count for all lanes: element (i, j) from row max(i, j)
    const int ri = TRI(i, 0);
    float acc = 0.f, acc2 = 0.f;  // even / odd columns
#pragma unroll
    for (int j = 0; j < NV; j++) {  // fully unrolled, no branches: TRI(j, 0) is a constant
      const float* e = A + (j <= i ? ri + j : TRI(j, 0) + i);
      if (j & 1) acc2 += *e * v[j]; else acc += *e * v[j];
    }
    out[i] = acc + acc2;
  }
  __syncwarp();
}
"""
    )


ORDER_WORLD_DEVICE = r"""// DK_SPLIT_ORDER's ordering memory (after the Hand records): counters cnt[SPLIT_MAXSUB][SPLIT_NBUCKET] (zero at the
// call), then order[2][SPLIT_NBUCKET][nw]: substep k's worlds of bucket b (most rows first) at order[k & 1][b]
#if DK_SPLIT_ORDER
// block i's world in bucket order via warp prefix scan over SPLIT_NBUCKET counters
__device__ __forceinline__ int dk_order_world(const int* cnt, const int* order, int nw, int i, int lane) {
  constexpr int PER = (SPLIT_NBUCKET + 31) / 32;
  int c[PER], s = 0;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const int b = lane * PER + j;
    c[j] = b < SPLIT_NBUCKET ? cnt[b] : 0;
    s += c[j];
  }
  int incl = s;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += t;
  }
  const int excl = incl - s;
  const unsigned m = __ballot_sync(0xffffffffu, i >= excl && i < incl);  // one lane (the counters sum to nw > i)
  const int src = __ffs(m) - 1;
  int b = lane * PER + PER - 1, r = i - excl;
  bool found = false;
#pragma unroll
  for (int j = 0; j < PER; j++) {  // the lane's first bucket j with r < c[0] + ... + c[j]
    if (!found && r < c[j]) { b = lane * PER + j; found = true; }
    else if (!found) r -= c[j];
  }
  b = __shfl_sync(0xffffffffu, b, src);
  r = __shfl_sync(0xffffffffu, r, src);
  return order[(size_t)b * nw + r];
}
#endif
"""
