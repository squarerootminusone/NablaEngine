"""Per-world physics parameters (nablaengine.params.PhysicsParams): apply() edits the engine (adjoint.cuda_source),
the host kernels (host.KERNEL), and kinematics (kinematics.KIN_DEVICE) of a build with parameters; a build without
them is unchanged."""
from nablaengine.codegen.text import patch as _patch

FOREST_FIELDS = ("foot_solref", "foot_solimp", "dof_damping", "dof_armature", "dof_frictionloss", "frictionloss_solref",
                 "frictionloss_solimp", "torso_mass", "torso_inertia", "foot_torsional", "object_size", "gravity",
                 "xfrc", "body_inertial", "sole_thickness", "foot_offset", "actuator_kp", "actuator_kv")


def header(m, params, pw_off):
    """#defines of a build with parameters (prepended to the engine's text)."""
    lay = params.layout(m.nv)
    off = lambda f: lay[f][0] if f in lay else -1
    return (f"#define NPARAM {params.width(m.nv)}  // per-world parameters (nablaengine.params: {', '.join(lay)})\n"
            f"#define PW_OFF {pw_off}  // their offset in a world's com row\n"
            f"#define COM_STRIDE (PW_OFF + NPARAM)  // floats per world of the com input\n"
            f"#define PW_SOLREF {off('foot_solref')}\n#define PW_SOLIMP {off('foot_solimp')}\n"
            f"#define PW_DAMP {off('dof_damping')}\n#define PW_ARM {off('dof_armature')}\n"
            + (f"#define PW_TMASS {off('torso_mass')}\n#define PW_TINERT {off('torso_inertia')}\n"
               if "torso_mass" in lay or "torso_inertia" in lay else "")
            + (f"#define PW_TORS {off('foot_torsional')}\n" if "foot_torsional" in lay else ""))


STRIDE = (
    ("com[w * 3 + lane]", "com[(size_t)w * COM_STRIDE + lane]"),
    ("com[(size_t)w * 3 + lane]", "com[(size_t)w * COM_STRIDE + lane]"),
    ("com[(size_t)w * COM_WORDS + lane]", "com[(size_t)w * COM_STRIDE + lane]"),
    ("com + (size_t)w * COM_WORDS + 3", "com + (size_t)w * COM_STRIDE + 3"),
)
LOAD = ("  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];\n",
        "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];\n"
        "  for (int i = lane; i < NPARAM; i += 32) s.pw[i] = com[(size_t)w * COM_STRIDE + PW_OFF + i];  // (world_params)\n"
        "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n")
LOAD_ADJ = (LOAD[0], LOAD[1] + "  for (int i = lane; i <= NPARAM; i += 32) s.gpw[i] = 0.f;  // (world_params)\n")
SPLIT = (
    ("  for (int i = lane; i < NV; i += 32) { g.qsm[i] = s.qsm[i]; g.qacc0[i] = s.qacc0[i]; }\n",
     "  for (int i = lane; i < NV; i += 32) { g.qsm[i] = s.qsm[i]; g.qacc0[i] = s.qacc0[i]; g.dampw[i] = s.dampw[i]; }\n",
     1),
    ("    s.qpos = q; s.qvel = v; s.qsm = g.qsm;", "    s.qpos = q; s.qvel = v; s.qsm = g.qsm; s.dampw = g.dampw;", 1),
)
FOOT_ADJ = (
    "  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);\n",
    "  const float *sref = PSOLREF(pair), *simp = PSOLIMP(pair);\n"
    "  float fsi[5];\n"
    "  if (PFOOT(pair)) {  // the world's foot-pair impedance (world_params)\n"
    "    if (PW_SOLREF >= 0) sref = s.pw + (PW_SOLREF >= 0 ? PW_SOLREF : 0);\n"
    "    if (PW_SOLIMP >= 0) {\n"
    "      for (int k = 0; k < 4; k++) fsi[k] = s.pw[(PW_SOLIMP >= 0 ? PW_SOLIMP : 0) + k];\n"
    "      fsi[4] = PSOLIMP(pair)[4];\n"
    "      simp = fsi;\n"
    "    }\n"
    "  }\n"
    "  adj_row_impedance(sref, simp, d, contact_invw(pair, mu), ri);\n", 1)

PARTIALS_DEVICE = r"""
// world_params: d Psi / d theta of one foot contact's quadratic rows, theta = (time constant, damping ratio, dmin, dmax,
// width, midpoint, mu) into pp[7] (added); the rows and their terms as contact_psi_vjp's dist cotangent
__device__ __noinline__ void contact_param_vjp(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                               float mu, int dim, unsigned zone, float d, float D, float k, float b,
                                               float imp, float invw, const float* solref, const float* solimp,
                                               float* pp) {
  float vf[3], af[3], lf[3];
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  const float h = c_misc[0], tc = fmaxf(solref[0], RMUL(2.f, h)), dr = solref[1];
  const float dmin = fminf(fmaxf(solimp[0], 1e-4f), 0.9999f), dmax = fminf(fmaxf(solimp[1], 1e-4f), 0.9999f);
  const float width = fmaxf(1e-15f, solimp[2]), mid = fminf(fmaxf(solimp[3], 1e-4f), 0.9999f);
#ifdef ADJ_SOLIMP_POWER
  const float power = ADJ_SOLIMP_POWER;
#else
  const float power = fmaxf(1.f, solimp[4]);
#endif
  const float fmin_ = solimp[0] > 1e-4f && solimp[0] < 0.9999f ? 1.f : 0.f;  // dmin / dmax / mid not clamped
  const float fmax_ = solimp[1] > 1e-4f && solimp[1] < 0.9999f ? 1.f : 0.f;
  const float fmid = solimp[3] > 1e-4f && solimp[3] < 0.9999f ? 1.f : 0.f;
  float dk[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, db[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, di[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  // the standard form k = 1 / (dmax tc dr)^2, b = 2 / (dmax tc) (tc above its 2 h floor); the direct form, each entry on
  // its own as MuJoCo Warp's _contact_kbimp: solref[0] <= 0: k = -solref[0] / dmax^2, solref[1] <= 0: b = -solref[1] / dmax
  const bool kdir = solref[0] <= 0.f, bdir = solref[1] <= 0.f;
  if (kdir) dk[0] = -1.f / fmaxf(1e-15f, dmax * dmax);
  else {
    if (solref[0] > RMUL(2.f, h)) dk[0] = -2.f * k / tc;
    dk[1] = -2.f * k / dr;
  }
  if (bdir) db[1] = -1.f / fmaxf(1e-15f, dmax);
  else if (solref[0] > RMUL(2.f, h)) db[0] = -b / tc;
  dk[3] = -2.f * k / dmax * fmax_; db[3] = -b / dmax * fmax_;
  const float x = fabsf(d) / width;
  if (dmin == dmax || solimp[2] <= 1e-15f) { di[2] = 0.5f * fmin_; di[3] = 0.5f * fmax_; }
  else if (x <= 0.f) di[2] = fmin_;
  else if (x >= 1.f) di[3] = fmax_;
  else if (power == 1.f) { di[2] = (1.f - x) * fmin_; di[3] = x * fmax_; di[4] = -(dmax - dmin) * x / width; }
  else {
    const bool lo = x <= mid;
    const float raw = imp_raw(x, dmin, dmax, mid, power, lo);
    if (raw <= dmin) di[2] = fmin_;
    else if (raw >= dmax) di[3] = fmax_;
    else {
      const float yv = (raw - dmin) / (dmax - dmin), y_ = lo ? x : 1.f - x, ym = lo ? mid : 1.f - mid;
      const float dydx = power * powf(y_, power - 1.f) / powf(ym, power - 1.f);
      const float dydm = -(power - 1.f) * powf(y_, power) / powf(ym, power) * (lo ? 1.f : 1.f);
      di[2] = (1.f - yv) * fmin_; di[3] = yv * fmax_;
      di[4] = (dmax - dmin) * dydx * (-x / width);
      di[5] = (dmax - dmin) * dydm * fmid;
    }
  }
  const float om = 1.f - imp, R = invw * om / imp;
  const float dDdi = R > 1e-15f ? 1.f / (invw * om * om) : 0.f;
  const float dDdmu = (R > 1e-15f && dim == 3) ? -D * (2.f / mu + 2.f * mu / (1.f + mu * mu)) : 0.f;
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim != 3)) continue;
    const int t = 1 + (e >> 1);
    const float se = dim == 3 ? ((e & 1) ? -1.f : 1.f) : 0.f, sm = se * mu;
    const float uv = vf[0] + sm * vf[t], ua = af[0] + sm * af[t], ul = lf[0] + sm * lf[t];
    const float xe = ua + k * imp * d + b * uv;
    for (int q = 0; q < 6; q++) pp[q] += ul * (dDdi * di[q] * xe + D * (d * (dk[q] * imp + k * di[q]) + db[q] * uv));
    pp[6] += dDdmu * xe * ul + D * se * ((af[t] + b * vf[t]) * ul + xe * lf[t]);
  }
}
"""
PARTIALS4_DEVICE = (PARTIALS_DEVICE
                    .replace("__device__ __noinline__ void contact_param_vjp(", "__device__ __noinline__ void contact_param_vjp4(")
                    .replace("                                               float* pp) {",
                             "                                               float* pp, const float* Ov, const float* Oa,\n"
                             "                                               const float* Ol, float mus ROLL_PARAM) {")
                    .replace("(R > 1e-15f && dim == 3)", "(R > 1e-15f && dim >= 3)")
                    .replace("if (!((zone >> e) & 1u) || (e > 0 && dim != 3)) continue;",
                             "if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;")
                    .replace("const float se = dim == 3 ? ((e & 1) ? -1.f : 1.f) : 0.f, sm = se * mu;",
                             "const float se = dim >= 3 ? ((e & 1) ? -1.f : 1.f) : 0.f, sm = se * mu;")
                    .replace("""    pp[6] += dDdmu * xe * ul + D * se * ((af[t] + b * vf[t]) * ul + xe * lf[t]);
  }
}
""", """    pp[6] += dDdmu * xe * ul + D * se * ((af[t] + b * vf[t]) * ul + xe * lf[t]);
  }
  if (dim == 4) {  // the spin rows (condim 4): D and the impedance as the pyramid rows', u = n +- mus r
    const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), wl = dot3(fr, Ol);
    for (int e = 4; e < 6; e++) {
      if (!((zone >> e) & 1u)) continue;
      const float se = (e & 1) ? -1.f : 1.f, sm = se * mus;
      const float uv = vf[0] + sm * wv, ua = af[0] + sm * wa, ul = lf[0] + sm * wl;
      const float xe = ua + k * imp * d + b * uv;
      for (int q = 0; q < 6; q++) pp[q] += ul * (dDdi * di[q] * xe + D * (d * (dk[q] * imp + k * di[q]) + db[q] * uv));
      pp[6] += dDdmu * xe * ul;
      pp[7] += D * se * ((wa + b * wv) * ul + xe * wl);
    }
  }
#if HAS_CONDIM6 && !defined(ELLIPTIC)
  for (int e = 6; e < 10; e++) {  // the rolling rows (condim 6): D and the impedance as the pyramid rows'
    if (!(zone & (1u << e))) continue;
    float uu[3];
    roll_row(e, mur, fr, Vv, Va, Vl, Ov, Oa, Ol, uu);
    const float ul = uu[2], uv = uu[0], x_e = uu[1] + k * imp * d + b * uv;
    for (int q = 0; q < 6; q++)
      pp[q] += ul * (dDdi * di[q] * x_e + D * (d * (dk[q] * imp + k * di[q]) + db[q] * uv));
    pp[6] += dDdmu * x_e * ul;
  }
#endif
}
"""))
assert PARTIALS4_DEVICE.count("contact_param_vjp4(") == 1 and PARTIALS4_DEVICE.count("pp[7] +=") == 1

_PP_SUM_OLD = "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n"
_PP_SUM_NEW = (
    "    for (int q = 0; q < 7; q++) {  // the batch's foot-pair terms, summed in a fixed order (world_params)\n"
    "      const float v = -warp_sum(pp[q]);  // (Psi's derivatives are the adjoint's P: the gradient is -P)\n"
    "      if (lane == 0) {\n"
    "        if (q < 2 && PW_SOLREF >= 0) s.gpw[(PW_SOLREF >= 0 ? PW_SOLREF : 0) + q] += v;\n"
    "        else if (q >= 2 && q < 6 && PW_SOLIMP >= 0) s.gpw[(PW_SOLIMP >= 0 ? PW_SOLIMP : 0) + q - 2] += v;\n"
    "        else if (q == 6) s.gpw[NPARAM] += v;\n"
    "      }\n"
    "    }\n"
    + _PP_SUM_OLD)

ADJ_GCTRL = ("  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];\n",
             "  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + i] = s.ubar[i];  // (world_params)\n"
             "  __syncwarp();\n"
             "  for (int i = lane; i <= NPARAM; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + NU + i] = s.gpw[i];\n", 1)
ARMATURE = (
    ("    s.M[TRI(j, j)] = dot3(sw, n) + dot3(sv, f) + c_armature[j];",
     "    s.M[TRI(j, j)] = dot3(sw, n) + dot3(sv, f) + s.pw[(PW_ARM >= 0 ? PW_ARM : 0) + j];  // (world_params)", 1),
    ("        s.M[TRI(r0 + j, r0 + i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? c_armature[r0 + j] : 0.f);",
     "        s.M[TRI(r0 + j, r0 + i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? s.pw[(PW_ARM >= 0 ? PW_ARM : 0) + r0 + j] : 0.f);"
     "  // (world_params)", 1),
    ("float r = s.did[i] + c_armature[i] * s.a[i]",
     "float r = s.did[i] + s.pw[(PW_ARM >= 0 ? PW_ARM : 0) + i] * s.a[i]", 1),
)
PARTIALS_CALL = (
    "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
    "  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"
    "#if HAS_CONDIM4\n"
    "    contact_param_vjp4(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, pp, Ov, Oa,"
    " Ol, dim == 4 ? PMUS(pair) : 0.f ROLL_ARG(pair));\n"
    "#else\n"
    "    contact_param_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, pp);\n"
    "#endif\n"
    "  }\n"
    "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n", 1)
PARTIALS = (
    ("__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,\n"
     "                                                 float* dbg) {",
     "__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,\n"
     "                                                 float* dbg, float* pp) {", 1),
    PARTIALS_CALL,
    ("    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles\n",
     "    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles\n"
     "    float pp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // its foot-pair parameter terms (world_params)\n", 1),
    ("      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg) < 0.f);\n",
     "      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg, pp) < 0.f);\n", 1),
    (_PP_SUM_OLD, _PP_SUM_NEW, 1),
)
_CC_HEAD = ("float* dbg CC_REC_PARAM) {", "float* dbg) {", "float* dbg, float* pp) {", "float* dbg, float* pp CC_REC_PARAM) {")
_CC_CALL = ("cw, dbg CC_REC_ARG)", "cw, dbg)", "cw, dbg, pp)", "cw, dbg, pp CC_REC_ARG)")


PARTIALS_ELL_DEVICE = r"""
// world_params (elliptic cone): d Psi_c / d mu into pp[6] (foot_solref / foot_solimp / foot_torsional are refused on
// elliptic builds, so pp[0..5] and pp[7] stay 0). Handles condim 1, 3, and 4 across bottom (zone & 1) and cone (zone & 2).
__device__ __noinline__ void contact_param_vjp_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                   float mu, int dim, unsigned zone, float d, float D, float k, float b,
                                                   float imp, float* pp, const float* Ov, const float* Oa,
                                                   const float* Ol, float mus ROLL_PARAM) {
  if (dim < 3 || !zone || !(mu > 0.f)) return;
#if HAS_CONDIM6
  float x[6], l[6], f[6];  // the rows with a friction of their own (j >= 3) keep it: only D_j (~ 1 / mu^2) moves
  ell6_rows(Vv, Va, Vl, fr, mu, dim, d, k, b, imp, Ov, Oa, Ol, mus, mur, x, l, f);
  float Sr = 0.f, TTr = 0.f;
  for (int j = 3; j < 6; j++) { Sr += f[j] * f[j] * x[j] * l[j]; TTr += f[j] * f[j] * x[j] * x[j]; }
  if (zone & 1u) { pp[6] += -2.f * D * Sr / (ELL_ISQ * ELL_ISQ * mu * mu * mu); return; }
  const float em = mu * ELL_ISQ, em2 = em * em, A = D / (1.f + em2);
  const float xl = x[1] * l[1] + x[2] * l[2], xx = x[1] * x[1] + x[2] * x[2];
  const float T = sqrtf(mu * mu * xx + TTr);
  if (!(zone & 2u) || !(T > 0.f) || A == 0.f) return;
  const float S = mu * mu * xl + Sr, B = x[0] - T, C = l[0] - S / T, dT = mu * xx / T;
  pp[6] += -A * (2.f * em2) / (mu * (1.f + em2)) * B * C - A * dT * C + A * B * (S / (T * T) * dT - 2.f * mu * xl / T);
#else
  float vf[4], af[4], lf[4];
#pragma unroll
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  const bool tor = dim == 4;
  vf[3] = tor ? dot3(fr, Ov) : 0.f; af[3] = tor ? dot3(fr, Oa) : 0.f; lf[3] = tor ? dot3(fr, Ol) : 0.f;
  const float x0 = af[0] + k * imp * d + b * vf[0], x1 = af[1] + b * vf[1], x2 = af[2] + b * vf[2],
              x3 = tor ? (af[3] + b * vf[3]) : 0.f;
  if (zone & 1u) {
    if (tor && mus > 0.f) {
      const float s2 = RMUL(ELL_ISQ, ELL_ISQ), sr = RMUL(s2, RMUL(mu, mu) / RMUL(mus, mus));
      pp[6] += -2.f * (D / sr) * x3 * lf[3] / mu;
    }
    return;
  }
  if (zone & 2u) {
    const float em = mu * ELL_ISQ, em2 = em * em, A = D / (1.f + em2);
    const float u1 = x1 * mu, u2 = x2 * mu, u3 = tor ? x3 * mus : 0.f;
    const float T = sqrtf(u1 * u1 + u2 * u2 + u3 * u3);
    if (T > 0.f && A != 0.f) {
      const float xl = x1 * lf[1] + x2 * lf[2];
      const float B = x0 - T;
      const float num = mu * mu * xl + (tor ? mus * mus * x3 * lf[3] : 0.f);
      const float C = lf[0] - num / T;
      const float dA = -A * (2.f * em2) / (mu * (1.f + em2));
      const float dT = (u1 * u1 + u2 * u2) / (T * mu);
      const float dB = -dT;
      const float dC = -(2.f * mu * xl) / T + (num / (T * T)) * dT;
      pp[6] += dA * B * C + A * dB * C + A * B * dC;
    }
  }
#endif
}
"""
PARTIALS_ELL_CALL = (
    "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
    "  if (PFOOT(pair) && zone) {  // the foot pair's friction gradient (world_params, elliptic)\n"
    "#if HAS_CONDIM4\n"
    "    contact_param_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, pp, Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f ROLL_ARG(pair));\n"
    "#else\n"
    "    contact_param_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, pp, nullptr, nullptr, nullptr, 0.f);\n"
    "#endif\n"
    "  }\n"
    "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n", 1)


TORSO_DEVICE = r"""
// the torso's mass (k 0) and principal moments (k 1..3) of a world (pw: its parameters), the model's without the field
__device__ __forceinline__ float torso_param(const float* pw, int k) {
  const int b = (int)c_misc[1];
  if (k == 0) return PW_TMASS >= 0 ? pw[PW_TMASS >= 0 ? PW_TMASS : 0] : c_mass[b];
  return PW_TINERT >= 0 ? pw[(PW_TINERT >= 0 ? PW_TINERT : 0) + k - 1] : c_inert[3 * b + k - 1];
}
"""
BODY_IPOS = (
    r"""__device__ __forceinline__ void body_ipos(int b, const float* com, float* out) {
  for (int k = 0; k < 3; k++) out[k] = c_ipos[3 * b + k] + (b == (int)c_misc[1] ? com[k] : 0.f);
}
""",
    r"""__device__ __forceinline__ void body_ipos(int b, const float* com, float* out) {  // (world_params: out[7], com[7])
  for (int k = 0; k < 3; k++) out[k] = c_ipos[3 * b + k] + (b == (int)c_misc[1] ? com[k] : 0.f);
  out[3] = b == (int)c_misc[1] ? com[3] : c_mass[b];  // mass
  for (int k = 0; k < 3; k++) out[4 + k] = b == (int)c_misc[1] ? com[4 + k] : c_inert[3 * b + k];  // principal moments
}
""" + TORSO_DEVICE, 1)
TORSO_LOAD = ("  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];\n",
              "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];\n"
              "  if (lane < 4) s.com[3 + lane] = torso_param(com + (size_t)w * COM_STRIDE + PW_OFF, lane);  // (world_params)\n")
TORSO_VJP = r"""// d psi_b / d theta of the torso's mass and principal moments (world_params): F1 = m f1, N1 = I AL + W x I W + c x F1,
// F2 = m f2, N2 = I AL2 + c x F2, f1 = A + AL x c + W x (W x c), f2 = A2 + AL2 x c, I = sum_k d_k r_k r_k' (r_k: the
// inertia frame's axes); psi_b = F1.Vl + N1.Wl + F2.Vy + N2.Wy
__device__ void torso_param_vjp(int b, const float* Q, const float* ipos, const float* W, const float* AL, const float* A,
                                const float* AL2, const float* A2, const float* Wl, const float* Vl, const float* Wy,
                                const float* Vy, float* dm, float* dI) {
  float c[3], t[3], wc[3], wwc[3], f1[3], f2[3], u[3], qi[4];
  qrot(Q, ipos, c);
  cross(W, c, wc);
  cross(W, wc, wwc);
  cross(AL, c, t);
  for (int k = 0; k < 3; k++) f1[k] = A[k] + t[k] + wwc[k] + c_gcomp[b] * c_grav[k];  // (gravcomp)
  cross(AL2, c, t);
  for (int k = 0; k < 3; k++) f2[k] = A2[k] + t[k];
  *dm = dot3(f1, Vl) + dot3(f2, Vy);
  cross(c, f1, u);
  *dm += dot3(u, Wl);
  cross(c, f2, u);
  *dm += dot3(u, Wy);
  qmul(Q, c_iquat + 4 * b, qi);
  for (int k = 0; k < 3; k++) {
    float e[3] = {0.f, 0.f, 0.f}, r[3], wr[3];
    e[k] = 1.f;
    qrot(qi, e, r);
    cross(W, r, wr);
    dI[k] = dot3(r, AL) * dot3(r, Wl) + dot3(r, W) * dot3(wr, Wl) + dot3(r, AL2) * dot3(r, Wy);
  }
}

"""
TORSO_GRAD = r"""    if (b == (int)c_misc[1] && (PW_TMASS >= 0 || PW_TINERT >= 0)) {  // the torso's parameters: -d psi (world_params)
      float dm, dI[3];
      torso_param_vjp(b, s.Q[b], ip, s.W[b], s.AL[b], s.A[b], s.AL2[b], s.A2[b], s.Wl[b], s.Vl[b], s.Wy[b], s.Vy[b],
                      &dm, dI);
      if (PW_TMASS >= 0) s.gpw[PW_TMASS >= 0 ? PW_TMASS : 0] -= dm;
      if (PW_TINERT >= 0) for (int k = 0; k < 3; k++) s.gpw[(PW_TINERT >= 0 ? PW_TINERT : 0) + k] -= dI[k];
    }
"""
CALL_TAIL = ("                   s.bW[b], s.bAL[b], s.bA[b], s.bAL2[b], s.bA2[b], s.bWl[b], s.bVl[b], s.bWy[b], s.bVy[b],"
             " s.tb[b]);\n")
TORSO_FORCE = ("  float m = c_mass[b], gc = c_gcomp[b];",
               "  float m = ipos[3], gc = c_gcomp[b];  // (world_params)", 1)
TORSO_ENGINE = (
    ("  float com[3], fric;\n", "  float com[7], fric;  // (world_params: the COM offset, the torso's mass and moments)\n", 3),
    BODY_IPOS,
    TORSO_FORCE,
    ("  for (int k = 0; k < 3; k++) l[k] *= c_inert[3 * b + k];\n", "  for (int k = 0; k < 3; k++) l[k] *= ipos[4 + k];\n", 2),
    ("  const float* I = c_inert + 3 * b;\n", "  const float* I = ipos + 4;  // (world_params)\n", 1),
    ("  float m = c_mass[b], cc = dot3(c, c);\n", "  float m = ipos[3], cc = dot3(c, c);\n", 1),
    ("  const float* d = c_inert + 3 * b;\n  const float m = c_mass[b];\n",
     "  const float* d = ipos + 4;  // (world_params)\n  const float m = ipos[3];\n", 1),
    ("__device__ void body_local_vjp(", TORSO_VJP + "__device__ void body_local_vjp(", 1),
    (CALL_TAIL, CALL_TAIL + TORSO_GRAD, 1),
)
TORSO_KIN = (
    ("  float qpos[NQ], qvel[NV], com[3];\n", "  float qpos[NQ], qvel[NV], com[7];  // (world_params)\n", 2),
)


def enable_direct_solref(src, tag="(world_params: foot_solref)"):
    """Enable FEAT_DIRECT_SOLREF in kbimp (idempotent)."""
    if "#define FEAT_DIRECT_SOLREF 1" in src:
        return src
    return f"#define FEAT_DIRECT_SOLREF 1  // {tag}\n" + src


_COMPOSE_PLAIN = "__device__ void adj_compose(Adj& s, int lane) {\n"
_COMPOSE_MOTOR = "__device__ void adj_compose(Adj& s, int lane, const float* rec) {\n"


def plain_compose(src, edit):
    """Run edit(src) with motor_hooks' adj_compose signature normalized to the plain one, then restored."""
    if _COMPOSE_MOTOR not in src:
        return edit(src)
    if src.count(_COMPOSE_MOTOR) != 1 or _COMPOSE_PLAIN in src:
        raise RuntimeError("world_params: adj_compose's signature found more than once")
    out = edit(src.replace(_COMPOSE_MOTOR, _COMPOSE_PLAIN))
    if out.count(_COMPOSE_PLAIN) != 1:
        raise RuntimeError(f"world_params: adj_compose's signature found {out.count(_COMPOSE_PLAIN)} times after the edits")
    return out.replace(_COMPOSE_PLAIN, _COMPOSE_MOTOR)


def _cone_hooks(m, src, hooks):
    """hooks, less (with the elliptic cone) those whose anchor the elliptic contact adjoint replaced (the foot pairs'
    impedance), and swapping pyramidal contact_param_vjp for elliptic contact_param_vjp_ell (exact foot friction VJP)."""
    import mujoco
    if int(m.opt.cone) != int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        return hooks
    out = []
    for h in hooks:
        if src.count(h[0]) == 0:
            continue
        if h is PARTIALS_CALL:
            out.append(PARTIALS_ELL_CALL)
        else:
            out.append(h)
    return tuple(out)


def _coop_safe(src, fn):
    if _CC_HEAD[0] not in src:
        return fn(src)
    for a, b, _, _ in (_CC_HEAD, _CC_CALL):
        if src.count(a) != 1 or src.count(b) != 0:
            raise RuntimeError(f"world_params (forest): ccd_coop's {a!r} found {src.count(a)} times")
        src = src.replace(a, b)
    src = fn(src)
    for _, _, c, d in (_CC_HEAD, _CC_CALL):
        if src.count(c) != 1:
            raise RuntimeError(f"world_params (forest): {c!r} found {src.count(c)} times after the edits")
        src = src.replace(c, d)
    return src


MUS_FOOT = "(PFOOT({p}) ? s.musw : PMUS({p}))"
TORS_LOAD = "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n"
TORS_LOAD_NEW = (TORS_LOAD + "  if (lane == 0) s.musw = fmaxf(com[(size_t)w * COM_STRIDE + PW_OFF + (PW_TORS >= 0 ? PW_TORS : 0)],"
                 " 1e-5f);  // (foot_torsional)\n")
assert LOAD[1].count(TORS_LOAD) == 1
TORS_SPLIT = (
    (SPLIT[0][1], SPLIT[0][1] + "  if (lane == 0) g.musw = s.musw;  // (world_params: foot_torsional)\n", 1),
    ("s.qsm = g.qsm; s.dampw = g.dampw;", "s.qsm = g.qsm; s.dampw = g.dampw; s.musw = g.musw;", 1),
)
TORS_SUM = (_PP_SUM_NEW, _PP_SUM_NEW.replace("for (int q = 0; q < 7; q++)", "for (int q = 0; q < 8; q++)")
            .replace("        else if (q == 6) s.gpw[NPARAM] += v;\n",
                     "        else if (q == 6) s.gpw[NPARAM] += v;\n"
                     "        else if (q == 7) s.gpw[PW_TORS >= 0 ? PW_TORS : 0] += v;  // (foot_torsional)\n"), 1)
assert TORS_SUM[1] != _PP_SUM_NEW and "q < 8" in TORS_SUM[1]
KIN_LOAD = ("  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];  // (fixtures: not in the kinematics "
            "outputs)\n")


def check(m, params, foot_pairs, com_body):
    """ValueError where params do not apply to model m (foot_pairs: the build's, com_body: init's)."""
    import mujoco
    if not params:
        return
    bad = [f for f in params.fields if f not in FOREST_FIELDS]
    if bad:
        raise ValueError(f"PhysicsParams {bad}: not on the forest engine (it has {FOREST_FIELDS})")
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        foot = [f for f in params.fields if f in ("foot_solref", "foot_solimp", "foot_torsional")]
        if foot:
            raise ValueError(f"per-world physics parameters {foot} with the elliptic friction cone: not supported yet")
    if "foot_torsional" in params.fields:
        if not list(foot_pairs):
            raise ValueError("PhysicsParams foot_torsional on the forest engine: init(foot_pairs=) must name the "
                             "condim-4 contact pairs it applies to")
        if not any(int(m.pair_dim[p]) == 4 for p in foot_pairs):
            raise ValueError("PhysicsParams foot_torsional: the foot pairs have no condim-4 pair")
    if "object_size" in params.fields:
        from nablaengine.contact.shapes import object_size
        object_size.check(m, params, com_body)
    from nablaengine.components.bodies import world_forces, inertials as body_params
    from nablaengine.components.actuators import gains as actuator_gains
    from nablaengine.components.joints import dry_friction as floss
    world_forces.check(m, params)
    floss.check(m, params)
    actuator_gains.check(m, params)
    body_params.check(m, params, foot_pairs, com_body)
    if ("foot_solref" in params.fields or "foot_solimp" in params.fields) and not list(foot_pairs):
        raise ValueError("PhysicsParams foot_solref / foot_solimp on the forest engine: init(foot_pairs=) must name the "
                         "contact pairs they apply to")
    if "torso_mass" in params.fields or "torso_inertia" in params.fields:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if com_body else -1
        if b < 1:
            raise ValueError("PhysicsParams torso_mass / torso_inertia on the forest engine: init(com_body=) must name "
                             f"the (moving) body they apply to (got {com_body!r})")


def damped(m, params):
    """Whether an Euler build with params solves the damped update although the model has no damping:
    dof_damping with eulerdamp enabled."""
    from nablaengine.model import topology
    import mujoco
    return (bool(params) and "dof_damping" in params.fields
            and int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)
            and not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
            and topology.integrator(m) == "explicit")


def _kin(src):
    if src.count(KIN_LOAD) != 1:
        raise RuntimeError("world_params (forest): the kinematics' com load not found")
    return src.replace(KIN_LOAD, TORSO_LOAD[1].replace(TORSO_LOAD[0], KIN_LOAD))


def apply(src, m, params, part, pw_off):
    """apply_params(src, m, params, part, pw_off), also on a build with motor limits (plain_compose)."""
    if not params:
        return src
    return plain_compose(src, lambda s: apply_params(s, m, params, part, pw_off))


def apply_params(src, m, params, part, pw_off):
    """src with the edits of a build with parameters params (unchanged without); part: 'engine', 'host', or
    'kinematics'. pw_off: the parameters' offset in a com row."""
    if not params:
        return src
    from nablaengine.model import topology
    from nablaengine.components.bodies import inertials as body_params
    for a, b in STRIDE:
        src = src.replace(a, b)
    inertial = body_params.inertial_active(params)
    torso = "torso_mass" in params.fields or "torso_inertia" in params.fields or inertial
    if part == "kinematics":
        if not torso:
            return src
        src = src.replace("float ip[3]", "float ip[7]")
        src = _patch.apply(src, TORSO_KIN)
        for alts in (("    Mb = c_mass[b];\n", "    const float Mb = c_mass[b];\n"), ("    const float m = c_mass[b];\n",)):
            hit = [a for a in alts if src.count(a) == 1]
            if len(hit) != 1:
                raise RuntimeError(f"world_params (forest): kinematics mass read {alts[0].strip()!r} not found once")
            src = src.replace(hit[0], hit[0].replace("c_mass[b]", "ip[3]"))
        if "c_mass[" in src:
            raise RuntimeError("world_params (forest): the kinematics read c_mass outside the torso edits")
        from nablaengine.components.bodies import kinematics as fkin
        if "(model_hooks.KIN_NB64" in src:
            if min(float(x) for x in m.body_subtreemass[1:]) < 1e-15:
                raise RuntimeError("world_params (forest): a subtree lighter than mjMINVAL with more than 32 bodies "
                                   "(nb64 kinematics has no light-subtree fallback)")
        else:
            src = fkin.mass_guard(src)
        return body_params.inertial(_kin(src), part) if inertial else _kin(src)
    tors = "foot_torsional" in params.fields
    n = 1 if part == "engine" else 3
    if src.count(LOAD[0]) != n:
        raise RuntimeError(f"world_params (forest): com loads found {src.count(LOAD[0])} times, expected {n}")
    src = src.replace(*(LOAD_ADJ if part == "engine" else LOAD))
    if tors:
        src = _patch.apply(src, ((TORS_LOAD, TORS_LOAD_NEW, n),))
    from nablaengine.components.joints import dry_friction as floss
    from nablaengine.components.actuators import gains as actuator_gains
    if part == "host":
        src = _patch.apply(src, SPLIT + (TORS_SPLIT if tors else ()))
        src = src.replace(*TORSO_LOAD) if torso else src
        src = body_params.inertial(src, part) if inertial else src
        from nablaengine.components.bodies import free_gyro
        if torso and free_gyro.applies(m):
            if "s.qsm = g.qsm;" not in src:
                raise RuntimeError("world_params (forest): the split forward's SimN setup (s.qsm = g.qsm) not found")
            src = src.replace("s.qsm = g.qsm;", "s.qsm = g.qsm; s.com = g.fgcom;")
            cp = "  for (int i = lane; i < NV; i += 32) { g.qsm[i] = s.qsm[i]; g.qacc0[i] = s.qacc0[i]"
            if src.count(cp) != 1:
                raise RuntimeError("world_params (forest): k_pre's Hand copy line not found once (free_gyro)")
            w = "CIPW" if inertial else "7"
            src = src.replace(cp, f"  for (int i = lane; i < {w}; i += 32) g.fgcom[i] = s.com[i];  // (free_gyro)\n" + cp)
        src = floss.apply(src, m, params, part)
        src = actuator_gains.apply(src, m, params, part, None)
        return body_params.iw_host(src) if body_params.iw_active(params) else src
    integ = "euler" if damped(m, params) else topology.integrator(m)
    explicit = integ == "explicit"
    lay = params.layout(m.nv)
    import mujoco
    ell = int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    pdev = PARTIALS_ELL_DEVICE if ell else ("#if HAS_CONDIM4\n" + PARTIALS4_DEVICE + "#else\n" + PARTIALS_DEVICE + "#endif\n")
    src = _patch.slot(src, "world_params_partials", pdev)
    src = _patch.feature(src, "WORLD_PARAMS")
    if tors:
        src = _patch.feature(src, "TORS_PW")
    src = (header(m, params, pw_off)
           + f"#define PW_DAMP_Q {0 if explicit else 1}  // the damping in Q (world_params)\n"
           + (f"#define PW_OSIZE {lay['object_size'][0]}  // the object's size (forest_engine.object_size)\n"
              f"#define OSZ_W {lay['object_size'][1]}  // its words (forest_engine.object_size)\n"
              if "object_size" in lay else "")
           + _coop_safe(src, lambda t: _patch.apply(t, _cone_hooks(m, t, (ADJ_GCTRL, FOOT_ADJ) + PARTIALS))))
    if tors:
        src = _patch.apply(src, (TORS_SUM,))
        for a in ("s.con_pair[a]", "s.con_pair[c]"):
            if f"PMUS({a})" not in src:
                raise RuntimeError(f"world_params (forest): PMUS({a}) not found (foot_torsional)")
            src = src.replace(f"PMUS({a})", MUS_FOOT.format(p=a))
        old = "dim == 4 ? PMUS(pair) : 0.f"
        if src.count(old) != 2:
            raise RuntimeError(f"world_params (forest): {old!r} found {src.count(old)} times, expected 2")
        src = src.replace(old, "dim == 4 ? " + MUS_FOOT.format(p="pair") + " : 0.f")
    if "foot_solref" in params.fields:
        src = enable_direct_solref(src)
    if "dof_damping" in params.fields:
        nd, want = src.count("c_damp[i]"), {"explicit": 2, "euler": 4, "implicitfast": 4}[integ]
        if nd != want:
            raise RuntimeError(f"world_params (forest): c_damp[i] found {nd} times, expected {want}")
        src = src.replace("c_damp[i]", "s.dampw[i]")
    if "dof_armature" in params.fields:
        src = _patch.apply(src, ARMATURE)
    src = floss.apply(src, m, params, part)
    src = actuator_gains.apply(src, m, params, part, integ)
    if torso:
        src = src.replace("float ip[3]", "float ip[7]")
        src = _patch.apply(src, TORSO_ENGINE)
        src = src.replace(*TORSO_LOAD)
        if inertial:
            src = body_params.inertial(src, part)
    return src
