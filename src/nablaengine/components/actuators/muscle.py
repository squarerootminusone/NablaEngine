# The muscle curves and the activation dynamics here (mu_fl, mu_gain, mu_bias, mu_dyn, the activation update) follow
# MuJoCo Warp's util_misc.muscle_gain / muscle_bias / muscle_dynamics and support.next_act (mujoco_warp 3.17, Copyright
# 2025 The Newton Developers, Apache License 2.0), which mirror MuJoCo's mju_muscleGain / mju_muscleBias /
# mju_muscleDynamics and mj_nextActivation; the derivatives are this engine's.
"""General actuators in the forest engine: MuJoCo's muscles (dyn / gain / bias MUSCLE) and actuators with activation
dynamics (integrator, filter, filterexact), on joint (hinge / slide) and tendon (fixed and spatial) transmissions, with
the activation as a per-world state of the step (forward and adjoint)."""
import mujoco
import numpy as np
from nablaengine.codegen.text import patch as _patch
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

Dyn, Gain, Bias, Trn = mujoco.mjtDyn, mujoco.mjtGain, mujoco.mjtBias, mujoco.mjtTrn
DYN_CODE = {int(Dyn.mjDYN_NONE): 0, int(Dyn.mjDYN_INTEGRATOR): 1, int(Dyn.mjDYN_FILTER): 2,
            int(Dyn.mjDYN_FILTEREXACT): 3, int(Dyn.mjDYN_MUSCLE): 4}
GAIN_CODE = {int(Gain.mjGAIN_FIXED): 0, int(Gain.mjGAIN_AFFINE): 1, int(Gain.mjGAIN_MUSCLE): 2}
BIAS_CODE = {int(Bias.mjBIAS_NONE): 0, int(Bias.mjBIAS_AFFINE): 1, int(Bias.mjBIAS_MUSCLE): 2}
MINVAL = 1e-15
NDER = 5


def is_muscle(m, a):
    return (int(m.actuator_dyntype[a]) == int(Dyn.mjDYN_MUSCLE) or int(m.actuator_gaintype[a]) == int(Gain.mjGAIN_MUSCLE)
            or int(m.actuator_biastype[a]) == int(Bias.mjBIAS_MUSCLE))


def is_general(m, a):
    """Actuator a takes this module's path: activation dynamics or a muscle gain / bias."""
    return int(m.actuator_dyntype[a]) != int(Dyn.mjDYN_NONE) or is_muscle(m, a)


def general(m):
    """The general actuators, in actuator order."""
    return [a for a in range(int(m.nu)) if is_general(m, a)]


def applies(m):
    return any(is_general(m, a) for a in range(int(m.nu)))


def joint_general(m):
    """The general actuators on joints (each gets a virtual tendon), in actuator order."""
    return [a for a in general(m) if int(m.actuator_trntype[a]) == int(Trn.mjTRN_JOINT)]


def virtual_dof(m, t):
    """The dof of virtual tendon t (t >= ntendon)."""
    a = joint_general(m)[t - int(m.ntendon)]
    return int(m.jnt_dofadr[int(m.actuator_trnid[a, 0])])


def virtual_tendon(m, a):
    return int(m.ntendon) + joint_general(m).index(a)


def _vel_derivative_constant(m, a):
    gt = int(m.actuator_gaintype[a])
    return gt == int(Gain.mjGAIN_FIXED) or (gt == int(Gain.mjGAIN_AFFINE) and m.actuator_gainprm[a, 2] == 0.0)


def check(m):
    """[(actuator name, reason)] of the general actuators the forest engine does not support (empty: all)."""
    from nablaengine.model import topology as model_hooks
    bad = []
    implicit = int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    for a in general(m):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or str(a)
        trn, j = int(m.actuator_trntype[a]), int(m.actuator_trnid[a, 0])
        if trn == int(Trn.mjTRN_JOINT):
            if int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                bad.append((nm, "general actuator: a joint transmission on a joint other than hinge / slide"))
        elif trn != int(Trn.mjTRN_TENDON):
            bad.append((nm, f"general actuator: transmission {Trn(trn).name} (joint or tendon only)"))
        if int(m.actuator_dyntype[a]) not in DYN_CODE:
            bad.append((nm, f"dyntype {Dyn(int(m.actuator_dyntype[a])).name} (none, integrator, filter, filterexact, "
                            "muscle)"))
        elif int(m.actuator_dyntype[a]) != int(Dyn.mjDYN_NONE) and int(m.actuator_actnum[a]) != 1:
            bad.append((nm, f"actnum {int(m.actuator_actnum[a])} (one activation per actuator)"))
        if int(m.actuator_gaintype[a]) not in GAIN_CODE:
            bad.append((nm, f"gaintype {Gain(int(m.actuator_gaintype[a])).name} (fixed, affine, muscle)"))
        if int(m.actuator_biastype[a]) not in BIAS_CODE:
            bad.append((nm, f"biastype {Bias(int(m.actuator_biastype[a])).name} (none, affine, muscle)"))
        if np.any(m.actuator_gear[a, 1:]):
            bad.append((nm, "gear beyond its first component"))
        if implicit and not _vel_derivative_constant(m, a):
            bad.append((nm, "implicitfast with a velocity-dependent gain (the muscle's FV, affine gainprm[2]): its "
                            "velocity derivative in the implicit matrix is not supported (Euler is)"))
        if m.actuator_forcelimited[a] and not m.actuator_forcerange[a, 0] <= m.actuator_forcerange[a, 1]:
            bad.append((nm, "forcerange lower > upper"))
        if trn == int(Trn.mjTRN_TENDON) and 0 <= j < m.ntendon:
            from nablaengine.components.tendons import fixed as tendon
            if m.tendon_actfrclimited[j]:
                bad.append((nm, "tendon actfrcrange"))
            if any(m.jnt_actfrclimited[int(m.dof_jntid[d])] for d, _ in tendon.support_list(m, j)):
                bad.append((nm, "a tendon through a joint with actuatorfrcrange"))
        elif trn == int(Trn.mjTRN_JOINT) and 0 <= j < m.njnt and m.jnt_actfrclimited[j]:
            bad.append((nm, "a joint with actuatorfrcrange (MuJoCo clamps the summed actuator force)"))
    if model_hooks.integrator(m) not in ("implicitfast", "euler", "explicit"):
        bad.append(("integrator", "general actuators need Euler or implicitfast"))
    return bad


def act_words(m):
    """The per-world activation state's words (MuJoCo's na) of a build with general actuators."""
    return int(m.na) if applies(m) else 0


def _f32(x):
    return f"{float(np.float32(x))!r}f"


def _ctrl_range(m, a):
    if m.actuator_ctrllimited[a] and not int(m.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL):
        return tuple(m.actuator_ctrlrange[a])
    return (-1e30, 1e30)


def _prm(m, a, which):
    p = np.array((m.actuator_gainprm if which == "gain" else m.actuator_biasprm)[a, :9], np.float32)
    typ = int(m.actuator_gaintype[a] if which == "gain" else m.actuator_biastype[a])
    mus = typ == int(Gain.mjGAIN_MUSCLE) if which == "gain" else typ == int(Bias.mjBIAS_MUSCLE)
    if mus and p[2] < 0:
        p[2] = np.float32(p[3]) / np.float32(max(np.float32(MINVAL), np.float32(m.actuator_acc0[a])))
    return p


def plain_constants(m, a):
    """(kp, kq, kv, frc, ctrlrange) a general actuator gets in forest_engine.tendon's tables: only kv is read (the
    implicit matrix's constant velocity derivative -gear^2 biasprm[2], implicitfast; 0 otherwise)."""
    g = float(m.actuator_gear[a, 0])
    kv = -g * g * float(m.actuator_biasprm[a, 2]) if int(m.actuator_biastype[a]) == int(Bias.mjBIAS_AFFINE) else 0.0
    return 0.0, 0.0, kv, 1e30, (-1e30, 1e30)


def tables(m, acts):
    """The general actuators' tables over the tendon actuators acts [(actuator, tendon)] (forest_engine.tendon order)."""
    n1 = lambda n: max(n, 1)
    I = lambda xs: ", ".join(str(int(x)) for x in xs) or "0"
    F = lambda xs: ", ".join(_f32(x) for x in xs) or "0.f"
    tab = lambda typ, nm, n, vals, note="": (f"__device__ const {typ} {nm}[{n}] = {{{vals}}};"
                                            + (f"  // {note}" if note else "") + "\n")
    A = [a for a, _ in acts]
    gen = [is_general(m, a) for a in A]
    dyn = [DYN_CODE.get(int(m.actuator_dyntype[a]), 0) if g else 0 for a, g in zip(A, gen)]
    gt = [GAIN_CODE.get(int(m.actuator_gaintype[a]), 0) if g else 0 for a, g in zip(A, gen)]
    bt = [BIAS_CODE.get(int(m.actuator_biastype[a]), 0) if g else 0 for a, g in zip(A, gen)]
    adr = [int(m.actuator_actadr[a]) if g and d else -1 for a, g, d in zip(A, gen, dyn)]
    fl = [(1 if m.actuator_actearly[a] else 0) | (2 if m.actuator_actlimited[a] else 0) if g else 0
          for a, g in zip(A, gen)]
    ar = [x for a in A for x in (m.actuator_actrange[a] if m.actuator_actlimited[a] else (-1e30, 1e30))]
    fr = [x for a in A for x in (m.actuator_forcerange[a] if m.actuator_forcelimited[a] else (-1e30, 1e30))]
    cr = [x for a in A for x in _ctrl_range(m, a)]
    dp = [x for a in A for x in m.actuator_dynprm[a, :3]]
    gp = [x for a in A for x in _prm(m, a, "gain")]
    bp = [x for a in A for x in _prm(m, a, "bias")]
    lr = [x for a in A for x in m.actuator_lengthrange[a]]
    n = n1(len(A))
    return (f"#define NMACT {int(m.na)}  // the activation state's words (forest_engine.muscle; MuJoCo's act)\n"
            f"#define NMGEN {sum(gen)}  // general actuators among the NTACT\n"
            + tab("int", "c_tgen", n, I(gen), "tendon actuator: general (forest_engine.muscle)")
            + tab("int", "c_tdyn", n, I(dyn), "its dynamics: 0 none, 1 integrator, 2 filter, 3 filterexact, 4 muscle")
            + tab("int", "c_tgt", n, I(gt), "gain: 0 fixed, 1 affine, 2 muscle")
            + tab("int", "c_tbt", n, I(bt), "bias: 0 none, 1 affine, 2 muscle")
            + tab("int", "c_tmadr", n, I(adr), "its activation (-1: none)")
            + tab("int", "c_tmfl", n, I(fl), "bit 0 actearly, bit 1 actlimited")
            + tab("float", "c_tgear", n, F(m.actuator_gear[a, 0] for a in A), "gear")
            + tab("float", "c_tmar", 2 * n, F(ar), "actrange")
            + tab("float", "c_tmfr", 2 * n, F(fr), "forcerange")
            + tab("float", "c_tmcr", 2 * n, F(cr), "ctrlrange")
            + tab("float", "c_tmdp", 3 * n, F(dp), "dynprm[0..2]")
            + tab("float", "c_tmgp", 9 * n, F(gp), "gainprm[0..8] (muscle F0 resolved)")
            + tab("float", "c_tmbp", 9 * n, F(bp), "biasprm[0..8] (muscle F0 resolved)")
            + tab("float", "c_tmlr", 2 * n, F(lr), "lengthrange"))


DEVICE = _cu.load("muscle.cuh")

DEV_AT = "// the tendon actuators' force on dof i (J f)\n__device__ __forceinline__ float sp_tact_qfrc(int i) {\n"
FWD_OLD = "  sp_actuators(s.qvel, ctrl, dk_tsp, rec, lane);\n"
FWD_NEW = "  mu_actuators(s.qvel, ctrl, dk_tsp, rec, lane);  // (forest_engine.muscle)\n"
TSW_OLD = "#define TS_WORDS (NTEN + NTEN * KTEN + 2 * NTACT)"
TSW_NEW = "#define TS_WORDS (NTEN + NTEN * KTEN + 2 * NTACT + NMACT)"
ADJ_MEMBER_AT = "  float tw[NTEN * KTEN];  // the spatial tendons' weights W of d/dq [J . W] (adj_spatial)\n"
ADJ_MEMBER = "  const float* mrec;  // the substep's record (forest_engine.muscle: the general actuators' slopes)\n"
ADJ_REPLAY_AT = "    s.tfl[k] = __float_as_int(__ldcs(rec + OFF_TACT + NTACT + k));\n  }\n"
ADJ_REPLAY = "  if (lane == 0) s.mrec = rec;  // (forest_engine.muscle)\n"
ADJ_W_OLD = ("      for (int q = lane; q < nd; q += 32) w[q] += -f * s.lam[d[q]] + c_takv[k] * (DK_ADJ_CLAMP_KV ? lt : cl) * "
             "s.v[d[q]];\n")
ADJ_W_NEW = ("      const float kvw = c_tgen[k] ? -c_tgear[k] * c_tgear[k] * __ldcs(s.mrec + OFF_MDER + 5 * k + 2) * lt\n"
             "                                  : c_takv[k] * (DK_ADJ_CLAMP_KV ? lt : cl);  // (forest_engine.muscle)\n"
             "      for (int q = lane; q < nd; q += 32) w[q] += -f * s.lam[d[q]] + kvw * s.v[d[q]];\n")
ADJ_P_OLD = ("      s.Pq[i] += c_takq[k] * c * lt;\n"
             "      s.Pv[i] += c_takv[k] * c * (DK_ADJ_CLAMP_KV ? lt : cl);\n")
ADJ_P_NEW = ("      if (c_tgen[k]) {  // a general actuator (forest_engine.muscle): kq, kv -> -gear^2 dF/dlength, dF/dvelocity\n"
             "        const float g2 = c_tgear[k] * c_tgear[k];\n"
             "        s.Pq[i] -= g2 * __ldcs(s.mrec + OFF_MDER + 5 * k + 1) * c * lt;\n"
             "        s.Pv[i] -= g2 * __ldcs(s.mrec + OFF_MDER + 5 * k + 2) * c * lt;\n"
             "        continue;\n"
             "      }\n" + ADJ_P_OLD)
ADJ_U_OLD = "      if (s.tfl[k] & 3) continue;\n"
ADJ_U_NEW = "      if (c_tgen[k] || (s.tfl[k] & 3)) continue;  // (general actuators: below)\n"
ADJ_ACT_AT = "  __syncwarp();\n  for (int i = lane; i < NV; i += 32) s.vbar[i] -= s.Pv[i];\n"
ADJ_ACT = """  __syncwarp();
  for (int k = lane; k < NTACT; k += 32) {  // general actuators (forest_engine.muscle): s bar = dF/ds gear (J . lam)
    if (!c_tgen[k]) continue;               // onto ctrl and the activation's cotangent (TS_ACT)
    const float* r = s.mrec + OFF_MDER + 5 * k;
    const float lt = (s.tfl[k] & 1) ? 0.f : c_tgear[k] * ten_jv(s.lam, c_tat[k]);
    const float sb = __ldcs(r) * lt, Na = __ldcs(r + 3), Nu = __ldcs(r + 4);
    const int ad = c_tmadr[k];
    if (ad < 0) { s.ubar[c_taa[k]] += sb * Nu; continue; }
    float* ab = s.ts_store + TS_ACT + ad;
    const float nb = (c_tmfl[k] & 1) ? *ab + sb : *ab;
    *ab = (c_tmfl[k] & 1) ? nb * Na : nb * Na + sb;
    s.ubar[c_taa[k]] += nb * Nu;
  }
"""


def apply(src, m):
    """src (the spatial build's unit text, after forest_engine.tendon / spatial) with the general actuators."""
    bad = check(m)
    if bad:
        raise ValueError(f"general actuators the forest engine does not support: {bad[:4]}")
    src = _patch.sub(src, TSW_OLD, TSW_NEW)
    src = _patch.sub(src, DEV_AT, DEVICE + DEV_AT)
    src = _patch.sub(src, FWD_OLD, FWD_NEW)
    if "__device__ __noinline__ void adj_spatial(Adj& s, int lane)" in src:
        src = _patch.sub(src, ADJ_MEMBER_AT, ADJ_MEMBER_AT + ADJ_MEMBER)
        src = _patch.sub(src, ADJ_REPLAY_AT, ADJ_REPLAY_AT + ADJ_REPLAY)
        src = _patch.sub(src, ADJ_W_OLD, ADJ_W_NEW)
        src = _patch.sub(src, ADJ_P_OLD, ADJ_P_NEW)
        src = _patch.sub(src, ADJ_U_OLD, ADJ_U_NEW)
        i = src.index("  for (int i = lane; i < NV; i += 32) {  // the tendons (forest_engine.tendon)\n")
        j = src.index(ADJ_ACT_AT, i)
        src = src[:j] + ADJ_ACT + src[j:]
        src = _act_io(src)
    return src


ADJ_PARAMS = ", const float* bam, const float* gbam_out, float* gbam_in"
ADJ_IO = (
    ("                          const float* ctrl ADJ_SOFT_PARAM) {\n",
     "                          const float* ctrl ADJ_SOFT_PARAM" + ADJ_PARAMS + ") {\n"),
    ("  for (int i = lane; i < NU; i += 32) s.ubar[i] = 0.f;\n  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];\n",
     "  for (int i = lane; i < NU; i += 32) s.ubar[i] = 0.f;\n"
     "  for (int i = lane; i < NMACT; i += 32)  // the activation's cotangent: g_act' (forest_engine.muscle)\n"
     "    s.ts_store[TS_ACT + i] = gbam_out ? gbam_out[(size_t)w * NMACT + i] : 0.f;\n"
     "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];\n"),
    ("  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];\n",
     "  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];\n"
     "  for (int i = lane; i < NMACT; i += 32) gbam_in[(size_t)w * NMACT + i] = s.ts_store[TS_ACT + i];  // g_act\n"),
)


def _act_io(src):
    for a, b in ADJ_IO:
        src = _patch.sub(src, a, b)
    return src


_SUBSTEP_INIT = (
    "  if (lane == 0) {\n    s.fric = fric[w]; s.unsupported = 0;\n#if FEAT_CAPACITY_DIAG\n"
    "    s.cap_con = s.cap_rows = 0;\n#endif\n  }\n"
)
_STORE_BASE = "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NV + i] = s.qacc[i]; }\n"
_HOST_ITEMS = (
    ("                          float* owarm, int* info, float* ocon, float* tape) {\n",
     "                          float* owarm, int* info, float* ocon, float* tape, const float* bam, float* obam) {\n", 1),
    (_SUBSTEP_INIT,
     _SUBSTEP_INIT + "  { float* T_ = ts_base(s);  // the activation state in (forest_engine.muscle)\n"
     "    for (int i = lane; i < NMACT; i += 32) T_[TS_ACT + i] = bam[(size_t)w * NMACT + i]; }\n", 1),
    (_STORE_BASE,
     _STORE_BASE + "  { const float* T_ = ts_base(s);  // the activation state out (forest_engine.muscle)\n"
     "    for (int i = lane; i < NMACT; i += 32) obam[(size_t)w * NMACT + i] = T_[TS_ACT + i]; }\n", 1),
    ("  __syncwarp();\n#if CV_DEFER\n",
     "  __syncwarp();\n"
     "  if (k == 0) {  // the activation state in, into Hand's tendon storage (forest_engine.muscle)\n"
     "    float* T_ = ts_base(g);\n"
     "    for (int i = lane; i < NMACT; i += 32) T_[TS_ACT + i] = bam[(size_t)w * NMACT + i];\n"
     "    __syncwarp();\n  }\n#if CV_DEFER\n", 1),
    ("                                          const float* ctrl, const float* fric, const float* com, int k, int nsub,\n"
     "                                          float* ocon, float* tape) {\n",
     "                                          const float* ctrl, const float* fric, const float* com, int k, int nsub,\n"
     "                                          float* ocon, float* tape, const float* bam) {\n", 1),
    ("  pre_world(*reinterpret_cast<SimP*>(dk_smem), work[w], w, lane, qpos, qvel, ctrl, fric, com, k, nsub, ocon, tape);\n",
     "  pre_world(*reinterpret_cast<SimP*>(dk_smem), work[w], w, lane, qpos, qvel, ctrl, fric, com, k, nsub, ocon, tape, bam);\n", 1),
    ("                                       const float* fric, const float* com, int k, int nsub, Hand* work, float* ocon,\n"
     "                                       float* tape) {\n",
     "                                       const float* fric, const float* com, int k, int nsub, Hand* work, float* ocon,\n"
     "                                       float* tape, const float* bam) {\n", 1),
    ("  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NV + i] = s.qacc[i];\n  if (k == nsub - 1 && lane == 0) {\n",
     "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NV + i] = s.qacc[i];\n"
     "  if (k == nsub - 1) {  // the activation state out (forest_engine.muscle)\n"
     "    const float* T_ = ts_base(g);\n"
     "    for (int i = lane; i < NMACT; i += 32) obam[(size_t)w * NMACT + i] = T_[TS_ACT + i];\n"
     "  }\n  if (k == nsub - 1 && lane == 0) {\n", 1),
    ("float* oqpos, float* oqvel, float* owarm, int* info, float* tape,\n"
     "                                              float* ocon, float (*fo)[3]) {\n",
     "float* oqpos, float* oqvel, float* owarm, int* info, float* tape,\n"
     "                                              float* ocon, float (*fo)[3], float* obam) {\n", 1),
    ("                                           float* oqpos, float* oqvel, float* owarm, int* info, float* tape,\n"
     "                                           float* ocon) {\n",
     "                                           float* oqpos, float* oqvel, float* owarm, int* info, float* tape,\n"
     "                                           float* ocon, float* obam) {\n", 1),
    ("                  owarm, info, tape, ocon, g.con_force);\n",
     "                  owarm, info, tape, ocon, g.con_force, obam);\n", 1),
    ("tape, ocon,\n                  g.con_force);\n", "tape, ocon,\n                  g.con_force, obam);\n", 1),
    ("                                         float* owarm, int* info, float* tape, float* ocon) {\n",
     "                                         float* owarm, int* info, float* tape, float* ocon, float* obam) {\n", 1),
    ("  post_world(dk_smem, work[w], w, lane, qpos, qvel, warm, iterations, k, nsub, oqpos, oqvel, owarm, info, tape, ocon);\n",
     "  post_world(dk_smem, work[w], w, lane, qpos, qvel, warm, iterations, k, nsub, oqpos, oqvel, owarm, info, tape, ocon,\n"
     "             obam);\n", 1),
    ("                                           int* info, float* ocon, float* tape, void* work,\n",
     "                                           int* info, float* ocon, float* tape, const float* bam, float* obam, void* work,\n", 1),
    ("      k_pre<<<nw, PRE_THREADS, smem_pre, st>>>(nw, k ? oqpos : qpos, k ? oqvel : qvel, ctrl, fric, com, k, nsub, hand, ocon,\n"
     "                                      tape);\n",
     "      k_pre<<<nw, PRE_THREADS, smem_pre, st>>>(nw, k ? oqpos : qpos, k ? oqvel : qvel, ctrl, fric, com, k, nsub, hand, ocon,\n"
     "                                      tape, bam);\n", 1),
    ("                                        hand, oqpos, oqvel, owarm, info, tape, ocon);\n",
     "                                        hand, oqpos, oqvel, owarm, info, tape, ocon, obam);\n", 1),
)

_FWD_SHIM = (
    ("float* ov, float* ow, int* info, float* ocon, float* tape, void* work) {\n",
     "float* ov, float* ow, int* info, float* ocon, float* tape, const float* bam, float* obam,\n"
     "                           void* work) {  // bam, obam: the BAM state rows in and out (bam_hooks)\n", 1),
    ("                               tape, work);\n#else\n", "                               tape, bam, obam, work);\n#else\n", 1),
    ("                                         tape);\n  return (int)cudaGetLastError();\n#endif\n",
     "                                         tape, bam, obam);\n  return (int)cudaGetLastError();\n#endif\n", 1),
)

_ADJ_UNIT = (
    ("                           int* info, const float* ctrl, float clamp_soft) {\n",
     "                           int* info, const float* ctrl, float clamp_soft, const float* bam,\n"
     "                           const float* gbam_out, float* gbam_in) {  // the BAM state rows (bam_hooks)\n", 1),
    ("nullptr, DK_ADJ_CLAMP_KV == 2 ? ctrl : nullptr ADJ_SOFT_ARG(clamp_soft));\n",
     "nullptr, DK_ADJ_CLAMP_KV == 2 ? ctrl : nullptr ADJ_SOFT_ARG(clamp_soft),\n"
     "                                             bam, gbam_out, gbam_in);\n", 1),
)

_FFI = (
    ("int, int, float*, float*, float*, int*, float*, float*, void*);",
     "int, int, float*, float*, float*, int*, float*, float*, const float*, float*, void*);", 2),
    ("                               RetF* kin = nullptr) {\n",
     "                               RetF* kin = nullptr, const BufF* act = nullptr, RetF* oact = nullptr) {\n", 1),
    ("  if (B > INT_MAX) return bad(\"B too large\");\n  if (B == 0) return ffi::Error::Success();\n"
     "  ffi::Error r = ensure_ready(st);\n  if (r.failure()) return r;\n  float* tp = tape ? (*tape)->typed_data() : nullptr;\n",
     "  if (!act || !oact)  // a BAM build (bam_hooks): the state rows are an input and an output of every forward\n"
     "    return bad(\"this build has actuators with activation: its state act (B, ACT_WORDS) is an input and an output \"\n"
     "               \"(jax_ffi.forward / step with act=)\");\n"
     "  if (!dims_are(*act, {B, ACT_WORDS}) || !dims_are(**oact, {B, ACT_WORDS}))\n"
     "    return bad(\"act and act' must be (B, ACT_WORDS) float32\");\n"
     "  if (B > INT_MAX) return bad(\"B too large\");\n  if (B == 0) return ffi::Error::Success();\n"
     "  ffi::Error r = ensure_ready(st);\n  if (r.failure()) return r;\n  float* tp = tape ? (*tape)->typed_data() : nullptr;\n", 1),
    ("                    wo->typed_data(), info->typed_data(), con->typed_data(), tp, work);\n",
     "                    wo->typed_data(), info->typed_data(), con->typed_data(), tp, act->typed_data(),\n"
     "                    (*oact)->typed_data(), work);\n", 1),
    ("#define F32ARG .Arg<ffi::Buffer<ffi::F32>>()\n",
     "#define F32ARG .Arg<ffi::Buffer<ffi::F32>>()\n"
     "// a BAM build (bam_hooks): dk_step / dk_step_fwd with the state rows act (B, ACT_WORDS) after com and act' last\n"
     "static ffi::Error step_act_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,\n"
     "                                BufF ctrl, BufF fric, BufF com, BufF act, int32_t iterations, int32_t substeps,\n"
     "                                RetF qo, RetF vo, RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF con,\n"
     "                                RetF oact) {\n"
     "  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,\n"
     "                      nullptr, nullptr, &act, &oact);\n"
     "}\n"
     "static ffi::Error step_fwd_act_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,\n"
     "                                    BufF ctrl, BufF fric, BufF com, BufF act, int32_t iterations, int32_t substeps,\n"
     "                                    RetF qo, RetF vo, RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF con,\n"
     "                                    RetF tape, RetF oact) {\n"
     "  return forward_impl(st, scratch, qpos, qvel, warm, ctrl, fric, com, iterations, substeps, qo, vo, wo, info, con,\n"
     "                      &tape, nullptr, &act, &oact);\n"
     "}\n"
     "#define FWD_ACT_BIND(B) B.Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()                    \\\n"
     "    .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()                          \\\n"
     "    .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()                          \\\n"
     "    .Arg<ffi::Buffer<ffi::F32>>().Attr<int32_t>(\"iterations\").Attr<int32_t>(\"substeps\")                          \\\n"
     "    .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::S32>>() \\\n"
     "    .Ret<ffi::Buffer<ffi::F32>>()\n"
     "XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepAct, step_act_impl, FWD_ACT_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::F32>>());\n"
     "XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepFwdAct, step_fwd_act_impl,\n"
     "                              FWD_ACT_BIND(ffi::Ffi::Bind()).Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>());\n", 1),
)

_FFI_ADJ = (
    ("int*, const float*, float);",
     "int*, const float*, float, const float*, const float*, float*);", 13),
    ("                           ffi::ScratchAllocator* scratch = nullptr) {\n",
     "                           ffi::ScratchAllocator* scratch = nullptr, const BufF* act = nullptr,\n"
     "                           const BufF* gact_out = nullptr, RetF* gact = nullptr) {\n", 1),
    ("  if (clamp_kv < 0 || clamp_kv > 2 || normal < 0 || normal > 3) return bad(\"clamp_kv in {0, 1, 2}, normal in 0..3\");\n",
     "  if (clamp_kv < 0 || clamp_kv > 2 || normal < 0 || normal > 3) return bad(\"clamp_kv in {0, 1, 2}, normal in 0..3\");\n"
     "  if (!act || !gact_out || !gact)  // a BAM build (bam_hooks): the state's input and output cotangent, its gradient\n"
     "    return bad(\"this build has actuators with activation: its backward takes the state act (B, ACT_WORDS) and the \"\n"
     "               \"cotangent of act' (jax_ffi.backward with act=, g_act=)\");\n"
     "  if (!dims_are(*act, {B, ACT_WORDS}) || !dims_are(*gact_out, {B, ACT_WORDS}) || !dims_are(**gact, {B, ACT_WORDS}))\n"
     "    return bad(\"act, g_act' and g_act must be (B, ACT_WORDS) float32\");\n"
     "  if (clamp_kv == 2) return bad(\"actuators with activation: clamp_kv 0 or 1 (no soft clamp)\");\n", 1),
    ("               clamp_soft);\n",
     "               clamp_soft, (*act).typed_data(), (*gact_out).typed_data(), (**gact).typed_data());\n", 1),
    ("#define F32ARG .Arg<ffi::Buffer<ffi::F32>>()\n",
     "#define F32ARG .Arg<ffi::Buffer<ffi::F32>>()\n"
     "// a BAM build (bam_hooks): dk_step_bwd with the state act (B, ACT_WORDS) after com and the cotangent of act' after\n"
     "// g_qvel; its gradient g_act last\n"
     "static ffi::Error step_bwd_act_impl(cudaStream_t st, BufF tape, BufF fric, BufF com, BufF act, BufF gq_out,\n"
     "                                    BufF gv_out, BufF gact_out, int32_t substeps, int32_t clamp_kv, int32_t normal,\n"
     "                                    RetF gq, RetF gv, RetF gu, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF gact) {\n"
     "  return bwd_impl(st, tape, fric, com, nullptr, gq_out, gv_out, substeps, clamp_kv, normal, 0.f, gq, gv, gu, info,\n"
     "                  nullptr, nullptr, &act, &gact_out, &gact);\n"
     "}\n"
     "XLA_FFI_DEFINE_HANDLER_SYMBOL(DkStepBwdAct, step_bwd_act_impl,\n"
     "                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()\n"
     "                                  .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()\n"
     "                                  .Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>().Arg<ffi::Buffer<ffi::F32>>()\n"
     "                                  .Arg<ffi::Buffer<ffi::F32>>()\n"
     "                                  .Attr<int32_t>(\"substeps\").Attr<int32_t>(\"clamp_kv\").Attr<int32_t>(\"normal\")\n"
     "                                  .Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>().Ret<ffi::Buffer<ffi::F32>>()\n"
     "                                  .Ret<ffi::Buffer<ffi::S32>>().Ret<ffi::Buffer<ffi::F32>>());\n", 1),
)


def host(text):
    """The forest's host.KERNEL with the activation state read by the first substep and written after the last."""
    return _patch.apply(text, _HOST_ITEMS, "forest muscle host")


def ffi(text, na):
    """The FFI unit with the act input / output (ACT_WORDS = na) and the handlers DkStepAct, DkStepFwdAct, DkStepBwdAct."""
    text = _patch.apply(_patch.apply(text, _FFI, "ffi"), _FFI_ADJ, "ffi backward")
    anchor = "#define NQ "
    if text.count(anchor) != 1:
        raise RuntimeError("forest muscle: the FFI unit's #define NQ")
    return text.replace(anchor, f"#define ACT_WORDS {int(na)}  // the activation state (forest_engine.muscle)\n" + anchor, 1)


def fwd_shim(text):
    return _patch.apply(text, _FWD_SHIM, "forward entry")


def adj_unit(text):
    return _patch.apply(text, _ADJ_UNIT, "adjoint entry")
