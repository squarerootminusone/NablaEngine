"""Fixed tendons in the forest engine: tendon equality rows, tendon limit rows, tendon passive forces (stiffness with
its deadband, damping, implicit in implicitfast) and tendon armature, forward and adjoint."""
import mujoco
import numpy as np

from nablaengine.components.equality import equality as EQ
from nablaengine.codegen.text import patch as _patch
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

TL_KIND, ET_KIND = 7, 8
MAX_LIMITED = 16


def _is_fixed(m, t):
    if t >= m.ntendon:
        return True
    adr, n = int(m.tendon_adr[t]), int(m.tendon_num[t])
    return all(int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT) for w in range(adr, adr + n))


def support_list(m, t):
    """[(dof, coef)] of tendon t's support, ascending: a fixed tendon's coefficients, a spatial tendon's support
    (forest_engine.spatial.support) with coefficient 0 (its J is per world)."""
    from nablaengine.components.tendons import spatial
    if not _is_fixed(m, t):
        return [(d, 0.0) for d in spatial.support(m, t)]
    return sorted(coefs(m, t).items())


def spatial_build(m):
    """Whether the build takes forest_engine.spatial's text: a used tendon is spatial, or a general actuator
    (forest_engine.muscle)."""
    from nablaengine.components.actuators import muscle
    return muscle.applies(m) or any(not _is_fixed(m, t) for t in used(m))


def coefs(m, t):
    """{dof: coef} of fixed tendon t (a joint listed twice: summed)."""
    if t >= m.ntendon:
        from nablaengine.components.actuators import muscle
        return {muscle.virtual_dof(m, t): 1.0}
    out = {}
    for w in range(int(m.tendon_adr[t]), int(m.tendon_adr[t]) + int(m.tendon_num[t])):
        d = int(m.jnt_dofadr[int(m.wrap_objid[w])])
        out[d] = out.get(d, 0.0) + float(m.wrap_prm[w])
    return out


def _eq_on(m):
    return m.neq > 0 and not EQ.disabled(m)


def tendon_eqs(m):
    """The active tendon equalities that get rows, in equality order: [dict(e, t1, t2 (-1: none), poly (5,), solref,
    solimp, invw, dofs (the union support, ascending))]."""
    if not _eq_on(m):
        return []
    out = []
    for e in range(m.neq):
        if not m.eq_active0[e] or int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_TENDON):
            continue
        t1, t2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        if not _is_fixed(m, t1) or (t2 >= 0 and not _is_fixed(m, t2)):
            continue
        dofs = sorted(set(coefs(m, t1)) | (set(coefs(m, t2)) if t2 >= 0 else set()))
        invw = float(m.tendon_invweight0[t1]) + (float(m.tendon_invweight0[t2]) if t2 >= 0 else 0.0)
        out.append(dict(e=e, t1=t1, t2=t2, poly=np.array(m.eq_data[e, :5], float), solref=np.array(m.eq_solref[e]),
                        solimp=np.array(m.eq_solimp[e]), invw=invw, dofs=dofs))
    return out


def _limit_off(m):
    D = mujoco.mjtDisableBit
    return bool(int(m.opt.disableflags) & (int(D.mjDSBL_LIMIT) | int(D.mjDSBL_CONSTRAINT)))


def limited(m):
    """The limited tendons, in tendon order (none when the flags disable limits)."""
    if _limit_off(m):
        return []
    return [t for t in range(m.ntendon) if m.tendon_limited[t]]


def _flag(m, bit):
    return bool(int(m.opt.disableflags) & int(bit))


def passive(m):
    """The tendons with stiffness or damping (the flags' SPRING / DAMPER respected)."""
    D = mujoco.mjtDisableBit
    k = not _flag(m, D.mjDSBL_SPRING)
    d = not _flag(m, D.mjDSBL_DAMPER)
    return [t for t in range(m.ntendon) if (k and m.tendon_stiffness[t] > 0) or (d and m.tendon_damping[t] > 0)]


def stiffness(m, t):
    return 0.0 if _flag(m, mujoco.mjtDisableBit.mjDSBL_SPRING) else float(m.tendon_stiffness[t])


def damping(m, t):
    return 0.0 if _flag(m, mujoco.mjtDisableBit.mjDSBL_DAMPER) else float(m.tendon_damping[t])


def armature(m):
    """The tendons with armature."""
    return [t for t in range(m.ntendon) if m.tendon_armature[t] > 0]


def actuators(m):
    """The actuators on tendons (fixed, and spatial ones: forest_engine.spatial): [(actuator, tendon)]; with the general
    joint actuators on their virtual tendons (forest_engine.muscle), in actuator order."""
    from nablaengine.components.actuators import muscle
    vj = set(muscle.joint_general(m)) if muscle.applies(m) else set()
    return [(a, int(m.actuator_trnid[a, 0]) if a not in vj else muscle.virtual_tendon(m, a)) for a in range(m.nu)
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_TENDON) or a in vj]


def carriers(m):
    """{actuator: carrier dof} for the tendon actuators: the first support dof without a joint actuator and not another
    tendon actuator's (None where there is none: check_actuators refuses it)."""
    taken = {int(m.jnt_dofadr[m.actuator_trnid[a, 0]]) for a in range(m.nu)
             if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT)}
    if spatial_build(m):
        return {a: None for a, _ in actuators(m)}
    out = {}
    for a, t in actuators(m):
        if not _is_fixed(m, t):
            out[a] = None
            continue
        d = next((d for d in sorted(coefs(m, t)) if d not in taken), None)
        out[a] = d
        if d is not None:
            taken.add(d)
    return out


def check_actuators(m):
    """[(actuator name, reason)] of the tendon actuators the forest engine does not support."""
    bad = []
    car = carriers(m)
    sb = any(not _is_fixed(m, int(m.actuator_trnid[a, 0])) for a in range(m.nu)
             if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_TENDON)) or spatial_build(m)
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_TENDON):
            continue
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or str(a)
        t = int(m.actuator_trnid[a, 0])
        affine = int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
        from nablaengine.components.actuators import muscle
        if muscle.is_general(m, a):
            pass
        elif not (m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
                and (affine or int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_NONE))
                and (not affine or m.actuator_biasprm[a, 0] == 0.0) and m.actuator_gear[a, 0] == 1.0
                and not np.any(m.actuator_gear[a, 1:])
                and (not m.actuator_forcelimited[a] or m.actuator_forcerange[a, 0] == -m.actuator_forcerange[a, 1])):
            bad.append((nm, "tendon actuator: not fixed gain / affine bias / gear 1 / symmetric forcerange"))
        if m.tendon_actfrclimited[t]:
            bad.append((nm, "tendon actfrcrange"))
        if any(m.jnt_actfrclimited[int(m.dof_jntid[d])] for d, _ in support_list(m, t)):
            bad.append((nm, "tendon actuator through a joint with actuatorfrcrange"))
        if not sb and car.get(a) is None:
            bad.append((nm, "no support dof without a joint actuator (the tape's carrier)"))
    return bad


def used(m):
    """The tendons the engine reads (equality objects, limited, passive, armature, actuators), ascending."""
    s = set(limited(m)) | set(passive(m)) | set(armature(m)) | {t for _, t in actuators(m)}
    for r in tendon_eqs(m):
        s |= {r["t1"]} | ({r["t2"]} if r["t2"] >= 0 else set())
    return sorted(s)


def applies(m):
    """Whether the model has tendons the engine simulates, or general actuators (forest_engine.muscle: then the build
    takes this module's text)."""
    from nablaengine.components.actuators import muscle
    return (m.ntendon > 0 and bool(used(m))) or muscle.applies(m)


def trees(m, t):
    """The kinematic trees tendon t spans."""
    return sorted({int(m.dof_treeid[d]) for d, _ in support_list(m, t)})


def spans_trees(m):
    """The tendons the engine reads that span several kinematic trees."""
    return [t for t in used(m) if len(trees(m, t)) > 1]


def _ancestor(m, i, j):
    while i >= 0:
        if i == j:
            return True
        i = int(m.dof_parentid[i])
    return False


def check(m):
    """[(tendon or equality name, reason)] of the tendon uses the forest engine does not support (empty: all)."""
    bad = []
    J = mujoco.mjtJoint
    name = lambda t: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, t) or str(t)
    from nablaengine.components.tendons import spatial
    for t in range(m.ntendon):
        if not _is_fixed(m, t):
            bad += [(name(t), why) for why in spatial.check_tendon(m, t)]
        else:
            for w in range(int(m.tendon_adr[t]), int(m.tendon_adr[t]) + int(m.tendon_num[t])):
                j = int(m.wrap_objid[w])
                if int(m.jnt_type[j]) not in (int(J.mjJNT_HINGE), int(J.mjJNT_SLIDE)):
                    bad.append((name(t), "a joint other than hinge / slide"))
        if m.tendon_frictionloss[t] > 0 and not _flag(m, mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS) \
                and not _flag(m, mujoco.mjtDisableBit.mjDSBL_CONSTRAINT):
            bad.append((name(t), "tendon frictionloss (no frictionloss rows in the forest adjoint)"))
        if _is_fixed(m, t) and m.tendon_length0[t] != 0:
            bad.append((name(t), "tendon_length0 != 0 (joint refs: the converter folds them)"))
        if t in limited(m):
            if m.tendon_margin[t] < 0:
                bad.append((name(t), "negative limit margin"))
        if t in armature(m) and len(support_list(m, t)) > 32:
            bad.append((name(t), "armature on more than 32 dofs"))
    if spatial_build(m):
        from nablaengine.components.tendons import spatial
        words = spatial.words(m)
        if words > spatial.MAX_TS_WORDS:
            bad.append(("tendons", f"spatial tendons: per-world tendon storage of {words} words (at most "
                        f"{spatial.MAX_TS_WORDS}: the adjoint's shared memory; fewer used tendons or actuators)"))
    if len(limited(m)) > MAX_LIMITED:
        bad.append(("tendons", f"{len(limited(m))} limited tendons (at most {MAX_LIMITED})"))
    for r in tendon_eqs(m):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, r["e"]) or str(r["e"])
        if r["t1"] == r["t2"]:
            bad.append((nm, "tendon1 == tendon2"))
        if len(r["dofs"]) > 32:
            bad.append((nm, "a tendon equality over more than 32 dofs"))
    return bad


def check_eq(m, e):
    """The reasons tendon equality e is not supported (forest_engine.equality.check)."""
    why = []
    t1, t2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
    for t in (t1, t2):
        if t >= 0 and not _is_fixed(m, t):
            why.append("a tendon equality on a spatial tendon")
    if not m.eq_active0[e]:
        why.append("tendon equality inactive at build (eq_active0 = 0)")
    return why



def _f32(x):
    return EQ._f32(x)


def header(m):
    """The tendon tables (compile-time constants, at least one entry each)."""
    ts = used(m)
    tix = {t: k for k, t in enumerate(ts)}
    nt = len(ts)
    sup = [support_list(m, t) for t in ts]
    kt = max(len(x) for x in sup)
    es, ls, ps, ar = tendon_eqs(m), limited(m), passive(m), armature(m)
    acts, car = actuators(m), carriers(m)
    sb = spatial_build(m)
    if sb:
        car = {a: 0 for a, _ in acts}
    bias = lambda a: (m.actuator_biasprm[a] if int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
                      else np.zeros(10))
    from nablaengine.components.actuators import muscle
    gen = {a: muscle.plain_constants(m, a) for a, _ in acts if muscle.is_general(m, a)}
    ke = max([len(r["dofs"]) for r in es], default=1)
    n1 = lambda n: max(n, 1)
    tab = lambda typ, nm, n, vals, note="": (f"__device__ const {typ} {nm}[{n}] = {{{vals}}};"
                                            + (f"  // {note}" if note else "") + "\n")
    I, F = EQ._ints, EQ._floats
    dense = []
    for s_ in sup:
        c = dict(s_)
        dense += [c.get(i, 0.0) for i in range(m.nv)]
    tdof = [x for s in sup for x in [d for d, _ in s] + [0] * (kt - len(s))]
    tco = [x for s in sup for x in [c for _, c in s] + [0.0] * (kt - len(s))]
    pat = []
    for s in sup:
        ds = [d for d, _ in s]
        pat += [sum(1 << b for b in range(a + 1) if _ancestor(m, ds[a], ds[b])) for a in range(len(ds))]
        pat += [0] * (kt - len(ds))
    lsp = [x for t in ts for x in (m.tendon_lengthspring[t] if t < m.ntendon else (0.0, 0.0))]
    etd = [x for r in es for x in r["dofs"] + [0] * (ke - len(r["dofs"]))]
    from nablaengine.model import topology as model_hooks
    implicit = model_hooks.integrator(m) == "implicitfast"
    nd = sum(1 for t in ps if damping(m, t) > 0)
    return (f"#define NTEN {nt}  // fixed tendons the engine reads (forest_engine.tendon)\n"
            f"#define KTEN {kt}  // the largest tendon support (dofs)\n"
            f"#define NEQT {len(es)}  // tendon equality rows (kind 8), the last equality rows\n"
            f"#define KET {ke}  // the largest tendon equality support\n"
            f"#define NTL {len(ls)}  // limited tendons (kind 7 rows after the equality rows: at most 2 NTL)\n"
            f"#define NTP {len(ps)}  // tendons with stiffness or damping\n"
            f"#define NTA {len(ar)}  // tendons with armature\n"
            f"#define TEN_IMPLICIT {int(implicit and nd > 0)}  // tendon damping in implicitfast's matrix\n"
            + tab("int", "c_tnd", nt, I(len(s) for s in sup), "tendon: support size")
            + tab("unsigned char", "c_tdof", nt * kt, I(tdof), "its dofs, ascending")
            + tab("float", "c_tco", nt * kt, F(tco), "their coefficients")
            + tab("unsigned", "c_tpat", nt * kt, ", ".join(f"{x}u" for x in pat),
                  "support entry a: the entries b <= a on M's sparsity pattern (bits)")
            + tab("float", "c_tcd", nt * m.nv, F(dense), "the coefficient of every dof (0: none)")
            + tab("float", "c_tstiff", nt, F(stiffness(m, t) if t in ps else 0.0 for t in ts))
            + tab("float", "c_tdamp", nt, F(damping(m, t) if t in ps else 0.0 for t in ts))
            + tab("float", "c_tlsp", 2 * nt, F(lsp), "the spring's deadband (tendon_lengthspring)")
            + tab("int", "c_tpas", n1(len(ps)), I(tix[t] for t in ps), "the tendons with a passive force")
            + tab("float", "c_tdampp", n1(len(ps)), F(damping(m, t) for t in ps), "their damping")
            + tab("int", "c_tarmt", n1(len(ar)), I(tix[t] for t in ar), "the tendons with armature")
            + tab("float", "c_tarm", n1(len(ar)), F(m.tendon_armature[t] for t in ar))
            + tab("int", "c_ett", 2 * n1(len(es)), I(x for r in es for x in (tix[r["t1"]], tix[r["t2"]] if r["t2"] >= 0
                                                                              else -1)),
                  "tendon equality: tendons 1, 2 (-1: none)")
            + tab("int", "c_etnd", n1(len(es)), I(len(r["dofs"]) for r in es), "its union support size")
            + tab("unsigned char", "c_etdof", n1(len(es)) * ke, I(etd), "its dofs, ascending")
            + tab("float", "c_etpoly", 5 * n1(len(es)), F(x for r in es for x in r["poly"]), "polycoef")
            + tab("float", "c_etsolref", 2 * n1(len(es)), F(x for r in es for x in r["solref"]))
            + tab("float", "c_etsolimp", 5 * n1(len(es)), F(x for r in es for x in r["solimp"]))
            + tab("float", "c_etinvw", n1(len(es)), F(r["invw"] for r in es))
            + tab("int", "c_tlt", n1(len(ls)), I(tix[t] for t in ls), "limited tendon: the tendon")
            + tab("float", "c_tlr", 2 * n1(len(ls)), F(x for t in ls for x in m.tendon_range[t]), "its range")
            + tab("float", "c_tlmargin", n1(len(ls)), F(m.tendon_margin[t] for t in ls))
            + tab("float", "c_tlsolref", 2 * n1(len(ls)), F(x for t in ls for x in m.tendon_solref_lim[t]))
            + tab("float", "c_tlsolimp", 5 * n1(len(ls)), F(x for t in ls for x in m.tendon_solimp_lim[t]))
            + tab("float", "c_tlinvw", n1(len(ls)), F(m.tendon_invweight0[t] for t in ls))
            + f"#define NTACT {len(acts)}  // actuators on fixed tendons\n"
            + tab("int", "c_tat", n1(len(acts)), I(tix[t] for _, t in acts), "tendon actuator: the tendon")
            + tab("int", "c_taa", n1(len(acts)), I(a for a, _ in acts), "its actuator (ctrl index)")
            + tab("int", "c_tacar", n1(len(acts)), I(car[a] for a, _ in acts), "its carrier dof (the tape's bits)")
            + tab("float", "c_takp", n1(len(acts)), F(gen[a][0] if a in gen else m.actuator_gainprm[a, 0] for a, _ in acts))
            + tab("float", "c_takq", n1(len(acts)), F(gen[a][1] if a in gen else -bias(a)[1] for a, _ in acts))
            + tab("float", "c_takv", n1(len(acts)), F(gen[a][2] if a in gen else -bias(a)[2] for a, _ in acts))
            + tab("float", "c_tafrc", n1(len(acts)), F(gen[a][3] if a in gen else (
                m.actuator_forcerange[a, 1] if m.actuator_forcelimited[a] else 1e30) for a, _ in acts),
                "forcerange (symmetric)")
            + tab("float", "c_tactr", 2 * n1(len(acts)), F(x for a, _ in acts for x in (
                gen[a][4] if a in gen else m.actuator_ctrlrange[a] if m.actuator_ctrllimited[a] else (-1e30, 1e30))),
                "ctrlrange")
            + (_spatial_header(m, ts, kt, acts, implicit) if sb else "")
            + (_muscle_header(m, acts) if sb and _muscle_on(m) else "")
)


def _muscle_on(m):
    from nablaengine.components.actuators import muscle
    return muscle.applies(m)


def _muscle_header(m, acts):
    from nablaengine.components.actuators import muscle
    return muscle.tables(m, acts)


def _spatial_header(m, ts, kt, acts, implicit):
    from nablaengine.components.tendons import spatial
    return (f"#define SP_IMPLICIT {int(implicit)}  // tendon actuators' kv in implicitfast's matrix (forest_engine.spatial)\n"
            + spatial.tables(m, ts, kt, acts))


DEVICE = _cu.section("fixed.cuh", "dev")

ADJ_DEVICE = _cu.section("fixed.cuh", "adj")


TL_ROWS = """  int ntl = 0;  // the tendon limit rows (kind 7) after the equality rows (forest_engine.tendon): candidate (tendon
  {             // lane >> 1, side lane & 1), in (tendon, side) order
    const int l = min(lane >> 1, NTL > 0 ? NTL - 1 : 0), side = lane & 1;
    const bool on = lane < 2 * NTL && tl_dist(s.qpos, l, side) < c_tlmargin[l];
    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      const int r = ndof + __popc(bal & below);
      s.efc_kind[r] = 7; s.efc_a[r] = l; s.efc_b[r] = side ? -1 : 1;
    }
    ntl = __popc(bal);
    ndof += ntl;
  }
"""

JOB_TL = """      const bool tlr = !con && j >= ndof - ntl;  // a tendon limit row (forest_engine.tendon)
      const bool eqr = !con && j >= ndof - ntl - NEQR;  // an equality row (forest_engine.equality) or a tendon limit
      float eqvel = 0.f, eqpos = 0.f, eqjd = 0.f;
      if (tlr) {
        const int l = s.efc_a[j], side = s.efc_b[j] < 0;
        pos = RSUB(tl_dist(s.qpos, l, side), c_tlmargin[l]); eqpos = pos;
        eqvel = s.efc_b[j] * ten_jv(s.qvel, c_tlt[l]);
        iw = c_tlinvw[l];
        sref = c_tlsolref + 2 * l; simp = c_tlsolimp + 5 * l;
      } else if (eqr) {
        const int e = j - (ndof - ntl - NEQR);
        if (e >= NEQJ + 3 * NEQC) {  // tendon equality
          const int et = e - NEQJ - 3 * NEQC;
          pos = et_pos(s.qpos, et); eqpos = pos;
          eqvel = et_jv(s.qpos, et, s.qvel);
          iw = c_etinvw[et];
          sref = c_etsolref + 2 * et; simp = c_etsolimp + 5 * et;
        } else if (e < NEQJ) {  // joint
"""


def hooks(m):
    """The forward's edits for a tendon build: forest_engine.equality's connect-build hooks (NEQC possibly 0) with the
    tendon rows, then the passive force, the armature and the implicit damping."""
    base = list(EQ.hooks_connect(m, extra_rows=len(tendon_eqs(m))))
    out = []
    for a, b in base:
        if a == "#define NFLOSS ":
            b = b.replace("#define NFLOSS ", header(m) + "#define NFLOSS ")
        elif a.startswith("template <class T> struct dk_is_ptr"):
            b = b.replace("template <class T> struct dk_is_ptr", DEVICE + "template <class T> struct dk_is_ptr", 1)
        elif "eq_jtf(s, f, lane + 32 * t, acc[t]);" in b:
            b = _patch.sub(b, "eq_jtf(s, f, lane + 32 * t, acc[t]);", "{ eq_jtf(s, f, lane + 32 * t, acc[t]); ten_jtf(s, f, lane + 32 * t, acc[t]); }")
        elif "    eq_jtf(s, f, i, acc);\n" in b:
            b = _patch.sub(b, "    eq_jtf(s, f, i, acc);\n", "    eq_jtf(s, f, i, acc);\n    ten_jtf(s, f, i, acc);\n")
        elif "eq_hessian(s, lane);" in b:
            b = _patch.sub(b, "  __syncwarp();\n  SUBPROF(28);\n", "  __syncwarp();\n  ten_hessian(s, lane);  // the tendon rows (forest_engine.tendon)\n"
                     "  SUBPROF(28);\n")
        elif "s.nefc_dof = ndof - NEQR;" in b:
            b = _patch.sub(b, "s.nefc_dof = ndof - NEQR;", "s.nefc_dof = ndof - NEQR - ntl;")
        elif a == "    if (kind == 0) val = v[a];\n":
            b = ("    if (kind == 7) val = b * ten_jv(v, c_tlt[a]);  // tendon limit row (forest_engine.tendon)\n"
                 "    else if (kind == 8) val = et_jv(s.qpos, a, v);  // tendon equality row\n    else " + b.lstrip())
        elif a == EQ.ROWS_INSERT_AT:
            b = _patch.sub(b, "    else { s.efc_kind[r] = 6; s.efc_a[r] = c; s.efc_b[r] = e - NEQJ - 3 * c; }\n", "    else if (e < NEQJ + 3 * NEQC) { s.efc_kind[r] = 6; s.efc_a[r] = c; s.efc_b[r] = e - NEQJ - 3 * c; }\n"
                     "    else { s.efc_kind[r] = 8; s.efc_a[r] = e - NEQJ - 3 * NEQC; s.efc_b[r] = 0; }  // tendon\n")
            i = b.index(EQ.ROWS_INSERT_AT)
            b = b[:i] + TL_ROWS + b[i:]
        elif a == EQ.JOB_OLD:
            head = ("      const bool eqr = !con && j >= ndof - NEQR;  // an equality row (forest_engine.equality)\n"
                    "      float eqvel = 0.f, eqpos = 0.f, eqjd = 0.f;\n      if (eqr) {\n"
                    "        const int e = j - (ndof - NEQR);\n        if (e < NEQJ) {  // joint\n")
            b = _patch.sub(b, head, JOB_TL)
        out.append((a, b))
    from nablaengine.model import topology as model_hooks
    implicit = model_hooks.integrator(m) == "implicitfast"
    if actuators(m):
        out.append(("      s.qsm[i] = act - c_damp[i] * s.qvel[i]",
                    "      act += tact_qfrc(s.qpos, s.qvel, ctrl, i, &aclamp, &uclamp, &clamp);  // the tendon actuators "
                    "(forest_engine.tendon)\n      s.qsm[i] = act - c_damp[i] * s.qvel[i]"))
    if passive(m):
        out.append(("      s.qsm[i] = act - c_damp[i] * s.qvel[i]",
                    "      act += ten_qfrc(s.qpos, s.qvel, i);  // the tendons' passive force (forest_engine.tendon)\n"
                    "      s.qsm[i] = act - c_damp[i] * s.qvel[i]"))
    if armature(m):
        out.append(("  __syncwarp();\n  SUBPROF(17);\n",
                    "  __syncwarp();\n  ten_outer(s.M, c_tarmt, c_tarm, NTA, 1.f, lane);  // tendon armature: M += a c c' "
                    "(forest_engine.tendon)\n  SUBPROF(17);\n"))
    damp = implicit and any(damping(m, t) > 0 for t in passive(m))
    if damp or (implicit and actuators(m)):
        add = ""
        if damp:
            add += ("  ten_outer(s.L, c_tpas, c_tdampp, NTP, h, lane);  // + h d c c' of the tendons' damping "
                    "(forest_engine.tendon)\n")
        if implicit and actuators(m):
            add += ("  tact_implicit(s, h, lane);  // + h kv c c' of the tendon actuators (kv off at the forcerange; "
                    "forest_engine.tendon)\n")
        out.append(("  __syncwarp();\n  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n",
                    "  __syncwarp();\n" + add + "  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n"))
    return out


def adj_hooks(m, src):
    """The adjoint's edits: equality's (with adj_tendon after adj_connect, the contacts' first row after the tendon limit
    rows), the implicit tendon damping and actuator kv in A1, the passive force and the tendon actuators in
    adj_compose."""
    out = []
    for a, b in EQ.adj_hooks_connect(m, src):
        if a.startswith("template <bool DBG>\n__device__ __noinline__ void adj_limits("):
            b = _patch.sub(b, "  adj_connect(s, lane, jtf);\n}\n", "  adj_connect(s, lane, jtf);\n  adj_tendon(s, lane, jtf);\n}\n")
            b = ADJ_DEVICE + b
        elif "nlim + NEQR + c + " in b:
            b = _patch.sub(b, "nlim + NEQR + c + ", "nlim + NEQR + tl_rows(s.q) + c + ")
        out.append((a, b))
    from nablaengine.model import topology as model_hooks
    implicit = model_hooks.integrator(m) == "implicitfast"
    damp = implicit and any(damping(m, t) > 0 for t in passive(m))
    if damp or (implicit and actuators(m)):
        out.append(("    s.ny[i] = -s.y[i];\n  }\n  __syncwarp();\n  APROF(APROF_SOLVE_Q);\n",
                    "    s.ny[i] = -s.y[i];\n  }\n"
                    "  for (int i = lane; i < NV; i += 32) {  // - h (d_t c (c . y) + kv c (c . y)) on M's pattern: the "
                    "tendons'\n"
                    "    float acc = 0.f;  // implicit damping and actuator kv (forest_engine.tendon)\n"
                    + ("    for (int p = 0; p < NTP; p++) {\n"
                       "      const int t = c_tpas[p];\n"
                       "      const float c = c_tcd[NV * t + i];\n"
                       "      if (c != 0.f) acc += c_tdamp[t] * c * ten_jv_pat(s.y, t, i);\n"
                       "    }\n" if damp else "")
                    + ("    for (int k = 0; k < NTACT; k++) {\n"
                       "      const int t = c_tat[k], cr = c_tacar[k];\n"
                       "      const float c = c_tcd[NV * t + i];\n"
                       "      if (c != 0.f && !((s.kvoff[cr >> 5] >> (cr & 31)) & 1u)) acc += c_takv[k] * c * "
                       "ten_jv_pat(s.y, t, i);\n"
                       "    }\n" if implicit and actuators(m) else "")
                    + "    s.abar[i] -= h * acc;\n"
                    "  }\n  __syncwarp();\n  APROF(APROF_SOLVE_Q);\n"))
    if passive(m) or actuators(m):
        body = ""
        if passive(m):
            body += ("    for (int p = 0; p < NTP; p++) {  // the passive force: P_q += k_eff c (c . lam), P_v += d c (c . lam)\n"
                     "      const int t = c_tpas[p];\n"
                     "      const float c = c_tcd[NV * t + i];\n"
                     "      if (c == 0.f) continue;\n"
                     "      float ke;\n"
                     "      (void)ten_passive_f(s.q, s.v, t, &ke);\n"
                     "      const float cl = c * ten_jv(s.lam, t);\n"
                     "      s.Pq[i] += ke * cl;\n"
                     "      s.Pv[i] += c_tdamp[t] * cl;\n"
                     "    }\n")
        if actuators(m):
            body += ("    for (int k = 0; k < NTACT; k++) {  // the tendon actuators: f = kp u - kq L - kv (c . v), lam~ = "
                     "c . lam\n"
                     "      const int t = c_tat[k], cr = c_tacar[k];  // (0 where f is at its forcerange: the carrier dof's "
                     "clamp bit)\n"
                     "      const float c = c_tcd[NV * t + i];\n"
                     "      if (c == 0.f) continue;\n"
                     "      const float cl = ten_jv(s.lam, t), lt = ((s.clamp[cr >> 5] >> (cr & 31)) & 1u) ? 0.f : cl;\n"
                     "      s.Pq[i] += c_takq[k] * c * lt;\n"
                     "      s.Pv[i] += c_takv[k] * c * (DK_ADJ_CLAMP_KV ? lt : cl);\n"
                     "    }\n")
        ub = ""
        if actuators(m):
            ub = ("  if (lane == 0)  // u bar += kp lam~ (ctrl at its ctrlrange: none; the carrier dof's uclamp bit)\n"
                  "    for (int k = 0; k < NTACT; k++) {\n"
                  "      const int t = c_tat[k], cr = c_tacar[k];\n"
                  "      if (((s.clamp[cr >> 5] >> (cr & 31)) & 1u) || ((s.uclamp[cr >> 5] >> (cr & 31)) & 1u)) continue;\n"
                  "      s.ubar[c_taa[k]] += c_takp[k] * ten_jv(s.lam, t);\n"
                  "    }\n")
        out.append(("  for (int i = lane; i < NV; i += 32) s.vbar[i] -= s.Pv[i];\n",
                    "  for (int i = lane; i < NV; i += 32) {  // the tendons (forest_engine.tendon)\n" + body + "  }\n"
                    + ub + "  __syncwarp();\n"
                    "  for (int i = lane; i < NV; i += 32) s.vbar[i] -= s.Pv[i];\n"))
    return out


def nrows_max(m):
    """The tendon rows at most: the equality rows and 2 per limited tendon."""
    return len(tendon_eqs(m)) + 2 * len(limited(m))


def solimp_powers(m):
    return ([float(np.float32(r["solimp"][4])) for r in tendon_eqs(m)]
            + [float(np.float32(m.tendon_solimp_lim[t, 4])) for t in limited(m)])


DEV_AT = "template <class T> struct dk_is_ptr { static constexpr bool value = false; };\n"
SP_CONJ = ("  float ts_store[TS_WORDS];  // the tendons' L, J and actuator forces (forest_engine.spatial ts_base: right "
           "after ec_Jrows)\n")


def apply(src, m, nefc_rows):
    """src (adjoint.cuda_source's unit, after model_hooks and elliptic) with the tendon edits (and the equality edits
    of the model's joint / connect equalities) for a model with fixed tendons the engine uses."""
    bad = check(m) + check_actuators(m) + EQ.check(m)
    if bad:
        raise ValueError(f"tendons / equality constraints the forest engine does not support: {bad[:4]}")
    EQ.check_rows(m, nefc_rows, extra=nrows_max(m))
    has_adj = "__device__ __noinline__ void adj_limits(" in src
    pairs = hooks(m) + (adj_hooks(m, src) if has_adj else [])
    if spatial_build(m):
        from nablaengine.components.tendons import spatial
        pairs = spatial.transform(m, pairs, EQ.EC_CONJ, SP_CONJ, DEV_AT) + (spatial.adj_extra() if has_adj else [])
    for a, b in pairs:
        k = src.count(a)
        if a == EQ.EC_CONJ and k == 2:
            src = src.replace(a, b)
            continue
        if k != 1:
            raise RuntimeError(f"forest tendon: anchor found {k} times, expected 1: {a[:100]!r}")
        src = src.replace(a, b)
    from nablaengine.components.actuators import muscle
    if muscle.applies(m):
        src = muscle.apply(src, m)
    if spatial_build(m):
        from nablaengine.components.tendons import spatial
        if spatial.compact_on(m):
            src = spatial.compact(src, m)
    return src
