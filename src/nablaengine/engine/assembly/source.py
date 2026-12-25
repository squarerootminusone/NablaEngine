"""CUDA source of the forest engine's smooth dynamics (block per world), generated from the MuJoCo model."""

import mujoco
import numpy as np
from nablaengine.codegen.shared import children_of, max_depth  # noqa: F401 (also this module's API)
from nablaengine.solver.linalg import linalg as _linalg
from nablaengine.components.bodies import rigid_body as _rb

CONST_LAYOUT = (
    ("c_parent", "i", "nb", 1), ("c_depth", "i", "nb", 1), ("c_qadr", "i", "nb", 1), ("c_dadr", "i", "nb", 1),
    ("c_nchild", "i", "nb", 1), ("c_child", "i", "nb", 3), ("c_pos", "f", "nb", 3), ("c_quat", "f", "nb", 4),
    ("c_axis", "f", "nb", 3), ("c_ipos", "f", "nb", 3), ("c_iquat", "f", "nb", 4), ("c_mass", "f", "nb", 1),
    ("c_inert", "f", "nb", 3), ("c_grav", "f", "one", 3), ("c_armature", "f", "nv", 1), ("c_nanc", "i", "nb", 1),
    ("c_anc", "i", "nb", 12), ("c_kp", "f", "nv", 1), ("c_kv", "f", "nv", 1), ("c_frclim", "f", "nv", 1),
    ("c_misc", "f", "one", 2),
    ("c_jtype", "i", "nb", 1), ("c_root", "i", "nb", 1), ("c_kq", "f", "nv", 1), ("c_afrc", "f", "nv", 1),
    ("c_act", "i", "nv", 1), ("c_ctrlr", "f", "nv", 2), ("c_dqadr", "i", "nv", 1), ("c_damp", "f", "nv", 1),
    ("c_gcomp", "f", "nb", 1),
)
JFREE, JHINGE, JSLIDE = 0, 1, 2


MAX_CHILDREN = 16   # c_child is sized per model (child_width); 16: the capability check T2
MIN_NV = 1


def child_width(m):
    """c_child's entries per body: 3 (the G1's layout), or the model's most children per body."""
    return max(3, max(len(c) for c in children_of(m)[1:]))


def has_damping(m):
    """(the forest engine: c_damp is always in the layout, model_hooks.py's damping hooks are not applied)"""
    return False


def const_layout(m):
    """CONST_LAYOUT with c_child's and c_anc's widths for model m (child_width, anc_width)."""
    w, wa = child_width(m), anc_width(m)
    return tuple((sym, kind, n, w if sym == "c_child" else wa if sym == "c_anc" else width)
                 for sym, kind, n, width in CONST_LAYOUT)


MAX_ANC = 40
ANC_UNROLLED = 16


def hinge_ancestors(m):
    """[[hinge / slide ancestor body ids, nearest first] per body] (a free joint's body is no such ancestor)."""
    out = [[] for _ in range(m.nbody)]
    free = int(mujoco.mjtJoint.mjJNT_FREE)
    for b in range(1, m.nbody):
        k = m.body_parentid[b]
        while k >= 1:
            if not (m.body_jntnum[k] == 1 and int(m.jnt_type[m.body_jntadr[k]]) == free):
                out[b].append(int(k))
            k = m.body_parentid[k]
    return out


def anc_width(m):
    """c_anc's entries per body: 12 (the G1's layout), 16 for 13-16 hinge ancestors per body, MAX_ANC beyond."""
    na = max((len(a) for a in hinge_ancestors(m)), default=0)
    return 12 if na <= 12 else ANC_UNROLLED if na <= ANC_UNROLLED else MAX_ANC


def anc_hooks(m):
    """The (anchor, replacement, count) edits of the engine text for c_anc's width beyond 12 (the mass matrix's rows
    over a body's hinge ancestors; none for at most 12: the text unchanged). Up to ANC_UNROLLED the ancestors' motion
    subspaces are held in registers (the loops unrolled, all loaded before the first store); beyond, a rolled loop
    loads one ancestor and stores its entry (the same arithmetic per entry: dot3(w_a, n) + dot3(v_a, f))."""
    w = anc_width(m)
    if w == 12:
        return ()
    decl = ("    c_anc[NB * 12];\n", f"    c_anc[NB * {w}];  // (source.anc_hooks: {w} hinge ancestors per body)\n", 1)
    if w <= ANC_UNROLLED:
        return (decl,
                ("    int j = c_dadr[b], na = c_nanc[b], ad[12];\n    float Jb[10], aw[12][3], av[12][3];\n",
                 f"    int j = c_dadr[b], na = c_nanc[b], ad[{w}];  // (source.anc_hooks)\n"
                 f"    float Jb[10], aw[{w}][3], av[{w}][3];\n", 1),
                ("    for (int a = 0; a < 12; a++)  // the hinge ancestors' motion subspaces, all loaded before the first store\n"
                 "      if (a < na) {\n        int k = c_anc[12 * b + a];\n",
                 f"    for (int a = 0; a < {w}; a++)  // the hinge ancestors' motion subspaces, all loaded before the first store\n"
                 f"      if (a < na) {{\n        int k = c_anc[{w} * b + a];\n", 1),
                ("    for (int a = 0; a < 12; a++)\n      if (a < na) s.M[TRI(j, ad[a])]",
                 f"    for (int a = 0; a < {w}; a++)\n      if (a < na) s.M[TRI(j, ad[a])]", 1))
    return (decl,
            ("    int j = c_dadr[b], na = c_nanc[b], ad[12];\n    float Jb[10], aw[12][3], av[12][3];\n",
             "    int j = c_dadr[b], na = c_nanc[b];  // (source.anc_hooks: the ancestors one at a time below)\n"
             "    float Jb[10];\n", 1),
            ("#pragma unroll\n    for (int a = 0; a < 12; a++)  // the hinge ancestors' motion subspaces, all loaded before the "
             "first store\n      if (a < na) {\n        int k = c_anc[12 * b + a];\n        ad[a] = c_dadr[k];\n"
             "        for (int t = 0; t < 3; t++) { aw[a][t] = s.W[k][t]; av[a][t] = s.V[k][t]; }\n      }\n", "", 1),
            ("#pragma unroll\n    for (int a = 0; a < 12; a++)\n      if (a < na) s.M[TRI(j, ad[a])] = dot3(aw[a], n) + "
             "dot3(av[a], f);\n",
             "#pragma unroll 1\n    for (int a = 0; a < na; a++) {  // (source.anc_hooks: more than "
             f"{ANC_UNROLLED} hinge ancestors)\n"
             f"      const int k = c_anc[{w} * b + a];\n"
             "      const float aw[3] = {s.W[k][0], s.W[k][1], s.W[k][2]}, av[3] = {s.V[k][0], s.V[k][1], s.V[k][2]};\n"
             "      s.M[TRI(j, c_dadr[k])] = dot3(aw, n) + dot3(av, f);\n    }\n", 1))


COM_BODY = None


def gcoff_hooks(m):
    """The (anchor, replacement, count) edits of the engine text for gravcomp applied off the COM (fused bodies with
    different gravcomp: nablaengine.model.gravcomp; none without: the text unchanged): c_gcoff (gcoff_constants), the
    moment (R_b d_b) x gc m g in body_force and its VJP in the adjoint's body_local_vjp (N1's extra term: its cotangent
    bWl, and the rotation's e x (f x Wl), e = R_b d_b, f = gc m g)."""
    from nablaengine.model import gravcomp
    if gravcomp.offsets(m) is None:
        return ()
    return (("DKC float c_kq[NV], c_afrc[NV], c_ctrlr[NV * 2], c_damp[NV], c_gcomp[NB];\n",
             "DKC float c_kq[NV], c_afrc[NV], c_ctrlr[NV * 2], c_damp[NV], c_gcomp[NB];\n"
             "DKC float c_gcoff[NB * 3];  // gravcomp's point: offset from the COM, body frame (source.gcoff_hooks)\n", 1),
            ("  for (int k = 0; k < 3; k++) N[k] = Ia[k] + u[k] + cf[k];\n",
             "  for (int k = 0; k < 3; k++) N[k] = Ia[k] + u[k] + cf[k];\n"
             "  {  // gravcomp at its point (source.gcoff_hooks): + (R d) x gc m g\n"
             "    float e[3], f[3], t[3];\n"
             "    qrot(Q, c_gcoff + 3 * b, e);\n"
             "    for (int k = 0; k < 3; k++) f[k] = m * (gc * c_grav[k]);\n"
             "    cross(e, f, t);\n"
             "    for (int k = 0; k < 3; k++) N[k] += t[k];\n"
             "  }\n", 1),
            ("  for (int k = 0; k < 3; k++) { bVl[k] = F1[k]; bWl[k] = IL[k] + t[k] + u[k]; }\n",
             "  for (int k = 0; k < 3; k++) { bVl[k] = F1[k]; bWl[k] = IL[k] + t[k] + u[k]; }\n"
             "  float ge[3], gf[3];  // gravcomp at its point (source.gcoff_hooks): N1 += e x f, e = R d, f = gc m g\n"
             "  qrot(Q, c_gcoff + 3 * b, ge);\n"
             "  for (int k = 0; k < 3; k++) gf[k] = m * (c_gcomp[b] * c_grav[k]);\n"
             "  cross(ge, gf, t);\n"
             "  for (int k = 0; k < 3; k++) bWl[k] += t[k];\n", 1),
            ("  for (int k = 0; k < 3; k++) tb[k] = tau[k] + t[k];\n",
             "  for (int k = 0; k < 3; k++) tb[k] = tau[k] + t[k];\n"
             "  cross(gf, Wl, t);  // (source.gcoff_hooks) e rotates with the body: e x (f x Wl)\n"
             "  cross(ge, t, u);\n"
             "  for (int k = 0; k < 3; k++) tb[k] += u[k];\n", 1))


def gcoff_constants(m):
    """(c_gcoff values float32, its layout entry) for gcoff_hooks' models (None otherwise)."""
    from nablaengine.model import gravcomp
    off = gravcomp.offsets(m)
    if off is None:
        return None
    return np.asarray(off, np.float32).ravel(), ("c_gcoff", "f", "nb", 3)


def constants(m, com_body=None):
    """Model arrays in const_layout(m) order (float32), and the tree's maximum depth; com_body: the name of the body
    that takes the per-world COM offset (default COM_BODY: none)."""
    nb = m.nbody
    depth, children = [0] * nb, children_of(m)
    for b in range(1, nb):
        depth[b] = depth[m.body_parentid[b]] + 1
    assert nb <= 128 and max(len(c) for c in children[1:]) <= MAX_CHILDREN
    assert m.nmocap == 0, "no mocap bodies"
    from nablaengine.components.tendons import fixed as tendon
    assert not tendon.check(m), f"unsupported tendons: {tendon.check(m)[:4]}"
    from nablaengine.components.equality import equality
    assert not equality.check(m), f"unsupported equality constraints: {equality.check(m)[:4]}"
    assert not m.jnt_actgravcomp.any(), "gravcomp as a passive force (no actuatorgravcomp)"
    qadr, dadr, axis, jtype, root = (np.zeros(nb) for _ in range(5))
    axis = np.zeros((nb, 3))
    kinds = {int(mujoco.mjtJoint.mjJNT_FREE): JFREE, int(mujoco.mjtJoint.mjJNT_HINGE): JHINGE,
             int(mujoco.mjtJoint.mjJNT_SLIDE): JSLIDE}
    dqadr = np.zeros(m.nv)
    from nablaengine.engine.assembly import model_hooks
    model_hooks.integrator(m)
    for b in range(1, nb):
        j = m.body_jntadr[b]
        assert m.body_jntnum[b] == 1, f"body {b}: exactly one joint per body"
        jt = kinds[int(m.jnt_type[j])]
        assert jt != JFREE or m.body_parentid[b] == 0, f"body {b}: a free joint on a tree root only"
        assert jt == JFREE or not m.jnt_pos[j].any(), f"body {b}: the joint at the body origin"
        assert jt == JFREE or m.qpos0[m.jnt_qposadr[j]] == 0, f"body {b}: joint ref 0 (the engine's angle is qpos)"
        assert jt != JFREE or m.jnt_stiffness[j] == 0, f"body {b}: no free-joint spring"
        qadr[b], dadr[b], axis[b], jtype[b] = m.jnt_qposadr[j], m.jnt_dofadr[j], m.jnt_axis[j], jt
        if jt != JFREE:
            dqadr[m.jnt_dofadr[j]] = m.jnt_qposadr[j]
        k = b
        while m.body_parentid[k] != 0:
            k = m.body_parentid[k]
        root[b] = k
    child = np.zeros((nb, child_width(m)))
    for b in range(1, nb):
        child[b, :len(children[b])] = children[b]
    nchild = np.array([len(children[b]) if b else 0 for b in range(nb)])
    anc, nanc = np.zeros((nb, anc_width(m))), np.zeros(nb)
    for b in range(1, nb):
        k, lst = m.body_parentid[b], []
        while k >= 1:
            if jtype[k] != JFREE:
                lst.append(k)
            k = m.body_parentid[k]
        assert len(lst) <= MAX_ANC
        anc[b, :len(lst)], nanc[b] = lst, len(lst)
    from nablaengine.components.actuators import muscle as _muscle
    kp, kq, kv, frclim, afrc = np.zeros(m.nv), np.zeros(m.nv), np.zeros(m.nv), np.full(m.nv, 1e30), np.full(m.nv, 1e30)
    act, ctrlr = np.full(m.nv, -1.0), np.tile([-1e30, 1e30], (m.nv, 1))
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            continue
        if _muscle.is_general(m, a):
            continue
        assert m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT, f"actuator {a}: joint / fixed-tendon transmissions"
        assert int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)), f"actuator {a}"
        assert m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
        assert int(m.actuator_biastype[a]) in (int(mujoco.mjtBias.mjBIAS_AFFINE), int(mujoco.mjtBias.mjBIAS_NONE))
        assert m.actuator_gear[a, 0] == 1.0 and not m.actuator_gear[a, 1:].any()
        dof = m.jnt_dofadr[j]
        assert act[dof] < 0, f"actuator {a}: one actuator per dof"
        bias = m.actuator_biasprm[a] if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE else np.zeros(10)
        assert bias[0] == 0.0
        act[dof], kp[dof], kq[dof], kv[dof] = a, m.actuator_gainprm[a, 0], -bias[1], -bias[2]
        if m.actuator_ctrllimited[a]:
            ctrlr[dof] = m.actuator_ctrlrange[a]
        if m.actuator_forcelimited[a]:
            afrc[dof] = m.actuator_forcerange[a, 1]
            assert m.actuator_forcerange[a, 0] == -m.actuator_forcerange[a, 1]
        if m.jnt_actfrclimited[j]:
            frclim[dof] = m.jnt_actfrcrange[j, 1]
            assert m.jnt_actfrcrange[j, 0] == -m.jnt_actfrcrange[j, 1]
    com_body = com_body or COM_BODY
    torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if com_body else -1
    assert com_body is None or torso >= 1, f'no body named "{com_body}": the per-world COM offset (com)'
    from nablaengine.model import gravcomp as _gc
    _off = _gc.offsets(m)
    assert torso < 1 or _off is None or not _off[torso].any(), \
        "the per-world COM offset's body has a gravcomp offset (fused bodies with different gravcomp)"
    parts = [m.body_parentid, depth, qadr, dadr, nchild, child, m.body_pos, m.body_quat, axis, m.body_ipos,
             m.body_iquat, m.body_mass, m.body_inertia, m.opt.gravity, m.dof_armature, nanc, anc, kp, kv, frclim,
             [m.opt.timestep, torso], jtype, root, kq, afrc, act, ctrlr, dqadr, m.dof_damping, m.body_gravcomp]
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in parts]).astype(np.float32), max(depth)


def tree_header(m):
    """The kinematic trees' dof blocks (M is block diagonal over them): NTREE, MAXTD (the largest block), TREE_OF(t, o,
    n) (block t: first dof o, n dofs), TREE_START(i) (the first dof of dof i's block) and TREE_ID(i) (its tree), for
    chol_solve_trees and chol_solve_comps."""
    adr, num = [int(x) for x in m.tree_dofadr], [int(x) for x in m.tree_dofnum]
    of = " ".join(f"if ((t) == {t}) {{ (o) = {a}; (n) = {k}; }}" for t, (a, k) in enumerate(zip(adr, num)))
    start = "0"
    for a in adr[1:]:
        start = f"((i) >= {a} ? {a} : {start})"
    tid = "0"
    for t, a in enumerate(adr[1:], 1):
        tid = f"((i) >= {a} ? {t} : {tid})"
    return (f"#define NTREE {len(adr)}\n#define MAXTD {max(num) if num else 0}\n#define TREE_ID(i) {tid}\n"
            f"#define TREE_OF(t, o, n) do {{ (o) = 0; (n) = 0; {of} }} while (0)\n#define TREE_START(i) {start}\n")


def _body_set(bs, var="b"):
    if not bs:
        return "0"
    if len(bs) <= 3:
        return "(" + " || ".join(f"({var}) == {b}" for b in bs) + ")"
    if max(bs) < 64:
        return f"((int)((0x{sum(1 << b for b in bs):x}ULL >> ({var})) & 1ULL))"
    lo, hi = sum(1 << b for b in bs if b < 64), sum(1 << (b - 64) for b in bs if b >= 64)
    return (f"((int)(({var}) < 64 ? (0x{lo:x}ULL >> ({var})) & 1ULL : (0x{hi:x}ULL >> (({var}) - 64)) & 1ULL))")


def joint_header(m):
    """The model's joint types at compile time (the forest specialization): JT_OF(b), the joint type of body b >= 1
    as a constant expression of b (JT_FREE_B / JT_SLIDE_B: the model's free / slide bodies, 0 when it has none), so the
    branches on joint types the model does not have fold away; DQADR(i) / ACT_OF(i), the qpos address of hinge / slide dof
    i and its joint actuator (-1: none), in closed form where the model's layout allows it (c_dqadr / c_act otherwise).
    -DDK_FOREST_SPEC=0 reads all of them from the tables (the generic build, for bisection; the same bits)."""
    jt = {int(mujoco.mjtJoint.mjJNT_FREE): JFREE, int(mujoco.mjtJoint.mjJNT_HINGE): JHINGE,
          int(mujoco.mjtJoint.mjJNT_SLIDE): JSLIDE}
    kind = [None] + [jt.get(int(m.jnt_type[m.body_jntadr[b]])) if m.body_jntnum[b] == 1 else None
                     for b in range(1, m.nbody)]
    free = [b for b in range(1, m.nbody) if kind[b] == JFREE]
    slide = [b for b in range(1, m.nbody) if kind[b] == JSLIDE]
    fd = sorted(int(m.jnt_dofadr[m.body_jntadr[b]]) for b in free)
    dq = {int(m.jnt_dofadr[j]): int(m.jnt_qposadr[j]) for j in range(m.njnt) if int(m.jnt_type[j]) != 0}
    dqadr, free_dof = "(c_dqadr[i])", ""
    if len(fd) <= 3 and all(q == i + sum(i >= f + 6 for f in fd) for i, q in dq.items()):
        dqadr = "((i)" + "".join(f" + ((i) >= {f + 6})" for f in fd) + ")"
        pred = " || ".join(f"((i) >= {f} && (i) < {f + 6})" for f in fd) or "0"
        free_dof = f"#define JT_FREE_DOF(i) ({pred})  // (with the closed-form DQADR only)\n"
    act = {}
    from nablaengine.components.actuators import muscle
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and not muscle.is_general(m, a):
            act[int(m.jnt_dofadr[m.actuator_trnid[a, 0]])] = a
    act_of = "(c_act[i])"
    if act:
        d0, a0, n = min(act), act[min(act)], len(act)
        if sorted(act) == list(range(d0, d0 + n)) and all(act[d] == d - d0 + a0 for d in act):
            hi = "" if d0 + n == m.nv else f" && (i) < {d0 + n}"
            act_of = f"((i) >= {d0}{hi} ? (i) - {d0 - a0} : -1)" if d0 or hi else f"((i) - {d0 - a0})"
    else:
        act_of = "(-1)"
    return f"""#ifndef DK_FOREST_SPEC
#define DK_FOREST_SPEC 1  // the model's joint types and dof maps at compile time (source.joint_header); 0: the tables
#endif
#if DK_FOREST_SPEC
#define JT_FREE_B(b) {_body_set(free)}
#define JT_SLIDE_B(b) {_body_set(slide)}
#define JT_OF(b) (JT_FREE_B(b) ? JFREE : JT_SLIDE_B(b) ? JSLIDE : JHINGE)
#define DQADR(i) {dqadr}
{free_dof}#define ACT_OF(i) {act_of}
#else
#define JT_OF(b) (c_jtype[b])
#define DQADR(i) (c_dqadr[i])
#define ACT_OF(i) (c_act[i])
#endif
"""


def header(m, maxd, wpb):
    return f"""
#include <cuda_runtime.h>
#define NB {m.nbody}
#define NQ {m.nq}
#define NV {m.nv}
#define NU {m.nu}
#define MAXD {maxd}
#define WPB {wpb}
#define NTRI (NV * (NV + 1) / 2)
#define NCH {child_width(m)}
#define TRI(i, j) ((i) * ((i) + 1) / 2 + (j))  // packed lower triangle, j <= i
""" + tree_header(m) + r"""
#ifndef DKC
#define DKC __device__  // where the model arrays live: global memory (L1-cached), as lanes index them by pair, body or
                       // dof (divergent addresses serialize in __constant__ memory); -DDKC=__constant__ for comparison
#endif
DKC int c_parent[NB], c_depth[NB], c_qadr[NB], c_dadr[NB], c_nchild[NB], c_child[NB * NCH], c_nanc[NB],
    c_anc[NB * 12];
DKC float c_pos[NB * 3], c_quat[NB * 4], c_axis[NB * 3], c_ipos[NB * 3], c_iquat[NB * 4], c_mass[NB],
    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];
DKC int c_jtype[NB], c_root[NB], c_act[NV], c_dqadr[NV];  // the forest's (CONST_LAYOUT)
DKC float c_kq[NV], c_afrc[NV], c_ctrlr[NV * 2], c_damp[NV], c_gcomp[NB];
#define JFREE 0
#define JHINGE 1
#define JSLIDE 2
""" + joint_header(m)


from nablaengine.engine.assembly.cuda_shared import MATH_DEVICE as _MATH_DEVICE

from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

DEVICE = (
    _MATH_DEVICE + "\n" + _cu.section("source.cuh", "fwd_body")
    + _rb.body_force_device(gravcomp=True) + "\n" + _rb.ACCUMULATE_DEVICE + "\n"
    + _cu.section("source.cuh", "torques")
    + _rb.BODY_INERTIA_DEVICE + "\n"
    + _cu.section("source.cuh", "dof_motion")
    + _rb.BODY_IPOS_DEVICE + "\n" + _linalg.CHOL_WARP_REG_COMPACT + "\n"
    + _linalg.chol_bcast_device(forest=True) + "\n"
    + _cu.section("source.cuh", "cholesky")
    + _linalg.CHOL_SOLVE_WARP
)
