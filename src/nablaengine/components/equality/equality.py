"""Equality constraints in the forest engine: joint equalities (mjEQ_JOINT), connect equalities (mjEQ_CONNECT) and
welds (mjEQ_WELD: two row triples of the connect tables, translation and rotation), forward rows and their adjoint."""
import mujoco
import numpy as np
from nablaengine.codegen.text import cuh as _cuh
from nablaengine.codegen.text import patch as _patch
_cu = _cuh.here(__file__)


def _f32(x):
    return repr(float(np.float32(x))) + "f"


def disabled(m):
    """The model's DisableBit flags remove every equality row (EQUALITY or CONSTRAINT)."""
    D = mujoco.mjtDisableBit
    return bool(int(m.opt.disableflags) & (int(D.mjDSBL_EQUALITY) | int(D.mjDSBL_CONSTRAINT)))


def check(m):
    """[(eq name or index, reason)] of the equalities the forest engine does not support (empty: all supported)."""
    bad = []
    J = mujoco.mjtJoint
    for e in range(m.neq):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, e) or str(e)
        t = int(m.eq_type[e])
        if t in _TRIPLES:
            bad += [(name, why) for why in _check_connect(m, e)]
            continue
        if t == int(mujoco.mjtEq.mjEQ_TENDON):
            from nablaengine.components.tendons import fixed as tendon
            bad += [(name, why) for why in tendon.check_eq(m, e)]
            continue
        if t != int(mujoco.mjtEq.mjEQ_JOINT):
            bad.append((name, mujoco.mjtEq(t).name))
            continue
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        for j in (j1, j2):
            if j < 0:
                continue
            if int(m.jnt_type[j]) not in (int(J.mjJNT_HINGE), int(J.mjJNT_SLIDE)):
                bad.append((name, "a joint other than hinge / slide"))
            elif m.qpos0[m.jnt_qposadr[j]] != 0:
                bad.append((name, "joint ref != 0"))
        if j1 == j2:
            bad.append((name, "joint1 == joint2"))
    return bad


_TRIPLES = {int(mujoco.mjtEq.mjEQ_CONNECT): 1, int(mujoco.mjtEq.mjEQ_WELD): 2}  # row triples per equality


def is_weld(m, e):
    return int(m.eq_type[e]) == int(mujoco.mjtEq.mjEQ_WELD)


def _connect_bodies(m, e):
    """(body 1, body 2, the anchor in each body's frame) of connect or weld e."""
    if int(m.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE):
        s1, s2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        return (int(m.site_bodyid[s1]), int(m.site_bodyid[s2]), np.array(m.site_pos[s1], float),
                np.array(m.site_pos[s2], float))
    first, second = (slice(3, 6), slice(0, 3)) if is_weld(m, e) else (slice(0, 3), slice(3, 6))
    return (int(m.eq_obj1id[e]), max(int(m.eq_obj2id[e]), 0), np.array(m.eq_data[e, first], float),
            np.array(m.eq_data[e, second], float))


def _weld_quats(m, e):
    """The constant rotations of weld e's frames in body 1 and body 2 (8,): the sites' quats, or relpose and none."""
    if int(m.eq_objtype[e]) == int(mujoco.mjtObj.mjOBJ_SITE):
        q = [np.array(m.site_quat[int(s)], float) for s in (m.eq_obj1id[e], m.eq_obj2id[e])]
    else:
        q = [np.array(m.eq_data[e, 6:10], float), np.array([1.0, 0.0, 0.0, 0.0])]
    return np.concatenate([x / np.linalg.norm(x) for x in q])


from nablaengine.model.topology import chain_dofs as _chain_dofs


def _check_connect(m, e):
    why, kind = [], "weld" if is_weld(m, e) else "connect"
    if int(m.eq_objtype[e]) not in (int(mujoco.mjtObj.mjOBJ_BODY), int(mujoco.mjtObj.mjOBJ_XBODY),
                                    int(mujoco.mjtObj.mjOBJ_SITE)):
        return [f"{kind}: objects other than bodies / sites"]
    if not m.eq_active0[e]:
        why.append(f"{kind} inactive at build (eq_active0 = 0)")
    b1, b2, _, _ = _connect_bodies(m, e)
    if b1 == b2:
        why.append(f"{kind}: both objects on one body")
    nd = len(set(_chain_dofs(m, b1)) | set(_chain_dofs(m, b2)))
    if nd > 32:
        why.append(f"{kind}: {nd} dofs on its chains (at most 32)")
    return why


def rows(m):
    """The active joint equalities that get rows, in equality order: [(eq index, d1, d2 (-1: none), polycoef (5,),
    solref (2,), solimp (5,))] (none for a model whose flags disable equalities)."""
    if m.neq == 0 or disabled(m):
        return []
    out = []
    for e in range(m.neq):
        if not m.eq_active0[e] or int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT):
            continue
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        out.append((e, int(m.jnt_dofadr[j1]), int(m.jnt_dofadr[j2]) if j2 >= 0 else -1, np.array(m.eq_data[e, :5]),
                    np.array(m.eq_solref[e]), np.array(m.eq_solimp[e])))
    return out


INVW_NUMERIC = "nablaengine_eq_invweight"
INVW_ROT_NUMERIC = "nablaengine_eq_invweight_rot"


def _invw_override(m, numeric=INVW_NUMERIC):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, numeric)
    if i < 0:
        return None
    adr, n = int(m.numeric_adr[i]), int(m.numeric_size[i])
    if n != m.neq:
        raise ValueError(f"custom numeric {numeric}: size {n}, the model has {m.neq} equalities")
    return np.array(m.numeric_data[adr:adr + n], np.float64)


def connect_invweight(m, e, rot=0):
    """Connect or weld e's invweight: body_invweight0[b1, rot] + body_invweight0[b2, rot] (MuJoCo C: the bodies
    themselves, also for a site's body; rot 1: a weld's rotation rows), or the value of the custom numeric INVW_NUMERIC
    (rotation: INVW_ROT_NUMERIC)."""
    ov = _invw_override(m, INVW_ROT_NUMERIC if rot else INVW_NUMERIC)
    if ov is not None and ov[e] >= 0:
        return float(ov[e])
    b1, b2, _, _ = _connect_bodies(m, e)
    return float(m.body_invweight0[b1, rot] + m.body_invweight0[b2, rot])


def connects(m):
    """The row triples of the connect and weld equalities, in equality order: one per connect, two per weld (none for a model whose flags disable equalities):
    [dict(e, b1, b2, a1, a2, solref, solimp, invw, dofs (the support: both chains' dofs, ascending), side (bit 0: on
    chain 1, bit 1: on chain 2), par (support index of each dof's parent dof, -1: none), tw (support index of the twist
    whose cross product gives dS/dt: the parent's, a free root's rotations the root's last dof; -1: dS/dt = 0), k1, k2
    (support index of the twist of body 1 / 2: its last dof; -1: the world), weld (0: a connect, 1: a weld's translation,
    2: its rotation), rq (a weld: _weld_quats), ts (its torquescale))]."""
    if m.neq == 0 or disabled(m):
        return []
    out = []
    for e in range(m.neq):
        if not m.eq_active0[e] or int(m.eq_type[e]) not in _TRIPLES:
            continue
        b1, b2, a1, a2 = _connect_bodies(m, e)
        c1, c2 = set(_chain_dofs(m, b1)), set(_chain_dofs(m, b2))
        dofs = sorted(c1 | c2)
        pos = {d: k for k, d in enumerate(dofs)}
        par, tw, side = [], [], []
        for d in dofs:
            p = int(m.dof_parentid[d])
            par.append(pos[p] if p >= 0 else -1)
            side.append(int(d in c1) | 2 * int(d in c2))
            b = int(m.dof_bodyid[d])
            if int(m.jnt_type[m.dof_jntid[d]]) == int(mujoco.mjtJoint.mjJNT_FREE):
                t = d - int(m.body_dofadr[b])
                tw.append(-1 if t < 3 else pos[int(m.body_dofadr[b]) + 5])
            else:
                tw.append(par[-1])
        last = lambda b: pos[int(m.body_dofadr[b]) + int(m.body_dofnum[b]) - 1] if b > 0 else -1
        row = dict(e=e, b1=b1, b2=b2, a1=a1, a2=a2, solref=np.array(m.eq_solref[e]), solimp=np.array(m.eq_solimp[e]),
                   invw=connect_invweight(m, e), dofs=dofs, side=side, par=par, tw=tw, k1=last(b1), k2=last(b2), weld=0,
                   rq=np.array([1.0, 0, 0, 0] * 2), ts=1.0)
        if is_weld(m, e):
            row.update(weld=1, rq=_weld_quats(m, e), ts=float(m.eq_data[e, 10]))
            out += [row, dict(row, weld=2, invw=connect_invweight(m, e, rot=1))]
        else:
            out.append(row)
    return out


def nrows(m):
    """The equality rows of the model: 1 per joint equality, 3 per connect, 6 per weld."""
    return len(rows(m)) + 3 * len(connects(m))


def applies(m):
    """Whether the model has equality rows (then apply() switches them on)."""
    return bool(rows(m)) or bool(connects(m))


def linear(m):
    """Every row's J is constant: polycoef c2 = c3 = c4 = 0 (or no joint2)."""
    return all(d2 < 0 or not np.any(c[2:]) for _, _, d2, c, _, _ in rows(m))


def solimp_powers(m):
    """The equality rows' solimp powers (float32 values), for step.solimp_pow2 / adjoint.solimp_powers."""
    out = [float(np.float32(si[4])) for *_, si in rows(m)] + [float(np.float32(c["solimp"][4])) for c in connects(m)]
    if m.ntendon:
        from nablaengine.components.tendons import fixed as tendon
        out += tendon.solimp_powers(m)
    return out


def header(m):
    rs = rows(m)
    n = len(rs)
    poly = [x for r in rs for x in r[3]]
    sref = [x for r in rs for x in r[4]]
    simp = [x for r in rs for x in r[5]]
    return (f"#define NEQR {n}  // joint equality rows (forest_engine.equality), after the dof rows\n"
            f"#define NEQJ {n}\n"
            f"#define EQ_LINEAR {int(linear(m))}  // every equality's polycoef is linear: J constant\n"
            f"__device__ const int c_eqd1[{n}] = {{{', '.join(str(r[1]) for r in rs)}}};  // joint1's dof\n"
            f"__device__ const int c_eqd2[{n}] = {{{', '.join(str(r[2]) for r in rs)}}};  // joint2's dof (-1: none)\n"
            f"__device__ const float c_eqpoly[{5 * n}] = {{{', '.join(map(_f32, poly))}}};  // polycoef\n"
            f"__device__ const float c_eqsolref[{2 * n}] = {{{', '.join(map(_f32, sref))}}};\n"
            f"__device__ const float c_eqsolimp[{5 * n}] = {{{', '.join(map(_f32, simp))}}};\n")


def _ints(xs):
    return ", ".join(str(int(x)) for x in xs) or "0"


def _floats(xs):
    return ", ".join(map(_f32, xs)) or "0.f"


def header_connect(m, extra_rows=0):
    """header() of a model with connect equalities: the joint tables (at least one entry) and the connect tables (a
    tendon build, forest_engine.tendon: also without connects, every table at least one entry; extra_rows: its tendon
    equality rows, the last NEQR rows)."""
    rs, cs = rows(m), connects(m)
    nj, nc = len(rs), len(cs)
    kc = max((len(c["dofs"]) for c in cs), default=1)
    n1 = max(nj, 1)
    c1 = max(nc, 1)

    def pad(c, key, fill):
        return list(c[key]) + [fill] * (kc - len(c[key]))

    ecpos = []
    for c in cs:
        where = {d: k for k, d in enumerate(c["dofs"])}
        ecpos += [where.get(i, -1) for i in range(m.nv)]
    if not cs:
        ecpos = [-1] * m.nv
    tab = lambda typ, name, n, vals, note="": (f"__device__ const {typ} {name}[{n}] = {{{vals}}};"
                                               + (f"  // {note}" if note else "") + "\n")
    return (f"#define NEQR {nj + 3 * nc + extra_rows}  // equality rows (forest_engine.equality) after the dof rows: "
            + ("joint, connect, tendon\n" if extra_rows else "joint, connect\n") +
            f"#define NEQJ {nj}  // joint equality rows (kind 5)\n"
            f"#define NEQC {nc}  // connect equalities (3 rows each, kind 6)\n"
            f"#define KEQC {kc}  // the largest connect support (dofs)\n"
            f"#define EQ_LINEAR {int(linear(m))}  // every equality's polycoef is linear: J constant\n"
            + tab("int", "c_eqd1", n1, _ints(r[1] for r in rs), "joint1's dof")
            + tab("int", "c_eqd2", n1, _ints(r[2] for r in rs), "joint2's dof (-1: none)")
            + tab("float", "c_eqpoly", 5 * n1, _floats(x for r in rs for x in r[3]), "polycoef")
            + tab("float", "c_eqsolref", 2 * n1, _floats(x for r in rs for x in r[4]))
            + tab("float", "c_eqsolimp", 5 * n1, _floats(x for r in rs for x in r[5]))
            + tab("int", "c_ecnd", c1, _ints(len(c["dofs"]) for c in cs), "connect: support size")
            + tab("unsigned char", "c_ecdof", c1 * kc, _ints(x for c in cs for x in pad(c, "dofs", 0)),
                  "its dofs, ascending")
            + tab("unsigned char", "c_ecside", c1 * kc, _ints(x for c in cs for x in pad(c, "side", 0)),
                  "bit 0: on chain 1, bit 1: on chain 2")
            + tab("signed char", "c_ecpar", c1 * kc, _ints(x for c in cs for x in pad(c, "par", -1)),
                  "the parent dof's support index (-1: none)")
            + tab("signed char", "c_ectw", c1 * kc, _ints(x for c in cs for x in pad(c, "tw", -1)),
                  "the twist of dS/dt (-1: dS/dt = 0)")
            + tab("signed char", "c_ecpos", c1 * m.nv, _ints(ecpos), "support index of dof i (-1: none)")
            + tab("int", "c_ecb", 2 * c1, _ints(x for c in cs for x in (c["b1"], c["b2"])), "bodies 1, 2 (0: world)")
            + tab("signed char", "c_eck", 2 * c1, _ints(x for c in cs for x in (c["k1"], c["k2"])),
                  "their twists' support index (-1: the world)")
            + tab("float", "c_ecanc", 6 * c1, _floats(x for c in cs for x in list(c["a1"]) + list(c["a2"])),
                  "anchors in the bodies' frames")
            + tab("float", "c_ecinvw", c1, _floats(c["invw"] for c in cs))
            + tab("float", "c_ecsolref", 2 * c1, _floats(x for c in cs for x in c["solref"]))
            + tab("float", "c_ecsolimp", 5 * c1, _floats(x for c in cs for x in c["solimp"]))
            + ("" if not any(c["weld"] for c in cs) else
               tab("int", "c_ecw", c1, _ints(c["weld"] for c in cs), "0 connect, 1 a weld's translation, 2 its rotation")
               + tab("float", "c_ecrq", 8 * c1, _floats(x for c in cs for x in c["rq"]),
                     "the weld frames' constant rotations in bodies 1, 2")
               + tab("float", "c_ects", c1, _floats(c["ts"] for c in cs), "torquescale")))


DEVICE = _cu.section("equality.cuh", "dev")
ADJ_DEVICE = _cu.section("equality.cuh", "adj")


def _subtree_table(m):
    """The adjoint's table c_ecsub: per connect and support dof k, bit q set when dof q's body moves with dof k (its
    body or a descendant)."""
    cs = connects(m)
    kc = max((len(c["dofs"]) for c in cs), default=1)
    sub = []
    for c in cs:
        for d in c["dofs"]:
            bk = int(m.dof_bodyid[d])
            mask = 0
            for q, dq in enumerate(c["dofs"]):
                b = int(m.dof_bodyid[dq])
                while b > 0 and b != bk:
                    b = int(m.body_parentid[b])
                mask |= (b == bk) << q
            sub.append(mask)
        sub += [0] * (kc - len(c["dofs"]))
    return (f"__device__ const unsigned c_ecsub[{max(len(cs), 1) * kc}] = {{{', '.join(f'{x}u' for x in sub) or '0u'}}};  "
            "// connect, support dof k: the support dofs whose bodies move with dof k\n")


def adj_device(m, connect):
    """The equality rows' adjoint (adj_equality), with the connect rows' replay if connect."""
    from nablaengine.contact.ccd.dual import DUAL_DEVICE
    return (DUAL_DEVICE + _subtree_table(m) if connect else "") + ADJ_DEVICE


def check_rows(m, max_rows_total, extra=0):
    """Raise ValueError unless the dof rows and the equality rows (and extra: a tendon build's tendon rows at most,
    forest_engine.tendon) fit the row capacity (they are never dropped)."""
    ndof = int((m.dof_frictionloss > 0).sum()) + int(sum(
        1 for j in range(m.njnt) if m.jnt_limited[j] and int(m.jnt_type[j]) in (2, 3)))
    neq = nrows(m) + extra
    reserve = 64 if m.nv <= 32 else max_rows_total
    if ndof + neq > min(reserve, max_rows_total):
        raise ValueError(f"equality rows: {ndof} dof rows + {neq} equality rows exceed the row reserve "
                         f"min({reserve}, max_rows={max_rows_total}) (forest_engine.equality)")
    if (connects(m) or extra) and neq + 1 > max_rows_total:
        raise ValueError(f"equality rows: max_rows={max_rows_total} leaves no row beyond the {neq} equality rows")


def row_lines(src):
    """How often src computes a contact's first row: in adj_contacts, and in cy_pool's pre pass where it has one."""
    return 2 if "void cyp_pre(" in src else 1


def enable(src, m, connect, extra_rows=0):
    """src with the equality rows switched on: FEAT_EQUALITY, connect: also FEAT_CONNECT (a tendon build always, with
    extra_rows tendon equality rows), the model's tables, the device code and the adjoint."""
    src = _patch.feature(src, "EQUALITY")
    if connect:
        src = _patch.feature(src, "CONNECT")
        if any(c["weld"] for c in connects(m)):
            src = _patch.feature(src, "WELD")
    src = _patch.slot(src, "equality_tables", header_connect(m, extra_rows) if connect else header(m))
    src = _patch.slot(src, "equality_dev", DEVICE)
    src = _patch.slot(src, "equality_adj", adj_device(m, connect))
    # (a text edit: other passes copy this line, so it stays one line without #if)
    return _patch.sub(src, "nlim + c + ", "nlim + NEQR + c + ", n=row_lines(src), what="the adjoint's contact row offset")


def apply(src, m, nefc_rows):
    """src (adjoint.cuda_source's unit, after model_hooks and elliptic) with the equality rows of a model that has
    them, else src unchanged. nefc_rows: the build's row capacity (step.nefc)."""
    from nablaengine.components.tendons import fixed as tendon
    if tendon.applies(m):
        return tendon.apply(src, m, nefc_rows)
    if not applies(m):
        return src
    bad = check(m)
    if bad:
        raise ValueError(f"equality constraints the forest engine does not support: {bad[:4]}")
    check_rows(m, nefc_rows)
    return enable(src, m, bool(connects(m)))
