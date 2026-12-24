"""Rule tables for the G1/tree engine scopes ('forward', 'engine', 'kinematics')."""
import mujoco
import numpy as np

from nablaengine.model import fields as F

from .types import (
    ADJOINT_TYPES, CONTACTS_PER_PAIR, CTRLSPEC_OK, D, DISABLE_NOOP, DISABLE_OK, DISABLE_OK_NO_BOX, DISPATCHED, E,
    ENABLE_OK, FORWARD_TYPES, G, GEOM_CODE, J, T, CapabilityReport, Finding, _bits, _children, _jsonable, _mask,
    _name, _pair_codes, collision_geoms, filter_pairs,
)


def _check_structure(ctx, add):
    m, nb, nv, parent, children = ctx["m"], ctx["nb"], ctx["nv"], ctx["parent"], ctx["children"]
    hinge = [j for j in range(m.njnt) if m.jnt_type[j] == J.mjJNT_HINGE]
    add("H1", nb <= 63, "error", "at most 63 bodies (bodies l and l + 32 on lane l beyond 32: model_hooks.py; 64-bit "
        "ancestor masks)", nb, ("forward", "kinematics"))
    add("H2", nb <= 63, "error", "at most 63 bodies in the adjoint (lane 31's second body slot carries a root rotation "
        "dof)", nb, ("adjoint",))
    add("H3", nv >= 7, "error", "nv >= 7 (a free root and at least one hinge)", nv)
    add("H4", nv <= 64, "error", "nv <= 64 (two rows per lane)", nv)
    add("H5", 33 <= nv <= 35, "warn", "33 <= nv <= 35: the tuned CHOL_BCAST / NEWTON_REUSE / blocked triangular solve "
        "(else the register Cholesky fallback: untested on a corpus, slower)", nv, ("forward", "adjoint"))
    free1 = nb > 1 and m.body_jntnum[1] == 1 and m.jnt_type[m.body_jntadr[1]] == J.mjJNT_FREE
    one_tree = nb > 1 and all(int(m.body_rootid[b]) == 1 for b in range(1, nb))
    add("H6", free1 and children[0] == [1] and one_tree, "error",
        "body 1 has the only joint of its body, a free joint, and is the world's only child (one tree)",
        dict(world_children=children[0], body1_free=bool(free1)), ("forward", "kinematics"))
    bad7 = [b for b in range(2, nb) if not (m.body_jntnum[b] == 1 and m.body_jntadr[b] >= 0
                                            and m.jnt_type[m.body_jntadr[b]] == J.mjJNT_HINGE
                                            and not np.any(m.jnt_pos[m.body_jntadr[b]]))]
    ctx["bad7"] = bad7
    add("H7", not bad7, "error", "every body after the root has one hinge at its origin (no welded, multi-joint, ball "
        "or slide bodies, no hinge anchor offset)", [_name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in bad7[:8]],
        ("forward", "kinematics"))
    order = nb > 2 and m.body_dofadr[1] == 0 and m.body_dofnum[1] == 6 and all(
        m.body_dofnum[b] == 1 and m.body_dofadr[b] == b + int(m.body_dofadr[2]) - 2 for b in range(2, nb))
    add("H7b", bool(order), "error", "dofs in body order: the root's 0-5, then body b's hinge at b + const "
        "(adjoint.header's ADJ_HINGE_DOF0)", None, ("adjoint",))
    q0 = [j for j in hinge if m.qpos0[m.jnt_qposadr[j]] != 0]
    add("H8", not q0, "error", "hinge qpos0 = 0 (the engine uses qpos as the angle, MuJoCo qpos - qpos0)",
        {_name(m, mujoco.mjtObj.mjOBJ_JOINT, j): float(m.qpos0[m.jnt_qposadr[j]]) for j in q0[:8]},
        ("forward", "kinematics"))
    nch = max((len(c) for c in children[1:]), default=0)
    ctx["nch"] = nch
    add("H9", nch <= 8, "error", "at most 8 children per body (c_child; model_hooks.py beyond 3)", nch)

    def nanc(b):
        k, n = parent[b], 0
        while k >= 2:
            n, k = n + 1, parent[k]
        return n
    add("H10", max((nanc(b) for b in range(2, nb)), default=0) <= 12, "error",
        "at most 12 hinge ancestors per body (c_anc)", max((nanc(b) for b in range(2, nb)), default=0))


def _check_actuators(ctx, add):
    m, nv, nu, com_body = ctx["m"], ctx["nv"], ctx["nu"], ctx["com_body"]
    bad11 = []
    for a in range(int(m.nactuator)):
        j = int(m.actuator_trnid[a, 0])
        ok = (m.actuator_trntype[a] == T.mjTRN_JOINT and 0 <= j < m.njnt and m.jnt_type[j] == J.mjJNT_HINGE
              and m.jnt_dofadr[j] == 6 + a and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
              and m.actuator_gear[a, 0] == 1.0 and not np.any(m.actuator_gear[a, 1:])
              and m.actuator_gainprm[a, 0] == -m.actuator_biasprm[a, 1] and not m.actuator_forcelimited[a]
              and m.actuator_ctrladr[a] == a and m.actuator_ctrlnum[a] == 1 and m.actuator_outadr[a] == a
              and m.actuator_outnum[a] == 1)
        if not ok:
            bad11.append(_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a))
    add("H11a", nu == m.nactuator == m.nout == nv - 6 and not bad11, "error",
        "one position servo per hinge in joint order (actuator a on dof 6 + a, one control and force each), joint "
        "transmission, affine bias, gear 1, gainprm[0] = -biasprm[1], not force-limited",
        dict(nu=nu, nactuator=int(m.nactuator), hinges=nv - 6, bad=bad11[:8]))
    vel = [_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(int(m.nactuator))
           if m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
           and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE and m.actuator_gainprm[a, 0] != 0
           and m.actuator_biasprm[a, 1] == 0 and m.actuator_biasprm[a, 2] == -m.actuator_gainprm[a, 0]]
    add("H11v", not vel, "error", "no velocity servos (MuJoCo <velocity>: gainprm[0] = kv, biasprm = (0, 0, -kv)): "
        "the tree engine simulates position servos only; the forest engine simulates velocity servos, route the model "
        "there with nablaengine.engines.prefer_forest(m) before init (docs/engines.md)", dict(velocity=vel[:8]))
    gt = [_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(int(m.nactuator))
          if m.actuator_gaintype[a] != mujoco.mjtGain.mjGAIN_FIXED or m.actuator_dyntype[a] != mujoco.mjtDyn.mjDYN_NONE
          or m.actuator_biasprm[a, 0] != 0 or np.any(m.actuator_biasprm[a, 3:]) or np.any(m.actuator_gainprm[a, 1:])
          or int(m.actuator_ctrlspec[a]) not in CTRLSPEC_OK]
    add("H11b", not gt and m.na == 0, "error", "fixed gain with one position input (ctrlspec 0 or mjINPUT_POS), no "
        "activation dynamics (na 0), bias (0, -kp, -kv) only", dict(bad=gt[:8], na=int(m.na)))
    clamped = int(np.asarray(m.actuator_ctrllimited).sum()) if not (m.opt.disableflags & int(D.mjDSBL_CLAMPCTRL)) else 0
    add("H11c", clamped == 0, "info", "ctrl is not clamped to ctrlrange by the engine (MuJoCo and MuJoCo Warp clamp "
        "it; the interface's documented semantics)", dict(ctrllimited=clamped))
    asym = [_name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
            if m.jnt_actfrclimited[j] and m.jnt_actfrcrange[j, 0] != -m.jnt_actfrcrange[j, 1]]
    add("H12", not asym, "error", "symmetric actuator force ranges (jnt_actfrcrange)", asym[:8])
    if com_body is not None:
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body)
        add("H13", tid >= 1, "error", f"the COM-offset body {com_body!r} exists", tid)


def _check_contacts(ctx, add):
    m, nv = ctx["m"], ctx["nv"]
    cg = collision_geoms(m)
    types = {GEOM_CODE.get(int(m.geom_type[g]), -1) for g in cg}
    tnames = sorted({mujoco.mjtGeom(int(m.geom_type[g])).name for g in cg})
    ctx["cg"], ctx["types"] = cg, types
    add("H14a", types <= FORWARD_TYPES, "error", "contact pair geoms are planes, spheres, capsules, boxes, cylinders or "
        "meshes", tnames)
    planes_off_world = [g for g in cg if m.geom_type[g] == G.mjGEOM_PLANE and m.geom_bodyid[g] != 0]
    box_ok = all(_pair_codes(m, p)[0] in (0, 1, 2) or _pair_codes(m, p) in ((3, 3), (3, 5), (3, 6))
                 for p in range(m.npair) if 3 in _pair_codes(m, p))
    cyl_ok = all(_pair_codes(m, p) in ((0, 5), (1, 5), (2, 5), (5, 5), (3, 5), (5, 6)) for p in range(m.npair)
                 if 5 in _pair_codes(m, p))
    add("H14b", types - {3, 5, 6} <= ADJOINT_TYPES and (3 not in types or box_ok) and (5 not in types or cyl_ok)
        and not planes_off_world, "error",
        "contact pair geoms are planes (on the world body), spheres or capsules in the adjoint, boxes in pairs "
        "with planes, spheres, capsules or boxes (model_hooks.py), cylinders (g1_engine.cylinder, cylccd) and meshes "
        "(g1_engine.mesh, cylccd)", dict(types=tnames, planes_off_world=planes_off_world[:4]), ("adjoint",))
    combos = sorted({_pair_codes(m, p) for p in range(m.npair)} - DISPATCHED)
    add("H14c", not combos, "error", "every pair's type combination is one the forward collides (not plane-plane)",
        combos)
    d_it, d_tol = F.option_default("ccd_iterations"), F.option_default("ccd_tolerance")
    boxbox = sum(1 for p in range(m.npair) if _pair_codes(m, p) == (3, 3))
    add("H14d", not boxbox or (m.opt.ccd_iterations >= d_it and m.opt.ccd_tolerance <= d_tol), "error",
        f"box-box pairs: native CCD at least as converged as MuJoCo's default (ccd_iterations >= {d_it}, ccd_tolerance "
        f"<= {d_tol:g}), whose converged contact the forward computes",
        dict(boxbox_pairs=boxbox, ccd_iterations=int(m.opt.ccd_iterations), ccd_tolerance=float(m.opt.ccd_tolerance)))
    fp = filter_pairs(m)
    add("H15", not fp, "error", "no contype / conaffinity contacts (the engine generates only the explicit pairs)",
        dict(n=len(fp), first=[(_name(m, mujoco.mjtObj.mjOBJ_GEOM, a), _name(m, mujoco.mjtObj.mjOBJ_GEOM, b))
                               for a, b in fp[:4]]))
    mg = [p for p in range(m.npair) if m.pair_margin[p] or m.pair_gap[p]
          or m.pair_friction[p, 0] != m.pair_friction[p, 1]]
    add("H16", not mg, "error", "pair margin = gap = 0 and friction[0] = friction[1]",
        [_name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in mg[:8]])
    cd = sorted({int(x) for x in m.pair_dim} - {1, 3, 4})
    add("H17", not cd, "error", "pair condim 1, 3 or 4 (others would be simulated as frictionless)", cd)
    from nablaengine.engine_common import elliptic as _ell
    ell_ok = _ell.applies(m) and _ell.supported(m)[0]
    add("H18", m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL or ell_ok, "error",
        "pyramidal friction cone, or elliptic with condim 1 / 3 pairs, isotropic sliding friction and no "
        "solreffriction (g1_engine.elliptic: forward and adjoint)",
        mujoco.mjtCone(int(m.opt.cone)).name + ("" if not _ell.applies(m) or ell_ok else f" ({_ell.supported(m)[1]})"))
    neg = dict(pairs=int((m.pair_solref <= 0).any(axis=1).sum()), joints=int((m.jnt_solref[1:] <= 0).any(axis=1).sum()),
               dofs=int((m.dof_solref <= 0).any(axis=1).sum()))
    add("H19", not any(neg.values()), "error", "solref in the standard form, both entries > 0 (time constant, damping "
        "ratio; a direct, non-positive stiffness or damping entry is unsupported)", neg)
    lim_free = [j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] != J.mjJNT_HINGE]
    uni = (m.njnt < 2 or ((m.jnt_solref[1:] == m.jnt_solref[1]).all() and (m.jnt_solimp[1:] == m.jnt_solimp[1]).all()))
    dof_uni = nv == 0 or ((m.dof_solref == m.dof_solref[0]).all() and (m.dof_solimp == m.dof_solimp[0]).all())
    add("H20", bool(uni and not m.jnt_margin.any() and dof_uni and not lim_free), "error",
        "one solref / solimp for every joint limit and every dof, jnt_margin 0, only hinge limits",
        dict(limited_non_hinge=lim_free[:4]))
    add("U10", not (m.dof_frictionloss > 0).any(), "warn", "no frictionloss rows (the tree engine's adjoint of them, "
        "g1_engine/model_hooks.py, is not checked against finite differences; the forest engine's is, with per-dof "
        "solreffriction / solimpfriction: scripts/forest/floss_check.py, docs/engines.md)",
        int((m.dof_frictionloss > 0).sum()), ("adjoint",))


def _check_options_and_capacity(ctx, add):
    m, nb, parent, cg, types = ctx["m"], ctx["nb"], ctx["parent"], ctx["cg"], ctx["types"]
    step, foot_pairs = ctx["step"], ctx["foot_pairs"]
    medium = dict(density=float(m.opt.density), viscosity=float(m.opt.viscosity), wind=[float(x) for x in m.opt.wind])
    add("H22", m.opt.density == 0 and m.opt.viscosity == 0 and not np.any(m.opt.wind), "error",
        "no fluid forces (opt density, viscosity, wind 0)", medium)
    add("H23", m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST, "error", "implicitfast integrator",
        mujoco.mjtIntegrator(int(m.opt.integrator)).name)
    add("H24a", m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON, "error", "Newton solver",
        mujoco.mjtSolver(int(m.opt.solver)).name)
    has_box = any(m.geom_type[g] == G.mjGEOM_BOX for g in cg)
    noop = DISABLE_NOOP + ((D.mjDSBL_FRICTIONLOSS,) if not (m.dof_frictionloss > 0).any() else ()) + (
        (D.mjDSBL_LIMIT,) if not np.asarray(m.jnt_limited).any() else ())
    dis = int(m.opt.disableflags) & ~_mask(DISABLE_OK + noop + (() if has_box else DISABLE_OK_NO_BOX))
    en = int(m.opt.enableflags) & ~_mask(ENABLE_OK)
    add("H24b", dis == 0 and en == 0 and m.opt.noslip_iterations == 0 and m.opt.disableactuator == 0, "error",
        "no disable / enable flags that change the physics, noslip off (the forest engine has the noslip pass: "
        "nablaengine.engines.prefer_forest), no disabled actuator groups",
        dict(disable=_bits(dis, D), enable=_bits(en, E), noslip_iterations=int(m.opt.noslip_iterations),
             disableactuator=int(m.opt.disableactuator)))
    add("H25", m.ntendon == 0 and m.neq == 0 and m.nmocap == 0 and m.nflex == 0 and m.nplugin == 0, "error",
        "no tendons, equality constraints, mocap bodies, flexes or plugins",
        dict(ntendon=int(m.ntendon), neq=int(m.neq), nmocap=int(m.nmocap), nflex=int(m.nflex),
             nplugin=int(m.nplugin)), ("forward", "kinematics"))
    gen = types <= FORWARD_TYPES and not ctx["bad7"] and nb > 1
    kdof = step.max_support(m) if m.npair and gen else 0
    maxcon = step.maxcon(m)
    npset = len(step.pair_param_sets(m)[0])
    ctx.update(gen=gen, kdof=kdof, maxcon=maxcon)
    add("H26a", len(cg) <= 255 and npset <= 255 and kdof <= 32 and maxcon <= 64 and m.npair < 65536, "error",
        "<= 255 collision geoms and parameter sets (the pair word), KDOF <= 32, MAXCON <= 64",
        dict(ngeomc=len(cg), param_sets=npset, kdof=kdof, maxcon=maxcon))
    add("H26b", m.npair < 65536, "error", "fewer than 65536 contact pairs (the tape's pair index: 9 bits below 512 "
        "pairs, 16 bits from there, g1_engine.step.capacity_hooks)", int(m.npair), ("adjoint",))
    if foot_pairs is not None:
        fps = [int(p) for p in np.asarray(foot_pairs).ravel()]
        add("H30", set(fps) <= set(range(m.npair)), "error", "the friction (foot) pairs are contact pair indices",
            dict(n=len(fps), outside=sorted(set(fps) - set(range(m.npair)))[:8]))
    sub = np.array(m.body_mass, np.float64)
    for b in range(nb - 1, 0, -1):
        sub[parent[b]] += sub[b]
    add("H31", not np.any(m.body_pos[0]) and np.array_equal(m.body_quat[0], [1.0, 0.0, 0.0, 0.0])
        and m.body_mass[0] == 0 and (nb < 2 or sub[1:].min() >= mujoco.mjMINVAL), "error",
        "kinematics outputs: the world body at the origin and massless, every subtree mass >= mjMINVAL", None,
        ("kinematics",))


def _check_usage_and_fields(ctx, add):
    m, nv, nch, gen, kdof, maxcon = ctx["m"], ctx["nv"], ctx["nch"], ctx["gen"], ctx["kdof"], ctx["maxcon"]
    step, foot_pairs = ctx["step"], ctx["foot_pairs"]
    add("U8", nv >= 32, "warn", "nv >= 32 (the G1's; below, the solves' spare lanes repeat the last row: model_hooks.py, "
        "untested on a held-out corpus)", nv)
    add("U9", nch <= 3, "warn", "at most 3 children per body (the G1's; beyond, model_hooks.py widens c_child: untested "
        "on a held-out corpus)", nch)
    add("U1", not (33 <= nv <= 34), "warn", "CHOL_BCAST's tail of nv - 32 rows: only the G1's 3-row tail (nv 35) ran on "
        "a corpus", nv, ("forward", "adjoint"))
    add("U2", not gen or kdof == 16, "warn", "KDOF = 16 (the G1's): otherwise DK_JV_VEC's 128-bit con_jv loads are off and the "
        "scalar path, never run on a corpus, is used", kdof)
    add("U3", maxcon == 64, "warn", "MAXCON 64 in the adjoint (npair > 64; the adjoint never ran with MAXCON 32)",
        maxcon, ("adjoint",))
    worst = 0
    dr = ([int(p) for p in np.asarray(foot_pairs).ravel()] if foot_pairs is not None
          else [p for p in range(m.npair) if 0 in _pair_codes(m, p)])
    for p in dr:
        if 0 <= p < m.npair:
            worst += CONTACTS_PER_PAIR.get(_pair_codes(m, p), 1)
    add("U4", worst <= maxcon, "warn", "the friction (foot) pairs' worst-case contacts fit MAXCON (else contacts are "
        "dropped and the world flagged while standing)", dict(worst_case=worst, maxcon=maxcon))
    floor = step.floor_geom(m) if gen else None
    add("U5", floor is None or floor >= 0 or not m.npair, "warn", "one plane among the collision geoms (FLOOR_G; else "
        "the general plane path, untested on a corpus)", floor)
    add("U6", bool(step.dof_body_root6(m)), "warn", "bodies and dofs in the same order (DOF_BODY_ROOT6; else the general "
        "support mask, untested on a corpus)", bool(step.dof_body_root6(m)))
    pw = sorted({float(np.float32(x)) for x in list(m.pair_solimp[:, 4]) + list(m.jnt_solimp[1:, 4])})
    add("U7", bool(step.solimp_pow2(m)) and len(pw) <= 1, "warn", "every solimp power 2 (SOLIMP_POW2, ADJ_SOLIMP_POWER; "
        "else the general power paths, untested on a corpus)", pw, ("forward", "adjoint"))
    add("I1", True, "info", "the timestep (baked into the constants)", float(m.opt.timestep))

    defaults = F.default_rows()
    kind_obj = dict(body=mujoco.mjtObj.mjOBJ_BODY, jnt=mujoco.mjtObj.mjOBJ_JOINT, dof=None,
                    geom=mujoco.mjtObj.mjOBJ_GEOM, pair=mujoco.mjtObj.mjOBJ_PAIR, actuator=mujoco.mjtObj.mjOBJ_ACTUATOR)
    for name in F.default_fields():
        f = F.FIELDS[name]
        bad = F.non_default(m, name, defaults)
        if bad:
            obj = kind_obj[name.split("_", 1)[0]]
            rows = [(_name(m, obj, i) if obj is not None else int(i)) for i in bad[:6]]
            add(f.code, False, "error", f"{name} at its default ({f.note})", dict(rows=len(bad), first=rows))
    unknown = F.unclassified(m)
    add("F0", not unknown, "error", "every MjModel field is classified (nablaengine.model.fields; a MuJoCo version "
        "with new fields needs their classification)", unknown[:8], ("forward", "adjoint", "kinematics"))


TREE_RULES = (
    _check_structure,
    _check_actuators,
    _check_contacts,
    _check_options_and_capacity,
    _check_usage_and_fields,
)


def check_tree(m, foot_pairs, com_body, scope, want):
    from nablaengine.g1_engine import step
    out = []

    def add(code, ok, status, what, value=None, scopes=("forward",)):
        out.append(Finding(code, "ok" if ok else status, what, _jsonable(value), tuple(scopes),
                           bool(want & set(scopes))))

    parent, children = _children(m)
    ctx = dict(m=m, nb=int(m.nbody), nv=int(m.nv), nu=int(m.nu), parent=parent, children=children,
               foot_pairs=foot_pairs, com_body=com_body, step=step)
    for rule in TREE_RULES:
        rule(ctx, add)
    return CapabilityReport(scope, out)
