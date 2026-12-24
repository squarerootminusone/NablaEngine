"""Rule tables for the forest engine scope ('forest')."""
import traceback

import mujoco
import numpy as np

from .types import (
    FOREST_CONDIM, FOREST_TYPES, GEOM_CODE, J, T, CapabilityReport, Finding, _children, _jsonable, _name,
    collision_geoms, filter_pairs,
)


def _check_structure(ctx, add):
    m, nb, nv, parent, children, load, FOREST = (ctx[k] for k in ("m", "nb", "nv", "parent", "children", "load", "FOREST"))
    body = lambda b: _name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    add("T1", nb <= 128, "at most 128 bodies, the world included (bodies l, l + 32, l + 64, l + 96 on lane l; beyond 32: "
        "forest_engine.nb64, beyond 64: forest_engine.nb128)", nb)
    nch = max((len(c) for c in children[1:]), default=0)
    add("T2", nch <= 16, "at most 16 children per body (c_child; checked to 12 on handplay's soft stress ball)", nch)
    add("H4", nv <= 128, "nv <= 128 (dofs l, l + 32, l + 64, l + 96 on lane l; beyond 64: forest_engine.nv128)", nv)
    bad = {}
    for b in range(1, nb):
        if m.body_jntnum[b] != 1:
            bad[body(b)] = f"{int(m.body_jntnum[b])} joints"
            continue
        j = int(m.body_jntadr[b])
        jt = int(m.jnt_type[j])
        if jt not in (int(J.mjJNT_FREE), int(J.mjJNT_HINGE), int(J.mjJNT_SLIDE)):
            bad[body(b)] = mujoco.mjtJoint(jt).name
        elif jt == int(J.mjJNT_FREE) and parent[b] != 0:
            bad[body(b)] = "a free joint below the tree root"
        elif jt == int(J.mjJNT_FREE) and m.jnt_stiffness[j] != 0:
            bad[body(b)] = "a free-joint spring"
        elif jt != int(J.mjJNT_FREE) and np.any(m.jnt_pos[j]):
            bad[body(b)] = "joint anchor off the body origin"
        elif jt != int(J.mjJNT_FREE) and m.qpos0[m.jnt_qposadr[j]] != 0:
            bad[body(b)] = "joint ref != 0 (the engine's angle is qpos)"
    add("T3", not bad, "every body has exactly one joint: a free joint (tree roots only, no spring) or a hinge / slide "
        "at the body origin with ref 0 (no welded, multi-joint or ball bodies)", dict(list(bad.items())[:8]))

    def nanc(b):
        k, n = parent[b], 0
        while k >= 1:
            if m.body_jntnum[k] == 1 and m.jnt_type[m.body_jntadr[k]] != J.mjJNT_FREE:
                n += 1
            k = parent[k]
        return n
    na_max = max((nanc(b) for b in range(1, nb)), default=0)
    _src = load("nablaengine.forest_engine", FOREST, "source")
    add("T4", na_max <= _src.MAX_ANC, f"at most {_src.MAX_ANC} hinge / slide ancestors per body (c_anc)", na_max)


def _check_actuators(ctx, add):
    m, com_body, load, FOREST = ctx["m"], ctx["com_body"], ctx["load"], ctx["FOREST"]
    bad, seen = [], set()
    _ten = load("nablaengine.forest_engine.features", FOREST, "tendon")
    tbad_act = {n for n, why in _ten.check_actuators(m)}
    _mus = load("nablaengine.forest_engine.features", FOREST, "muscle")
    general = _mus.general(m)
    gbad = _mus.check(m) if general else []
    for a in range(int(m.nu)):
        if a in general:
            continue
        j = int(m.actuator_trnid[a, 0])
        affine = int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
        if m.actuator_trntype[a] == T.mjTRN_TENDON:
            aname = _name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            if aname in tbad_act:
                bad.append(aname)
            continue
        joint = m.actuator_trntype[a] == T.mjTRN_JOINT and 0 <= j < m.njnt
        dof = int(m.jnt_dofadr[j]) if joint else -1
        ok = (joint and int(m.jnt_type[j]) in (int(J.mjJNT_HINGE), int(J.mjJNT_SLIDE)) and dof not in seen
              and m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE
              and m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
              and (affine or int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_NONE))
              and (not affine or m.actuator_biasprm[a, 0] == 0.0)
              and m.actuator_gear[a, 0] == 1.0 and not np.any(m.actuator_gear[a, 1:])
              and (not m.actuator_forcelimited[a] or m.actuator_forcerange[a, 0] == -m.actuator_forcerange[a, 1]))
        seen.add(dof)
        if not ok:
            bad.append(_name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a))
    add("T5", not bad, "actuators without activation dynamics or muscle curves: a joint transmission on a hinge or "
        "slide, at most one per dof, or a tendon transmission (fixed: with a support dof free of joint actuators, unless "
        "the model has spatial tendons or general actuators; spatial: forest_engine.spatial); fixed gain, affine "
        "(biasprm[0] = 0) or no bias, gear 1, symmetric forcerange (force = kp ctrl - kq q - kv qdot, q the joint "
        "position or the tendon length); no tendon actfrcrange", dict(bad=bad[:8]))
    add("T12", not gbad, "general actuators (activation dynamics or MuJoCo's muscle: forest_engine.muscle): dyntype "
        "none / integrator / filter / filterexact / muscle (one activation each), gain fixed / affine / muscle, bias "
        "none / affine / muscle, on a hinge / slide joint or a tendon, gear on its first component; with implicitfast "
        "no velocity-dependent gain (the muscle's FV); their tendons' and joints' actfrcrange as T5",
        dict(n=len(general), bad=[f"{n}: {why}" for n, why in gbad[:4]]))
    asym = [_name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)
            if m.jnt_actfrclimited[j] and m.jnt_actfrcrange[j, 0] != -m.jnt_actfrcrange[j, 1]]
    add("H12", not asym, "symmetric actuator force ranges (jnt_actfrcrange)", asym[:8])
    add("T6", not np.asarray(m.jnt_actgravcomp).any(), "gravity compensation as a passive force only (no "
        "actuatorgravcomp)", int(np.asarray(m.jnt_actgravcomp).sum()))
    if com_body is not None:
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body)
        add("H13", tid >= 1, f"the COM-offset body {com_body!r} exists", tid)


def _check_contacts(ctx, add):
    m, nb, nv, foot_pairs, load, FOREST = (ctx[k] for k in ("m", "nb", "nv", "foot_pairs", "load", "FOREST"))
    cg = collision_geoms(m)
    tnames = sorted({mujoco.mjtGeom(int(m.geom_type[g])).name for g in cg})
    types = {GEOM_CODE.get(int(m.geom_type[g]), -1) for g in cg}
    add("T7", types <= FOREST_TYPES, "contact pair geoms are planes, spheres, capsules, ellipsoids, cylinders, boxes "
        "or meshes (convex hulls); a heightfield: nablaengine.terrain (Terrain.from_model, TerrainConfig: sphere, capsule "
        "and box geoms against it), or envs.convert.to_engine(drop_types=(mjGEOM_HFIELD,)) where its pairs are "
        "decoration (e.g. a flat heightfield under the floor plane)", tnames)
    fp = filter_pairs(m)
    add("H15", not fp, "no contype / conaffinity contacts (the engine generates only the explicit pairs; "
        "nablaengine.envs.convert.to_engine turns them into pairs)",
        dict(n=len(fp), first=[(_name(m, mujoco.mjtObj.mjOBJ_GEOM, a), _name(m, mujoco.mjtObj.mjOBJ_GEOM, b))
                               for a, b in fp[:4]]))
    cdbad = [f"{_name(m, mujoco.mjtObj.mjOBJ_PAIR, p)}: {int(m.pair_dim[p])}" for p in range(m.npair)
             if int(m.pair_dim[p]) not in FOREST_CONDIM]
    add("H17", not cdbad, "pair condim 1, 3 or 4 (the forest engine has no rolling friction: condim 6 would run as "
        "condim 3; nablaengine.envs.convert.to_engine(condim6_to=3) converts it explicitly)",
        dict(n=len(cdbad), pairs=cdbad[:8]))
    mgbad = load("nablaengine.forest_engine.features", FOREST, "margin").problems(m)
    add("T10", not mgbad, "no pair adhesion; contact margins / gaps >= 0 on pair types the forest engine collides "
        "(forest_engine.margin, forest_engine.margin_convex: not two pairs of the same geoms with different margins, "
        "no box-box margin on a G1-class model)", dict(n=len(mgbad), pairs=mgbad[:8]))
    if m.npair and not types - FOREST_TYPES and nb <= 128 and nv <= 128:
        ksup = int(load("nablaengine.forest_engine", FOREST, "step").max_support(m))
        add("T11", ksup <= 32, "a contact pair's Jacobian support (the dofs on exactly one of its two bodies' "
            "chains) at most 32 dofs (KDOF: one lane per support dof)", ksup)
    fps = [int(p) for p in np.asarray(foot_pairs).ravel()] if foot_pairs is not None else []
    ctx["fps"] = fps
    if foot_pairs is not None:
        add("H30", set(fps) <= set(range(m.npair)), "the friction (foot) pairs are contact pair indices",
            dict(n=len(fps), outside=sorted(set(fps) - set(range(m.npair)))[:8]))


def _check_options_and_constraints(ctx, add):
    m, load, FOREST = ctx["m"], ctx["load"], ctx["FOREST"]
    medium = dict(density=float(m.opt.density), viscosity=float(m.opt.viscosity), wind=[float(x) for x in m.opt.wind])
    add("H22", m.opt.density == 0 and m.opt.viscosity == 0 and not np.any(m.opt.wind),
        "no fluid forces (opt density, viscosity, wind 0)", medium)
    add("T8", int(m.opt.integrator) in (int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST),
                                        int(mujoco.mjtIntegrator.mjINT_EULER)),
        "implicitfast or Euler integrator", mujoco.mjtIntegrator(int(m.opt.integrator)).name)
    add("H24a", m.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON, "Newton solver",
        mujoco.mjtSolver(int(m.opt.solver)).name)
    nsbad = load("nablaengine.forest_engine.features", FOREST, "noslip").problems(m)
    add("T9", not nsbad and m.opt.disableactuator == 0, "no disabled actuator groups; noslip (opt.noslip_iterations "
        "> 0) only where forest_engine.noslip takes it (pyramidal or elliptic cone up to condim 4, joint and connect "
        "equalities within one tree, no tendon constraint rows, at most 63 bodies and 128 dofs, islands on)",
        dict(noslip_iterations=int(m.opt.noslip_iterations), disableactuator=int(m.opt.disableactuator), noslip=nsbad[:4]))
    tendon = load("nablaengine.forest_engine.features", FOREST, "tendon")
    tbad = tendon.check(m)
    spatial = [t for t, why in tbad if why.startswith("spatial")]
    add("H25", not spatial and m.nmocap == 0 and m.nflex == 0 and m.nplugin == 0,
        "no mocap bodies, flexes or plugins; spatial tendons (site paths, pulleys, sphere / cylinder wrapping with side "
        "sites: forest_engine.spatial) with a Jacobian support of at most 32 dofs, path bodies with one joint each, "
        "no armature (fixed tendons: H25t; equality constraints: H25e)",
        dict(spatial_tendons=spatial[:8], nmocap=int(m.nmocap), nflex=int(m.nflex), nplugin=int(m.nplugin)))
    add("H25t", not [b for b in tbad if not b[1].startswith("spatial")],
        "tendons: fixed ones over hinge / slide joints with length0 0 (joint refs folded by the converter); limits (at most "
        f"{tendon.MAX_LIMITED} limited tendons, margin >= 0), stiffness with "
        "its deadband, damping, armature, tendon equalities; no tendon frictionloss (forest_engine.tendon; tendon "
        "actuators: T5)", dict(ntendon=int(m.ntendon), bad=[b for b in tbad if not b[1].startswith("spatial")][:8]))
    eqbad = load("nablaengine.forest_engine.features", FOREST, "equality").check(m)
    add("H25e", not eqbad, "equality constraints: joint equalities (mjEQ_JOINT) between hinge / slide joints with ref 0, "
        "connect equalities (mjEQ_CONNECT, body or site objects, active at build, at most 32 dofs on their chains) and "
        "tendon equalities on fixed tendons (mjEQ_TENDON, active at build) "
        "(forest_engine.equality, forest_engine.tendon; no weld or flex equalities yet)",
        dict(neq=int(m.neq), bad=eqbad[:8]))
    srbad = load("nablaengine.forest_engine.features", FOREST, "solref").problems(m)
    add("T13", not srbad, "solref in MuJoCo's standard (time constant, damping ratio: both > 0) or direct (-stiffness, "
        "-damping: both <= 0) form on every row the engine builds (contact pairs, joint limits, frictionloss rows, "
        "equalities, tendon limits; forest_engine.solref), not mixed (MuJoCo replaces a mixed solref by the default, "
        "MuJoCo Warp reads each entry on its own); refsafe on (or every time constant >= 2 h); no contact override "
        "(mjENBL_OVERRIDE)", dict(n=len(srbad), bad=srbad[:8]))
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        from nablaengine.engine_common import elliptic as _ell
        ell_ok, ell_why = _ell.supported(m)
        add("T14", ell_ok, "elliptic cone: condim 1, 3 or 4 pairs, isotropic sliding friction, no solreffriction "
            "(forest_engine.elliptic: the friction rows take the pair's solref)", ell_why)


def _check_pack(ctx, add):
    if any(f.status == "error" for f in ctx["out"]):
        return
    adjoint = ctx["load"]("nablaengine.forest_engine", ctx["FOREST"], "adjoint")
    try:
        adjoint.engine_constants(ctx["m"], ctx["fps"], ctx["com_body"])
        add("T0", True, "the forest engine's constant packing accepts the model")
    except AssertionError as e:
        tb = traceback.extract_tb(e.__traceback__)[-1]
        add("T0", False, "the forest engine's constant packing accepts the model",
            str(e) or f"{tb.name}: {tb.line}")


FOREST_RULES = (
    _check_structure,
    _check_actuators,
    _check_contacts,
    _check_options_and_constraints,
    _check_pack,
)


def check_forest(m, foot_pairs=None, com_body=None):
    """The forest engine's CapabilityReport of model m (scope 'forest')."""
    from nablaengine._optional import FOREST, load
    out = []

    def add(code, ok, what, value=None, status="error"):
        out.append(Finding(code, "ok" if ok else status, what, _jsonable(value), ("forest",), True))

    parent, children = _children(m)
    ctx = dict(m=m, nb=int(m.nbody), nv=int(m.nv), parent=parent, children=children, foot_pairs=foot_pairs,
               com_body=com_body, load=load, FOREST=FOREST, out=out)
    for rule in FOREST_RULES:
        rule(ctx, add)
    return CapabilityReport("forest", out)
