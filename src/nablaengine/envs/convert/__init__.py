"""MJCF models as the engine takes them (nablaengine.envs): the same physics in the structure the forest engine needs.

Package layout:
- rewrite.py:  XML/MjSpec rewriting helpers (body splitting, ref zeroing, pair mixing, connect sites/invweights)
- validate.py: sensor retargeting and post-conversion MuJoCo parity checks
- __init__.py: Converted dataclass and to_engine() entry point
"""
import copy
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .mocap import mocap_to_free
from .rewrite import (
    J, TINY, _connect_invweights, _connect_sites, _inline_includes, _is_general,
    _keep_bounded_inertia, _margin_ok, _name_all, _split_bodies, _zero_refs, mixed,
)
from .validate import (
    D, _check_equalities, _check_general_actuators, _check_sensors, _check_tendons, _retarget_sensors,
)


@dataclass
class Converted:
    model: mujoco.MjModel
    original: mujoco.MjModel
    xml: str
    body_map: np.ndarray
    notes: list = field(default_factory=list)
    fused: dict = field(default_factory=dict)
    geom_invweight: np.ndarray = None


def _rewrite_actuators_and_pairs(spec, m0, pairs, params, gname, condim6_to, notes):
    assert len(spec.actuators) == m0.nu
    for aid, a in enumerate(spec.actuators):
        if _is_general(m0, aid):
            a.lengthrange = list(map(float, m0.actuator_lengthrange[aid]))
            for prm, typ in (("gainprm", int(m0.actuator_gaintype[aid]) == int(mujoco.mjtGain.mjGAIN_MUSCLE)),
                             ("biasprm", int(m0.actuator_biastype[aid]) == int(mujoco.mjtBias.mjBIAS_MUSCLE))):
                p = np.array(getattr(a, prm), float)
                if typ and p[2] < 0:
                    p[2] = p[3] / max(1e-15, float(m0.actuator_acc0[aid]))
                    setattr(a, prm, list(p))
            continue
        g = float(a.gear[0])
        assert not np.any(a.gear[1:]), f"actuator {a.name}: gear {list(a.gear)}"
        assert a.trntype in (mujoco.mjtTrn.mjTRN_JOINT, mujoco.mjtTrn.mjTRN_TENDON) \
            and a.dyntype == mujoco.mjtDyn.mjDYN_NONE, f"actuator {a.name}: joint / tendon transmission, no dynamics"
        assert a.gaintype == mujoco.mjtGain.mjGAIN_FIXED, f"actuator {a.name}: fixed gain only"
        if g != 1.0:
            a.gainprm[0] *= g
            a.biasprm[0] *= g
            a.biasprm[1] *= g * g
            a.biasprm[2] *= g * g
            a.forcerange = np.sort(np.asarray(a.forcerange) * g)
            a.gear = [1.0, 0, 0, 0, 0, 0]
    from nablaengine.components.tendons import spatial as _sp
    for t in spec.tendons:
        tid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_TENDON, t.name)
        if tid >= 0 and _sp.is_spatial(m0, tid):
            t.springlength = list(map(float, m0.tendon_lengthspring[tid]))
    for g in spec.geoms:
        g.contype = g.conaffinity = 0
    for p in spec.pairs:
        spec.delete(p)
    for e in spec.excludes:
        spec.delete(e)
    c6 = []
    for i, ((g1, g2), (condim, fr, solref, solimp, margin, gap)) in enumerate(zip(pairs, params)):
        if int(m0.geom_type[g1]) > int(m0.geom_type[g2]):
            g1, g2 = g2, g1
        if condim == 6 and condim6_to is not None:
            c6.append(f"{gname[g1]}-{gname[g2]}")
            condim = condim6_to
        if (margin or gap) and not _margin_ok(m0, g1, g2, margin, gap):
            if margin:
                notes.append(f"pair {gname[g1]}-{gname[g2]}: margin {margin} / gap {gap} -> 0 (the forest engine has "
                             "no margin on this pair type: forest_engine.margin)")
            margin = gap = 0.0
        spec.add_pair(name=f"p{i}_{gname[g1]}__{gname[g2]}", geomname1=gname[g1], geomname2=gname[g2], condim=condim,
                      friction=fr, solref=solref, solimp=solimp, margin=margin, gap=gap)
    if c6:
        lost = "rolling friction" if condim6_to == 4 else "rolling and torsional friction"
        notes.append(f"condim 6 -> {condim6_to} (condim6_to={condim6_to}: {lost} dropped) on "
                     f"{len(c6)} pairs: {', '.join(c6[:8])}{' ...' if len(c6) > 8 else ''}")
        warnings.warn(f"nablaengine.envs.convert: condim6_to={condim6_to}: {len(c6)} condim-6 contact pairs converted "
                      f"to condim {condim6_to} ({lost} dropped: not the source's dynamics)",
                      RuntimeWarning, stacklevel=3)


def _fold_options(spec, m0, dis, keep, cone, notes):
    o = spec.option
    if dis & D.mjDSBL_CONSTRAINT or dis & D.mjDSBL_LIMIT:
        for j in list(spec.joints) + list(spec.tendons):
            j.limited = mujoco.mjtLimited.mjLIMITED_FALSE
    if dis & D.mjDSBL_CONSTRAINT or dis & D.mjDSBL_FRICTIONLOSS:
        for j in list(spec.joints) + list(spec.tendons):
            j.frictionloss = 0.0
    for j in spec.joints:
        if j.margin:
            jid = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, j.name)
            if m0.jnt_limited[jid] and not dis & (D.mjDSBL_CONSTRAINT | D.mjDSBL_LIMIT):
                notes.append(f"joint {j.name}: limit margin {j.margin} -> 0")
            j.margin = 0.0
    if dis & D.mjDSBL_GRAVITY:
        o.gravity = [0.0, 0.0, 0.0]
    if dis & D.mjDSBL_SPRING:
        for j in list(spec.joints) + list(spec.tendons):
            j.stiffness = 0.0
    if dis & D.mjDSBL_DAMPER:
        for j in list(spec.joints) + list(spec.tendons):
            j.damping = 0.0
    if dis & D.mjDSBL_CONSTRAINT or dis & D.mjDSBL_EQUALITY:
        for e in list(spec.equalities):
            spec.delete(e)
    folded = (D.mjDSBL_CONTACT | D.mjDSBL_CONSTRAINT | D.mjDSBL_GRAVITY | D.mjDSBL_LIMIT | D.mjDSBL_FRICTIONLOSS
              | D.mjDSBL_SPRING | D.mjDSBL_DAMPER | D.mjDSBL_EQUALITY)
    o.disableflags = dis & ~int(folded)
    o.enableflags = int(o.enableflags) & ~int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    I = mujoco.mjtIntegrator
    if "integrator" not in keep and int(o.integrator) not in (int(I.mjINT_EULER), int(I.mjINT_IMPLICITFAST)):
        notes.append(f"integrator {I(int(o.integrator)).name} -> mjINT_EULER")
        o.integrator = I.mjINT_EULER
    if int(o.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC) and spec.pairs and cone == "pyramidal":
        notes.append("cone elliptic -> pyramidal (cone='pyramidal')")
        o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL


def to_engine(xml, assets=None, keep=(), drop_types=(), cone="source", invweight="geom", condim6_to=None):
    """Converted (module docstring) of the MJCF text xml (assets: MuJoCo's assets dict for its includes / files);
    drop_types: geom types (mujoco.mjtGeom) whose contact pairs are left out (listed in notes; for pairs the caller
    knows never touch, e.g. decorations); cone: "source" (the source's friction cone where the engine covers it) or
    "pyramidal". invweight: the fused bodies' contact softness, "geom" (the default; where bodies were fused: the
    source's value of each geom's body, per geom, in the custom numeric nablaengine.model.invweight.NUMERIC that the
    engines read) or "converted" (MuJoCo's fusestatic values). condim6_to: None (default) keeps condim-6 pairs
    (rolling friction); 4 converts them to condim 4 (torsional friction kept), 3 to condim 3, with a RuntimeWarning."""
    if condim6_to not in (None, 3, 4):
        raise ValueError(f"condim6_to={condim6_to!r}: None, 3 or 4")
    if cone not in ("source", "pyramidal"):
        raise ValueError(f"cone={cone!r}: 'source' or 'pyramidal'")
    if invweight not in ("converted", "geom"):
        raise ValueError(f"invweight={invweight!r}: 'converted' or 'geom'")
    from nablaengine.model.capability import filter_pairs
    assets = dict(assets or {})
    root = _name_all(_inline_includes(ET.fromstring(xml), assets))
    named = ET.tostring(root, encoding="unicode")
    m0 = mujoco.MjModel.from_xml_string(named, assets)
    dis = int(m0.opt.disableflags)
    no_contact = bool(dis & (D.mjDSBL_CONTACT | D.mjDSBL_CONSTRAINT))
    pairs = [] if no_contact else filter_pairs(m0)
    if not no_contact:
        pairs += [(int(a), int(b)) for a, b in zip(m0.pair_geom1, m0.pair_geom2)]
    params = [mixed(m0, a, b) for a, b in pairs[:len(pairs) - m0.npair]]
    params += [(int(m0.pair_dim[p]), list(m0.pair_friction[p]), list(m0.pair_solref[p]), list(m0.pair_solimp[p]),
                float(m0.pair_margin[p]), float(m0.pair_gap[p])) for p in range(m0.npair)]
    gname = [m0.geom(g).name for g in range(m0.ngeom)]
    wid = np.asarray(m0.body_weldid)
    static = lambda g: wid[m0.geom_bodyid[g]] == 0 or m0.body_mocapid[wid[m0.geom_bodyid[g]]] >= 0
    keep_s = [i for i, (a, b) in enumerate(pairs) if not (static(a) and static(b))]
    if len(keep_s) < len(pairs):
        pairs, params = [pairs[i] for i in keep_s], [params[i] for i in keep_s]
    dropped = [(a, b) for a, b in pairs if {int(m0.geom_type[a]), int(m0.geom_type[b])} & {int(x) for x in drop_types}]
    if dropped:
        keep_i = [i for i, pr in enumerate(pairs) if pr not in dropped]
        pairs, params = [pairs[i] for i in keep_i], [params[i] for i in keep_i]

    root = _zero_refs(_split_bodies(_connect_sites(copy.deepcopy(root), m0, notes0 := []), m0), m0)
    comp = root.find("compiler")
    if comp is not None and comp.get("inertiafromgeom") == "true":
        assert next(root.iter("inertial"), None) is None or all(
            b.get("name", "").count("__") for b in root.iter("body") if b.find("inertial") is not None)
        comp.set("inertiafromgeom", "auto")
    for c in root.iter("contact"):
        for p in list(c):
            if p.tag == "pair":
                c.remove(p)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"), assets=assets)
    notes = [f"contact pairs left out: {', '.join(gname[a] + '-' + gname[b] for a, b in dropped)}"] if dropped else []
    notes += notes0
    _rewrite_actuators_and_pairs(spec, m0, pairs, params, gname, condim6_to, notes)
    _fold_options(spec, m0, dis, keep, cone, notes)

    mocap = [b.name for b in spec.bodies[1:] if b.mocap]
    for b in spec.bodies[1:]:
        if b.mocap:
            b.mocap = False
    if mocap:
        notes.append(f"mocap bodies frozen at their model pose (static, fused into their parents): {mocap} (the "
                     "source's dynamics while mocap_pos / mocap_quat stay at the body pose; the engine has no mocap "
                     "input; mocap_to_free first: poses in qpos)")
    if spec.compiler.boundmass > 0 or spec.compiler.boundinertia > 0:
        _keep_bounded_inertia(spec, m0)
    static_b = [b.name for b in spec.bodies[1:] if not b.joints and b.name]
    from nablaengine.model import gravcomp as _gc
    gmix = _gc.mixed(m0, static_b) if static_b else {}
    for r, (mem, gce) in gmix.items():
        for b in mem:
            spec.body(m0.body(b).name).gravcomp = gce
    sens = _retarget_sensors(spec, m0, set(static_b), notes) if static_b else None
    if static_b:
        spec.compiler.fusestatic = True
        notes.append(f"static bodies fused into their parents: {static_b} (their geoms and sites stay, on the parent)")
    m = spec.compile()
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC) and m.npair:
        from nablaengine.contact.friction import elliptic
        ok, why = elliptic.supported(m)
        if not ok:
            notes.append(f"cone elliptic -> pyramidal ({why})")
            spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
            m = spec.compile()
    if gmix:
        field_gc = _gc.offset_field(m0, m, gmix)
        nb = m.nbody
        spec.add_numeric(name=_gc.NUMERIC, size=field_gc.size, data=list(map(float, field_gc.ravel())))
        m = spec.compile()
        assert m.nbody == nb
        for r, (mem, gce) in gmix.items():
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, m0.body(r).name)
            notes.append(f"gravcomp of {m0.body(r).name} with its fused bodies "
                         f"{[m0.body(k).name for k in mem[1:]]} ({[float(m0.body_gravcomp[k]) for k in mem]}): "
                         f"{gce:.6g} at the source's point, offset {np.round(field_gc[b], 6).tolist()} from the COM "
                         f"(custom numeric {_gc.NUMERIC}; the engine reads it, MuJoCo C / MuJoCo Warp apply the force "
                         "at the COM)")

    fused = {}
    for name in static_b:
        b0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, name)
        par = int(m0.body_parentid[b0])
        while par and m0.body(par).name in static_b:
            par = int(m0.body_parentid[par])
        pname = m0.body(par).name
        fused[name] = (pname, m0.body_invweight0[b0].copy(), m0.body_invweight0[par].copy())
        new = m.body_invweight0[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pname)] if par else None
        if par and not np.allclose(new, m0.body_invweight0[b0], rtol=1e-9, atol=0.0):
            notes.append(f"contact softness of {name}'s geoms: body_invweight0 {m0.body_invweight0[b0, 0]:.4g} -> "
                         f"{new[0]:.4g} (now {pname}'s, whose own was {m0.body_invweight0[par, 0]:.4g}; translational)")

    ginvw = None
    if fused and invweight == "geom":
        from nablaengine.model import invweight as _iw
        filled = _iw.fill(m0, m)
        if filled is not None:
            field_iw, ginvw = filled
            _iw.add(spec, field_iw)
            ngeom = m.ngeom
            names_before = [m.geom(g).name for g in range(m.ngeom)]
            m = spec.compile()
            assert m.ngeom == ngeom and [m.geom(g).name for g in range(m.ngeom)] == names_before
            assert np.array_equal(_iw.geom_values(m), ginvw)
            touched = set(fused) | {v[0] for v in fused.values()}
            other = sorted({m.body(int(m.geom_bodyid[g])).name for g in np.nonzero(field_iw >= 0)[0]
                            if m.geom_bodyid[g]} - touched)
            notes.append(f"invweight='geom': the source's body_invweight0 per geom (custom numeric {_iw.NUMERIC}) for "
                         f"the geoms of {sorted(touched)}" + (f" and of {other} (values changed by fusing)" if other else "")
                         + "; the engines read it, MuJoCo C / MuJoCo Warp do not")

    if invweight == "geom" and _connect_invweights(m0, m, spec):
        nb = m.nbody
        m = spec.compile()
        assert m.nbody == nb
        notes.append("connect / weld equalities on fused bodies: the source's invweights (custom numeric "
                     "nablaengine_eq_invweight; the engine reads it, MuJoCo C / MuJoCo Warp do not)")

    names = lambda mm, obj, n: [mujoco.mj_id2name(mm, obj, i) for i in range(n)]
    assert names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt) == names(m0, mujoco.mjtObj.mjOBJ_JOINT, m0.njnt)
    assert (m.nq, m.nv, m.nu) == (m0.nq, m0.nv, m0.nu)
    assert names(m, mujoco.mjtObj.mjOBJ_ACTUATOR, m.nu) == names(m0, mujoco.mjtObj.mjOBJ_ACTUATOR, m0.nu)
    body_map = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, m0.body(b).name) if b else 0
                         for b in range(m0.nbody)])
    if m.neq:
        _check_equalities(m0, m, notes)
    if m.ntendon:
        _check_tendons(m0, m, notes)
    if any(_is_general(m0, a) for a in range(m0.nu)):
        _check_general_actuators(m0, m)
    if sens and sens[1]:
        _check_sensors(m0, m, *sens)
    return Converted(m, m0, spec.to_xml(), body_map, notes, fused, ginvw)


__all__ = ("Converted", "D", "J", "TINY", "mixed", "mocap_to_free", "to_engine")
