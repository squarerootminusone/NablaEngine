"""Build layout, capacity, contact-spec, and tape-word helpers for nablaengine.sources."""
import re

import mujoco

from nablaengine import config, engines


def _tag(v):
    return f"dk_kv{v[0]}_n{v[1]}"


def _tree_chol_info(E, m):
    return None if E.forest else E.step.tree_chol_stages(m)


def adj_stage_default(E):
    """The engine E's (engines.modules) default DK_ADJ_STAGE: its adjoint text's #define."""
    hit = re.search(r"#ifndef DK_ADJ_STAGE\n#define DK_ADJ_STAGE (\d)", E.adjoint.ADJ_DEVICE)
    return int(hit.group(1))


def adj_stage(E, m=None):
    """The adjoint stage a build of engine E gets (info["adj_stage"]): $DK_ADJ_STAGE, else the engine's default
    (adj_stage_default; docs/configuration.md). auto: on the forest engine 2 where model m has no contact pair between
    two moving bodies (this part then differentiates every contact: bitwise the tree factor's gradients), else 3; the G1
    engine's default."""
    v = (config.env.get("DK_ADJ_STAGE") or "").strip()
    if v == "auto":
        if E.forest and m is not None:
            from nablaengine._optional import FOREST, load
            return load("nablaengine.forest_engine", FOREST, "adjoint").auto_stage(m)
        return adj_stage_default(E)
    if v and v not in ("1", "2", "3"):
        raise ValueError(f"DK_ADJ_STAGE={v!r}: 1, 2, 3 or auto")
    return int(v) if v else adj_stage_default(E)


def com_layout(m, terrain=None, params=None):
    """{name: (offset, width)} of the com input's words per world (info["com_layout"]; their sum is
    info["com_words"]): com_offset (0, 3), the COM offset of the COM-offset body (info["com_body"]; none on the forest
    engine by default, the words are then read and ignored); then the engine's extras: fixtures (the forest engine:
    7 words per fixture group, translation and quaternion relative to the exported placement) or objects (a terrain
    build's object slots, nablaengine.terrain); then each per-world parameter field (params.<field>,
    nablaengine.params)."""
    out, o = {"com_offset": (0, 3)}, 3
    if engines.is_forest(m):
        from nablaengine._optional import FOREST, load
        fstep = load("nablaengine.forest_engine", FOREST, "step")
        nfix = fstep.com_words(m) - 3
        if nfix:
            out["fixtures"], o = (3, nfix), 3 + nfix
    if terrain is not None and terrain.com_words() > 3:
        from nablaengine import terrain as _terrain
        nobj = _terrain.OBJ_WORDS * int(terrain.objects)
        out["objects"], o = (o, nobj), o + nobj
        nvel = terrain.com_words() - 3 - nobj - terrain.material_words()
        if nvel:
            out["object_velocity"], o = (o, nvel), o + nvel
        if terrain.material_words():
            out["object_material"], o = (o, terrain.material_words()), o + terrain.material_words()
    if params:
        for f, (off, w) in params.layout(m.nv).items():
            out[f"params.{f}"] = (o + off, w)
    return out


def con_words(m, contact_forces=False):
    """Words per contact of the contact table (info["con_words"]): 12 with the forces (the forest engine's table, or
    the G1 engine's with contact_forces=True: g1_engine.contact_forces), else 8."""
    from nablaengine.engine_common import contact_forces as _cf
    if isinstance(contact_forces, _cf.Spec):
        return int(contact_forces.con_words)
    if engines.is_forest(m):
        from nablaengine._optional import FOREST, load
        fstep = load("nablaengine.forest_engine", FOREST, "step")
        return int(fstep.CON_WORDS)
    if contact_forces:
        return int(_cf.CON_WORDS)
    return 8


def contact_spec(m, contact_forces=False, foot_wrench=None, contact_frame=False, terrain=None, foot_normal=False):
    """The G1 engine's contact-force options (g1_engine.contact_forces.Spec; None: the build without them) of init()'s
    contact_forces ("last" / True, "substeps"), foot_wrench (True: the G1's ankle-roll links, or body names / ids) and
    contact_frame; terrain: the build's TerrainConfig; foot_normal: the foot contacts' foot and toe-weight words
    (Spec.foot_split; the forest engine with foot_offset)."""
    from nablaengine.engine_common import contact_forces as _cf
    if isinstance(contact_forces, _cf.Spec):
        return contact_forces
    if engines.is_forest(m):
        if (contact_forces in (False, None, True, "last") and foot_wrench in (None, False) and not contact_frame
                and not foot_normal and not (terrain is not None and contact_forces in (True, "last"))):
            return None
        spec = _cf.as_spec(contact_forces, foot_wrench, contact_frame, terrain is not None, m, bool(foot_normal),
                           bool(foot_normal) and bool(getattr(terrain, "terrain_sand", False)))
        from nablaengine._optional import FOREST, load
        load("nablaengine.forest_engine.queries", FOREST, "contact_forces").check(m, spec)
        return spec
    return _cf.as_spec(contact_forces, foot_wrench, contact_frame, terrain is not None, m, bool(foot_normal))


def contact_info(m, spec):
    """info["contact_forces"]: None, or dict(mode, feet (body ids), foot_bodies (names), frame, terrain, con_layout;
    foot_split: True with foot_normal)."""
    if spec is None:
        return None
    out = dict(mode=spec.mode, feet=list(spec.feet),
               foot_bodies=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in spec.feet],
               frame=spec.frame, terrain=spec.terrain, con_layout={k: list(v) for k, v in spec.layout().items()})
    if spec.foot_split:
        out["foot_split"] = True
    if spec.foot_sand:
        out["foot_sand"] = True
    return out


def con_width(info, substeps):
    """Words per world of forward / step's contact output (contacts=True) for `substeps` substeps."""
    cf, mc, cw = info.get("contact_forces"), int(info["maxcon"]), int(info.get("con_words", 8))
    if not cf:
        return mc * cw
    nf = len(cf["feet"])
    return (int(substeps) if cf["mode"] == "substeps" else 1) * mc * cw + (int(substeps) * nf * 6 + nf if nf else 0)


def capacity(m, terrain=None, max_contacts=None, max_rows=None):
    """A build's capacities per world: (max_contacts, max_rows) as the engine generators take them (None: their
    defaults; a terrain build's TerrainConfig.maxcon when max_contacts is None) and the resulting (contacts, rows)."""
    E = engines.modules(m)
    tmc = terrain.maxcon if terrain is not None and terrain.maxcon else None
    if tmc is not None and max_contacts is not None and int(max_contacts) != int(tmc):
        raise ValueError(f"max_contacts={max_contacts} but the terrain configuration's maxcon={tmc}")
    mc_in = int(max_contacts) if max_contacts is not None else tmc
    mr_in = int(max_rows) if max_rows is not None else None
    if E.forest:
        E.step.check_capacity(m, mc_in, mr_in)
        mc = mc_in or E.step.maxcon(m)
        out = mc_in, mr_in, mc, E.step.nefc(mc, m, mr_in)
    else:
        E.step.check_capacity(m, mc_in, mr_in, None)
        out = mc_in, mr_in, mc_in or E.step.maxcon(m), E.step.nefc(mr_in)
    _warn_rows(m, *out)
    return out


def _warn_rows(m, mc_in, mr_in, mc, nefc):
    from nablaengine.forest_engine import step as fstep
    if mc_in is None and mr_in is None and engines.is_g1_class(m):
        return
    need = fstep.rows_needed(mc, m)
    if nefc < need:
        import warnings
        reserve = fstep.rows_needed(0, m)
        per = (need - reserve) // mc
        warnings.warn(f"constraint rows {nefc} < {need} that {mc} contacts can take ({per} per contact, {reserve} for "
                      f"the dofs): with the dof rows all in use the rows fill at {max(0, nefc - reserve) // per} "
                      "contacts and the rows beyond are dropped (their forces lost; diagnostics: row overflow). "
                      + (f"Raise max_rows to {need} or lower max_contacts" if need <= fstep.MAX_ROWS_BIG else
                         f"The rows stop at {fstep.MAX_ROWS_BIG}: max_contacts <= {(fstep.MAX_ROWS_BIG - reserve) // per} "
                         "keeps every contact's rows"), RuntimeWarning, stacklevel=3)


def _muscle_build(m):
    try:
        from nablaengine.forest_engine.features import muscle
    except ImportError:
        return False
    return muscle.applies(m)


def _act_info(m, bam):
    if bam is None:
        if engines.is_forest(m) and _muscle_build(m):
            return dict(act_words=int(m.na), act_layout="mujoco_act", bam=None)
        return dict(act_words=0, act_layout=None, bam=None)
    from nablaengine._optional import BAM, load
    _bam = load("nablaengine.actuators", BAM, "bam")
    return dict(act_words=_bam.act_words(m.nv), act_layout=_bam.layout(m.nv),
                bam=dict(key=bam.key(), **{k: v for k, v in _bam.servo(bam).items()}))


def _gain_tape_words(m, params):
    if not (params and "actuator_kp" in params.fields):
        return 0
    from nablaengine._optional import FOREST, load as _load
    return _load("nablaengine.forest_engine.params", FOREST, "actuator_gains").tape_words(m, params)


def _iw_tape_words(m, params):
    if not params or not engines.is_forest(m):
        return 0
    from nablaengine._optional import FOREST, load as _load
    return _load("nablaengine.forest_engine.params", FOREST, "body_params").iw_tape_words(m, params)


def _iw_hoist(m, params):
    return _iw_tape_words(m, params) > 0


def _bam_tape_words(m):
    from nablaengine._optional import BAM, load
    _bam = load("nablaengine.actuators", BAM, "bam")
    return _bam.tape_words(m.nv)


def _noslip_pairs(m, foot_pairs, spec):
    if spec is None:
        return None
    from nablaengine._optional import FOREST, load
    return load("nablaengine.forest_engine.features", FOREST, "noslip").resolve_pairs(m, spec)


def _anchor_words(maxcon):
    """The friction anchors' table in the warm buffer (forest_engine.anchor, DK_ANCHOR): words per world, 0 when off."""
    from nablaengine.forest_engine.features import anchor as _anchor
    return _anchor.words(maxcon) if _anchor.enabled() else 0
