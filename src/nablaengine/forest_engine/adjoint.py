"""CUDA source of the G1 engine's analytic adjoint: the VJP of a control step from its forward tape."""

import numpy as np

from nablaengine import _cuh
_cu = _cuh.here(__file__)
from nablaengine.engine_common import linalg as _linalg, rigid_body as _rb, structs as _structs
from nablaengine.forest_engine import adjoint_contact, model_hooks, source, step, tape
from nablaengine.forest_engine.features import motor_hooks

ADJ_ROWS_SKIPPED = 1 << 12
ADJ_REPLAY_MISMATCH = 1 << 13
NO_ROW = 1e30

PROF_PHASES = ("record", "poses", "integrator", "solve_Q", "solve_H", "tree_down", "limits", "contact_setup",
               "contact_rows", "contact_reduce", "tree_up", "compose", "io", "count_contacts",
               "count_contacts_active", "count_limit_rows")
PROF_PARTITION = 13
PROF_DESIGN = dict(record="A0", poses="A3", integrator="A1", solve_Q="A1", solve_H="A2", tree_down="A3+A4",
                   limits="A5+A6", contact_setup="A5", contact_rows="A5+A6", contact_reduce="A6", tree_up="A7",
                   compose="A8", io="kernel")

DEBUG_FIELDS = (
    ("g_qpos_out", "nq"), ("g_qvel_out", "nv"),
    ("adj_qpos_int", "nq"), ("adj_qvel_int", "nv"), ("adj_qacc_adv", "nv"),
    ("y", "nv"), ("adj_qacc", "nv"), ("lam", "nv"), ("w_dir", "nv"),
    ("adj_qpos_M", "nq"), ("res_qpos_rne", "nq"), ("res_qpos_act", "nq"), ("res_qvel_rne", "nv"), ("res_qvel_act", "nv"),
    ("res_qpos_contact", "nq"), ("res_qvel_contact", "nv"), ("res_qpos_limit", "nq"), ("res_qvel_limit", "nv"),
    ("grad_qpos_in", "nq"), ("grad_qvel_in", "nv"), ("grad_ctrl_k", "nu"),
    ("resid", "nv"), ("resid_norm", 1), ("tau_norm", 1), ("id_norm", 1),
    ("ma_norm", 1),
    ("jtf_norm", 1),
    ("con_dist", "mc"), ("con_pos", ("mc", 3)), ("con_dist_bar", "mc"), ("con_pos_bar", ("mc", 3)),
    ("con_frame_bar", ("mc", 9)), ("con_x", ("mc", 4)), ("con_force", ("mc", 3)), ("con_br", "mc"),
    ("con_kink", "mc"), ("con_basis", "mc"), ("con_sin_free", "mc"),
    ("lim_x", "nv"), ("lim_force", "nv"), ("lim_kink", "nv"),
    ("body_q", ("nb", 4)), ("body_x", ("nb", 3)), ("geom_x", ("ng", 3)), ("geom_q", ("ng", 4)),
)


def debug_layout(m, max_contacts=None):
    """{name: (offset, length, shape)} of a -DDK_ADJ_DEBUG record (words; shape: the decoded trailing shape), and its
    length."""
    sizes = {"nq": m.nq, "nv": m.nv, "nu": m.nv - 6, "mc": max_contacts or step.maxcon(m), "nb": m.nbody,
             "ng": len(step.collision_geoms(m))}
    out, off = {}, 0
    for name, n in DEBUG_FIELDS:
        unit, width = n if isinstance(n, tuple) else (n, 1)
        cnt = sizes[unit] if isinstance(unit, str) else unit
        shape = () if (cnt == 1 and width == 1) else ((cnt,) if width == 1 else (cnt, width))
        out[name], off = (off, cnt * width, shape), off + cnt * width
    return out, off


def decode_debug(arr, m, max_contacts=None):
    """-DDK_ADJ_DEBUG records (..., debug words) -> dict of arrays (leading shape kept; scalars per record, per-contact
    vectors as (..., maxcon, width))."""
    lay, nw = debug_layout(m, max_contacts)
    a = np.asarray(arr, np.float32)
    assert a.shape[-1] == nw, (a.shape, nw)
    return {k: a[..., o:o + n].reshape(a.shape[:-1] + shape) for k, (o, n, shape) in lay.items()}


def solimp_powers(m):
    """The solimp powers of the model's constraint rows as the engine packs them (float32): the hinge limits'
    (step.pair_constants: c_jsolimp; every limited joint's set, step.limit_hooks) and the contact pairs' parameter sets (c_pset)."""
    sets = np.asarray(step.pair_param_sets(m)[0], np.float32)
    fl = {float(np.float32(x)) for x in m.dof_solimp[m.dof_frictionloss > 0, 4]}
    if m.neq or m.ntendon:
        from nablaengine.forest_engine.features import equality
        fl |= set(equality.solimp_powers(m))
    return sorted({float(np.float32(m.jnt_solimp[j][4])) for j in step.limit_joints(m)} | {float(x) for x in sets[:, 3 + 4]}
                  | fl)


def header(m):
    """#defines of the adjoint (stage, options, debug layout, the model's solimp power); asserts the mjlab-only scope."""
    lay, nw = debug_layout(m)
    lines = [f"#define ADJ_ROWS_SKIPPED {ADJ_ROWS_SKIPPED}u", f"#define ADJ_REPLAY_MISMATCH {ADJ_REPLAY_MISMATCH}u",
             f"#define DBG_NO_ROW {NO_ROW:.0e}f", f"#define DBG_WORDS {nw}  // -DDK_ADJ_DEBUG record",
             f"#define NAPROF {len(PROF_PHASES)}  // -DDK_PROFILE: PROF_PHASES"]
    lines += [f"#define APROF_{k.upper()} {i}" for i, k in enumerate(PROF_PHASES)]
    lines.append("#define ADJ_HINGE_DOF0 0  // (the forest engine: no contact adjoint, DK_ADJ_CONTACTS 0)")
    pw = solimp_powers(m)
    if len(pw) == 1:
        lines.append(f"#define ADJ_SOLIMP_POWER {pw[0].hex()}f  // {pw[0]:g}, every row's solimp power")
    lines += [f"#define DBG_{k.upper()} {o}" for k, (o, n, _) in lay.items()]
    return "\n" + "\n".join(lines) + "\n"


ADJ_DEVICE = (
    _cu.render("engine_common/adjoint_core.cuh", "head", FOREST=True)
    + _structs.adj_struct(forest=True)
    + "\n"
    + _linalg.adj_tri_device(forest=True)
    + "\n"
    + _rb.ADJ_MATH_DEVICE
    + _cu.render("engine_common/adjoint_core.cuh", "pre_body_vjp", FOREST=True)
    + _rb.body_local_vjp_device(gravcomp=True)
    + _cu.render("engine_common/adjoint_core.cuh", "mid_a", FOREST=True)
    + _cu.load("forest_engine/features/free_gyro.cuh")
    + _cu.section("engine_common/adjoint_core.cuh", "mid_b_forest")
    + _rb.adj_limits_device(forest=True)
    + _cu.render("engine_common/adjoint_core.cuh", "contacts", FOREST=True)
    + _rb.adj_debug_device(forest=True)
    + _cu.render("engine_common/adjoint_core.cuh", "substep", FOREST=True)
)

ADJ_KERNEL = _cu.render("engine_common/adjoint_core.cuh", "kernel", FOREST=True)


def contact_row_line(src):
    """adj_contacts' line of a contact's first row (r0), as the build's edits left it: the frictionloss rows
    (model_hooks), the equality rows (equality) and the tendon limit rows (tendon) come ahead of the contacts. Passes
    over the tape's contacts outside adj_contacts (contact_vjp's cg_pre, surrogate's adj_sur_hessian) take it from here
    so that their rows are adj_contacts' rows."""
    i = src.index("void adj_contacts(Adj& s, int lane, float* dbg_in) {")
    k = src.index("  // the contact's first row", i)
    line = src[src.rindex("\n", 0, k) + 1:src.index("\n", k)]
    if not line.startswith("    const int r0 = ") or "nlim + " not in line:
        raise RuntimeError(f"adj_contacts' contact row line: {line!r}")
    return line[:line.index(";") + 1]


def cuda_source(m, max_contacts=None, terrain=None, max_rows=None, params=None, motor=None, surrogate=False,
                bam=None, noslip_pairs=None):
    """The device code of the forward and the adjoint as one compilation unit, with k_adjoint's launch helpers
    (adj_launch_smem; no __global__ forward kernel, no host main). max_contacts, max_rows: the capacities per world
    (step.check_capacity; None: step.maxcon, step.nefc). An elliptic model gets forest_engine.elliptic's edits, a model
    with per-geom contact inverse weights nablaengine.model.invweight's. motor: a nablaengine.motor.MotorLimits
    (torque-speed limits: motor_hooks, applied first; None: the text unchanged). params: a
    nablaengine.params.PhysicsParams (per-world parameters: forest_engine.world_params, last; none: the text
    unchanged; gravity / xfrc: forest_engine.world_forces, on the final text; object_size: forest_engine.object_size,
    on the final text, params resolved by object_size.resolve and m its bound_model). surrogate: the backward-only contact-gradient surrogates (forest_engine.surrogate: k_adjoint takes
    cone_mu, impulse_clip after its other arguments; False: the text unchanged). terrain: (TerrainConfig, robot geoms)
    for a terrain build (forest_engine.terrain; None: the text unchanged). bam: a nablaengine.actuators.Bam (the BAM servo
    model: forest_engine.bam_hooks; None: the text unchanged)."""
    step.check_capacity(m, max_contacts, max_rows, terrain)
    from nablaengine.forest_engine.features import margin, noslip as _ns
    from nablaengine.forest_engine.capacity import con512
    _mc = max_contacts or step.maxcon(m)
    con512.check(m, _mc, terrain, _ns.enabled(m), step.nefc(_mc, m, max_rows))
    from nablaengine.forest_engine.capacity import rows4095
    _nefc = step.nefc(_mc, m, max_rows)
    rows4095.check(m, _mc, terrain, _ns.enabled(m), _nefc)
    margin.check(m, terrain, bool(surrogate), _ns.enabled(m))
    from nablaengine.forest_engine.features import dent
    dent.check(m, terrain, bool(surrogate), _ns.enabled(m))
    maxd = source.max_depth(m)
    from nablaengine.forest_engine.features import elliptic
    from nablaengine.model import invweight
    from nablaengine.forest_engine.params import world_params
    if terrain is None:
        src = (source.header(m, maxd, 1) + step.EXTRA_HEADER + step.step_header(m, max_contacts, max_rows)
               + tape.header(m, max_contacts, max_rows=max_rows, **({"motor": True} if motor is not None else {}))
               + header(m) + source.DEVICE + step.STEP_DEVICE + step.STEP_KERNEL + adjoint_contact.source(m)
               + ADJ_DEVICE + ADJ_KERNEL)
    else:
        from nablaengine.forest_engine.features import terrain as _ter
        src = (source.header(m, maxd, 1) + step.EXTRA_HEADER
               + _ter.header(step.step_header(m, max_contacts, max_rows), m, terrain)
               + tape.header(m, max_contacts, tape.kind(terrain), max_rows=max_rows,
                             **({"motor": True} if motor is not None else {}))
               + header(m) + source.DEVICE + _ter.step_source(step.STEP_DEVICE + step.STEP_KERNEL, terrain, m)
               + _ter.adjoint_source(adjoint_contact.source(m) + ADJ_DEVICE + ADJ_KERNEL, terrain))
    for a, b in motor_hooks.hooks(m, motor):
        assert src.count(a) == 1, f"motor hook anchor found {src.count(a)} times: {a[:70]!r}"
        src = src.replace(a, b)
    from nablaengine.forest_engine.features import equality
    src = elliptic.apply(model_hooks.apply(src, m, damped=world_params.damped(m, params)), m)
    src = equality.apply(src, m, step.nefc(max_contacts or step.maxcon(m), m, max_rows))
    src = invweight.apply(src, m, step.collision_geoms(m))
    from nablaengine.forest_engine.features import anchor as _anchor, noslip
    if noslip.enabled(m):
        noslip.check(m)
        bad = [k for k, v in (("terrain", terrain), ("motor", motor), ("bam", bam),
                              ("surrogate with params", surrogate and params),
                              ("DK_ANCHOR (friction anchors)", _anchor.enabled())) if v]
        if bad:
            raise ValueError(f"noslip (opt.noslip_iterations > 0): not with {', '.join(bad)} (not verified)")
        noslip.check_params(m, params, noslip_pairs)
        src = noslip.apply(src, m, max_contacts, noslip_pairs, bool(surrogate))
    elif noslip_pairs is not None:
        raise ValueError("noslip_pairs: the model has no noslip (opt.noslip_iterations is 0)")
    if terrain is not None:
        src = _ter.coop_hooks(_ter.box_geom_hooks(src, m, terrain))
    if params:
        from nablaengine.forest_engine.features import terrain as _ter
        src = world_params.apply(src, m, params, "engine",
                                 _ter.com_words(m, terrain) if terrain is not None else step.com_words(m))
        if noslip.enabled(m):
            src = noslip.params_hooks(src)
    if surrogate:
        from nablaengine.forest_engine.features import surrogate as _sur
        src = _sur.apply(src, m, params)
        if noslip.enabled(m):
            src = noslip.surrogate_hooks(src)
    if bam is not None:
        if surrogate:
            raise ValueError("BAM on the forest engine: not with contact_surrogate=True")
        from nablaengine._optional import BAM, load
        fbam = load("nablaengine.forest_engine.features", BAM, "bam_hooks")
        fbam.check(m)
        src = fbam.engine(src, bam, m.nv)
    from nablaengine.engine_common import exact_replay
    src = exact_replay.apply(src, m)
    from nablaengine.forest_engine import replay_guard
    src = replay_guard.apply(src, m, terrain is not None)
    from nablaengine.forest_engine.features import root_spread
    src = root_spread.apply(src, m)
    from nablaengine.forest_engine.capacity import nb64, nb128, nv128
    src = nb128.apply(nv128.apply(nb64.apply(src, m), m), m)
    from nablaengine.forest_engine.capacity import chol_blk
    src = chol_blk.apply(src, m)
    from nablaengine.forest_engine.params import world_forces
    src = world_forces.engine(src, m, params)
    from nablaengine.forest_engine.params import body_params
    src = body_params.engine(src, m, params)
    from nablaengine.forest_engine.params import foot_offset
    src = foot_offset.engine(src, m, params, terrain)
    from nablaengine.forest_engine import adj_geom_pool
    src = adj_geom_pool.apply(src, m, terrain=terrain, surrogate=bool(surrogate), noslip=noslip.enabled(m))
    if params and "object_size" in params.fields:
        from nablaengine.forest_engine.params import object_size
        src = object_size.engine(src, m, params)
    if terrain is not None:
        src = _ter.velocity_grad_out(src, terrain)
        src = _ter.material_engine(src, m, terrain)
    from nablaengine.forest_engine.features import solref
    src = solref.apply(src, m)
    from nablaengine.forest_engine.features import free_gyro
    src = free_gyro.apply(src, m)
    src = margin.engine(src, m)
    src = dent.engine(src, m)
    return rows4095.apply(src, _mc, _nefc) if rows4095.needed(_nefc) else con512.apply(src, _mc)


def auto_stage(m):
    """$DK_ADJ_STAGE=auto's stage for model m: 2 where every contact pair has a geom on the world body (the stages
    differ only in the contacts between two moving bodies: bitwise the same gradients, a smaller adjoint), else 3.
    Terrain builds add only pairs with the (static) terrain."""
    for g1, g2 in zip(m.pair_geom1, m.pair_geom2):
        if int(m.geom_bodyid[g1]) != 0 and int(m.geom_bodyid[g2]) != 0:
            return 3
    return 2


def engine_constants(m, foot_pairs, com_body=None, terrain=None):
    """(constants as one float32 array, [(symbol, kind, count, width)] in packing order, sizes) for the host loader
    (scripts/engine_step_check.py loader()), as engine_step_check packs them; com_body: source.constants'; terrain:
    (TerrainConfig, robot geoms) as cuda_source's (forest_engine.terrain: the virtual pairs, the pseudo geom)."""
    c1, _ = source.constants(m, com_body)
    if terrain is not None:
        from nablaengine.forest_engine.features import terrain as _ter
        c2, clay = _ter.pair_constants(m, foot_pairs, terrain), _ter.const_layout(m, terrain)
    else:
        c2, clay = step.pair_constants(m, foot_pairs), step.const_layout(m)
    dofbody, mask = step.extra_constants(m)
    from nablaengine.forest_engine.capacity import nb64, nb128
    halves, alay = (nb128.ancmask_packed if nb128.needed(m) else nb64.ancmask_packed)(m, mask)
    consts = np.concatenate([c1, c2, dofbody.astype(np.float32), halves])
    sizes = {"nb": m.nbody, "nv": m.nv, "one": 1, "nv2": 2 * m.nv}
    lays = (list(source.const_layout(m)) + [(s, k, n, 1) for s, k, n in clay]
            + [("c_dofbody", "i", "nv", 1), alay])
    gco = source.gcoff_constants(m)
    if gco is not None:
        consts = np.concatenate([consts, gco[0]])
        lays += [gco[1]]
    lim = step.limit_constants(m)
    if lim is not None:
        consts = np.concatenate([consts, lim[0]])
        lays += lim[1]
    fls = step.floss_constants(m)
    if fls is not None:
        consts = np.concatenate([consts, fls[0]])
        lays += fls[1]
    if model_hooks.has_spring(m):
        consts = np.concatenate([consts] + [np.asarray(x, np.float32) for x in model_hooks.spring_constants(m)])
        lays += [("c_stiff", "f", "nv", 1), ("c_sref", "f", "nv", 1)]
        if model_hooks.soft_joint(m):
            consts = np.concatenate([consts] + [np.asarray(x, np.float32) for x in model_hooks.soft_joint_constants(m)])
            lays += [("c_k3", "f", "nv", 1), ("c_eta", "f", "nv", 1)]
    from nablaengine.forest_engine.features import margin
    mc = margin.constants(m)
    if mc is not None:
        consts = np.concatenate([consts, mc[0]])
        lays += mc[1]
    from nablaengine.forest_engine.features import dent
    dc = dent.constants(m)
    if dc is not None:
        consts = np.concatenate([consts, dc[0]])
        lays += dc[1]
    return consts, lays, sizes
