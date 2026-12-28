"""The library's calls, without a custom_vjp: the control step (forward), its adjoint (backward), the kinematics outputs
and their adjoint, and the contact output's decoder (contact_table)."""
import numpy as np

from nablaengine.codegen import ffi_common as _ffi_common
from nablaengine.codegen.compiler import real_dtype
from nablaengine.codegen.sources import VARIANTS, con_width
from nablaengine.components.bodies import kinematics as _kin
from nablaengine.model import shared as _shared

from .library import (CLAMP_KV, CLAMP_SOFT, ITERATIONS, NORMAL, SUBSTEPS, _STATE, _agp_reserve, _check, _com_words,
                      _cyp_reserve, _info_words, init)


def _forest_kin():
    lib = _STATE["info"] or init()
    if lib["engine"] != "forest" or not lib["kinematics_error"]:
        return None
    from nablaengine.queries import dynamics as dyn_query
    lay = lib["com_layout"]
    if "fixtures" in lay:
        raise ValueError("nablaengine.jax_ffi: the kinematics outputs of a model with per-world fixture placements "
                         f"are not available ({lib['kinematics_error']})")
    dyn_query.init(model=_STATE["m"], foot_pairs=lib["foot_pairs"], com_body=lib["com_body"],
                   params=_STATE.get("params"), com_layout=lay)
    return dyn_query


def _kin_lib():
    lib = _STATE["info"] or init()
    if lib["kinematics_error"]:
        raise ValueError(f"nablaengine.jax_ffi: {lib['kinematics_error']}")
    return lib


def _kin_structs(lib, B):
    import jax
    return [jax.ShapeDtypeStruct(s, real_dtype()) for s in _shared.shapes(_STATE["m"], B).values()]


def _check_kin(lib, B, arrays, what):
    for name, x, shape in zip(_kin.OUTPUTS, arrays, _shared.shapes(_STATE["m"], B).values()):
        _check(f"{what}{name}", x, shape)


def _act_check(lib, act, B):
    aw = int(lib.get("act_words", 0))
    if aw and act is None:
        if lib.get("act_layout") == "mujoco_act":
            raise ValueError("nablaengine.jax_ffi: this build has actuators with activation: pass their state act= (B, "
                             f"{aw}) float32 (MuJoCo's act; docs/api.md)")
        raise ValueError("nablaengine.jax_ffi: this build has the BAM servo model: pass its state act= (B, "
                         f"{aw}) float32 (nablaengine.actuators.bam.initial_state; docs/actuators.md)")
    if not aw and act is not None:
        raise ValueError("nablaengine.jax_ffi: act= is the state of a stateful actuator model (init(actuator='bam'), "
                         "or a model with activation dynamics); this build has none")
    if act is not None:
        _check("act", act, (B, aw))


def forward(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, tape=False,
            kinematics=False, contacts=False, act=None):
    """One control step without custom_vjp: (qpos', qvel', warm', info (B, info["info_words"]) int32[, contacts][, tape (B, substeps *
    REC_WORDS) float32][, qpos_n, xpos, xquat, cvel, subtree_com]); dk_step, or dk_step_fwd with tape=True;
    kinematics=True: the output state's kinematics (kinematics_forward(qpos', qvel', com), bitwise) from the same call
    (dk_step_kin / dk_fwd_kin); contacts=True: the last substep's contact table (B, maxcon * con_words) float32
    (contact_table() decodes it). act: the actuator state (B, info["act_words"]) of a BAM build (required there,
    refused elsewhere): the result then has act' after warm', (qpos', qvel', warm', act', info, ...); not with
    kinematics=True yet."""
    import jax
    import jax.numpy as jnp
    if kinematics and act is None and _forest_kin() is not None:
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=tape,
                    contacts=contacts)
        return tuple(r) + tuple(kinematics_forward(r[0], r[1], com))
    lib = _kin_lib() if kinematics else init()
    B = qpos.shape[0]
    nq, nv, nu = lib["nq"], lib["nv"], lib["nu"]
    nwm = nv + int(lib.get("anchor_words", 0))  # the warm buffer (warm_words())
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("warm", warm, (B, nwm)),
                           ("ctrl", ctrl, (B, nu)), ("friction", friction, (B,)), ("com", com, (B, _com_words()))):
        _check(name, x, shape)
    _act_check(lib, act, B)
    f32 = jnp.dtype(real_dtype())
    if act is not None:
        if kinematics:
            raise ValueError("nablaengine.jax_ffi: kinematics=True is not available with the BAM servo model yet")
        outs = [jax.ShapeDtypeStruct((B, nq), f32), jax.ShapeDtypeStruct((B, nv), f32),
                jax.ShapeDtypeStruct((B, nwm), f32), jax.ShapeDtypeStruct((B, _info_words()), jnp.int32),
                jax.ShapeDtypeStruct((B, con_width(lib, substeps)), f32)]
        if tape:
            outs.append(jax.ShapeDtypeStruct((B, substeps * lib["rec_words"]), f32))
        outs.append(jax.ShapeDtypeStruct(act.shape, f32))
        call = jax.ffi.ffi_call(_STATE["targets"]["fwd_act" if tape else "step_act"], outs)
        res = call(qpos, qvel, warm, ctrl, friction, com, act, iterations=np.int32(iterations),
                   substeps=np.int32(substeps))
        return (tuple(res[:3]) + (res[-1], res[3]) + ((res[4],) if contacts else ())
                + ((res[5],) if tape else ()))
    outs = [jax.ShapeDtypeStruct((B, nq), f32), jax.ShapeDtypeStruct((B, nv), f32), jax.ShapeDtypeStruct((B, nwm), f32),
            jax.ShapeDtypeStruct((B, _info_words()), jnp.int32),
            jax.ShapeDtypeStruct((B, con_width(lib, substeps)), f32)]
    if tape:
        outs.append(jax.ShapeDtypeStruct((B, substeps * lib["rec_words"]), f32))
    if kinematics:
        outs += _kin_structs(lib, B)
    wk = lib.get("ffi_cmdbuf") and not kinematics  # (DK_FFI_CMDBUF: the work memory as one more result, dropped)
    if wk:
        outs.append(jax.ShapeDtypeStruct((max(1, int(_STATE["lib"].dk_cmdbuf_work_bytes(B))),), jnp.uint8))
    call = jax.ffi.ffi_call(_STATE["targets"][("fwd" if tape else "step") + ("_kin" if kinematics else "")], outs)
    res = call(qpos, qvel, warm, ctrl, friction, com, iterations=np.int32(iterations), substeps=np.int32(substeps))
    if wk:
        res = res[:-1]
    return tuple(res[:4]) + ((res[4],) if contacts else ()) + tuple(res[5:])


def contact_table(con, substeps=None):
    """The contact output of forward / step (contacts=True), (B, con_width(info, substeps)), as a dict of (B, maxcon)
    arrays ((B, substeps, maxcon) with contact_forces="substeps"): valid (pair >= 0), pair (the contact pair index,
    -1 past the world's contacts; a terrain build's virtual pairs from info["npair"] on), dist, pos (world), normal
    (world, the contact frame's first axis); with the forces also force (world; on the pair's second geom in the
    engine's geom order, the normal pointing from the first geom to the second) and force_normal (>= 0); with
    contact_frame tangent1, tangent2 (= normal x tangent1) and force_t1, force_t2 (the force's components along them);
    in a terrain build element (-1: a model pair; else the terrain element, see docs/api.md); with foot_wrench
    foot_force, foot_moment (B, substeps, nfoot, 3) and foot_fn_max (B, nfoot); with foot_normal foot_side,
    toe_weight, foot_normal, and in a TerrainConfig(terrain_sand=True) build also sand_k, foot_normal_split,
    foot_sand_presence and foot_sand_params (after set_terrain; docs/terrain.md "Sand elements"). substeps: None infers
    it from the width. As torch_ffi.contact_table (g1_engine.contact_forces.decode)."""
    import jax.numpy as jnp
    return _ffi_common.decode_contact_table(con, init(), substeps, _STATE.get("terrain_sand"),
                                            lambda x: x.astype(jnp.int32))


def kinematics_forward(qpos, qvel, com):
    """The kinematics outputs of the states (qpos (B, nq), qvel (B, nv), com (B, 3)) without custom_vjp (dk_kin):
    (qpos_n (B, nq), xpos (B, nbody, 3), xquat (B, nbody, 4), cvel (B, nbody, 6), subtree_com (B, nbody, 3)), MJX's
    mjx.kinematics + com_pos + com_vel (g1_engine.kinematics)."""
    import jax
    dq = _forest_kin()
    lib = (_STATE["info"] or init()) if dq is not None else _kin_lib()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, lib["nq"])), ("qvel", qvel, (B, lib["nv"])), ("com", com, (B, _com_words()))):
        _check(name, x, shape)
    if dq is not None:
        return dq.kinematics_forward(qpos, qvel, com)
    return tuple(jax.ffi.ffi_call(_STATE["targets"]["kin"], _kin_structs(lib, B))(qpos, qvel, com))


def kinematics_backward(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
    """The VJP of kinematics_forward at (qpos, qvel, com) for the cotangents of its five outputs: (g_qpos (B, nq),
    g_qvel (B, nv)) (dk_kin_bwd; com has none)."""
    import jax
    import jax.numpy as jnp
    dq = _forest_kin()
    lib = (_STATE["info"] or init()) if dq is not None else _kin_lib()
    B = qpos.shape[0]
    nq, nv = lib["nq"], lib["nv"]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words()))):
        _check(name, x, shape)
    gk = (g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)
    _check_kin(lib, B, gk, "g_")
    if dq is not None:
        return dq.kinematics_backward(qpos, qvel, com, *gk)
    outs = [jax.ShapeDtypeStruct((B, nq), jnp.dtype(real_dtype())), jax.ShapeDtypeStruct((B, nv), jnp.dtype(real_dtype()))]
    return tuple(jax.ffi.ffi_call(_STATE["targets"]["kin_bwd"], outs)(qpos, qvel, com, *gk))


def _soft(clamp_kv, clamp_soft):
    return _ffi_common.validate_soft(clamp_kv, clamp_soft, CLAMP_SOFT,
                                     lambda msg: ValueError(f"nablaengine.jax_ffi: {msg}"), float32=True)


def _sur(cone_mu, impulse_clip):
    return _ffi_common.validate_surrogate(cone_mu, impulse_clip,
                                          lambda msg: ValueError(f"nablaengine.jax_ffi: {msg}"))


def _sur_lib(lib, sur):
    if sur is not None and not lib.get("contact_surrogate"):
        raise ValueError("nablaengine.jax_ffi: cone_mu / impulse_clip need a library built with "
                         "init(contact_surrogate=True) (the forest engine)")


def backward(tape, friction, com, g_qpos, g_qvel, *, substeps=SUBSTEPS, clamp_kv=CLAMP_KV, normal=NORMAL, ctrl=None,
             clamp_soft=None, kinematics=None, act=None, g_act=None, cone_mu=0.0, impulse_clip=None,
             param_grad=True):
    """The adjoint of one control step from its tape and the cotangents of (qpos', qvel'): (g_qpos (B, nq), g_qvel (B,
    nv), g_ctrl (B, nu), info (B,) int32: the adjoint's flags | NONFINITE_* << NONFINITE_SHIFT). clamp_kv 2 (the soft
    clamp, delta clamp_soft: None for CLAMP_SOFT) needs the step's ctrl (B, nu); 0 and 1 ignore ctrl. kinematics:
    None, or (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com) of a step with kinematics outputs: their
    cotangents are pulled back onto (qpos', qvel') (kinematics_backward) and added to g_qpos, g_qvel in the same call,
    before the adjoint (dk_bwd_kin / dk_bwd_soft_kin); the non-finite cotangent bit then refers to those sums. A build
    with per-world parameters (init(params=)) also returns g_params (B, param_words) and g_friction (B,): the
    parameters' cotangents and the foot friction input's. A terrain build with TerrainConfig.object_velocity returns
    g_object_velocity (B, 18 K) last: the cotangents of the slots' motion words (com's object_velocity words). A BAM
    build (init(actuator="bam")) takes the step's input
    state act (B, act_words) and the cotangent g_act of its output state act' (None: zeros) and returns (g_qpos,
    g_qvel, g_ctrl, g_act, info), g_act the gradient of the input state (the torques' and the supply's); clamp_kv 0
    and 1 are the same there (the servo force has no kv), 2 and kinematics are refused. cone_mu, impulse_clip: the
    backward-only contact-gradient surrogates of a contact_surrogate build (init; forest_engine.surrogate): the
    central-path relaxation of the pyramidal cone rows' slope with barrier cone_mu ((m/s^2)^2; 0: off) and the clip of
    each contact's partials to the impulse impulse_clip (N s per substep; None: off); both off: the exact adjoint.
    g_contacts: a contact_grad build's (init(contact_grad=True)) cotangent of the step's contact output (B,
    con_width(info, substeps)), added to the gradients (forest_engine.contact_vjp; None: none)."""
    import jax
    import jax.numpy as jnp
    if kinematics is not None and act is None and _forest_kin() is not None:
        kin = tuple(kinematics)
        if len(kin) != 7:
            raise ValueError("nablaengine.jax_ffi: kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, "
                             "g_subtree_com)")
        gq, gv = kinematics_backward(kin[0], kin[1], com, *kin[2:])
        return backward(tape, friction, com, g_qpos + gq, g_qvel + gv, substeps=substeps, clamp_kv=clamp_kv,
                        normal=normal, ctrl=ctrl, clamp_soft=clamp_soft, cone_mu=cone_mu, impulse_clip=impulse_clip,
                        param_grad=param_grad)
    lib = _kin_lib() if kinematics is not None else init()
    if lib.get("act_words"):
        return _backward_act(lib, tape, friction, com, g_qpos, g_qvel, substeps, clamp_kv, normal, kinematics, act,
                             g_act)
    if act is not None or g_act is not None:
        raise ValueError("nablaengine.jax_ffi: act= / g_act= belong to a build with the BAM servo model")
    B = tape.shape[0]
    nq, nv, nu = lib["nq"], lib["nv"], lib["nu"]
    for name, x, shape in (("tape", tape, (B, substeps * lib["rec_words"])), ("friction", friction, (B,)),
                           ("com", com, (B, _com_words())), ("g_qpos", g_qpos, (B, nq)), ("g_qvel", g_qvel, (B, nv))):
        _check(name, x, shape)
    if (int(clamp_kv), int(normal)) not in VARIANTS:
        raise ValueError(f"nablaengine.jax_ffi: no adjoint variant clamp_kv={clamp_kv} normal={normal}")
    soft = _soft(clamp_kv, clamp_soft)
    sur = _sur(cone_mu, impulse_clip)
    _sur_lib(lib, sur)
    kin, sfx = (), ""
    if kinematics is not None:
        kin, sfx = tuple(kinematics), "_kin"
        if len(kin) != 7:
            raise ValueError("nablaengine.jax_ffi: kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, "
                             "g_subtree_com)")
        _check("qpos'", kin[0], (B, nq))
        _check("qvel'", kin[1], (B, nv))
        _check_kin(lib, B, kin[2:], "g_")
        kin = (kin[0], kin[1], g_qpos, g_qvel) + kin[2:]
    else:
        kin = (g_qpos, g_qvel)
    f32 = jnp.dtype(real_dtype())   # (the engine's floating type: float64 under DK_FP64)
    npw = int(lib.get("param_words", 0))
    nov = int(lib.get("obj_vel_words", 0))
    nom = int(lib.get("obj_mat_words", 0))
    gw = nu + (npw + 1 if npw else 0) + nov + nom
    outs = [jax.ShapeDtypeStruct((B, nq), f32), jax.ShapeDtypeStruct((B, nv), f32),
            jax.ShapeDtypeStruct((B, gw), f32), jax.ShapeDtypeStruct((B,), jnp.int32)]
    if lib.get("cy_pool"):  # (contact_coop cy_pool: the pool's memory, reserved now, outside any graph capture)
        _cyp_reserve(B, substeps)
    if lib.get("adj_geom_pool"):  # (adj_geom_pool: BB/CB dual pool memory, reserved now, outside any graph capture)
        _agp_reserve(B, substeps)
    if sur is not None:
        if soft is not None and ctrl is None:
            raise ValueError("nablaengine.jax_ffi: clamp_kv=2 (the soft clamp) needs the step's ctrl")
        if ctrl is None:
            ctrl = jnp.zeros((B, nu), f32)
        _check("ctrl", ctrl, (B, nu))
        # (float attributes in the engine's floating type: a DK_FP64 build's handlers take them as F64)
        call = jax.ffi.ffi_call(_STATE["targets"]["bwd_sur" + sfx], outs)
        r = tuple(call(tape, friction, com, ctrl, *kin, substeps=np.int32(substeps), clamp_kv=np.int32(clamp_kv),
                       normal=np.int32(normal), clamp_soft=real_dtype()(soft or 0.0), cone_mu=real_dtype()(sur[0]),
                       impulse_clip=real_dtype()(sur[1])))
    elif soft is not None:
        if ctrl is None:
            raise ValueError("nablaengine.jax_ffi: clamp_kv=2 (the soft clamp) needs the step's ctrl")
        _check("ctrl", ctrl, (B, nu))
        call = jax.ffi.ffi_call(_STATE["targets"]["bwd_soft" + sfx], outs)
        r = tuple(call(tape, friction, com, ctrl, *kin, substeps=np.int32(substeps), normal=np.int32(normal),
                       clamp_soft=real_dtype()(soft)))
    else:
        # (DK_IW_HOIST: param_grad False skips the invweight0 path's parameter cotangents: bit 16 of substeps)
        sflag = (1 << 16) if (not param_grad and lib.get("iw_hoist") and not kinematics) else 0
        call = jax.ffi.ffi_call(_STATE["targets"]["bwd" + sfx], outs)
        r = tuple(call(tape, friction, com, *kin, substeps=np.int32(substeps | sflag), clamp_kv=np.int32(clamp_kv),
                       normal=np.int32(normal)))
    return _ffi_common.unpack_backward_grads(r, nu, npw, nov, nom)


def _backward_act(lib, tape, friction, com, g_qpos, g_qvel, substeps, clamp_kv, normal, kinematics, act, g_act):
    import jax
    import jax.numpy as jnp
    if kinematics is not None:
        raise ValueError("nablaengine.jax_ffi: kinematics outputs are not available with the BAM servo model yet")
    if int(clamp_kv) == 2:
        raise ValueError("nablaengine.jax_ffi: the BAM servo model's adjoint takes clamp_kv 0 or 1 (the same there: "
                         "its servo force has no kv), not the soft clamp 2")
    if act is None:
        raise ValueError("nablaengine.jax_ffi: this build has the BAM servo model: backward needs the step's input "
                         "state act= (B, act_words)")
    B = tape.shape[0]
    nq, nv, nu, aw = lib["nq"], lib["nv"], lib["nu"], int(lib["act_words"])
    if g_act is None:
        g_act = jnp.zeros((B, aw), real_dtype())
    for name, x, shape in (("tape", tape, (B, substeps * lib["rec_words"])), ("friction", friction, (B,)),
                           ("com", com, (B, _com_words())), ("g_qpos", g_qpos, (B, nq)), ("g_qvel", g_qvel, (B, nv)),
                           ("act", act, (B, aw)), ("g_act", g_act, (B, aw))):
        _check(name, x, shape)
    if (int(clamp_kv), int(normal)) not in VARIANTS:
        raise ValueError(f"nablaengine.jax_ffi: no adjoint variant clamp_kv={clamp_kv} normal={normal}")
    f32 = jnp.dtype(real_dtype())   # (the engine's floating type: float64 under DK_FP64)
    outs = [jax.ShapeDtypeStruct((B, nq), f32), jax.ShapeDtypeStruct((B, nv), f32), jax.ShapeDtypeStruct((B, nu), f32),
            jax.ShapeDtypeStruct((B,), jnp.int32), jax.ShapeDtypeStruct((B, aw), f32)]
    call = jax.ffi.ffi_call(_STATE["targets"]["bwd_act"], outs)
    r = tuple(call(tape, friction, com, act, g_qpos, g_qvel, g_act, substeps=np.int32(substeps),
                   clamp_kv=np.int32(clamp_kv), normal=np.int32(normal)))
    return r[0], r[1], r[2], r[4], r[3]
