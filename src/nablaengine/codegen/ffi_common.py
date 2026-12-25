"""Shared FFI helper functions and build-plan plumbing used by nablaengine.jax_ffi and nablaengine.torch_ffi."""
import hashlib
import math
import warnings

import mujoco
import numpy as np


TERRAIN_ORDER = ("boxes", "hf_head", "hf_int", "hf_data", "grid", "cell_start", "cell_items", "elem_cell", "material")


def terrain_material_check(packed, info):
    """Validate that Terrain.material / sand fields match the build's TerrainConfig flags."""
    mat = packed["material"]
    if mat.size and (mat[:, 7] != 0).any() and not (info.get("terrain") or {}).get("terrain_material"):
        raise ValueError("Terrain.material sets element materials: the build needs TerrainConfig(terrain_material=True) "
                         "(the forest engine)")
    sd = packed.get("sand")
    if sd is not None and sd.size and (sd[:, 0] != 0).any() and not (info.get("terrain") or {}).get("terrain_sand"):
        raise ValueError("Terrain.material sets sand fields (k > 0): the build needs TerrainConfig(terrain_sand=True) "
                         "(the forest engine, with the foot_offset parameter)")


def con_width(info, substeps):
    """Contact output width per world for info and substeps."""
    cf, mc, cw = info.get("contact_forces"), int(info["maxcon"]), int(info.get("con_words", 8))
    if not cf:
        return mc * cw
    nf = len(cf["feet"])
    return (int(substeps) if cf["mode"] == "substeps" else 1) * mc * cw + (int(substeps) * nf * 6 + nf if nf else 0)


def validate_surrogate(cone_mu, impulse_clip, err_fn, *, inf_as_zero=False):
    """Validate (cone_mu, impulse_clip) for jax_ffi and torch_ffi."""
    mu = float(np.float32(cone_mu or 0.0))
    if not (math.isfinite(mu) and mu >= 0.0):
        raise err_fn(f"cone_mu must be finite and >= 0, got {cone_mu}")
    if impulse_clip is None:
        return (mu, 0.0) if inf_as_zero else (None if mu == 0.0 else (mu, np.inf))
    clip = float(np.float32(impulse_clip))
    if not clip > 0.0:
        raise err_fn(f"impulse_clip must be > 0 (None: off), got {impulse_clip}")
    if inf_as_zero:
        return mu, (0.0 if clip == math.inf else clip)
    return None if (mu == 0.0 and clip == np.inf) else (mu, clip)


def decode_contact_table(con, info, substeps, terrain_sand, to_int32):
    """Decode raw contact output (B, width) into a dict of named arrays/tensors."""
    from nablaengine.queries.contact_forces import common as _cf
    out = _cf.decode(con, info, substeps, terrain_sand)
    out["pair"] = to_int32(out["pair"])
    out["valid"] = out["pair"] >= 0
    return out


def warn_overflow(d, info=None, where="nablaengine", maxcon=None, nefc=None, doc="docs/api.md"):
    """Emit a RuntimeWarning when diagnostic counters report contact or constraint-row capacity overflows."""
    nc, nr = d.get("fwd_contact_overflow_worlds", 0), d.get("fwd_row_overflow_worlds", 0)
    info = info or {}
    maxcon = maxcon or info.get("maxcon", 64)
    nefc = nefc or info.get("nefc", 192)
    if nc or nr:
        warnings.warn(f"{where}: {nc} world-steps exceeded the contact capacity ({maxcon} per world) and {nr} the "
                      f"constraint-row capacity ({nefc}); their extra contacts / rows were dropped, so those worlds miss "
                      f"support and friction forces (e.g. deep interpenetration; init(max_contacts=, max_rows=) raises "
                      f"the capacities). See {doc}, Diagnostics.", RuntimeWarning, stacklevel=4)
    return nc + nr


def capacity_counts(info, where):
    """Extract (contacts_found, rows_needed) from a (B, 6) capacity_diag forward info array/tensor."""
    if len(info.shape) != 2 or info.shape[1] != 6:
        raise ValueError(f"{where}: info of shape {tuple(info.shape)}; the counts need a build with "
                         "init(capacity_diag=True), whose forward info is (B, 6)")
    return info[:, 4], info[:, 5]


def raycast_rotation(rot, alignment, yaw_fn, eye_fn):
    """Resolve raycast alignment ('base', 'yaw', 'world') to a (B, 3, 3) rotation matrix."""
    if alignment == "base":
        return rot
    if alignment == "yaw":
        return yaw_fn(rot)
    if alignment == "world":
        return eye_fn(rot)
    raise ValueError(f"alignment {alignment!r}: 'base', 'yaw' or 'world'")


def unpack_backward_grads(r, nu, npw, nov, nom):
    """Unpack packed backward outputs (gq, gv, gu_packed, info) into the public gradient tuple."""
    gw = r[2].shape[1]
    ov = (r[2][:, gw - nom - nov:gw - nom],) if nov else ()
    ov += (r[2][:, gw - nom:],) if nom else ()
    if npw:
        return (r[0], r[1], r[2][:, :nu], r[3], r[2][:, nu:nu + npw], r[2][:, nu + npw]) + ov
    if nov or nom:
        return (r[0], r[1], r[2][:, :nu], r[3]) + ov
    return r


def validate_soft(clamp_kv, clamp_soft, default_soft, err_fn, float32=False):
    """Validate (clamp_kv, clamp_soft) for jax_ffi and torch_ffi."""
    if int(clamp_kv) != 2:
        if clamp_soft is not None:
            raise err_fn(f"clamp_soft is the soft clamp's (clamp_kv=2), not clamp_kv={clamp_kv}")
        return None
    raw = default_soft if clamp_soft is None else clamp_soft
    d = float(np.float32(raw)) if float32 else float(raw)
    if not (math.isfinite(d) and d >= 0.0):
        raise err_fn(f"clamp_soft must be finite and >= 0, got {clamp_soft}")
    return d


def resolve_model(model_dir=None, model=None, foot_pairs=None, com_body=None):
    """Resolve (MjModel, foot_pairs, com_body) from explicit model/foot_pairs or the fixtures directory."""
    from nablaengine import engines
    from nablaengine.data import fixtures
    from nablaengine.model import capability
    if model is not None:
        assert foot_pairs is not None, "init(model=...) needs foot_pairs (the foot-floor pair indices)"
        if com_body is None and engines.tree_defaults(model) and mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, capability.COM_BODY) >= 1:
            com_body = capability.COM_BODY
        return model, [int(p) for p in foot_pairs], com_body
    d = model_dir or fixtures.fixtures_dir()
    m, mt = fixtures.load_model(d, check=None)
    return m, mt["foot_pairs"], com_body or mt.get("torso_body", capability.COM_BODY)


def prepare_build(where, arch, model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None, params=None,
                  max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
                  contact_surrogate=False, foot_wrench=None, contact_frame=False,
                  noslip_pairs=None, foot_normal=False, capacity_diag=False, *, resolved=None):
    """Shared model/actuator/capacity/contact/build-plan preparation for jax_ffi._init."""
    import nablaengine
    from nablaengine.components.actuators.torque_speed import spec as actuators
    from nablaengine import config, engines
    from nablaengine.codegen import sources
    from nablaengine.params import as_params
    if resolved is not None:
        params, act = resolved
    else:
        params, act = as_params(params), actuators.resolve(actuator, motor_limits, where)
    motor = act.motor if act is not None else None
    m, fp, com = resolve_model(model_dir, model, foot_pairs, com_body)
    E = engines.modules(m)
    g1_kin, g1_step, g1_tape = E.kinematics, E.step, E.tape
    engines.require(m, fp, com, where)
    mc_in, mr_in, mc, nefc = sources.capacity(m, terrain, max_contacts, max_rows)
    mkey = motor.key(m) if motor is not None else None
    akey = act.key(m) if act is not None else None
    cspec = sources.contact_spec(m, contact_forces, foot_wrench, contact_frame, terrain, foot_normal)
    if cspec is not None:
        contact_forces = cspec
    nsp = sources._noslip_pairs(m, fp, noslip_pairs)
    plan = sources.build_plan(m, fp, arch, terrain, com, params, mc_in, mr_in, motor, contact_forces,
                              **({"surrogate": True} if contact_surrogate else {}),
                              **({"noslip_pairs": nsp} if nsp is not None else {}),
                              **({"capacity_diag": True} if capacity_diag else {}))
    rec = g1_tape.rec_words(m, mc, g1_tape.kind(terrain), mr_in, **({"motor": True} if motor is not None else {}))
    rec += sources._gain_tape_words(m, params) + sources._iw_tape_words(m, params)
    try:
        g1_kin.check_model(m)
        kin_error = None
    except AssertionError as e:
        kin_error = f"the model does not meet the kinematics outputs' assumptions ({e!r})"
    consts = plan["consts"]
    chash = hashlib.sha256(consts.tobytes()).hexdigest()
    base_info = dict(
        config=config.snapshot(), arch=arch, version=nablaengine.__version__,
        engine=E.name, adj_stage=sources.adj_stage(E, m), com_body=com,
        com_layout=sources.com_layout(m, terrain, params), rec_words=rec,
        nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, kinematics_error=kin_error,
        maxcon=mc, nefc=nefc,
        terrain=terrain.key() if terrain is not None else None,
        elliptic=bool(int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)),
        com_words=(((g1_step.com_words(m) if E.forest else 3) + (terrain.com_words() - 3 if terrain is not None else 0))
                   + params.width(m.nv)),
        params=params.key() if params else None, param_words=params.width(m.nv) if params else 0,
        obj_vel_words=terrain.velocity_words() if terrain is not None else 0,
        obj_mat_words=terrain.material_words() if terrain is not None else 0,
        motor_limits=mkey, actuator=akey, **sources._act_info(m),
        tree_chol=sources._tree_chol_info(E, m),
        con_words=sources.con_words(m, contact_forces), contact_forces=sources.contact_info(m, cspec),
        contact_surrogate=bool(contact_surrogate),
        noslip_pairs=list(nsp) if nsp is not None else None,
        capacity_diag=bool(capacity_diag), info_words=6 if capacity_diag else 4,
        variants=[list(v) for v in sources.VARIANTS], timestep=float(m.opt.timestep),
        foot_pairs=[int(p) for p in fp], consts_sha256=chash,
        arch_flags=plan["arch_flags"], forward_defines=plan["forward_defines"],
        forward_unit=plan["forward_unit"],
        forward="fused" if "-DDK_SPLIT=0" in plan["forward_defines"] else "split",
    )
    return dict(m=m, fp=fp, com=com, E=E, params=params, act=act, motor=motor,
                mc_in=mc_in, mr_in=mr_in, mc=mc, nefc=nefc, mkey=mkey, akey=akey,
                cspec=cspec, contact_forces=contact_forces, nsp=nsp, plan=plan, rec=rec,
                kin_error=kin_error, consts=consts, chash=chash, base_info=base_info)
