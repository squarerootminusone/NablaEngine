"""The G1 engine as a differentiable JAX op: one control step with an analytic VJP, and the kinematics outputs of MJX's
mjx.kinematics + com_pos + com_vel with their VJP, for differentiable rollouts (BPTT through lax.scan)."""

import ctypes
import functools
import hashlib
import sys
import threading
import types

import mujoco
import numpy as np

import nablaengine
from nablaengine import cuda, fixtures, provenance
from nablaengine.model import capability
from nablaengine import engines
from nablaengine.g1_engine import kinematics as g1_kin
from nablaengine import compiler, sources
from nablaengine.sources import (DIAG, FFI_SURROGATE, FFI_TERRAIN, FFI_UNIT, FOREST_FWD_ATTR,
    FWD_SHIM, FWD_UNIT, FWD_VARIANT, LAST, MAX_DEVICES, NONFINITE_COT,
    NONFINITE_CTRL, NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_SHIFT, NSLOT, OVERFLOW_CONTACTS, OVERFLOW_ROWS,
    UPLOAD_ERR_SMEM, VARIANTS, VARIANT_UNIT, _act_info, _anchor_words, _bam_tape_words,
    _gain_tape_words, _iw_hoist, _iw_tape_words, _muscle_build, _noslip_pairs, _ns_dep, _tag, _tree_chol_info,
    _warn_rows, adj_stage, adj_stage_default, build_plan, capacity, com_layout, con_width, con_words, contact_info,
    contact_spec, library_sources, surrogate_units)  # noqa: F401 (re-exported)
from nablaengine.compiler import (BUILD_JOB_GB, STATS, _build, _host_mem_available_gb, build_jobs, cache_dir,
    common_flags, real_dtype, unit_command)  # noqa: F401 (re-exported)
from nablaengine import config

ITERATIONS, SUBSTEPS, CLAMP_KV, NORMAL = 10, 4, 0, 3
CLAMP_SOFT, GRAD_DECAY = 0.2, 1.0
_OVERFLOW_WARN = [config.env.get("DK_OVERFLOW_WARN", "0") not in ("", "0")]


TAPE_NAME, OUT_NAME = "dk_tape", "dk_out"
KIN_NAME = "dk_kin"
REMAT_NAMES = (TAPE_NAME, OUT_NAME, KIN_NAME)


def ensure_jax_ffi():
    """jax.ffi on every supported JAX: jax older than 0.5.0 (e.g. 0.4.38 of JetPack 5's jetson-containers) has the same
    FFI API (include_dir, pycapsule, register_ffi_target, ffi_call) only as jax.extend.ffi; it is then also exposed as
    jax.ffi. A no-op on jax 0.5.0 or newer."""
    import sys
    import jax
    if not hasattr(jax, "ffi"):
        from jax.extend import ffi
        jax.ffi = sys.modules["jax.ffi"] = ffi


_LOCK = threading.Lock()
_STATE = {}


def _com_words():
    return int(_STATE["info"].get("com_words", 3)) if _STATE else 3


def _info_words():
    return int(_STATE["info"].get("info_words", 4)) if _STATE else 4


def _model(model_dir=None, model=None, foot_pairs=None, com_body=None):
    if model is not None:
        assert foot_pairs is not None, "init(model=...) needs foot_pairs (the foot-floor pair indices)"
        if engines.is_forest(model) and not engines.tree_defaults(model):
            return model, [int(p) for p in foot_pairs], com_body
        return model, [int(p) for p in foot_pairs], com_body or capability.COM_BODY
    d = model_dir or fixtures.fixtures_dir()
    m, mt = fixtures.load_model(d, check=None)
    return m, mt["foot_pairs"], com_body or mt.get("torso_body", capability.COM_BODY)


_CYP_DONE = set()


def _cyp_reserve(B, substeps):
    """(contact_coop cy_pool) the pool's memory for B worlds and substeps on every JAX GPU device, at trace time."""
    import jax
    key = (int(B), int(substeps))
    if key in _CYP_DONE:
        return
    lib = _STATE["lib"]
    f = getattr(lib, f"{_tag(FWD_VARIANT)}_cyp_bytes")
    f.restype = ctypes.c_longlong
    f.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.dk_cyp_reserve.argtypes = [ctypes.c_int, ctypes.c_longlong]
    nb = int(f(int(B), int(substeps)))
    for d in jax.local_devices():
        if d.platform == "gpu":
            rc = lib.dk_cyp_reserve(int(d.local_hardware_id), nb)
            if rc:
                raise RuntimeError(f"nablaengine.jax_ffi: dk_cyp_reserve({d}, {nb}) failed ({rc})")
    _CYP_DONE.add(key)


def _device_arch():
    try:
        import jax
        return "sm_" + str(jax.devices("gpu")[0].compute_capability).replace(".", "")
    except Exception:
        return None


def _arch():
    if config.env.get("DK_ARCH"):
        return cuda.arch()
    return _device_arch() or cuda.arch()


def _init(model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None, params=None, max_contacts=None,
         max_rows=None, motor_limits=None, contact_forces=False, actuator=None, contact_surrogate=False,
         foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None, foot_normal=False,
         capacity_diag=False, contact="mujoco"):
    """Load the library for the model (build it on first use), hand it the model constants and register the FFI
    targets; idempotent (later calls return the loaded library; a different model raises). model_dir: a fixtures
    directory (default $DK_FIXTURES, else fixtures/mjlab); model, foot_pairs: an MjModel instead (e.g. the same mjlab
    model when the fixtures are not installed) and its foot-floor pair indices. A model the engine does not support
    raises nablaengine.model.capability.UnsupportedModel (a ValueError and an AssertionError) before anything is
    built, with the failing checks' codes and values (the input validation capability.check: the G1 engine's engine
    scope, forward and adjoint, or the forest engine's scope "forest"; nablaengine.engines picks the engine);
    $DK_ALLOW_UNSUPPORTED lets named codes through with a warning (experiments only; docs/configuration.md). Returns a
    dict (engine: "g1" or "forest", the engine the model went to, docs/engines.md; adj_stage: the adjoint's
    DK_ADJ_STAGE; com_body: the COM-offset body, None for none; com_layout: {name: (offset, width)} of com's words,
    com_layout(); path, key, arch, rec_words, sizes per variant, built, arch_flags {forward, adjoint}, forward_defines: the -D options
    the forward unit gets for the target, e.g. sm_90's register caps, [] elsewhere; forward_unit: the prefix of the
    library's forward / kinematics entries, <forward_unit>_forward / _kinematics / _kinematics_vjp: dk_fwd where that
    unit has flags of its own, else FWD_VARIANT's unit dk_kv0_n3; forward: the forward kernels, "split" (k_pre /
    k_post, the default)). terrain: a
    nablaengine.terrain.TerrainConfig for a
    terrain build (set_terrain() uploads the terrain, raycast() measures it). com_body: the body that
    takes the per-world COM offset (default torso_link, or a fixtures directory's torso_body, for a G1-class model on
    either engine unless routed with engines.prefer_forest; none for the forest engine's other models). params: per-world
    physics parameters (nablaengine.params.PhysicsParams or field names): com is then (B, com_words) with each
    world's values after the COM offset (info["com_words"], info["params"]; PhysicsParams.pack). max_contacts,
    max_rows: the contact and constraint-row capacity per world (None: the engine's defaults, info["maxcon"] /
    info["nefc"]: 64 / 192 for the mjlab G1; at most 64 / 1023 for the G1 class, 255 / 1023 for the forest engine;
    contacts or rows beyond the capacity are dropped and counted, see read_diagnostics). actuator: an actuator
    model on top of the model's actuators (nablaengine.actuators: torque-speed limits "unitree_g1", a MotorLimits, a
    {joint regex: MotorCurve} dict or an Actuators, both engines; "bam" / a Bam, the BAM servo model, the tree engine
    only: the model is prepared for it (actuators.bam.prepare), and forward / step / make_step take and return its
    per-world state act (B, info["act_words"]), docs/actuators.md; None: off, the text unchanged, info["actuator"]
    None, info["act_words"] 0). motor_limits: a permanent alias of actuator (giving both raises;
    info["motor_limits"] the torque-speed limits' key, None without them). contact_forces: the contact table (forward / step contacts=True,
    contact_table) with the contact forces, info["con_words"] 12, on the G1 engine too (g1_engine.contact_forces: an
    opt-in, the state and the tape bitwise the default build's; the forest engine's table always has them; False: the
    G1 engine's 8 words; "last" = True; "substeps": a table per substep; either engine (forest_engine.contact_forces):
    foot_wrench (True: the G1's ankle-roll links, or body names / ids): per substep and foot the summed contact force and moment about the body
    origin, and the largest total normal force per control step, after the table(s); contact_frame: the contact
    frame's tangent t1 in 3 more words; a terrain build adds the terrain element's word; info["contact_forces"]
    (layout), con_width(), contact_table(); docs/api.md "Contact forces"). contact_surrogate: a forest-engine build whose backward also takes the contact-gradient
    surrogates (backward / make_step / step cone_mu=, impulse_clip=; forest_engine.surrogate, docs/api.md); the
    forward, the tape and the exact gradients are those of the build without it; info["contact_surrogate"].
    contact_grad: a forest-engine build whose contact output is differentiable (forest_engine.contact_vjp): step /
    make_step with contacts=True take the contact output's cotangent in their VJP, backward(g_contacts=); without
    contact_forces it is the last substep's table; info["contact_grad"]; docs/api.md "Contact forces".
    noslip_pairs: a model with noslip (opt.noslip_iterations > 0) on the forest engine: the noslip pass on these
    contact pairs' rows only (forest_engine.noslip.resolve_pairs: pair indices or names, (body, body) or (geom, geom)
    name pairs, or "objects"; the frictionless rows stay as MuJoCo's noslip has them; None: MuJoCo's noslip on every
    contact); info["noslip_pairs"] (the pair indices, None for all). foot_normal: the forest engine with the
    foot_offset parameter: two more contact-table words (the contact's foot, its toe weight along the foot; contact
    output on, "last" unless contact_forces says otherwise), and contact_table()'s foot_normal (B, [substeps,] 4): the
    normal force per foot split linearly into heel and toe as foot_offset's s(x) (left heel, left toe, right heel,
    right toe); differentiable on a contact_grad build (docs/api.md "Foot offsets"). capacity_diag: the forest engine
    with two more forward info words per world, info (B, 6) (info["info_words"]): the contacts found and the
    constraint rows needed before the capacities truncate them, each the largest over the call's substeps
    (capacity_counts(); forest_engine.capacity_diag; docs/api.md "Capacity diagnostics"); the state, tape, contacts
    and gradients bitwise those of the build without it."""
    from nablaengine import _backend
    if _backend.name() == "metal":
        raise ImportError("nablaengine.jax_ffi: JAX is not supported on Apple GPUs; use nablaengine.torch_ffi")
    import jax
    from nablaengine.params import as_params
    from nablaengine import actuators
    from nablaengine.implicit import as_contact
    ensure_jax_ffi()
    params, act, icfg = as_params(params), actuators.resolve(actuator, motor_limits, "jax_ffi.init"), as_contact(contact)
    motor = act.motor if act is not None else None
    with _LOCK:
        if (_STATE and model_dir is None and model is None and terrain is None and not params and max_contacts is None
                and max_rows is None and act is None and not contact_forces and not contact_surrogate
                and foot_wrench is None and not contact_frame and not contact_grad
                and noslip_pairs is None and not foot_normal and not capacity_diag and icfg is None):
            return _STATE["info"]
        m, fp, com = _model(model_dir, model, foot_pairs, com_body)
        E = engines.modules(m)
        actuators.check_engine(act, E.forest, "jax_ffi.init")
        actuators.check_bam_build(act, "jax_ffi.init", terrain, params,
                                  contact_forces or foot_wrench not in (None, False) or contact_frame)
        m = actuators.prepare_model(act, m)
        bam = act.bam if act is not None else None
        g1_kin, g1_step, g1_tape = E.kinematics, E.step, E.tape
        engines.require(m, fp, com, "jax_ffi.init")
        arch = _arch()
        mc_in, mr_in, mc, nefc = capacity(m, terrain, max_contacts, max_rows)
        mkey = motor.key(m) if motor is not None else None
        akey = act.key(m) if act is not None else None
        cspec = contact_spec(m, contact_forces, foot_wrench, contact_frame, terrain, foot_normal)
        if cspec is None and contact_grad:
            from nablaengine.g1_engine import contact_forces as _cf
            cspec = _cf.as_spec("last", None, False, terrain is not None, m)
        if cspec is not None:
            contact_forces = cspec
        nsp = _noslip_pairs(m, fp, noslip_pairs)
        plan = build_plan(m, fp, arch, terrain, com, params, mc_in, mr_in, motor, contact_forces,
                          **({"bam": bam} if bam is not None else {}),
                          **({"surrogate": True} if contact_surrogate else {}),
                          **({"contact_grad": True} if contact_grad else {}),
                          **({"noslip_pairs": nsp} if nsp is not None else {}),
                          **({"capacity_diag": True} if capacity_diag else {}),
                          **({"contact": icfg} if icfg is not None else {}))
        units, consts, defines, unit_arch = plan["units"], plan["consts"], plan["defines"], plan["unit_arch"]
        fwd_flags, adj_flags, split = plan["arch_flags"]["forward"], plan["arch_flags"]["adjoint"], plan["split"]
        fwd_defines = plan["forward_defines"]
        chash = hashlib.sha256(consts.tobytes()).hexdigest()
        if _STATE:
            if (_STATE["consts_hash"] != chash or _STATE["info"].get("terrain") != (terrain.key() if terrain else None)
                    or _STATE["info"].get("params") != (params.key() if params else None)
                    or _STATE["info"].get("motor_limits") != mkey or _STATE["info"].get("actuator") != akey
                    or _STATE["info"]["con_words"] != con_words(m, contact_forces)
                    or _STATE["info"].get("contact_forces") != contact_info(m, cspec)
                    or bool(_STATE["info"].get("contact_surrogate")) != bool(contact_surrogate)
                    or bool(_STATE["info"].get("contact_grad")) != bool(contact_grad)
                    or bool(_STATE["info"].get("capacity_diag")) != bool(capacity_diag)
                    or _STATE["info"].get("contact") != (icfg.key() if icfg is not None else "mujoco")
                    or _STATE["info"].get("noslip_pairs") != (list(nsp) if nsp is not None else None)
                    or (_STATE["info"]["maxcon"], _STATE["info"]["nefc"]) != (mc, nefc)
                    or _STATE["info"].get("tree_chol") != (_tree_chol_info(E, m))):
                raise RuntimeError("nablaengine.jax_ffi: already initialised with another model, terrain build, "
                                   "capacity, actuator model, contact_forces or DK_(FOREST_)TREE_CHOL (one "
                                   "per process)")
            return _STATE["info"]
        path, built, key = _build(units, defines, arch, jax.ffi.include_dir(), consts, unit_arch or None)
        lib = ctypes.cdll.LoadLibrary(str(path))
        STATS["loads"] += 1
        lib.dk_set_constants.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        c = np.ascontiguousarray(consts, real_dtype())
        rc = lib.dk_set_constants(c.ctypes.data, len(c))
        if rc:
            raise RuntimeError(f"nablaengine.jax_ffi: dk_set_constants failed ({rc})")
        sz = np.zeros(9 * len(VARIANTS), np.int64)
        lib.dk_sizes(ctypes.c_void_p(sz.ctypes.data))
        sz = sz.reshape(len(VARIANTS), 9)
        if icfg is not None:
            from nablaengine.forest_engine import implicit as _impl
            rec = _impl.tape_words(m, mc, icfg) + _gain_tape_words(m, params)
        else:
            rec = g1_tape.rec_words(m, mc, g1_tape.kind(terrain), mr_in, **({"motor": True} if motor else {}))
            if bam is not None:
                rec += _bam_tape_words(m)
            rec += _gain_tape_words(m, params) + _iw_tape_words(m, params)
        for v, row in zip(VARIANTS, sz):
            assert tuple(row[2:9]) == (rec, m.nq, m.nv, mc, v[0], v[1], g1_tape.layout(m)["flags"][0]), (v, row)
        lib.dk_launch_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.dk_last_slots.argtypes = [ctypes.c_void_p]
        from nablaengine import ffi_cmdbuf
        cmdbuf = ffi_cmdbuf.enabled()
        if cmdbuf:  # the per-device upload now, outside any graph capture (ffi_cmdbuf)
            lib.dk_prepare.argtypes = [ctypes.c_int]
            lib.dk_cmdbuf_work_bytes.argtypes = [ctypes.c_longlong]
            lib.dk_cmdbuf_work_bytes.restype = ctypes.c_longlong
            for d in jax.local_devices():
                if d.platform == "gpu":
                    rc = lib.dk_prepare(int(d.local_hardware_id))
                    if rc:
                        raise RuntimeError(f"nablaengine.jax_ffi: dk_prepare({d}) failed ({rc})")
        targets = {}
        for kind, sym in (("step", "DkStep"), ("fwd", "DkStepFwd"), ("bwd", "DkStepBwd"), ("bwd_soft", "DkStepBwdSoft"),
                          ("diag", "DkDiag"), ("last", "DkLast"), ("step_kin", "DkStepKin"), ("fwd_kin", "DkStepFwdKin"),
                          ("bwd_kin", "DkStepBwdKin"), ("bwd_soft_kin", "DkStepBwdSoftKin"), ("kin", "DkKin"),
                          ("kin_bwd", "DkKinBwd")):
            targets[kind] = f"dk_{kind}_{key[:8]}"
            jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        if bam is not None or (E.forest and _muscle_build(m)):
            for kind, sym in (("step_act", "DkStepAct"), ("fwd_act", "DkStepFwdAct"), ("bwd_act", "DkStepBwdAct")):
                targets[kind] = f"dk_{kind}_{key[:8]}"
                jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        if contact_surrogate:
            for kind, sym in (("bwd_sur", "DkStepBwdSur"), ("bwd_sur_kin", "DkStepBwdSurKin")):
                targets[kind] = f"dk_{kind}_{key[:8]}"
                jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        if contact_grad:
            for kind, sym in (("bwd_con", "DkStepBwdCon"), ("bwd_con_kin", "DkStepBwdConKin")):
                targets[kind] = f"dk_{kind}_{key[:8]}"
                jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        if terrain is not None:
            targets["rays"] = f"dk_rays_{key[:8]}"
            jax.ffi.register_ffi_target(targets["rays"], jax.ffi.pycapsule(lib.DkTerrainRays), platform="CUDA")
            lib_units = [_tag(v) for v in VARIANTS] + ([FWD_UNIT] if split else [])
            for u in lib_units:
                getattr(lib, f"{u}_set_terrain").argtypes = [ctypes.c_int, ctypes.c_void_p]
        torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com) if com else -1
        try:
            g1_kin.check_model(m)
            kin_error = None
        except AssertionError as e:
            kin_error = f"the model does not meet the kinematics outputs' assumptions ({e!r})"
        commit, dirty = provenance.source_commit()
        info = dict(config=config.snapshot(), path=str(path), key=key, arch=arch, built=built, version=nablaengine.__version__, commit=commit,
                    dirty=dirty, engine=E.name, adj_stage=adj_stage(E, m), com_body=com,
                    com_layout=com_layout(m, terrain, params), rec_words=rec, nq=m.nq, nv=m.nv, nu=m.nu,
                    nbody=m.nbody, kinematics_error=kin_error, maxcon=mc, nefc=nefc,
                    anchor_words=_anchor_words(mc, icfg),
                    contact=icfg.key() if icfg is not None else "mujoco",
                    terrain=terrain.key() if terrain is not None else None,
                    elliptic=bool(int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)),
                    com_words=(((g1_step.com_words(m) if E.forest else 3) + (terrain.com_words() - 3 if terrain is not None else 0))
                               + params.width(m.nv)),
                    params=params.key() if params else None, param_words=params.width(m.nv) if params else 0,
                    obj_vel_words=terrain.velocity_words() if terrain is not None else 0,
                    obj_mat_words=terrain.material_words() if terrain is not None else 0,
                    motor_limits=mkey, actuator=akey, **_act_info(m, bam),
                    tree_chol=_tree_chol_info(E, m),
                    con_words=con_words(m, contact_forces), contact_forces=contact_info(m, cspec),
                    contact_surrogate=bool(contact_surrogate), contact_grad=bool(contact_grad),
                    noslip_pairs=list(nsp) if nsp is not None else None,
                    capacity_diag=bool(capacity_diag), info_words=6 if capacity_diag else 4,
                    terrain_units=lib_units if terrain is not None else None,
                    sizeof_sim=int(sz[0, 0]), sizeof_adj={_tag(v): int(r[1]) for v, r in zip(VARIANTS, sz)},
                    variants=[list(v) for v in VARIANTS], timestep=float(m.opt.timestep), torso_id=int(torso),
                    foot_pairs=[int(p) for p in fp], consts_sha256=chash,
                    arch_flags=dict(forward=fwd_flags, adjoint=adj_flags), forward_defines=fwd_defines,
                    forward_unit=FWD_UNIT if split else _tag(FWD_VARIANT),
                    forward="fused" if "-DDK_SPLIT=0" in fwd_defines else "split", ffi_cmdbuf=cmdbuf,
                    iw_hoist=(False if icfg is not None else _iw_hoist(m, params)), cy_pool=hasattr(lib, "dk_cyp_reserve"))
        if unit_arch or arch in cuda.N7_VIRTUAL:
            info["front_end"] = {k: cuda.nvvm_version(cuda.virtual_arch(u, arch) or "compute_" + arch[3:])
                                 for k, u in (("forward", "forward"), ("adjoint", None))}
        _STATE.update(lib=lib, targets=targets, info=info, consts_hash=chash, consts=consts, m=m, bam=bam,
                      params=params)
        import atexit
        atexit.register(_exit_report)
        return info


@functools.wraps(_init)
def init(*args, **kwargs):
    with config.frozen():  # one DK_* snapshot for the whole build (recorded as info['config'])
        return _init(*args, **kwargs)


_TERRAIN = {}


def set_terrain(terrain, devices=None, cell=1.0):
    """Upload a nablaengine.terrain.Terrain for a terrain build (init(terrain=...)) to the given JAX GPU devices
    (default all); replaces the previous one. cell: the broad-phase grid's cell size in metres."""
    import jax
    import jax.numpy as jnp
    init()
    if not _STATE["info"].get("terrain"):
        raise RuntimeError("nablaengine.jax_ffi: set_terrain needs a terrain build: init(terrain=TerrainConfig(...))")
    packed = terrain.pack(cell)
    if real_dtype() == np.float64:
        # (NablaMimic) the double build: the terrain's own float64 boxes, heightfield headers (pose, rotation, size) and
        # heights, not pack's float32 roundings of them (a header rounded to float32 moves the surface by ~1e-9 m,
        # a 1e-6 change of a contact force against MuJoCo C)
        packed["boxes"] = np.asarray(terrain.boxes, np.float64).reshape(packed["boxes"].shape)
        packed["hf_head"] = np.asarray(terrain.hf_head, np.float64).reshape(packed["hf_head"].shape)
        packed["hf_data"] = np.asarray(terrain.hf_data, np.float64).reshape(-1)
    _terrain_material_check(packed)
    packed["material"] = terrain.material_upload(_STATE["info"].get("terrain"))
    _STATE["terrain_sand"] = packed["sand"]
    order = ("boxes", "hf_head", "hf_int", "hf_data", "grid", "cell_start", "cell_items", "elem_cell", "material")
    for d in devices or [d for d in jax.local_devices() if d.platform == "gpu"]:
        arrs = []
        for k in order:
            x = np.ascontiguousarray(packed[k]).reshape(-1)
            if x.size == 0:
                x = np.zeros(1, x.dtype)
            if x.dtype == np.float32 and real_dtype() == np.float64:
                # (NablaMimic) the double build (DK_FP64=1) reads every device float as a double: the terrain's
                # float32 words go up as float64, else its heights are garbage and no terrain contact is found
                x = x.astype(np.float64)
            arrs.append(jax.device_put(jnp.asarray(x), d))
        for x in arrs:
            x.block_until_ready()
        ptrs = (ctypes.c_void_p * 9)(*[x.unsafe_buffer_pointer() for x in arrs])
        for u in _STATE["info"]["terrain_units"]:
            rc = getattr(_STATE["lib"], f"{u}_set_terrain")(int(d.local_hardware_id), ctypes.cast(ptrs, ctypes.c_void_p))
            if rc:
                raise RuntimeError(f"nablaengine.jax_ffi: the terrain upload failed ({rc})")
        for f in _STATE.get("terrain_hooks", ()):
            rc = f(int(d.local_hardware_id), ctypes.cast(ptrs, ctypes.c_void_p))
            if rc:
                raise RuntimeError(f"nablaengine.jax_ffi: the terrain upload failed ({rc})")
        _TERRAIN[d.id] = arrs


def _terrain_material_check(packed, info=None):
    info = info if info is not None else _STATE["info"]
    mat = packed["material"]
    if mat.size and (mat[:, 7] != 0).any() and not (info.get("terrain") or {}).get("terrain_material"):
        raise ValueError("Terrain.material sets element materials: the build needs TerrainConfig(terrain_material=True) "
                         "(the forest engine)")
    sd = packed.get("sand")
    if sd is not None and sd.size and (sd[:, 0] != 0).any() and not (info.get("terrain") or {}).get("terrain_sand"):
        raise ValueError("Terrain.material sets sand fields (k > 0): the build needs TerrainConfig(terrain_sand=True) "
                         "(the forest engine, with the foot_offset parameter)")


def _yaw_rotation(rot):
    import jax.numpy as jnp
    x = rot[:, :, 0].at[:, 2].set(0.0)
    xn = jnp.linalg.norm(x, axis=1)
    y = rot[:, :, 1].at[:, 2].set(0.0)
    y = y / jnp.maximum(jnp.linalg.norm(y, axis=1), 1e-6)[:, None]
    sing = xn < 0.1
    xy = jnp.stack([y[:, 1], -y[:, 0], jnp.zeros_like(y[:, 0])], 1)
    x = jnp.where(sing[:, None], xy, x)
    xn = jnp.where(sing, 1.0, xn)
    x = x / jnp.maximum(xn, 1e-6)[:, None]
    z = jnp.zeros_like(x[:, 0])
    return jnp.stack([jnp.stack([x[:, 0], -x[:, 1], z], 1), jnp.stack([x[:, 1], x[:, 0], z], 1),
                      jnp.stack([z, z, jnp.ones_like(z)], 1)], 1)


def grid_pattern(size=(1.0, 1.0), resolution=0.1, direction=(0.0, 0.0, -1.0)):
    """(offsets (N, 3), directions (N, 3)) as mjlab's GridPatternCfg (NumPy float32; torch_ffi.grid_pattern)."""
    x = np.arange(-size[0] / 2, size[0] / 2 + resolution * 0.5, resolution, dtype=np.float32)
    y = np.arange(-size[1] / 2, size[1] / 2 + resolution * 0.5, resolution, dtype=np.float32)
    gx, gy = np.meshgrid(x, y, indexing="xy")
    off = np.zeros((gx.size, 3), np.float32)
    off[:, 0], off[:, 1] = gx.ravel(), gy.ravel()
    d = np.asarray(direction, np.float32)
    return off, np.broadcast_to(d / np.linalg.norm(d), off.shape).copy()


def raycast(pos, rot, offsets, directions, alignment="base", max_distance=10.0):
    """Height scan / depth rays against the terrain, as torch_ffi.raycast (mjlab's RayCastSensor): pos (B, 3), rot
    (B, 3, 3), offsets / directions (N, 3); returns dict(distances (B, N), normals_w (B, N, 3), hit_pos_w (B, N, 3)).
    Traceable (jax.jit); not differentiable."""
    import jax
    import jax.numpy as jnp
    init()
    if "rays" not in _STATE["targets"]:
        raise RuntimeError("nablaengine.jax_ffi: raycast needs a terrain build: init(terrain=TerrainConfig(...))")
    pos, rot = jnp.asarray(pos, jnp.float32), jnp.asarray(rot, jnp.float32)
    offsets, directions = jnp.asarray(offsets, jnp.float32), jnp.asarray(directions, jnp.float32)
    if alignment == "base":
        R = rot
    elif alignment == "yaw":
        R = _yaw_rotation(rot)
    elif alignment == "world":
        R = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), rot.shape)
    else:
        raise ValueError(f"alignment {alignment!r}: 'base', 'yaw' or 'world'")
    origins = pos[:, None] + jnp.einsum("bij,nj->bni", R, offsets)
    rays = jnp.einsum("bij,nj->bni", R, directions)
    B, N = origins.shape[:2]
    dist, nrm = jax.ffi.ffi_call(_STATE["targets"]["rays"],
                                 (jax.ShapeDtypeStruct((B, N), jnp.float32), jax.ShapeDtypeStruct((B, N, 3), jnp.float32)))(
        origins, rays, max_distance=np.float32(max_distance))
    dist, nrm = jax.lax.stop_gradient(dist), jax.lax.stop_gradient(nrm)
    hit = dist >= 0
    hit_pos = jnp.where(hit[..., None], origins + rays * jnp.maximum(dist, 0.0)[..., None], origins)
    return dict(distances=dist, normals_w=nrm, hit_pos_w=hit_pos)

def rec_words():
    """Words (float32) per tape record (one world, one substep): 1472 for the mjlab model."""
    return init()["rec_words"]


def tape_bytes(nworld, substeps=SUBSTEPS, steps=1):
    """Bytes of the tape residuals of `steps` control steps (a differentiated rollout of H steps keeps H of them)."""
    return 4 * rec_words() * substeps * nworld * steps


def warm_words():
    """Words of the warm buffer per world: nv, plus the friction anchors' table with DK_ANCHOR (forest_engine.anchor).
    A zero buffer is a cold start without anchors."""
    info = init()
    return int(info["nv"]) + int(info.get("anchor_words", 0))


def _check(name, x, shape):
    if x.dtype != real_dtype() or tuple(x.shape) != tuple(shape):
        raise TypeError(f"nablaengine.jax_ffi: {name} must be {np.dtype(real_dtype()).name} {tuple(shape)}, got {x.dtype} {tuple(x.shape)}")


def _forest_kin():
    lib = init()
    if lib["engine"] != "forest" or not lib["kinematics_error"]:
        return None
    from nablaengine import dyn_query
    lay = lib["com_layout"]
    if "fixtures" in lay:
        raise ValueError("nablaengine.jax_ffi: the kinematics outputs of a model with per-world fixture placements "
                         f"are not available ({lib['kinematics_error']})")
    dyn_query.init(model=_STATE["m"], foot_pairs=lib["foot_pairs"], com_body=lib["com_body"],
                   params=_STATE.get("params"), com_layout=lay)
    return dyn_query


def _kin_lib():
    lib = init()
    if lib["kinematics_error"]:
        raise ValueError(f"nablaengine.jax_ffi: {lib['kinematics_error']}")
    return lib


def _kin_structs(lib, B):
    import jax
    import jax.numpy as jnp
    return [jax.ShapeDtypeStruct(s, real_dtype()) for s in g1_kin.shapes(_STATE["m"], B).values()]


def _check_kin(lib, B, arrays, what):
    for name, x, shape in zip(g1_kin.OUTPUTS, arrays, g1_kin.shapes(_STATE["m"], B).values()):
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
    from nablaengine.g1_engine import contact_forces as _cf
    out = _cf.decode(con, init(), substeps, _STATE.get("terrain_sand"))
    out["pair"] = out["pair"].astype(jnp.int32)
    out["valid"] = out["pair"] >= 0
    return out


def kinematics_forward(qpos, qvel, com):
    """The kinematics outputs of the states (qpos (B, nq), qvel (B, nv), com (B, 3)) without custom_vjp (dk_kin):
    (qpos_n (B, nq), xpos (B, nbody, 3), xquat (B, nbody, 4), cvel (B, nbody, 6), subtree_com (B, nbody, 3)), MJX's
    mjx.kinematics + com_pos + com_vel (g1_engine.kinematics)."""
    import jax
    dq = _forest_kin()
    lib = init() if dq is not None else _kin_lib()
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
    lib = init() if dq is not None else _kin_lib()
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


@functools.lru_cache(maxsize=1)
def _kinematics_fn():
    import jax
    import jax.numpy as jnp
    from jax.ad_checkpoint import checkpoint_name

    @jax.custom_vjp
    def kin(qpos, qvel, com):
        return kinematics_forward(qpos, qvel, com)

    def kin_fwd(qpos, qvel, com):
        out = tuple(checkpoint_name(x, KIN_NAME) for x in kinematics_forward(qpos, qvel, com))
        return out, (checkpoint_name(qpos, KIN_NAME), checkpoint_name(qvel, KIN_NAME), com)

    def kin_bwd(res, cot):
        qpos, qvel, com = res
        g_q, g_v = kinematics_backward(qpos, qvel, com, *cot)
        return g_q, g_v, jnp.zeros_like(com)

    kin.defvjp(kin_fwd, kin_bwd)
    return kin


def kinematics(qpos, qvel, com):
    """Differentiable kinematics outputs of states not produced by the engine (e.g. initial or externally supplied
    states): (qpos_n, xpos, xquat, cvel, subtree_com), as MJX's mjx.kinematics + smooth.com_pos + smooth.com_vel on
    the model with the torso COM offset com added to the torso's body_ipos (as step's); a jax.custom_vjp whose backward
    (dk_kin_bwd) returns the cotangents of qpos (through the quaternion's normalization: its radial part removed) and
    qvel, zeros for com. The same kernels as step(..., kinematics=True): kinematics(q', v', com) of a step's output is
    bitwise its kinematics outputs. Any B, float32; see the module docstring."""
    return _kinematics_fn()(qpos, qvel, com)


def _soft(clamp_kv, clamp_soft):
    if int(clamp_kv) != 2:
        if clamp_soft is not None:
            raise ValueError(f"nablaengine.jax_ffi: clamp_soft is the soft clamp's (clamp_kv=2), not clamp_kv={clamp_kv}")
        return None
    d = float(np.float32(CLAMP_SOFT if clamp_soft is None else clamp_soft))
    if not (np.isfinite(d) and d >= 0.0):
        raise ValueError(f"nablaengine.jax_ffi: clamp_soft must be finite and >= 0, got {clamp_soft}")
    return d


def _sur(cone_mu, impulse_clip):
    mu = float(np.float32(cone_mu or 0.0))
    if not (np.isfinite(mu) and mu >= 0.0):
        raise ValueError(f"nablaengine.jax_ffi: cone_mu must be finite and >= 0, got {cone_mu}")
    clip = np.inf if impulse_clip is None else float(np.float32(impulse_clip))
    if not clip > 0.0:
        raise ValueError(f"nablaengine.jax_ffi: impulse_clip must be > 0 (None: off), got {impulse_clip}")
    if mu == 0.0 and clip == np.inf:
        return None
    return mu, clip


def _sur_lib(lib, sur):
    if sur is not None and not lib.get("contact_surrogate"):
        raise ValueError("nablaengine.jax_ffi: cone_mu / impulse_clip need a library built with "
                         "init(contact_surrogate=True) (the forest engine)")


def backward(tape, friction, com, g_qpos, g_qvel, *, substeps=SUBSTEPS, clamp_kv=CLAMP_KV, normal=NORMAL, ctrl=None,
             clamp_soft=None, kinematics=None, act=None, g_act=None, cone_mu=0.0, impulse_clip=None,
             g_contacts=None, param_grad=True):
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
                        g_contacts=g_contacts)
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
    if g_contacts is not None:
        if not lib.get("contact_grad"):
            raise ValueError("nablaengine.jax_ffi: g_contacts needs a library built with init(contact_grad=True)")
        if sur is not None:
            raise ValueError("nablaengine.jax_ffi: g_contacts with the contact-gradient surrogates")
        _check("g_contacts", g_contacts, (B, con_width(lib, substeps)))
        if soft is not None and ctrl is None:
            raise ValueError("nablaengine.jax_ffi: clamp_kv=2 (the soft clamp) needs the step's ctrl")
        if ctrl is None:
            ctrl = jnp.zeros((B, nu), f32)
        _check("ctrl", ctrl, (B, nu))
        call = jax.ffi.ffi_call(_STATE["targets"]["bwd_con" + sfx], outs)
        r = tuple(call(tape, friction, com, ctrl, *kin, g_contacts, substeps=np.int32(substeps),
                       clamp_kv=np.int32(clamp_kv), normal=np.int32(normal), clamp_soft=real_dtype()(soft or 0.0)))
    elif sur is not None:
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
    ov = (r[2][:, gw - nom - nov:gw - nom],) if nov else ()
    ov += (r[2][:, gw - nom:],) if nom else ()
    if npw:
        return (r[0], r[1], r[2][:, :nu], r[3], r[2][:, nu:nu + npw], r[2][:, nu + npw]) + ov
    if nov or nom:
        return (r[0], r[1], r[2][:, :nu], r[3]) + ov
    return r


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


def make_step(iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV, normal=NORMAL, clamp_soft=None,
              grad_decay=GRAD_DECAY, kinematics=False, contacts=False, cone_mu=0.0, impulse_clip=None):
    """step(qpos, qvel, warm, ctrl, friction, com) -> (qpos', qvel', warm') with these static options, a
    jax.custom_vjp function (one per option set, so jit caches stay valid: the options are normalized first, so every
    spelling of a set gives the same function). kinematics=True: -> (qpos', qvel', warm', qpos_n, xpos, xquat,
    cvel, subtree_com), the output state's kinematics in the same call and the same VJP. cone_mu, impulse_clip: the
    contact-gradient surrogates of the backward (backward(); a contact_surrogate build)."""
    if (int(clamp_kv), int(normal)) not in VARIANTS:
        raise ValueError(f"nablaengine.jax_ffi: no adjoint variant clamp_kv={clamp_kv} normal={normal}")
    gd = float(np.float32(grad_decay))
    if not np.isfinite(gd):
        raise ValueError(f"nablaengine.jax_ffi: grad_decay must be finite, got {grad_decay}")
    if int(init().get("act_words", 0)):
        if kinematics:
            raise ValueError("nablaengine.jax_ffi: kinematics=True is not available with the BAM servo model yet")
        if int(clamp_kv) == 2:
            raise ValueError("nablaengine.jax_ffi: the BAM servo model's adjoint takes clamp_kv 0 or 1 (the same "
                             "there: its servo force has no kv), not the soft clamp 2")
        return _make_step_act(int(iterations), int(substeps), int(clamp_kv), int(normal), gd, bool(contacts))
    sur = _sur(cone_mu, impulse_clip)
    _sur_lib(init(), sur)
    return _make_step(int(iterations), int(substeps), int(clamp_kv), int(normal), _soft(clamp_kv, clamp_soft), gd,
                      bool(kinematics), bool(contacts), *(sur if sur is not None else ()))


@functools.lru_cache(maxsize=None)
def _make_step_act(iterations, substeps, clamp_kv, normal, grad_decay, con=False):
    import jax
    import jax.numpy as jnp
    gd = np.float32(grad_decay)

    @jax.custom_vjp
    def step_fn(qpos, qvel, warm, ctrl, friction, com, act):
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, contacts=con,
                    act=act)
        return tuple(r[:4]) + ((r[5],) if con else ())

    def step_fwd(qpos, qvel, warm, ctrl, friction, com, act):
        from jax.ad_checkpoint import checkpoint_name
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=True,
                    contacts=con, act=act)
        outs = tuple(checkpoint_name(x, OUT_NAME) for x in r[:4]) + ((r[5],) if con else ())
        return outs, (checkpoint_name(r[-1], TAPE_NAME), friction, com, act)

    def step_bwd(res, cot):
        tp, friction, com, act = res
        g_q, g_v, g_a = cot[0], cot[1], cot[3]
        dq, dv, du, da, _ = backward(tp, friction, com, g_q, g_v, substeps=substeps, clamp_kv=clamp_kv, normal=normal,
                                     act=act, g_act=g_a)
        if grad_decay != 1.0:
            dq, dv, da = dq * gd, dv * gd, da * gd
        return dq, dv, jnp.zeros((dv.shape[0], warm_words()), dv.dtype), du, jnp.zeros_like(friction), jnp.zeros_like(com), da

    step_fn.defvjp(step_fwd, step_bwd)
    return step_fn


@functools.lru_cache(maxsize=None)
def _make_step(iterations, substeps, clamp_kv, normal, clamp_soft, grad_decay, kin=False, con=False, cone_mu=0.0,
               impulse_clip=None):
    import jax
    import jax.numpy as jnp
    soft = clamp_soft is not None
    gd = np.float32(grad_decay)

    @jax.custom_vjp
    def step_fn(qpos, qvel, warm, ctrl, friction, com):
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, kinematics=kin,
                    contacts=con)
        return tuple(r[:3]) + tuple(r[4:])

    def step_fwd(qpos, qvel, warm, ctrl, friction, com):
        from jax.ad_checkpoint import checkpoint_name
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=True,
                    kinematics=kin, contacts=con)
        if con:
            ctab = r[4]
            r = tuple(r[:4]) + tuple(r[5:])
        outs = tuple(checkpoint_name(x, OUT_NAME) for x in tuple(r[:3]) + tuple(r[5:]))
        if con:
            outs = outs[:3] + (ctab,) + outs[3:]
        res = (checkpoint_name(r[4], TAPE_NAME), friction, com) + (outs[:2] if kin else ()) + ((ctrl,) if soft else ())
        return outs, res

    cgrad = con and bool(_STATE["info"].get("contact_grad"))

    def step_bwd(res, cot, param_grad=True):
        tp, friction, com = res[:3]
        g_q, g_v = cot[:2]
        kc = tuple(res[3:5]) + tuple(cot[3 + con:]) if kin else None
        r = backward(tp, friction, com, g_q, g_v, substeps=substeps, clamp_kv=clamp_kv, normal=normal,
                     ctrl=res[-1] if soft else None, clamp_soft=clamp_soft, kinematics=kc, cone_mu=cone_mu,
                     impulse_clip=impulse_clip, param_grad=param_grad, **({"g_contacts": cot[3]} if cgrad else {}))
        dq, dv, du = r[:3]
        if grad_decay != 1.0:
            dq, dv = dq * gd, dv * gd
        gcom, gfr = jnp.zeros_like(com), jnp.zeros_like(friction)
        npw, nov = int(_STATE["info"].get("param_words", 0)), int(_STATE["info"].get("obj_vel_words", 0))
        nom = int(_STATE["info"].get("obj_mat_words", 0))
        if npw:
            gcom = gcom.at[:, com.shape[1] - npw:].set(r[4])
            gfr = r[5]
        if nov:
            gcom = gcom.at[:, com.shape[1] - npw - nom - nov:com.shape[1] - npw - nom].set(r[-1 - (nom > 0)])
        if nom:
            gcom = gcom.at[:, com.shape[1] - npw - nom:com.shape[1] - npw].set(r[-1])
        return dq, dv, jnp.zeros((dv.shape[0], warm_words()), dv.dtype), du, gfr, gcom  # (warm: no gradient)

    if not _STATE["info"].get("iw_hoist") or kin:
        step_fn.defvjp(step_fwd, step_bwd)
        return step_fn

    # DK_IW_HOIST: custom_vjp with symbolic zeros tells whether com (the per-world parameters) is perturbed; when it is
    # not, the backward skips the invweight0 path's parameter cotangents (nothing reads them)
    from jax.custom_derivatives import SymbolicZero

    def fwd_sz(*args):
        pg = bool(args[5].perturbed)
        outs, res = step_fwd(*(a.value for a in args))
        return outs, (res, (jnp.zeros((0,), jnp.float32),) if pg else ())

    def bwd_sz(res2, cot):
        res, mk = res2
        cot = tuple(jnp.zeros(c.shape, c.dtype) if isinstance(c, SymbolicZero) else c for c in cot)
        return step_bwd(res, cot, param_grad=len(mk) > 0)

    step_fn.defvjp(fwd_sz, bwd_sz, symbolic_zeros=True)
    return step_fn


def step(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV,
         normal=NORMAL, clamp_soft=None, grad_decay=GRAD_DECAY, kinematics=False, contacts=False, act=None, cone_mu=0.0,
         impulse_clip=None):
    """One control step, differentiable (see the module docstring): (qpos', qvel', warm'); kinematics=True:
    (qpos', qvel', warm', qpos_n, xpos, xquat, cvel, subtree_com), the kinematics of the output state (qpos', qvel')
    computed in the same FFI call after the last substep, their cotangents in the same VJP; contacts=True: the last
    substep's contact table after warm' (forward's; not differentiated: its cotangent is ignored). act: the BAM
    servo model's state (B, info["act_words"]) in a BAM build (required there, refused elsewhere): (qpos', qvel',
    warm', act'[, contacts]), differentiable in act too (docs/actuators.md). cone_mu, impulse_clip: the backward's
    contact-gradient surrogates (backward(); a contact_surrogate build)."""
    fn = make_step(iterations, substeps, clamp_kv, normal, clamp_soft, grad_decay, kinematics, contacts, cone_mu,
                   impulse_clip)
    aw = int(init().get("act_words", 0))
    if aw or act is not None:
        import jax.numpy as jnp
        _act_check(init(), None if act is None else jnp.asarray(act), qpos.shape[0])
        return fn(qpos, qvel, warm, ctrl, friction, com, act)
    return fn(qpos, qvel, warm, ctrl, friction, com)


def scale_grad(tree, gamma):
    """The identity on a pytree whose cotangent the backward multiplies by gamma (a Python float, static; the multiply
    in each leaf's dtype): the gradient decay of the module docstring, for any differentiable function. Only the leaves
    with an inexact dtype (float, complex) go through the custom_vjp; the others (ints, bools, PRNG keys, Python
    scalars and other non-array leaves) are returned untouched, so it can wrap a whole carried state (the full-state
    form of the module docstring: at the top of the scan body, every derivative across n step boundaries gets
    gamma^n). On the state arguments of a physics call
    alone (qpos, qvel: the physics-only form) it gives the gradients of make_step(grad_decay=gamma) bitwise
    (scripts/jax_ffi_check.py, section options). gamma = 1.0 returns tree itself."""
    g = float(gamma)
    if not np.isfinite(g):
        raise ValueError(f"nablaengine.jax_ffi: scale_grad's gamma must be finite, got {gamma}")
    if g == 1.0:
        return tree
    import jax
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    idx = [i for i, x in enumerate(leaves)
           if hasattr(x, "dtype") and jax.dtypes.issubdtype(x.dtype, np.inexact)]
    if not idx:
        return tree
    scaled = _scale_grad_fn(g)([leaves[i] for i in idx])
    for i, x in zip(idx, scaled):
        leaves[i] = x
    return jax.tree_util.tree_unflatten(treedef, leaves)


@functools.lru_cache(maxsize=None)
def _scale_grad_fn(gamma):
    import jax

    @jax.custom_vjp
    def ident(tree):
        return tree

    def fwd(tree):
        return tree, None

    def bwd(_, cot):
        return (jax.tree_util.tree_map(lambda c: c * np.asarray(gamma, c.dtype), cot),)

    ident.defvjp(fwd, bwd)
    return ident


def remat_policy(*extra_names):
    """The jax.checkpoint policy for a BPTT body that calls step: save the tape and the step's outputs (REMAT_NAMES,
    plus extra_names of the caller's own checkpoint_name values), recompute the rest. A plain jax.checkpoint(body)
    saves nothing, so the backward reruns dk_step_fwd for the tape (2 forward calls per control step); with this policy
    each step runs dk_step_fwd once; the gradients equal those without remat up to XLA's rounding of the recomputed body
    (~1e-7 relative; bitwise for jax_ffi_check's rollout body). step(..., kinematics=True)'s kinematics outputs are
    named OUT_NAME with the step's outputs, jax_ffi.kinematics's outputs and residual state KIN_NAME ("dk_kin"): saved
    too, so neither kernel reruns in the backward (step: B x 532 float32 per call, 8.7 MB at B = 4096; kinematics
    called inside the body: B x 603, its residual qpos, qvel included, 9.9 MB)."""
    import jax
    return jax.checkpoint_policies.save_only_these_names(*REMAT_NAMES, *extra_names)


def launch_info(device=0):
    """{variant tag: {smem, worlds_per_sm}}: k_adjoint's launch on the CUDA device ordinal (adjoint.adj_launch_smem,
    set at the device's first call; zeros before)."""
    init()
    o = np.zeros(2 * len(VARIANTS), np.int64)
    rc = _STATE["lib"].dk_launch_info(int(device), ctypes.c_void_p(o.ctypes.data))
    if rc:
        raise RuntimeError(f"nablaengine.jax_ffi: dk_launch_info failed ({rc})")
    return {_tag(v): dict(smem=int(o[2 * i]), worlds_per_sm=int(o[2 * i + 1])) for i, v in enumerate(VARIANTS)}


def diagnostics(*deps, reset=True):
    """The counters (NDIAG, 2) uint32 (low, high words; decode_diagnostics), read on the GPU after the arrays deps are
    computed (inside jit: pass what must run first, e.g. the gradients); reset=True zeroes them."""
    import jax
    import jax.numpy as jnp
    init()
    call = jax.ffi.ffi_call(_STATE["targets"]["diag"], jax.ShapeDtypeStruct((len(DIAG), 2), jnp.uint32),
                            has_side_effect=True)
    return call(*deps, reset=np.int32(bool(reset)))


def decode_diagnostics(arr):
    """(NDIAG, 2) uint32 -> {name: int}; with set_overflow_warnings(True) it warns (warn_overflow) when worlds
    exceeded the contact or row capacity."""
    a = np.asarray(arr).astype(np.uint64)
    d = {name: int(a[i, 0] | (a[i, 1] << np.uint64(32))) for i, name in enumerate(DIAG)}
    if _OVERFLOW_WARN[0]:
        warn_overflow(d)
    return d


def warn_overflow(d, where="nablaengine", maxcon=None, nefc=None):
    """A RuntimeWarning when the counters d count worlds whose contacts or constraint rows exceeded the per-world
    capacity (maxcon / nefc, default the loaded library's info["maxcon"] / info["nefc"]): the ones beyond were dropped,
    so those worlds miss support and friction forces. The worlds of a call: info[:, 3] & OVERFLOW_CONTACTS /
    OVERFLOW_ROWS of forward(). init(max_contacts=, max_rows=) raises the capacities."""
    import warnings
    nc, nr = d.get("fwd_contact_overflow_worlds", 0), d.get("fwd_row_overflow_worlds", 0)
    info = _STATE["info"] if _STATE else {}
    maxcon, nefc = maxcon or info.get("maxcon", 64), nefc or info.get("nefc", 192)
    if nc or nr:
        warnings.warn(f"{where}: {nc} world-steps exceeded the contact capacity ({maxcon} per world) and {nr} the "
                      f"constraint-row capacity ({nefc}); their extra contacts / rows were dropped, so those worlds miss "
                      f"support and friction forces (e.g. deep interpenetration; init(max_contacts=, max_rows=) raises "
                      f"the capacities). See docs/api.md, Diagnostics.", RuntimeWarning, stacklevel=3)
    return nc + nr


def capacity_counts(info):
    """(contacts_found, rows_needed), two (B,) int32 arrays, from forward()'s info of a build with
    init(capacity_diag=True) (info (B, 6)): per world the largest over the call's substeps of the contacts the
    collision found (those beyond info["maxcon"] included) and of the constraint rows the assembly needed (dof,
    equality and contact rows, the dropped contacts' rows included), to size max_contacts / max_rows. Where they
    exceed info["maxcon"] / info["nefc"] the extra contacts / rows were dropped (OVERFLOW_CONTACTS / OVERFLOW_ROWS).
    Traceable; ValueError for the (B, 4) info of a build without the option (forest_engine.capacity_diag)."""
    if len(info.shape) != 2 or info.shape[1] != 6:
        raise ValueError(f"nablaengine.jax_ffi.capacity_counts: info of shape {tuple(info.shape)}; the counts need a "
                         "build with init(capacity_diag=True), whose forward info is (B, 6)")
    return info[:, 4], info[:, 5]


def set_overflow_warnings(enabled):
    """Switch the capacity-overflow warnings on or off (default off, or $DK_OVERFLOW_WARN=1): when on,
    read_diagnostics / decode_diagnostics warn (warn_overflow) if worlds exceeded the per-world contact or
    constraint-row capacity, and the counts nobody read are reported once more at exit. The counters and info's bits
    are kept either way. Returns the previous setting."""
    prev = _OVERFLOW_WARN[0]
    _OVERFLOW_WARN[0] = bool(enabled)
    return prev


def _exit_report():
    try:
        if _OVERFLOW_WARN[0] and _STATE and STATS.get("loads"):
            read_diagnostics(reset=False)
    except Exception:
        pass


@functools.lru_cache(maxsize=2)
def _diag_fn(reset):
    import jax
    return jax.jit(lambda: diagnostics(reset=reset))


def read_diagnostics(reset=True):
    """{name: int} of the counters of the default device since the last reset (host sync; call outside jit, after the work to count)."""
    init()
    return decode_diagnostics(_diag_fn(bool(reset))())


@functools.lru_cache(maxsize=1)
def _last_fn():
    import jax
    import jax.numpy as jnp
    return jax.jit(lambda: jax.ffi.ffi_call(_STATE["targets"]["last"], jax.ShapeDtypeStruct((NSLOT, len(LAST)),
                                                                                             jnp.uint32),
                                            has_side_effect=True)())


def last_forward(nworld=None):
    """{LAST name: int} of the last forward call (dk_step or dk_step_fwd) on the device with batch size nworld (None:
    of any batch size); zeros before the first such call. A read on the GPU's stream after the work already
    dispatched (host sync; call outside jit), without reset."""
    init()
    slots = np.zeros(NSLOT, np.int64)
    _STATE["lib"].dk_last_slots(ctypes.c_void_p(slots.ctypes.data))
    rec = np.asarray(_last_fn()())
    if nworld is None:
        s = 0
    else:
        hit = np.flatnonzero(slots[1:] == int(nworld))
        if not len(hit):
            return {name: 0 for name in LAST}
        s = int(hit[0]) + 1
    return {name: int(rec[s, i]) for i, name in enumerate(LAST)}


def check_model(mjm, foot_pairs=None, torso_id=None):
    """Raise ValueError unless the MjModel mjm (with its foot-floor pair indices and torso body id) is a model its
    engine supports (engines.require: nablaengine.model.capability's G1 engine scope or forest scope, UnsupportedModel,
    a ValueError, lists the failing checks; the packed constants below cannot see physics the engine does not model,
    such as joint damping or the integrator) and the model whose constants the library holds (init()): the engine,
    nq / nv / nu, the timestep, the foot pairs (in order), the torso id (the COM-offset body's; -1 for none) and the
    packed physics constants (the engine's adjoint.engine_constants with the library's COM-offset body, compared
    bitwise; the solver iterations are an option of the call, not a constant). Returns the library info."""
    info = init()
    fp = info["foot_pairs"] if foot_pairs is None else [int(p) for p in np.asarray(foot_pairs).ravel()]
    if _STATE.get("bam") is not None:
        from nablaengine._optional import BAM, load
        _bam = load("nablaengine.actuators", BAM, "bam")
        mjm = _bam.prepare(mjm, _STATE["bam"])
    E = engines.modules(mjm)
    com = info.get("com_body", capability.COM_BODY)
    if E.name != info.get("engine", engines.G1):
        raise ValueError(f"nablaengine.jax_ffi: the model is one for the {E.name} engine, the library's is for the "
                         f"{info.get('engine')} engine (nablaengine.engines; init(model=, foot_pairs=) builds it for "
                         f"this model)")
    engines.require(mjm, fp, com, "jax_ffi.check_model")
    msg = []
    if (mjm.nq, mjm.nv, mjm.nu) != (info["nq"], info["nv"], info["nu"]):
        msg.append(f"nq / nv / nu {(mjm.nq, mjm.nv, mjm.nu)} != {(info['nq'], info['nv'], info['nu'])}")
    if float(mjm.opt.timestep) != info["timestep"]:
        msg.append(f"timestep {mjm.opt.timestep} != {info['timestep']}")
    if fp != info["foot_pairs"]:
        msg.append(f"foot pairs {fp} != {info['foot_pairs']}")
    if torso_id is not None and int(torso_id) != info["torso_id"]:
        msg.append(f"torso id {int(torso_id)} != {info['torso_id']}")
    if not msg:
        try:
            consts, lays, sizes = (E.adjoint.engine_constants(mjm, fp, com) if E.forest
                                   else E.adjoint.engine_constants(mjm, fp, None, com))
        except AssertionError as e:
            raise ValueError(f"nablaengine.jax_ffi: the {E.name} engine's constant packing rejects the model "
                             f"({e!r})") from None
        mine = _STATE["consts"]
        if len(consts) != len(mine):
            msg.append(f"{len(consts)} packed constants != {len(mine)}")
        elif not np.array_equal(consts.view(np.uint32), np.asarray(mine, np.float32).view(np.uint32)):
            names, at = [], 0
            for sym, kind, count, width in lays:
                n = (sizes[count] if isinstance(count, str) else int(count)) * width * (2 if kind == "u" else 1)
                if not np.array_equal(consts[at:at + n].view(np.uint32), np.asarray(mine[at:at + n]).view(np.uint32)):
                    names.append(sym)
                at += n
            msg.append(f"packed constants differ ({', '.join(names) or 'layout'})")
    if msg:
        raise ValueError("nablaengine.jax_ffi: the model differs from the library's (the fixtures' unless "
                         "init(model=...)): " + "; ".join(msg) + ". Use the same mjlab model, or EnginePhysics(..., "
                         "use_model=True) / init(model=, foot_pairs=) to build the library for this one")
    return info


class EnginePhysics:
    """A batched physics object for a model: EnginePhysics(mjm, nworld, foot_pairs, torso_id, ...) with .step(qpos,
    qvel, warm, ctrl, friction, com), .stats() (the last forward call's high-water marks: nacon, naconmax, nefc_max,
    njmax), .nconmax / .njmax (the engine's per-world contact and constraint-row capacities) and .diagnostics() (the
    cumulative counters). nworld is the batch size stats() reports (the library serves any B); iterations default to
    mjm.opt.iterations; clamp_kv, normal, clamp_soft, grad_decay and kinematics as make_step's (grad_decay: the
    physics-only form of the gradient decay, see the module docstring; kinematics=True: .step also returns the output
    state's qpos_n, xpos, xquat, cvel, subtree_com). The model constants come from the fixtures (init()), and mjm (with
    foot_pairs and torso_id) must then be the same model (check_model, else ValueError), unless use_model=True: then
    from mjm, for either engine (nablaengine.engines: the G1 engine or the forest engine, info["engine"]; torso_id is
    the COM-offset body's id, -1 for none, the forest engine's default). Either way a model its engine does not
    support raises nablaengine.model.capability.UnsupportedModel (a ValueError) before anything runs. Other keyword options (those of a MuJoCo Warp based physics object, such as
    graph modes, capacities or a warm-started recompute) are accepted and ignored: the engine has none of them, and
    its tape replaces the recompute. params: per-world physics parameters (nablaengine.params.PhysicsParams or field
    names, e.g. ("foot_solref", "foot_solimp", "dof_damping")): .step then takes them as rand=, a (B, width) array
    (.pack_rand(**values); .rand_layout(): {field: (offset, width)}), and com stays (B, com_words - param_words): (B, 3)
    without engine extras (info["com_layout"]). max_contacts, max_rows:
    the engine's contact and constraint-row capacity per world (init(); MuJoCo Warp's nconmax / njmax options are
    still ignored: their meaning differs between versions). actuator: an actuator model (init(); nablaengine.actuators,
    e.g. "unitree_g1", or "bam": then .step(qpos, qvel, warm, ctrl, friction, com, act) -> (qpos', qvel', warm',
    act'), .initial_act(); None: off); motor_limits: its permanent alias. contact_forces, foot_wrench, contact_frame: the
    contact output's options (init()); contacts=True: .step also returns the contact output after warm' (make_step;
    contact_table() decodes it).
    cone_mu, impulse_clip: the backward's contact-gradient surrogates (backward(); either set builds the library with
    init(contact_surrogate=True), the forest engine only)."""

    def __init__(self, mjm=None, nworld=None, foot_pairs=None, torso_id=None, *, iterations=None, substeps=SUBSTEPS,
                 clamp_kv=CLAMP_KV, normal=NORMAL, clamp_soft=None, grad_decay=GRAD_DECAY, kinematics=False,
                 use_model=False, params=None, max_contacts=None, max_rows=None, motor_limits=None,
                 contact_forces=False, actuator=None, cone_mu=0.0, impulse_clip=None, foot_wrench=None,
                 contact_frame=False, contacts=False, **_ignored):
        from nablaengine.params import as_params
        self.params = as_params(params)
        kw = {"params": self.params} if self.params else {}
        kw.update({k: v for k, v in (("max_contacts", max_contacts), ("max_rows", max_rows),
                                     ("motor_limits", motor_limits), ("actuator", actuator)) if v is not None})
        if contact_forces:
            kw["contact_forces"] = contact_forces
        if foot_wrench not in (None, False):
            kw["foot_wrench"] = foot_wrench
        if contact_frame:
            kw["contact_frame"] = True
        if _sur(cone_mu, impulse_clip) is not None:
            kw["contact_surrogate"] = True
        if use_model:
            self.info = init(model=mjm, foot_pairs=foot_pairs, **kw)
            if torso_id is not None:
                check_model(mjm, foot_pairs, torso_id)
        else:
            self.info = init(**kw)
            if mjm is not None:
                check_model(mjm, foot_pairs, torso_id)
        self.nworld = None if nworld is None else int(nworld)
        self.nconmax, self.njmax = int(self.info["maxcon"]), int(self.info["nefc"])
        self.iterations = int(iterations or (mjm.opt.iterations if mjm is not None else ITERATIONS))
        self.options = dict(iterations=self.iterations, substeps=int(substeps), clamp_kv=int(clamp_kv),
                            normal=int(normal), clamp_soft=_soft(clamp_kv, clamp_soft),
                            grad_decay=float(np.float32(grad_decay)), kinematics=bool(kinematics),
                            cone_mu=float(np.float32(cone_mu or 0.0)),
                            impulse_clip=None if impulse_clip is None else float(np.float32(impulse_clip)))
        self.step = make_step(self.iterations, int(substeps), int(clamp_kv), int(normal), clamp_soft, grad_decay,
                              kinematics, cone_mu=cone_mu, impulse_clip=impulse_clip,
                              **({"contacts": True} if contacts else {}))
        if self.params:
            import jax.numpy as jnp
            inner = self.step

            def step(qpos, qvel, warm, ctrl, friction, com, rand):
                return inner(qpos, qvel, warm, ctrl, friction, jnp.concatenate([com, rand], axis=-1))
            self.step = step

    def initial_act(self, batch=None, vin0=None, drop=0.0):
        """A BAM build's initial actuator state rows (B, info["act_words"]) float32 (actuators.bam.initial_state):
        zero torques, supply vin0 (default the servo model's nominal voltage), drop gain drop; .step then takes it as
        its last argument and returns act' after warm'."""
        if not self.info.get("act_words"):
            raise ValueError("nablaengine.jax_ffi.EnginePhysics: this build has no actuator state (actuator='bam')")
        from nablaengine._optional import BAM, load
        _bam = load("nablaengine.actuators", BAM, "bam")
        B = int(batch if batch is not None else self.nworld)
        return _bam.initial_state(self.info["nv"], B, self.info["bam"]["vin_nom"] if vin0 is None else vin0, drop)

    def rand_layout(self):
        """{field: (offset, width)} of .step's rand rows (per-world parameters)."""
        return self.params.layout(int(self.info["nv"]))

    def pack_rand(self, **values):
        """.step's rand (B, width) float32 from per-field arrays (nablaengine.params.PhysicsParams.pack)."""
        return self.params.pack(int(self.info["nv"]), **values)

    def stats(self):
        """High-water marks of the last forward call with this batch size (host sync; call outside jit), with MuJoCo
        Warp's names: nacon (contacts of the last substep, summed over the worlds), naconmax (nconmax x worlds),
        nefc_max (constraint rows of the most loaded world), njmax. A read: nothing is reset."""
        r = last_forward(self.nworld)
        nw = self.nworld if self.nworld is not None else r["worlds"]
        return {"nacon": r["contacts"], "naconmax": self.nconmax * nw, "nefc_max": r["rows_max"], "njmax": self.njmax}

    def diagnostics(self, reset=True):
        """The cumulative diagnostic counters since the last reset (read_diagnostics; host sync, call outside jit)."""
        return read_diagnostics(reset)


class _Module(types.ModuleType):
    """jax_ffi's names from sources and compiler are re-exported; assigning one here (a script that swaps
    jax_ffi.VARIANTS, library_sources or _build) assigns it in its home module too, so the code there sees it."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        home = _HOME.get(name)
        if home is not None:
            setattr(home, name, value)


_HOME = dict({n: sources for n in sources.__all__}, **{n: compiler for n in compiler.__all__})
sys.modules[__name__].__class__ = _Module
