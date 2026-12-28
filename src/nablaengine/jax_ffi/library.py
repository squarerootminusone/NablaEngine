"""The step library of a process: built or loaded, its constants uploaded and its XLA FFI targets registered (init),
and the state the other files of jax_ffi read (_STATE)."""
import ctypes
import functools
import sys
import threading

import mujoco
import numpy as np

from nablaengine import config
from nablaengine.codegen import cuda, ffi_common as _ffi_common
from nablaengine.codegen.compiler import STATS, _build, real_dtype
from nablaengine.codegen.sources import (FWD_UNIT, FWD_VARIANT, VARIANTS, _anchor_words, _iw_hoist, _muscle_build, _tag,
                                         con_words, contact_info)
from nablaengine.testing import provenance

ITERATIONS, SUBSTEPS = 10, 4
CLAMP_KV, NORMAL = FWD_VARIANT
CLAMP_SOFT, GRAD_DECAY = 0.2, 1.0
_LOCK = threading.Lock()
_STATE = {}
_CYP_DONE = set()
_AGP_DONE = set()


def ensure_jax_ffi():
    """jax.ffi on every supported JAX: jax older than 0.5.0 (e.g. 0.4.38 of JetPack 5's jetson-containers) has the same
    FFI API (include_dir, pycapsule, register_ffi_target, ffi_call) only as jax.extend.ffi; it is then also exposed as
    jax.ffi. A no-op on jax 0.5.0 or newer."""
    import jax
    if not hasattr(jax, "ffi"):
        from jax.extend import ffi
        jax.ffi = sys.modules["jax.ffi"] = ffi


def _com_words():
    return int(_STATE["info"].get("com_words", 3)) if _STATE else 3


def _info_words():
    return int(_STATE["info"].get("info_words", 4)) if _STATE else 4


_model = _ffi_common.resolve_model


def _pool_reserve(pool, done, B, substeps):
    """Reserve per-device GPU scratch pool memory (`agp` or `cyp`) for B worlds and substeps at trace time."""
    import jax
    key = (int(B), int(substeps))
    if key in done:
        return
    lib = _STATE["lib"]
    bytes_fn = getattr(lib, f"{_tag(FWD_VARIANT)}_{pool}_bytes")
    bytes_fn.restype = ctypes.c_longlong
    bytes_fn.argtypes = [ctypes.c_int, ctypes.c_int]
    res_fn = getattr(lib, f"dk_{pool}_reserve")
    res_fn.argtypes = [ctypes.c_int, ctypes.c_longlong]
    nb = int(bytes_fn(int(B), int(substeps)))
    for d in jax.local_devices():
        if d.platform == "gpu":
            rc = res_fn(int(d.local_hardware_id), nb)
            if rc:
                raise RuntimeError(f"nablaengine.jax_ffi: dk_{pool}_reserve({d}, {nb}) failed ({rc})")
    done.add(key)


def _agp_reserve(B, substeps):
    """Reserve pooled BB/CB dual memory for B worlds and substeps at trace time."""
    _pool_reserve("agp", _AGP_DONE, B, substeps)


def _cyp_reserve(B, substeps):
    """Reserve cylinder CCD pool memory for B worlds and substeps on every JAX GPU device."""
    _pool_reserve("cyp", _CYP_DONE, B, substeps)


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
         foot_wrench=None, contact_frame=False, noslip_pairs=None, foot_normal=False,
         capacity_diag=False):
    """Load or build the CUDA library for a MuJoCo model, upload model constants, and register JAX XLA FFI targets.

    Idempotent for the same model configuration; calling with a different model raises. Unsupported models raise
    ``nablaengine.model.capability.UnsupportedModel`` before compilation (``$DK_ALLOW_UNSUPPORTED`` turns listed codes
    into warnings for experiments; see ``docs/configuration.md``).

    Args:
        model_dir: Fixtures directory (default ``$DK_FIXTURES`` or ``fixtures/mjlab``).
        model, foot_pairs: Explicit ``MjModel`` and its foot-floor pair indices instead of ``model_dir``.
        terrain: ``nablaengine.contact.terrain.TerrainConfig`` for terrain builds (``set_terrain()`` / ``raycast()``).
        com_body: Body taking the per-world COM offset (default ``torso_link`` for G1-class models; ``None`` otherwise).
        params: Per-world physics parameters (``PhysicsParams`` or field names) packed into ``com`` after the COM offset.
        max_contacts, max_rows: Per-world contact and constraint-row capacities (up to 64/1023 on G1, 511/4095 on forest).
        actuator, motor_limits: Optional actuator model (``"unitree_g1"``, ``MotorLimits``, ``Actuators``, or ``"bam"``).
        contact_forces: Contact table output mode (``False``, ``True``/``"last"``, or ``"substeps"``; see ``docs/api.md``).
        contact_surrogate: Enable backward contact-gradient surrogates (``cone_mu``, ``impulse_clip``; forest only).
        foot_wrench: Per-substep summed foot contact wrench (``True`` for G1 ankle-roll links, or body names/ids).
        contact_frame: Append contact frame tangent ``t1`` (3 words) to the contact table.
        contact_grad: Make the contact output differentiable via ``backward(g_contacts=...)`` (forest only).
        noslip_pairs: Restrict noslip pass to listed contact pairs (``None`` for all contacts; forest only).
        foot_normal: Split foot normal force into heel/toe weights (requires ``foot_offset`` parameter; forest only).
        capacity_diag: Widen forward ``info`` from 4 to 6 words to report pre-truncation contact/row counts.

    Returns:
        Metadata dict with ``engine``, ``path``, ``key``, ``arch``, ``com_layout``, ``com_words``, ``rec_words``,
        ``maxcon``, ``nefc``, ``con_words``, ``info_words``, ``forward``, ``arch_flags``, and ``config``.
    """
    import jax
    from nablaengine.engine.per_world.params import as_params
    from nablaengine.components.actuators.torque_speed import spec as actuators
    from nablaengine.engine.backward import tape as _tape
    ensure_jax_ffi()
    params, act = as_params(params), actuators.resolve(actuator, motor_limits, "jax_ffi.init")
    motor = act.motor if act is not None else None
    with _LOCK:
        if (_STATE and model_dir is None and model is None and terrain is None and not params and max_contacts is None
                and max_rows is None and act is None and not contact_forces and not contact_surrogate
                and foot_wrench is None and not contact_frame
                and noslip_pairs is None and not foot_normal and not capacity_diag):
            return _STATE["info"]
        arch = _arch()
        ctx = _ffi_common.prepare_build(
            "jax_ffi.init", arch, model_dir, model, foot_pairs, terrain, com_body, params, max_contacts, max_rows,
            motor_limits, contact_forces, actuator, contact_surrogate, foot_wrench, contact_frame,
            noslip_pairs, foot_normal, capacity_diag, resolved=(params, act))
        m, fp, com = ctx["m"], ctx["fp"], ctx["com"]
        mc, nefc, mkey, akey, cspec = ctx["mc"], ctx["nefc"], ctx["mkey"], ctx["akey"], ctx["cspec"]
        contact_forces, nsp, plan, rec, chash = (ctx["contact_forces"], ctx["nsp"], ctx["plan"], ctx["rec"],
                                                 ctx["chash"])
        units, consts, defines, unit_arch = plan["units"], plan["consts"], plan["defines"], plan["unit_arch"]
        split = plan["split"]
        if _STATE:
            if (_STATE["consts_hash"] != chash or _STATE["info"].get("terrain") != (terrain.key() if terrain else None)
                    or _STATE["info"].get("params") != (params.key() if params else None)
                    or _STATE["info"].get("motor_limits") != mkey or _STATE["info"].get("actuator") != akey
                    or _STATE["info"]["con_words"] != con_words(m, contact_forces)
                    or _STATE["info"].get("contact_forces") != contact_info(m, cspec)
                    or bool(_STATE["info"].get("contact_surrogate")) != bool(contact_surrogate)
                    or bool(_STATE["info"].get("capacity_diag")) != bool(capacity_diag)
                    or _STATE["info"].get("noslip_pairs") != (list(nsp) if nsp is not None else None)
                    or (_STATE["info"]["maxcon"], _STATE["info"]["nefc"]) != (mc, nefc)):
                raise RuntimeError("nablaengine.jax_ffi: already initialised with another model, terrain build, "
                                   "capacity, actuator model, or contact_forces (one per process)")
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
        for v, row in zip(VARIANTS, sz):
            assert tuple(row[2:9]) == (rec, m.nq, m.nv, mc, v[0], v[1], _tape.layout(m)["flags"][0]), (v, row)
        lib.dk_launch_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
        lib.dk_last_slots.argtypes = [ctypes.c_void_p]
        from nablaengine.codegen import ffi_cmdbuf
        cmdbuf = ffi_cmdbuf.enabled(act=_muscle_build(m))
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
        if _muscle_build(m):
            for kind, sym in (("step_act", "DkStepAct"), ("fwd_act", "DkStepFwdAct"), ("bwd_act", "DkStepBwdAct")):
                targets[kind] = f"dk_{kind}_{key[:8]}"
                jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        if contact_surrogate:
            for kind, sym in (("bwd_sur", "DkStepBwdSur"), ("bwd_sur_kin", "DkStepBwdSurKin")):
                targets[kind] = f"dk_{kind}_{key[:8]}"
                jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        if terrain is not None:
            targets["rays"] = f"dk_rays_{key[:8]}"
            jax.ffi.register_ffi_target(targets["rays"], jax.ffi.pycapsule(lib.DkTerrainRays), platform="CUDA")
            lib_units = [_tag(v) for v in VARIANTS] + ([FWD_UNIT] if split else [])
            for u in lib_units:
                getattr(lib, f"{u}_set_terrain").argtypes = [ctypes.c_int, ctypes.c_void_p]
        torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com) if com else -1
        commit, dirty = provenance.source_commit()
        info = dict(ctx["base_info"], path=str(path), key=key, built=built, commit=commit, dirty=dirty,
                    anchor_words=_anchor_words(mc), terrain_units=lib_units if terrain is not None else None,
                    sizeof_sim=int(sz[0, 0]), sizeof_adj={_tag(v): int(r[1]) for v, r in zip(VARIANTS, sz)},
                    torso_id=int(torso), ffi_cmdbuf=cmdbuf, iw_hoist=_iw_hoist(m, params),
                    cy_pool=hasattr(lib, "dk_cyp_reserve"), adj_geom_pool=hasattr(lib, "dk_agp_reserve"))
        if unit_arch or arch in cuda.N7_VIRTUAL:
            info["front_end"] = {k: cuda.nvvm_version(cuda.virtual_arch(u, arch) or "compute_" + arch[3:])
                                 for k, u in (("forward", "forward"), ("adjoint", None))}
        _STATE.update(lib=lib, targets=targets, info=info, consts_hash=chash, consts=consts, m=m,
                      params=params, terrain_cfg=terrain)
        import atexit
        from .counters import _exit_report
        atexit.register(_exit_report)
        return info


@functools.wraps(_init)
def init(*args, **kwargs):
    with config.frozen():  # one DK_* snapshot for the whole build (recorded as info['config'])
        return _init(*args, **kwargs)


def rec_words():
    """Words (float32) per tape record (one world, one substep): 1472 for the mjlab model."""
    return init()["rec_words"]


def tape_bytes(nworld, substeps=SUBSTEPS, steps=1):
    """Bytes of the tape residuals of `steps` control steps (a differentiated rollout of H steps keeps H of them)."""
    return np.dtype(real_dtype()).itemsize * rec_words() * substeps * nworld * steps


def warm_words():
    """Words of the warm buffer per world: nv, plus the friction anchors' table with DK_ANCHOR (forest_engine.anchor).
    A zero buffer is a cold start without anchors."""
    info = init()
    return int(info["nv"]) + int(info.get("anchor_words", 0))


def _check(name, x, shape):
    if x.dtype != real_dtype() or tuple(x.shape) != tuple(shape):
        raise TypeError(f"nablaengine.jax_ffi: {name} must be {np.dtype(real_dtype()).name} {tuple(shape)}, got {x.dtype} {tuple(x.shape)}")
