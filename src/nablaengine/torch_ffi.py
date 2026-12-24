"""PyTorch interface of the engine: the same CUDA library and semantics as nablaengine.jax_ffi, on torch's current CUDA
stream."""
import ctypes
import hashlib
import json
import math
import threading

import numpy as np
from nablaengine._shared import _yaw_rotation, grid_pattern  # noqa: F401 (also this module's API)
from nablaengine import _ffi_common, config, sources
from nablaengine._torch_build import (  # noqa: F401 (re-exported API)
    ARTIFACT_VERSION, SOURCES, TORCH_UNIT, _BUILT, _STALE_IGNORE, _artifact_path, _build,
    _check_supported_env, _err, _stale, _torch_unit, build, cache_dir, sources_sha256,
)

ITERATIONS, SUBSTEPS, CLAMP_KV, NORMAL = 10, 4, 0, 3
CLAMP_SOFT, GRAD_DECAY = 0.2, 1.0
DIAG = sources.DIAG
OVERFLOW_CONTACTS, OVERFLOW_ROWS = sources.OVERFLOW_CONTACTS, sources.OVERFLOW_ROWS
_OVERFLOW_WARN = [config.env.get("DK_OVERFLOW_WARN", "0") not in ("", "0")]
_ns_dep = sources._ns_dep
NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT, NONFINITE_SHIFT = (
    sources.NONFINITE_QPOS, sources.NONFINITE_QVEL, sources.NONFINITE_CTRL, sources.NONFINITE_COT, sources.NONFINITE_SHIFT)
VARIANTS = sources.VARIANTS
FWD_UNIT = "dk_fwd"
_tag = sources._tag


_LOCK = threading.Lock()
_STATE = {}
_READY = set()
_DIAG = {}
_DIAG_ON = [True]


def init(device=None, artifact=None, model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None,
         params=None, max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
         contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
         foot_normal=False, capacity_diag=False):
    """Load the library and upload the model constants to device (default torch's current CUDA device); idempotent
    per device, one library per process. The library comes from an artifact (build()): artifact (a .json path),
    else $DK_TORCH_ARTIFACT, else the cache's current artifact for the GPU's architecture. Loading an artifact needs
    torch, NumPy and the NVIDIA driver only: no nvcc, mujoco or JAX. Without a usable artifact (none, or one of other
    package sources), init() builds one first (mujoco and nvcc needed then). model_dir / model / foot_pairs: another
    model than the default (as jax_ffi.init): built (or found in the cache) for it, not made current. Returns the
    artifact's facts (path, key, arch, sizes, ...; engine, adj_stage, com_body, com_layout as jax_ffi.init's, lists
    for tuples). The first call on a device synchronizes it once: call this
    before capturing a CUDA graph. terrain: a nablaengine.terrain.TerrainConfig: a terrain build (in progress;
    set_terrain() uploads the terrain data; raycast() measures it). params: per-world physics parameters
    (nablaengine.params.PhysicsParams or field names; com is then (B, info["com_words"]), as jax_ffi.init).
    max_contacts, max_rows: the contact and constraint-row capacity per world (as jax_ffi.init; info["maxcon"] /
    info["nefc"]). actuator: an actuator model (nablaengine.actuators, e.g. "unitree_g1"; as jax_ffi.init;
    info["actuator"], info["motor_limits"]); motor_limits: its permanent alias. contact_forces: the contact table with
    the forces (as jax_ffi.init; info["con_words"] 12; "substeps", foot_wrench, contact_frame as jax_ffi.init,
    info["contact_forces"]). contact_surrogate: the backward's contact-gradient surrogates
    (as jax_ffi.init; step / backward cone_mu=, impulse_clip=). contact_grad: the contact output's VJP (as
    jax_ffi.init: step(contacts=True) returns a differentiable contact output, backward(g_contacts=)). foot_normal:
    the foot / toe-weight contact words and contact_table()'s foot_normal (as jax_ffi.init). capacity_diag: the forward
    info's capacity counts, info (B, 6) (as jax_ffi.init; capacity_counts())."""
    import torch
    dev = _device_index(device)
    with _LOCK:
        if not _STATE:
            _load(torch, dev, artifact, model_dir, model, foot_pairs, terrain, com_body, params, max_contacts, max_rows,
                  motor_limits, contact_forces, actuator, contact_surrogate, foot_wrench, contact_frame, contact_grad, noslip_pairs,
                  foot_normal, capacity_diag)
        elif (artifact is not None or model_dir is not None or model is not None or terrain is not None
              or params is not None or max_contacts is not None or max_rows is not None
              or motor_limits is not None or actuator is not None or contact_forces or contact_surrogate
              or foot_wrench not in (None, False) or contact_frame or contact_grad
              or noslip_pairs is not None or foot_normal or capacity_diag):
            raise _err("init(artifact / model ...) after the library is loaded: one library per process", RuntimeError)
        cc = torch.cuda.get_device_capability(dev)
        want_arch = config.env.get("DK_ARCH") or f"sm_{cc[0]}{cc[1]}"
        if want_arch != _STATE["info"]["arch"]:
            raise _err(f"cuda:{dev} wants {want_arch}, the loaded library is {_STATE['info']['arch']} (one "
                       "architecture per process)", RuntimeError)
        if dev not in _READY:
            _upload(dev)
        return _STATE["info"]


def _load(torch, dev, artifact, model_dir, model, foot_pairs, terrain=None, com_body=None, params=None,
          max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
          contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
          foot_normal=False, capacity_diag=False):
    _check_supported_env()
    cc = torch.cuda.get_device_capability(dev)
    arch = config.env.get("DK_ARCH") or f"sm_{cc[0]}{cc[1]}"
    if (model_dir is not None or model is not None or terrain is not None or params or max_contacts is not None
            or max_rows is not None or motor_limits is not None or actuator is not None or contact_forces
            or contact_surrogate or foot_wrench not in (None, False) or contact_frame or contact_grad
            or noslip_pairs is not None or foot_normal or capacity_diag):
        js = build(arch, model_dir, model, foot_pairs, set_current=False, terrain=terrain, com_body=com_body,
                   params=params, max_contacts=max_contacts, max_rows=max_rows, motor_limits=motor_limits,
                   contact_forces=contact_forces, actuator=actuator, contact_surrogate=contact_surrogate,
                   foot_wrench=foot_wrench, contact_frame=contact_frame, contact_grad=contact_grad,
                   noslip_pairs=noslip_pairs, **({"foot_normal": True} if foot_normal else {}),
                   **({"capacity_diag": True} if capacity_diag else {}))
    else:
        js = _artifact_path(arch, artifact)
        why = _stale(js, arch)
        if why and artifact is not None:
            raise _err(f"artifact {js}: {why}", RuntimeError)
        if why:
            try:
                js = build(arch)
            except ImportError as e:
                raise _err(f"no usable artifact for {arch} ({why}), and building one needs mujoco 3.17 and nvcc: "
                           f"run `python -m nablaengine.torch_ffi build` where they are installed, or set "
                           f"DK_TORCH_ARTIFACT ({e})", RuntimeError) from e
    meta = json.loads(js.read_text())
    consts = np.ascontiguousarray(np.load(js.parent / meta["consts"]), np.float32)
    if hashlib.sha256(consts.tobytes()).hexdigest() != meta["consts_sha256"]:
        raise _err(f"{meta['consts']} does not match its artifact {js}", RuntimeError)
    lib = ctypes.cdll.LoadLibrary(str(js.parent / meta["library"]))
    info = dict(meta, path=str(js.parent / meta["library"]), artifact=str(js))
    info.setdefault("actuator", None)
    info.setdefault("act_words", 0)
    info.setdefault("act_layout", None)
    info.setdefault("bam", None)
    info.setdefault("contact_surrogate", False)
    info.setdefault("noslip_pairs", None)
    info.setdefault("contact_forces", None)
    info.setdefault("capacity_diag", False)
    info.setdefault("info_words", 4)
    fns = _bind(lib, info)
    m, params = _BUILT.get(str(js), (None, None))
    _STATE.update(lib=lib, info=info, fns=fns, consts=consts, off_flags=int(meta["off_flags"]), m=m, params=params)
    import atexit
    atexit.register(_exit_report)
    _custom_ops()


_TERRAIN = {}


def set_terrain(terrain, device=None, cell=1.0):
    """Upload a nablaengine.terrain.Terrain to device (default the current one) for a terrain build (init(terrain=));
    replaces the previous one on that device. cell: the broad-phase grid's cell size in metres."""
    import torch
    dev = _device_index(device)
    init(dev)
    if "set_terrain" not in _STATE["fns"]:
        raise _err("set_terrain needs a terrain build: init(terrain=TerrainConfig(...))", RuntimeError)
    packed = terrain.pack(cell)
    _ffi_common.terrain_material_check(packed, _STATE["info"])
    packed["material"] = terrain.material_upload(_STATE["info"].get("terrain"))
    _STATE["terrain_sand"] = packed["sand"]
    order = _ffi_common.TERRAIN_ORDER
    with torch.cuda.device(dev):
        tens = {k: torch.from_numpy(np.ascontiguousarray(packed[k]).reshape(-1)).to(f"cuda:{dev}") for k in order}
        for k in order:
            if tens[k].numel() == 0:
                tens[k] = torch.zeros(1, dtype=tens[k].dtype, device=f"cuda:{dev}")
        ptrs = (ctypes.c_void_p * 9)(*[tens[k].data_ptr() for k in order])
        torch.cuda.synchronize(dev)  # wait for in-flight kernels before overwriting g_ter and dropping old buffers
        for f in _STATE["fns"]["set_terrain"]:
            _rc(f(dev, ctypes.cast(ptrs, ctypes.c_void_p)), "the terrain upload")
    _TERRAIN[dev] = tens




def raycast(pos, rot, offsets, directions, alignment="base", max_distance=10.0):
    """Height scan / depth rays against the terrain of a terrain build (set_terrain), as mjlab's RayCastSensor: rays
    from the frame at pos (B, 3) with rotation rot (B, 3, 3; e.g. a body's from kinematics()), pattern offsets and unit
    directions (N, 3) in the frame (grid_pattern), alignment "base" (the frame's rotation), "yaw" (its yaw only) or
    "world" (none). Returns dict(distances (B, N): to the nearest terrain hit, -1 for none or beyond max_distance,
    normals_w (B, N, 3): its world normal (0 for none), hit_pos_w (B, N, 3): the hit (the ray origin for none)).
    Only the terrain is hit (not the robot's geoms); forward only (no gradient). Intersections are MuJoCo Warp's
    ray_box / ray_hfield."""
    import torch
    dev = _device_index(pos.device)
    init(dev)
    if "terrain_rays" not in _STATE["fns"]:
        raise _err("raycast needs a terrain build: init(terrain=TerrainConfig(...)) and set_terrain()", RuntimeError)
    R = _ffi_common.raycast_rotation(
        rot, alignment, _yaw_rotation,
        lambda r: torch.eye(3, device=r.device, dtype=r.dtype).unsqueeze(0).expand(r.shape[0], -1, -1))
    B, N = pos.shape[0], offsets.shape[0]
    origins = (pos.unsqueeze(1) + torch.einsum("bij,nj->bni", R, offsets)).contiguous()
    rays = torch.einsum("bij,nj->bni", R, directions).contiguous()
    dist = torch.empty((B, N), dtype=torch.float32, device=pos.device)
    nrm = torch.empty((B, N, 3), dtype=torch.float32, device=pos.device)
    with torch.cuda.device(dev):
        st = torch.cuda.current_stream(dev).cuda_stream
        _rc(_STATE["fns"]["terrain_rays"](st, B * N, origins.data_ptr(), rays.data_ptr(), float(max_distance),
                                          dist.data_ptr(), nrm.data_ptr()), "the terrain rays")
    hit = dist >= 0
    hit_pos = torch.where(hit.unsqueeze(-1), origins + rays * dist.clamp(min=0).unsqueeze(-1), origins)
    return dict(distances=dist, normals_w=nrm, hit_pos_w=hit_pos)

def _device_index(device):
    import torch
    if device is None:
        return torch.cuda.current_device()
    d = torch.device(device)
    if d.type != "cuda":
        raise _err(f"device must be a CUDA device, got {d}")
    return torch.cuda.current_device() if d.index is None else d.index


def _bind(lib, info):
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    fwd = info["forward_unit"]
    fns = dict(forward=getattr(lib, f"{fwd}_forward"), work_bytes=getattr(lib, f"{fwd}_work_bytes"),
               kin=getattr(lib, f"{fwd}_kinematics"), kin_vjp=getattr(lib, f"{fwd}_kinematics_vjp"))
    fns["forward"].argtypes = [vp, i32] + [vp] * 6 + [i32, i32] + [vp] * (9 if info.get("act_words") else 7)
    fns["work_bytes"].argtypes, fns["work_bytes"].restype = [i32], ctypes.c_longlong
    fns["kin"].argtypes = [vp, i32] + [vp] * 8
    fns["kin_vjp"].argtypes = [vp, i32] + [vp] * 12
    fns["adjoint"] = {}
    for v in VARIANTS:
        t = _tag(v)
        f = getattr(lib, f"{t}_adjoint")
        f.argtypes = ([vp, i32, i32] + [vp] * 9 + [vp, f32] + ([vp] * 3 if info.get("act_words") else [])
                      + ([f32, f32] if info.get("contact_surrogate") else [])
                      + ([vp] if info.get("contact_grad") else []))
        fns["adjoint"][v] = f
        sz = np.zeros(9, np.int64)
        getattr(lib, f"{t}_sizes").argtypes = [vp]
        getattr(lib, f"{t}_sizes")(sz.ctypes.data)
        want = (info["rec_words"], info["nq"], info["nv"], info["maxcon"], v[0], v[1], info["off_flags"])
        if tuple(int(x) for x in sz[2:9]) != tuple(int(x) for x in want):
            raise _err(f"unit {t}: compiled sizes {sz.tolist()} do not match the artifact {want}", RuntimeError)
    units = [_tag(v) for v in VARIANTS] + ([fwd] if fwd == FWD_UNIT else [])
    fns["upload"] = []
    for u in units:
        f = getattr(lib, f"{u}_upload")
        f.argtypes = [vp, vp]
        fns["upload"].append((u, f))
    if info.get("terrain"):
        fns["set_terrain"] = []
        for u in units:
            f = getattr(lib, f"{u}_set_terrain")
            f.argtypes = [i32, vp]
            fns["set_terrain"].append(f)
        fns["terrain_rays"] = getattr(lib, f"{units[0]}_terrain_rays")
        fns["terrain_rays"].argtypes = [vp, i32, vp, vp, f32, vp, vp]
    for name in ("dk_torch_diag_fwd", "dk_torch_diag_bwd"):
        fns[name] = getattr(lib, name)
    fns["dk_torch_diag_fwd"].argtypes = [vp, vp, i32, i32, i32, vp, vp]
    fns["dk_torch_diag_bwd"].argtypes = [vp, vp, i32] + [vp] * 6
    return fns


def _upload(dev):
    import torch
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            raise _err(f"the model constants are not on cuda:{dev} yet: call torch_ffi.init({dev}) before capturing a "
                       "CUDA graph", RuntimeError)
        st = torch.cuda.current_stream(dev)
        c = _STATE["consts"]
        for unit, f in _STATE["fns"]["upload"]:
            rc = f(c.ctypes.data, st.cuda_stream)
            if rc:
                raise _err(f"constant upload of {unit} on cuda:{dev} failed ({rc})", RuntimeError)
        st.synchronize()
        _DIAG[dev] = torch.zeros(len(DIAG), dtype=torch.int64, device=f"cuda:{dev}")
    _READY.add(dev)


def _ready(t):
    dev = t.device.index
    if dev not in _READY:
        init(dev)
    return dev


def _on(dev):
    import contextlib
    import torch
    return contextlib.nullcontext() if torch.cuda.current_device() == dev else torch.cuda.device(dev)


def _on_input_device(fn):
    import functools

    @functools.wraps(fn)
    def run(first, *args):
        if getattr(first, "is_cuda", False):
            with _on(first.device.index):
                return fn(first, *args)
        return fn(first, *args)
    return run


def _ptr(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _check(name, x, shape, dev, dtype=None):
    import torch
    dtype = dtype or torch.float32
    if not isinstance(x, torch.Tensor):
        raise _err(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    if x.dtype != dtype or tuple(x.shape) != tuple(shape) or x.device.type != "cuda" or not x.is_contiguous():
        raise _err(f"{name} must be a contiguous {dtype} CUDA tensor {tuple(shape)}, got {x.dtype} {tuple(x.shape)} on "
                   f"{x.device}{'' if x.is_contiguous() else ' (not contiguous)'}")
    if dev is not None and x.device.index != dev:
        raise _err(f"{name} is on {x.device}, the other tensors on cuda:{dev}")


def _rc(rc, what):
    if rc:
        raise _err(f"{what} failed (CUDA error {rc})", RuntimeError)


def _soft(clamp_kv, clamp_soft):
    return _ffi_common.validate_soft(clamp_kv, clamp_soft, CLAMP_SOFT, lambda msg: _err(msg, ValueError))


def _sur(cone_mu, impulse_clip):
    return _ffi_common.validate_surrogate(cone_mu, impulse_clip, lambda msg: _err(msg, ValueError), inf_as_zero=True)


def _com_words():
    return int(_STATE["info"].get("com_words", 3)) if _STATE else 3


def _kin_lib():
    e = _STATE["info"].get("kinematics_error")
    if e:
        raise _err(e, ValueError)


def _forest_kin(x):
    if not _STATE:
        init(x.device if getattr(x, "is_cuda", False) else None)
    info = _STATE["info"]
    if info.get("engine") != "forest" or not info.get("kinematics_error"):
        return None
    if "dq" in _STATE:
        return _STATE["dq"]
    if "fixtures" in (info.get("com_layout") or {}):
        raise _err("the kinematics outputs of a model with per-world fixture placements are not available "
                   f"({info['kinematics_error']})", ValueError)
    if _STATE.get("m") is None:
        raise _err(f"{info['kinematics_error']}; the general kinematics (nablaengine.dyn_query) need the model: load "
                   "this library with init(model=..., ...) instead of a prebuilt artifact", ValueError)
    from nablaengine import dyn_query
    dq = dyn_query.torch_init(model=_STATE["m"], foot_pairs=info["foot_pairs"], com_body=info["com_body"],
                              params=_STATE["params"], com_layout=info["com_layout"])
    if int(dq["com_words"]) != _com_words():
        raise _err(f"the general kinematics take com rows of {dq['com_words']} floats, the step {_com_words()}",
                   RuntimeError)
    _STATE["dq"] = dyn_query
    return dyn_query


def _check_kin_inputs(qpos, qvel, com):
    dev = _ready(qpos)
    nq, nv, _, _, _ = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words()))):
        _check(name, x, shape, dev)
    return dev


_LAST_CON = {}


def last_contacts(device=None):
    """The contacts of the last substep of the most recent forward / step on device (default the current one), as a
    dict of tensors over (B, maxcon): valid (pair >= 0), pair (the model's contact pair index; -1 past the world's
    contacts), dist, pos (world), normal (world, the contact frame's first axis); with the forest engine also force
    (the contact force in world coordinates, on the pair's second geom in the engine's geom order: the frame's normal
    points from the first geom to the second) and force_normal (its normal component, >= 0). Overwritten by the next
    forward on the device; not differentiable. None before any forward."""
    con = _LAST_CON.get(_device_index(device))
    return None if con is None else contact_table(con)


def contact_table(con, substeps=None):
    """The contact output of forward / step (contacts=True), (B, width), as last_contacts' dict (and as
    jax_ffi.contact_table: per-substep tables, foot wrenches, tangents, terrain element with those options)."""
    import torch
    return _ffi_common.decode_contact_table(con, _STATE["info"], substeps, _STATE.get("terrain_sand"),
                                            lambda x: x.to(torch.int32))


def _sizes():
    i = _STATE["info"]
    return i["nq"], i["nv"], i["nu"], i["nbody"], i["rec_words"]


def tape_bytes(nworld, substeps=SUBSTEPS, steps=1):
    """Bytes of the tapes of `steps` differentiated control steps."""
    if not _STATE:
        init()
    return 4 * _STATE["info"]["rec_words"] * substeps * nworld * steps



@_on_input_device
def _forward_impl(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act=None):
    import torch
    dev = _ready(qpos)
    if kinematics:
        _kin_lib()
    nq, nv, nu, nb, rec = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("warm", warm, (B, nv)),
                           ("ctrl", ctrl, (B, nu)), ("friction", friction, (B,)), ("com", com, (B, _com_words()))):
        _check(name, x, shape, dev)
    aw = int(_STATE["info"].get("act_words", 0))
    if aw and act is None:
        raise _err(f"this build has the BAM servo model: pass its state act= (B, {aw}) float32 "
                   "(nablaengine.actuators.bam.initial_state; docs/actuators.md)", ValueError)
    if not aw and act is not None:
        raise _err("act= is the state of a stateful actuator model (actuator='bam'); this build has none", ValueError)
    if aw:
        _check("act", act, (B, aw), dev)
        if kinematics:
            raise _err("kinematics=True is not available with the BAM servo model yet", ValueError)
    if substeps < 1 or substeps > 32 or iterations < 0:
        raise _err("substeps in 1..32 and iterations >= 0", ValueError)
    kw = dict(dtype=torch.float32, device=qpos.device)
    q1, v1, w1 = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw), torch.empty((B, nv), **kw)
    info = torch.empty((B, int(_STATE["info"]["info_words"])), dtype=torch.int32, device=qpos.device)
    tp = torch.empty((B, substeps * rec), **kw) if tape else torch.empty((0, substeps * rec), **kw)
    kin = _kin_empty(B, qpos.device) if kinematics else []
    oact = [torch.empty((B, aw), **kw)] if aw else []
    if B == 0:
        return [q1, v1, w1, info, tp] + kin + oact
    fns = _STATE["fns"]
    con = torch.empty((B, _con_width(substeps)), **kw)
    _LAST_CON[dev] = con
    work = torch.empty((max(int(fns["work_bytes"](B)), 1),), dtype=torch.uint8, device=qpos.device)
    st = torch.cuda.current_stream(dev).cuda_stream
    _rc(fns["forward"](st, B, *map(_ptr, (qpos, qvel, warm, ctrl, friction, com)), iterations, substeps, _ptr(q1),
                       _ptr(v1), _ptr(w1), _ptr(info), _ptr(con), _ptr(tp) if tape else None,
                       *((_ptr(act), _ptr(oact[0])) if aw else ()), _ptr(work)),
        "the forward launch")
    if kinematics:
        _rc(fns["kin"](st, B, _ptr(q1), _ptr(v1), _ptr(com), *map(_ptr, kin)), "the kinematics launch")
    if _DIAG_ON[0]:
        _diag_forward(dev, st, info, tp if tape else None, iterations, substeps)
    return [q1, v1, w1, info, tp] + kin + oact


def _kin_empty(B, device):
    import torch
    nq, _, _, nb, _ = _sizes()
    return [torch.empty(s, dtype=torch.float32, device=device) for s in
            ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]


@_on_input_device
def _backward_impl(tape, friction, com, g_qpos, g_qvel, ctrl, kin_state, kin_cot, substeps, clamp_kv, normal,
                   clamp_soft, act=None, g_act=None, cone_mu=0.0, impulse_clip=0.0, g_contacts=None):
    import torch
    dev = _ready(tape)
    if kin_state:
        _kin_lib()
    nq, nv, nu, nb, rec = _sizes()
    B = tape.shape[0]
    for name, x, shape in (("tape", tape, (B, substeps * rec)), ("friction", friction, (B,)), ("com", com, (B, _com_words())),
                           ("g_qpos", g_qpos, (B, nq)), ("g_qvel", g_qvel, (B, nv))):
        _check(name, x, shape, dev)
    v = (int(clamp_kv), int(normal))
    if v not in VARIANTS:
        raise _err(f"no adjoint variant clamp_kv={clamp_kv} normal={normal}", ValueError)
    aw = int(_STATE["info"].get("act_words", 0))
    if aw:
        if act is None:
            raise _err(f"this build has the BAM servo model: backward needs the step's input state act= (B, {aw})",
                       ValueError)
        if v[0] == 2 or kin_state:
            raise _err("the BAM servo model's adjoint: clamp_kv 0 or 1 (the same there: its servo force has no kv), "
                       "no kinematics outputs", ValueError)
        if g_act is None:
            g_act = torch.zeros((B, aw), dtype=torch.float32, device=tape.device)
        _check("act", act, (B, aw), dev)
        _check("g_act", g_act, (B, aw), dev)
    elif act is not None or g_act is not None:
        raise _err("act= / g_act= belong to a build with the BAM servo model", ValueError)
    if (v[0] == 2) != (ctrl is not None):
        raise _err("clamp_kv=2 (the soft clamp) needs the step's ctrl; 0 and 1 take none", ValueError)
    sur = _STATE["info"].get("contact_surrogate")
    if not sur and (cone_mu or impulse_clip):
        raise _err("cone_mu / impulse_clip need a library built with init(contact_surrogate=True)", ValueError)
    if ctrl is not None:
        _check("ctrl", ctrl, (B, nu), dev)
    cgrad = bool(_STATE["info"].get("contact_grad"))
    if g_contacts is not None:
        if not cgrad:
            raise _err("g_contacts needs a library built with init(contact_grad=True)", ValueError)
        _check("g_contacts", g_contacts, (B, _con_width(substeps)), dev)
    kw = dict(dtype=torch.float32, device=tape.device)
    npw = int(_STATE["info"].get("param_words", 0))
    nov = int(_STATE["info"].get("obj_vel_words", 0))
    nov += int(_STATE["info"].get("obj_mat_words", 0))
    gq, gv = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw)
    gu = torch.empty((B, nu + (npw + 1 if npw else 0) + nov), **kw)
    info = torch.empty((B,), dtype=torch.int32, device=tape.device)
    ga = [torch.empty((B, aw), **kw)] if aw else []
    if B == 0:
        return [gq, gv, gu, info] + ga
    fns = _STATE["fns"]
    st = torch.cuda.current_stream(dev).cuda_stream
    cq, cv = g_qpos, g_qvel
    if kin_state:
        q1, v1 = kin_state
        _check("qpos'", q1, (B, nq), dev)
        _check("qvel'", v1, (B, nv), dev)
        for name, x, shape in zip(("g_qpos_n", "g_xpos", "g_xquat", "g_cvel", "g_subtree_com"), kin_cot,
                                  ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))):
            _check(name, x, shape, dev)
        cq, cv = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw)
        _rc(fns["kin_vjp"](st, B, _ptr(q1), _ptr(v1), _ptr(com), *map(_ptr, kin_cot), _ptr(g_qpos), _ptr(g_qvel),
                           _ptr(cq), _ptr(cv)), "the kinematics VJP launch")
    _rc(fns["adjoint"][v](st, B, substeps, _ptr(tape), _ptr(friction), _ptr(com), _ptr(cq), _ptr(cv), _ptr(gq),
                          _ptr(gv), _ptr(gu), _ptr(info), _ptr(ctrl), ctypes.c_float(clamp_soft),
                          *((_ptr(act), _ptr(g_act), _ptr(ga[0])) if aw else ()),
                          *((ctypes.c_float(cone_mu), ctypes.c_float(impulse_clip if impulse_clip else math.inf))
                            if sur else ()), *((_ptr(g_contacts),) if cgrad else ())),
        "the adjoint launch")
    if _DIAG_ON[0]:
        _diag_backward(dev, st, gq, gv, gu, cq, cv, info)
    return [gq, gv, gu, info] + ga


@_on_input_device
def _kinematics_impl(qpos, qvel, com):
    import torch
    dev = _ready(qpos)
    _kin_lib()
    nq, nv, _, _, _ = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words()))):
        _check(name, x, shape, dev)
    out = _kin_empty(B, qpos.device)
    if B:
        st = torch.cuda.current_stream(dev).cuda_stream
        _rc(_STATE["fns"]["kin"](st, B, _ptr(qpos), _ptr(qvel), _ptr(com), *map(_ptr, out)), "the kinematics launch")
    return out


@_on_input_device
def _kinematics_backward_impl(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
    import torch
    dev = _ready(qpos)
    _kin_lib()
    nq, nv, _, nb, _ = _sizes()
    B = qpos.shape[0]
    for name, x, shape in (("qpos", qpos, (B, nq)), ("qvel", qvel, (B, nv)), ("com", com, (B, _com_words())),
                           ("g_qpos_n", g_qpos_n, (B, nq)), ("g_xpos", g_xpos, (B, nb, 3)),
                           ("g_xquat", g_xquat, (B, nb, 4)), ("g_cvel", g_cvel, (B, nb, 6)),
                           ("g_subtree_com", g_subtree_com, (B, nb, 3))):
        _check(name, x, shape, dev)
    kw = dict(dtype=torch.float32, device=qpos.device)
    gq, gv = torch.empty((B, nq), **kw), torch.empty((B, nv), **kw)
    if B:
        st = torch.cuda.current_stream(dev).cuda_stream
        _rc(_STATE["fns"]["kin_vjp"](st, B, _ptr(qpos), _ptr(qvel), _ptr(com), _ptr(g_qpos_n), _ptr(g_xpos),
                                     _ptr(g_xquat), _ptr(g_cvel), _ptr(g_subtree_com), None, None, _ptr(gq), _ptr(gv)),
            "the kinematics VJP launch")
    return [gq, gv]


_OPS = {}
_IMPL = dict(forward=lambda *a: _forward_impl(*a), backward=lambda *a: _backward_impl(*a),
             kinematics=lambda *a: _kinematics_impl(*a), kinematics_backward=lambda *a: _kinematics_backward_impl(*a))


def _ops():
    import torch
    if not torch.compiler.is_compiling():
        return _IMPL
    return _custom_ops()


def _custom_ops():
    if _OPS:
        return _OPS
    import torch
    from typing import List, Optional
    from torch import Tensor

    @torch.library.custom_op("nablaengine::forward", mutates_args=())
    def forward_op(qpos: Tensor, qvel: Tensor, warm: Tensor, ctrl: Tensor, friction: Tensor, com: Tensor,
                   iterations: int, substeps: int, tape: bool, kinematics: bool,
                   act: Optional[Tensor] = None) -> List[Tensor]:
        return _forward_impl(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act)

    @forward_op.register_fake
    def _(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, kinematics, act=None):
        nq, nv, _, nb, rec = _fake_sizes()
        B = qpos.shape[0]
        out = [qpos.new_empty((B, nq)), qpos.new_empty((B, nv)), qpos.new_empty((B, nv)),
               qpos.new_empty((B, int(_STATE["info"].get("info_words", 4))), dtype=torch.int32),
               qpos.new_empty((B if tape else 0, substeps * rec))]
        if kinematics:
            out += [qpos.new_empty(s) for s in ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]
        if act is not None:
            out.append(act.new_empty(act.shape))
        return out

    @torch.library.custom_op("nablaengine::backward", mutates_args=())
    def backward_op(tape: Tensor, friction: Tensor, com: Tensor, g_qpos: Tensor, g_qvel: Tensor,
                    ctrl: Optional[Tensor], kin_state: List[Tensor], kin_cot: List[Tensor], substeps: int,
                    clamp_kv: int, normal: int, clamp_soft: float, act: Optional[Tensor] = None,
                    g_act: Optional[Tensor] = None, cone_mu: float = 0.0, impulse_clip: float = 0.0,
                    g_contacts: Optional[Tensor] = None) -> List[Tensor]:
        return _backward_impl(tape, friction, com, g_qpos, g_qvel, ctrl, kin_state, kin_cot, substeps, clamp_kv,
                              normal, clamp_soft, act, g_act, cone_mu, impulse_clip, g_contacts)

    @backward_op.register_fake
    def _(tape, friction, com, g_qpos, g_qvel, ctrl, kin_state, kin_cot, substeps, clamp_kv, normal, clamp_soft,
          act=None, g_act=None, cone_mu=0.0, impulse_clip=0.0, g_contacts=None):
        nq, nv, nu, _, _ = _fake_sizes()
        B = tape.shape[0]
        npw = int(_STATE["info"].get("param_words", 0))
        nov = int(_STATE["info"].get("obj_vel_words", 0)) + int(_STATE["info"].get("obj_mat_words", 0))
        return [tape.new_empty((B, nq)), tape.new_empty((B, nv)),
                tape.new_empty((B, nu + (npw + 1 if npw else 0) + nov)),
                tape.new_empty((B,), dtype=torch.int32)] + ([act.new_empty(act.shape)] if act is not None else [])

    @torch.library.custom_op("nablaengine::kinematics", mutates_args=())
    def kinematics_op(qpos: Tensor, qvel: Tensor, com: Tensor) -> List[Tensor]:
        return _kinematics_impl(qpos, qvel, com)

    @kinematics_op.register_fake
    def _(qpos, qvel, com):
        nq, _, _, nb, _ = _fake_sizes()
        B = qpos.shape[0]
        return [qpos.new_empty(s) for s in ((B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]

    @torch.library.custom_op("nablaengine::kinematics_backward", mutates_args=())
    def kinematics_backward_op(qpos: Tensor, qvel: Tensor, com: Tensor, g_qpos_n: Tensor, g_xpos: Tensor,
                               g_xquat: Tensor, g_cvel: Tensor, g_subtree_com: Tensor) -> List[Tensor]:
        return _kinematics_backward_impl(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)

    @kinematics_backward_op.register_fake
    def _(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
        nq, nv, _, _, _ = _fake_sizes()
        B = qpos.shape[0]
        return [qpos.new_empty((B, nq)), qpos.new_empty((B, nv))]

    _OPS.update(forward=forward_op, backward=backward_op, kinematics=kinematics_op,
                kinematics_backward=kinematics_backward_op)
    return _OPS


def _fake_sizes():
    if not _STATE:
        init()
    return _sizes()



def _diag_forward(dev, st, info, tape, iterations, substeps):
    _rc(_STATE["fns"]["dk_torch_diag_fwd"](st, _ptr(_DIAG[dev]), info.shape[0], substeps, iterations, _ptr(info),
                                            _ptr(tape)), "the forward diagnostics launch")


def _diag_backward(dev, st, gq, gv, gu, cq, cv, info):
    _rc(_STATE["fns"]["dk_torch_diag_bwd"](st, _ptr(_DIAG[dev]), info.shape[0], *map(_ptr, (gq, gv, gu, cq, cv)),
                                            _ptr(info)), "the backward diagnostics launch")


def set_diagnostics(enabled):
    """Switch the device counters and the backward's non-finite bits on (the default) or off; returns the previous
    setting. They are one small kernel per forward and per backward (dk_torch_diag_fwd / _bwd); off leaves the
    counters as they are and the backward's info with the adjoint's flags only.
    Outputs and gradients are the same either way. A captured CUDA graph keeps the setting of its capture."""
    prev = _DIAG_ON[0]
    _DIAG_ON[0] = bool(enabled)
    return prev


def diagnostics(device=None):
    """The device's counters (int64 (len(DIAG),) CUDA tensor, DIAG order), added up by every call since init or the
    last reset; not copied or synchronized (graph-safe to read into another tensor)."""
    dev = _device_index(device)
    if dev not in _READY:
        init(dev)
    return _DIAG[dev]


def read_diagnostics(device=None, reset=True):
    """The device's counters as {name: int} (synchronizes); reset=True zeroes them afterwards. With
    set_overflow_warnings(True) it warns (warn_overflow) when worlds exceeded the contact or constraint-row capacity."""
    d = diagnostics(device)
    out = dict(zip(DIAG, (int(x) for x in d.cpu())))
    if reset:
        d.zero_()
    if _OVERFLOW_WARN[0]:
        warn_overflow(out)
    return out


def warn_overflow(d, where="nablaengine"):
    """A RuntimeWarning when the counters d count worlds whose contacts or constraint rows exceeded the per-world
    capacity (the loaded library's info["maxcon"] / info["nefc"]): the ones beyond were dropped, so those worlds miss
    support and friction forces (as jax_ffi.warn_overflow). The worlds of a call: info[:, 3] & OVERFLOW_CONTACTS /
    OVERFLOW_ROWS of forward(). init(max_contacts=, max_rows=) raises the capacities."""
    return _ffi_common.warn_overflow(d, _STATE["info"] if _STATE else {}, where=where, doc="docs/api_torch.md")


def capacity_counts(info):
    """(contacts_found, rows_needed), two (B,) int32 tensors, from forward()'s info of a build with
    init(capacity_diag=True) (info (B, 6)): as jax_ffi.capacity_counts (per world the largest over the call's substeps
    of the contacts found and the constraint rows needed before the capacities truncate them)."""
    return _ffi_common.capacity_counts(info, "nablaengine.torch_ffi: capacity_counts")


def set_overflow_warnings(enabled):
    """Switch the capacity-overflow warnings on or off (default off, or $DK_OVERFLOW_WARN=1): when on,
    read_diagnostics warns (warn_overflow) if worlds exceeded the per-world contact or
    constraint-row capacity, and the counts nobody read are reported once more at exit. The counters and info's bits
    are kept either way. Returns the previous setting."""
    prev = _OVERFLOW_WARN[0]
    _OVERFLOW_WARN[0] = bool(enabled)
    return prev


def _exit_report():
    try:
        if not (_DIAG_ON[0] and _OVERFLOW_WARN[0]):
            return
        for dev in sorted(_DIAG):
            warn_overflow(dict(zip(DIAG, (int(x) for x in _DIAG[dev].cpu()))), where=f"nablaengine (cuda:{dev})")
    except Exception:
        pass



def _make_step_fn():
    import torch

    class _Step(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, warm, ctrl, friction, com, iterations, substeps, clamp_kv, normal, clamp_soft,
                    grad_decay, kin, sur=(0.0, 0.0), con=False):
            r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, iterations, substeps, True, kin)
            q1, v1, w1, info, tp = r[:5]
            ctx.save_for_backward(tp, friction, com, ctrl, q1, v1)
            ctx.opts = (substeps, clamp_kv, normal, clamp_soft, grad_decay, kin, sur, con)
            ctx.mark_non_differentiable(w1)
            return (q1, v1, w1) + tuple(r[5:]) + ((_last_con(qpos, substeps).clone(),) if con else ())

        @staticmethod
        def backward(ctx, g_q1, g_v1, g_w1, *g_kin):
            tp, friction, com, ctrl, q1, v1 = ctx.saved_tensors
            substeps, clamp_kv, normal, clamp_soft, grad_decay, kin, sur, con = ctx.opts
            g_con = None
            if con:
                g_con = g_kin[-1].contiguous() if g_kin[-1] is not None else None
                g_kin = g_kin[:-1]
            g_q1 = torch.zeros_like(q1) if g_q1 is None else g_q1.contiguous()
            g_v1 = torch.zeros_like(v1) if g_v1 is None else g_v1.contiguous()
            kin_state, kin_cot = [], []
            if kin and any(g is not None for g in g_kin):
                kin_state = [q1, v1]
                kin_cot = [torch.zeros(s, dtype=torch.float32, device=q1.device) if g is None else g.contiguous()
                           for g, s in zip(g_kin, _kin_shapes(q1.shape[0]))]
            gq, gv, gu, _ = _ops()["backward"](tp, friction, com, g_q1, g_v1, ctrl if clamp_kv == 2 else None,
                                               kin_state, kin_cot, substeps, clamp_kv, normal,
                                               0.0 if clamp_soft is None else clamp_soft, None, None, *sur, g_con)
            if grad_decay != 1.0:
                gq, gv = gq * grad_decay, gv * grad_decay
            gcom, gfr, nu = None, None, int(_STATE["info"]["nu"])
            npw, nov = int(_STATE["info"].get("param_words", 0)), int(_STATE["info"].get("obj_vel_words", 0))
            nov += int(_STATE["info"].get("obj_mat_words", 0))
            if npw or nov:
                gcom = torch.zeros_like(com)
            if npw:
                gcom[:, com.shape[1] - npw:] = gu[:, nu:nu + npw]
                gfr = gu[:, nu + npw].contiguous()
            if nov:
                gcom[:, com.shape[1] - npw - nov:com.shape[1] - npw] = gu[:, gu.shape[1] - nov:]
            gu = gu[:, :nu]
            return gq, gv, None, gu, gfr, gcom, None, None, None, None, None, None, None, None, None

    return _Step


def _make_step_act_fn():
    import torch

    class _StepAct(torch.autograd.Function):
        """A BAM build's step: (qpos, qvel, warm, ctrl, friction, com, act) -> (qpos', qvel', warm', act'),
        differentiable in qpos, qvel, ctrl and act."""
        @staticmethod
        def forward(ctx, qpos, qvel, warm, ctrl, friction, com, act, iterations, substeps, clamp_kv, normal,
                    grad_decay):
            r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, iterations, substeps, True, False, act)
            q1, v1, w1, info, tp, a1 = r
            ctx.save_for_backward(tp, friction, com, act, q1, v1)
            ctx.opts = (substeps, clamp_kv, normal, grad_decay)
            ctx.mark_non_differentiable(w1)
            return q1, v1, w1, a1

        @staticmethod
        def backward(ctx, g_q1, g_v1, g_w1, g_a1):
            tp, friction, com, act, q1, v1 = ctx.saved_tensors
            substeps, clamp_kv, normal, grad_decay = ctx.opts
            g_q1 = torch.zeros_like(q1) if g_q1 is None else g_q1.contiguous()
            g_v1 = torch.zeros_like(v1) if g_v1 is None else g_v1.contiguous()
            g_a1 = torch.zeros_like(act) if g_a1 is None else g_a1.contiguous()
            gq, gv, gu, _, ga = _ops()["backward"](tp, friction, com, g_q1, g_v1, None, [], [], substeps, clamp_kv,
                                                   normal, 0.0, act, g_a1)
            if grad_decay != 1.0:
                gq, gv, ga = gq * grad_decay, gv * grad_decay, ga * grad_decay
            return gq, gv, None, gu, None, None, ga, None, None, None, None, None

    return _StepAct


def _kin_shapes(B):
    nq, _, _, nb, _ = _sizes()
    return (B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3)


def _make_kin_fn():
    import torch

    class _Kin(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, com):
            out = _ops()["kinematics"](qpos, qvel, com)
            ctx.save_for_backward(qpos, qvel, com)
            return tuple(out)

        @staticmethod
        def backward(ctx, *g):
            qpos, qvel, com = ctx.saved_tensors
            g = [torch.zeros(s, dtype=torch.float32, device=qpos.device) if x is None else x.contiguous()
                 for x, s in zip(g, _kin_shapes(qpos.shape[0]))]
            gq, gv = _ops()["kinematics_backward"](qpos, qvel, com, *g)
            return gq, gv, None

    return _Kin


_FNS = {}


def _fn(name, make):
    if name not in _FNS:
        _FNS[name] = make()
    return _FNS[name]


def _con_width(substeps):
    return _ffi_common.con_width(_STATE["info"], substeps)


def _last_con(x, substeps=SUBSTEPS):
    import torch
    con = _LAST_CON.get(_device_index(x.device))
    w = _con_width(substeps)
    if con is None or con.shape != (x.shape[0], w):
        con = torch.zeros((x.shape[0], w), dtype=torch.float32, device=x.device)
    return con


def step(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV,
         normal=NORMAL, clamp_soft=None, grad_decay=GRAD_DECAY, kinematics=False, contacts=False, act=None,
         cone_mu=0.0, impulse_clip=None):
    """One control step: (qpos', qvel', warm'); kinematics=True: (qpos', qvel', warm', qpos_n, xpos, xquat, cvel,
    subtree_com), the output state's kinematics. Options as jax_ffi.step (clamp_kv, normal, clamp_soft and
    grad_decay act on the backward only). Differentiable in qpos, qvel and ctrl when any input requires grad (then the
    forward also writes the tape); warm' is not differentiable. contacts=True: the last substep's contact table
    (B, maxcon * con_words) after warm', as jax_ffi.step (contact_table() decodes it; not differentiable; the tensor
    last_contacts() reads, so eager mode only, not inside a captured CUDA graph). act: the BAM servo model's state
    (B, info["act_words"]) in a BAM build (required there, refused elsewhere): (qpos', qvel', warm', act'[,
    contacts]), differentiable in act too (clamp_kv 0 or 1, the same there; no kinematics outputs; docs/actuators.md).
    cone_mu, impulse_clip: the backward's contact-gradient surrogates (as jax_ffi.step; a contact_surrogate build).
    On a forest model the library's kinematics kernels do not cover (info["kinematics_error"]), kinematics=True
    composes the step with nablaengine.dyn_query's kinematics of its output state (as jax_ffi.step)."""
    import torch
    if kinematics and act is None and _forest_kin(qpos) is not None and not _STATE["info"].get("act_words"):
        r = step(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, clamp_kv=clamp_kv,
                 normal=normal, clamp_soft=clamp_soft, grad_decay=grad_decay, contacts=contacts, cone_mu=cone_mu,
                 impulse_clip=impulse_clip)
        return tuple(r) + tuple(_general_kin(r[0], r[1], com))
    if act is not None or (_STATE and _STATE["info"].get("act_words")):
        args = (qpos, qvel, warm, ctrl, friction, com, act)
        if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad for x in args):
            if kinematics or int(clamp_kv) not in (0, 1) or int(normal) not in (0, 1, 2, 3):
                raise _err("the BAM servo model's step: clamp_kv 0 or 1, normal in 0..3, no kinematics outputs",
                           ValueError)
            gd = float(grad_decay)
            if not math.isfinite(gd):
                raise _err(f"grad_decay must be finite, got {grad_decay}", ValueError)
            if act is None:
                raise _err("this build has the BAM servo model: pass its state act=", ValueError)
            r = _fn("step_act", _make_step_act_fn).apply(*args, int(iterations), int(substeps), int(clamp_kv),
                                                         int(normal), gd)
            return tuple(r) + ((_last_con(qpos, substeps),) if contacts else ())
        r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps), False,
                              bool(kinematics), act)
        return tuple(r[:3]) + (r[-1],) + ((_last_con(qpos, substeps),) if contacts else ())
    if contacts and _STATE and _STATE["info"].get("contact_grad") and torch.is_grad_enabled() and any(
            isinstance(x, torch.Tensor) and x.requires_grad for x in (qpos, qvel, warm, ctrl, friction, com)):
        if int(clamp_kv) not in (0, 1, 2) or int(normal) not in (0, 1, 2, 3):
            raise _err("clamp_kv in {0, 1, 2}, normal in 0..3", ValueError)
        gd = float(grad_decay)
        if not math.isfinite(gd):
            raise _err(f"grad_decay must be finite, got {grad_decay}", ValueError)
        r = _fn("step", _make_step_fn).apply(qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps),
                                             int(clamp_kv), int(normal), _soft(clamp_kv, clamp_soft), gd,
                                             bool(kinematics), _sur(cone_mu, impulse_clip), True)
        return tuple(r[:3]) + (r[-1],) + tuple(r[3:-1])
    if contacts:
        r = step(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, clamp_kv=clamp_kv,
                 normal=normal, clamp_soft=clamp_soft, grad_decay=grad_decay, kinematics=kinematics, cone_mu=cone_mu,
                 impulse_clip=impulse_clip)
        return tuple(r[:3]) + (_last_con(qpos, substeps),) + tuple(r[3:])
    if int(clamp_kv) not in (0, 1, 2) or int(normal) not in (0, 1, 2, 3):
        raise _err("clamp_kv in {0, 1, 2}, normal in 0..3", ValueError)
    soft = _soft(clamp_kv, clamp_soft)
    gd = float(grad_decay)
    if not math.isfinite(gd):
        raise _err(f"grad_decay must be finite, got {grad_decay}", ValueError)
    args = (qpos, qvel, warm, ctrl, friction, com)
    if torch.is_grad_enabled() and any(isinstance(x, torch.Tensor) and x.requires_grad for x in args):
        return _fn("step", _make_step_fn).apply(*args, int(iterations), int(substeps), int(clamp_kv), int(normal),
                                                soft, gd, bool(kinematics), _sur(cone_mu, impulse_clip))
    r = _ops()["forward"](*args, int(iterations), int(substeps), False, bool(kinematics))
    return tuple(r[:3]) + tuple(r[5:])


def kinematics(qpos, qvel, com):
    """Differentiable kinematics outputs of states (qpos, qvel, com): (qpos_n, xpos, xquat, cvel, subtree_com), as
    jax_ffi.kinematics (gradients for qpos and qvel, none for com); kinematics(q', v', com) of a step's output is
    bitwise step(..., kinematics=True)'s. On a forest model the library's kinematics kernels do not cover
    (info["kinematics_error"]: several trees, free bodies other than body 1, slides) it runs nablaengine.dyn_query's
    general kinematics (torch_kinematics, with autograd), as jax_ffi.kinematics does."""
    if _forest_kin(qpos) is not None:
        return _general_kin(qpos, qvel, com)
    return _fn("kin", _make_kin_fn).apply(qpos, qvel, com)


def _general_kin(qpos, qvel, com):
    _check_kin_inputs(qpos, qvel, com)
    with _on(qpos.device.index):
        return tuple(_STATE["dq"].torch_kinematics(qpos, qvel, com))


def forward(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, tape=False,
            kinematics=False, contacts=False, act=None):
    """One control step without autograd: (qpos', qvel', warm', info (B, info["info_words"]) int32[, contacts][, tape][, the
    kinematics outputs]), as jax_ffi.forward (contacts=True: as step's). act: a BAM build's state (B,
    info["act_words"]): (qpos', qvel', warm', act', info[, contacts][, tape]), as jax_ffi.forward. kinematics=True on a
    model the library's kinematics kernels do not cover: dyn_query's kinematics of the output state (as step)."""
    if kinematics and act is None and _forest_kin(qpos) is not None:
        import torch
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=tape,
                    contacts=contacts)
        with torch.no_grad():
            return tuple(r) + _general_kin(r[0], r[1], com)
    if act is not None:
        r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps), bool(tape),
                              bool(kinematics), act)
        return (tuple(r[:3]) + (r[-1], r[3]) + ((_last_con(qpos, substeps),) if contacts else ()) + ((r[4],) if tape else ()))
    r = _ops()["forward"](qpos, qvel, warm, ctrl, friction, com, int(iterations), int(substeps), bool(tape),
                          bool(kinematics))
    return (tuple(r[:4]) + ((_last_con(qpos, substeps),) if contacts else ()) + ((r[4],) if tape else ())
            + tuple(r[5:]))


def backward(tape, friction, com, g_qpos, g_qvel, *, substeps=SUBSTEPS, clamp_kv=CLAMP_KV, normal=NORMAL, ctrl=None,
             clamp_soft=None, kinematics=None, act=None, g_act=None, cone_mu=0.0, impulse_clip=None,
             g_contacts=None):
    """The adjoint of one control step from its tape: (g_qpos, g_qvel, g_ctrl, info (B,) int32), as
    jax_ffi.backward (kinematics: None or (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)). A BAM
    build: act (the step's input state) and g_act (the cotangent of act'; None: zeros) -> (g_qpos, g_qvel, g_ctrl,
    g_act, info), as jax_ffi.backward. cone_mu, impulse_clip: the contact-gradient surrogates (as jax_ffi.backward).
    g_contacts: the contact output's cotangent (a contact_grad build; as jax_ffi.backward). kinematics on a model the
    library's kinematics kernels do not cover: their cotangents are pulled back by dyn_query's kinematics VJP and added
    to g_qpos, g_qvel before the adjoint (as jax_ffi.backward)."""
    if kinematics is not None and act is None and _forest_kin(tape) is not None:
        kin = tuple(kinematics)
        if len(kin) != 7:
            raise _err("kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)", ValueError)
        _check_kin_inputs(kin[0], kin[1], com)
        with _on(tape.device.index):
            gq, gv = _STATE["dq"].torch_kinematics_backward(kin[0], kin[1], com, *kin[2:])
        return backward(tape, friction, com, g_qpos + gq, g_qvel + gv, substeps=substeps, clamp_kv=clamp_kv,
                        normal=normal, ctrl=ctrl, clamp_soft=clamp_soft, cone_mu=cone_mu, impulse_clip=impulse_clip,
                        g_contacts=g_contacts)
    if _STATE and _STATE["info"].get("act_words"):
        if int(clamp_kv) == 2 or kinematics is not None:
            raise _err("the BAM servo model's adjoint: clamp_kv 0 or 1 (the same there: its servo force has no kv), "
                       "no kinematics outputs", ValueError)
        gq, gv, gu, info, ga = _ops()["backward"](tape, friction, com, g_qpos, g_qvel, None, [], [], int(substeps),
                                                  int(clamp_kv), int(normal), 0.0, act, g_act)
        return gq, gv, gu, ga, info
    soft = _soft(clamp_kv, clamp_soft)
    if soft is not None and ctrl is None:
        raise _err("clamp_kv=2 (the soft clamp) needs the step's ctrl", ValueError)
    ks, kc = ([], []) if kinematics is None else (list(kinematics[:2]), list(kinematics[2:]))
    if kinematics is not None and len(kc) != 5:
        raise _err("kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)", ValueError)
    sur = _sur(cone_mu, impulse_clip)
    r = tuple(_ops()["backward"](tape, friction, com, g_qpos, g_qvel, ctrl if soft is not None else None, ks, kc,
                                 int(substeps), int(clamp_kv), int(normal), 0.0 if soft is None else soft, None, None,
                                 *(sur if sur is not None else (0.0, 0.0)), g_contacts))
    nu = int(_STATE["info"]["nu"])
    npw, nov = int(_STATE["info"].get("param_words", 0)), int(_STATE["info"].get("obj_vel_words", 0))
    nom = int(_STATE["info"].get("obj_mat_words", 0))
    return _ffi_common.unpack_backward_grads(r, nu, npw, nov, nom)


def _make_scale_fn():
    import torch

    class _Scale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gamma, *xs):
            ctx.gamma = gamma
            return tuple(x.view_as(x) for x in xs)

        @staticmethod
        def backward(ctx, *g):
            return (None,) + tuple(None if x is None else x * ctx.gamma for x in g)

    return _Scale


def scale_grad(tree, gamma):
    """The identity on a pytree of tensors whose cotangent the backward multiplies by gamma (floating tensors only;
    others pass through), as jax_ffi.scale_grad: put it on the whole carried state at the top of each rollout step for
    an exact decay^n per step boundary (see jax_ffi's module docstring)."""
    import torch
    from torch.utils import _pytree
    g = float(gamma)
    if not math.isfinite(g):
        raise _err(f"scale_grad's gamma must be finite, got {gamma}", ValueError)
    leaves, spec = _pytree.tree_flatten(tree)
    idx = [i for i, x in enumerate(leaves) if isinstance(x, torch.Tensor) and x.is_floating_point()]
    if idx:
        out = _fn("scale", _make_scale_fn).apply(g, *(leaves[i] for i in idx))
        for i, x in zip(idx, out):
            leaves[i] = x
    return _pytree.tree_unflatten(leaves, spec)


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m nablaengine.torch_ffi",
                                 description="build the PyTorch interface's library and artifact (mujoco and nvcc "
                                             "needed here; the processes that load it need neither)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build for one or more architectures and make them current")
    b.add_argument("--arch", action="append", help="sm_XY, repeatable (default: $DK_ARCH, else the first GPU's)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from nablaengine import cuda
        for arch in a.arch or [cuda.arch()]:
            print(f"nablaengine.torch_ffi: artifact {build(arch)}")


if __name__ == "__main__":
    _main()

