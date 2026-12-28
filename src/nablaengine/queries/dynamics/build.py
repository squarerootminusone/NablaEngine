"""Source generation, layout validation, and CUDA compilation helpers for nablaengine.dyn_query."""
import contextlib
import ctypes
import hashlib
import threading

import numpy as np

from nablaengine.codegen.text import cuh as _cuh
from nablaengine.codegen import compiler

UNIT = "dq.cu"
_cu = _cuh.here(__file__)
FFI = _cu.section("shims.cuh", "ffi")
_LOCK = threading.Lock()


def _resolve(model, foot_pairs, com_body, params):
    from nablaengine.model import capability
    from nablaengine.codegen.ffi_common import resolve_model
    from nablaengine.engine.forward import step as fstep
    from nablaengine.engine.per_world import world_params
    from nablaengine.engine.per_world.params import as_params
    if model is not None and foot_pairs is None:
        foot_pairs = []
    m, fp, com = resolve_model(None, model, foot_pairs, com_body)
    params = as_params(params)
    capability.require(m, fp, com, "forest", "dyn_query.init")
    if fstep.fixture_groups(m):
        raise ValueError("nablaengine.dyn_query: models with per-world fixture placements are not supported")
    if params:
        world_params.check(m, params, fp, com)
    return m, fp, com, params


def library_sources(m, com_body=None, params=None, ffi=True, pw_off=3):
    """({unit: source}, packed constants, {unit: -D options}) of the query library."""
    from nablaengine.queries.dynamics import device as dyn_device
    src, consts = dyn_device.cuda_source(m, com_body, params, pw_off)
    units, defines = {UNIT: src}, {UNIT: []}
    if ffi:
        defs = [f"#define {k} {v}" for k, v in (("NQ", m.nq), ("NV", m.nv), ("NB", m.nbody), ("NCONST", len(consts)),
                                                ("COMW", pw_off + (params.width(m.nv) if params else 0)))]
        units["dk_ffi.cu"] = FFI.replace("@DEFINES@", "\n".join(defs))
        defines["dk_ffi.cu"] = []
    return units, consts, defines


def _build(m, com_body, params, ffi, arch, include, prefix, pw_off=3):
    from nablaengine.codegen import cuda
    from nablaengine.engine.assembly import fp64 as _fp64
    with (_fp64.wide_numpy() if _fp64.enabled() else contextlib.nullcontext()):
        units, consts, defines = library_sources(m, com_body, params, ffi, pw_off)
    flags = cuda.arch_flags(None, arch)
    unit_arch = {n: flags for n in units} if flags != [f"-arch={arch}"] else None
    path, built, key = compiler._build(units, defines, arch, include, consts, unit_arch, prefix=prefix)
    return dict(path=str(path), built=built, key=key, consts=consts)


def _check_sizes(lib, m, comw):
    sz = np.zeros(6, np.int64)
    lib.dq_sizes(ctypes.c_void_p(sz.ctypes.data))
    assert tuple(sz[:4]) == (m.nq, m.nv, m.nbody, comw), sz
    return int(sz[4])


def _default_com(m, com_body, params, pw_off=3):
    row = np.zeros(pw_off + (params.width(m.nv) if params else 0), np.float32)
    if params:
        import mujoco
        lay = params.layout(m.nv)
        if "gravity" in lay:
            o, n = lay["gravity"]
            row[pw_off + o:pw_off + o + n] = m.opt.gravity
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if com_body else -1
        if "dof_armature" in lay:
            o, n = lay["dof_armature"]
            row[pw_off + o:pw_off + o + n] = m.dof_armature
        if "torso_mass" in lay:
            row[pw_off + lay["torso_mass"][0]] = m.body_mass[b]
        if "torso_inertia" in lay:
            o, n = lay["torso_inertia"]
            row[pw_off + o:pw_off + o + n] = m.body_inertia[b]
        if "body_inertial" in lay:
            from nablaengine.components.bodies import inertials as body_params
            o, n = lay["body_inertial"]
            x = np.zeros((n // 7, 7), np.float32)
            for i, bid in enumerate(body_params.inertial_ids(m, params)):
                x[i, 0], x[i, 1:4] = m.body_mass[bid], m.body_inertia[bid]
            row[pw_off + o:pw_off + o + n] = x.ravel()
    return row


def _info(m, fp, com, params, b, sizeof, pw_off=3):
    return dict(path=b["path"], key=b["key"], built=b["built"], nq=m.nq, nv=m.nv, nbody=m.nbody, com_body=com,
                com_words=pw_off + (params.width(m.nv) if params else 0), params=params.key() if params else None,
                foot_pairs=[int(p) for p in fp], sizeof_state=sizeof)


def pw_offset(m, params, com_layout=None, pw_off=3):
    """The parameters' offset in a com row."""
    if com_layout is None:
        return int(pw_off)
    lay = {k: tuple(int(x) for x in v) for k, v in dict(com_layout).items()}
    if "fixtures" in lay:
        raise ValueError("nablaengine.dyn_query: com_layout with per-world fixture placements is not supported")
    names = [k[len("params."):] for k in lay if k.startswith("params.")]
    want = list(params.layout(m.nv)) if params else []
    if names != want:
        raise ValueError(f"nablaengine.dyn_query: com_layout's parameters {names} are not params' fields {want}")
    if not names:
        return max(o + w for o, w in lay.values())
    off = lay["params." + names[0]][0]
    for f, (o, w) in params.layout(m.nv).items():
        if lay["params." + f] != (off + o, w):
            raise ValueError(f"nablaengine.dyn_query: com_layout's params.{f} {lay['params.' + f]} is not at the "
                             f"parameters' layout ({off + o}, {w})")
    return off


def _hash(m, com, params):
    from nablaengine.queries.dynamics import device as dyn_device
    c = dyn_device.constants(m, com)[0]
    return hashlib.sha256(c.tobytes() + repr(params.key() if params else None).encode()).hexdigest()
