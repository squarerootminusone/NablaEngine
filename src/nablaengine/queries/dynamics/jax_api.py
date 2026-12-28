"""JAX FFI interface for nablaengine.dyn_query (dynamics, jacobian, kinematics)."""
import ctypes

import numpy as np

from nablaengine.codegen import compiler

from .build import _LOCK, _build, _check_sizes, _default_com, _hash, _info, _resolve, pw_offset

_J = {}
_JFN = []
_KFN = []


def _jrd():
    import jax.numpy as jnp
    return jnp.dtype(compiler.real_dtype())


def init(model=None, foot_pairs=None, com_body=None, params=None, pw_off=3, com_layout=None):
    """Build / load the query library for the model and register its JAX XLA FFI targets."""
    from nablaengine import jax_ffi
    jax_ffi.ensure_jax_ffi()
    import jax
    with _LOCK:
        m, fp, com, params = _resolve(model, foot_pairs, com_body, params)
        pw_off = pw_offset(m, params, com_layout, pw_off)
        if _J:
            if _J["consts_hash"] != _hash(m, com, params) or _J["info"]["pw_off"] != pw_off:
                raise RuntimeError("nablaengine.dyn_query: already initialised with another model (one per process)")
            return _J["info"]
        arch = jax_ffi._arch()
        b = _build(m, com, params, True, arch, jax.ffi.include_dir(), "libdk_dynq", pw_off)
        lib = ctypes.cdll.LoadLibrary(b["path"])
        lib.dq_set_constants.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        c = np.ascontiguousarray(b["consts"], compiler.real_dtype())
        if lib.dq_set_constants(c.ctypes.data, len(c)):
            raise RuntimeError("nablaengine.dyn_query: dq_set_constants failed")
        lib.dq_prepare.argtypes = [ctypes.c_int]
        for d in jax.local_devices():  # the constants' upload now, outside any graph capture
            if d.platform == "gpu" and lib.dq_prepare(int(d.local_hardware_id)):
                raise RuntimeError(f"nablaengine.dyn_query: dq_prepare({d}) failed")
        sizeof = _check_sizes(lib, m, pw_off + (params.width(m.nv) if params else 0))
        targets = {}
        for kind, sym in (("dyn", "DqDyn"), ("jac", "DqJac"), ("jac_vjp", "DqJacVjp"), ("kin", "DqKin"),
                          ("kin_vjp", "DqKinVjp")):
            targets[kind] = f"dq_{kind}_{b['key'][:8]}"
            jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        info = dict(_info(m, fp, com, params, b, sizeof, pw_off), pw_off=pw_off)
        _J.update(lib=lib, targets=targets, info=info, m=m, consts_hash=_hash(m, com, params),
                  com_row=_default_com(m, com, params, pw_off))
        return info


def _need():
    if not _J:
        raise RuntimeError("nablaengine.dyn_query: call dyn_query.init() first")
    return _J


def dynamics(qpos, qvel, com=None):
    """(M (B, nv, nv), bias (B, nv)) of the states (qpos (B, nq), qvel (B, nv)). Not differentiable."""
    import jax
    import jax.numpy as jnp
    J = _need()
    nv = J["info"]["nv"]
    qpos = jnp.asarray(qpos, _jrd())
    B = qpos.shape[0]
    if com is None:
        com = jnp.broadcast_to(jnp.asarray(J["com_row"], _jrd()), (B, J["com_row"].shape[0]))
    outs = [jax.ShapeDtypeStruct((B, nv, nv), _jrd()), jax.ShapeDtypeStruct((B, nv), _jrd())]
    M, bias = jax.ffi.ffi_call(J["targets"]["dyn"], outs)(qpos, jnp.asarray(qvel, _jrd()),
                                                         jnp.asarray(com, _jrd()))
    return jax.lax.stop_gradient(M), jax.lax.stop_gradient(bias)


def _jac_args(qpos, bodies, points):
    import jax.numpy as jnp
    qpos = jnp.asarray(qpos, _jrd())
    B = qpos.shape[0]
    points = jnp.asarray(points, _jrd())
    if points.ndim == 2:
        points = jnp.broadcast_to(points, (B,) + points.shape)
    bodies = jnp.asarray(bodies, jnp.int32)
    if bodies.ndim == 1:
        bodies = jnp.broadcast_to(bodies, (B, bodies.shape[0]))
    if points.shape[:2] != bodies.shape or points.shape[2] != 3 or bodies.shape[0] != B:
        raise ValueError(f"dyn_query.jacobian: bodies {bodies.shape} and points {points.shape}: (B, P) and (B, P, 3)")
    return qpos, bodies, points


def jacobian_forward(qpos, bodies, points):
    """(jacp, jacr) (B, P, 3, nv) without custom_vjp."""
    import jax
    import jax.numpy as jnp
    J = _need()
    qpos, bodies, points = jnp.asarray(qpos, _jrd()), jnp.asarray(bodies, jnp.int32), jnp.asarray(points, _jrd())
    B, P, nv = qpos.shape[0], bodies.shape[1], J["info"]["nv"]
    outs = [jax.ShapeDtypeStruct((B, P, 3, nv), _jrd())] * 2
    return tuple(jax.ffi.ffi_call(J["targets"]["jac"], outs)(qpos, bodies, points))


def jacobian_backward(qpos, bodies, points, g_jacp, g_jacr):
    """(g_qpos (B, nq), g_points (B, P, 3)) for the cotangents of jacp and jacr."""
    import jax
    import jax.numpy as jnp
    J = _need()
    qpos, bodies, points = jnp.asarray(qpos, _jrd()), jnp.asarray(bodies, jnp.int32), jnp.asarray(points, _jrd())
    outs = [jax.ShapeDtypeStruct(qpos.shape, _jrd()), jax.ShapeDtypeStruct(points.shape, _jrd())]
    return tuple(jax.ffi.ffi_call(J["targets"]["jac_vjp"], outs)(
        qpos, bodies, points, jnp.asarray(g_jacp, _jrd()), jnp.asarray(g_jacr, _jrd())))


def _jac_fn():
    if not _JFN:
        import jax

        @jax.custom_vjp
        def f(q, b, p):
            return jacobian_forward(q, b, p)

        def f_fwd(q, b, p):
            return jacobian_forward(q, b, p), (q, b, p)

        def f_bwd(res, ct):
            q, b, p = res
            gq, gp = jacobian_backward(q, b, p, ct[0], ct[1])
            return gq, np.zeros(b.shape, jax.dtypes.float0), gp

        f.defvjp(f_fwd, f_bwd)
        _JFN.append(f)
    return _JFN[0]


def jacobian(qpos, bodies, points):
    """MuJoCo's mj_jac for P points per world: (jacp, jacr) (B, P, 3, nv). Differentiable in qpos and points."""
    return _jac_fn()(*_jac_args(qpos, bodies, points))


def _kin_structs(B):
    import jax
    i = _need()["info"]
    nb = i["nbody"]
    return [jax.ShapeDtypeStruct(s, _jrd()) for s in ((B, i["nq"]), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3))]


def _com_arg(com, B, row):
    import jax.numpy as jnp
    if com is None:
        return jnp.broadcast_to(jnp.asarray(row, _jrd()), (B, row.shape[0]))
    com = jnp.asarray(com, _jrd())
    if com.shape[1] < row.shape[0]:
        com = jnp.concatenate([com, jnp.broadcast_to(jnp.asarray(row[com.shape[1]:], _jrd()), (B, row.shape[0] - com.shape[1]))],
                              axis=1)
    return com


def kinematics_forward(qpos, qvel, com=None):
    """(qpos_n, xpos, xquat, cvel, subtree_com) without custom_vjp."""
    import jax
    import jax.numpy as jnp
    J = _need()
    qpos = jnp.asarray(qpos, _jrd())
    B = qpos.shape[0]
    return tuple(jax.ffi.ffi_call(J["targets"]["kin"], _kin_structs(B))(
        qpos, jnp.asarray(qvel, _jrd()), _com_arg(com, B, J["com_row"])))


def kinematics_backward(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
    """(g_qpos (B, nq), g_qvel (B, nv)) of kinematics_forward at (qpos, qvel, com)."""
    import jax
    import jax.numpy as jnp
    J = _need()
    qpos = jnp.asarray(qpos, _jrd())
    B = qpos.shape[0]
    outs = [jax.ShapeDtypeStruct((B, J["info"]["nq"]), _jrd()), jax.ShapeDtypeStruct((B, J["info"]["nv"]), _jrd())]
    gk = [jnp.asarray(g, _jrd()) for g in (g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)]
    return tuple(jax.ffi.ffi_call(J["targets"]["kin_vjp"], outs)(
        qpos, jnp.asarray(qvel, _jrd()), _com_arg(com, B, J["com_row"]), *gk))


def kinematics(qpos, qvel, com):
    """Differentiable kinematics outputs (kinematics_forward), a jax.custom_vjp."""
    import jax.numpy as jnp
    if not _KFN:
        import jax
        from jax.ad_checkpoint import checkpoint_name
        from nablaengine.jax_ffi import KIN_NAME

        @jax.custom_vjp
        def f(q, v, c):
            return kinematics_forward(q, v, c)

        def f_fwd(q, v, c):
            out = tuple(checkpoint_name(x, KIN_NAME) for x in kinematics_forward(q, v, c))
            return out, (checkpoint_name(q, KIN_NAME), checkpoint_name(v, KIN_NAME), c)

        def f_bwd(res, ct):
            q, v, c = res
            gq, gv = kinematics_backward(q, v, c, *ct)
            return gq, gv, jnp.zeros_like(c)

        f.defvjp(f_fwd, f_bwd)
        _KFN.append(f)
    qpos = jnp.asarray(qpos, _jrd())
    return _KFN[0](qpos, jnp.asarray(qvel, _jrd()), _com_arg(com, qpos.shape[0], _need()["com_row"]))
