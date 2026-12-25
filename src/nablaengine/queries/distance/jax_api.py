"""JAX FFI interface for nablaengine.dist_query."""
import ctypes

import numpy as np

from .build import PREFIX, _LOCK, _build, _check_sizes, _info, check_terrain_params, query_outputs

_J = {}


def jax_terrain_hooks(lib, prefixes, who="nablaengine.dist_query"):
    """Register the units' terrain upload (<prefix>_set_terrain) with jax_ffi.set_terrain and apply a terrain already
    uploaded."""
    import jax
    from nablaengine import jax_ffi
    fns = []
    for t in prefixes:
        f = getattr(lib, f"{t}_set_terrain")
        f.argtypes = [ctypes.c_int, ctypes.c_void_p]
        fns.append(f)
    jax_ffi._STATE.setdefault("terrain_hooks", []).extend(fns)
    devs = {d.id: d for d in jax.devices()}
    for did, arrs in jax_ffi._TERRAIN.items():
        ptrs = (ctypes.c_void_p * 8)(*[x.unsafe_buffer_pointer() for x in arrs])
        for f in fns:
            rc = f(int(devs[did].local_hardware_id), ctypes.cast(ptrs, ctypes.c_void_p))
            if rc:
                raise RuntimeError(f"{who}: the terrain upload failed ({rc})")


def init(model, pairs, max_distance=1.0, *, foot_pairs=(), com_body=None, max_contacts=None, max_rows=None,
         terrain=None, params=None):
    """Initialise jax_ffi with the model and build / load the distance query library for pairs."""
    import jax
    from nablaengine import jax_ffi
    check_terrain_params(terrain, params)
    with _LOCK:
        if _J:
            raise RuntimeError("nablaengine.dist_query: already initialised (one query library per process)")
        einfo = jax_ffi.init(model=model, foot_pairs=list(foot_pairs), com_body=com_body, max_contacts=max_contacts,
                             max_rows=max_rows, **({"terrain": terrain} if terrain is not None else {}),
                             **({"params": params} if params else {}))
        if einfo["engine"] != "forest":
            raise ValueError("nablaengine.dist_query: the forest engine's models only")
        if einfo.get("actuator"):
            raise ValueError("nablaengine.dist_query: not with an actuator model yet")
        m = jax_ffi._STATE["m"]
        b = _build(m, einfo["foot_pairs"], einfo["com_body"], pairs, max_contacts, max_rows, True, einfo["arch"],
                   jax.ffi.include_dir(), "libdk_dist", terrain, params)
        lib = ctypes.cdll.LoadLibrary(b["path"])
        if terrain is not None:
            jax_terrain_hooks(lib, [PREFIX])
        lib.dst_set_constants.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        c = np.ascontiguousarray(b["consts"], np.float32)
        if lib.dst_set_constants(c.ctypes.data, len(c)):
            raise RuntimeError("nablaengine.dist_query: dst_set_constants failed")
        _check_sizes(lib, m.nq, m.nv, b["nslot"], int(einfo["com_words"]))
        targets = {}
        for kind, sym in (("query", "DstQuery"), ("query_vjp", "DstQueryVjp")):
            targets[kind] = f"dist_{kind}_{b['key'][:8]}"
            jax.ffi.register_ffi_target(targets[kind], jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")
        info = _info(b, max_distance, einfo, terrain)
        _J.update(lib=lib, targets=targets, info=info, dmax=float(np.float32(max_distance)), m=m, qfn={})
        return info


def _need():
    if not _J:
        raise RuntimeError("nablaengine.dist_query: call dist_query.init(model, pairs) first")
    return _J


def jax_query_forward(J, qpos, com, max_distance=None):
    """query_forward on the interface state J (a dict with targets["query"], info, dmax)."""
    import jax
    import jax.numpy as jnp
    B, S = qpos.shape[0], J["info"]["nslot"]
    dmax = np.float32(J["dmax"] if max_distance is None else max_distance)
    f32 = jnp.float32
    fw = 4 if J["info"].get("terrain") else 2
    outs = [jax.ShapeDtypeStruct((B, S), f32), jax.ShapeDtypeStruct((B, S, 2, 3), f32),
            jax.ShapeDtypeStruct((B, S, 3), f32), jax.ShapeDtypeStruct((B, S), jnp.int32),
            jax.ShapeDtypeStruct((B, S, fw), jnp.int32)]
    return tuple(jax.ffi.ffi_call(J["targets"]["query"], outs)(qpos, com, dmax=dmax))


def jax_query_backward(J, qpos, com, g_dist, g_points, max_distance=None):
    """query_backward on the interface state J."""
    import jax
    import jax.numpy as jnp
    dmax = np.float32(J["dmax"] if max_distance is None else max_distance)
    out = jax.ShapeDtypeStruct(qpos.shape, jnp.float32)
    return jax.ffi.ffi_call(J["targets"]["query_vjp"], out)(qpos, com, g_dist, g_points, dmax=dmax)


def jax_query(J, cache, qpos, com, max_distance=None, faces=False, elements=False, who="nablaengine.dist_query"):
    """query on the interface state J (cache: {max_distance: custom_vjp function})."""
    import jax
    import jax.numpy as jnp
    dm = float(np.float32(J["dmax"] if max_distance is None else max_distance))
    if dm not in cache:
        @jax.custom_vjp
        def f(q, c):
            return jax_query_forward(J, q, c, dm)

        def f_fwd(q, c):
            return jax_query_forward(J, q, c, dm), (q, c)

        def f_bwd(res, ct):
            q, c = res
            return jax_query_backward(J, q, c, ct[0], ct[1], dm), jnp.zeros_like(c)

        f.defvjp(f_fwd, f_bwd)
        cache[dm] = f
    return query_outputs(cache[dm](qpos, com), faces, elements, who)


def query_forward(qpos, com, max_distance=None):
    """(dist, points, normal, far, face) without custom_vjp."""
    return jax_query_forward(_need(), qpos, com, max_distance)


def query_backward(qpos, com, g_dist, g_points, max_distance=None):
    """The cotangent of qpos (B, nq, qpos form) for cotangents of dist and points."""
    return jax_query_backward(_need(), qpos, com, g_dist, g_points, max_distance)


def query(qpos, com, max_distance=None, faces=False, elements=False):
    """Differentiable distance queries (dist, points, normal, far[, face][, element])."""
    J = _need()
    return jax_query(J, J["qfn"], qpos, com, max_distance, faces, elements)
