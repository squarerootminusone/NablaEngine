"""PyTorch ctypes/autograd interface for nablaengine.dist_query."""
import ctypes

import numpy as np

from nablaengine import config

from .build import PREFIX, _LOCK, _build, _check_sizes, _info, check_terrain_params, query_outputs

_T = {}


def torch_terrain_hooks(lib, prefixes, who="nablaengine.dist_query"):
    """Register the units' terrain upload with torch_ffi.set_terrain and apply a terrain already uploaded."""
    from nablaengine import torch_ffi
    tf = []
    for t in prefixes:
        f = getattr(lib, f"{t}_set_terrain")
        f.argtypes = [ctypes.c_int, ctypes.c_void_p]
        tf.append(f)
    torch_ffi._STATE["fns"]["set_terrain"] = list(torch_ffi._STATE["fns"]["set_terrain"]) + tf
    order = ("boxes", "hf_head", "hf_int", "hf_data", "grid", "cell_start", "cell_items", "elem_cell")
    for tdev, tens in torch_ffi._TERRAIN.items():
        ptrs = (ctypes.c_void_p * 8)(*[tens[k].data_ptr() for k in order])
        for f in tf:
            if f(int(tdev), ctypes.cast(ptrs, ctypes.c_void_p)):
                raise RuntimeError(f"{who}: the terrain upload failed")


def torch_init(model, pairs, max_distance=1.0, *, device=None, foot_pairs=(), com_body=None, max_contacts=None,
               max_rows=None, terrain=None, params=None):
    """torch_ffi.init(device, model=model, ...) and the distance query library for PyTorch."""
    import torch
    from nablaengine import torch_ffi
    check_terrain_params(terrain, params)
    with _LOCK:
        if _T:
            raise RuntimeError("nablaengine.dist_query: torch_init already called (one query library per process)")
        einfo = torch_ffi.init(device, model=model, foot_pairs=list(foot_pairs), com_body=com_body,
                               max_contacts=max_contacts, max_rows=max_rows,
                               **({"terrain": terrain} if terrain is not None else {}),
                               **({"params": params} if params else {}))
        if einfo["engine"] != "forest":
            raise ValueError("nablaengine.dist_query: the forest engine's models only")
        if einfo.get("actuator"):
            raise ValueError("nablaengine.dist_query: not with an actuator model yet")
        dev = torch_ffi._device_index(device)
        cc = torch.cuda.get_device_capability(dev)
        arch = config.env.get("DK_ARCH") or f"sm_{cc[0]}{cc[1]}"
        b = _build(model, einfo["foot_pairs"], einfo["com_body"], pairs, max_contacts, max_rows, False, arch, None,
                   "libdk_dist_torch", terrain, params)
        lib = ctypes.cdll.LoadLibrary(b["path"])
        if terrain is not None:
            torch_terrain_hooks(lib, [PREFIX])
        vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        up = getattr(lib, f"{PREFIX}_upload")
        up.argtypes = [vp, vp]
        q = getattr(lib, f"{PREFIX}_query")
        q.argtypes = [vp, i32, vp, vp, f32, vp, vp, vp, vp, vp]
        qv = getattr(lib, f"{PREFIX}_query_vjp")
        qv.argtypes = [vp, i32, vp, vp, f32, vp, vp, vp]
        _check_sizes(lib, int(einfo["nq"]), int(einfo["nv"]), b["nslot"], int(einfo["com_words"]))
        info = _info(b, max_distance, einfo, terrain)
        _T.update(lib=lib, query=q, query_vjp=qv, upload=[up], consts=np.ascontiguousarray(b["consts"], np.float32),
                  ready=set(), info=info, dmax=float(np.float32(max_distance)))
        return info


def torch_ready(T, t, who="nablaengine.dist_query"):
    """The device index of tensor t with the interface state T's constants uploaded there (once per device)."""
    import torch
    if not T:
        raise RuntimeError(f"{who}: call torch_init(model, pairs) first")
    dev = t.device.index
    if dev not in T["ready"]:
        with torch.cuda.device(dev):
            st = torch.cuda.current_stream(dev)
            for f in T["upload"]:
                rc = f(ctypes.c_void_p(T["consts"].ctypes.data), ctypes.c_void_p(st.cuda_stream))
                if rc:
                    raise RuntimeError(f"{who}: constant upload failed ({rc})")
            st.synchronize()
        T["ready"].add(dev)
    return dev


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


def torch_query_forward(T, qpos, com, dmax, who="nablaengine.dist_query"):
    """(dist, points, normal, far, face) tensors of the interface state T's query entry (no autograd)."""
    import torch
    dev = torch_ready(T, qpos, who)
    B, S = qpos.shape[0], T["info"]["nslot"]
    kw = dict(dtype=torch.float32, device=qpos.device)
    dist, pts, nrm = torch.empty((B, S), **kw), torch.empty((B, S, 2, 3), **kw), torch.empty((B, S, 3), **kw)
    far = torch.empty((B, S), dtype=torch.int32, device=qpos.device)
    face = torch.empty((B, S, 4 if T["info"].get("terrain") else 2), dtype=torch.int32, device=qpos.device)
    with torch.cuda.device(dev):
        st = torch.cuda.current_stream(dev).cuda_stream
        rc = T["query"](ctypes.c_void_p(st), B, _p(qpos), _p(com), dmax, _p(dist), _p(pts), _p(nrm), _p(far),
                        _p(face))
    if rc:
        raise RuntimeError(f"{who}: query launch failed ({rc})")
    return dist, pts, nrm, far, face


def torch_query_backward(T, qpos, com, gd, gp, dmax, who="nablaengine.dist_query"):
    """The qpos cotangent of the interface state T's query VJP entry."""
    import torch
    dev = torch_ready(T, qpos, who)
    gq = torch.empty_like(qpos)
    with torch.cuda.device(dev):
        st = torch.cuda.current_stream(dev).cuda_stream
        rc = T["query_vjp"](ctypes.c_void_p(st), qpos.shape[0], _p(qpos), _p(com), dmax, _p(gd.contiguous()),
                            _p(gp.contiguous()), _p(gq))
    if rc:
        raise RuntimeError(f"{who}: query VJP launch failed ({rc})")
    return gq


def torch_query_on(T, qpos, com, max_distance=None, faces=False, elements=False, who="nablaengine.dist_query"):
    """torch_query on the interface state T."""
    import torch
    if not T:
        raise RuntimeError(f"{who}: call torch_init(model, pairs) first")
    dmax = float(np.float32(T["dmax"] if max_distance is None else max_distance))

    class Q(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, c):
            ctx.save_for_backward(q, c)
            d, p, n, f, fc = torch_query_forward(T, q, c, dmax, who)
            ctx.mark_non_differentiable(n, f, fc)
            return d, p, n, f, fc

        @staticmethod
        def backward(ctx, gd, gp, gn, gf, gfc):
            q, c = ctx.saved_tensors
            gd = torch.zeros((q.shape[0], T["info"]["nslot"]), device=q.device) if gd is None else gd
            gp = torch.zeros((q.shape[0], T["info"]["nslot"], 2, 3), device=q.device) if gp is None else gp
            return torch_query_backward(T, q, c, gd, gp, dmax, who), None

    return query_outputs(Q.apply(qpos, com), faces, elements, who)


def torch_query(qpos, com, max_distance=None, faces=False, elements=False):
    """query() for PyTorch CUDA tensors."""
    return torch_query_on(_T, qpos, com, max_distance, faces, elements)
