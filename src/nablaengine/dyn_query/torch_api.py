"""PyTorch ctypes/autograd interface for nablaengine.dyn_query."""
import ctypes

import numpy as np

from nablaengine import compiler

from .build import _LOCK, _build, _check_sizes, _default_com, _hash, _info, _resolve, pw_offset

_T = {}


def _trd():
    import torch
    return torch.float64 if compiler.real_dtype() == np.float64 else torch.float32


def torch_init(device=None, model=None, foot_pairs=None, com_body=None, params=None, pw_off=3, com_layout=None):
    """The query library for PyTorch (ctypes entries on torch's current stream; no FFI unit, no jax needed)."""
    import torch
    from nablaengine import cuda
    with _LOCK:
        m, fp, com, params = _resolve(model, foot_pairs, com_body, params)
        pw_off = pw_offset(m, params, com_layout, pw_off)
        if _T:
            if _T["consts_hash"] != _hash(m, com, params) or _T["info"]["pw_off"] != pw_off:
                raise RuntimeError("nablaengine.dyn_query: torch_init already called with another model")
            return _T["info"]
        dev = torch.device(device if device is not None else "cuda").index
        dev = torch.cuda.current_device() if dev is None else dev
        cc = torch.cuda.get_device_capability(dev)
        arch = f"sm_{cc[0]}{cc[1]}"
        cuda.arch()
        b = _build(m, com, params, False, arch, None, "libdk_dynq_torch", pw_off)
        lib = ctypes.cdll.LoadLibrary(b["path"])
        P = ctypes.c_void_p
        lib.dq_upload.argtypes = [P, P]
        lib.dq_dynamics.argtypes = [P, ctypes.c_int, P, P, P, P, P]
        lib.dq_jacobian.argtypes = [P, ctypes.c_int, ctypes.c_int, P, P, P, P, P]
        lib.dq_jacobian_vjp.argtypes = [P, ctypes.c_int, ctypes.c_int, P, P, P, P, P, P, P]
        sizeof = _check_sizes(lib, m, pw_off + (params.width(m.nv) if params else 0))
        lib.dq_kinematics.argtypes = [P, ctypes.c_int] + [P] * 8
        lib.dq_kinematics_vjp.argtypes = [P, ctypes.c_int] + [P] * 12
        info = dict(_info(m, fp, com, params, b, sizeof, pw_off), pw_off=pw_off)
        _T.update(lib=lib, info=info, consts=np.ascontiguousarray(b["consts"], compiler.real_dtype()), ready=set(), m=m,
                  consts_hash=_hash(m, com, params), com_row=_default_com(m, com, params, pw_off))
        return info


def _tlib(device):
    import torch
    if not _T:
        raise RuntimeError("nablaengine.dyn_query: call dyn_query.torch_init() first")
    dev = device.index if device.index is not None else torch.cuda.current_device()
    st = torch.cuda.current_stream(dev)
    if dev not in _T["ready"]:
        with torch.cuda.device(dev):
            rc = _T["lib"].dq_upload(_T["consts"].ctypes.data, st.cuda_stream)
            st.synchronize()
        if rc:
            raise RuntimeError(f"nablaengine.dyn_query: constant upload failed ({rc})")
        _T["ready"].add(dev)
    return _T["lib"], dev, st.cuda_stream


def _tcheck(rc, what):
    if rc:
        raise RuntimeError(f"nablaengine.dyn_query: {what} failed (cudaError {rc})")


def torch_dynamics(qpos, qvel, com=None):
    """(M (B, nv, nv), bias (B, nv)) as dynamics(), torch tensors on qpos's device (no gradient)."""
    import torch
    lib, dev, st = _tlib(qpos.device)
    nv = _T["info"]["nv"]
    qpos = qpos.detach().to(_trd()).contiguous()
    qvel = qvel.detach().to(_trd()).contiguous()
    B = qpos.shape[0]
    if com is None:
        com = torch.as_tensor(_T["com_row"], dtype=_trd(), device=qpos.device).expand(B, -1)
    com = com.detach().to(_trd()).contiguous()
    assert qpos.shape == (B, _T["info"]["nq"]) and qvel.shape == (B, nv) and com.shape == (B, _T["info"]["com_words"])
    M = torch.empty((B, nv, nv), dtype=_trd(), device=qpos.device)
    bias = torch.empty((B, nv), dtype=_trd(), device=qpos.device)
    with torch.cuda.device(dev):
        _tcheck(lib.dq_dynamics(st, B, qpos.data_ptr(), qvel.data_ptr(), com.data_ptr(), M.data_ptr(),
                                bias.data_ptr()), "k_dq_dyn")
    return M, bias


def _tjac_args(qpos, bodies, points):
    import torch
    B = qpos.shape[0]
    points = torch.as_tensor(points, dtype=_trd(), device=qpos.device)
    if points.dim() == 2:
        points = points.expand(B, -1, -1)
    bodies = torch.as_tensor(bodies, dtype=torch.int32, device=qpos.device)
    if bodies.dim() == 1:
        bodies = bodies.expand(B, -1)
    if tuple(points.shape[:2]) != tuple(bodies.shape) or points.shape[2] != 3:
        raise ValueError(f"dyn_query.torch_jacobian: bodies {tuple(bodies.shape)} and points {tuple(points.shape)}")
    return bodies.contiguous(), points


def _torch_jac_fn():
    import torch

    class Jac(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, bodies, points):
            lib, dev, st = _tlib(qpos.device)
            q = qpos.detach().to(_trd()).contiguous()
            p = points.detach().to(_trd()).contiguous()
            B, P, nv = q.shape[0], bodies.shape[1], _T["info"]["nv"]
            jp = torch.empty((B, P, 3, nv), dtype=_trd(), device=q.device)
            jr = torch.empty_like(jp)
            with torch.cuda.device(dev):
                _tcheck(lib.dq_jacobian(st, B, P, q.data_ptr(), bodies.data_ptr(), p.data_ptr(), jp.data_ptr(),
                                        jr.data_ptr()), "k_dq_jac")
            ctx.save_for_backward(q, bodies, p)
            return jp, jr

        @staticmethod
        def backward(ctx, gjp, gjr):
            q, bodies, p = ctx.saved_tensors
            lib, dev, st = _tlib(q.device)
            gjp = (torch.zeros((*bodies.shape, 3, _T["info"]["nv"]), device=q.device) if gjp is None
                   else gjp.to(_trd()).contiguous())
            gjr = torch.zeros_like(gjp) if gjr is None else gjr.to(_trd()).contiguous()
            gq, gp = torch.empty_like(q), torch.empty_like(p)
            with torch.cuda.device(dev):
                _tcheck(lib.dq_jacobian_vjp(st, q.shape[0], bodies.shape[1], q.data_ptr(), bodies.data_ptr(),
                                            p.data_ptr(), gjp.data_ptr(), gjr.data_ptr(), gq.data_ptr(),
                                            gp.data_ptr()), "k_dq_jac_vjp")
            return gq, None, gp

    return Jac


def torch_jacobian(qpos, bodies, points):
    """(jacp, jacr) (B, P, 3, nv) as jacobian(), differentiable (torch.autograd) in qpos and points."""
    if "jac_fn" not in _T:
        _T["jac_fn"] = _torch_jac_fn()
    bodies, points = _tjac_args(qpos, bodies, points)
    return _T["jac_fn"].apply(qpos, bodies, points)


def _torch_kin_fn():
    import torch

    class Kin(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, com):
            lib, dev, st = _tlib(qpos.device)
            q, v = qpos.detach().to(_trd()).contiguous(), qvel.detach().to(_trd()).contiguous()
            c = com.detach().to(_trd()).contiguous()
            B, nb, nq = q.shape[0], _T["info"]["nbody"], _T["info"]["nq"]
            kw = dict(dtype=_trd(), device=q.device)
            outs = [torch.empty((B, nq), **kw), torch.empty((B, nb, 3), **kw), torch.empty((B, nb, 4), **kw),
                    torch.empty((B, nb, 6), **kw), torch.empty((B, nb, 3), **kw)]
            with torch.cuda.device(dev):
                _tcheck(lib.dq_kinematics(st, B, q.data_ptr(), v.data_ptr(), c.data_ptr(),
                                          *[o.data_ptr() for o in outs]), "k_dq_kin")
            ctx.save_for_backward(q, v, c)
            return tuple(outs)

        @staticmethod
        def backward(ctx, *g):
            q, v, c = ctx.saved_tensors
            gq, gv = _torch_kin_vjp(q, v, c, g)
            return gq, gv, None

    return Kin


def _torch_kin_vjp(q, v, c, g):
    import torch
    lib, dev, st = _tlib(q.device)
    B, nb, nq = q.shape[0], _T["info"]["nbody"], _T["info"]["nq"]
    shapes = [(B, nq), (B, nb, 3), (B, nb, 4), (B, nb, 6), (B, nb, 3)]
    g = [torch.zeros(s, dtype=_trd(), device=q.device) if x is None else x.detach().to(_trd()).contiguous()
         for x, s in zip(g, shapes)]
    gq, gv = torch.empty_like(q), torch.empty_like(v)
    with torch.cuda.device(dev):
        _tcheck(lib.dq_kinematics_vjp(st, B, q.data_ptr(), v.data_ptr(), c.data_ptr(),
                                      *[x.data_ptr() for x in g], None, None, gq.data_ptr(), gv.data_ptr()),
                "k_dq_kin_vjp")
    return gq, gv


def _torch_com(com, B, device):
    import torch
    row = torch.as_tensor(_T["com_row"], dtype=_trd(), device=device)
    if com is None:
        return row.expand(B, -1)
    if com.shape[1] < row.shape[0]:
        return torch.cat([com.to(_trd()), row[com.shape[1]:].expand(B, -1)], dim=1)
    return com


def torch_kinematics(qpos, qvel, com=None):
    """(qpos_n, xpos, xquat, cvel, subtree_com) as kinematics(), differentiable (torch.autograd)."""
    if "kin_fn" not in _T:
        _T["kin_fn"] = _torch_kin_fn()
    _tlib(qpos.device)
    return _T["kin_fn"].apply(qpos, qvel, _torch_com(com, qpos.shape[0], qpos.device))


def torch_kinematics_backward(qpos, qvel, com, g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com):
    """(g_qpos (B, nq), g_qvel (B, nv)) of torch_kinematics at (qpos, qvel, com)."""
    _tlib(qpos.device)
    q, v = qpos.detach().to(_trd()).contiguous(), qvel.detach().to(_trd()).contiguous()
    c = _torch_com(com, q.shape[0], q.device).detach().to(_trd()).contiguous()
    return _torch_kin_vjp(q, v, c, (g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com))
