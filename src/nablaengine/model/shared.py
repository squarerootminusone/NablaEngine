"""Helpers both engines (and JAX / PyTorch interfaces) use unchanged: pure functions of their arguments."""

import numpy as np


def loader(layouts, sizes):
    """C++ statements copying the packed constants (float32 array at the host pointer p, advanced as they are read)
    into the DKC symbols of layouts [(symbol, kind, count, width)] with sizes {unit: n}: kind "i" int, "u" unsigned 32-bit
    as two 16-bit halves, else float."""
    lines, tmp = [], 0
    for sym, kind, cnt, width in layouts:
        size = (sizes[cnt] if isinstance(cnt, str) else cnt) * width
        if kind == "i":
            lines.append(f"  {{ static int t{tmp}[{size}]; for (int i = 0; i < {size}; i++) t{tmp}[i] = (int)p[i]; "
                         f"cudaMemcpyToSymbol({sym}, t{tmp}, {size * 4}); p += {size}; }}")
            tmp += 1
        elif kind == "u":
            n = size
            lines.append(f"  {{ static unsigned int t{tmp}[{n}]; for (int i = 0; i < {n}; i++) "
                         f"t{tmp}[i] = (unsigned int)p[2 * i] | ((unsigned int)p[2 * i + 1] << 16); "
                         f"cudaMemcpyToSymbol({sym}, t{tmp}, {n * 4}); p += {2 * n}; }}")
            tmp += 1
        else:
            lines.append(f"  cudaMemcpyToSymbol({sym}, p, {size * 4}); p += {size};")
    return "\n".join(lines)


def _yaw_rotation(rot):
    import torch
    x = rot[:, :, 0].clone()
    x[:, 2] = 0
    xn = x.norm(dim=1)
    sing = xn < 0.1
    y = rot[:, :, 1].clone()
    y[:, 2] = 0
    y = y / y.norm(dim=1).clamp(min=1e-6).unsqueeze(-1)
    xy = torch.zeros_like(y)
    xy[:, 0], xy[:, 1] = y[:, 1], -y[:, 0]
    x = torch.where(sing.unsqueeze(-1), xy, x)
    xn = torch.where(sing, torch.ones_like(xn), xn)
    x = x / xn.clamp(min=1e-6).unsqueeze(-1)
    out = torch.zeros((rot.shape[0], 3, 3), device=rot.device, dtype=rot.dtype)
    out[:, 0, 0], out[:, 1, 0], out[:, 0, 1], out[:, 1, 1], out[:, 2, 2] = x[:, 0], x[:, 1], -x[:, 1], x[:, 0], 1
    return out


def grid_pattern(size=(1.0, 1.0), resolution=0.1, direction=(0.0, 0.0, -1.0), device=None):
    """(offsets (N, 3), directions (N, 3)) of a grid of parallel rays in the frame, as mjlab's
    GridPatternCfg(size, resolution, direction).generate_rays."""
    import torch
    x = torch.arange(-size[0] / 2, size[0] / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32)
    y = torch.arange(-size[1] / 2, size[1] / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    off = torch.zeros((gx.numel(), 3), device=device, dtype=torch.float32)
    off[:, 0], off[:, 1] = gx.flatten(), gy.flatten()
    d = torch.tensor(direction, device=device, dtype=torch.float32)
    return off, (d / d.norm()).unsqueeze(0).expand(gx.numel(), 3).clone()


def tri_unpack(packed, n):
    """(..., n (n + 1) / 2) packed lower triangles TRI(i, j) -> (..., n, n) lower-triangular matrices."""
    packed = np.asarray(packed)
    i, j = np.tril_indices(n)
    out = np.zeros(packed.shape[:-1] + (n, n), packed.dtype)
    out[..., i, j] = packed[..., i * (i + 1) // 2 + j]
    return out


def children_of(m):
    """[[child body ids] per body]."""
    children = [[] for _ in range(m.nbody)]
    for b in range(1, m.nbody):
        children[m.body_parentid[b]].append(b)
    return children


def max_depth(m):
    """The kinematic tree's maximum depth (constants' second result)."""
    depth = [0] * m.nbody
    for b in range(1, m.nbody):
        depth[b] = depth[m.body_parentid[b]] + 1
    return max(depth)


def dof_body_root6(m):
    """True when body 1 (the free root) has dofs 0-5 and every later dof i is the only dof of body i - 4 (bodies and
    dofs in the same order): a contact's support mask is then a shift of its bodies' chain mask (support_mask)."""
    d = np.asarray(m.dof_bodyid)
    return m.nv >= 6 and bool((d[:6] == 1).all() and (d[6:] == np.arange(6, m.nv) - 4).all())


def shapes(m, B):
    """{output: shape} of one call for batch size B."""
    nb = m.nbody
    return dict(qpos_n=(B, m.nq), xpos=(B, nb, 3), xquat=(B, nb, 4), cvel=(B, nb, 6), subtree_com=(B, nb, 3))


def quat_mul(a, b):
    """Hamilton product of (..., 4) (w, x, y, z) quaternions (NumPy)."""
    a, b = np.asarray(a), np.asarray(b)
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def quat_matrix(xp, q, axis=-1):
    """Rotation matrices of unit quaternions q (w, x, y, z); axis=-1 -> (..., 3, 3), axis=0 -> (3, 3, ...).
    Works with numpy, jax.numpy, torch, or envs.ops."""
    if axis == 0:
        w, x, y, z = q[0], q[1], q[2], q[3]
        r = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
             2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
             2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
        return xp.stack(r, 0).reshape((3, 3) + tuple(q.shape[1:]))
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return xp.stack(r, -1).reshape(q.shape[:-1] + (3, 3))
