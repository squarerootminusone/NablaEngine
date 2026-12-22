"""Shared scene layout, terrain packing, OptiX shift, and ray-cone helpers for sensors.{jax,torch,optix}_rays."""
import ctypes

import numpy as np


class _Scene(ctypes.Structure):
    _fields_ = [("box", ctypes.c_void_p), ("hfh", ctypes.c_void_p), ("hfd", ctypes.c_void_p), ("grid", ctypes.c_void_p),
                ("cellz", ctypes.c_void_p),
                ("hfi", ctypes.c_void_p), ("cstart", ctypes.c_void_p), ("citems", ctypes.c_void_p),
                ("has_floor", ctypes.c_int), ("floor_z", ctypes.c_float), ("zmax", ctypes.c_float),
                ("nobj", ctypes.c_int),
                ("obj", ctypes.c_void_p), ("nmesh", ctypes.c_int), ("nbody", ctypes.c_int),
                ("exclude_body", ctypes.c_int), ("mgeom", ctypes.c_void_p), ("mroot", ctypes.c_void_p),
                ("nodeb", ctypes.c_void_p), ("nodei", ctypes.c_void_p), ("tri", ctypes.c_void_p),
                ("xpos", ctypes.c_void_p), ("xquat", ctypes.c_void_p), ("mpose", ctypes.c_void_p),
                ("mmask", ctypes.c_void_p)]


def cell_tops(terrain, pk):
    """The highest point of each broad-phase cell's elements (nx ny,): a box's top corner, a heightfield's top
    (pos z + size z); -inf for an empty cell."""
    tops = [b[2] + float(np.abs(np.asarray(b[3:12]).reshape(3, 3)[2]) @ np.asarray(b[12:15])) for b in terrain.boxes]
    tops += [h[2] + abs(h[11]) * h[14] + abs(h[9]) * h[12] + abs(h[10]) * h[13] for h in terrain.hf_head]
    tops = np.asarray(tops + [0.0], np.float64)
    nx, ny = int(pk["grid"][3]), int(pk["grid"][4])
    start, items = pk["cell_start"], pk["cell_items"]
    out = np.full(nx * ny, -1e30, np.float32)
    for c in range(nx * ny):
        if start[c + 1] > start[c]:
            out[c] = tops[items[start[c]:start[c + 1]]].max() + 1e-4
    return out


def cone(dirs, off=None):
    """(cos, sin, offset_max): the half angle about the sensor x axis that holds every direction of dirs (N, 3), and
    the largest offset norm of off (N, 3) (NumPy; the mesh culling's constants of a ray pattern)."""
    cx = float(np.clip(np.min(np.asarray(dirs)[:, 0]), -1, 1))
    om = float(np.max(np.linalg.norm(np.asarray(off), axis=1))) if off is not None and len(off) else 0.0
    return cx, float(np.sqrt(max(0.0, 1 - cx * cx))), om


TERRAIN_FIELDS = (
    ("box", "boxes", False),
    ("hfh", "hf_head", False),
    ("hfd", "hf_data", False),
    ("grid", "grid", False),
    ("hfi", "hf_int", True),
    ("cstart", "cell_start", True),
    ("citems", "cell_items", True),
)

ROBOT_FIELDS = (
    ("mgeom", False),
    ("mroot", True),
    ("nodeb", False),
    ("nodei", True),
    ("tri", False),
)

VJP_PARAM_NAMES = ("p0", "p1", "min_cos", "ac0", "ac1", "ac2", "aw0", "aw1", "aw2", "l0", "l1", "l2")


def populate_scene(terrain, cell, floor_z, robot, nbody, exclude_body, put_f32, put_i32, ptr_fn):
    """Populate a _Scene ctypes struct using backend-supplied upload and pointer callables; returns (scene, keep)."""
    s = _Scene()
    arrs = []
    if terrain is not None:
        pk = terrain.pack(cell)
        ct = cell_tops(terrain, pk)
        s.zmax = float(np.max(ct))
        for attr, key, is_int in TERRAIN_FIELDS:
            raw = pk[key]
            val = np.ascontiguousarray(raw).reshape(-1) if np.size(raw) else np.zeros(1)
            a = (put_i32 if is_int else put_f32)(val)
            arrs.append(a)
            setattr(s, attr, ptr_fn(a))
        a = put_f32(ct)
        arrs.append(a)
        s.cellz = ptr_fn(a)
    s.has_floor, s.floor_z = int(floor_z is not None), float(floor_z or 0.0)
    if robot is not None:
        for attr, is_int in ROBOT_FIELDS:
            a = (put_i32 if is_int else put_f32)(robot[attr])
            arrs.append(a)
            setattr(s, attr, ptr_fn(a))
        s.nmesh = len(robot["mgeom"])
    s.nbody, s.exclude_body = int(nbody), int(exclude_body)
    return s, arrs


def mbody_array(robot):
    """Body index of each robot mesh geom as int32 (or a 1-element zero array without robot meshes)."""
    return np.asarray(robot["mgeom"])[:, 0].astype(np.int32) if robot is not None else np.zeros(1, np.int32)


def world_shift(extent, B, maxd):
    """(B, 3) float32 world cell offsets: a 3-D grid of cells larger than terrain extent + 2*maxd + 4 m."""
    lo, hi = extent
    size = (hi - lo) + 2 * float(maxd) + 4.0
    n = int(np.ceil(B ** (1 / 3)))
    i = np.arange(B)
    g = np.stack([i % n, (i // n) % n, i // (n * n)], 1) - (n - 1) / 2
    return (g * size).astype(np.float32)
