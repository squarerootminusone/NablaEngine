"""Shared scene layout, terrain packing, and ray-cone helpers for sensors.jax_rays and sensors.torch_rays."""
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
