"""The ray library's OptiX backend (RT cores): the same casts as raycore's software kernels,
with the hardware finding each ray's nearest primitive and the software's exact tests (raycore: MuJoCo Warp's ray_box /
_ray_triangle, the heightfield cells, the robot's Moller-Trumbore) recomputing its distance, id and normal in the
original frames.

OptiX's headers are NVIDIA's (proprietary / BSD-3 per file, the NVIDIA SDK license): they are not part of this
repository. $OPTIX_ROOT names an OptiX SDK (or NVIDIA/optix-dev) checkout whose include/ has optix.h (8.0 or later; the
driver must support its ABI). An optional backend: chosen by backend="optix" (or "auto" with $OPTIX_ROOT set);
the default is the software kernels, and without $OPTIX_ROOT nothing here is built."""
from pathlib import Path

import numpy as np

from nablaengine.sensors.rays import raycore
from nablaengine import config

TERRAIN_WALL = -1

from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

DEVICE_PROGRAMS = _cu.section("optix_rays.cuh", "device")

HOST = _cu.section("optix_rays.cuh", "host")


def optix_include():
    """The OptiX include directory ($OPTIX_ROOT/include), or None."""
    root = config.env.get("OPTIX_ROOT")
    if root and (Path(root) / "include" / "optix.h").exists():
        return str(Path(root) / "include")
    return None


def available():
    return optix_include() is not None


def build(arch, xla_include=None):
    """(the host library .so, the device programs' PTX) for arch, cached; xla_include: XLA's FFI headers for the JAX
    variant (the handler DkOptixRays)."""
    inc = optix_include()
    if inc is None:
        raise RuntimeError("OptiX not available: set $OPTIX_ROOT to an OptiX SDK (include/optix.h)")
    core = raycore.SOURCE.replace("extern \"C\" int dk_scene_rays(", "extern \"C\" int dk_scene_rays_sw(")
    host = core + HF_TRI + HOST
    if xla_include is not None:
        host = host.replace("#include <math.h>\n", "#include <math.h>\n#include <climits>\n", 1) + FFI_SOURCE
    host_flags = (["-O3", f"-arch={arch}", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-cudart", "static",
                   f"-I{inc}"] + ([f"-I{xla_include}"] if xla_include else []) + ["-ldl"])
    virt = "compute_" + arch.split("_")[1]
    ptx_flags = ["-O3", f"-arch={virt}", "-std=c++17", "-ptx", f"-I{inc}", "--use_fast_math"]
    lib = raycore.build_cuda_artifact(host, host_flags, f"libdk_optix{'_jax' if xla_include else ''}_{arch}",
                                      extra_key=DEVICE_PROGRAMS)
    ptx = raycore.build_cuda_artifact(DEVICE_PROGRAMS, ptx_flags, f"dk_optix_{arch}", suffix=".ptx")
    return lib, ptx


HF_TRI = _cu.section("optix_rays.cuh", "hf_tri")


def terrain_triangles(terrain):
    """(triangles (T, 9) world float32, element (T,) int32: box e or nbox + heightfield j, cell (T,) int32: 2 (r ncol + c)
    + k for a heightfield cell's triangle k, TERRAIN_WALL for its side walls and bottom, -1 for a box)."""
    tris, elem, cell = [], [], []
    nbox = len(terrain.boxes)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], np.float64)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6),
             (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    for e, b in enumerate(terrain.boxes):
        R, h = np.asarray(b[3:12]).reshape(3, 3), np.asarray(b[12:15])
        v = (corners * h) @ R.T + b[:3]
        for f in faces:
            tris.append(v[list(f)].reshape(-1))
            elem.append(e)
            cell.append(-1)
    for j, (hh, hi) in enumerate(zip(terrain.hf_head, terrain.hf_int)):
        pos, R, size = np.asarray(hh[:3]), np.asarray(hh[3:12]).reshape(3, 3), np.asarray(hh[12:16])
        nrow, ncol, adr = int(hi[0]), int(hi[1]), int(hi[2])
        h = np.asarray(terrain.hf_data[adr:adr + nrow * ncol]).reshape(nrow, ncol) * size[2]
        xs = np.linspace(-size[0], size[0], ncol)
        ys = np.linspace(-size[1], size[1], nrow)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        V = np.stack([gx, gy, h], -1)
        va, vb, vc, vd = V[:-1, :-1], V[:-1, 1:], V[1:, 1:], V[1:, :-1]
        r, c = np.meshgrid(np.arange(nrow - 1), np.arange(ncol - 1), indexing="ij")
        code = (r * ncol + c) * 2
        t0 = np.concatenate([va, vb, vc], -1).reshape(-1, 9)
        t1 = np.concatenate([va, vc, vd], -1).reshape(-1, 9)
        loc = np.concatenate([t0, t1])
        codes = np.concatenate([code.reshape(-1), code.reshape(-1) + 1])
        walls = []
        bot = -size[3]
        for line in (V[0], V[-1], V[:, 0], V[:, -1]):
            for a, b2 in zip(line[:-1], line[1:]):
                a0, b0 = a.copy(), b2.copy()
                a0[2] = b0[2] = bot
                walls += [np.concatenate([a0, b0, b2]), np.concatenate([a0, b2, a])]
        x0, x1, y0, y1 = -size[0], size[0], -size[1], size[1]
        walls += [np.array([x0, y0, bot, x1, y0, bot, x1, y1, bot]), np.array([x0, y0, bot, x1, y1, bot, x0, y1, bot])]
        loc = np.concatenate([loc, np.asarray(walls)])
        codes = np.concatenate([codes, np.full(len(walls), TERRAIN_WALL)])
        wv = loc.reshape(-1, 3) @ R.T + pos
        tris.append(wv.reshape(-1, 9))
        elem.append(np.full(len(loc), nbox + j))
        cell.append(codes)
    tri = np.concatenate([np.asarray(x, np.float64).reshape(-1, 9) for x in tris]) if tris else np.zeros((0, 9))
    el = np.concatenate([np.atleast_1d(np.asarray(x)) for x in elem]) if elem else np.zeros(0)
    ce = np.concatenate([np.atleast_1d(np.asarray(x)) for x in cell]) if cell else np.zeros(0)
    return tri.astype(np.float32), el.astype(np.int32), ce.astype(np.int32)


def mesh_ranges(robot):
    """(first, count) int32 arrays of triangle ranges per robot mesh geom for OptiX GAS building."""
    roots = list(robot["mroot"]) + [len(robot["nodei"])]
    first, count = [], []
    for g in range(len(robot["mroot"])):
        ni = robot["nodei"][roots[g]:roots[g + 1]]
        leaf = ni[:, 0] < 0
        starts = -ni[leaf, 0] - 1
        first.append(int(starts.min()))
        count.append(int(ni[leaf, 1].sum()))
    return np.asarray(first, np.int32), np.asarray(count, np.int32)


UNIT_BOX = None


def unit_box():
    global UNIT_BOX
    if UNIT_BOX is None:
        from nablaengine.contact.terrain import Terrain
        t, _, _ = terrain_triangles(Terrain(boxes=np.concatenate([np.zeros(3), np.eye(3).ravel(), np.ones(3)])[None]))
        UNIT_BOX = t
    return UNIT_BOX


FFI_SOURCE = _cu.section("optix_rays.cuh", "ffi")
