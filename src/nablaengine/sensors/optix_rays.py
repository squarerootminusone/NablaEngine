"""The ray library's OptiX backend (RT cores): the same casts as raycore's software kernels,
with the hardware finding each ray's nearest primitive and the software's exact tests (raycore: MuJoCo Warp's ray_box /
_ray_triangle, the heightfield cells, the robot's Moller-Trumbore) recomputing its distance, id and normal in the
original frames.

OptiX's headers are NVIDIA's (proprietary / BSD-3 per file, the NVIDIA SDK license): they are not part of this
repository. $OPTIX_ROOT names an OptiX SDK (or NVIDIA/optix-dev) checkout whose include/ has optix.h (8.0 or later; the
driver must support its ABI). An optional backend: chosen by backend="optix" (or "auto" with $OPTIX_ROOT set);
the default is the software kernels, and without $OPTIX_ROOT nothing here is built."""
import ctypes
from pathlib import Path

import numpy as np

from nablaengine.sensors import raycore
from nablaengine import config

TERRAIN_WALL = -1

from nablaengine import _cuh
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


UNIT_BOX = None


def unit_box():
    global UNIT_BOX
    if UNIT_BOX is None:
        from nablaengine.terrain import Terrain
        t, _, _ = terrain_triangles(Terrain(boxes=np.concatenate([np.zeros(3), np.eye(3).ravel(), np.ones(3)])[None]))
        UNIT_BOX = t
    return UNIT_BOX


class OptixSceneRays:
    """SceneRays (torch_rays) on the OptiX backend: the same constructor arguments and cast()."""

    def __init__(self, device="cuda", terrain=None, cell=1.0, floor_z=None, robot=None, nbody=0, exclude_body=-1):
        import torch
        from nablaengine.sensors.torch_rays import SceneRays
        self.torch, self.device = torch, torch.device(device)
        self.sw = SceneRays(device, terrain=terrain, cell=cell, floor_z=floor_z, robot=robot, nbody=nbody,
                            exclude_body=exclude_body)
        cc = torch.cuda.get_device_capability(self.device)
        libp, ptx = build(f"sm_{cc[0]}{cc[1]}")
        lib = ctypes.cdll.LoadLibrary(str(libp))
        vp, ci, cf, cu = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_uint
        lib.dkx_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(vp)]
        lib.dkx_destroy.argtypes = [vp]
        lib.dkx_set_geometry.argtypes = [vp, vp, cu, vp, vp, vp, ci, vp]
        lib.dkx_cast.argtypes = [vp, vp, vp, ci, ci, vp, vp, vp, vp, cf, vp, cu, vp, vp, vp, vp, vp, vp, vp, vp, vp]
        self.lib = lib
        h = vp()
        code = Path(ptx).read_bytes()
        with torch.cuda.device(self.device):
            rc = lib.dkx_create(code, len(code), ctypes.byref(h))
        if rc:
            raise RuntimeError(f"dkx_create failed ({rc})")
        self.h = h
        t = lambda x, dt: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=self.device)
        if terrain is not None:
            tri, el, ce = terrain_triangles(terrain)
            lo, hi = tri.reshape(-1, 3).min(0), tri.reshape(-1, 3).max(0)
        else:
            tri, el, ce = np.zeros((0, 9), np.float32), np.zeros(1, np.int32), np.zeros(1, np.int32)
            lo, hi = np.zeros(3), np.zeros(3)
        self.extent = (lo, hi)
        self.ttri, self.tel, self.tce = t(tri if len(tri) else np.zeros((1, 9)), torch.float32), t(el, torch.int32), t(ce, torch.int32)
        if robot is not None:
            first, count = self._mesh_ranges(robot)
        else:
            first, count = np.zeros(1, np.int32), np.zeros(1, np.int32)
        self.mfirst, self.mcount = t(first, torch.int32), t(count, torch.int32)
        self.box = t(unit_box(), torch.float32)
        mt = self.sw.scene.tri if robot is not None else None
        rc = lib.dkx_set_geometry(h, self.ttri.data_ptr(), len(tri), mt, first.ctypes.data, count.ctypes.data,
                                  len(first) if robot is not None else 0, self.box.data_ptr())
        if rc:
            raise RuntimeError(f"dkx_set_geometry failed ({rc})")
        self._shift = {}

    def __del__(self):
        h = getattr(self, "h", None)
        lib = getattr(self, "lib", None)
        if h and lib is not None and getattr(h, "value", None):
            try:
                lib.dkx_destroy(h)
            except Exception:
                pass
            self.h = None

    @staticmethod
    def _mesh_ranges(robot):
        roots = list(robot["mroot"]) + [len(robot["nodei"])]
        first, count = [], []
        for g in range(len(robot["mroot"])):
            ni = robot["nodei"][roots[g]:roots[g + 1]]
            leaf = ni[:, 0] < 0
            starts = -ni[leaf, 0] - 1
            first.append(int(starts.min()))
            count.append(int(ni[leaf, 1].sum()))
        return np.asarray(first, np.int32), np.asarray(count, np.int32)

    def shift(self, B, maxd):
        """(B, 3) world cell offsets: a 3-D grid of cells larger than the terrain's extent plus twice the ray length
        (and 4 m of robot), centred at the origin."""
        key = (B, round(float(maxd), 3))
        if key not in self._shift:
            from nablaengine.sensors._rays_common import world_shift
            self._shift[key] = self.torch.as_tensor(world_shift(self.extent, B, maxd), device=self.device)
        return self._shift[key]

    def cast(self, pos, rot, off, dirs, max_distance=10.0, xpos=None, xquat=None, objects=None, normals=False,
             robot=True, exclude_body=None):
        torch = self.torch
        from nablaengine.sensors.torch_rays import _Scene
        B, N = pos.shape[0], off.shape[0]
        f = lambda x: x.to(self.device, torch.float32).contiguous()
        pos, rot, off, dirs = f(pos), f(rot).reshape(B, 9), f(off), f(dirs)
        s = _Scene.from_buffer_copy(self.sw.scene)
        keep = []
        if s.nmesh and robot:
            xpos, xquat = f(xpos), f(xquat)
            keep += [xpos, xquat]
            s.xpos, s.xquat = xpos.data_ptr(), xquat.data_ptr()
        else:
            s.nmesh = 0
        if exclude_body is not None:
            s.exclude_body = int(exclude_body)
        if objects is not None:
            objects = f(objects)
            keep.append(objects)
            s.nobj, s.obj = objects.shape[1], objects.data_ptr()
        else:
            s.nobj = 0
        t = torch.empty(B, N, device=self.device)
        inst = torch.empty(B, N, dtype=torch.int32, device=self.device)
        prim = torch.empty(B, N, dtype=torch.int32, device=self.device)
        dist = torch.empty(B, N, device=self.device)
        gid = torch.empty(B, N, dtype=torch.int32, device=self.device)
        nrm = torch.empty(B, N, 3, device=self.device) if normals else None
        st = torch.cuda.current_stream(self.device).cuda_stream
        mask = 1 | 2 | (4 if s.nmesh else 0)
        sh = self.shift(B, max_distance)
        rc = self.lib.dkx_cast(self.h, st, ctypes.byref(s), B, N, pos.data_ptr(), rot.data_ptr(), off.data_ptr(),
                               dirs.data_ptr(), float(max_distance), sh.data_ptr(), mask, self.tel.data_ptr(),
                               self.tce.data_ptr(), self.mfirst.data_ptr(), t.data_ptr(), inst.data_ptr(),
                               prim.data_ptr(), dist.data_ptr(), gid.data_ptr(), nrm.data_ptr() if normals else None)
        if rc:
            raise RuntimeError(f"dkx_cast failed ({rc})")
        return (dist, gid, nrm) if normals else (dist, gid)


FFI_SOURCE = _cu.section("optix_rays.cuh", "ffi")
