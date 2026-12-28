"""The ray-casting library: CUDA source, build (nvcc, cached), and the scene data layout.

One thread per (world, ray). A ray is given in a per-world sensor frame (pos (B, 3), rot (B, 3, 3) row major): origin
pos + rot off, direction rot dir (dir unit, off / dir (N, 3)); it is cast against
  terrain    the static boxes and heightfields of a nablaengine.contact.terrain.Terrain (pack(cell): its 2-D broad-phase grid),
             walked cell by cell along the ray (2-D DDA), stopping at the first cell whose exit lies beyond the nearest
             hit; heightfields by a DDA over their cells (two triangles per cell, MuJoCo Warp's ray_hfield split along
             the (c, r)-(c+1, r+1) diagonal) plus their base box and side walls, as ray_hfield;
  floor      optionally the plane z = floor_z;
  objects    per-world boxes (B, K, 15: pos, rot row major, half sizes; half size 0 = absent);
  robot      triangle meshes, one per robot geom, each with a BVH (bvh.py), posed per world by its body's pose (xpos
             (B, nbody, 3), xquat (B, nbody, 4)) and the geom's local pose; meshes of exclude_body are skipped (the
             sensor's own body, as mjlab's RayCastSensor exclude_parent_body).
Output per ray: dist (the nearest hit's distance along the ray, -1 for none or beyond max_distance), id (int32: ID_*
category | index; -1 none) and the world normal. Ray-box and ray-triangle tests follow MuJoCo Warp's ray.py
(ray_box, _ray_triangle; github.com/google-deepmind/mujoco_warp, Apache License 2.0) for the terrain and objects; the
robot's triangles use the two-sided Moller-Trumbore test (MuJoCo's mju_rayMesh also tests every face from both sides)."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from nablaengine import config

ID_BOX, ID_HFIELD, ID_FLOOR, ID_OBJECT, ID_ROBOT = 0 << 24, 1 << 24, 2 << 24, 3 << 24, 4 << 24
ID_MASK = (1 << 24) - 1

from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

SOURCE = _cu.section("raycore.cuh", "source").replace(
    "@@RAY_PRIMS@@\n", _cu.load("contact/terrain/ray_prims.cuh"), 1
)


FFI_SOURCE = _cu.section("raycore.cuh", "ffi")


def cache_dir():
    from nablaengine.codegen import compiler
    return compiler.cache_dir()


_NVCC_VER_CACHE = {}


def _nvcc_version(nvcc):
    ver = _NVCC_VER_CACHE.get(nvcc)
    if ver is None:
        ver = subprocess.run([nvcc, "--version"], check=True, stdout=subprocess.PIPE,
                             universal_newlines=True).stdout
        _NVCC_VER_CACHE[nvcc] = ver
    return ver


def _include_headers_digest(flags):
    """Digest XLA FFI and OptiX headers under any -I flags so ABI upgrades invalidate cached artifacts."""
    h = hashlib.sha256()
    for flag in flags:
        if not flag.startswith("-I"):
            continue
        inc = Path(flag[2:])
        files = [inc / "xla" / "ffi" / "api" / f for f in ("api.h", "ffi.h", "c_api.h")]
        if inc.is_dir():
            files.extend(sorted(inc.glob("optix*.h")))
        for p in files:
            if p.is_file():
                h.update(str(p.relative_to(inc)).encode())
                h.update(b"\0")
                h.update(p.read_bytes())
                h.update(b"\0")
    return h.hexdigest()


def build_cuda_artifact(text, flags, name, extra_key="", suffix=".so"):
    """Compile CUDA source text with nvcc into a cached artifact (atomic temp files per PID)."""
    from nablaengine.codegen import cuda
    nvcc = cuda.nvcc()
    payload = json.dumps(dict(text=text, flags=list(flags), nvcc=nvcc, nvcc_version=_nvcc_version(nvcc),
                              headers=_include_headers_digest(flags), extra=extra_key), sort_keys=True)
    key = hashlib.sha256(payload.encode()).hexdigest()[:20]
    out = cache_dir() / f"{name}_{key}{suffix}"
    if not out.exists():
        pid = os.getpid()
        src = out.with_suffix(f".tmp{pid}.cu")
        tmp = out.with_suffix(f".tmp{pid}{suffix}")
        try:
            src.write_text(text)
            subprocess.run([nvcc, *flags, "-o", str(tmp), str(src)], check=True)
            os.replace(tmp, out)
        finally:
            src.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
    return out


def build(arch, include=None):
    """The shared library (nvcc -shared, the CUDA runtime static) for architecture arch (sm_XY), cached by source;
    include: XLA's FFI headers (jax.ffi.include_dir()) for the JAX variant with the handler DkSceneRays."""
    flags = ["-O3", f"-arch={arch}", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "-cudart", "static"]
    flags += config.env.get("DK_RAYS_FLAGS", "").split()
    text = SOURCE if include is None else SOURCE.replace("#include <math.h>\n", "#include <math.h>\n#include <climits>\n") + FFI_SOURCE
    if include is not None:
        flags.append(f"-I{include}")
    return build_cuda_artifact(text, flags, f"libdk_rays{'_jax' if include else ''}_{arch}")
