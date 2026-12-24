"""Distance queries of the forest engine: signed distances, closest points and normals between chosen geom or body
pairs, batched over worlds on the GPU, with the VJP with respect to qpos, from JAX and PyTorch.

Package layout:
- shims.cuh:    CUDA unit, XLA FFI, and terrain-upload shims
- build.py:     pair resolution, source generation, compilation, and output unpacking
- jax_api.py:   JAX FFI registration and differentiable query()
- torch_api.py: PyTorch ctypes/autograd torch_query()
"""
from .build import (
    FACE_NX, FACE_NY, FACE_NZ, FACE_PX, FACE_PY, FACE_PZ, FFI, FFI_TERRAIN, MAX_SLOTS, PREFIX, TERRAIN,
    TERRAIN_GEOM, TERRAIN_UNIT, UNIT, UNIT_NAME, _LOCK, _build, _check_sizes, _collision_geoms_of, _info,
    check_terrain_params, com_words, engine_text, library_sources, query_outputs, resolve, terrain_unit,
)
from .jax_api import (
    _J, init, jax_query, jax_query_backward, jax_query_forward, jax_terrain_hooks, query, query_backward,
    query_forward,
)
from .torch_api import (
    _T, torch_init, torch_query, torch_query_backward, torch_query_forward, torch_query_on, torch_ready,
    torch_terrain_hooks,
)

__all__ = (
    "FACE_NX", "FACE_NY", "FACE_NZ", "FACE_PX", "FACE_PY", "FACE_PZ", "FFI", "FFI_TERRAIN", "MAX_SLOTS", "PREFIX",
    "TERRAIN", "TERRAIN_GEOM", "TERRAIN_UNIT", "UNIT", "UNIT_NAME", "check_terrain_params", "com_words", "engine_text",
    "init", "jax_query", "jax_query_backward", "jax_query_forward", "jax_terrain_hooks", "library_sources", "query",
    "query_backward", "query_forward", "query_outputs", "resolve", "terrain_unit", "torch_init", "torch_query",
    "torch_query_backward", "torch_query_forward", "torch_query_on", "torch_ready", "torch_terrain_hooks",
)
