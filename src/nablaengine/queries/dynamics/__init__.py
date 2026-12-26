"""Dynamics, Jacobian, and kinematics queries of the forest engine, batched over worlds on the GPU, from JAX.

Package layout:
- shims.cuh:  XLA FFI handler source
- build.py:   model resolution, source generation, layout checks, and compilation
- jax_api.py: JAX FFI registration and differentiable kinematics/jacobian/dynamics()
"""
from .build import (
    FFI, UNIT, _LOCK, _build, _check_sizes, _default_com, _hash, _info, _resolve, library_sources, pw_offset,
)
from .jax_api import (
    _J, dynamics, init, jacobian, jacobian_backward, jacobian_forward, kinematics, kinematics_backward,
    kinematics_forward,
)

__all__ = (
    "FFI", "UNIT", "dynamics", "init", "jacobian", "jacobian_backward", "jacobian_forward", "kinematics",
    "kinematics_backward", "kinematics_forward", "library_sources", "pw_offset",
)
