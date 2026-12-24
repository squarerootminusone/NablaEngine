"""Dynamics queries of the forest engine: the joint-space mass matrix M(q), the bias force qfrc_bias(q, qdot) and the
Jacobians of world points on bodies, batched over worlds, on the GPU (no host round trip), from JAX and PyTorch.

Package layout:
- shims.cuh:    XLA FFI handler definitions
- build.py:     model resolution, CUDA source generation, compilation, and com layout helpers
- jax_api.py:   JAX FFI interface (dynamics, jacobian, kinematics)
- torch_api.py: PyTorch ctypes/autograd interface (torch_dynamics, torch_jacobian, torch_kinematics)
"""
from .build import FFI, UNIT, _LOCK, _build, _check_sizes, _default_com, _hash, _info, _resolve, library_sources, pw_offset
from .jax_api import (
    _J, dynamics, init, jacobian, jacobian_backward, jacobian_forward, kinematics, kinematics_backward,
    kinematics_forward,
)
from .torch_api import (
    _T, torch_dynamics, torch_init, torch_jacobian, torch_kinematics, torch_kinematics_backward,
)

__all__ = (
    "FFI", "UNIT", "dynamics", "init", "jacobian", "jacobian_backward", "jacobian_forward", "kinematics",
    "kinematics_backward", "kinematics_forward", "library_sources", "pw_offset", "torch_dynamics", "torch_init",
    "torch_jacobian", "torch_kinematics", "torch_kinematics_backward",
)
