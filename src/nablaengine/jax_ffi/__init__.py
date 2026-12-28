"""The engine as a differentiable JAX op: one control step with an analytic VJP, and the kinematics outputs of MJX's
mjx.kinematics + com_pos + com_vel with their VJP, for differentiable rollouts (BPTT through lax.scan).

Package layout:
- library.py:  init(): the step library, built or loaded, and the process's state (_STATE)
- calls.py:    forward, backward, kinematics_forward / _backward, contact_table: the library's calls, no custom_vjp
- vjp.py:      step, make_step, kinematics, scale_grad, remat_policy: the differentiable functions
- terrain.py:  set_terrain, raycast, grid_pattern
- counters.py: diagnostics, capacity overflows, last_forward, launch_info
- physics.py:  EnginePhysics and check_model
"""
import sys
import types

from nablaengine.codegen import compiler as _compiler, sources as _sources
from nablaengine.codegen.compiler import STATS, _build, cache_dir, real_dtype, unit_command
from nablaengine.codegen.sources import (DIAG, FFI_UNIT, FWD_UNIT, FWD_VARIANT, LAST, NSLOT,
    NONFINITE_COT, NONFINITE_CTRL, NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_SHIFT, OVERFLOW_CONTACTS, OVERFLOW_ROWS,
    VARIANTS, VARIANT_UNIT, _anchor_words, _iw_hoist, _muscle_build, _noslip_pairs, _tag,
    adj_stage, build_plan, com_layout, con_width, con_words, contact_info,
    contact_spec, library_sources)

from . import calls as _calls, counters as _counters, library as _library, physics as _physics, terrain as _terrain, vjp as _vjp
from .calls import backward, contact_table, forward, kinematics_backward, kinematics_forward
from .counters import (capacity_counts, decode_diagnostics, diagnostics, last_forward, launch_info, read_diagnostics,
                       set_overflow_warnings, warn_overflow)
from .library import (CLAMP_KV, CLAMP_SOFT, GRAD_DECAY, ITERATIONS, NORMAL, SUBSTEPS, _STATE, _arch, _com_words,
                      _info_words, _init, _model, ensure_jax_ffi, init, rec_words, tape_bytes, warm_words)
from .physics import EnginePhysics, check_model
from .terrain import _TERRAIN, grid_pattern, raycast, set_terrain
from .vjp import KIN_NAME, OUT_NAME, REMAT_NAMES, TAPE_NAME, kinematics, make_step, remat_policy, scale_grad, step


class _Module(types.ModuleType):
    """A name assigned here (a script that swaps jax_ffi.VARIANTS, library_sources, _build or init) is assigned in every
    file of the interface, and in sources and compiler, that has it, so the code there sees it."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for mod in (_library, _calls, _vjp, _terrain, _counters, _physics, _sources, _compiler):
            if name in vars(mod):
                setattr(mod, name, value)


sys.modules[__name__].__class__ = _Module
