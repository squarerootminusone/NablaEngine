"""The step library's generated source, without JAX: translation units, variants, XLA FFI unit text, and build options.
jax_ffi re-exports every name in __all__.

Package layout:
- shims.py:      FFI/variant CUDA shim templates (co-located ffi_shims.cuh) and diagnostic kernels
- layout.py:     com/contact/capacity/tape layout helpers and adjoint stage resolution
- units.py:      library_sources() and build_plan() translation-unit assembly
"""
import sys
import types

from . import layout as _layout, shims as _shims, units as _units
from .layout import (
    _act_info, _anchor_words, _gain_tape_words, _iw_hoist, _iw_tape_words,
    _muscle_build, _noslip_pairs, _tag, _warn_rows, adj_stage, adj_stage_default,
    capacity, com_layout, con_width, con_words, contact_info, contact_spec,
)
from .shims import (
    DIAG, FFI_SURROGATE, FFI_TERRAIN, FFI_UNIT, FOREST_FWD_ATTR, FWD_SHIM, FWD_UNIT, FWD_VARIANT,
    LAST, MAX_DEVICES, NONFINITE_COT, NONFINITE_CTRL, NONFINITE_QPOS, NONFINITE_QVEL, NONFINITE_SHIFT,
    NSLOT, OVERFLOW_CONTACTS, OVERFLOW_ROWS, UPLOAD_ERR_SMEM, VARIANTS, VARIANT_UNIT,
    _ns_dep, diag_kernels_source, surrogate_units,
)
from .units import build_plan, library_sources

__all__ = ("VARIANTS", "FWD_VARIANT", "FWD_UNIT", "NONFINITE_QPOS", "NONFINITE_QVEL", "NONFINITE_CTRL",
           "NONFINITE_COT", "NONFINITE_SHIFT", "DIAG", "OVERFLOW_CONTACTS", "OVERFLOW_ROWS", "_ns_dep", "LAST",
           "NSLOT", "MAX_DEVICES", "UPLOAD_ERR_SMEM", "FOREST_FWD_ATTR",
           "VARIANT_UNIT", "FWD_SHIM", "FFI_UNIT", "FFI_SURROGATE", "surrogate_units", "FFI_TERRAIN",
           "_tag", "adj_stage_default", "adj_stage", "com_layout", "con_words", "contact_spec",
           "contact_info", "con_width",
           "capacity", "_warn_rows", "library_sources", "_muscle_build", "_act_info", "_gain_tape_words",
           "_iw_tape_words", "_iw_hoist", "_noslip_pairs", "build_plan", "_anchor_words",
           "diag_kernels_source")


class _Module(types.ModuleType):
    """Forward runtime overrides (e.g. `jax_ffi.VARIANTS = ...`) into the owning submodule."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for mod in (_shims, _layout, _units):
            if hasattr(mod, name):
                setattr(mod, name, value)


sys.modules[__name__].__class__ = _Module
