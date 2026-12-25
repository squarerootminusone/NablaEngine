"""Per-world capacity diagnostics of the forest engine's forward (init(capacity_diag=True); off: the text unchanged).

All device, host, and FFI hooks live under `#if FEAT_CAPACITY_DIAG` in forest_engine/step.py, forest_engine/host.py,
sources.py, and torch_ffi.py; this module switches the feature on via `_patch.feature`.
"""

from nablaengine.codegen.text import patch as _patch


def engine(src):
    """Enable FEAT_CAPACITY_DIAG on the engine text."""
    return _patch.feature(src, "CAPACITY_DIAG")


def host(src):
    """Enable FEAT_CAPACITY_DIAG on the host kernels text."""
    return _patch.feature(src, "CAPACITY_DIAG")


def ffi(src):
    """Enable FEAT_CAPACITY_DIAG on the XLA FFI unit (info (B, 6))."""
    return _patch.feature(src, "CAPACITY_DIAG")


def torch_unit(src):
    """Enable FEAT_CAPACITY_DIAG on the PyTorch diagnostic unit (info (B, 6))."""
    return _patch.feature(src, "CAPACITY_DIAG")
