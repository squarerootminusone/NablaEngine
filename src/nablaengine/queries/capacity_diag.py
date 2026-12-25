"""Per-world capacity diagnostics of the engine's forward (init(capacity_diag=True); off: the text unchanged).

All device, host, and FFI hooks live under `#if FEAT_CAPACITY_DIAG`; this module switches the feature on via
`_patch.feature`.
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
