"""What the library counted: diagnostics and capacity overflows, the last forward call's marks, the launch info."""
import ctypes
import functools

import numpy as np

from nablaengine import config
from nablaengine.codegen import ffi_common as _ffi_common
from nablaengine.codegen.compiler import STATS
from nablaengine.codegen.sources import DIAG, LAST, NSLOT, VARIANTS, _tag

from .library import _STATE, init

_OVERFLOW_WARN = [config.env.get("DK_OVERFLOW_WARN", "0") not in ("", "0")]


def launch_info(device=0):
    """{variant tag: {smem, worlds_per_sm}}: k_adjoint's launch on the CUDA device ordinal (adjoint.adj_launch_smem,
    set at the device's first call; zeros before)."""
    init()
    o = np.zeros(2 * len(VARIANTS), np.int64)
    rc = _STATE["lib"].dk_launch_info(int(device), ctypes.c_void_p(o.ctypes.data))
    if rc:
        raise RuntimeError(f"nablaengine.jax_ffi: dk_launch_info failed ({rc})")
    return {_tag(v): dict(smem=int(o[2 * i]), worlds_per_sm=int(o[2 * i + 1])) for i, v in enumerate(VARIANTS)}


def diagnostics(*deps, reset=True):
    """The counters (NDIAG, 2) uint32 (low, high words; decode_diagnostics), read on the GPU after the arrays deps are
    computed (inside jit: pass what must run first, e.g. the gradients); reset=True zeroes them."""
    import jax
    import jax.numpy as jnp
    init()
    call = jax.ffi.ffi_call(_STATE["targets"]["diag"], jax.ShapeDtypeStruct((len(DIAG), 2), jnp.uint32),
                            has_side_effect=True)
    return call(*deps, reset=np.int32(bool(reset)))


def decode_diagnostics(arr):
    """(NDIAG, 2) uint32 -> {name: int}; with set_overflow_warnings(True) it warns (warn_overflow) when worlds
    exceeded the contact or row capacity."""
    a = np.asarray(arr).astype(np.uint64)
    d = {name: int(a[i, 0] | (a[i, 1] << np.uint64(32))) for i, name in enumerate(DIAG)}
    if _OVERFLOW_WARN[0]:
        warn_overflow(d)
    return d


def warn_overflow(d, where="nablaengine", maxcon=None, nefc=None):
    """A RuntimeWarning when the counters d count worlds whose contacts or constraint rows exceeded the per-world
    capacity (maxcon / nefc, default the loaded library's info["maxcon"] / info["nefc"]): the ones beyond were dropped,
    so those worlds miss support and friction forces. The worlds of a call: info[:, 3] & OVERFLOW_CONTACTS /
    OVERFLOW_ROWS of forward(). init(max_contacts=, max_rows=) raises the capacities."""
    return _ffi_common.warn_overflow(d, _STATE["info"] if _STATE else {}, where=where, maxcon=maxcon, nefc=nefc,
                                     doc="docs/api.md")


def capacity_counts(info):
    """(contacts_found, rows_needed), two (B,) int32 arrays, from forward()'s info of a build with
    init(capacity_diag=True) (info (B, 6)): per world the largest over the call's substeps of the contacts the
    collision found (those beyond info["maxcon"] included) and of the constraint rows the assembly needed (dof,
    equality and contact rows, the dropped contacts' rows included), to size max_contacts / max_rows. Where they
    exceed info["maxcon"] / info["nefc"] the extra contacts / rows were dropped (OVERFLOW_CONTACTS / OVERFLOW_ROWS).
    Traceable; ValueError for the (B, 4) info of a build without the option (forest_engine.capacity_diag)."""
    return _ffi_common.capacity_counts(info, "nablaengine.jax_ffi.capacity_counts")


def set_overflow_warnings(enabled):
    """Switch the capacity-overflow warnings on or off (default off, or $DK_OVERFLOW_WARN=1): when on,
    read_diagnostics / decode_diagnostics warn (warn_overflow) if worlds exceeded the per-world contact or
    constraint-row capacity, and the counts nobody read are reported once more at exit. The counters and info's bits
    are kept either way. Returns the previous setting."""
    prev = _OVERFLOW_WARN[0]
    _OVERFLOW_WARN[0] = bool(enabled)
    return prev


def _exit_report():
    try:
        if _OVERFLOW_WARN[0] and _STATE and STATS.get("loads"):
            read_diagnostics(reset=False)
    except Exception:
        pass


@functools.lru_cache(maxsize=2)
def _diag_fn(reset):
    import jax
    return jax.jit(lambda: diagnostics(reset=reset))


def read_diagnostics(reset=True):
    """{name: int} of the counters of the default device since the last reset (host sync; call outside jit, after the work to count)."""
    init()
    return decode_diagnostics(_diag_fn(bool(reset))())


@functools.lru_cache(maxsize=1)
def _last_fn():
    import jax
    import jax.numpy as jnp
    return jax.jit(lambda: jax.ffi.ffi_call(_STATE["targets"]["last"], jax.ShapeDtypeStruct((NSLOT, len(LAST)),
                                                                                             jnp.uint32),
                                            has_side_effect=True)())


def last_forward(nworld=None):
    """{LAST name: int} of the last forward call (dk_step or dk_step_fwd) on the device with batch size nworld (None:
    of any batch size); zeros before the first such call. A read on the GPU's stream after the work already
    dispatched (host sync; call outside jit), without reset."""
    init()
    slots = np.zeros(NSLOT, np.int64)
    _STATE["lib"].dk_last_slots(ctypes.c_void_p(slots.ctypes.data))
    rec = np.asarray(_last_fn()())
    if nworld is None:
        s = 0
    else:
        hit = np.flatnonzero(slots[1:] == int(nworld))
        if not len(hit):
            return {name: 0 for name in LAST}
        s = int(hit[0]) + 1
    return {name: int(rec[s, i]) for i, name in enumerate(LAST)}
