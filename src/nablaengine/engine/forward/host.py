"""Host-side glue of the forest engine shared by the check binaries (scripts/engine/engine_step_check.py, the adjoint check binary
of nablaengine.checks, ...) and the JAX FFI library (nablaengine.jax_ffi): KERNEL, the forward kernel k_substep (one
launch per control step of nsub substeps, one block of 32 threads per world, optionally writing the tape), the split
forward (k_pre / k_post, two launches per substep, dk_forward_split: the production forward when DK_SPLIT is 1, the
default; bitwise the same results), and loader(), the host code that copies the packed model constants into the
kernels' DKC arrays (scripts/engine/engine_step_check.py re-exports both)."""

from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)
from nablaengine.model.shared import loader  # noqa: F401 (also this module's API)
from nablaengine.engine.assembly import rigid_body as _rb

KERNEL = (
    _cu.render("engine_host.cuh", "pre_order", FOREST=True)
    + _rb.ORDER_WORLD_DEVICE
    + _cu.render("engine_host.cuh", "post_order", FOREST=True)
)
