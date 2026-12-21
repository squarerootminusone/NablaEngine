"""NablaEngine (package nablaengine): fused, differentiable physics kernels (one CUDA block per world) for the Unitree G1 humanoid (the mjlab
model), with an analytic adjoint and a JAX interface."""

__version__ = "1.0.5+m28"


def engine_commit():
    """The commit this checkout was built from (tools/build_ref.sh writes ENGINE_COMMIT at the repo root), or None.
    Log it, with every DK_* variable, next to each result."""
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / "ENGINE_COMMIT"
    if not f.exists():
        return None
    return dict(line.split(" ", 1) for line in f.read_text().split("\n") if " " in line)

from nablaengine import _backend

_backend.install()
