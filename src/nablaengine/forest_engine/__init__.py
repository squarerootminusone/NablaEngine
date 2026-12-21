"""Multi-body CUDA physics engine (core modules at root; capacity/, params/, queries/, features/ subpackages)."""
import importlib

_SUBPACKAGE = {
    "actuator_gains": "params",
    "anchor": "features",
    "bam_hooks": "features",
    "body_params": "params",
    "capacity_diag": "queries",
    "chol_blk": "capacity",
    "con512": "capacity",
    "contact_forces": "queries",
    "contact_vjp": "queries",
    "dent": "features",
    "dist_device": "queries",
    "dyn_device": "queries",
    "ellipsoid": "features",
    "elliptic": "features",
    "equality": "features",
    "floss": "features",
    "foot_offset": "params",
    "fp64": "features",
    "free_gyro": "features",
    "hscale": "params",
    "margin": "features",
    "margin_convex": "features",
    "motor_hooks": "features",
    "muscle": "features",
    "nb128": "capacity",
    "nb64": "capacity",
    "noslip": "features",
    "nv128": "capacity",
    "object_size": "params",
    "root_spread": "features",
    "rows4095": "capacity",
    "solref": "features",
    "sparse_pattern": "capacity",
    "spatial": "features",
    "surrogate": "features",
    "tendon": "features",
    "terrain": "features",
    "world_forces": "params",
    "world_params": "params",
}


def __getattr__(name):
    sub = _SUBPACKAGE.get(name)
    if sub is not None:
        return importlib.import_module(f"nablaengine.forest_engine.{sub}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
