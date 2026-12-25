"""Compatibility re-export of nablaengine.queries.object_geometry."""
from nablaengine.queries import object_geometry as _impl

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
del _impl
