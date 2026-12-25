"""Compatibility re-export of nablaengine.sensors.rays.jax_rays."""
from nablaengine.sensors.rays import jax_rays as _impl

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
del _impl
