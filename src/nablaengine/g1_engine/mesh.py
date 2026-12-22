"""Compatibility alias for nablaengine.engine_common.mesh."""
import sys
from nablaengine.engine_common import mesh as _mod
sys.modules[__name__] = _mod
