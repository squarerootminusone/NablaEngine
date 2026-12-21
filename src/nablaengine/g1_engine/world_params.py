"""Compatibility alias for nablaengine.engine_common.world_params."""
import sys
from nablaengine.engine_common import world_params as _mod
sys.modules[__name__] = _mod
