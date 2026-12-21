"""Compatibility alias for nablaengine.engine_common.cylccd."""
import sys
from nablaengine.engine_common import cylccd as _mod
sys.modules[__name__] = _mod
