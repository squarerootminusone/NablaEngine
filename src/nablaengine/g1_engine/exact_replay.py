"""Compatibility alias for nablaengine.engine_common.exact_replay."""
import sys
from nablaengine.engine_common import exact_replay as _mod
sys.modules[__name__] = _mod
