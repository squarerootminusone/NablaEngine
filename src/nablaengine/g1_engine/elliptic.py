"""Compatibility alias for nablaengine.engine_common.elliptic."""
import sys
from nablaengine.engine_common import elliptic as _mod
sys.modules[__name__] = _mod
