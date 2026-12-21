"""Compatibility alias for nablaengine.engine_common.motor_hooks."""
import sys
from nablaengine.engine_common import motor_hooks as _mod
sys.modules[__name__] = _mod
