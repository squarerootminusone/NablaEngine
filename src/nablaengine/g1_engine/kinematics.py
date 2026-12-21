"""Compatibility alias for nablaengine.engine_common.kinematics."""
import sys
from nablaengine.engine_common import kinematics as _mod
sys.modules[__name__] = _mod
