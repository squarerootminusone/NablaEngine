"""Compatibility alias for nablaengine.engine_common.replay_guard."""
import sys
from nablaengine.engine_common import replay_guard as _mod
sys.modules[__name__] = _mod
