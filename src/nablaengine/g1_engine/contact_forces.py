"""Compatibility alias for nablaengine.engine_common.contact_forces."""
import sys
from nablaengine.engine_common import contact_forces as _mod
sys.modules[__name__] = _mod
