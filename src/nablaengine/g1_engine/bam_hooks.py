"""Compatibility alias for nablaengine.engine_common.bam_hooks."""
import sys
from nablaengine.engine_common import bam_hooks as _mod
sys.modules[__name__] = _mod
