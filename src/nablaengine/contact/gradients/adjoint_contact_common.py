"""Shared contact-adjoint CUDA device code (DEVICE and TERRAIN_DEVICE) used by both g1_engine and forest_engine."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

DEVICE = _cu.render("adjoint_contact.cuh", "dev", FOREST=False)



TERRAIN_DEVICE = _cu.section("adjoint_contact.cuh", "terrain")
