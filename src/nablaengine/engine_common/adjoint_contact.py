"""Shared contact-adjoint CUDA device code (DEVICE and TERRAIN_DEVICE) used by both g1_engine and forest_engine."""
from nablaengine import cuda_src as _cu

DEVICE = _cu.section("adjoint_contact.cuh", "dev")



TERRAIN_DEVICE = _cu.section("adjoint_contact.cuh", "terrain")
