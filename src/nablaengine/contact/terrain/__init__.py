"""Terrain: the scene shared by every world (scene.py: Terrain, TerrainConfig, object slots) and its contacts."""
from .scene import (OBJ_E0, OBJ_MAT_WORDS, OBJ_VEL_WORDS, OBJ_WORDS, TER_MAT_SAND_WORDS, Terrain, TerrainConfig, box_object,
                    pack_com, robot_terrain_geoms, slot_material, slot_velocity, terrain_material)

__all__ = ("OBJ_E0", "OBJ_MAT_WORDS", "OBJ_VEL_WORDS", "OBJ_WORDS", "TER_MAT_SAND_WORDS", "Terrain", "TerrainConfig",
           "box_object", "pack_com", "robot_terrain_geoms", "slot_material", "slot_velocity", "terrain_material")
