"""MuJoCo Warp's box-box primitive as device code over a scalar type (mujoco_warp/_src/collision_primitive_core.py,
box_box and _box_box_clip, the same in MuJoCo Warp 3.17 and 4.0; Copyright 2025 The Newton Developers, Apache License
2.0; itself a port of MuJoCo's mjc_BoxBox): a separating-axis test that prefers face axes on near-ties, then the
incident face clipped against the reference face (up to 8 contacts) or one edge-edge contact. Its order of operations,
so that the contacts agree with MuJoCo Warp's up to float rounding."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

ROLL_DEVICE = _cu.section("box_box.cuh", "roll")

DEVICE = _cu.section("box_box.cuh", "dev")
