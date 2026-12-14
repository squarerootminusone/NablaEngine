"""Stage 7 scenes: the Shadow and Inspire hands of stage 3 with several objects and uneven ground.

- poke_two: the index finger pushes a cube into a ball;
- poke_bump: the index finger pushes a cube into a capsule crossing its path, tilted 27 degrees so that one end stands
  4.6 cm out of the floor (the hand files set <compiler angle="radian">, so its euler="90 0 0" is 90 radians: it was meant
  to lie flat, half buried; kept as built, since steps 7 and later were validated with it);
- poke_step: the cube stands on a 4 cm block and is pushed off its edge;
- wrap_neighbors: the hand grasps a tall box between two standing cubes, lifts, carries (into them) and puts it down;
- wrap_platform: the tall box stands on a 3 cm block; carried sideways and put down, often over the block's edge.

The extra objects and the fixed geoms are added to the composed model before NablaEngine's converter, so their
contact pairs (with the hand, the object, the floor and each other) come from the converter as in stage 3.
"""
import xml.etree.ElementTree as ET

import numpy as np

from .scenes3 import OBJECTS, hand_scene


def _edit(objects=(), statics=()):
    """objects: [(body name, OBJECTS key)], statics: [geom attribute text] added to the worldbody."""
    def edit(xml):
        root = ET.fromstring(xml)
        wb = root.find("worldbody")
        for i, g in enumerate(statics):
            wb.append(ET.fromstring(f'<geom name="fix{i}" {g} rgba="0.55 0.57 0.62 1" friction="0.8 0.005 0.0001"/>'))
        for b, o in objects:
            gattr, _, m0 = OBJECTS[o]
            wb.append(ET.fromstring(f'<body name="{b}"><freejoint name="{b}"/><geom name="{b}" {gattr} mass="{m0}" '
                                    f'friction="1.0 0.01 0.0001" rgba="0.2 0.5 0.85 1"/></body>'))
        return ET.tostring(root, encoding="unicode")
    return edit


def _place(specs):
    """specs: [(body, OBJECTS key, (x, y), jitter, z0)]: standing, at a random yaw."""
    def place(q, m, rng, jadr):
        B = len(q)
        for b, o, (x, y), jit, z0 in specs:
            a = jadr(b)
            q[:, a] = x + rng.uniform(-jit, jit, B)
            q[:, a + 1] = y + rng.uniform(-jit, jit, B)
            q[:, a + 2] = OBJECTS[o][1] + 0.001 + z0
            yaw = rng.uniform(0, 2 * np.pi, B)
            q[:, a + 3:a + 7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    return place


BUMP = 'type="capsule" size="0.01 0.08" pos="0.058 0 0" euler="90 0 0"'      # 90 radians, not degrees (see the docstring): tilted 27 degrees, one end 4.6 cm up
STEP = 'type="box" size="0.12 0.10 0.02" pos="-0.06 0 0.02"'               # top at 4 cm, edge at x = 0.06
PLATFORM = 'type="box" size="0.07 0.07 0.015" pos="0 0 0.015"'              # top at 3 cm


def stage7():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: hand_scene(name, *a, stage=7, **kw)

    for h, hn in (("shadow", "Shadow hand"), ("inspire", "Inspire hand")):
        add(f"s7_{h}_poke_two", h, "cube", kind="poke", edit=_edit([("obj2", "ball")]),
            place=_place([("obj2", "ball", (0.085, 0.0), 0.01, 0.0)]), extra_bodies=("obj2",),
            what=f"{hn}, the index finger pushes a 6 cm cube into a ball")
        add(f"s7_{h}_poke_bump", h, "cube", kind="poke", edit=_edit(statics=[BUMP]),
            what=f"{hn}, the index finger pushes a 6 cm cube into a capsule crossing its path, one end of it 4.6 cm out of the floor")
        add(f"s7_{h}_poke_step", h, "cube", kind="poke", edit=_edit(statics=[STEP]), obj_z=0.04,
            what=f"{hn}, the index finger pushes a 6 cm cube off a 4 cm block")
        add(f"s7_{h}_wrap_neighbors", h, "box", edit=_edit([("obj2", "cube"), ("obj3", "cube")]),
            place=_place([("obj2", "cube", (0.09, 0.02), 0.008, 0.0), ("obj3", "cube", (-0.09, 0.02), 0.008, 0.0)]),
            extra_bodies=("obj2", "obj3"),
            what=f"{hn} grasps a tall box between two standing cubes, carries it (often into them) and puts it down")
        add(f"s7_{h}_wrap_platform", h, "box", edit=_edit(statics=[PLATFORM]), obj_z=0.03,
            what=f"{hn} grasps a tall box standing on a 3 cm block, carries it and puts it down, often over the edge")
    return S
