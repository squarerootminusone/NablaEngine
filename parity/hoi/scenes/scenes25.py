"""Step 25: a hand pulls a drawer to its stop and drags the cabinet along. Step 20's drawer_pull, with the cabinet a
free body on the floor instead of part of the world: the drawer is its child on a slide joint, a rail across the
cabinet's top 6 cm in front of the drawer's raised back stops it at 6 cm open, and the hand pulls 8 to 10.5 cm, so the
last 2 to 4.5 cm drag the whole cabinet (1.45 kg, the drawer 0.48 kg) over the floor through the drawer's stop. MuJoCo
skips contacts between a body and its parent, so drawer against cabinet are explicit pairs. A cube rides in the
drawer, under the rail. Both hands of step 20 (Shadow, Inspire).

Geometry in world coordinates with the cabinet at rest (body origin 1 mm above the floor): drawer as step 20's, plus
dr_stop on its back (z 7.4 to 9.8 cm, front face at y 0.267 - opening); rail y 0.197 to 0.207, z 8 to 9.5 cm, clear
of the drawer's sides (top 7.4 cm) and of the cube (top 7.8 cm).
"""
import xml.etree.ElementTree as ET
import zlib

import numpy as np

from .scenes20 import DRAWER, PART, TARGET, _draws, _place
from .scenes3 import hand_scene

WOOD = 'rgba="0.55 0.57 0.62 1" friction="0.8 0.005 0.0001"'
CAB_GEOMS = (("cab_floor", "0.10 0.13 0.005", "0 0.18 0.005", 0.6), ("cab_back", "0.10 0.005 0.05", "0 0.285 0.05", 0.25),
             ("cab_left", "0.005 0.13 0.05", "-0.105 0.18 0.05", 0.25), ("cab_right", "0.005 0.13 0.05", "0.105 0.18 0.05", 0.25),
             ("cab_rail", "0.10 0.005 0.0075", "0 0.202 0.0875", 0.1))
DRAWER_GEOMS = ("dr_floor", "dr_front", "dr_back", "dr_left", "dr_right", "dr_stop", "handle", "stand_lo", "stand_hi")
STOP = 0.06


def _cabinet_xml():
    dr = DRAWER.replace('</body>', f'<geom name="dr_stop" type="box" size="0.09 0.004 0.012" pos="0 0.038 0.086" mass="0.01" {PART}/></body>')
    # the drawer 1 mm up on its slide: step 20's drawer floor rests exactly on the cabinet's floor (both at 1 cm), which
    # against a static cabinet gives the same zero distance every step, but against a free one a distance of zero
    # plus rounding, and the contact flickers in and out (contact counts, gradient check)
    dr = dr.replace('<body name="drawer" pos="0 0.233 0">', '<body name="drawer" pos="0 0.233 0.001">')
    geoms = "".join(f'<geom name="{n}" type="box" size="{s}" pos="{p}" mass="{mass}" {WOOD}/>'
                    for n, s, p, mass in CAB_GEOMS)
    return f'<body name="cabinet" pos="0 0 0.001"><freejoint name="cabinet"/>{geoms}{dr}</body>'


def _edit(xml):
    root = ET.fromstring(xml)
    root.find("worldbody").append(ET.fromstring(_cabinet_xml()))
    ct = root.find("contact")
    if ct is None:
        ct = ET.SubElement(root, "contact")
    for c, *_ in CAB_GEOMS:
        for d in DRAWER_GEOMS:
            ET.SubElement(ct, "pair", geom1=c, geom2=d, condim="3", friction="0.4 0.4 0.005 0.0001 0.0001")
    return ET.tostring(root, encoding="unicode")


def _place25(start):
    """step 20's placement, the cube 2 mm higher: the cabinet stands 1 mm up and its drawer 1 mm up on that"""
    base = _place("drawer", start)

    def place(q, m, rng, jadr):
        base(q, m, rng, jadr)
        q[:, jadr("obj") + 2] += 0.002
    return place


def stage25():
    S = {}
    for h, hn in (("shadow", "Shadow hand"), ("inspire", "Inspire hand")):
        n = f"s25_{h}_drawer_drag"

        def make(n=n, h=h, hn=hn):
            start, _ = _draws(n.replace("drawer_drag", "drawer_pull"))
            dist = np.random.default_rng(zlib.crc32(n.encode()) + 25).uniform(STOP + 0.02, STOP + 0.045, len(start))   # (10.5 cm at most: the slowest pull fits the clip)
            return hand_scene(n, h, "cube", kind="pull", target=dict(TARGET, y=-start), pull=dist, edit=_edit,
                              place=_place25(start), extra_bodies=("drawer", "cabinet"), stage=25,
                              what=f"{hn} closes on a drawer's handle and pulls it 8 to 10.5 cm: the drawer stops at 6 cm "
                                   "against a rail of its free cabinet, and the rest drags the cabinet over the floor; a cube inside")
        S[n] = make
    return S
