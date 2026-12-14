"""Step 19: the hands of step 3 meet jointed objects. The index finger of the Shadow or the Inspire hand pushes a 6 cm
cube along +x (step 3's poke) into:

  door     a small door on a vertical hinge (limited to +-100 degrees) standing across the path: finger, cube and door
           in one chain of contacts;
  drawer   the front panel of a drawer that stands open by 1 to 2.5 cm towards the hand; the cube pushes it in on its
           slide joint until the cabinet's back wall stops it;
  chain    two links on hinges, one below the other, hanging from a bar across the path; the cube and the finger run
           into them.

The jointed bodies follow the engine's rules (one joint each, at the body's origin with ref 0, limits only on hinges)
and are added to the composed model before NablaEngine's converter, which makes their contact pairs from the contact
bits as for the hand and the cube.
"""
import xml.etree.ElementTree as ET

import numpy as np

from .scenes3 import hand_scene

STATIC = 'rgba="0.55 0.57 0.62 1" friction="0.8 0.005 0.0001"'
PART = 'rgba="0.88 0.48 0.16 1" friction="0.8 0.005 0.0001"'

# the door: hinge at (0.07, -0.085), closed in the plane x = 0.07 over y in [-0.085, 0.085], 10 cm tall
DOOR = f'''<body name="door" pos="0.07 -0.085 0"><joint name="door" type="hinge" axis="0 0 1" limited="true" range="-1.7453 1.7453" damping="0.01"/>
  <geom name="door" type="box" size="0.004 0.085 0.05" pos="0 0.085 0.053" mass="0.25" {PART}/></body>'''
DOOR_STATIC = [f'<geom name="post" type="cylinder" size="0.008 0.055" pos="0.07 -0.097 0.055" {STATIC}/>']

# the cabinet opens towards -x; at slide 0 the drawer is fully in, its back 0.7 cm from the cabinet's back wall;
# the slide axis is -x, so the slide value is how far the drawer stands open
CABINET = [f'<geom name="cab_floor" type="box" size="0.12 0.10 0.005" pos="0.18 0 0.005" {STATIC}/>',
           f'<geom name="cab_back" type="box" size="0.005 0.10 0.05" pos="0.305 0 0.05" {STATIC}/>',
           f'<geom name="cab_left" type="box" size="0.12 0.005 0.05" pos="0.18 -0.105 0.05" {STATIC}/>',
           f'<geom name="cab_right" type="box" size="0.12 0.005 0.05" pos="0.18 0.105 0.05" {STATIC}/>']
DRAWER = f'''<body name="drawer" pos="0.18 0 0"><joint name="drawer" type="slide" axis="-1 0 0" damping="0.5"/>
  <geom name="dr_floor" type="box" size="0.105 0.09 0.004" pos="0 0 0.014" mass="0.2" {PART}/>
  <geom name="dr_front" type="box" size="0.006 0.095 0.035" pos="-0.111 0 0.045" mass="0.1" {PART}/>
  <geom name="dr_back" type="box" size="0.004 0.09 0.025" pos="0.109 0 0.039" mass="0.05" {PART}/>
  <geom name="dr_left" type="box" size="0.105 0.004 0.025" pos="0 -0.086 0.039" mass="0.05" {PART}/>
  <geom name="dr_right" type="box" size="0.105 0.004 0.025" pos="0 0.086 0.039" mass="0.05" {PART}/></body>'''

# the chain: a bar 17 cm up across the path at x = 0.09; two 6 cm links on hinges about y, the lower end 4 cm up.
# The top link's capsule starts 1 mm below the bar: the first build had it 7 mm into the bar, a contact on the hinge line
# for the whole clip
# (by its end points: the hand files set <compiler angle="radian">, so an euler="90 0 0" here was 90 radians and the
# first build's bar was tilted 117 degrees about x, its axis passing 15 mm from the top link's tip)
CHAIN_STATIC = [f'<geom name="bar" type="capsule" size="0.008" fromto="0.09 -0.07 0.17 0.09 0.07 0.17" {STATIC}/>']
CHAIN = f'''<body name="link1" pos="0.09 0 0.17"><joint name="link1" type="hinge" axis="0 1 0" damping="0.001"/>
  <geom name="link1" type="capsule" size="0.008 0.025" pos="0 0 -0.042" mass="0.05" {PART}/>
  <body name="link2" pos="0 0 -0.065"><joint name="link2" type="hinge" axis="0 1 0" damping="0.001"/>
    <geom name="link2" type="capsule" size="0.008 0.025" pos="0 0 -0.035" mass="0.05" {PART}/></body></body>'''


def _edit(bodies, statics):
    def edit(xml):
        root = ET.fromstring(xml)
        wb = root.find("worldbody")
        for g in statics:
            wb.append(ET.fromstring(g))
        wb.append(ET.fromstring(bodies))
        return ET.tostring(root, encoding="unicode")
    return edit


def _place(kind):
    def place(q, m, rng, jadr):
        B = len(q)
        if kind == "door":
            q[:, jadr("door")] = np.radians(rng.uniform(-8, 8, B))
        elif kind == "drawer":
            q[:, jadr("drawer")] = rng.uniform(0.01, 0.025, B)
        else:
            q[:, jadr("link1")] = np.radians(rng.uniform(-4, 4, B))
            q[:, jadr("link2")] = np.radians(rng.uniform(-4, 4, B))
    return place


SPECS = {
    "door": (DOOR, DOOR_STATIC, ("door",), "pushes a 6 cm cube into a small door on a vertical hinge and swings it open"),
    "drawer": (DRAWER, CABINET, ("drawer",), "pushes a 6 cm cube into the front of an open drawer and shuts it against the cabinet's back"),
    "chain": (CHAIN, CHAIN_STATIC, ("link2",), "pushes a 6 cm cube into a chain of two hinged links hanging from a bar"),
}


def stage19():
    S = {}
    for h, hn in (("shadow", "Shadow hand"), ("inspire", "Inspire hand")):
        for k, (bodies, statics, extra, what) in SPECS.items():
            S[f"s19_{h}_poke_{k}"] = (lambda h=h, k=k, bodies=bodies, statics=statics, extra=extra, what=f"{hn}, the index finger {what}":
                                      hand_scene(f"s19_{h}_poke_{k}", h, "cube", kind="poke", edit=_edit(bodies, statics),
                                                 place=_place(k), extra_bodies=extra, stage=19, what=what))
    return S
