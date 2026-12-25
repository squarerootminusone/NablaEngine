"""Step 24: the G1 of step 4 among person-scale articulated furniture, on the flat floor and on step 17's rubble.

  cabinet    step 23's cabinet scaled by 2.5: 30 x 25 x 30 cm, three drawers on slide joints stopped only by contacts
             (explicit pairs: MuJoCo skips a body against its parent), stops 2.5 to 3 cm thick; 9 kg in all.
  doorframe  a free-standing frame (a 60 x 24 cm base, two posts, a lintel; 5.5 kg) with a 48 x 66 cm door on a
             hinge along one post, swinging 100 degrees either way (radians in the robot's file); no contacts between
             door and frame (parent and child), the hinge's limits only.
  screen     step 21's folding screen.

Each object is placed per world where the clip's object passes in the second half of the window, as in step 21.
"""
from .scenes12 import _shared
from .scenes17 import RUBBLE
from .scenes21 import SCREEN
from ..hands.scenes23 import _cabinet
from ..datasets.scenes4 import LABEL, g1_scene

C = 'contype="3" conaffinity="3" condim="3" friction="0.8 0.01 0.0001"'
FRAME = 'rgba="0.62 0.45 0.3 1"'
PART = 'rgba="0.88 0.48 0.16 1"'

CABINET = _cabinet(2.5, C)
DOOR = dict(xml=f'''<body name="doorframe"><freejoint name="doorframe"/>
  <geom name="frame_base" type="box" size="0.3 0.12 0.01" mass="3" {C} {FRAME}/>
  <geom name="frame_postl" type="box" size="0.015 0.015 0.35" pos="-0.27 0 0.36" mass="1" {C} {FRAME}/>
  <geom name="frame_postr" type="box" size="0.015 0.015 0.35" pos="0.27 0 0.36" mass="1" {C} {FRAME}/>
  <geom name="frame_lintel" type="box" size="0.285 0.015 0.015" pos="0 0 0.725" mass="0.5" {C} {FRAME}/>
  <body name="door" pos="-0.24 0 0.37"><joint name="door" type="hinge" axis="0 0 1" limited="true" range="-1.7453 1.7453" damping="0.05"/>
    <geom name="door" type="box" size="0.24 0.01 0.33" pos="0.24 0 0" mass="2" {C} {PART}/></body></body>''',
            root="doorframe", radius=0.33, z=0.01, bodies=("doorframe", "door"), init={"door": (-0.5, 0.5)})
ART = (CABINET, DOOR, SCREEN)


def stage24():
    S = {}

    def add(name, *a, **kw):
        make = lambda: g1_scene(name, *a, stage=24, max_contacts=255, artic=ART, **kw)
        S[name] = (lambda: _shared(make)) if kw.get("terrain") else make

    for o in ("largebox", "smallbox", "suitcase"):
        add(f"s24_g1_{o}_furniture", o,
            what=f"G1 with Inspire hands replays OMOMO clips with {LABEL[o]} among a 30 cm cabinet of three drawers stopped "
                 "by contacts, a free-standing door frame with a hinged door, and a folding screen")
    for o in ("largebox", "suitcase"):
        add(f"s24_g1_{o}_furniture_rubble", o, terrain=RUBBLE[:120],
            what=f"G1 replays OMOMO clips with {LABEL[o]} among the cabinet of drawers, the door frame and the folding "
                 "screen, over 120 tipped slabs")
    return S
