"""Stage 40 scenes: more than 256 geoms. Step 17's rubble and pebbles at the density its docstring ruled out: the
engine packed a contact pair's two geom indices into 8 bits each, so a model held at most 256 collision geoms. With
NablaEngine feat/geoms-4096 a model above 256 takes two words per pair (16-bit geom indices) and 16-bit indices in
the broad phase's group words (its mid-phase is off).
  pebbles  GRAB's table studded on a jittered 2.5 cm grid with spheres of 4 to 7 mm radius (about 380 of them): the
           Shadow hand's clip (phone or mug), and the two-hand clip;
  rubble   400 tipped slabs on the G1's floor: the robot with its pelvis free falls onto them, or carries the small box
           with its pelvis on the servo base."""
from ..datasets.scenes4 import LABEL as G1LABEL, g1_scene
from ..datasets.scenes5 import LABEL, grab_scene
from .scenes12 import _shared
from ..hands.scenes15 import NOINL, two_hand_scene
from .scenes17 import _rubble

PEBBLES40 = (0.025, 0.004, 0.007, 40)
RUBBLE40 = _rubble(seed=40, n=400)


def stage40():
    S = {}
    for o in ("phone", "mug"):
        S[f"s40_grab_{o}_pebbles380"] = (lambda o=o: _shared(lambda: grab_scene(
            f"s40_grab_{o}_pebbles380", o, stage=40, pebbles=PEBBLES40, max_contacts=160,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]} on GRAB's table studded with about 380 pebbles "
                 f"(over 400 collision geoms)"), ncand=4096, cvq=256, shared=64))
    S["s40_twohands_phone_mug_pebbles380"] = lambda: _shared(lambda: two_hand_scene(
        "s40_twohands_phone_mug_pebbles380", "phone", "mug", stage=40, pebbles=PEBBLES40, max_contacts=192,
        what="Two Shadow hands from opposite sides, each replaying a GRAB clip, a phone and a mug, on a table with about 380 "
             "pebbles (16 windows)"), ncand=4096, cvq=256, shared=32, f32_flags=NOINL)
    S["s40_g1_smallbox_rubble400"] = lambda: _shared(lambda: g1_scene(
        "s40_g1_smallbox_rubble400", "smallbox", stage=40, max_contacts=160, terrain=RUBBLE40,
        what=f"G1 with Inspire hands replays OMOMO clips with {G1LABEL['smallbox']} on a floor of 400 tipped slabs; pelvis on "
             f"the servo base"), ncand=4096, cvq=256)
    S["s40_g1_smallbox_free_rubble400"] = lambda: _shared(lambda: g1_scene(
        "s40_g1_smallbox_free_rubble400", "smallbox", stage=40, max_contacts=160, terrain=RUBBLE40, mode="free",
        what="G1 with a small box on a floor of 400 tipped slabs; free pelvis, joints replay the clip open loop: the robot "
             "falls onto the rubble"), ncand=4096, cvq=256)
    return S
