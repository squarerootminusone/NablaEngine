"""Step 26: the G1 of step 24 with its pelvis free (step 4's free mode: the robot falls), among step 24's furniture,
on the flat floor and over step 17's rubble: the robot's whole body lands on the cabinet of drawers, the door frame,
the folding screen and the slabs. Over the rubble the furniture is set on the highest slab under it found by 49 rays
(scenes4.ground_height dense), not 9: a 45 cm cabinet otherwise stood with a drawer front 29 mm inside a slab."""
from .scenes12 import _shared
from .scenes17 import RUBBLE
from .scenes24 import ART
from ..datasets.scenes4 import LABEL, g1_scene


def stage26():
    S = {}

    def add(name, *a, **kw):
        make = lambda: g1_scene(name, *a, stage=26, max_contacts=255, artic=ART, mode="free", dense_ground=True, **kw)
        S[name] = (lambda: _shared(make)) if kw.get("terrain") else make

    for o in ("largebox", "smallbox"):
        add(f"s26_g1_{o}_furniture_free", o,
            what=f"G1 with {LABEL[o]} and its pelvis free (it falls) among the cabinet of drawers, the door frame and the folding screen")
        add(f"s26_g1_{o}_furniture_free_rubble", o, terrain=RUBBLE[:120],
            what=f"G1 with {LABEL[o]} and its pelvis free (it falls) among the cabinet of drawers, the door frame and the folding "
                 "screen, over 120 tipped slabs")
    return S
