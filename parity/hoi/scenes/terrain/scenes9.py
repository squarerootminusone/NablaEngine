"""Stage 9 scenes: the GRAB clips of stage 5 on uneven table terrain. The plate tilted by 5 or 10 degrees about y (its
+x side lower), or a 15 mm board covering the table's +x half, so that objects start on it, beside it or across its
edge; with and without two more GRAB objects (stage 8's placement). Every object starts on the surface under it; the
hand follows the clip in the world frame, so on the raised side it meets the surface earlier than in the clip."""
from ..datasets.scenes5 import LABEL, TABLE_HALF, grab_scene
from ..clutter.scenes8 import SETS

PLANK = (0.02, TABLE_HALF[0], -TABLE_HALF[1], TABLE_HALF[1], 0.015)


def stage9():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: grab_scene(name, *a, stage=9, max_contacts=128, **kw)

    for o in ("phone", "mug", "apple", "cup"):
        add(f"s9_tilt5_{o}", o, table_tilt=5.0,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]} on GRAB's table tilted by 5 degrees")
    for o in ("phone", "mug"):
        add(f"s9_tilt10_{o}", o, table_tilt=10.0,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]} on the table tilted by 10 degrees")
    for o in ("phone", "mug", "cup"):
        add(f"s9_plank_{o}", o, plank=PLANK,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; a 15 mm board covers half the table")
    add("s9_plank_clutter2_phone", "phone", plank=PLANK, clutter=SETS["phone"],
        what="the phone with two more objects on the half-boarded table, some across the board's edge")
    add("s9_tilt5_clutter2_mug", "mug", table_tilt=5.0, clutter=SETS["mug"],
        what="the mug with two more objects on the table tilted by 5 degrees")
    return S
