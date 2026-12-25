"""Stage 11 scenes: the G1 with Inspire hands of stage 4 among two OMOMO objects. The clip's object as in stage 4,
and a second OMOMO object standing on the floor 5 to 40 cm beyond it, clear of the window's pelvis path, at a random
heading per world: the hands, the arms and the carried object can hit it, and it meets the floor and the clip's
object. One scene adds stage 10's boards, one has the pelvis free (the robot falls among both objects)."""
from ..datasets.scenes4 import LABEL, g1_scene
from ..terrain.scenes10 import BOARDS

PAIRS = (("largebox", "smallbox"), ("smallbox", "largebox"), ("suitcase", "smallbox"), ("smallbox", "suitcase"),
         ("largebox", "suitcase"))


def stage11():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: g1_scene(name, *a, stage=11, max_contacts=96, **kw)

    for o, x in PAIRS:
        add(f"s11_g1_{o}_with_{x}", o, extra=(x,),
            what=f"G1 with Inspire hands replays OMOMO clips with {LABEL[o]}; {LABEL[x]} stands on the floor beside it")
    add("s11_g1_largebox_with_smallbox_boards", "largebox", extra=("smallbox",), terrain=BOARDS,
        what="G1 replays OMOMO clips with a large box, a small box beside it, among 14 boards on the floor")
    add("s11_g1_smallbox_free_with_largebox", "smallbox", mode="free", extra=("largebox",),
        what="G1 with a small box and a large box beside it; free pelvis: the robot falls among both objects")
    return S
