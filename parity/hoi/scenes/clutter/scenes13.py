"""Stage 13 scenes: step 12's crowded worlds on uneven ground, every capacity of step 12 in use at once. GRAB: the
four-object phone on the table tilted by 5 degrees, the four-object mug on the half-boarded table, the phone among five
more objects on the table tilted by 10 degrees. G1: among a large box, a small box and a suitcase on stage 10's boards
and slope (servo base), and falling free onto the boards and onto the pipes among them."""
from ..datasets.scenes5 import LABEL, grab_scene
from ..datasets.scenes4 import g1_scene
from ..terrain.scenes9 import PLANK
from ..terrain.scenes10 import TERRAIN, WORDS
from .scenes12 import FIVE, HEAVY4, _shared

NOINL = ("-DDK_INL_MATVEC=__noinline__",)   # float32 with 64 dofs and k_post's state below 64 contacts (step 12)


def stage13():
    S = {}

    def grab(name, *a, shared=64, f32_flags=(), **kw):
        S[name] = lambda: _shared(lambda: grab_scene(name, *a, stage=13, **kw), shared=shared, f32_flags=f32_flags)

    def g1(name, *a, **kw):   # the queue and candidate capacities step 12's falling G1 needed, for every G1 scene
        S[name] = lambda: _shared(lambda: g1_scene(name, *a, stage=13, max_contacts=128, **kw), ncand=4096, cvq=256)

    grab("s13_tilt5_clutter4_phone", "phone", clutter=HEAVY4["phone"], table_tilt=5.0, max_contacts=160,
         what=f"Shadow hand replays GRAB clips with {LABEL['phone']} among four GRAB objects on the table tilted by 5 degrees")
    grab("s13_plank_clutter4_mug", "mug", clutter=HEAVY4["mug"], plank=PLANK, max_contacts=160,
         what=f"Shadow hand replays GRAB clips with {LABEL['mug']} among four GRAB objects; a 15 mm board covers half the table")
    grab("s13_tilt10_clutter5_phone", "phone", clutter=FIVE, table_tilt=10.0, max_contacts=128, shared=32,
         f32_flags=NOINL,
         what=f"Shadow hand replays GRAB clips with {LABEL['phone']} among five more GRAB objects on the table tilted by 10 degrees")
    three = ("smallbox", "suitcase")
    for t in ("boards", "slope"):
        g1(f"s13_g1_largebox_with_smallbox_suitcase_{t}", "largebox", extra=three, terrain=TERRAIN[t],
           what=f"G1 replays OMOMO clips with a large box, a small box and a suitcase {WORDS[t]}; pelvis on the servo base")
    for t in ("boards", "pipes"):
        g1(f"s13_g1_smallbox_free_with_largebox_suitcase_{t}", "smallbox", mode="free", extra=("largebox", "suitcase"),
           terrain=TERRAIN[t],
           what=f"G1 with a small box among a large box and a suitcase {WORDS[t]}; free pelvis: the robot falls among them")
    return S
