"""Stage 8 scenes: the GRAB clips of stage 5 (the set's Shadow hand on its servo base, the clip's object on GRAB's
table) with two or four more GRAB objects standing on the table around the clip's object, at random spots and
headings per world. The hand brushes or knocks them, and they touch the object and each other: object-object contacts
between convex pieces of different meshes, next to the grasp."""
from ..datasets.scenes5 import LABEL, grab_scene

# The contact buffers NablaEngine's double build launches with (probed on a GH200): 128 with two extra objects (under
# 2,048 contact pairs); 96 with three and 64 with four, whose 2,300 and 3,484 pairs switch the engine's broad phase to
# grouped candidate lists, which take more of the per-world shared memory
BUDGET = {2: 128, 3: 96, 4: 64}
SETS = {
    "phone": ("apple", "cup"),
    "mug": ("banana", "stapler"),
    "apple": ("mug", "waterbottle"),
    "cup": ("phone", "cubesmall"),
    "hammer": ("cup", "apple"),
}
SETS3 = {
    "phone": ("apple", "cup", "banana"),
    "mug": ("banana", "stapler", "apple"),
}
SETS4 = {   # objects of few convex pieces (cube 1, flashlight 2, knife 2, banana 5): a hand closing on several pieces of
    # one neighbour makes a contact per piece pair, and with the apple (12) or the stapler (16) a scooped neighbour
    # took 150 contacts, past the 64 of the four-object buffer
    "phone": ("banana", "cubesmall", "flashlight", "knife"),
    "mug": ("banana", "cubesmall", "flashlight", "knife"),
}


def stage8():
    S = {}

    def add(name, *a, **kw):   # the contact buffer the double build fits (BUDGET)
        S[name] = lambda: grab_scene(name, *a, stage=8, max_contacts=BUDGET[len(kw["clutter"])], **kw)

    for o, cl in SETS.items():
        add(f"s8_clutter2_{o}", o, clutter=cl,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]}; {LABEL[cl[0]]} and {LABEL[cl[1]]} stand around it on the table")
    for o, cl in SETS3.items():
        add(f"s8_clutter3_{o}", o, clutter=cl,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]} among three more GRAB objects on the table")
    for o, cl in SETS4.items():
        add(f"s8_clutter4_{o}", o, clutter=cl,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]} among four small GRAB objects (banana, cube, flashlight, knife) on the table")
    add("s8_clutter2ns_phone", "phone", clutter=SETS["phone"], self_collide=False,
        what="the phone with two more objects, the hand's parts not colliding with each other")
    return S
