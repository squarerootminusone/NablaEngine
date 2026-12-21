"""Step 38: two hands with jointed furniture on a bumpy table (patches 0005 to 0025).

Step 22's and step 23's two Shadow hands replaying GRAB clips at one table, among a toolbox with a hinged lid, a
folding screen and a book with a hinged cover (step 22), or beside a free cabinet of three drawers stopped by
contacts with loose blocks (step 23), with step 35's heightfield of bumps up to 8 mm over the table top: every table
partner (the hands, the clips' objects, the furniture's boxes and the blocks) meets the bumps. The tilted tables are
left out: the heightfield lies level.
"""
from .scenes35 import table_hf

SPEC = [
    ("s38_twohands_binoculars_bowl_clutter2_artic_hf", "s22_twohands_binoculars_bowl_clutter2_artic",
     "binoculars and a bowl among an apple and a cup, with a toolbox, a folding screen and a book"),
    ("s38_twohands_teapot_toruslarge_plank_artic_hf", "s22_twohands_teapot_toruslarge_plank_artic",
     "a teapot and a large torus with a plank, with a toolbox, a folding screen and a book"),
    ("s38_twohands_phone_mug_cabinet_hf", "s23_twohands_phone_mug_cabinet",
     "a phone and a mug beside a free cabinet of three drawers with loose blocks"),
    ("s38_twohands_teapot_toruslarge_plank_cabinet_hf", "s23_twohands_teapot_toruslarge_plank_cabinet",
     "a teapot and a large torus with a plank, beside a free cabinet of three drawers with loose blocks"),
    ("s38_twohands_wineglass_cubesmall_cabinet_hf", "s23_twohands_wineglass_cubesmall_cabinet",
     "a wineglass and a small cube beside a free cabinet of three drawers with loose blocks"),
]


def stage38():
    S = {}
    for n, base, w in SPEC:
        S[n] = (lambda n=n, base=base, w=w: table_hf(
            n, base, seed=38, stage=38, max_contacts=255,
            what=f"Two Shadow hands at one table covered with bumps up to 8 mm, each replaying a GRAB clip: {w}"))
    return S
