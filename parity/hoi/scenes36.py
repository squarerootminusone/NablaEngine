"""Step 36: two hands in clutter on a bumpy table (candidate patches 0005 to 0025).

Step 16's two Shadow hands replaying GRAB clips among loose objects (clutter of many convex pieces, a plank), with step 35's heightfield of bumps up to 8 mm on the table top: every table partner meets the bumps.
"""
from .scenes35 import table_hf


def stage36():
    S = {}
    spec = [
        ("s36_twohands_binoculars_bowl_clutter2_hf", "s16_twohands_binoculars_bowl_clutter2",
         "Two Shadow hands at one table covered with bumps up to 8 mm, each replaying a GRAB clip (binoculars and a "
         "bowl), with an apple and a cup standing on the bumps between them"),
        ("s36_twohands_hammer_stapler_plank_clutter2_hf", "s16_twohands_hammer_stapler_plank_clutter2",
         "Two Shadow hands at one table covered with bumps up to 8 mm, each replaying a GRAB clip (a hammer and a "
         "stapler), with a plank and two loose objects on the bumps between them"),
        # (step 16's tilted table left out: the heightfield lies level, so on a table tilted by 5 degrees it cuts in)
        ("s36_twohands_teapot_toruslarge_plank_hf", "s16_twohands_teapot_toruslarge_plank",
         "Two Shadow hands at one table covered with bumps up to 8 mm, each replaying a GRAB clip (a teapot and a large "
         "torus), with a plank on the bumps between them"),
    ]
    for n, base, w in spec:
        S[n] = (lambda n=n, base=base, w=w: table_hf(n, base, seed=36, what=w, stage=36, max_contacts=255))
    return S
