"""Step 37: the G1 with Inspire hands replaying its OMOMO clips over bumps among loose objects.

Step 4's G1, its pelvis on the servo base that follows the clip's root pose and every joint on its position servo,
picks up, carries and puts down its box over 4 x 4 m of bumps up to 4 cm, among step 33's crate (box), log (cylinder),
boulder (ellipsoid), ball and pipe (capsule) where the box passes. The box's 16 convex pieces and the loose objects meet
the bumps, the hands meet the box; the robot itself has no floor pairs (step 4's puppet). The bumps are flat under each
world's box at its start, where the clip has it on the floor.
"""
from .scenes27 import g1_hf
from .scenes32 import BOULDER, LOG
from .scenes33 import ALL, BALL, CRATE, PIPE


def stage37():
    S = {}
    for o, lab in (("smallbox", "the small box"), ("largebox", "the large box"), ("suitcase", "the suitcase")):
        n = f"s37_g1_{o}_hf_puppet_crowd"
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(
            n, o, meshes=True, types=ALL, artic=(CRATE, LOG, BOULDER, BALL, PIPE), stage=37, seed=37, mode="puppet",
            what=f"G1 with Inspire hands replays OMOMO clips with {lab} over bumps up to 4 cm among a crate, a log, a "
                 "boulder, a ball and a pipe where the object passes; pelvis on the servo base; the object's pieces and "
                 "the loose objects meet the bumps"))
    return S
