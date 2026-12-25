"""Step 33: crowded heightfields, every shape type on the bumps at once (candidate patches 0005 to 0019).

  hands  step 28's Shadow and Inspire clips (the index finger pokes a ball, or the hand grasps, carries and puts down
         a capsule) on bumps up to 1.5 cm among five objects standing on them: a rock (convex mesh), a can
         (cylinder), an egg (ellipsoid), a ball (sphere) and a capsule (the Shadow's poke without the capsule). Every hand and object geom meets the bumps.
  G1     step 30's free G1 falling onto 4 x 4 m of bumps with its 16-piece box among a crate (box), a log (cylinder), a
         boulder (ellipsoid), a ball (sphere) and a pipe (capsule) where the box passes.
"""
import mujoco

from ..clutter.scenes21 import C, LOOSE
from .scenes27 import g1_hf
from .scenes28 import hands_hf
from .scenes32 import BOULDER, LOG, _free

G = mujoco.mjtGeom
ALL = (G.mjGEOM_BOX, G.mjGEOM_CYLINDER, G.mjGEOM_ELLIPSOID)   # (with the spheres, capsules and meshes hands_hf adds)
CRATE = _free("crate", 'type="box" size="0.09 0.07 0.06" mass="2"', 0.13, 0.06)
BALL = _free("ball", 'type="sphere" size="0.07" mass="0.6"', 0.07, 0.07)
PIPE = _free("pipe", 'type="capsule" size="0.04 0.12" euler="0 90 0" mass="1"', 0.16, 0.04)

CROWD = [("obj2", "cube", (0.14, 0.09)), ("obj3", "rock", (0.14, -0.09)), ("obj4", "can", (0.24, 0.12)),
         ("obj5", "egg", (0.25, -0.04)), ("obj6", "ball", (0.06, 0.15)), ("obj7", "pill", (0.3, 0.05))]
# (the hands' scenes without the cube: a box on the bumps takes a contact per penetrating prism; with it the Shadow's
# grasp peaked at 139 contacts in MuJoCo and the engine's poke overflowed 128, over which the Shadow's build does not
# launch, and the Inspire's poke did not launch at 128)
CROWD5 = [x for x in CROWD if x[1] != "cube"]
# (and the Shadow's poke without the capsule: its fingers on the side bumps took MuJoCo to 129 contacts and the
# engine over 128 in 5 of 16 worlds)
CROWD4 = [x for x in CROWD5 if x[1] != "pill"]


def stage33():
    S = {}
    side = dict(shadow=dict(post=[(-0.05, 0.065, 0.055, 0.025), (-0.06, 0.03, 0.07, 0.022)]),
                inspire=dict(post=[(-0.05, 0.065, 0.055, 0.025), (-0.065, 0.045, 0.06, 0.022)]))
    for hd, lab in (("shadow", "Shadow"), ("inspire", "Inspire")):
        n = f"s33_{hd}_poke_ball_crowd_hf"
        S[n] = (lambda n=n, hd=hd, lab=lab: hands_hf(
            n, hd, "ball", "poke", CROWD4 if hd == "shadow" else CROWD5, field=side[hd], meshes=True, types=ALL,
            stage=33,
            what=f"{lab} hand, the index finger pushes a ball over bumps up to 1.5 cm through "
                 + ("four objects standing on them (rock mesh, can, egg, ball)" if hd == "shadow" else
                    "five objects standing on them (rock mesh, can, egg, ball, capsule)")
                 + "; every hand and object geom meets the bumps"))
        n = f"s33_{hd}_wrap_pill_crowd_hf"
        S[n] = (lambda n=n, hd=hd, lab=lab: hands_hf(
            n, hd, "pill", "wrap", CROWD5, meshes=True, types=ALL, stage=33,
            what=f"{lab} hand grasps a capsule, carries it and puts it down on bumps up to 1.5 cm among five objects "
                 "(rock mesh, can, egg, ball, capsule); every hand and object geom meets the bumps"))
    for o, lab in (("smallbox", "the small box"), ("largebox", "the large box")):
        n = f"s33_g1_{o}_hf_crowd"
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(
            n, o, meshes=True, types=ALL, artic=(CRATE, LOG, BOULDER, BALL, PIPE), stage=33, seed=33,
            what=f"G1 with {lab} and its pelvis free (it falls) onto bumps up to 4 cm among a crate, a log, a boulder, "
                 "a ball and a pipe where the box passes; every shape on the bumps"))
    return S
