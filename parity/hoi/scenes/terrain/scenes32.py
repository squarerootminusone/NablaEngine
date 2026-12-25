"""Step 32: hands and the G1 among cylinders and ellipsoids on heightfields (candidate patches 0016 to 0018).

  hands  step 28's Shadow and Inspire clips on 0.6 x 0.6 m of bumps up to 1.5 cm: the index finger pokes an egg (an
         ellipsoid) towards a can and an egg standing on the bumps, or the hand grasps a can, carries it and puts it
         down between an egg and a thin can. Every sphere, capsule, cylinder, ellipsoid and convex mesh meets the bumps:
         the hands' fingertips and palms (meshes), the Shadow's 7 cylinders, the objects.
  G1     step 30's free G1 falling onto 4 x 4 m of bumps with its clip's object (16 convex mesh pieces), and loose
         round objects where the clip's object passes: a lying log and a standing barrel (cylinders), a boulder and a
         stone (ellipsoids); and the same with four ellipsoids, none of which can rest exactly flat on the floor.
"""
import mujoco

from ..clutter.scenes21 import C, LOOSE
from .scenes27 import g1_hf
from .scenes28 import hands_hf

ROUND = (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_ELLIPSOID)


def _free(name, geom, radius, z):
    return dict(xml=f'<body name="{name}"><freejoint name="{name}"/><geom name="{name}" {geom} {C} {LOOSE}/></body>',
                root=name, radius=radius, z=z, bodies=(name,))


LOG = _free("log", 'type="cylinder" size="0.05 0.16" euler="90 0 0" mass="2"', 0.17, 0.05)
BARREL = _free("barrel", 'type="cylinder" size="0.07 0.1" mass="3"', 0.08, 0.1)
BOULDER = _free("boulder", 'type="ellipsoid" size="0.12 0.08 0.06" mass="3"', 0.13, 0.06)
STONE = _free("stone", 'type="ellipsoid" size="0.06 0.05 0.04" mass="0.8"', 0.07, 0.04)
ROCK = _free("rock", 'type="ellipsoid" size="0.09 0.06 0.05" mass="1.5"', 0.1, 0.05)
EGG = _free("egg", 'type="ellipsoid" size="0.05 0.05 0.075" mass="0.8"', 0.06, 0.075)


def stage32():
    S = {}
    side = dict(shadow=dict(post=[(-0.05, 0.065, 0.055, 0.025), (-0.06, 0.03, 0.07, 0.022)]),
                inspire=dict(post=[(-0.05, 0.065, 0.055, 0.025), (-0.065, 0.045, 0.06, 0.022)]))
    poke_ex = [("obj2", "can", (0.15, 0.04)), ("obj3", "egg", (0.21, -0.05))]
    wrap_ex = [("obj2", "egg", (0.12, 0.08)), ("obj3", "thincan", (0.12, -0.08))]
    for hd, lab in (("shadow", "Shadow"), ("inspire", "Inspire")):
        n = f"s32_{hd}_poke_egg_hf"
        S[n] = (lambda n=n, hd=hd, lab=lab: hands_hf(
            n, hd, "egg", "poke", poke_ex, field=side[hd], meshes=True, types=ROUND, stage=32,
            what=f"{lab} hand, the index finger pushes an egg (an ellipsoid) over bumps up to 1.5 cm towards a can and "
                 "an egg on them; fingertips, palm and every round shape meet the bumps"))
        n = f"s32_{hd}_wrap_can_hf"
        S[n] = (lambda n=n, hd=hd, lab=lab: hands_hf(
            n, hd, "can", "wrap", wrap_ex, meshes=True, types=ROUND, stage=32,
            what=f"{lab} hand grasps a can (a cylinder), carries it and puts it down on bumps up to 1.5 cm between an "
                 "egg and a thin can; fingertips, palm and every round shape meet the bumps"))
    for o, lab in (("smallbox", "the small box"), ("largebox", "the large box")):
        n = f"s32_g1_{o}_hf_round"
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(
            n, o, meshes=True, types=ROUND, artic=(LOG, BARREL, BOULDER, STONE), stage=32, seed=32,
            what=f"G1 with {lab} and its pelvis free (it falls) onto bumps up to 4 cm among a log and a barrel "
                 "(cylinders), a boulder and a stone (ellipsoids) where the box passes; all on the bumps"))
        n = f"s32_g1_{o}_hf_ell"   # (the same with ellipsoids only: no shape can rest exactly flat on the floor, where
        # MuJoCo's own step has a kink for a cylinder, see step 1's pucks)
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(
            n, o, meshes=True, types=ROUND, artic=(ROCK, EGG, BOULDER, STONE), stage=32, seed=32,
            what=f"G1 with {lab} and its pelvis free (it falls) onto bumps up to 4 cm among four ellipsoids (a boulder, "
                 "a rock, a stone and a standing egg) where the box passes; all on the bumps"))
    return S
