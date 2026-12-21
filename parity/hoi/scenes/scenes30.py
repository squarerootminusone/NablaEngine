"""Step 30: convex meshes on heightfields (candidate patch 0014: the native heightfield takes meshes, each prism under
a mesh by MuJoCo C's GJK and EPA with the forest engine's mesh support, MuJoCo C's hill climb).

  G1         step 27's free G1 falling onto 4 x 4 m of bumps with its clip's object (16 convex mesh pieces), the object
             and the hands' meshes now meeting the bumps too, no flat patch under the object;
  hands      step 28's pokes with the hands' mesh fingertips and palms meeting the bumps (two bumps beside the path, the
             second where the mesh fingertips pass lowest).
"""
from .scenes27 import g1_hf
from .scenes28 import hands_hf


def stage30():
    S = {}
    for o, lab in (("smallbox", "the small box"), ("largebox", "the large box")):
        n = f"s30_g1_{o}_hf_mesh"
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(n, o, meshes=True, stage=30, seed=30,
                                                what=f"G1 with {lab} (16 convex mesh pieces) and its pelvis free (it falls) "
                                                     "onto bumps up to 4 cm; the box and the hands' meshes on the bumps too"))
    two = [("obj2", "ball", (0.13, 0.03)), ("obj3", "pill", (0.2, -0.05))]
    # (a second bump where the mesh fingertips pass lowest, measured over the clip: 1.3 to 4.6 cm above the bumps
    # around x = -0.06, y = 0.03 to 0.05; with step 28's bumps alone no mesh touched them)
    side = dict(shadow=dict(post=[(-0.05, 0.065, 0.055, 0.025), (-0.06, 0.03, 0.07, 0.022)]),
                inspire=dict(post=[(-0.05, 0.065, 0.055, 0.025), (-0.065, 0.045, 0.06, 0.022)]))
    for hd, lab in (("shadow", "Shadow"), ("inspire", "Inspire")):
        n = f"s30_{hd}_poke_ball_hf_mesh"
        S[n] = (lambda n=n, hd=hd, lab=lab: hands_hf(
            n, hd, "ball", "poke", two, field=side[hd], meshes=True, stage=30,
            what=f"{lab} hand, the index finger pushes a ball over bumps up to 1.5 cm towards a ball and a capsule on "
                 "them; its mesh fingertips and palm meet the bumps too, the fingers two bumps beside the path"))
    return S
