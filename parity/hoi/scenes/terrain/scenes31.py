"""Step 31: cylinders and ellipsoids on heightfields (candidate patch 0016: the native heightfield takes them, each
prism under the shape by MuJoCo C's GJK and EPA with its cylinder and ellipsoid supports). Shapes dropped onto step
27's 1.2 x 1.2 m of bumps as in step 29, each world its own random start, 2 s of 100 control steps of 10 substeps:

  cylinders   6 cylinders (radius 1.5 to 3 cm, half length 1.5 to 4 cm);
  ellipsoids  6 ellipsoids (semi-axes 1.5 to 3.5 cm, each its own);
  all         3 of each: box, sphere, capsule, cylinder and ellipsoid (15 shapes, landing on one another too);
  rough       4 cylinders and 4 ellipsoids on step 27's steeper bumps (1 to 8 cm); 128 contacts a world (MuJoCo's peak
              116): with 255 the build does not launch ("k_substep launch: invalid argument", as step 28's Shadow).
"""
from .scenes27 import drop_shapes


def drop(name, counts, spread=0.3, lo=0.01, hi=0.04, sig=(0.1, 0.3), B=16, T=100, seed=31, what="", mc=255):
    return drop_shapes(name, counts, spread=spread, lo=lo, hi=hi, sig=sig, B=B, T=T, seed=seed, what=what, stage=31,
                       mc=mc)


def stage31():
    S = {}
    spec = (
        ("s31_hf_drop_cylinders", (("cylinder", 6),), {}, "6 cylinders dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s31_hf_drop_ellipsoids", (("ellipsoid", 6),), {}, "6 ellipsoids dropped onto smooth bumps 1 to 4 cm high"),
        ("s31_hf_drop_all", tuple((k, 3) for k in ("box", "sphere", "capsule", "cylinder", "ellipsoid")), dict(spread=0.25),
         "3 each of boxes, spheres, capsules, cylinders and ellipsoids dropped onto the bumps: they land on one another too"),
        ("s31_hf_rough", (("cylinder", 4), ("ellipsoid", 4)), dict(hi=0.08, sig=(0.05, 0.15), mc=128),
         "4 cylinders and 4 ellipsoids dropped onto steeper, narrower bumps 1 to 8 cm high"),
    )
    for n, counts, kw, what in spec:
        S[n] = (lambda n=n, counts=counts, kw=kw, what=what: drop(n, counts, what=what, **kw))
    return S
