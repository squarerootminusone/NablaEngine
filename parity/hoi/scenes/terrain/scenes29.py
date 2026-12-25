"""Step 29: boxes on heightfields (candidate patch 0013: the native heightfield takes boxes, each prism under a box by
MuJoCo C's GJK and EPA). Shapes dropped onto step 27's 1.2 x 1.2 m of bumps, each world its own random start, 2 s of 100
control steps of 10 substeps:

  boxes      6 boxes (half sizes 1.5 to 3.5 cm, each side its own);
  mixed      4 boxes, 4 spheres, 4 capsules;
  pile       8 boxes and 4 spheres from 0.4 x 0.4 m (10 boxes reached 237 contacts in a world, near the 255): they land on one another as well (box against box by the engine's
             native CCD);
  rough      6 boxes on step 27's steeper bumps (1 to 8 cm);

(The G1's clip objects are convex meshes, not boxes, and the G1 has no box geoms: mesh against a native heightfield
is not in 0013.)
"""
from .scenes27 import drop_shapes


def drop(name, n_box, n_sph, n_cap, spread=0.3, lo=0.01, hi=0.04, sig=(0.1, 0.3), B=16, T=100, seed=29, what=""):
    return drop_shapes(name, (("box", n_box), ("sphere", n_sph), ("capsule", n_cap)), spread=spread, lo=lo, hi=hi,
                       sig=sig, B=B, T=T, seed=seed, what=what, stage=29)


def stage29():
    S = {}
    spec = (
        ("s29_hf_drop_boxes", 6, 0, 0, {}, "6 boxes dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s29_hf_drop_mixed", 4, 4, 4, {}, "4 boxes, 4 spheres and 4 capsules dropped onto bumps 1 to 4 cm high"),
        ("s29_hf_box_pile", 8, 4, 0, dict(spread=0.2), "8 boxes and 4 spheres dropped from a 40 cm square onto the "
                                                        "bumps: they land on one another as well"),
        ("s29_hf_rough_boxes", 6, 0, 0, dict(hi=0.08, sig=(0.05, 0.15)),
         "6 boxes dropped onto steeper, narrower bumps 1 to 8 cm high"),
    )
    for n, nb, ns, nc, kw, what in spec:
        S[n] = (lambda n=n, nb=nb, ns=ns, nc=nc, kw=kw, what=what: drop(n, nb, ns, nc, what=what, **kw))
    return S
