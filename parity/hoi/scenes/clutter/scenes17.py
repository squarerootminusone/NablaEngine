"""Stage 17 scenes: rubble. Ground and table tops made of many small fixed pieces, so that a foot, a hand or an object
rests on several pieces at once, each at its own height and slope:
  rubble   for the G1 (OMOMO clips): 185 slabs 4 to 8 cm wide (half sizes), 0.5 to 1.5 cm thick (half), at random spots
           within 1.5 m of the origin (where the clips are), each turned about z and tipped by up to 10 degrees about a random horizontal
           axis, so their tops are small slopes at different heights;
  pebbles  for the Shadow hand (GRAB clips): spheres of 6 to 10 mm radius half sunk into GRAB's table on a jittered
           4 cm grid (about 130 of them); the object starts on the highest pebble tops and settles onto several.
The G1 with the pelvis on its servo base meets the rubble with the object only; with the pelvis free it falls onto it.
185 slabs, not more: the engine packs a contact pair's two geom indices into 8 bits each (forest_engine.step.pair_word,
also the midphase's pair words), so a model has at most 256 geoms, and the G1 scene has 64 of its own."""
import numpy as np

from ..datasets.scenes4 import LABEL as G1LABEL, g1_scene
from ..datasets.scenes5 import LABEL, grab_scene
from .scenes12 import _shared
from ..hands.scenes15 import NOINL, two_hand_scene

PEBBLES = (0.04, 0.006, 0.010, 17)


def _rubble(seed=17, n=185, reach=1.5):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        hx, hy, hz = rng.uniform(0.04, 0.08), rng.uniform(0.04, 0.08), rng.uniform(0.005, 0.015)
        x, y = rng.uniform(-reach, reach, 2)
        yaw, tip, ax = rng.uniform(0, np.pi), np.radians(rng.uniform(0, 10)), rng.uniform(0, 2 * np.pi)
        qy = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        qt = np.array([np.cos(tip / 2), np.sin(tip / 2) * np.cos(ax), np.sin(tip / 2) * np.sin(ax), 0.0])
        w1, v1, w2, v2 = qt[0], qt[1:], qy[0], qy[1:]
        q = np.concatenate([[w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)])   # tip after the turn
        out.append(("box", (hx, hy, hz), (x, y, 0.5 * hz), tuple(q)))   # half sunk into the floor
    return out


RUBBLE = _rubble()


def stage17():
    S = {}

    def g1(name, *a, slabs=len(RUBBLE), **kw):
        S[name] = lambda: _shared(lambda: g1_scene(name, *a, stage=17, max_contacts=160, terrain=RUBBLE[:slabs], **kw),
                                  ncand=4096, cvq=256)

    # the large box is 16 hull geoms (the small one 6): its scene takes the first 170 slabs of the same layout, 244 geoms
    for o, n in (("smallbox", 185), ("largebox", 170)):
        g1(f"s17_g1_{o}_rubble", o, slabs=n, what=f"G1 with Inspire hands replays OMOMO clips with {G1LABEL[o]} on a floor of "
                                                  f"{n} tipped slabs; pelvis on the servo base (the object lands on the rubble)")
    g1("s17_g1_smallbox_free_rubble", "smallbox", mode="free",
       what="G1 with a small box on a floor of 185 tipped slabs; free pelvis, joints replay the clip open loop: the robot falls "
            "onto the rubble")
    for o in ("phone", "mug"):
        S[f"s17_grab_{o}_pebbles"] = (lambda o=o: _shared(lambda: grab_scene(
            f"s17_grab_{o}_pebbles", o, stage=17, pebbles=PEBBLES, max_contacts=160,
            what=f"Shadow hand replays GRAB clips with {LABEL[o]} on GRAB's table studded with about 130 pebbles"), shared=64))
    S["s17_twohands_phone_mug_pebbles"] = lambda: _shared(lambda: two_hand_scene(
        "s17_twohands_phone_mug_pebbles", "phone", "mug", stage=17, pebbles=PEBBLES, max_contacts=192,
        what="Two Shadow hands from opposite sides, each replaying a GRAB clip, a phone and a mug, on a table with pebbles under "
             "the phone's half (16 windows)"), ncand=4096, cvq=256, shared=32, f32_flags=NOINL)
    return S
