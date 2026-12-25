"""Stage 10 scenes: the G1 with Inspire hands of stage 4 (OMOMO clips) on uneven ground. Three terrains over the
4 x 4 m the clips cover (objects and pelvis stay within 1.5 m of the origin):
  slope   a plate tilted by 4 degrees about y through the origin, so the ground rises towards -x (about 10 cm at
          x = -1.5 m) and the floor carries on flat for x > 0;
  boards  14 boards 2 to 4 cm thick, 0.2 to 0.6 m long, at random spots and headings;
  pipes   10 pipes (capsules of 2 to 3 cm radius, 0.3 to 0.5 m long) lying at random on the floor.
With the pelvis on its servo base (puppet) only the object meets the ground, as in stage 4: it starts on the terrain
under it and is dropped onto it, pushed over board edges and rolled on pipes. With the pelvis free the robot falls onto
the terrain: feet, knees, hands and torso against the slope or the boards' edges."""
import numpy as np

from ..datasets.scenes4 import LABEL, g1_scene

TH = np.radians(4.0)
SLOPE = [("box", (2.0, 2.0, 0.05), (-0.05 * np.sin(TH), 0.0, -0.05 * np.cos(TH)),
          (np.cos(TH / 2), 0.0, np.sin(TH / 2), 0.0))]


def _boards(seed=10, n=14):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        hx, hy, hz = rng.uniform(0.1, 0.3), rng.uniform(0.08, 0.18), rng.uniform(0.01, 0.02)
        x, y = rng.uniform(-1.5, 1.5, 2)
        yaw = rng.uniform(0, np.pi)
        out.append(("box", (hx, hy, hz), (x, y, hz), (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))))
    return out


def _pipes(seed=11, n=10):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        r, hl = rng.uniform(0.02, 0.03), rng.uniform(0.15, 0.25)
        x, y = rng.uniform(-1.5, 1.5, 2)
        yaw = rng.uniform(0, np.pi)
        # lying: the capsule's axis (local z) turned into the floor plane, along heading yaw
        qa = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])     # z -> x
        qy = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        w1, v1 = qy[0], qy[1:]
        w2, v2 = qa[0], qa[1:]
        q = np.concatenate([[w1 * w2 - v1 @ v2], w1 * v2 + w2 * v1 + np.cross(v1, v2)])
        out.append(("capsule", (r, hl), (x, y, r), tuple(q)))
    return out


BOARDS, PIPES = _boards(), _pipes()
TERRAIN = {"slope": SLOPE, "boards": BOARDS, "pipes": PIPES}
WORDS = {"slope": "on ground sloping up by 4 degrees", "boards": "among 14 boards lying on the floor",
         "pipes": "among 10 pipes lying on the floor"}


def stage10():
    S = {}

    def add(name, *a, **kw):
        S[name] = lambda: g1_scene(name, *a, stage=10, max_contacts=128, **kw)

    for t in ("slope", "boards"):
        for o in ("smallbox", "largebox", "suitcase"):
            add(f"s10_g1_{o}_{t}", o, terrain=TERRAIN[t],
                what=f"G1 with Inspire hands replays OMOMO clips with {LABEL[o]} {WORDS[t]}; pelvis on the servo base")
    for o in ("smallbox", "largebox"):
        add(f"s10_g1_{o}_pipes", o, terrain=PIPES,
            what=f"G1 with Inspire hands replays OMOMO clips with {LABEL[o]} {WORDS['pipes']}; pelvis on the servo base")
    for t in ("slope", "boards"):
        add(f"s10_g1_smallbox_free_{t}", "smallbox", mode="free", terrain=TERRAIN[t],
            what=f"G1 with a small box {WORDS[t]}; free pelvis, joints replay the clip open loop: the robot falls onto "
                 "the terrain")
    return S
