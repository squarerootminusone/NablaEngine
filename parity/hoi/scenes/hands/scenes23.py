"""Step 23: the two Shadow hands of step 16 at a small free-standing cabinet with three drawers, among loose blocks.

  cabinet  12 x 10 x 12 cm, open towards one side, two shelves; a free body. Its three drawers are child bodies on
           slide joints (no limits): a drawer is stopped shut by its front panel against the cabinet's front edges
           and pulled out by its back plate against a crossbar under the opening's top (after 6.9 cm), both through contacts; stops 6 to 12 mm thick so a
           hand's push does not drive one plate through the other. MuJoCo
           skips contacts between a body and its parent, so these come as explicit pairs (every drawer shape against
           every cabinet shape). Each drawer has a small knob. They start 0 to 3 cm open.
  blocks   two 2 cm cubes and a 1.2 x 4 cm capsule, loose.

Placed as step 22's objects, per world, 3 mm clear of the hands and the clips' objects. Lengths in metres.
"""
from ..clutter.scenes12 import _shared
from .scenes15 import NOINL, two_hand_scene
from ..datasets.scenes5 import LABEL

C = 'contype="3" conaffinity="3" condim="3" friction="0.8 0.01 0.0001"'
WOOD = 'rgba="0.62 0.45 0.3 1"'
PART = 'rgba="0.88 0.48 0.16 1"'
LOOSE = 'rgba="0.2 0.5 0.85 1"'

SLOTS = (-0.039, 0.0, 0.039)     # drawer slot centres in the cabinet's frame; each slot 3.4 cm high


def _cabinet(k=1.0, c=C):
    """The cabinet scaled by k (lengths k, masses k cubed); c: the collision attributes."""
    f = lambda *x: " ".join(f"{k * v:.6g}" for v in x)
    mm = lambda v: f"{v * k ** 3:.6g}"
    g = [("cab_bottom", (0.06, 0.05, 0.002), (0, 0, -0.058)), ("cab_top", (0.06, 0.05, 0.002), (0, 0, 0.058)),
         ("cab_left", (0.002, 0.05, 0.06), (-0.058, 0, 0)), ("cab_right", (0.002, 0.05, 0.06), (0.058, 0, 0)),
         ("cab_back", (0.056, 0.002, 0.056), (0, 0.048, 0)),
         ("cab_shelf0", (0.056, 0.046, 0.002), (0, 0.0, -0.02)), ("cab_shelf1", (0.056, 0.046, 0.002), (0, 0.0, 0.02))]
    g += [(f"cab_bar{n}", (0.056, 0.006, 0.004), (0, -0.044, zc + 0.013)) for n, zc in enumerate(SLOTS)]
    body = ['<body name="cabinet"><freejoint name="cabinet"/>']
    for n, s, p in g:
        body.append(f'<geom name="{n}" type="box" size="{f(*s)}" pos="{f(*p)}" mass="{mm(0.05)}" {c} {WOOD}/>')
    names, pairs = [n for n, _, _ in g], []
    for n_, zc in enumerate(SLOTS):
        d = f"drawer{n_}"
        parts = [(f"{d}_bottom", (0.052, 0.044, 0.0015), (0, -0.003, -0.0145)),
                 (f"{d}_l", (0.0015, 0.044, 0.010), (-0.0505, -0.003, -0.003)),
                 (f"{d}_r", (0.0015, 0.044, 0.010), (0.0505, -0.003, -0.003)),
                 (f"{d}_back", (0.052, 0.005, 0.0135), (0, 0.036, 0.0005)),
                 (f"{d}_front", (0.059, 0.003, 0.019), (0, -0.054, 0))]
        body.append(f'<body name="{d}" pos="{f(0, 0, zc)}"><joint name="{d}" type="slide" axis="0 -1 0" damping="{0.05 * k ** 3:.6g}"/>')
        for n, s, p in parts:
            body.append(f'<geom name="{n}" type="box" size="{f(*s)}" pos="{f(*p)}" mass="{mm(0.01)}" {c} {PART}/>')
        body.append(f'<geom name="{d}_knob" type="capsule" size="{f(0.003)}" fromto="{f(-0.015, -0.062, 0, 0.015, -0.062, 0)}" '
                    f'mass="{mm(0.003)}" {c} {PART}/>')
        body.append('</body>')
        pairs += [(a, n) for a in names for n, *_ in parts]
    body.append('</body>')
    return dict(xml="".join(body), root="cabinet", radius=0.09 * k, z=0.06 * k, spread_y=0.3,
                bodies=("cabinet",) + tuple(f"drawer{n}" for n in range(3)), pairs=pairs,
                init={f"drawer{n}": (0.0, 0.03 * k) for n in range(3)})


CABINET = _cabinet()
BLOCKS = tuple(dict(xml=f'<body name="{n}"><freejoint name="{n}"/>{g}</body>', root=n, radius=r, z=z, bodies=(n,))
               for n, g, r, z in (
                   ("block0", f'<geom name="block0" type="box" size="0.01 0.01 0.01" mass="0.02" {C} {LOOSE}/>', 0.015, 0.01),
                   ("block1", f'<geom name="block1" type="box" size="0.01 0.01 0.01" mass="0.02" {C} {LOOSE}/>', 0.015, 0.01),
                   ("peg", f'<geom name="peg" type="capsule" size="0.006" fromto="-0.014 0 0 0.014 0 0" mass="0.01" {C} {LOOSE}/>', 0.021, 0.006)))
ART = (CABINET,) + BLOCKS


def stage23():
    from ..terrain.scenes9 import PLANK
    S = {}
    spec = (
        ("s23_twohands_phone_mug_cabinet", "phone", "mug", {}, "on the table"),
        ("s23_twohands_teapot_toruslarge_plank_cabinet", "teapot", "toruslarge", dict(plank=PLANK), "on the half-boarded table"),
        ("s23_twohands_hammer_stapler_tilt5_cabinet", "hammer", "stapler", dict(table_tilt=5.0), "on the table tilted by 5 degrees"),
        ("s23_twohands_wineglass_cubesmall_cabinet", "wineglass", "cubesmall", {}, "on the table"),
    )
    for n, a, b, kw, where in spec:
        S[n] = (lambda n=n, a=a, b=b, kw=kw, where=where: _shared(lambda: two_hand_scene(
            n, a, b, stage=23, max_contacts=255, artic=ART, **kw,
            what=f"Two Shadow hands from opposite sides, each replaying a GRAB clip, {LABEL[a]} and {LABEL[b]}, {where}, "
                 "with a free-standing cabinet of three drawers (slide joints stopped by contacts) and three loose blocks "
                 "between them (16 windows)"), ncand=4096, cvq=256, shared=32, f32_flags=NOINL))
    return S
