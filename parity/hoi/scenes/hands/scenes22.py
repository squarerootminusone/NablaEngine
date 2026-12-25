"""Step 22: the two Shadow hands of steps 15 and 16 with articulated free objects on the table between them. Each
hand replays a GRAB clip from its side of the table, as in step 16; on the centre line stand small free bodies with
hinged parts (placed after any GRAB clutter, a random heading per world):

  toolbox  10 x 7 x 6 cm with its lid on a hinge along the back edge (0 to 110 degrees, shut: on its limit);
  screen   two 10 x 12 cm panels joined by a vertical hinge, standing folded to 70 to 110 degrees;
  book     a 9 x 6 x 2.4 cm block with a cover on a hinge along its spine (0 to 170 degrees, shut: on its limit).

No wheels: a cylinder lying on a box (the table) is step 21's open finding, kept out of this step. Hinge ranges are in
radians, as the hand files read them.
"""
from ..clutter.scenes12 import _shared
from .scenes15 import NOINL, two_hand_scene
from ..datasets.scenes5 import LABEL

C = 'contype="3" conaffinity="3" condim="3" friction="0.8 0.01 0.0001"'
PART = 'rgba="0.88 0.48 0.16 1"'
LOOSE = 'rgba="0.2 0.5 0.85 1"'

TOOLBOX = dict(xml=f'''<body name="toolbox"><freejoint name="toolbox"/>
  <geom name="toolbox" type="box" size="0.05 0.035 0.03" mass="0.2" {C} {LOOSE}/>
  <body name="lid" pos="0 0.035 0.0325"><joint name="lid" type="hinge" axis="-1 0 0" limited="true" range="0 1.9199" damping="0.0005"/>
    <geom name="lid" type="box" size="0.052 0.037 0.0025" pos="0 -0.037 0" mass="0.03" {C} {PART}/></body></body>''',
               root="toolbox", radius=0.065, z=0.03, bodies=("toolbox", "lid"))
SCREEN = dict(xml=f'''<body name="screen"><freejoint name="screen"/>
  <geom name="screen" type="box" size="0.003 0.05 0.06" pos="0 -0.05 0" mass="0.06" {C} {LOOSE}/>
  <body name="panel2" pos="0 0 0"><joint name="panel2" type="hinge" axis="0 0 1" limited="true" range="-2.9671 2.9671" damping="0.0005"/>
    <geom name="panel2" type="box" size="0.003 0.05 0.06" pos="0 0.05 0" mass="0.06" {C} {PART}/></body></body>''',
              root="screen", radius=0.075, z=0.0605, bodies=("screen", "panel2"), init={"panel2": (1.22, 1.92)})
BOOK = dict(xml=f'''<body name="book"><freejoint name="book"/>
  <geom name="book" type="box" size="0.045 0.03 0.01" mass="0.12" {C} {LOOSE}/>
  <body name="cover" pos="-0.045 0 0.011"><joint name="cover" type="hinge" axis="0 -1 0" limited="true" range="0 2.9671" damping="0.0005"/>
    <geom name="cover" type="box" size="0.046 0.031 0.0015" pos="0.046 0 0" mass="0.02" {C} {PART}/></body></body>''',
            root="book", radius=0.06, z=0.01, bodies=("book", "cover"))
ART = (TOOLBOX, SCREEN, BOOK)


def stage22():
    from ..terrain.scenes9 import PLANK
    S = {}
    spec = (
        ("s22_twohands_phone_mug_artic", "phone", "mug", {}, "on the table"),
        ("s22_twohands_teapot_toruslarge_plank_artic", "teapot", "toruslarge", dict(plank=PLANK), "on the half-boarded table"),
        ("s22_twohands_hammer_stapler_tilt5_artic", "hammer", "stapler", dict(table_tilt=5.0), "on the table tilted by 5 degrees"),
        ("s22_twohands_binoculars_bowl_clutter2_artic", "binoculars", "bowl", dict(clutter=("apple", "cup")),
         "with an apple and a cup as well"),
    )
    for n, a, b, kw, where in spec:
        S[n] = (lambda n=n, a=a, b=b, kw=kw, where=where: _shared(lambda: two_hand_scene(
            n, a, b, stage=22, max_contacts=192, artic=ART, **kw,
            what=f"Two Shadow hands from opposite sides, each replaying a GRAB clip, {LABEL[a]} and {LABEL[b]}, {where}, "
                 "with a toolbox (hinged lid), a folding screen and a book (hinged cover) between them (16 windows)"),
            ncand=4096, cvq=256, shared=32, f32_flags=NOINL))
    return S
