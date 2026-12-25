"""Step 21: the G1 with Inspire hands of step 4 among articulated free objects. The robot replays OMOMO clips with
an object as in step 4; three free-standing objects with hinged parts stand where the clip's object passes in the
second half of the window (a different place in every world), so the object, the hands and the legs can run into
them:

  cart     a 24 x 16 cm chassis rolling on four wheels on hinges (rolling contact on the floor);
  toolbox  a 24 x 14 x 12 cm box with its lid on a hinge along the back edge (0 to 110 degrees, shut at the start:
           the lid rests on its joint limit, not on the box, as parent and child bodies do not collide);
  screen   two 24 x 36 cm panels joined by a vertical hinge, standing folded to 70 to 110 degrees.

One scene adds 120 of step 17's rubble slabs; one has the pelvis free (the robot falls among the objects). Geoms are
placed by positions, sizes and fromto only: the robot file sets <compiler angle="radian">.
"""
from ..datasets.scenes4 import LABEL, g1_scene
from .scenes12 import _shared
from .scenes17 import RUBBLE

C = 'contype="3" conaffinity="3" condim="3" friction="0.8 0.01 0.0001"'
PART = 'rgba="0.88 0.48 0.16 1"'
LOOSE = 'rgba="0.2 0.5 0.85 1"'


def _wheels():
    out = []
    for i, (x, y) in enumerate(((0.09, 0.093), (0.09, -0.093), (-0.09, 0.093), (-0.09, -0.093))):
        out.append(f'''<body name="cart_w{i}" pos="{x} {y} -0.025"><joint name="cart_w{i}" type="hinge" axis="0 1 0" damping="0.0005"/>
      <geom name="cart_w{i}" type="cylinder" size="0.03" fromto="0 -0.008 0 0 0.008 0" mass="0.08" {C} {PART}/></body>''')
    return "".join(out)


CART = dict(xml=f'''<body name="cart"><freejoint name="cart"/>
  <geom name="cart" type="box" size="0.12 0.08 0.02" mass="1.2" {C} {LOOSE}/>{_wheels()}</body>''',
            root="cart", radius=0.16, z=0.055, bodies=("cart", "cart_w0"))
TOOLBOX = dict(xml=f'''<body name="toolbox"><freejoint name="toolbox"/>
  <geom name="toolbox" type="box" size="0.12 0.07 0.06" mass="1.5" {C} {LOOSE}/>
  <body name="lid" pos="0 0.07 0.065"><joint name="lid" type="hinge" axis="-1 0 0" limited="true" range="0 1.9199" damping="0.002"/>
    <geom name="lid" type="box" size="0.125 0.075 0.005" pos="0 -0.075 0" mass="0.25" {C} {PART}/></body></body>''',
               root="toolbox", radius=0.15, z=0.06, bodies=("toolbox", "lid"))
SCREEN = dict(xml=f'''<body name="screen"><freejoint name="screen"/>
  <geom name="screen" type="box" size="0.004 0.12 0.18" pos="0 -0.12 0" mass="0.6" {C} {LOOSE}/>
  <body name="panel2" pos="0 0 0"><joint name="panel2" type="hinge" axis="0 0 1" limited="true" range="-2.9671 2.9671" damping="0.005"/>
    <geom name="panel2" type="box" size="0.004 0.12 0.18" pos="0 0.12 0" mass="0.6" {C} {PART}/></body></body>''',
              root="screen", radius=0.17, z=0.182, bodies=("screen", "panel2"), init={"panel2": (1.22, 1.92)})
ART = (CART, TOOLBOX, SCREEN)


def stage21():
    S = {}

    def add(name, *a, **kw):
        make = lambda: g1_scene(name, *a, stage=21, max_contacts=160, artic=ART, **kw)
        S[name] = (lambda: _shared(make)) if kw.get("terrain") else make

    for o in ("largebox", "smallbox", "suitcase"):
        add(f"s21_g1_{o}_artic", o,
            what=f"G1 with Inspire hands replays OMOMO clips with {LABEL[o]} among a cart on hinged wheels, a toolbox with a hinged lid and a folding screen")
    add("s21_g1_largebox_artic_rubble", "largebox", terrain=RUBBLE[:120],
        what="G1 replays OMOMO clips with a large box among a cart, a toolbox and a folding screen, over 120 tipped slabs")
    add("s21_g1_smallbox_free_artic", "smallbox", mode="free",
        what="G1 with a small box among a cart, a toolbox and a folding screen; free pelvis: the robot falls among them")
    from ..primitives.scenes21p import stage21p   # (the same objects worked by a step 2 pusher alone)
    S.update(stage21p())
    return S
