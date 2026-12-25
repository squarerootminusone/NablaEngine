"""Stage 41 scenes: stacked and nested objects, with step 39's stiff contact (hoi.contactvar F7). Step 8's GRAB clips
(the Shadow hand with a phone or a mug on GRAB's table) with more GRAB objects that start inside or on top of each
other (scenes5._place_clutter's nest): an apple or the small cube dropped into the bowl, and three small cubes
stacked. The settling before the clip drops them in place; the hand's clip then brushes or knocks the bowl or the
stack. Every object is CoACD convex pieces (the bowl 16), so an object in the bowl touches several of its pieces."""
import dataclasses

from ... import contactvar
from ..datasets.scenes5 import LABEL, grab_scene
from .scenes12 import _shared

VAR = "F7"

SPECS = [   # name, clip object, clutter, nest (k inside or on j), contact buffer, words (the last pair's k: the close-up)
    ("s41_grab_phone_apple_in_bowl", "phone", ("bowl", "apple"), ((1, 0),), 192, "an apple in a bowl"),
    ("s41_grab_mug_cube_in_bowl", "mug", ("bowl", "cubesmall"), ((1, 0),), 192, "a small cube in a bowl"),
    ("s41_grab_phone_stack3", "phone", ("cubesmall", "cubesmall", "cubesmall"), ((1, 0), (2, 1)), 96,
     "three small cubes stacked"),
]


def _stiff(sc, view=None):
    v = VAR
    return dataclasses.replace(
        sc, what=f"{sc.what.rstrip('.')}. Stiff contact ({v}: timestep / {contactvar.mult(v)}, time constant = the scene's timestep).",
        xml=contactvar.apply(sc.xml, v), viz_xml=contactvar.apply(sc.viz_xml, v, need_pairs=False),
        substeps=sc.substeps * contactvar.mult(v), meta=dict(sc.meta, contact=v, grad_eps=1e-7, **({"nest_view": view} if view else {})))


def stage41():
    S = {}
    for name, obj, cl, nest, mc, words in SPECS:
        S[name] = (lambda name=name, obj=obj, cl=cl, nest=nest, mc=mc, words=words: _shared(lambda: _stiff(grab_scene(
            name, obj, stage=41, clutter=cl, nest=nest, max_contacts=mc,
            what=f"Shadow hand replays GRAB clips with {LABEL[obj]} next to {words} on the table"),
            [f"objc{nest[-1][0]}", words]), cvq=256, shared=64))
    return S
