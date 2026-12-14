"""Step 21 probes: the articulated free objects of step 21 (a free root body with hinged children) worked by a step 2
pusher alone, to tell an engine problem with that body structure from the rest of the G1 scenes.

  rod_screen_panel2  a vertical rod presses the hinged second panel of the folding screen;
  rod_screen_root    the rod presses the screen's root panel;
  tip_cart           a ball tip pushes the cart along on its four hinged wheels;
  tip_toolbox        the tip pushes the toolbox high on its side; it tips back and the hinged lid swings;
  tip_cart_slabs     the tip pushes the cart over a strip of eight thin slabs tilted 4 to 12 degrees, so its wheels
                     (cylinders) roll on boxes: in the G1 rubble scene of step 21, cylinder-box contacts went with
                     almost every step where the engine's step left MuJoCo C's;
  tip_cart_slabs_single  the same with multiccd off in both simulators (one contact per convex pair, GJK / EPA
                     alone): tells the multicontact's part in that from GJK / EPA's.
"""
import numpy as np

from .scenes import CONTROL_DT
from .scenes2 import PUSHERS, _rng, geom
from .scenes18 import _finish, _pairs, _path, build

PANEL = (0.004, 0.12, 0.18)


def _screen():
    p2 = dict(name="panel2", pos=(0, 0, 0), joint=("hinge", (0, 0, 1), (-170, 170), 0.005, 0.0),
              geoms={"panel2": geom("box", PANEL, pos=(0, 0.12, 0), mass=0.6)})
    return dict(name="screen", joint="free", geoms={"screen": geom("box", PANEL, pos=(0, -0.12, 0), mass=0.6)}, children=[p2])


def _cart():
    ws = [dict(name=f"cart_w{i}", pos=(x, y, -0.025), joint=("hinge", (0, 1, 0), None, 0.0005, 0.0),
               geoms={f"cart_w{i}": geom("cylinder", (0.03, 0.008), euler=(90, 0, 0), mass=0.08)})
          for i, (x, y) in enumerate(((0.09, 0.093), (0.09, -0.093), (-0.09, 0.093), (-0.09, -0.093)))]
    return dict(name="cart", joint="free", geoms={"cart": geom("box", (0.12, 0.08, 0.02), mass=1.2)}, children=ws)


def _toolbox():
    lid = dict(name="lid", pos=(0, 0.07, 0.065), joint=("hinge", (-1, 0, 0), (0, 110), 0.002, 0.0),
               geoms={"lid": geom("box", (0.125, 0.075, 0.005), pos=(0, -0.075, 0), mass=0.25)})
    return dict(name="toolbox", joint="free", geoms={"toolbox": geom("box", (0.12, 0.07, 0.06), mass=1.5)}, children=[lid])


def _probe(name, what, kind, B=64, seconds=3.0, timestep=0.005):
    rng = _rng(name.replace("_single", ""))   # (the single-contact variant: the same worlds)
    T = int(round(seconds / CONTROL_DT))
    speed = np.exp(rng.uniform(np.log(0.1), np.log(0.5), B))
    if kind.startswith("rod_screen"):
        pu = "rod"
        body = _screen()
        pairs = _pairs("rod", ["screen", "panel2"]) + _pairs("floor", ["screen", "panel2"], mu=0.5)
        nq, nv, root_z = 11, 10, 0.182
    elif kind.startswith("tip_cart"):
        pu = "tip"
        body = _cart()
        wheels = [f"cart_w{i}" for i in range(4)]
        pairs = _pairs("tip", ["cart"]) + _pairs("floor", ["cart"] + wheels, mu=0.8)
        nq, nv, root_z = 14, 13, 0.057
        if kind.startswith("tip_cart_slabs"):
            r2 = np.random.default_rng(2121)
            statics = {f"slab{i}": geom("box", (0.03, 0.12, 0.006), pos=(0.0 + 0.07 * i, 0, 0.0),
                                        euler=(0.0, float(r2.uniform(4, 12) * r2.choice([-1, 1])), float(r2.uniform(-20, 20))))
                       for i in range(8)}
            pairs += [p for i in range(8) for p in _pairs(f"slab{i}", ["cart"] + wheels, mu=0.8)]
    else:
        pu = "tip"
        body = _toolbox()
        pairs = _pairs("tip", ["toolbox", "lid"]) + _pairs("floor", ["toolbox", "lid"], mu=0.8)
        nq, nv, root_z = 11, 10, 0.062
    xml, viz = build(name, statics if kind.startswith("tip_cart_slabs") else {}, [body], (pu, PUSHERS[pu]["geom"]), pairs, timestep=timestep)
    if kind.endswith("_single"):   # (multiccd off: MuJoCo's <flag multiccd="disable"/>)
        import xml.etree.ElementTree as ET
        r0 = ET.fromstring(xml)
        opt = r0.find("option")
        if opt is None:
            opt = ET.SubElement(r0, "option")
        fl = opt.find("flag")
        (fl if fl is not None else ET.SubElement(opt, "flag")).set("multiccd", "disable")
        xml = ET.tostring(r0, encoding="unicode")
    q, v = np.zeros((B, nq)), np.zeros((B, nv))
    q[:, 2] = root_z
    q[:, 3] = 1.0
    q[:, 0:2] = rng.uniform(-0.01, 0.01, (B, 2))
    one = np.ones(B)
    if kind == "rod_screen_panel2":
        q[:, 7] = np.radians(rng.uniform(80, 100, B))          # panel2 along -x, its face towards -y
        x = rng.uniform(-0.20, -0.08, B)
        start = np.stack([x, -0.08 * one, 0.2 * one], -1)
        end = np.stack([x, rng.uniform(0.01, 0.06, B), 0.2 * one], -1)
    elif kind == "rod_screen_root":
        q[:, 7] = np.radians(rng.uniform(80, 100, B))
        y = rng.uniform(-0.20, -0.06, B)
        start = np.stack([0.08 * one, y, 0.2 * one], -1)
        end = np.stack([-rng.uniform(0.01, 0.06, B), y, 0.2 * one], -1)
    elif kind.startswith("tip_cart_slabs"):
        y = rng.uniform(-0.03, 0.03, B)
        q[:, 0] = -0.22 + rng.uniform(-0.01, 0.01, B)
        start = np.stack([-0.42 * one, y, 0.07 * one], -1)
        end = np.stack([rng.uniform(0.0, 0.25, B), y, 0.07 * one], -1)
    elif kind == "tip_cart":
        y = rng.uniform(-0.05, 0.05, B)
        start = np.stack([-0.20 * one, y, 0.055 * one], -1)
        end = np.stack([rng.uniform(-0.06, 0.10, B), y, 0.055 * one], -1)
    else:
        x = rng.uniform(-0.08, 0.08, B)
        start = np.stack([x, -0.12 * one, rng.uniform(0.09, 0.115, B)], -1)
        end = np.stack([x, rng.uniform(-0.03, 0.04, B), start[:, 2]], -1)
    q[:, nq - 3:] = start
    tgt = _path(B, T, start, end, speed, hold=0.2)
    sc = _finish(name, what, xml, viz, q, v, tgt, timestep, [body["name"]] + [c["name"] for c in body["children"][:1]],
                 dict(kind=kind, speed=speed.tolist()))
    sc.stage = 21
    return sc


SPECS = {
    "rod_screen_panel2": "A vertical rod presses the hinged second panel of a free-standing folding screen",
    "rod_screen_root": "A vertical rod presses the root panel of a free-standing folding screen",
    "tip_cart": "A ball tip pushes a cart along on its four hinged wheels",
    "tip_toolbox": "A ball tip pushes a toolbox high on its side; it tips back and its hinged lid swings",
    "tip_cart_slabs": "A ball tip pushes a cart on hinged wheels over a strip of thin tilted slabs",
    "tip_cart_slabs_single": "The cart over slabs again, with one contact per convex pair (multiccd off in both simulators)",
}


def stage21p():
    return {f"s21_{k}": (lambda k=k, w=w: _probe(f"s21_{k}", w, k)) for k, w in SPECS.items()}
