"""Step 18: jointed objects. Each scene has a body on a hinge or a slide joint that the step 2 pushers work, and a loose
object that rides on it, sits in it or is hit by it:

  door     a door on a vertical hinge (limited to +-100 degrees) that a rod pushes open; it sweeps a cube on the floor
  drawer   a drawer on a slide joint in a cabinet, stopped only by the cabinet's back wall; a pad pushes it shut with a
           cube inside
  seesaw   a plank on a hinge over a fulcrum (+-20 degrees); a tip presses one end down, a cube on the other end is thrown
  chain    two links on hinges, one below the other, hanging from a bar; a tip strikes them and they swing into a ball
  lid      a box with a lid on a hinge at its back edge (0 to 120 degrees) resting on a block that stands proud of the
           walls; a tip lifts the lid by its front lip and lets it fall back onto the block
  lever    a lever on a sprung hinge; a tip presses it down and lets go, the spring flicks the cube on it

The engine's rules for jointed bodies (nablaengine.model.capability T3, H20): one joint per body, at the body's origin
with ref 0; limits only on hinges (the drawer is stopped by contact); static parts are geoms of the world body.
"""
import numpy as np

from .scenes import CONTROL_DT, CORE, GHOST_SCALE, HEAD, SHELL, SOLID, Scene, _yaw_quat, settle
from .scenes2 import PUSHERS, _geom_xml, _rng, _vec, geom, track

STATIC = "0.55 0.57 0.62 1"


def _body(b, cols, scale, prefix):
    """b: dict(name, pos, quat, joint=(type, axis, range or None, damping, stiffness) or "free", geoms, children)."""
    j = b["joint"]
    n = prefix + b["name"]
    if j == "free":
        jx = f'<freejoint name="{n}"/>'
    else:
        typ, axis, rng, damp, stiff = j
        jx = (f'<joint name="{n}" type="{typ}" axis="{_vec(axis)}" damping="{damp}" stiffness="{stiff}"'
              + (f' limited="true" range="{rng[0]} {rng[1]}"' if rng else "") + "/>")
    col = cols[1] if b.get("loose") else cols[0]
    s = f'\n    <body name="{n}" pos="{_vec(b.get("pos", (0, 0, 0)))}" quat="{_vec(b.get("quat", (1, 0, 0, 0)))}">{jx}'
    s += "".join(_geom_xml(gn, g, col, scale, prefix) for gn, g in b["geoms"].items())
    s += "".join(_body(c, cols, scale, prefix) for c in b.get("children", ()))
    return s + "</body>"


def build(name, statics, bodies, pusher, pairs, timestep=0.005, iterations=10, kp=5000.0, kv=100.0):
    """statics: {name: geom} on the world body; bodies: tree roots (_body); pusher: (name, geom) on three servoed
    slides; pairs: [(geom1, geom2, mu, condim, torsional)]. The viz model has MuJoCo's state as translucent shells and
    the engine's as ghost_ copies (solid, 7% smaller)."""
    head = HEAD.format(name=name, timestep=timestep, cone="pyramidal", iterations=iterations)
    fixed = "".join("\n    " + _geom_xml(n, g, STATIC, 1.0, "") for n, g in statics.items())

    def push(prefix, cols, scale):
        p, g = pusher
        n = prefix + p
        inert = '<inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>'
        return (f'\n    <body name="{n}x"><joint name="{n}x" type="slide" axis="1 0 0"/>{inert}'
                f'<body name="{n}y"><joint name="{n}y" type="slide" axis="0 1 0"/>{inert}'
                f'<body name="{n}z"><joint name="{n}z" type="slide" axis="0 0 1"/>'
                f'{_geom_xml(p, g, cols[1], scale, prefix)}</body></body></body>')

    def all_bodies(prefix, cols, scale):
        return "".join(_body(b, cols, scale, prefix) for b in bodies) + push(prefix, cols, scale)

    p = pusher[0]
    tail = ("\n  </worldbody>\n  <contact>" + "".join(
        f'\n    <pair name="{a}_{b}" geom1="{a}" geom2="{b}" condim="{cd}" friction="{mu} {mu} {tor} 0.0001 0.0001"/>'
        for a, b, mu, cd, tor in pairs) + "\n  </contact>\n  <actuator>"
        + "".join(f'\n    <position name="{p}_a{ax}" joint="{p}{ax}" kp="{kp}" kv="{kv}"/>' for ax in "xyz")
        + "\n  </actuator>\n</mujoco>")
    xml = head + fixed + all_bodies("", SOLID, 1.0) + tail
    viz = head + fixed + all_bodies("", SHELL, 1.0) + all_bodies("ghost_", CORE, GHOST_SCALE) + tail
    return xml, viz


def _pairs(a, bs, mu=0.6):
    return [(a, b, mu, 3, 0.005) for b in bs]


def _finish(name, what, xml, viz, q, v, tgt, timestep, obj_bodies, meta, rest=0.6):
    substeps = int(round(CONTROL_DT / timestep))
    T, B = tgt.shape[:2]
    ctrl = tgt.reshape(T, B, -1)
    q, v = settle(xml, q, v, ctrl[0], substeps, seconds=rest)
    return Scene(name, 18, what, xml, viz, q.astype(np.float32), v.astype(np.float32), ctrl.astype(np.float32), substeps,
                 obj_bodies=tuple(obj_bodies), meta=meta)


def _path(B, T, start, end, speed, hold=0.3):
    """Pusher targets: start -> end at speed, hold, back to start; start, end (B, 3)."""
    t1 = np.linalg.norm(end - start, axis=1) / speed
    times = np.stack([np.zeros(B), t1, t1 + hold, 2 * t1 + hold])
    return track(T, times, np.stack([start, end, end, start]))


CUBE = geom("box", (0.03, 0.03, 0.03), mass=0.2)


def door_scene(name, what, B=64, seconds=3.0, timestep=0.005):
    """The door: 0.3 m wide, 0.24 m tall, 1 cm thick, its hinge at the world point (0, -0.15) on the z axis. Closed
    (angle 0) it lies in the plane x = 0 over y in [-0.15, 0.15]. The rod comes from -x at a random point along the door;
    the cube stands 9 to 16 cm behind it."""
    rng = _rng(name)
    pu = PUSHERS["rod"]
    statics = {"post": geom("cylinder", (0.012, 0.13), pos=(0, -0.165, 0.13))}
    door = dict(name="door", pos=(0, -0.15, 0.0), joint=("hinge", (0, 0, 1), (-100, 100), 0.02, 0.0),
                geoms={"door": geom("box", (0.005, 0.15, 0.12), pos=(0, 0.15, 0.127), mass=0.6)})
    cube = dict(name="obj", joint="free", loose=True, geoms={"obj": CUBE})
    pairs = (_pairs("rod", ["door", "obj"]) + _pairs("door", ["obj", "post"]) + _pairs("floor", ["obj"]))
    xml, viz = build(name, statics, [door, cube], ("rod", pu["geom"]), pairs, timestep=timestep)
    T = int(round(seconds / CONTROL_DT))
    yy = rng.uniform(-0.08, 0.12, B)                              # where along the door the rod meets it
    zz = rng.uniform(0.07, 0.17, B)
    speed = np.exp(rng.uniform(np.log(0.1), np.log(0.6), B))
    start = np.stack([np.full(B, -0.08), yy, zz], -1)
    end = np.stack([rng.uniform(0.10, 0.22, B), yy + rng.uniform(-0.03, 0.03, B), zz], -1)
    tgt = _path(B, T, start, end, speed)
    nq = 1 + 7 + 3
    q, v = np.zeros((B, nq)), np.zeros((B, nq - 1))
    q[:, 0] = np.radians(rng.uniform(-10, 10, B))
    q[:, 1] = rng.uniform(0.09, 0.16, B)
    q[:, 2] = rng.uniform(-0.05, 0.08, B)
    q[:, 3] = 0.032
    q[:, 4:8] = _yaw_quat(rng.uniform(0, 2 * np.pi, B))
    q[:, 8:11] = start
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj", "door"],
                   dict(kind="door", speed=speed.tolist()))


def drawer_scene(name, what, B=64, seconds=3.0, timestep=0.005):
    """The cabinet opens to +x; the drawer (inner 0.20 x 0.16 m, walls 0.06 m) slides along x on the cabinet's floor
    plate, open by 6 to 12 cm at the start; the pad pushes its front panel in until the back wall stops it."""
    rng = _rng(name)
    pu = PUSHERS["pad"]
    statics = {"cab_floor": geom("box", (0.12, 0.10, 0.005), pos=(0, 0, 0.005)),
               "cab_back": geom("box", (0.005, 0.10, 0.05), pos=(-0.125, 0, 0.05)),
               "cab_left": geom("box", (0.12, 0.005, 0.05), pos=(0, -0.105, 0.05)),
               "cab_right": geom("box", (0.12, 0.005, 0.05), pos=(0, 0.105, 0.05))}
    dg = {"dr_floor": geom("box", (0.105, 0.09, 0.004), pos=(0, 0, 0.014), mass=0.2),
          "dr_front": geom("box", (0.006, 0.095, 0.035), pos=(0.111, 0, 0.045), mass=0.1),
          "dr_back": geom("box", (0.004, 0.09, 0.025), pos=(-0.101, 0, 0.039), mass=0.05),
          "dr_left": geom("box", (0.105, 0.004, 0.025), pos=(0, -0.086, 0.039), mass=0.05),
          "dr_right": geom("box", (0.105, 0.004, 0.025), pos=(0, 0.086, 0.039), mass=0.05)}
    drawer = dict(name="drawer", pos=(0.0, 0, 0.0), joint=("slide", (1, 0, 0), None, 0.5, 0.0), geoms=dg)
    cube = dict(name="obj", joint="free", loose=True, geoms={"obj": geom("box", (0.025, 0.025, 0.025), mass=0.15)})
    walls = ["dr_floor", "dr_front", "dr_back", "dr_left", "dr_right"]
    pairs = (_pairs("pad", ["dr_front"]) + _pairs("obj", walls, mu=0.4) + _pairs("dr_floor", ["cab_floor"], mu=0.3)
             + _pairs("dr_back", ["cab_back"]) + _pairs("dr_left", ["cab_left"], mu=0.3) + _pairs("dr_right", ["cab_right"], mu=0.3))
    xml, viz = build(name, statics, [drawer, cube], ("pad", pu["geom"]), pairs, timestep=timestep)
    T = int(round(seconds / CONTROL_DT))
    opening = rng.uniform(0.06, 0.12, B)
    yy, zz = rng.uniform(-0.05, 0.05, B), rng.uniform(0.035, 0.06, B)
    speed = np.exp(rng.uniform(np.log(0.08), np.log(0.5), B))
    front = opening + 0.117 + 0.008 + 0.03                         # 3 cm off the front panel
    start = np.stack([front, yy, zz], -1)
    end = np.stack([0.117 + 0.008 + rng.uniform(-0.022, -0.008, B), yy, zz], -1)   # shut; past the back stop (-0.015) in most
    tgt = _path(B, T, start, end, speed)
    q, v = np.zeros((B, 11)), np.zeros((B, 10))
    q[:, 0] = opening
    q[:, 1] = opening + rng.uniform(-0.06, 0.06, B)
    q[:, 2] = rng.uniform(-0.04, 0.04, B)
    q[:, 3] = 0.018 + 0.025 + 0.002
    q[:, 4:8] = _yaw_quat(rng.uniform(0, 2 * np.pi, B))
    q[:, 8:11] = start
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj", "drawer"], dict(kind="drawer", speed=speed.tolist()))


def seesaw_scene(name, what, B=64, seconds=3.0, timestep=0.005):
    """A 0.5 m plank on a hinge 6 cm above the floor over a fixed fulcrum block; its ends reach the floor at about 14
    degrees, before the +-20 degree limit. The cube sits on the +x half; the tip presses the -x half down."""
    rng = _rng(name)
    pu = PUSHERS["tip"]
    statics = {"fulcrum": geom("box", (0.03, 0.06, 0.025), pos=(0, 0, 0.025))}
    plank = dict(name="plank", pos=(0, 0, 0.0625), joint=("hinge", (0, 1, 0), (-20, 20), 0.01, 0.0),
                 geoms={"plank": geom("box", (0.25, 0.05, 0.0075), mass=0.4)})
    cube = dict(name="obj", joint="free", loose=True, geoms={"obj": CUBE})
    pairs = (_pairs("tip", ["plank", "obj"]) + _pairs("plank", ["obj", "floor", "fulcrum"], mu=0.5) + _pairs("floor", ["obj"]))
    xml, viz = build(name, statics, [plank, cube], ("tip", pu["geom"]), pairs, timestep=timestep)
    T = int(round(seconds / CONTROL_DT))
    xx = rng.uniform(-0.23, -0.10, B)
    yy = rng.uniform(-0.035, 0.035, B)
    speed = np.exp(rng.uniform(np.log(0.15), np.log(1.2), B))
    start = np.stack([xx, yy, np.full(B, 0.17)], -1)
    end = np.stack([xx, yy, rng.uniform(0.025, 0.045, B)], -1)     # down until the plank end lands on the floor
    tgt = _path(B, T, start, end, speed, hold=0.15)
    q, v = np.zeros((B, 11)), np.zeros((B, 10))
    q[:, 0] = np.radians(rng.uniform(-3, 3, B))
    q[:, 1] = rng.uniform(0.10, 0.21, B)
    q[:, 2] = rng.uniform(-0.02, 0.02, B)
    q[:, 3] = 0.0625 + 0.0075 + 0.03 + 0.01
    q[:, 4:8] = _yaw_quat(rng.uniform(0, 2 * np.pi, B))
    q[:, 8:11] = start
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj", "plank"], dict(kind="seesaw", speed=speed.tolist()))


def chain_scene(name, what, B=64, seconds=3.0, timestep=0.005):
    """Two 12 cm capsule links, each on a hinge about y, hang from a fixed bar 0.32 m up; the lower link's end clears
    the floor by 4 cm. A ball rests 8 to 14 cm to the side; the tip strikes a link from the other side."""
    rng = _rng(name)
    pu = PUSHERS["tip"]
    statics = {"bar": geom("capsule", (0.01, 0.08), pos=(0, 0, 0.32), euler=(90, 0, 0))}
    link = lambda n: geom("capsule", (0.012, 0.06), pos=(0, 0, -0.07), mass=0.15)
    lower = dict(name="link2", pos=(0, 0, -0.14), joint=("hinge", (0, 1, 0), None, 0.002, 0.0), geoms={"link2": link("2")})
    upper = dict(name="link1", pos=(0, 0, 0.32), joint=("hinge", (0, 1, 0), None, 0.002, 0.0), geoms={"link1": link("1")},
                 children=[lower])
    ball = dict(name="obj", joint="free", loose=True, geoms={"obj": geom("sphere", (0.04,), mass=0.15)})
    pairs = (_pairs("tip", ["link1", "link2", "obj"]) + _pairs("obj", ["link1", "link2", "floor"]) + _pairs("link2", ["floor"]))
    xml, viz = build(name, statics, [upper, ball], ("tip", pu["geom"]), pairs, timestep=timestep)
    T = int(round(seconds / CONTROL_DT))
    zz = rng.uniform(0.08, 0.26, B)
    yy = rng.uniform(-0.01, 0.01, B)
    speed = np.exp(rng.uniform(np.log(0.3), np.log(1.5), B))
    start = np.stack([np.full(B, -0.12), yy, zz], -1)
    end = np.stack([rng.uniform(0.0, 0.08, B), yy, zz], -1)
    tgt = _path(B, T, start, end, speed, hold=0.1)
    q, v = np.zeros((B, 12)), np.zeros((B, 11))
    q[:, 0] = np.radians(rng.uniform(-5, 5, B))
    q[:, 1] = np.radians(rng.uniform(-5, 5, B))
    q[:, 2] = rng.uniform(0.08, 0.14, B)
    q[:, 3] = rng.uniform(-0.02, 0.02, B)
    q[:, 4] = 0.041
    q[:, 5] = 1.0
    q[:, 9:12] = start
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj", "link2"], dict(kind="chain", speed=speed.tolist()))


def lid_scene(name, what, B=64, seconds=3.0, timestep=0.005):
    """A box 0.16 x 0.16 x 0.10 m (four fixed walls on the floor) with a lid on a hinge about y along its back top
    edge (x = -0.08), overhanging the front by 4 cm. A block inside stands 2 cm proud of the walls, so the lid rests on
    it, about 11 degrees open. The tip comes up under the overhang, lifts the lid and pulls away; the lid falls back onto
    the block, which may tip over against the walls."""
    rng = _rng(name)
    pu = PUSHERS["tip"]
    statics = {"w_back": geom("box", (0.005, 0.08, 0.05), pos=(-0.075, 0, 0.05)),
               "w_front": geom("box", (0.005, 0.08, 0.05), pos=(0.075, 0, 0.05)),
               "w_left": geom("box", (0.07, 0.005, 0.05), pos=(0, -0.075, 0.05)),
               "w_right": geom("box", (0.07, 0.005, 0.05), pos=(0, 0.075, 0.05))}
    lid = dict(name="lid", pos=(-0.08, 0, 0.1), joint=("hinge", (0, -1, 0), (0, 120), 0.005, 0.0),
               geoms={"lid": geom("box", (0.10, 0.085, 0.004), pos=(0.10, 0, 0.004), mass=0.12)})
    block = dict(name="obj", joint="free", loose=True, geoms={"obj": geom("box", (0.025, 0.025, 0.06), mass=0.1)})
    walls = ["w_back", "w_front", "w_left", "w_right"]
    # (no lid-back wall pair: the hinge lies on that wall's top edge, a zero-distance contact on the hinge line that
    # carries no torque and that MuJoCo C itself counts or not depending on rounding; the first build had it)
    pairs = (_pairs("tip", ["lid", "w_front"]) + _pairs("lid", walls[1:] + ["obj"]) + _pairs("obj", walls + ["floor"]))
    xml, viz = build(name, statics, [lid, block], ("tip", pu["geom"]), pairs, timestep=timestep)
    T = int(round(seconds / CONTROL_DT))
    xx = rng.uniform(0.102, 0.11, B)                             # under the 4 cm overhang, clear of the front wall
    yy = rng.uniform(-0.05, 0.05, B)
    speed = np.exp(rng.uniform(np.log(0.2), np.log(0.8), B))
    up = rng.uniform(0.07, 0.14, B)
    p0 = np.stack([xx + 0.06, yy, np.full(B, 0.07)], -1)
    p1 = np.stack([xx, yy, np.full(B, 0.07)], -1)
    p2 = np.stack([xx - rng.uniform(0.0, 0.03, B), yy, 0.08 + up], -1)
    p3 = np.stack([xx + 0.12, yy, 0.08 + up], -1)                  # pull away: the lid falls
    t1 = 0.06 / speed
    t2 = t1 + np.linalg.norm(p2 - p1, axis=1) / speed
    times = np.stack([np.zeros(B), t1, t2, t2 + 0.25])
    tgt = track(T, times, np.stack([p0, p1, p2, p3]))
    q, v = np.zeros((B, 11)), np.zeros((B, 10))
    q[:, 0] = np.radians(16)                                      # above the block; settles onto it
    q[:, 1] = rng.uniform(-0.01, 0.04, B)
    q[:, 2] = rng.uniform(-0.035, 0.035, B)
    q[:, 3] = 0.061
    q[:, 4:8] = _yaw_quat(rng.uniform(0, 2 * np.pi, B))
    q[:, 8:11] = p0
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj", "lid"], dict(kind="lid", speed=speed.tolist()))


def lever_scene(name, what, B=64, seconds=3.0, timestep=0.005):
    """A 0.3 m lever on a hinge about y at its -x end (on a fixed block, 4.5 cm up), held about level by a spring
    (stiffness 20 N m / rad, a 50 g lever: it sags by less than a degree); a stop block under its free end lets it go down by about 7
    degrees. A cube rides near the free end; the tip presses the middle of the lever onto the stop, then slides off its
    side, and the spring flicks the cube."""
    rng = _rng(name)
    pu = PUSHERS["tip"]
    statics = {"base": geom("box", (0.02, 0.04, 0.02), pos=(-0.15, 0, 0.02)),
               "stop": geom("box", (0.02, 0.04, 0.005), pos=(0.10, 0, 0.005))}
    lever = dict(name="lever", pos=(-0.15, 0, 0.045), joint=("hinge", (0, -1, 0), (-15, 15), 0.002, 20.0),
                 geoms={"lever": geom("box", (0.15, 0.03, 0.005), pos=(0.15, 0, 0), mass=0.05)})
    cube = dict(name="obj", joint="free", loose=True, geoms={"obj": geom("box", (0.02, 0.02, 0.02), mass=0.05)})
    pairs = (_pairs("tip", ["lever", "obj"]) + _pairs("lever", ["obj", "stop"]) + _pairs("floor", ["obj"]))
    xml, viz = build(name, statics, [lever, cube], ("tip", pu["geom"]), pairs, timestep=timestep)
    T = int(round(seconds / CONTROL_DT))
    xx = rng.uniform(-0.06, 0.0, B)
    yy = rng.uniform(-0.01, 0.01, B)
    side = np.where(rng.random(B) < 0.5, -1.0, 1.0)
    speed = np.exp(rng.uniform(np.log(0.1), np.log(0.6), B))
    start = np.stack([xx, yy, np.full(B, 0.10)], -1)
    p1 = np.stack([xx, yy, np.full(B, 0.072)], -1)                # just above the lever
    p2 = np.stack([xx, yy, rng.uniform(0.048, 0.055, B)], -1)       # the lever's free end down on the stop
    p3 = np.stack([xx, yy + side * 0.07, p2[:, 2]], -1)             # off the lever's side: it springs up
    t1 = 0.028 / speed
    t2 = t1 + (0.072 - p2[:, 2]) / speed
    times = np.stack([np.zeros(B), t1, t2 + 0.1, t2 + 0.1 + rng.uniform(0.05, 0.3, B)])
    tgt = track(T, times, np.stack([start, p1, p2, p3]))
    q, v = np.zeros((B, 11)), np.zeros((B, 10))
    q[:, 1] = rng.uniform(0.07, 0.12, B)
    q[:, 2] = rng.uniform(-0.01, 0.01, B)
    q[:, 3] = 0.045 + 0.005 + 0.02 + 0.004
    q[:, 4:8] = _yaw_quat(rng.uniform(0, 2 * np.pi, B))
    q[:, 8:11] = start
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj", "lever"], dict(kind="lever", speed=speed.tolist()))


def stage18():
    S = {}
    for n, fn, what in (
            ("s18_door", door_scene, "A rod pushes open a door on a vertical hinge (limited to +-100 degrees); the door sweeps a cube"),
            ("s18_drawer", drawer_scene, "A pad pushes shut a drawer on a slide joint, a cube inside; the cabinet's back wall stops it"),
            ("s18_seesaw", seesaw_scene, "A tip presses down one end of a plank on a hinge over a fulcrum; the cube on the other end is thrown"),
            ("s18_chain", chain_scene, "A tip strikes a chain of two links on hinges hanging from a bar; the links swing into a ball"),
            ("s18_lid", lid_scene, "A tip lifts a hinged lid by its front lip and lets it fall back onto a block standing in the box"),
            ("s18_lever", lever_scene, "A tip presses a lever on a sprung hinge onto its stop and lets go; the spring flicks the cube")):
        S[n] = (lambda n=n, fn=fn, what=what: fn(n, what))
    return S
