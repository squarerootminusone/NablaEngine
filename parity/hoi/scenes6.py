"""Stage 6 scenes: uneven ground and several objects at once.

- ramp: a tilted plate. Objects slide or roll down it onto the floor, or are pushed across it;
- steps: three stairs; the tip pushes an object off the top one and it tumbles down;
- bumps: half-buried spheres and lying capsules on the floor; an object is pushed over them;
- tiles: rough ground from a 6 x 6 grid of slightly tilted plates; an object rests on several and is pushed across;
- mound: a wide convex mesh hill half in the floor; an object is pushed up and over it;
- several objects: a paddle bulldozes 3 or 5 objects, 5 objects dropped onto each other, 4 objects dropped into a bin,
  a row of dominoes, 3 objects sliding down the ramp into a stop, 3 objects bulldozed over bumps.

Static geoms are fixed in the world; every contact is an explicit pair, as the forest engine requires.
"""
import numpy as np

from . import scenes2
from .scenes import CONTROL_DT, Scene, _rand_quat, settle
from .scenes2 import LABEL, PARK, PUSHERS, SHAPES, _rng, build, geom, track

scenes2.STATIC_MESHES["hill"] = np.array([(0.18 * np.cos(a), 0.14 * np.sin(a), z) for z, s in ((-0.05, 1.0), (0.02, 0.75))
                                   for a in np.arange(10) * np.pi / 5 + (0 if z < 0 else np.pi / 10)] + [(0.02, 0.01, 0.05)])
scenes2.STATIC_MESHES["hill"][10:20, :2] *= 0.75
DOMINO = geom("box", (0.012, 0.045, 0.08), mass=0.15)
SHAPES["domino"] = dict(geoms={"obj": DOMINO}, top=0.16, z0=0.08, rad=0.047, hx=0.012, hy=0.045)
LABEL["domino"] = "domino"

RAMP_DEG = 15.0
RAMP_HALF = (0.30, 0.25, 0.02)
RAMP_TOP = np.array([0.0, 0.0, 0.10])   # centre of the ramp's top face; the ramp rises towards +x


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _ramp():
    """The ramp geom, its unit normal n and its uphill direction u (both in the x-z plane)."""
    th = -np.radians(RAMP_DEG)                       # euler about y: the plate's z axis tilts to -x, so it rises to +x
    n = np.array([np.sin(th), 0.0, np.cos(th)])
    u = np.array([np.cos(th), 0.0, -np.sin(th)])
    c = RAMP_TOP - RAMP_HALF[2] * n
    return geom("box", RAMP_HALF, pos=tuple(c), euler=(0, -RAMP_DEG, 0)), n, u


def _on_ramp(B, shape, s, w, yaw):
    """Poses (B, 7) of a shape resting on the ramp at s along u and w along y, turned by yaw about the normal."""
    _, n, u = _ramp()
    p = RAMP_TOP + s[:, None] * u + w[:, None] * np.array([0, 1.0, 0]) + (SHAPES[shape]["z0"] + 0.002) * n
    th = -np.radians(RAMP_DEG)
    qr = np.array([np.cos(th / 2), 0, np.sin(th / 2), 0])
    qy = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    return np.concatenate([p, _qmul(np.broadcast_to(qr, qy.shape), qy)], -1)


def _finish(name, what, xml, viz, q, v, tgt, timestep, obj_bodies, meta, rest=0.0):
    substeps = int(round(CONTROL_DT / timestep))
    T, B = tgt.shape[:2]
    ctrl = tgt.reshape(T, B, -1)
    if rest > 0:
        q, v = settle(xml, q, v, ctrl[0], substeps, seconds=rest)
    return Scene(name, 6, what, xml, viz, q.astype(np.float32), v.astype(np.float32), ctrl.astype(np.float32), substeps,
                 obj_bodies=tuple(obj_bodies), meta=meta)


def _pairs(objects, grounds, mu=0.6, condim=3, tor=0.005, pusher=None, mutual=True):
    names = [n for _, gs in objects for n in gs]
    body = {n: b for b, gs in objects for n in gs}
    p = [(g, n, mu, condim, tor) for g in grounds for n in names]
    if mutual:
        p += [(a, b, mu, condim, tor) for i, a in enumerate(names) for b in names[i + 1:] if body[a] != body[b]]
    if pusher:
        p += [(pusher, n, mu, condim, tor) for n in names]
    return p


def _objects(shapes, prefix="o"):
    out = []
    for i, s in enumerate(shapes):
        b = f"{prefix}{i}"
        out.append((b, {f"{b}{k[3:]}" if k != "obj" else b: g for k, g in SHAPES[s]["geoms"].items()}))
    return out


def _line_path(rng, B, T, start_xy, theta, z, standoff, travel, speed, hold=0.3):
    """The pusher from standoff behind start_xy along theta to travel past it, a hold, and back."""
    standoff, travel, speed = (np.broadcast_to(np.asarray(x, float), (B,)) for x in (standoff, travel, speed))
    d = np.stack([np.cos(theta), np.sin(theta), 0 * theta], -1)
    p0 = np.concatenate([start_xy, z[:, None]], -1) - standoff[:, None] * d
    p1 = p0 + (standoff + travel)[:, None] * d
    t1 = (standoff + travel) / speed
    times = np.stack([np.zeros(B), t1, t1 + hold, 2 * t1 + hold])
    return track(T, times, np.stack([p0, p1, p1, p0])), p0


def _parked(B, T, n):
    return np.broadcast_to(PARK, (T, B, n, 3)).copy()


def ramp_scene(name, shape, kind="slide", what="", B=64, seconds=3.0, timestep=0.005, mu=None, **kw):
    """slide / roll: the object is let go on the ramp; push: the tip pushes it across the ramp (along y)."""
    rng = _rng(name)
    ramp, n, u = _ramp()
    mu = mu if mu is not None else (0.2 if kind == "slide" else 0.6)
    objects = [("obj", SHAPES[shape]["geoms"])]
    pairs = _pairs(objects, ("floor", "ramp"), mu=mu, pusher="tip")
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], pairs, statics=[("ramp", ramp)], timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    q, v = np.zeros((B, 10)), np.zeros((B, 9))
    yaw = rng.uniform(0, 2 * np.pi, B)
    if shape == "pill" and kind == "roll":
        yaw = rng.normal(0, 0.15, B)       # the capsule's axis (body y after euler 90 0 0) across the slope
    s = rng.uniform(0.0, 0.18, B) if kind != "push" else rng.uniform(-0.12, 0.10, B)
    w = rng.uniform(-0.12, 0.12, B)
    q[:, :7] = _on_ramp(B, shape, s, w, yaw)
    if kind == "push":
        side = np.where(rng.random(B) < 0.5, 1.0, -1.0)
        theta = np.where(side > 0, np.pi / 2, -np.pi / 2) + rng.normal(0, 0.3, B)
        z = q[:, 2] + rng.uniform(-0.2, 0.4, B) * SHAPES[shape]["top"] * 0.5
        tgt, p0 = _line_path(rng, B, T, q[:, :2], theta, z, SHAPES[shape]["rad"] + 0.06, rng.uniform(0.08, 0.2, B),
                             np.exp(rng.uniform(np.log(0.05), np.log(0.4), B)))
        q[:, 7:10] = p0
        tgt = tgt[:, :, None]
        rest = 0.6
    else:
        v[:, :3] = rng.normal(0, 0.05, (B, 3)) * np.array([1, 1, 0])
        q[:, 7:10] = PARK
        tgt = _parked(B, T, 1)
        rest = 0.0
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj"], dict(shape=shape, kind=kind, mu=mu), rest=rest)


STEPS3 = [geom("box", (0.06, 0.25, h / 2), pos=(-0.12 + 0.12 * i, 0, h / 2)) for i, h in enumerate((0.12, 0.08, 0.04))]


def steps_scene(name, shape, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """Three stairs falling towards +x (tops at 12, 8 and 4 cm); the tip pushes the object off the top one."""
    rng = _rng(name)
    objects = [("obj", SHAPES[shape]["geoms"])]
    grounds = ("floor", "st0", "st1", "st2")
    statics = [(f"st{i}", g) for i, g in enumerate(STEPS3)]
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], _pairs(objects, grounds, pusher="tip"),
                     statics=statics, timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    q, v = np.zeros((B, 10)), np.zeros((B, 9))
    sh = SHAPES[shape]
    q[:, 0] = -0.12 + rng.uniform(-0.01, 0.01, B)
    q[:, 1] = rng.uniform(-0.1, 0.1, B)
    q[:, 2] = 0.12 + sh["z0"] + 0.002
    yaw = rng.uniform(0, 2 * np.pi, B)
    q[:, 3:7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    theta = rng.normal(0, 0.35, B)
    z = 0.12 + np.maximum(rng.uniform(0.3, 0.8, B) * sh["top"], 0.012)
    tgt, p0 = _line_path(rng, B, T, q[:, :2], theta, z, sh["rad"] + 0.05, rng.uniform(0.10, 0.25, B),
                         np.exp(rng.uniform(np.log(0.1), np.log(0.8), B)))
    q[:, 7:10] = p0
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None], timestep, ["obj"], dict(shape=shape), rest=0.6)


def _bumps(seed, clear=0.12, n=16, box=None, scale=1.0):
    """Half-buried spheres and lying capsules in a ring around the origin, or in box (x0, x1, y0, y1); the layout is part
    of the model."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        r, a = rng.uniform(clear, 0.32), rng.uniform(0, 2 * np.pi)
        x, y = r * np.cos(a), r * np.sin(a)
        if box is not None:
            x, y = rng.uniform(box[0], box[1]), rng.uniform(box[2], box[3])
        if i % 2 == 0:
            rad = scale * rng.uniform(0.02, 0.035)
            out.append((f"bump{i}", geom("sphere", (rad,), pos=(x, y, rad - scale * rng.uniform(0.012, 0.02)))))
        else:
            rad = scale * rng.uniform(0.008, 0.015)
            out.append((f"bump{i}", geom("capsule", (rad, rng.uniform(0.03, 0.07)), pos=(x, y, 0.0),
                                         euler=(90, float(np.degrees(rng.uniform(0, np.pi))), 0))))   # axis horizontal, at a random heading
    return out


def _tiles(seed, k=6, half=0.045, gap=0.004, tilt=6.0):
    rng = np.random.default_rng(seed)
    out = []
    step = 2 * half + gap
    for i in range(k):
        for j in range(k):
            x, y = (i - (k - 1) / 2) * step, (j - (k - 1) / 2) * step
            ex, ey = rng.uniform(-tilt, tilt, 2)
            out.append((f"tile{i}{j}", geom("box", (half, half, 0.01), pos=(x, y, 0.01 + rng.uniform(-0.004, 0.004)),
                                             euler=(float(ex), float(ey), 0))))
    return out


def ground_scene(name, shape, ground, what="", B=64, seconds=3.0, timestep=0.005, pusher="tip", **kw):
    """The object on uneven ground (bumps, tiles or the mound), pushed across it by the tip."""
    rng = _rng(name)
    sh = SHAPES[shape]
    if ground == "bumps":
        statics = _bumps(11, clear=sh["rad"] + 0.04)
    elif ground == "tiles":
        statics = _tiles(12)
    else:
        statics = [("hill", geom("mesh", mesh="hill", pos=(0.30, 0, 0)))]
    objects = [("obj", sh["geoms"])]
    grounds = ("floor",) + tuple(n for n, _ in statics)
    xml, viz = build(name, objects, [(pusher, PUSHERS[pusher]["geom"])], _pairs(objects, grounds, pusher=pusher),
                     statics=statics, timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    q, v = np.zeros((B, 10)), np.zeros((B, 9))
    lift = 0.03 if ground == "tiles" else 0.0
    q[:, :2] = rng.uniform(-0.03, 0.03, (B, 2))
    q[:, 2] = sh["z0"] + 0.002 + lift
    yaw = rng.uniform(0, 2 * np.pi, B)
    q[:, 3:7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    theta = rng.normal(0, 0.3, B) if ground == "mound" else rng.uniform(0, 2 * np.pi, B)
    z = lift + np.maximum(rng.uniform(0.3, 0.8, B) * sh["top"], PUSHERS[pusher]["zmin"])
    travel = rng.uniform(0.2, 0.4, B) if ground != "tiles" else rng.uniform(0.1, 0.22, B)
    tgt, p0 = _line_path(rng, B, T, q[:, :2], theta, z, sh["rad"] + PUSHERS[pusher]["rad"] + 0.04, travel,
                         np.exp(rng.uniform(np.log(0.08), np.log(0.5), B)))
    q[:, 7:10] = p0
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None], timestep, ["obj"], dict(shape=shape, ground=ground),
                   rest=0.8)


def _scatter(rng, B, shapes, centre, spread, min_gap=0.01, tries=200):
    """Non-overlapping floor positions (B, n, 2) for shapes around centre (by bounding radius in the floor plane)."""
    out = np.zeros((B, len(shapes), 2))
    for b in range(B):
        for i, s in enumerate(shapes):
            for _ in range(tries):
                p = centre + rng.uniform(-spread, spread, 2)
                if all(np.linalg.norm(p - out[b, j]) > SHAPES[s]["rad"] + SHAPES[shapes[j]]["rad"] + min_gap for j in range(i)):
                    break
            out[b, i] = p
    return out


def bulldoze_scene(name, shapes, ground=None, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """A box paddle sweeps several objects lying in front of it along +x."""
    rng = _rng(name)
    objects = _objects(shapes)
    # (bumps at 0.6 of the single-object size: with full-size ones an object wedged between the paddle and a bump was
    # flung up to 1 m, in MuJoCo with 1e-7 noise too, which leaves the free-run comparison nothing to measure)
    statics = _bumps(13, n=10, box=(0.2, 0.45, -0.18, 0.18), scale=0.6) if ground == "bumps" else []
    grounds = ("floor",) + tuple(n for n, _ in statics)
    paddle = geom("box", (0.01, 0.16, 0.04), mass=0.3)
    xml, viz = build(name, objects, [("paddle", paddle)], _pairs(objects, grounds, pusher="paddle"), statics=statics,
                     timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    n = len(shapes)
    q, v = np.zeros((B, 7 * n + 3)), np.zeros((B, 6 * n + 3))
    xy = _scatter(rng, B, shapes, np.array([0.0, 0.0]), np.array([0.08, 0.10]))
    for i, s in enumerate(shapes):
        yaw = rng.uniform(0, 2 * np.pi, B)
        q[:, 7 * i:7 * i + 2] = xy[:, i]
        q[:, 7 * i + 2] = SHAPES[s]["z0"] + 0.002
        q[:, 7 * i + 3:7 * i + 7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    theta = rng.normal(0, 0.15, B)
    start = np.stack([np.full(B, -0.22), rng.uniform(-0.03, 0.03, B)], -1)
    slow = ground == "bumps"
    tgt, p0 = _line_path(rng, B, T, start, theta, np.full(B, 0.042), np.zeros(B), rng.uniform(0.35, 0.55, B),
                         np.exp(rng.uniform(np.log(0.15), np.log(0.3 if slow else 0.5), B)))
    q[:, 7 * n:] = p0
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None], timestep, [b for b, _ in objects],
                   dict(shapes=list(shapes), ground=ground), rest=0.6)


BIN = [("bin_w0", geom("box", (0.17, 0.01, 0.06), pos=(0, 0.16, 0.06))),
       ("bin_w1", geom("box", (0.17, 0.01, 0.06), pos=(0, -0.16, 0.06))),
       ("bin_w2", geom("box", (0.01, 0.15, 0.06), pos=(0.16, 0, 0.06))),
       ("bin_w3", geom("box", (0.01, 0.15, 0.06), pos=(-0.16, 0, 0.06)))]


def drop_scene(name, shapes, container=None, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """Several objects dropped from random poses at staggered heights over a small area, onto each other (and into the
    bin)."""
    rng = _rng(name)
    objects = _objects(shapes)
    statics = BIN if container == "bin" else []
    grounds = ("floor",) + tuple(n for n, _ in statics)
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], _pairs(objects, grounds), statics=statics,
                     timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    n = len(shapes)
    q, v = np.zeros((B, 7 * n + 3)), np.zeros((B, 6 * n + 3))
    spread = 0.07 if container == "bin" else 0.05
    for i, s in enumerate(shapes):
        q[:, 7 * i:7 * i + 2] = rng.uniform(-spread, spread, (B, 2))
        q[:, 7 * i + 2] = 0.12 + 0.13 * i + rng.uniform(0, 0.03, B)
        q[:, 7 * i + 3:7 * i + 7] = _rand_quat(rng, B)
        v[:, 6 * i:6 * i + 3] = rng.normal(0, 0.2, (B, 3))
        v[:, 6 * i + 3:6 * i + 6] = rng.normal(0, 2.0, (B, 3))
    q[:, 7 * n:] = PARK
    return _finish(name, what, xml, viz, q, v, _parked(B, T, 1), timestep, [b for b, _ in objects],
                   dict(shapes=list(shapes), container=container))


def domino_scene(name, k=5, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """k dominoes in a row along +x; the tip knocks the first one near its top."""
    rng = _rng(name)
    objects = _objects(["domino"] * k)
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], _pairs(objects, ("floor",), pusher="tip"),
                     timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    q, v = np.zeros((B, 7 * k + 3)), np.zeros((B, 6 * k + 3))
    gap = rng.uniform(0.075, 0.10, B)
    for i in range(k):
        yaw = rng.normal(0, 0.08, B)
        q[:, 7 * i] = i * gap + rng.normal(0, 0.004, B)
        q[:, 7 * i + 1] = rng.normal(0, 0.008, B)
        q[:, 7 * i + 2] = 0.08 + 0.002
        q[:, 7 * i + 3:7 * i + 7] = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
    theta = rng.normal(0, 0.1, B)
    z = rng.uniform(0.11, 0.15, B)
    tgt, p0 = _line_path(rng, B, T, np.zeros((B, 2)), theta, z, np.full(B, 0.06), rng.uniform(0.02, 0.05, B),
                         rng.uniform(0.2, 0.8, B), hold=0.2)
    q[:, 7 * k:] = p0
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None], timestep, [b for b, _ in objects], dict(k=k), rest=0.4)


def ramp_pile_scene(name, shapes, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """Objects let go one above the other on the ramp (mu 0.2) slide down against a block at its foot and pile up."""
    rng = _rng(name)
    ramp, n, u = _ramp()
    objects = _objects(shapes)
    stop = geom("box", (0.03, 0.25, 0.05), pos=(-0.33, 0, 0.05))
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], _pairs(objects, ("floor", "ramp", "stop"), mu=0.2),
                     statics=[("ramp", ramp), ("stop", stop)], timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    k = len(shapes)
    q, v = np.zeros((B, 7 * k + 3)), np.zeros((B, 6 * k + 3))
    for i, s in enumerate(shapes):   # 17 cm apart along the slope; a slab lies with its long side across the slope
        yaw = rng.normal(np.pi / 2, 0.1, B) if s == "slab" else rng.uniform(0, 2 * np.pi, B)
        q[:, 7 * i:7 * i + 7] = _on_ramp(B, s, -0.16 + 0.17 * i + rng.uniform(0, 0.01, B), rng.uniform(-0.06, 0.06, B), yaw)
    q[:, 7 * k:] = PARK
    return _finish(name, what, xml, viz, q, v, _parked(B, T, 1), timestep, [b for b, _ in objects], dict(shapes=list(shapes)))


def stage6():
    S = {}

    def add(name, fn, *a, **kw):
        S[name] = lambda: fn(name, *a, **kw)

    for s in ("cube", "slab", "puck", "mcube", "rock"):
        add(f"s6_ramp_slide_{s}", ramp_scene, s, "slide", what=f"a {LABEL[s]} slides down a 15° ramp onto the floor")
    for s in ("ball", "pill"):
        add(f"s6_ramp_roll_{s}", ramp_scene, s, "roll", what=f"a {LABEL[s]} rolls down a 15° ramp onto the floor")
    for s in ("cube", "puck", "rock"):
        add(f"s6_ramp_push_{s}", ramp_scene, s, "push", what=f"the tip pushes a {LABEL[s]} across a 15° ramp")
    for s in ("cube", "ball", "puck", "mcube"):
        add(f"s6_steps_{s}", steps_scene, s, what=f"the tip pushes a {LABEL[s]} off the top of three stairs")
    for s in ("cube", "slab", "puck", "rock"):
        add(f"s6_bumps_{s}", ground_scene, s, "bumps", what=f"a {LABEL[s]} pushed over half-buried spheres and capsules")
    for s in ("cube", "slab", "ball", "mcube"):
        add(f"s6_tiles_{s}", ground_scene, s, "tiles", what=f"a {LABEL[s]} on rough ground of 36 tilted plates, pushed")
    for s in ("cube", "ball", "puck"):
        add(f"s6_mound_{s}", ground_scene, s, "mound", what=f"a {LABEL[s]} pushed up and over a convex mesh mound")
    add("s6_bulldoze3", bulldoze_scene, ("cube", "ball", "puck"), what="a paddle sweeps a cube, a ball and a cylinder")
    add("s6_bulldoze5", bulldoze_scene, ("cube", "ball", "puck", "pill", "mcube"),
        what="a paddle sweeps five objects (box, ball, cylinder, capsule, mesh cube)")
    add("s6_bulldoze3_bumps", bulldoze_scene, ("cube", "slab", "rock"), ground="bumps",
        what="a paddle sweeps a cube, a slab and a rock mesh over bumps")
    add("s6_pile5", drop_scene, ("cube", "ball", "pill", "rock", "mcube"), what="five objects dropped onto each other")
    add("s6_bin4", drop_scene, ("cube", "puck", "pill", "gem"), container="bin", what="four objects dropped into a bin")
    add("s6_dominoes5", domino_scene, 5, what="the tip knocks over a row of five dominoes")
    add("s6_ramp_pile3", ramp_pile_scene, ("cube", "mcube", "slab"),
        what="three objects slide down a 15° ramp against a stop and pile up")
    # diagnostics (not part of the step: names start with s6x_): the cylinder in the sweep and the bin replaced
    add("s6x_bulldoze3_nocyl", bulldoze_scene, ("cube", "ball", "pill"), what="a paddle sweeps a cube, a ball and a capsule")
    add("s6x_bin4_nocyl", drop_scene, ("cube", "rock", "pill", "gem"), container="bin",
        what="four objects without a cylinder dropped into a bin")
    return S
