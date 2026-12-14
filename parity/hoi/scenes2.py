"""Stage 2 scenes: several contact points at once and harder shapes.

- rod / bar / paddle: a capsule or box pusher instead of the sphere tip (line and face contacts with the object);
- grip: two pushers close on an object from both sides, lift it, carry it, put it down and let go;
- stack: cubes on cubes, a ball on a slab, pushed at a random height;
- table: an object pushed off a fixed block onto the floor;
- mesh: convex meshes pushed, dropped, gripped and stacked;
- comp: bodies made of several convex pieces (L, U, dumbbell, hammer);
- train: the tip pushes one object into another.

Every body has one joint and every contact is an explicit pair, as the forest engine requires.
"""
import zlib

import numpy as np

from .scenes import CONTROL_DT, CORE, GHOST_SCALE, HEAD, SHELL, SOLID, Scene, _rand_quat, _yaw_quat, settle

PARK = np.array([3.0, 3.0, 0.5])


def geom(type, size=None, pos=(0, 0, 0), euler=None, mass=0.1, mesh=None):
    return dict(type=type, size=size, pos=pos, euler=euler, mass=mass, mesh=mesh)


def _vec(x, scale=1.0):
    return " ".join(f"{scale * float(v):.6g}" for v in x)


def _geom_xml(name, g, rgba, scale, prefix):
    a = f'name="{prefix}{name}" rgba="{rgba}" mass="{g["mass"]}" pos="{_vec(g["pos"], scale)}"'
    if g["euler"] is not None:
        a += f' euler="{_vec(g["euler"])}"'
    if g["type"] == "mesh":
        a += f' type="mesh" mesh="{prefix}{g["mesh"]}"'
    else:
        a += f' type="{g["type"]}" size="{_vec(g["size"], scale)}"'
    return f"<geom {a}/>"


def _prism(poly, h):
    return np.array([(x, y, z) for z in (-h, h) for x, y in poly])


def _rock():
    rng = np.random.default_rng(7)
    d = rng.standard_normal((20, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * np.array([0.06, 0.05, 0.04]) * rng.uniform(0.85, 1.0, (20, 1))


MESHES = {
    # convex vertex sets (MuJoCo takes their hull)
    "wedge": np.array([(x, y, z) for y in (-0.04, 0.04) for x, z in ((-0.05, -0.03), (0.05, -0.03), (-0.05, 0.03))]),
    "tetra": 0.0424 * np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], float),
    "gem": np.array([(0.06, 0, 0), (-0.06, 0, 0), (0, 0.045, 0), (0, -0.045, 0), (0, 0, 0.035), (0, 0, -0.035)]),
    "rock": _rock(),
    "mcube": 0.05 * np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float),
    "prism12": _prism([(0.05 * np.cos(a), 0.05 * np.sin(a)) for a in np.arange(12) * np.pi / 6], 0.03),
}

STATIC_MESHES = {}   # meshes of fixed geoms only (scenes6: the mound); not object shapes


def _mesh_shape(name, mass=0.3):
    v = MESHES[name]
    return dict(geoms={"obj": geom("mesh", mesh=name, mass=mass)}, top=float(v[:, 2].max() - v[:, 2].min()),
                z0=float(-v[:, 2].min()), rad=float(np.linalg.norm(v[:, :2], axis=1).max()), hx=float(np.abs(v[:, 0]).max()),
                hy=float(np.abs(v[:, 1]).max()))


SHAPES = {
    # geoms, height when resting (top), start height of the body origin (z0), bounding radius in the floor plane (rad),
    # half widths along the body's x and y (hx, hy)
    "cube": dict(geoms={"obj": geom("box", (0.05, 0.05, 0.05), mass=0.5)}, top=0.10, z0=0.05, rad=0.0707, hx=0.05, hy=0.05),
    "slab": dict(geoms={"obj": geom("box", (0.10, 0.07, 0.02), mass=0.5)}, top=0.04, z0=0.02, rad=0.122, hx=0.10, hy=0.07),
    "tall": dict(geoms={"obj": geom("box", (0.04, 0.04, 0.12), mass=0.5)}, top=0.24, z0=0.12, rad=0.0566, hx=0.04, hy=0.04),
    "ball": dict(geoms={"obj": geom("sphere", (0.05,), mass=0.3)}, top=0.10, z0=0.05, rad=0.05, hx=0.05, hy=0.05),
    "puck": dict(geoms={"obj": geom("cylinder", (0.06, 0.03), mass=0.4)}, top=0.06, z0=0.03, rad=0.06, hx=0.06, hy=0.06),
    "pill": dict(geoms={"obj": geom("capsule", (0.03, 0.06), euler=(90, 0, 0), mass=0.3)}, top=0.06, z0=0.03, rad=0.09,
                 hx=0.03, hy=0.09),
    "L": dict(geoms={"obj_a": geom("box", (0.06, 0.02, 0.02), mass=0.2),
                     "obj_b": geom("box", (0.02, 0.04, 0.02), pos=(-0.04, 0.06, 0), mass=0.2)},
              top=0.04, z0=0.02, rad=0.11, hx=0.06, hy=0.10),
    "U": dict(geoms={"obj_a": geom("box", (0.06, 0.02, 0.02), pos=(0, -0.04, 0), mass=0.2),
                     "obj_b": geom("box", (0.02, 0.04, 0.02), pos=(-0.04, 0.02, 0), mass=0.15),
                     "obj_c": geom("box", (0.02, 0.04, 0.02), pos=(0.04, 0.02, 0), mass=0.15)},
              top=0.04, z0=0.02, rad=0.085, hx=0.06, hy=0.06),
    "dumbbell": dict(geoms={"obj_a": geom("sphere", (0.035,), pos=(-0.06, 0, 0), mass=0.15),
                            "obj_b": geom("sphere", (0.035,), pos=(0.06, 0, 0), mass=0.15),
                            "obj_c": geom("capsule", (0.015, 0.06), euler=(0, 90, 0), mass=0.1)},
                     top=0.07, z0=0.035, rad=0.095, hx=0.095, hy=0.035),
    "hammer": dict(geoms={"obj_a": geom("box", (0.02, 0.045, 0.02), pos=(0.08, 0, 0), mass=0.3),
                          "obj_b": geom("cylinder", (0.012, 0.07), euler=(0, 90, 0), mass=0.1)},
                   top=0.04, z0=0.022, rad=0.11, hx=0.10, hy=0.045),
}
for _m in MESHES:
    SHAPES[_m] = _mesh_shape(_m)

PUSHERS = {
    # geom, half extent along x (the grip direction), bounding radius in the floor plane, lowest centre height
    "tip": dict(geom=geom("sphere", (0.02,), mass=0.3), hx=0.02, rad=0.02, zmin=0.008),
    "bigtip": dict(geom=geom("sphere", (0.05,), mass=0.3), hx=0.05, rad=0.05, zmin=0.02),
    "rod": dict(geom=geom("capsule", (0.012, 0.05), mass=0.3), hx=0.012, rad=0.012, zmin=0.065),
    "bar": dict(geom=geom("capsule", (0.012, 0.06), euler=(90, 0, 0), mass=0.3), hx=0.012, rad=0.072, zmin=0.015),
    "paddle": dict(geom=geom("box", (0.008, 0.05, 0.03), mass=0.3), hx=0.008, rad=0.051, zmin=0.034),
    "pad": dict(geom=geom("box", (0.008, 0.03, 0.03), mass=0.3), hx=0.008, rad=0.031, zmin=0.032),
    "gbar": dict(geom=geom("capsule", (0.012, 0.04), euler=(90, 0, 0), mass=0.3), hx=0.012, rad=0.052, zmin=0.015),
}


def build(name, objects, pushers, pairs, statics=(), timestep=0.005, cone="pyramidal", iterations=10, kp=5000.0,
          kv=100.0, option=""):
    """objects: [(body name, {geom name: geom})], pushers: [(name, geom)], pairs: [(geom1, geom2, mu, condim,
    torsional)], statics: [(name, geom)] fixed in the world. Returns (xml, viz_xml); state layout: objects (7 each)
    then pushers (3 slides each), controls: the pushers' x, y, z targets."""
    head = HEAD.format(name=name, timestep=timestep, cone=cone, iterations=iterations)
    meshes = sorted({g["mesh"] for _, gs in objects for g in gs.values() if g["type"] == "mesh"}
                    | {g["mesh"] for _, g in statics if g["type"] == "mesh"})

    def assets(prefix, scale):
        return "".join(f'<mesh name="{prefix}{m}" vertex="{_vec({**MESHES, **STATIC_MESHES}[m].ravel())}" '
                       f'scale="{scale} {scale} {scale}"/>'
                       for m in meshes)

    def bodies(prefix, cols, scale):
        s = ""
        for b, gs in objects:
            s += (f'\n    <body name="{prefix}{b}"><freejoint name="{prefix}{b}"/>'
                  + "".join(_geom_xml(n, g, cols[0], scale, prefix) for n, g in gs.items()) + "</body>")
        for p, g in pushers:
            n = prefix + p
            inert = '<inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>'
            s += (f'\n    <body name="{n}x"><joint name="{n}x" type="slide" axis="1 0 0"/>{inert}'
                  f'<body name="{n}y"><joint name="{n}y" type="slide" axis="0 1 0"/>{inert}'
                  f'<body name="{n}z"><joint name="{n}z" type="slide" axis="0 0 1"/>'
                  f'{_geom_xml(p, g, cols[1], scale, prefix)}</body></body></body>')
        return s

    fixed = "".join("\n    " + _geom_xml(n, g, "0.55 0.57 0.62 1", 1.0, "") for n, g in statics)
    tail = "\n  </worldbody>\n  <contact>" + "".join(
        f'\n    <pair name="{a}_{b}" geom1="{a}" geom2="{b}" condim="{cd}" friction="{mu} {mu} {tor} 0.0001 0.0001"/>'
        for a, b, mu, cd, tor in pairs) + "\n  </contact>\n  <actuator>" + "".join(
        f'\n    <position name="{p}_a{ax}" joint="{p}{ax}" kp="{kp}" kv="{kv}"/>' for p, _ in pushers for ax in "xyz") + \
        f"\n  </actuator>\n  {option}\n"
    xml = head + fixed + bodies("", SOLID, 1.0) + tail + f"<asset>{assets('', 1.0)}</asset></mujoco>"
    viz = (head + fixed + bodies("", SHELL, 1.0) + bodies("ghost_", CORE, GHOST_SCALE) + tail
           + f"<asset>{assets('', 1.0)}{assets('ghost_', GHOST_SCALE)}</asset></mujoco>")
    return xml, viz


def track(T, times, points):
    """Piecewise-linear targets (T, B, 3) through points (K, B, 3) at times (K, B)."""
    t = np.arange(T) * CONTROL_DT
    K, B, _ = points.shape
    out = np.zeros((T, B, 3))
    for b in range(B):
        for a in range(3):
            out[:, b, a] = np.interp(t, times[:, b], points[:, b, a])
    return out


def _rng(name, seed=0):
    return np.random.default_rng(zlib.crc32(name.encode()) + seed)


def _floor_pairs(objects, mu=0.6, condim=3, tor=0.005, ground="floor"):
    return [(ground, n, mu, condim, tor) for _, gs in objects for n in gs]


def _touch_pairs(pusher, objects, mu=0.6, condim=3, tor=0.005):
    return [(pusher, n, mu, condim, tor) for _, gs in objects for n in gs]


def _push_path(rng, B, T, rad, top, pr, zmin, kind="push", broadside=0.0, height=None, travel=None):
    """One pusher approaching the origin along a random direction, pushing, holding and retracting."""
    theta = rng.uniform(0, 2 * np.pi, B)
    side = rng.random(B) < broadside                       # along +-x, where a bar or paddle meets the object flat on
    theta = np.where(side, rng.integers(0, 2, B) * np.pi + rng.normal(0, 0.12, B), theta)
    d = np.stack([np.cos(theta), np.sin(theta)], -1)
    perp = np.stack([-d[:, 1], d[:, 0]], -1)
    off = rng.uniform(-0.6, 0.6, B) * 0.6 * rad
    if kind == "strike":
        speed, trav = rng.uniform(0.8, 1.6, B), rng.uniform(0.02, 0.06, B)
    else:
        speed, trav = np.exp(rng.uniform(np.log(0.05), np.log(0.6), B)), rng.uniform(0.10, 0.30, B)
    if travel is not None:
        trav = rng.uniform(travel[0], travel[1], B)
    z = np.maximum(rng.uniform(0.3, 0.9, B) * top, zmin) if height is None else height
    standoff = rad + pr + 0.04
    start = np.concatenate([off[:, None] * perp - standoff * d, z[:, None]], -1)
    end = start + np.concatenate([(standoff + trav)[:, None] * d, np.zeros((B, 1))], -1)
    t1 = (standoff + trav) / speed
    times = np.stack([np.zeros(B), t1, t1 + 0.3, 2 * t1 + 0.3])
    return track(T, times, np.stack([start, end, end, start])), start, d, dict(theta=theta, speed=speed, travel=trav)


def _finish(name, what, xml, viz, q, v, tgt, timestep, obj_bodies, meta, rest=0.6, settle_first=True):
    substeps = int(round(CONTROL_DT / timestep))
    T, B = tgt.shape[:2]
    ctrl = tgt.reshape(T, B, -1)
    if settle_first:
        q, v = settle(xml, q, v, ctrl[0], substeps, seconds=rest)
    return Scene(name, 2, what, xml, viz, q.astype(np.float32), v.astype(np.float32), ctrl.astype(np.float32), substeps,
                 obj_bodies=tuple(obj_bodies), meta=meta)


def _obj_state(B, shape, yaw, xy=None):
    q = np.zeros((B, 7))
    if xy is not None:
        q[:, :2] = xy
    q[:, 2] = SHAPES[shape]["z0"] + 0.002
    q[:, 3:7] = _yaw_quat(yaw)
    return q


def push_scene(name, pusher, shape, kind="push", what="", B=64, seconds=3.0, timestep=0.005, mu=0.6, **kw):
    """One pusher (tip, rod, bar, paddle) and one object (any shape, mesh or compound) on the floor."""
    rng = _rng(name)
    sh, pu = SHAPES[shape], PUSHERS[pusher]
    objects, pushers = [("obj", sh["geoms"])], [(pusher, pu["geom"])]
    xml, viz = build(name, objects, pushers, _floor_pairs(objects, mu) + _touch_pairs(pusher, objects),
                     timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    q = np.zeros((B, 10))
    v = np.zeros((B, 9))
    q[:, :7] = _obj_state(B, shape, rng.uniform(0, 2 * np.pi, B))
    if kind == "drop":
        q[:, 2] = rng.uniform(0.15, 0.40, B) + sh["top"]
        q[:, 3:7] = _rand_quat(rng, B)
        v[:, :3] = rng.normal(0, 0.5, (B, 3))
        v[:, 3:6] = rng.normal(0, 3.0, (B, 3))
        q[:, 7:10] = PARK
        tgt = np.broadcast_to(PARK, (T, B, 3)).copy()
        meta = dict(kind=kind)
    else:
        tgt, start, _, meta = _push_path(rng, B, T, sh["rad"], sh["top"], pu["rad"], pu["zmin"], kind,
                                         broadside=0.6 if pusher in ("bar", "paddle") else 0.0)
        q[:, 7:10] = start
        meta = {k: x.tolist() for k, x in meta.items()}
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None, :], timestep, ["obj"], dict(meta, shape=shape, pusher=pusher),
                   rest=1.0, settle_first=kind != "drop")


def grip_scene(name, pusher, shape, what="", B=64, seconds=3.0, timestep=0.005, mu_pad=1.0, condim=3, tor=0.005,
               mass=None, **kw):
    """Two pushers close on the object along x, lift it, carry it sideways, put it down and open."""
    rng = _rng(name)
    sh, pu = SHAPES[shape], PUSHERS[pusher]
    gs = {n: dict(g, mass=mass if mass is not None else g["mass"]) for n, g in sh["geoms"].items()}
    objects, pushers = [("obj", gs)], [("left", pu["geom"]), ("right", pu["geom"])]
    pairs = _floor_pairs(objects) + _touch_pairs("left", objects, mu_pad, condim, tor) + \
        _touch_pairs("right", objects, mu_pad, condim, tor)
    xml, viz = build(name, objects, pushers, pairs, timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    square = shape in ("cube", "slab", "mcube", "tall")
    yaw = (rng.integers(0, 4, B) * np.pi / 2 if square else 0.0) + rng.uniform(-0.2, 0.2, B)
    if shape in ("ball", "puck", "prism12", "rock"):
        yaw = rng.uniform(0, 2 * np.pi, B)
    hx = sh["hx"] if shape != "slab" else np.where(np.abs(np.sin(yaw)) > 0.7, sh["hy"], sh["hx"])
    if shape == "rock":
        hx = 0.05
    q = np.zeros((B, 13))
    v = np.zeros((B, 12))
    q[:, :7] = _obj_state(B, shape, yaw)
    round_ = shape in ("ball", "puck", "pill", "prism12")
    zg = np.maximum(0.5 * sh["top"] * (rng.uniform(0.9, 1.1, B) if round_ else rng.uniform(0.7, 1.3, B)), pu["zmin"])
    y0 = rng.uniform(-0.3, 0.3, B) * (0.02 if round_ else 0.04)
    open_x = hx + pu["hx"] + 0.03
    shut_x = hx + pu["hx"] - rng.uniform(0.003, 0.008, B)
    lift = rng.uniform(0.05, 0.20, B)
    dy, dx = rng.uniform(-0.10, 0.10, B), rng.uniform(-0.10, 0.10, B)
    times = np.stack([np.full(B, t) for t in (0.0, 0.4, 0.6, 1.2, 1.8, 2.4, 2.7, 3.0)])
    one = np.ones(B)

    def pts(sign):
        P = lambda x, y, z: np.stack([sign * x * one + 0 * y, y, z], -1)
        C = lambda x, cx, y, z: np.stack([cx + sign * x * one, y, z], -1)
        return np.stack([P(open_x, y0, zg), P(shut_x, y0, zg), P(shut_x, y0, zg), C(shut_x, 0 * one, y0 + dy, zg + lift),
                         C(shut_x, dx, y0 + dy, zg + lift), C(shut_x, dx, y0 + dy, zg + 0.004), C(open_x, dx, y0 + dy, zg + 0.004),
                         C(open_x, dx, y0 + dy, zg + 0.004)])

    left, right = track(T, times, pts(-1)), track(T, times, pts(1))
    q[:, 7:10], q[:, 10:13] = left[0], right[0]
    tgt = np.stack([left, right], 2)
    return _finish(name, what, xml, viz, q, v, tgt, timestep, ["obj"], dict(shape=shape, pusher=pusher, lift=lift.tolist()),
                   rest=1.0)


def stack_scene(name, shapes, kind="push", what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """Objects resting on each other (bottom first), pushed by the tip at a random height."""
    rng = _rng(name)
    names = [f"c{i}" for i in range(len(shapes))]
    objects = [(n, {n: SHAPES[s]["geoms"]["obj"]}) for n, s in zip(names, shapes)]
    pairs = _floor_pairs(objects) + [(a, b, 0.6, 3, 0.005) for i, a in enumerate(names) for b in names[i + 1:]] + \
        _touch_pairs("tip", objects)
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], pairs, timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    n = len(shapes)
    q = np.zeros((B, 7 * n + 3))
    v = np.zeros((B, 6 * n + 3))
    z = 0.0
    for i, s in enumerate(shapes):
        lim = 0.25 * min(SHAPES[shapes[max(i - 1, 0)]]["hx"], SHAPES[shapes[max(i - 1, 0)]]["hy"]) if i else 0.0
        q[:, 7 * i:7 * i + 7] = _obj_state(B, s, rng.uniform(0, 2 * np.pi, B), rng.uniform(-lim, lim, (B, 2)))
        q[:, 7 * i + 2] = z + SHAPES[s]["z0"] + 0.001 * (i + 1)
        z += SHAPES[s]["top"]
    tgt, start, _, meta = _push_path(rng, B, T, SHAPES[shapes[0]]["rad"], z, 0.02, 0.012, kind)
    q[:, 7 * n:] = start
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None, :], timestep, names, dict(shapes=list(shapes)), rest=1.0)


def table_scene(name, shape, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """The object lies on a fixed block (top at 0.30 m); the tip pushes it over the edge and it falls to the floor."""
    rng = _rng(name)
    sh = SHAPES[shape]
    objects = [("obj", sh["geoms"])]
    table = geom("box", (0.20, 0.20, 0.15), pos=(0, 0, 0.15))
    pairs = _floor_pairs(objects) + _floor_pairs(objects, ground="table") + _touch_pairs("tip", objects)
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], pairs, statics=[("table", table)], timestep=timestep,
                     **kw)
    T = int(round(seconds / CONTROL_DT))
    q = np.zeros((B, 10))
    v = np.zeros((B, 9))
    xy = rng.uniform(-0.06, 0.06, (B, 2))
    q[:, :7] = _obj_state(B, shape, rng.uniform(0, 2 * np.pi, B), xy)
    q[:, 2] += 0.30
    h = 0.30 + np.maximum(rng.uniform(0.3, 0.9, B) * sh["top"], 0.012)
    tgt, start, _, meta = _push_path(rng, B, T, sh["rad"], sh["top"], 0.02, 0.0, height=h, travel=(0.15, 0.40))
    tgt[..., :2] += xy
    start[:, :2] += xy
    q[:, 7:10] = start
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None, :], timestep, ["obj"], dict(shape=shape), rest=1.0)


def train_scene(name, first, second, what="", B=64, seconds=3.0, timestep=0.005, **kw):
    """The tip pushes one object into a second one."""
    rng = _rng(name)
    A, Bs = SHAPES[first], SHAPES[second]
    objects = [("a", {"a": A["geoms"]["obj"]}), ("b", {"b": Bs["geoms"]["obj"]})]
    pairs = _floor_pairs(objects) + [("a", "b", 0.6, 3, 0.005)] + _touch_pairs("tip", objects)
    xml, viz = build(name, objects, [("tip", PUSHERS["tip"]["geom"])], pairs, timestep=timestep, **kw)
    T = int(round(seconds / CONTROL_DT))
    q = np.zeros((B, 17))
    v = np.zeros((B, 15))
    tgt, start, d, meta = _push_path(rng, B, T, A["rad"], min(A["top"], Bs["top"]), 0.02, 0.012, travel=(0.15, 0.35))
    perp = np.stack([-d[:, 1], d[:, 0]], -1)
    gap = A["rad"] + Bs["rad"] + rng.uniform(0.01, 0.05, B)
    q[:, :7] = _obj_state(B, first, rng.uniform(0, 2 * np.pi, B))
    q[:, 7:14] = _obj_state(B, second, rng.uniform(0, 2 * np.pi, B), gap[:, None] * d + rng.uniform(-0.03, 0.03, (B, 1)) * perp)
    q[:, 14:] = start
    return _finish(name, what, xml, viz, q, v, tgt[:, :, None, :], timestep, ["a", "b"], dict(first=first, second=second),
                   rest=1.0)


LABEL = dict(cube="cube", slab="slab", tall="tall box", ball="ball", puck="upright cylinder", pill="capsule",
             wedge="wedge mesh", tetra="tetrahedron mesh", gem="octahedron mesh", rock="20-vertex rock mesh",
             mcube="cube as a mesh", prism12="12-sided prism mesh", L="L of two boxes", U="U of three boxes",
             dumbbell="dumbbell (two spheres and a capsule)", hammer="hammer (box head, cylinder handle)")
PLABEL = dict(rod="upright capsule", bar="lying capsule", paddle="box paddle", tip="sphere tip", pad="box pads",
              gbar="lying capsules", bigtip="5 cm sphere")


def stage2():
    S = {}

    def add(name, fn, *a, **kw):
        S[name] = lambda: fn(name, *a, **kw)

    for p in ("rod", "bar", "paddle"):
        for s in ("cube", "slab", "pill", "puck"):
            add(f"s2_{p}_{s}", push_scene, p, s, what=f"{PLABEL[p]} pushes a {LABEL[s]}")
    for p, shapes in (("tip", ("cube", "ball", "pill", "puck")), ("pad", ("cube", "ball", "pill", "puck")),
                      ("gbar", ("cube", "puck"))):
        for s in shapes:
            add(f"s2_grip_{p}_{s}", grip_scene, p, s, what=f"two {PLABEL[p]}s squeeze, lift, carry and release a {LABEL[s]}"
                .replace("padss", "pads").replace("capsuless", "capsules"))
    add("s2_grip_tip_cube_condim4", grip_scene, "tip", "cube", condim=4, tor=0.02,
        what="two sphere tips lift a cube, torsional friction at the tips (condim 4)")
    add("s2_grip_pad_cube_elliptic", grip_scene, "pad", "cube", cone="elliptic", what="two box pads lift a cube, elliptic cone")
    add("s2_grip_pad_cube_light", grip_scene, "pad", "cube", mass=0.05, what="two box pads lift a cube of 0.05 kg")
    add("s2_grip_pad_slab", grip_scene, "pad", "slab", what="two box pads lift a slab")
    add("s2_stack2_push", stack_scene, ("cube", "cube"), what="two stacked cubes pushed by the tip at a random height")
    add("s2_stack3_push", stack_scene, ("cube", "cube", "cube"), what="three stacked cubes pushed at a random height")
    add("s2_stack3_strike", stack_scene, ("cube", "cube", "cube"), kind="strike", what="three stacked cubes struck by the tip")
    add("s2_slab_ball_push", stack_scene, ("slab", "ball"), what="a ball resting on a slab, the slab pushed")
    add("s2_slab_cube_push", stack_scene, ("slab", "cube"), what="a cube resting on a slab, pushed at a random height")
    for s in ("cube", "pill", "ball", "puck", "rock"):
        add(f"s2_table_{s}", table_scene, s, what=f"{LABEL[s]} pushed off a fixed block, falls to the floor")
    for s in MESHES:
        add(f"s2_mesh_push_{s}", push_scene, "tip", s, what=f"sphere tip pushes a {LABEL[s]}")
        add(f"s2_mesh_drop_{s}", push_scene, "tip", s, kind="drop", what=f"{LABEL[s]} dropped from a random pose")
    add("s2_mesh_paddle_rock", push_scene, "paddle", "rock", what="box paddle pushes the rock mesh")
    add("s2_mesh_rod_wedge", push_scene, "rod", "wedge", what="upright capsule pushes the wedge mesh")
    add("s2_grip_pad_mcube", grip_scene, "pad", "mcube", what="two box pads lift the mesh cube")
    add("s2_grip_pad_rock", grip_scene, "pad", "rock", what="two box pads lift the rock mesh")
    add("s2_grip_tip_prism12", grip_scene, "tip", "prism12", what="two sphere tips lift the 12-sided prism")
    add("s2_stack_mcube", stack_scene, ("mcube", "mcube"), what="two stacked mesh cubes pushed at a random height")
    add("s2_stack_cube_mcube", stack_scene, ("cube", "mcube"), what="a mesh cube on a box cube, pushed at a random height")
    add("s2_paddle_mcube", push_scene, "paddle", "mcube", what="box paddle pushes the mesh cube")
    for s in ("L", "U", "dumbbell", "hammer"):
        add(f"s2_comp_push_{s}", push_scene, "tip", s, what=f"sphere tip pushes a {LABEL[s]}")
        add(f"s2_comp_drop_{s}", push_scene, "tip", s, kind="drop", what=f"{LABEL[s]} dropped from a random pose")
    add("s2_comp_bigtip_U", push_scene, "bigtip", "U", what="5 cm sphere pushes into the U (several pieces touched at once)")
    for a, b in (("cube", "cube"), ("cube", "pill"), ("cube", "ball"), ("rock", "rock"), ("puck", "cube")):
        add(f"s2_train_{a}_{b}", train_scene, a, b, what=f"the tip pushes a {LABEL[a]} into a {LABEL[b]}")
    return S
