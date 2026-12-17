"""Scenario ladder for validating object contacts in NablaEngine against MuJoCo.

A scene is one MuJoCo model plus B worlds (initial states and open-loop control sequences) that vary what the model
cannot: where and how fast the object is pushed, its start pose and velocity. Material and shape variants are separate
scenes, because the engine compiles one model per process.

Stage 1: one free object on a flat floor, touched by a sphere tip on three slides (a single contact point between
pusher and object).
"""
import os
from dataclasses import dataclass, field

import numpy as np

CONTROL_DT = 0.02  # 50 Hz control, as the tracking tasks


@dataclass
class Scene:
    name: str
    stage: int
    what: str
    xml: str            # the physics model
    viz_xml: str        # the same scene plus a translucent second copy of every moving body (prefix "ghost_")
    qpos0: np.ndarray   # (B, nq) float32
    qvel0: np.ndarray   # (B, nv) float32
    ctrl: np.ndarray    # (T, B, nu) float32
    substeps: int
    obj_bodies: tuple = ("obj",)
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------------------------
# Stage 1 model: floor, one object, a sphere tip on x / y / z slides with position servos.

OBJECTS = {
    # name: (geom type, size, extra attributes, half height at rest, bounding radius in the floor plane,
    #        lateral half width, mass)
    "cube": ("box", (0.05, 0.05, 0.05), "", 0.05, 0.0707, 0.05, 0.5),
    "slab": ("box", (0.10, 0.07, 0.02), "", 0.02, 0.122, 0.07, 0.5),
    "tall": ("box", (0.04, 0.04, 0.12), "", 0.12, 0.0566, 0.04, 0.5),
    "ball": ("sphere", (0.05,), "", 0.05, 0.05, 0.05, 0.3),
    "puck": ("cylinder", (0.06, 0.03), "", 0.03, 0.06, 0.06, 0.4),
    "pill": ("capsule", (0.03, 0.06), 'euler="90 0 0"', 0.03, 0.09, 0.03, 0.3),
    "egg": ("ellipsoid", (0.06, 0.04, 0.03), "", 0.03, 0.06, 0.04, 0.3),
    "largebox": ("box", (0.165, 0.17, 0.18), "", 0.18, 0.237, 0.165, 2.0),
}

GHOST_SCALE = 0.93   # the engine's copy is drawn slightly smaller, as a solid core inside MuJoCo's translucent shell


def _geom(obj, scale=1.0):
    typ, size, extra = OBJECTS[obj][:3]
    return f'type="{typ}" size="{" ".join(f"{scale * x:.6g}" for x in size)}" {extra}'


def _bodies(prefix, obj, mass, tip_r, rgba_obj, rgba_tip, scale=1.0):
    g = (lambda n: f'name="{prefix}{n}"')
    return f"""
    <body {g('obj')} pos="0 0 0"><freejoint {g('obj')}/>
      <geom {g('obj')} {_geom(obj, scale)} mass="{mass}" rgba="{rgba_obj}"/></body>
    <body {g('px')} pos="0 0 0"><joint {g('px')} type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <body {g('py')}><joint {g('py')} type="slide" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body {g('pz')}><joint {g('pz')} type="slide" axis="0 0 1"/>
          <geom {g('tip')} type="sphere" size="{scale * tip_r:.6g}" mass="0.3" rgba="{rgba_tip}"/></body></body></body>"""


HEAD = """<mujoco model="{name}">
  <option timestep="{timestep}" integrator="implicitfast" cone="{cone}" iterations="{iterations}" ls_iterations="20"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.42 0.42 0.42" specular="0 0 0"/></visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.97 0.975 0.985" rgb2="0.90 0.915 0.94" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.82 0.85" rgb2="0.70 0.72 0.76"
    width="256" height="256"/><material name="grid" texture="grid" texrepeat="20 20" reflectance="0"/></asset>
  <worldbody>
    <light pos="0.5 -0.5 2.5" dir="-0.2 0.2 -1" diffuse="0.28 0.28 0.28" specular="0 0 0"/>
    <geom name="floor" type="plane" size="5 5 0.05" material="grid"/>"""

SOLID = ("0.88 0.48 0.16 1", "0.05 0.31 0.54 1")            # physics model colours
SHELL = ("0.88 0.48 0.16 0.38", "0.05 0.31 0.54 0.38")      # MuJoCo's state in the viz model
CORE = ("0.12 0.62 0.33 1", "0.12 0.62 0.33 1")             # the engine's state in the viz model


def push_model(obj="cube", mass=None, mu_floor=0.6, mu_tip=0.6, cone="pyramidal", condim_floor=3, timestep=0.005,
               iterations=10, tip_r=0.02, kp=5000.0, kv=100.0, torsional=0.005):
    mass = OBJECTS[obj][6] if mass is None else mass
    head = HEAD.format(name=f"push_{obj}", timestep=timestep, cone=cone, iterations=iterations)
    tail = f"""
  </worldbody>
  <contact>
    <pair name="floor_obj" geom1="floor" geom2="obj" condim="{condim_floor}"
      friction="{mu_floor} {mu_floor} {torsional} 0.0001 0.0001"/>
    <pair name="tip_obj" geom1="tip" geom2="obj" condim="3" friction="{mu_tip} {mu_tip} 0.005 0.0001 0.0001"/>
  </contact>
  <actuator>
    <position name="ax" joint="px" kp="{kp}" kv="{kv}"/>
    <position name="ay" joint="py" kp="{kp}" kv="{kv}"/>
    <position name="az" joint="pz" kp="{kp}" kv="{kv}"/>
  </actuator>
</mujoco>"""
    xml = head + _bodies("", obj, mass, tip_r, *SOLID) + tail
    viz = head + _bodies("", obj, mass, tip_r, *SHELL) + _bodies("ghost_", obj, mass, tip_r, *CORE, scale=GHOST_SCALE) + tail
    return xml, viz


def settle(xml, q, v, ctrl, substeps, seconds=0.5):
    """Advance every world with constant controls until it rests (float64 MuJoCo); returns the settled states."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    q, v = q.copy(), v.copy()
    for b in range(len(q)):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[b], v[b], ctrl[b]
        for _ in range(int(round(seconds / m.opt.timestep))):
            mujoco.mj_step(m, d)
        q[b], v[b] = d.qpos, d.qvel
    return q, v


def _yaw_quat(psi):
    return np.stack([np.cos(psi / 2), 0 * psi, 0 * psi, np.sin(psi / 2)], -1)


def _rand_quat(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _path(rng, B, T, obj, kind, tip_r):
    """Tip targets (T, B, 3) and the tip start (B, 3) for push / strike worlds."""
    hz, rad, half_w = OBJECTS[obj][3:6]
    theta = rng.uniform(0, 2 * np.pi, B)
    d = np.stack([np.cos(theta), np.sin(theta)], -1)
    perp = np.stack([-d[:, 1], d[:, 0]], -1)
    off = rng.uniform(-0.7, 0.7, B) * half_w
    if kind == "strike":
        speed, travel = rng.uniform(0.8, 1.6, B), rng.uniform(0.02, 0.06, B)
    else:
        speed, travel = np.exp(rng.uniform(np.log(0.05), np.log(0.6), B)), rng.uniform(0.10, 0.30, B)
    hfrac = rng.uniform(0.25, 0.9, B)
    height = np.maximum(hfrac * 2 * hz, 0.4 * tip_r) if obj not in ("ball", "puck", "pill", "egg") else \
        np.clip(hfrac * 2 * hz, 0.3 * hz, 1.7 * hz)
    standoff = rad + tip_r + 0.04
    start = off[:, None] * perp - standoff * d
    length = standoff + travel
    t = np.arange(T)[:, None] * CONTROL_DT
    t_push = length / speed
    hold = 0.3
    s = np.where(t < t_push, speed * t, np.where(t < t_push + hold, length, np.maximum(length - speed * (t - t_push - hold), 0)))
    xy = start[None] + s[..., None] * d[None]
    z = np.broadcast_to(height[None, :, None], (T, B, 1))
    tgt = np.concatenate([xy, z], -1)
    start3 = np.concatenate([start, height[:, None]], -1)
    return tgt, start3, dict(theta=theta, offset=off, speed=speed, travel=travel, height=height)


def push_scene(name, kind, obj="cube", B=64, seconds=3.0, seed=0, what="", **model_kw):
    """kind: push (slow push, hold, retract), strike (fast hit, then the object slides free), slide (the object starts
    with a velocity, no pusher), drop (the object falls from a random pose)."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(name.encode()) + seed)
    timestep = model_kw.get("timestep", 0.005)
    substeps = int(round(CONTROL_DT / timestep))
    tip_r = model_kw.setdefault("tip_r", 0.05 if obj == "largebox" else 0.02)
    xml, viz = push_model(obj, **model_kw)
    hz = OBJECTS[obj][3]
    T = int(round(seconds / CONTROL_DT))
    q = np.zeros((B, 10))
    v = np.zeros((B, 9))
    q[:, 2] = hz
    q[:, 3:7] = _yaw_quat(rng.uniform(0, 2 * np.pi, B))
    meta = dict(kind=kind, obj=obj, **{k: (float(x) if isinstance(x, (int, float)) else x) for k, x in model_kw.items()})
    park = np.array([3.0, 3.0, 0.5])
    if kind in ("push", "strike"):
        tgt, start, par = _path(rng, B, T, obj, kind, tip_r)
        q[:, 7:10] = start
        meta.update({k: x.tolist() for k, x in par.items()})
    else:
        q[:, 7:10] = park
        tgt = np.broadcast_to(park, (T, B, 3)).copy()
    if kind == "drop":
        q[:, 2] = rng.uniform(0.15, 0.40, B) + hz
        q[:, 3:7] = _rand_quat(rng, B)
        v[:, :3] = rng.normal(0, 0.5, (B, 3))
        v[:, 3:6] = rng.normal(0, 3.0, (B, 3))
    else:
        # Let the object and the tip come to rest first. An object placed at exactly zero distance from the floor is
        # a knife edge: whether its corners count as touching in the first substep depends on the last bit.
        q, v = settle(xml, q, v, tgt[0], substeps)
        if kind == "slide":
            th = rng.uniform(0, 2 * np.pi, B)
            sp = rng.uniform(0.4, 2.0, B)
            v[:, 0], v[:, 1] = sp * np.cos(th), sp * np.sin(th)
            v[:, 5] = rng.normal(0, 4.0, B)
        elif kind not in ("push", "strike"):
            raise ValueError(kind)
    return Scene(name, 1, what, xml, viz, q.astype(np.float32), v.astype(np.float32), tgt.astype(np.float32),
                 substeps, meta=meta)


def stage1():
    S = {}

    def add(name, kind, obj, what, **kw):
        S[name] = lambda: push_scene(name, kind, obj, what=what, **kw)

    for obj, label in (("cube", "10 cm cube"), ("slab", "flat slab"), ("tall", "tall box"), ("ball", "ball"),
                       ("puck", "upright cylinder"), ("pill", "capsule lying on its side"), ("egg", "ellipsoid"),
                       ("largebox", "0.33 m box, 2 kg (OMOMO largebox size)")):
        add(f"s1_push_{obj}", "push", obj, f"sphere tip pushes a {label}, holds, retracts")
        add(f"s1_drop_{obj}", "drop", obj, f"{label} dropped from a random pose")
    for obj, label in (("cube", "cube"), ("ball", "ball"), ("puck", "cylinder"), ("slab", "slab")):
        add(f"s1_strike_{obj}", "strike", obj, f"tip hits a {label} at 0.8 to 1.6 m/s, object slides free")
        add(f"s1_slide_{obj}", "slide", obj, f"{label} starts at 0.4 to 2 m/s with spin, friction stops it")
    add("s1_push_cube_mu03", "push", "cube", "cube, floor friction 0.3", mu_floor=0.3)
    add("s1_push_cube_mu10", "push", "cube", "cube, floor friction 1.0", mu_floor=1.0)
    add("s1_push_cube_tipmu02", "push", "cube", "cube, slippery tip (friction 0.2)", mu_tip=0.2)
    add("s1_push_cube_light", "push", "cube", "cube of 0.05 kg", mass=0.05)
    add("s1_push_cube_heavy", "push", "cube", "cube of 5 kg", mass=5.0)
    add("s1_push_cube_elliptic", "push", "cube", "cube, elliptic friction cone", cone="elliptic")
    add("s1_push_cube_condim4", "push", "cube", "cube, torsional floor friction (condim 4)", condim_floor=4,
        torsional=0.02)
    add("s1_push_cube_dt2ms", "push", "cube", "cube, 2 ms timestep", timestep=0.002)
    add("s1_push_tall_mu10", "push", "tall", "tall box on a grippy floor (tips over)", mu_floor=1.0)
    return S


def registry():
    R = {}
    R.update(stage1())
    try:
        from . import scenes2
        R.update(scenes2.stage2())
    except ImportError:
        pass
    try:
        from . import scenes3
        R.update(scenes3.stage3())
    except ImportError:
        pass
    try:
        from . import scenes4
        R.update(scenes4.stage4())
    except ImportError:
        pass
    try:
        from . import scenes5
        R.update(scenes5.stage5())
    except ImportError:
        pass
    try:
        from . import scenes6
        R.update(scenes6.stage6())
    except ImportError:
        pass
    try:
        from . import scenes7
        R.update(scenes7.stage7())
    except ImportError:
        pass
    try:
        from . import scenes8
        R.update(scenes8.stage8())
    except ImportError:
        pass
    try:
        from . import scenes9
        R.update(scenes9.stage9())
    except ImportError:
        pass
    try:
        from . import scenes10
        R.update(scenes10.stage10())
    except ImportError:
        pass
    try:
        from . import scenes11
        R.update(scenes11.stage11())
    except ImportError:
        pass
    try:
        from . import scenes12
        R.update(scenes12.stage12())
    except ImportError:
        pass
    try:
        from . import scenes13
        R.update(scenes13.stage13())
    except ImportError:
        pass
    try:
        from . import scenes14
        R.update(scenes14.stage14())
    except ImportError:
        pass
    try:
        from . import scenes15
        R.update(scenes15.stage15())
        R.update(scenes15.stage16())
    except ImportError:
        pass
    try:
        from . import scenes17
        R.update(scenes17.stage17())
    except ImportError:
        pass
    try:
        from . import scenes18
        R.update(scenes18.stage18())
    except ImportError:
        pass
    try:
        from . import scenes19
        R.update(scenes19.stage19())
    except ImportError:
        pass
    try:
        from . import scenes20
        R.update(scenes20.stage20())
    except ImportError:
        pass
    try:
        from . import scenes21
        R.update(scenes21.stage21())
    except ImportError:
        pass
    try:
        from . import scenes22
        R.update(scenes22.stage22())
    except ImportError:
        pass
    try:
        from . import scenes23
        R.update(scenes23.stage23())
    except ImportError:
        pass
    try:
        from . import scenes24
        R.update(scenes24.stage24())
    except ImportError:
        pass
    try:
        from . import scenes25
        R.update(scenes25.stage25())
    except ImportError:
        pass
    try:
        from . import scenes26
        R.update(scenes26.stage26())
    except ImportError:
        pass
    try:
        from . import scenes27
        R.update(scenes27.stage27())
    except ImportError:
        pass
    try:
        from . import scenes28
        R.update(scenes28.stage28())
    except ImportError:
        pass
    try:
        from . import scenes29
        R.update(scenes29.stage29())
    except ImportError:
        pass
    try:
        from . import scenes30
        R.update(scenes30.stage30())
    except ImportError:
        pass
    try:
        from . import scenes31
        R.update(scenes31.stage31())
    except ImportError:
        pass
    try:
        from . import scenes32
        R.update(scenes32.stage32())
    except ImportError:
        pass
    try:
        from . import scenes33
        R.update(scenes33.stage33())
    except ImportError:
        pass
    try:
        from . import scenes34
        R.update(scenes34.stage34())
    except ImportError:
        pass
    try:
        from . import scenes35
        R.update(scenes35.stage35())
    except ImportError:
        pass
    try:
        from . import scenes36
        R.update(scenes36.stage36())
    except ImportError:
        pass
    try:
        from . import scenes37
        R.update(scenes37.stage37())
    except ImportError:
        pass
    try:
        from . import scenes38
        R.update(scenes38.stage38())
    except ImportError:
        pass
    from . import scenes39
    R.update(scenes39.stage39())
    from . import scenes40
    R.update(scenes40.stage40())
    from . import scenes41
    R.update(scenes41.stage41())
    from . import scenes42
    R.update(scenes42.stage42())
    from . import scenes43
    R.update(scenes43.stage43())
    from . import scenes44
    R.update(scenes44.stage44())
    from . import scenes45
    R.update(scenes45.stage45())
    from . import scenes46
    R.update(scenes46.stage46())
    from . import scenes90   # (engine capacity tests, not a tracker step)
    R.update(scenes90.stage90())
    return R


def get(name):
    sc = registry()[name]()
    if os.environ.get("HOI_CONTACT", "F0") != "F0":   # a contact-stiffness variant (hoi.contactvar), both simulators
        import dataclasses
        from hoi import contactvar
        v = os.environ["HOI_CONTACT"]
        sc = dataclasses.replace(sc, xml=contactvar.apply(sc.xml, v), viz_xml=contactvar.apply(sc.viz_xml, v, need_pairs=False),
                                 substeps=sc.substeps * contactvar.mult(v), meta=dict(sc.meta, contact=v))
    if os.environ.get("HOI_WORLDS"):   # the first n worlds only (a scene too slow for one debug job in full)
        import dataclasses
        n = int(os.environ["HOI_WORLDS"])
        sc = dataclasses.replace(sc, qpos0=sc.qpos0[:n], qvel0=sc.qvel0[:n], ctrl=sc.ctrl[:, :n])
    return sc


def names(stage=None):
    R = registry()
    if stage is None:
        return list(R)
    return [n for n in R if n.startswith(f"s{stage}_")]
