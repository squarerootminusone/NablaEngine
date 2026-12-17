"""Stage 90 (engine capacity tests, not a tracker step): a flat board dropped onto a bed of n x n static spheres (1 cm,
2.4 cm apart), then pressed and dragged by the stage-1 sphere tip. At rest every sphere touches the board: n^2
contacts in one world (elliptic cone, condim 3: 3 rows each). s90_nails14 (196 contacts) fits today's 255; s90_nails17
(289) needs NablaEngine feat/contacts-512 (forest_engine.con512)."""
import zlib

import numpy as np

from .scenes import CONTROL_DT, CORE, GHOST_SCALE, HEAD, SHELL, SOLID, Scene, _rand_quat

R_NAIL, PITCH, THICK, MASS = 0.01, 0.024, 0.01, 2.0


def _bodies(prefix, half, tip_r, rgba_obj, rgba_tip, scale=1.0):
    g = (lambda n: f'name="{prefix}{n}"')
    return f"""
    <body {g('obj')} pos="0 0 0"><freejoint {g('obj')}/>
      <geom {g('obj')} type="box" size="{scale * half:.6g} {scale * half:.6g} {scale * THICK:.6g}" mass="{MASS}" rgba="{rgba_obj}"/></body>
    <body {g('px')} pos="0 0 0"><joint {g('px')} type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <body {g('py')}><joint {g('py')} type="slide" axis="0 1 0"/>
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body {g('pz')}><joint {g('pz')} type="slide" axis="0 0 1"/>
          <geom {g('tip')} type="sphere" size="{scale * tip_r:.6g}" mass="0.3" rgba="{rgba_tip}"/></body></body></body>"""


def nails_model(n, tip_r=0.02, kp=5000.0, kv=100.0, mu=0.6, cone="elliptic"):
    half = 0.5 * n * PITCH
    head = HEAD.format(name=f"nails{n}", timestep=0.002, cone=cone, iterations=10)
    c0 = -0.5 * (n - 1) * PITCH
    nails = "".join(f'\n    <geom name="nail{i}_{j}" type="sphere" size="{R_NAIL}" pos="{c0 + i * PITCH:.6g} {c0 + j * PITCH:.6g} '
                    f'{R_NAIL}" rgba="0.55 0.57 0.6 1"/>' for i in range(n) for j in range(n))
    pairs = "".join(f'\n    <pair geom1="nail{i}_{j}" geom2="obj" condim="3" friction="{mu} {mu} 0.005 0.0001 0.0001"/>'
                    for i in range(n) for j in range(n))
    tail = f"""
  </worldbody>
  <contact>
    <pair name="floor_obj" geom1="floor" geom2="obj" condim="3" friction="{mu} {mu} 0.005 0.0001 0.0001"/>
    <pair name="tip_obj" geom1="tip" geom2="obj" condim="3" friction="{mu} {mu} 0.005 0.0001 0.0001"/>{pairs}
  </contact>
  <actuator>
    <position name="ax" joint="px" kp="{kp}" kv="{kv}"/>
    <position name="ay" joint="py" kp="{kp}" kv="{kv}"/>
    <position name="az" joint="pz" kp="{kp}" kv="{kv}"/>
  </actuator>
</mujoco>"""
    xml = head + nails + _bodies("", half, tip_r, *SOLID) + tail
    viz = (head + nails + _bodies("", half, tip_r, *SHELL) + _bodies("ghost_", half, tip_r, *CORE, scale=GHOST_SCALE)
           + tail)
    return xml, viz, half


def nails_scene(name, n, B=64, seconds=2.0, tip_r=0.02, cone="elliptic", wide_rows=False):
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    xml, viz, half = nails_model(n, tip_r, cone=cone)
    substeps = int(round(CONTROL_DT / 0.002))
    T = int(round(seconds / CONTROL_DT))
    top = 2 * R_NAIL + THICK   # the board's centre height when it rests on the nails
    q, v = np.zeros((B, 10)), np.zeros((B, 9))
    q[:, 0:2] = rng.uniform(-0.3, 0.3, (B, 2)) * PITCH
    q[:, 2] = top + rng.uniform(0.01, 0.04, B)
    tilt = rng.uniform(0, np.radians(8), B)   # a random axis in the plane, up to 8 degrees
    ax = rng.normal(size=(B, 2))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    q[:, 3] = np.cos(tilt / 2)
    q[:, 4:6] = ax * np.sin(tilt / 2)[:, None]
    v[:, :3] = rng.normal(0, 0.1, (B, 3))
    v[:, 3:6] = rng.normal(0, 0.5, (B, 3))
    # the tip: parked above the board, comes down onto it near the centre at 0.6 s and drags it 6 to 12 cm
    t = np.arange(T)[:, None] * CONTROL_DT
    off = rng.uniform(-0.5, 0.5, (B, 2)) * half
    th = rng.uniform(0, 2 * np.pi, B)
    d = np.stack([np.cos(th), np.sin(th)], -1)
    travel = rng.uniform(0.06, 0.12, B)
    zup, zdn = top + THICK + tip_r + 0.06, top + THICK + tip_r - 0.004
    s = np.clip((t - 0.8) / 1.0, 0, 1) * travel
    z = np.broadcast_to(np.where(t < 0.4, zup, np.where(t < 0.6, zup + (zdn - zup) * (t - 0.4) / 0.2, zdn)), (T, B))
    tgt = np.concatenate([off[None] + s[..., None] * d[None], z[..., None]], -1)
    q[:, 7:9], q[:, 9] = off, zup
    mc = int(min(511, max(64, n * n + 32)))
    meta = dict(kind="nails", n=n, max_contacts=mc, contacts_at_rest=n * n, cone=cone)
    rows = (3 if cone == "elliptic" else 4) * mc + 64   # (condim 3: 3 rows a contact elliptic, 4 pyramidal; 64 dof rows)
    if wide_rows:   # every contact's rows, above today's 1023: NablaEngine feat/rows-4095 (forest_engine.rows4095)
        meta["max_rows"] = int(min(4095, rows))
    return Scene(name, 90, f"a {2 * half:.2f} m board, 2 kg, dropped onto {n} x {n} static spheres, then pressed and "
                 "dragged by a sphere tip", xml, viz, q.astype(np.float32), v.astype(np.float32),
                 tgt.astype(np.float32), substeps, meta=meta)


def stage90():
    S = {f"s90_nails{n}": (lambda n=n: nails_scene(f"s90_nails{n}", n)) for n in (14, 17)}

    def wide():   # s90_nails14 (the same worlds) in a 384-contact build: con512's path, for bitwise and speed checks
        import dataclasses
        sc = nails_scene("s90_nails14", 14)
        return dataclasses.replace(sc, name="s90_nails14b", meta=dict(sc.meta, max_contacts=384))
    S["s90_nails14b"] = wide

    def wide_rows():   # s90_nails14b (the same worlds, 384 contacts) with 1100 rows: rows4095's streamed line search
        import dataclasses
        sc = nails_scene("s90_nails14", 14)
        return dataclasses.replace(sc, name="s90_nails14w", meta=dict(sc.meta, max_contacts=384, max_rows=1100))
    S["s90_nails14w"] = wide_rows
    # more than 1023 constraint rows (feat/rows-4095): 289 contacts at 4 rows each (pyramidal), 361 at 3 (elliptic)
    S["s90_nails17p"] = lambda: nails_scene("s90_nails17p", 17, cone="pyramidal", wide_rows=True)
    S["s90_nails19"] = lambda: nails_scene("s90_nails19", 19, wide_rows=True)
    return S
