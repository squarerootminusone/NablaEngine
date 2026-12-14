"""Step 31: cylinders and ellipsoids on heightfields (candidate patch 0016: the native heightfield takes them, each
prism under the shape by MuJoCo C's GJK and EPA with its cylinder and ellipsoid supports). Shapes dropped onto step
27's 1.2 x 1.2 m of bumps as in step 29, each world its own random start, 2 s of 100 control steps of 10 substeps:

  cylinders   6 cylinders (radius 1.5 to 3 cm, half length 1.5 to 4 cm);
  ellipsoids  6 ellipsoids (semi-axes 1.5 to 3.5 cm, each its own);
  all         3 of each: box, sphere, capsule, cylinder and ellipsoid (15 shapes, landing on one another too);
  rough       4 cylinders and 4 ellipsoids on step 27's steeper bumps (1 to 8 cm); 128 contacts a world (MuJoCo's peak
              116): with 255 the build does not launch ("k_substep launch: invalid argument", as step 28's Shadow).
"""
import mujoco
import numpy as np

from .scenes import Scene
from .scenes3 import convert, viz
from .scenes27 import N, SIZE, add_hfield, heights


def drop(name, counts, spread=0.3, lo=0.01, hi=0.04, sig=(0.1, 0.3), B=16, T=100, seed=31, what="", mc=255):
    r = np.random.default_rng(seed)
    bodies, k = [], 0
    for kind, cnt in counts:
        for _ in range(cnt):
            sz = r.uniform(0.015, 0.03)
            if kind == "box":
                hs = r.uniform(0.015, 0.035, 3)
                g = f'<geom name="s{k}" type="box" size="{hs[0]:.4f} {hs[1]:.4f} {hs[2]:.4f}"'
            elif kind == "sphere":
                g = f'<geom name="s{k}" type="sphere" size="{sz:.4f}"'
            elif kind == "capsule":
                g = f'<geom name="s{k}" type="capsule" size="{sz:.4f} {r.uniform(0.02, 0.04):.4f}"'
            elif kind == "cylinder":
                g = f'<geom name="s{k}" type="cylinder" size="{sz:.4f} {r.uniform(0.015, 0.04):.4f}"'
            else:
                a = r.uniform(0.015, 0.035, 3)
                g = f'<geom name="s{k}" type="ellipsoid" size="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f}"'
            bodies.append(f'<body name="obj{k}"><freejoint name="obj{k}"/>{g} density="800" friction="0.8 0.01 0.0001" '
                          'rgba="0.2 0.5 0.85 1"/></body>')
            k += 1
    xml = ('<mujoco><option timestep="0.002"/><worldbody><light pos="0 0 3"/>'
           '<geom name="floor" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"/>' + "".join(bodies) + '</worldbody></mujoco>')
    xml, notes = convert(xml)
    xml, shapes = add_hfield(xml, heights(seed, lo, hi, sig), lo, hi)
    m = mujoco.MjModel.from_xml_string(xml)
    q = np.tile(m.qpos0, (B, 1))
    rad = [float(m.geom_rbound[m.geom(f"s{j}").id]) for j in range(k)]
    for b in range(B):
        put = []   # (centre, bounding radius) placed so far: the shapes start 5 mm apart
        for j in range(k):
            a = m.jnt_qposadr[m.joint(f"obj{j}").id]
            for _ in range(500):
                c = np.array((r.uniform(-spread, spread), r.uniform(-spread, spread), hi + rad[j] + r.uniform(0.03, 0.2)))
                if all(np.linalg.norm(c - c2) > rad[j] + r2 + 0.005 for c2, r2 in put):
                    break
            else:
                raise RuntimeError(f"{name}: no room for shape {j}")
            put.append((c, rad[j]))
            q[b, a:a + 3] = c
            v = r.normal(size=4)
            q[b, a + 3:a + 7] = v / np.linalg.norm(v)
    meta = dict(hfield=dict(geom="hf", geoms=shapes, mode="native"), max_contacts=mc, notes=notes,
                terrain=dict(heightfield=f"{N} x {N}, {2 * SIZE:g} x {2 * SIZE:g} m, {100 * lo:g} to {100 * hi:g} cm"))
    return Scene(name, 31, what, xml, viz(xml), q.astype(np.float32), np.zeros((B, m.nv), np.float32),
                 np.zeros((T, B, 0), np.float32), 10, obj_bodies=tuple(f"obj{j}" for j in range(k)), meta=meta)


def stage31():
    S = {}
    spec = (
        ("s31_hf_drop_cylinders", (("cylinder", 6),), {}, "6 cylinders dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s31_hf_drop_ellipsoids", (("ellipsoid", 6),), {}, "6 ellipsoids dropped onto smooth bumps 1 to 4 cm high"),
        ("s31_hf_drop_all", tuple((k, 3) for k in ("box", "sphere", "capsule", "cylinder", "ellipsoid")), dict(spread=0.25),
         "3 each of boxes, spheres, capsules, cylinders and ellipsoids dropped onto the bumps: they land on one another too"),
        ("s31_hf_rough", (("cylinder", 4), ("ellipsoid", 4)), dict(hi=0.08, sig=(0.05, 0.15), mc=128),
         "4 cylinders and 4 ellipsoids dropped onto steeper, narrower bumps 1 to 8 cm high"),
    )
    for n, counts, kw, what in spec:
        S[n] = (lambda n=n, counts=counts, kw=kw, what=what: drop(n, counts, what=what, **kw))
    return S
