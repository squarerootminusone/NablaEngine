"""Step 29: boxes on heightfields (candidate patch 0013: the native heightfield takes boxes, each prism under a box by
MuJoCo C's GJK and EPA). Shapes dropped onto step 27's 1.2 x 1.2 m of bumps, each world its own random start, 2 s of 100
control steps of 10 substeps:

  boxes      6 boxes (half sizes 1.5 to 3.5 cm, each side its own);
  mixed      4 boxes, 4 spheres, 4 capsules;
  pile       8 boxes and 4 spheres from 0.4 x 0.4 m (10 boxes reached 237 contacts in a world, near the 255): they land on one another as well (box against box by the engine's
             native CCD);
  rough      6 boxes on step 27's steeper bumps (1 to 8 cm);

(The G1's clip objects are convex meshes, not boxes, and the G1 has no box geoms: mesh against a native heightfield
is not in 0013.)
"""
import mujoco
import numpy as np

from .scenes import Scene
from .scenes3 import convert, viz
from .scenes27 import N, SIZE, add_hfield, heights


def drop(name, n_box, n_sph, n_cap, spread=0.3, lo=0.01, hi=0.04, sig=(0.1, 0.3), B=16, T=100, seed=29, what=""):
    r = np.random.default_rng(seed)
    bodies, k = [], 0
    for kind, cnt in (("box", n_box), ("sphere", n_sph), ("capsule", n_cap)):
        for _ in range(cnt):
            sz = r.uniform(0.015, 0.03)
            if kind == "box":
                hs = r.uniform(0.015, 0.035, 3)
                g = f'<geom name="s{k}" type="box" size="{hs[0]:.4f} {hs[1]:.4f} {hs[2]:.4f}"'
            elif kind == "sphere":
                g = f'<geom name="s{k}" type="sphere" size="{sz:.4f}"'
            else:
                g = f'<geom name="s{k}" type="capsule" size="{sz:.4f} {r.uniform(0.02, 0.04):.4f}"'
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
    meta = dict(hfield=dict(geom="hf", geoms=shapes, mode="native"), max_contacts=255, notes=notes,
                terrain=dict(heightfield=f"{N} x {N}, {2 * SIZE:g} x {2 * SIZE:g} m, {100 * lo:g} to {100 * hi:g} cm"))
    return Scene(name, 29, what, xml, viz(xml), q.astype(np.float32), np.zeros((B, m.nv), np.float32),
                 np.zeros((T, B, 0), np.float32), 10, obj_bodies=tuple(f"obj{j}" for j in range(k)), meta=meta)


def stage29():
    S = {}
    spec = (
        ("s29_hf_drop_boxes", 6, 0, 0, {}, "6 boxes dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s29_hf_drop_mixed", 4, 4, 4, {}, "4 boxes, 4 spheres and 4 capsules dropped onto bumps 1 to 4 cm high"),
        ("s29_hf_box_pile", 8, 4, 0, dict(spread=0.2), "8 boxes and 4 spheres dropped from a 40 cm square onto the "
                                                        "bumps: they land on one another as well"),
        ("s29_hf_rough_boxes", 6, 0, 0, dict(hi=0.08, sig=(0.05, 0.15)),
         "6 boxes dropped onto steeper, narrower bumps 1 to 8 cm high"),
    )
    for n, nb, ns, nc, kw, what in spec:
        S[n] = (lambda n=n, nb=nb, ns=ns, nc=nc, kw=kw, what=what: drop(n, nb, ns, nc, what=what, **kw))
    return S
