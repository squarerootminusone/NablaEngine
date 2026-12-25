"""Step 27: heightfields. Shapes dropped onto 1.2 x 1.2 m of smooth bumps (a 64 x 64 heightfield), each world its own
random start, 2 s of 100 control steps of 10 substeps:

  spheres   6 spheres (radius 1.5 to 3 cm);
  capsules  6 capsules (radius 1.5 to 3 cm, 4 to 8 cm long);
  mixed     6 of each;
  pile      10 of each, from 0.4 x 0.4 m: they land on one another as well (120 dofs: the engine takes 128);
  rough     the mixed set on steeper bumps (1 to 8 cm, narrower).

MuJoCo C has the heightfield as a geom with explicit pairs against every shape, appended after all other pairs in the
shapes' floor-pair order. The engine takes heightfields only through its terrain build (hoi.engine.hfield_terrain),
native mode (MuJoCo's prisms), whose virtual pairs come in that order, so pair numbers agree. Spheres and capsules
only: the native mode takes no box. Needs candidate patches 0005 to 0007 (the double build's terrain upload, MuJoCo's
cell diagonal, one contact per penetrating prism).
"""
import re

import mujoco
import numpy as np

from .. import Scene
from ..hands.scenes3 import convert, viz

# (the first build spread the bumps over 4 x 4 m: under the 0.6 m drop area the surface then varied by 1 to 8 mm only,
# found by measuring under the shapes after a clip looked flat; now 1.2 x 1.2 m, 1.9 cm cells, every bump in reach)
N, SIZE = 64, 0.6


def heights(seed, lo, hi, sig, nb=12):
    """(N, N) heights in [lo, hi]: nb Gaussian bumps of width sig (in units of the half size)."""
    r = np.random.default_rng(seed)
    x = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, x)
    h = np.zeros_like(X)
    for _ in range(nb):
        cx, cy, s = r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(*sig)
        h += r.uniform(0.3, 1.0) * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * s * s))
    h = (h - h.min()) / (h.max() - h.min())
    return lo + (hi - lo) * h


def add_hfield(xml, h, lo, hi, centre=(0.0, 0.0), size=None, only=None, base="floor"):
    """The MJCF with heightfield geom "hf" at the origin (heights h, lo .. hi above the floor) and a pair against every
    shape that has a floor pair (its parameters copied), appended after all pairs in floor-pair order. Returns (xml,
    the shapes in that order). base (step 35): the geom whose pairs are copied, "table" for the two-hand table, whose
    top is at z 0 as the floor plane is elsewhere."""
    # (MuJoCo normalizes to [0, 1], and flips the rows: its first is the one at the largest y; h's row 0 is at the
    # smallest, so h goes in upside down and the compiled field is h, as g1_hf's lift and masks assume)
    elev = " ".join(f"{(v - lo) / (hi - lo):.6f}" for v in h[::-1].ravel())
    # (a checker of 5 cm squares on it, for the clips: the grid's bends show the bumps; no effect on the physics)
    size = SIZE if size is None else size
    sx, sy = size if isinstance(size, (tuple, list)) else (size, size)   # (step 36: half-sizes in x and y)
    asset = (f'<hfield name="hfield" nrow="{h.shape[0]}" ncol="{h.shape[1]}" size="{sx} {sy} {hi - lo} 0.05" elevation="{elev}"/>'
             '<texture name="hfgrid" type="2d" builtin="checker" rgb1="0.78 0.74 0.66" rgb2="0.58 0.54 0.47" '
             'width="256" height="256"/><material name="hfmat" texture="hfgrid" texrepeat="24 24"/>')
    xml = (xml.replace("<asset>", "<asset>" + asset, 1) if "<asset>" in xml
           else xml.replace("<worldbody>", f"<asset>{asset}</asset><worldbody>", 1))
    xml = xml.replace("<worldbody>", f'<worldbody><geom name="hf" type="hfield" hfield="hfield" pos="{centre[0]} {centre[1]} {lo}" '
                                     'contype="0" conaffinity="0" group="0" material="hfmat"/>', 1)
    pairs, shapes = [], []
    for p in re.findall(r"<pair [^>]*/>", xml):
        g1 = re.search(r'geom1="([^"]+)"', p).group(1)
        g2 = re.search(r'geom2="([^"]+)"', p).group(1)
        if base in (g1, g2):
            other = g2 if g1 == base else g1
            if only is not None and other not in only:
                continue
            q = p.replace(f'"{other}"', "\0").replace(f'"{base}"', '"hf"').replace("\0", f'"{other}"')
            pairs.append(re.sub(r'\sname="[^"]*"', "", q))
            shapes.append(other)
    assert xml.count("</contact>") == 1
    return xml.replace("</contact>", "".join(pairs) + "</contact>", 1), shapes


def drop_shapes(name, counts, spread=0.3, lo=0.01, hi=0.04, sig=(0.1, 0.3), B=16, T=100, seed=27, what="", *,
                stage=27, mc=255, z_rad=True):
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
                c = np.array((r.uniform(-spread, spread), r.uniform(-spread, spread),
                              (hi + rad[j] + r.uniform(0.03, 0.2)) if z_rad else (hi + r.uniform(0.05, 0.25))))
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
    return Scene(name, stage, what, xml, viz(xml), q.astype(np.float32), np.zeros((B, m.nv), np.float32),
                 np.zeros((T, B, 0), np.float32), 10, obj_bodies=tuple(f"obj{j}" for j in range(k)), meta=meta)


def drop(name, n_sph, n_cap, spread=0.3, lo=0.01, hi=0.04, sig=(0.1, 0.3), B=16, T=100, seed=27, what=""):
    return drop_shapes(name, (("sphere", n_sph), ("capsule", n_cap)), spread=spread, lo=lo, hi=hi, sig=sig, B=B, T=T,
                       seed=seed, what=what, stage=27, z_rad=False)


# (nb 16 at first: the robot touched a bump in at most 94 of 2,400 states per shape, landing mostly on flat floor)
def g1_hf(name, obj, lo=-0.005, hi=0.04, size=2.0, sig=(0.05, 0.15), nb=48, seed=27, B=16, what="", meshes=False,
          stage=27, types=(), artic=(), mode="free"):
    """(step 27) The free G1 of step 4 (its pelvis free: it falls) with its clip's object, over a heightfield of size x
    size half-extent centred on the worlds' start, bumps up to hi, its base lo below the floor plane so that the plane
    carries whatever is flat. The robot's spheres and capsules have heightfield pairs; its boxes and mesh hand bases,
    and the object (the engine's native heightfield takes no box), do not: the bumps are flattened within 0.15 m of
    the object's footprint in every world, where it rests on the floor plane in both simulators. Each world's pelvis
    starts as far above its clip pose as the bumps under it are high."""
    import json
    from pathlib import Path
    from ..datasets.scenes4 import DATA, g1_scene
    # (step 37: mode "puppet", the pelvis on step 4's servo base following the clip: the robot has no floor pairs, so
    # only the object and the loose objects meet the bumps; the bumps are flat under each world's object at its start,
    # where the clip has it on the floor, and nothing is lifted but the loose objects)
    puppet = mode == "puppet"
    sc = g1_scene(name, obj, mode=mode, stage=stage, max_contacts=255, B=B, what=what, **({"artic": artic} if artic else {}))
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    a_obj = int(m0.jnt_qposadr[m0.joint("obj").id])
    a_root = int(m0.jnt_qposadr[m0.joint("base_x" if puppet else "floating_base_joint").id])
    q = sc.qpos0.astype(np.float64).copy()
    rxy = (np.c_[q[:, a_root], q[:, int(m0.jnt_qposadr[m0.joint("base_y").id])]] if puppet
           else q[:, a_root:a_root + 2])
    centre = np.r_[rxy, q[:, a_obj:a_obj + 2]].mean(0)
    info = json.loads((Path(DATA) / obj / "asset.json").read_text())
    orad = float(np.linalg.norm(np.abs(np.array(info["bounds"])[:, :2]).max(0)))
    h = heights(seed, 0.0, hi - lo, sig, nb) + lo   # (lo .. hi)
    xs = np.linspace(-size, size, N)
    X, Y = np.meshgrid(xs + centre[0], xs + centre[1])
    f0, f1 = (0.02, 0.08) if puppet else (0.15, 0.30)   # (step 37: only just under the clip's object at its start, so
    # that it and the loose objects land on bumps once moved; 0.15 / 0.30 m left the suitcase's clips on flat floor)
    for b in range(len(q) if (not meshes or puppet) else 0):   # flat (at lo, under the floor) around every world's object
        r = np.hypot(X - q[b, a_obj], Y - q[b, a_obj + 1])
        h = np.where(r < orad + f0, lo, np.where(r < orad + f1, np.minimum(h, lo + (h - lo) * (r - orad - f0) / (f1 - f0)), h))
    P = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)}
    if meshes:   # (step 30, candidate 0014: the object's convex mesh pieces and the hands' meshes meet the bumps too)
        P.add(int(mujoco.mjtGeom.mjGEOM_MESH))
    P |= {int(t) for t in types}   # (step 32, candidate 0016: cylinders and ellipsoids)
    robot = {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_type[g]) in P and m0.geom_bodyid[g] != 0
             and (meshes or not m0.body(m0.geom_bodyid[g]).name.startswith("obj"))}
    # (MuJoCo rescales an inline heightfield to its own range: the top is the masked field's, else the bumps stand
    # taller than h, by up to hi / h.max(), and the lift below falls short; my first build started a foot 2 cm in one)
    xml, shapes = add_hfield(sc.xml, h, lo, float(h.max()), centre=centre, size=size, only=robot)
    for b in range(len(q)):   # the pelvis up by the highest bump within 0.8 m of it, and the object with it (a hand
        # under it would otherwise start inside it; it falls onto the floor plane)
        if not puppet:
            r = np.hypot(X - q[b, a_root], Y - q[b, a_root + 1])
            near = r < 0.8
            if meshes:   # (and the bumps under the object's footprint)
                near |= np.hypot(X - q[b, a_obj], Y - q[b, a_obj + 1]) < orad + 0.05
            lift = max(0.0, float(h[near].max(initial=0.0))) + 0.005
            q[b, a_root + 2] += lift
            q[b, a_obj + 2] += lift
        for art in artic:   # (step 32) loose objects: up by the bumps under their footprint
            aa = int(m0.jnt_qposadr[m0.joint(art["root"]).id])
            under = np.hypot(X - q[b, aa], Y - q[b, aa + 1]) < art["radius"]
            q[b, aa + 2] += max(0.0, float(h[under].max(initial=0.0))) + 0.003
    sc.xml, sc.viz_xml = xml, viz(xml)
    sc.qpos0 = q.astype(np.float32)
    sc.meta = dict(sc.meta, hfield=dict(geom="hf", geoms=shapes, mode="native"),
                   terrain=dict(heightfield=f"{N} x {N}, {2 * size:g} x {2 * size:g} m, up to {100 * hi:g} cm"))
    return sc


def stage27():
    S = {}
    spec = (
        ("s27_hf_drop_spheres", 6, 0, {}, "6 spheres dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s27_hf_drop_capsules", 0, 6, {}, "6 capsules dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s27_hf_drop_mixed", 6, 6, {}, "6 spheres and 6 capsules dropped onto a heightfield of smooth bumps 1 to 4 cm high"),
        ("s27_hf_pile", 10, 10, dict(spread=0.2), "10 spheres and 10 capsules dropped from a 40 cm square onto the bumps: "
                                                  "they land on one another as well"),
        ("s27_hf_rough", 6, 6, dict(hi=0.08, sig=(0.05, 0.15)),
         "6 spheres and 6 capsules dropped onto steeper, narrower bumps 1 to 8 cm high"),
    )
    for n, ns, nc, kw, what in spec:
        S[n] = (lambda n=n, ns=ns, nc=nc, kw=kw, what=what: drop(n, ns, nc, what=what, **kw))
    for o, lab in (("smallbox", "the small box"), ("largebox", "the large box")):
        n = f"s27_g1_{o}_hf_free"
        S[n] = (lambda n=n, o=o, lab=lab: g1_hf(n, o, what=f"G1 with {lab} and its pelvis free (it falls) onto a "
                                                          "heightfield of bumps up to 4 cm"))
    return S
