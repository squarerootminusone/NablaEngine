"""Step 28: hands among several objects on a heightfield. Step 3's Shadow and Inspire clips (the index finger pokes,
or the hand grasps, carries and puts down) on 0.6 x 0.6 m of bumps up to 1.5 cm, with more balls and capsules
standing on the bumps where the clip's object goes. The object starts on a flat patch (the bumps are flattened
within 6 cm of it and behind it, where the hand starts) and is pushed or carried onto the bumps; the hand's fingers
meet them too.

The hand's spheres and capsules and every round object have heightfield pairs (the engine's native heightfield takes
spheres and capsules), each a copy of its floor pair; the heightfield's base is 4 mm under the floor plane, so the
plane carries what is flat. Needs candidate patches 0005 to 0011 (step 27).
"""
import mujoco
import numpy as np

from .. import settle
from .scenes27 import N, add_hfield, heights
from ..hands.scenes3 import OBJECTS, _lowest, hand_scene, viz
from ..hands.scenes7 import _edit

SIZE, LO, HI = 0.3, -0.004, 0.015


def _field(seed, nb=24, sig=(0.12, 0.3), hi=None, r0=0.06, xb=-0.03, post=()):
    """(the heights (N, N), xs): bumps over the field, flattened (at LO) within 6 cm of the origin and behind it
    (x < -0.03), where the hand starts; centred at x = 0.1, the side the object goes."""
    # (the square root of the normalized bumps: with the bumps as they come, the peaks set the scale and half the field
    # lay within 2 mm of its base, under the floor plane; the clips showed the objects mostly on flat floor)
    h = heights(seed, 0.0, 1.0, sig, nb) ** 0.5 * ((hi or HI) - LO) + LO
    xs = np.linspace(-SIZE, SIZE, N)
    X, Y = np.meshgrid(xs + 0.1, xs)
    r = np.hypot(X, Y)
    keep = np.clip((r - r0) / 0.02, 0, 1) * np.clip((X - xb) / 0.02, 0, 1)
    h = LO + (h - LO) * keep
    for x0, y0, amp, sg in post:   # bumps added after the flattening: (x, y, height above LO, width)
        h = np.maximum(h, LO + amp * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sg * sg)))
    return h, X, Y


def hands_hf(name, hand, obj, kind, extras, seed=28, what="", B=64, field=None, meshes=False, stage=28, types=(),
             obj_types=()):
    """extras: [(body, OBJECTS key, (x, y))]: round objects standing on the bumps at (x, y) (each world 1 cm jitter)."""
    sc = hand_scene(name, hand, obj, kind=kind, edit=_edit([(b, o) for b, o, _ in extras]),
                    extra_bodies=tuple(b for b, _, _ in extras), stage=stage, B=B, what=what)
    h, X, Y = _field(seed, **(field or {}))
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    P = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE)}
    if meshes:   # (step 30, candidate 0014: the hands' convex meshes, fingertips and palm, meet the bumps too)
        P.add(int(mujoco.mjtGeom.mjGEOM_MESH))
    P |= {int(t) for t in types}   # (step 32, candidate 0016: the Shadow's cylinders, cans and eggs)
    round_ = {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_type[g]) in P and m0.geom_bodyid[g] != 0}
    # (step 33) types only the objects meet the bumps with (the hands' boxes, palm and forearm, stay off them)
    OT = {int(t) for t in obj_types}
    round_ |= {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_type[g]) in OT
               and m0.body(m0.geom_bodyid[g]).name.startswith("obj")}
    xml, shapes = add_hfield(sc.xml, h, LO, float(h.max()), centre=(0.1, 0.0), size=SIZE, only=round_)
    m = mujoco.MjModel.from_xml_string(xml)
    rng = np.random.default_rng(seed)
    q, v = sc.qpos0.astype(np.float64).copy(), sc.qvel0.astype(np.float64).copy()
    U = sc.ctrl.astype(np.float64).copy()
    if kind == "poke":   # the hand at its lowest (its lowest point 4 mm over the floor): the finger drags over the
        # bumps on its way (step 3's poke height, 2 to 6 cm, passes over them)
        ai = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): i for i in range(m.nu)}["base_az"]
        jz = int(m.jnt_qposadr[m.joint("base_z").id])
        z = 0.004 - _lowest(m0, 0.45)
        U[:, :, ai] = z
        q[:, jz] = z
    for b, o, (x, y) in extras:   # standing on the bumps: up by the highest point under its footprint
        a = int(m.jnt_qposadr[m.joint(b).id])
        rad = float(m.geom_rbound[m.geom(b).id])
        for w in range(len(q)):
            q[w, a] = x + rng.uniform(-0.01, 0.01)
            q[w, a + 1] = y + rng.uniform(-0.01, 0.01)
            under = np.hypot(X - q[w, a], Y - q[w, a + 1]) < rad
            q[w, a + 2] = OBJECTS[o][1] + 0.001 + max(0.0, float(h[under].max(initial=0.0)))
    q, v = settle(xml, q, v, U[0], sc.substeps, seconds=0.3)
    sc.ctrl = U.astype(np.float32)
    sc.xml, sc.viz_xml = xml, viz(xml)
    sc.qpos0, sc.qvel0 = q.astype(np.float32), v.astype(np.float32)
    # (128 contacts: with 255 the Shadow hand's build with the terrain fails to launch, "invalid argument", in float32
    # as well; these scenes use at most 54)
    sc.meta = dict(sc.meta, hfield=dict(geom="hf", geoms=shapes, mode="native"), max_contacts=128,
                   terrain=dict(heightfield=f"{N} x {N}, {2 * SIZE:g} x {2 * SIZE:g} m, up to {100 * HI:g} cm"))
    return sc


def stage28():
    S = {}
    two = [("obj2", "ball", (0.13, 0.03)), ("obj3", "pill", (0.2, -0.05))]
    spec = [
        ("s28_shadow_poke_ball_hf", "shadow", "ball", "poke", two,
         "Shadow hand, the index finger pushes a ball onto bumps up to 1.5 cm, towards a ball and a capsule standing on them"),
        ("s28_shadow_poke_pill_hf", "shadow", "pill", "poke", two,
         "Shadow hand, the index finger pushes a capsule onto bumps up to 1.5 cm, towards a ball and a capsule standing on them"),
        ("s28_inspire_poke_ball_hf", "inspire", "ball", "poke", two,
         "Inspire hand, the index finger pushes a ball onto bumps up to 1.5 cm, towards a ball and a capsule standing on them"),
        ("s28_shadow_wrap_pill_hf", "shadow", "pill", "wrap", [("obj2", "ball", (0.12, 0.08)), ("obj3", "ball", (0.12, -0.08))],
         "Shadow hand grasps a capsule, carries it and puts it down on bumps up to 1.5 cm, between two balls standing on them"),
        ("s28_inspire_wrap_pill_hf", "inspire", "pill", "wrap", [("obj2", "ball", (0.12, 0.08)), ("obj3", "ball", (0.12, -0.08))],
         "Inspire hand grasps a capsule, carries it and puts it down on bumps up to 1.5 cm, between two balls standing on them"),
    ]
    # (the Shadow's pokes: one more bump, 5.5 cm, where its little and ring fingers end up: on step 3's poke path the
    # hand stays 3 cm and more above the random bumps and never touches them; the fingertips are meshes, which the
    # native heightfield takes not, its capsules the proximal and middle phalanges)
    side = dict(post=[(-0.05, 0.065, 0.055, 0.025)])
    for n, hd, o, k, ex, what in spec:
        fld = side if (hd, k) == ("shadow", "poke") else None
        if fld:
            what = what + "; its little and ring fingers run into a 5.5 cm bump beside the path"
        S[n] = (lambda n=n, hd=hd, o=o, k=k, ex=ex, what=what, fld=fld: hands_hf(n, hd, o, k, ex, what=what, field=fld))
    return S
