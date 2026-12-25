"""Stage 44 scenes: drops that bounce like real objects. Step 39's stiff contact (hoi.contactvar F7) with the contact
damping ratio set per material so that a dropped ball bounces back with the material's measured coefficient of
restitution (rubber 0.83, hard plastic 0.69, glass 0.66, wood 0.60: ball drops onto a hard floor, hypertextbook.com
"Coefficient of restitution" and its sources). The ratios come from a sweep of MuJoCo C (clariden, 16 Dec, bounce44.py:
6 drop shapes x 12 ratios); the same ratio on a cube, a capsule or a slab gives that shape's own bounce."""
import dataclasses

from ... import contactvar

MATERIAL = {"rubber": 0.83, "plastic": 0.69, "glass": 0.66, "wood": 0.60}
SCENES = [   # (base, material)
    ("s1_drop_ball", "rubber"), ("s1_drop_ball", "wood"), ("s1_drop_cube", "wood"), ("s1_drop_cube", "plastic"),
    ("s1_drop_puck", "plastic"), ("s1_drop_egg", "glass"), ("s1_drop_pill", "rubber"), ("s1_drop_slab", "wood"),
    ("s6_pile5", "wood"), ("s29_hf_drop_boxes", "wood"),
]


def name(base, mat):
    return f"s44_{base.split('_', 1)[1]}_{mat}"


def _make(base, mat):
    from ... import scenes
    sc = scenes.registry()[base]()
    v = "F7" + mat
    z = contactvar.VARIANTS[v]["damp"]
    return dataclasses.replace(
        sc, name=name(base, mat), stage=44,
        what=f"{sc.what.rstrip().rstrip('.')}. Stiff contact, {mat} (damping ratio {z:g}: a ball bounces back at "
             f"{MATERIAL[mat]:g}).",
        xml=contactvar.apply(sc.xml, v), viz_xml=contactvar.apply(sc.viz_xml, v, need_pairs=False),
        substeps=sc.substeps * contactvar.mult(v), meta=dict(sc.meta, contact=v, base=base, material=mat,
                                                             grad_eps=1e-7))


def stage44():
    return {name(b, m): (lambda b=b, m=m: _make(b, m)) for b, m in SCENES}
