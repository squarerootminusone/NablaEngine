"""Stage 47 scenes: rolling friction (condim 6), both cones. Scenes of the earlier steps with their contact pairs set to
condim 6, or to condims 6, 4, 1 and 3 in turn: contacts of different row counts in one world."""
import dataclasses
import re

TORSION, ROLLING = 0.01, 0.002   # m
SCENES = [   # (base, the pairs' condims in turn, cone, impratio)
    ("s1_push_ball", (6,), "pyramidal", 1), ("s1_drop_ball", (6,), "elliptic", 5),
    ("s1_drop_pill", (6,), "pyramidal", 3),
    ("s6_ramp_roll_ball", (6,), "pyramidal", 3), ("s6_ramp_roll_ball", (6,), "elliptic", 1),
    ("s6_ramp_roll_pill", (6,), "elliptic", 5), ("s2_comp_push_dumbbell", (6,), "elliptic", 1),
    ("s2_grip_tip_cube", (6,), "pyramidal", 3), ("s2_grip_tip_cube", (6,), "elliptic", 5),
    ("s2_grip_pad_ball", (6,), "pyramidal", 1), ("s2_mesh_push_rock", (6,), "pyramidal", 1),
    ("s2_train_cube_ball", (6, 4, 1, 3), "pyramidal", 1), ("s2_train_cube_ball", (6, 4, 1, 3), "elliptic", 1),
    ("s2_slab_ball_push", (4, 6, 6, 3), "pyramidal", 3), ("s6_pile5", (6, 4, 1, 3), "pyramidal", 1),
    ("s6_pile5", (6, 4, 1, 3), "elliptic", 5),
    ("s3_shadow_wrap_pill", (6,), "pyramidal", 3), ("s3_shadow_wrap_pill", (6,), "elliptic", 5),
    ("s27_hf_drop_mixed", (6, 4, 1, 3), "pyramidal", 3), ("s27_hf_drop_mixed", (6, 4, 1, 3), "elliptic", 5),   # 72 dofs
    ("s27_hf_drop_spheres", (6,), "elliptic", 5), ("s90_nails14w", (6,), "pyramidal", 1),   # (2,000 rows)
]


def name(base, condims, cone):
    kind = ("mixed" if len(condims) > 1 else "roll") + ("_ell" if cone == "elliptic" else "")
    return f"s47_{base.split('_', 1)[1]}_{kind}"


def _attr(tag, key, val):
    tag, k = re.subn(rf'\s{key}="[^"]*"', f' {key}="{val}"', tag)
    return tag if k else re.sub(r"^<\w+", lambda mt: f'{mt.group(0)} {key}="{val}"', tag)


def edit(xml, condims, cone, impratio):
    """The model text with the pairs' condims, torsional and rolling friction, and the cone set. A geom has one condim
    on the floor and on a heightfield: the engine's terrain build takes both from its floor pair."""
    i, ground = -1, {}

    def pair(mt):
        nonlocal i
        i += 1
        cd = condims[i % len(condims)]
        g1, g2 = (re.search(rf'\sgeom{k}="([^"]*)"', mt.group(0)).group(1) for k in "12")
        if g1 in ("floor", "hf"):
            cd = ground.setdefault(g2, cd)
        mu = re.search(r'\sfriction="([^\s"]+)', mt.group(0))
        mu = mu.group(1) if mu else "1"
        return _attr(_attr(mt.group(0), "condim", cd), "friction", f"{mu} {mu} {TORSION} {ROLLING} {ROLLING}")

    xml = re.sub(r"<pair\b[^>]*>", pair, xml)
    if not re.search(r"<option\b", xml):
        xml = re.sub(r"<mujoco\b[^>]*>", lambda mt: mt.group(0) + "<option/>", xml, count=1)
    # (every <option>: a later one overrides an earlier one's attributes)
    return re.sub(r"<option\b[^>]*>", lambda mt: _attr(_attr(mt.group(0), "cone", cone), "impratio", impratio), xml)


def _make(base, condims, cone, impratio):
    from ... import scenes
    sc = scenes.registry()[base]()
    cd = "condim 6" if len(condims) == 1 else f"pairs of condim {', '.join(map(str, condims))} in turn"
    meta = dict(sc.meta, base=base, condims=list(condims), cone=cone)
    if "max_rows" in meta:
        meta["max_rows"] = 10 * meta["max_contacts"] + 64
    return dataclasses.replace(
        sc, name=name(base, condims, cone), stage=47,
        what=f"{sc.what.rstrip().rstrip('.')}. Rolling friction: {cd}, {cone} cone (impratio {impratio}).",
        xml=edit(sc.xml, condims, cone, impratio), viz_xml=edit(sc.viz_xml, condims, cone, impratio),
        meta=meta)


def stage47():
    return {name(*s[:3]): (lambda s=s: _make(*s)) for s in SCENES}
