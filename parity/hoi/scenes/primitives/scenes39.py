"""Step 39: stiffer contact.  Scenes from every earlier group with every contact pair and geom set to one stiff
setting of hoi.contactvar (VAR), for MuJoCo C and the engine alike: s39_<base without its step tag>.

The setting comes from the contact-stiffness study of 15 Dec (clariden/cv.sbatch, hoi/cvreport.py): a quarter of the
scene's timestep (4x the substeps per control step) and a contact time constant of the scene's own timestep."""
import dataclasses

from ... import contactvar

VAR = "F7"

BASES = [
    # pushers and single objects
    "s1_drop_cube", "s1_drop_ball", "s1_slide_cube", "s2_grip_pad_cube", "s2_stack3_push", "s2_table_cube",
    # hands and dataset clips
    "s3_shadow_wrap_box", "s3_inspire_wrap_can", "s4_g1_smallbox", "s5_grab_mug", "s14_held_mug",
    "s15_twohands_phone_mug",
    # clutter and uneven ground
    "s6_pile5", "s6_ramp_slide_cube", "s8_clutter2_mug", "s16_twohands_binoculars_bowl_clutter2",
    "s17_g1_smallbox_rubble",
    # jointed objects and furniture
    "s23_twohands_phone_mug_cabinet", "s26_g1_smallbox_furniture_free",
    # heightfields
    "s29_hf_drop_boxes", "s38_twohands_phone_mug_cabinet_hf",
]


def name(base):
    return "s39_" + base.split("_", 1)[1]


def _make(base):
    from ... import scenes
    sc = scenes.registry()[base]()
    v = VAR
    return dataclasses.replace(
        sc, name=name(base), stage=39,
        what=f"{sc.what.rstrip().rstrip('.')}. Stiff contact ({v}: timestep / {contactvar.mult(v)}, time constant = the scene's timestep).",
        xml=contactvar.apply(sc.xml, v), viz_xml=contactvar.apply(sc.viz_xml, v, need_pairs=False),
        substeps=sc.substeps * contactvar.mult(v), meta=dict(sc.meta, contact=v, base=base, grad_eps=1e-7))


def stage39():
    assert len({name(b) for b in BASES}) == len(BASES)
    return {name(b): (lambda b=b: _make(b)) for b in BASES}
