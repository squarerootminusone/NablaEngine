"""Stage 42 scenes: friction that holds. Step 39's stiff contact (hoi.contactvar F7) plus MuJoCo's noslip pass (10
iterations, F7n10) on the scenes where something is held or slides. MuJoCo's friction rows act on velocity and have no
position anchor, so a steady sideways load makes a soft contact slide at a steady speed: a held object creeps. The
noslip pass after the main solver removes that slip within the friction cone. The engine has its own noslip pass
(forest engine); this step checks it against MuJoCo C, gradients included."""
import dataclasses
import os

from ... import contactvar

VAR = os.environ.get("HOI_S42_VAR", "F7n10")   # (F7n200t0: noslip converged, for the gradient check's truncation test)
BASES = ["s1_slide_cube", "s6_ramp_slide_cube", "s2_grip_pad_cube", "s3_shadow_wrap_box", "s3_inspire_wrap_can",
         "s4_g1_smallbox", "s5_grab_mug", "s14_held_mug", "s15_twohands_phone_mug", "s8_clutter2_mug",
         "s17_g1_smallbox_rubble", "s23_twohands_phone_mug_cabinet"]


def name(base):
    return "s42_" + base.split("_", 1)[1]


def _make(base):
    from ... import scenes
    sc = scenes.registry()[base]()
    v = VAR
    return dataclasses.replace(
        sc, name=name(base), stage=42,
        what=f"{sc.what.rstrip().rstrip('.')}. Stiff contact with MuJoCo's noslip pass ({v}: timestep / "
             f"{contactvar.mult(v)}, time constant = the scene's timestep, "
             f"{contactvar.VARIANTS[v]['noslip_iterations']} noslip iterations).",
        xml=contactvar.apply(sc.xml, v), viz_xml=contactvar.apply(sc.viz_xml, v, need_pairs=False),
        substeps=sc.substeps * contactvar.mult(v), meta=dict(sc.meta, contact=v, base=base, grad_eps=1e-7))


def stage42():
    return {name(b): (lambda b=b: _make(b)) for b in BASES}
