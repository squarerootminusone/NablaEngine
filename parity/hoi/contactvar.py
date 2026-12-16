"""Contact-stiffness variants, applied to a scene's model text so MuJoCo C and the engine see the same contacts.

  HOI_CONTACT=<name> python -m hoi.validate ...        (hoi.scenes.get applies it; unset = the scene as written)

Every <pair> gets the variant's solref, solimp and margin (the scenes give contacts only through explicit pairs).
dt is the model's timestep; "2dt" time constants sit at MuJoCo's stability limit for that timestep.

  F0   the scene as written (MuJoCo defaults solref 0.02 s, solimp 0.9-0.95 over 1 mm, or the hands' own sets)
  F1   stiff, as the Play2Perfect session runs: solref 0.0134 s, solimp 0.9 -> 0.99 over 1 mm
  F2   stiffest: solref 2 dt, solimp 0.95 -> 0.99 over 1 mm
  F3   sigmoid onset: solref 2 dt, impedance 0.1 -> 0.99 over the first 2 mm of penetration (midpoint 0.5, power 2),
       so first touch is soft and the contact stiffens as it closes (Schwarke et al., CoRL 2025, scale the impulse
       by a sigmoid of the depth; MuJoCo's solimp is the same kind of ramp on the impedance)
  F3m  F3 with a 1 mm margin: force starts 1 mm before touch, and objects rest about that far apart
  F2s  F2 at a quarter of the timestep (4x the substeps per control step): a fast object moves a quarter as far
       into a surface before its contact is found, and 2 dt is a quarter as long
  F4   F2's stiffness with twice its damping, F5 with four times: MuJoCo's direct solref form (-k, -b), since in the
       standard form a larger damping ratio also lowers the stiffness (k = 1/(dmax^2 tc^2 ratio^2), b = 2/(dmax tc);
       the direct form gives K = -solref[0]/dmax^2, B = -solref[1]/dmax). F2 bounces (restitution 0.2-0.6).
       Both are unstable: at tc = 2 dt the damping already gives B dt ~ 1 (why MuJoCo floors tc at 2 dt).
  F6   F2's stiffness (tc = 2 x the scene's dt) at a quarter of the timestep: the contact spans 8 steps, so the
       damping ratio 1 is resolved instead of sitting at the stability limit
  F7   half F2's time constant (tc = the scene's dt, 4x the stiffness) at a quarter of the timestep: 4 steps
  F7n10, F7n30   F7 with MuJoCo's noslip pass (10, 30 iterations): friction rows have no position anchor, so a steady
       sideways load makes a soft contact slide at a steady speed; the noslip pass removes that slip
  F7i30, F7i100, F7i300   F7 with impratio 30, 100, 300 (the hand and G1 scenes use 10): stiffer friction rows against
       grasp slip
  F7z05, F7z075, F7z125   F7 with damping ratio 0.5, 0.75, 1.25 (with F7 = 1, F8 = 1.5): the bounce against damping
       curve (clariden/bounce.sbatch), to pick a material's restitution
  F8   F7 with damping ratio 1.5, F9 with 2.5 (direct form): at tc = 4 small steps, B dt = ratio / 2, so both stay
       below or near the B dt ~ 1 limit that broke F4/F5; meant to cut F7's bounce of 0.2-0.36
"""
import re

import numpy as np

VARIANTS = {
    "F0": None,
    "F1": dict(tc=0.0134, solimp=(0.9, 0.99, 0.001, 0.5, 2.0), margin=0.0),
    "F2": dict(tc="2dt", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0),
    "F3": dict(tc="2dt", solimp=(0.1, 0.99, 0.002, 0.5, 2.0), margin=0.0),
    "F3m": dict(tc="2dt", solimp=(0.1, 0.99, 0.003, 0.5, 2.0), margin=0.001),
    "F2s": dict(tc="2dt", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4),
    "F4": dict(tc="2dt", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, damp=2.0),
    "F5": dict(tc="2dt", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, damp=4.0),
    "F6": dict(tc="2dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4),
    "F7": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4),
    "F7z05": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=0.5),
    "F7z075": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=0.75),
    "F7z125": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=1.25),
    "F8": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=1.5),
    "F7n10": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, noslip_iterations=10),
    "F7n30": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, noslip_iterations=30),
    # (F7n200t0: noslip run to convergence, 200 sweeps and no early stop: the gradient check without MuJoCo's truncation)
    "F7n200t0": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, noslip_iterations=200,
                     noslip_tolerance=0),
    "F7i30": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, impratio=30),
    "F7i100": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, impratio=100),
    "F7i300": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, impratio=300),
    # step 44: F7 with the damping ratio that gives a ball a material's measured coefficient of restitution (MuJoCo C,
    # 16 Dec, bounce44 sweep): rubber 0.83, hard plastic 0.69, glass 0.66, wood 0.60
    "F7rubber": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=0.06),
    "F7plastic": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=0.125),
    "F7glass": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=0.14),
    "F7wood": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=0.175),
    "F9": dict(tc="1dt0", solimp=(0.95, 0.99, 0.001, 0.5, 2.0), margin=0.0, mult=4, damp=2.5),
}


def mult(name):
    """How many times finer the variant's timestep is (substeps per control step multiply by this)."""
    v = VARIANTS[name]
    return (v or {}).get("mult", 1)


def _timestep(xml):
    m = re.search(r'<option[^>]*\btimestep="([^"]+)"', xml)
    return float(m.group(1)) if m else 0.002


def apply(xml, name, need_pairs=True):
    """The model text with every contact pair and geom set to variant `name` (need_pairs=False: a viewer model may have
    none)."""
    v = VARIANTS[name]
    if v is None:
        return xml
    if v.get("mult", 1) != 1:
        dt0 = _timestep(xml)
        xml, k = re.subn(r'(<option[^>]*\btimestep=")[^"]+"', lambda mt: f'{mt.group(1)}{dt0 / v["mult"]:.6g}"', xml, count=1)
        if not k:   # MuJoCo's default timestep (0.002): write one into <option>, or add an <option>
            xml, k = re.subn(r'<option\b', f'<option timestep="{dt0 / v["mult"]:.6g}"', xml, count=1)
        if not k:
            xml, k = re.subn(r'(<mujoco\b[^>]*>)', lambda mt: f'{mt.group(1)}<option timestep="{dt0 / v["mult"]:.6g}"/>', xml, count=1)
        assert k == 1, "no <mujoco> element"
    for key in ("noslip_iterations", "noslip_tolerance"):   # (an <option> attribute, as impratio below)
        if key in v:
            xml, k = re.subn(rf'(<option[^>]*\b{key}=")[^"]+"', lambda mt: f'{mt.group(1)}{v[key]}"', xml, count=1)
            if not k:
                xml, k = re.subn(r'<option\b', f'<option {key}="{v[key]}"', xml, count=1)
            assert k == 1, f"no <option> to carry {key}"
    if "impratio" in v:   # friction rows this many times stiffer than the normal row (elliptic cone)
        xml, k = re.subn(r'(<option[^>]*\bimpratio=")[^"]+"', lambda mt: f'{mt.group(1)}{v["impratio"]:g}"', xml, count=1)
        if not k:
            xml, k = re.subn(r'<option\b', f'<option impratio="{v["impratio"]:g}"', xml, count=1)
        assert k == 1, "no <option> to carry impratio"
    dt = _timestep(xml)
    dt0 = dt * v.get("mult", 1)   # the scene's own timestep
    tc = {"2dt": 2 * dt, "2dt0": 2 * dt0, "1dt0": dt0}.get(v["tc"]) or float(v["tc"])
    sr = f"{tc:.6g} 1" if "damp" not in v else f"{-1 / tc ** 2:.9g} {-2 * v['damp'] / tc:.9g}"
    attrs = (f' solref="{sr}" solimp="{" ".join(f"{x:.6g}" for x in v["solimp"])}"'
             f' margin="{v["margin"]:.6g}" gap="0"')

    def fix(mt):
        t = re.sub(r'\s(solref|solimp|margin|gap)="[^"]*"', "", mt.group(0))
        return t[:-2] + attrs + "/>" if t.endswith("/>") else t[:-1] + attrs + ">"

    out, n = re.subn(r"<pair\b[^>]*?/?>", fix, xml)
    # every geom too (its own tags and <default> geoms): contacts MuJoCo makes from contype/conaffinity mix the two
    # geoms' parameters, equal here, so they get the variant as well
    out, k = re.subn(r"<geom\b[^>]*?/?>", fix, out)
    assert n or k or not need_pairs, "no <pair> or <geom> in the model: the variant would change nothing"
    return out


def check(xml, name):
    """The pair parameters MuJoCo compiles from apply(xml, name): {solref, solimp, margin} sets."""
    import mujoco
    m = mujoco.MjModel.from_xml_string(apply(xml, name))
    return dict(solref=sorted({tuple(np.round(r, 6)) for r in m.pair_solref}),
                solimp=sorted({tuple(np.round(r, 6)) for r in m.pair_solimp}),
                margin=sorted({round(float(x), 6) for x in m.pair_margin}), timestep=float(m.opt.timestep))
