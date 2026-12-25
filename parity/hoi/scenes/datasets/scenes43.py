"""Stage 43 scenes: the G1 picks objects up with both hands. Step 4's OMOMO windows of the G1 with Inspire hands that
start with the object on the floor (pelvis on the servo base, open loop), with step 39's stiff contact and the arm
servos (shoulder, elbow, wrist) 10 times stiffer at the G1's own torque limits: as written the palms squeeze too little
to lift most objects (hoi.holdprobe, clariden liftprobe). Only the windows in which MuJoCo C lifts the object at least
half as high as the clip are kept (WINDOWS: indices into the object's windows.npz, found with these settings)."""
import dataclasses

from ... import contactvar
from .scenes4 import LABEL, MAXCON, g1_scene

VAR = "F7"
ARM_KP, ARM_LIM = 10.0, 1.0
WINDOWS = {   # windows.npz indices, best lift first (MuJoCo C, these settings, 16 Dec): lift >= half the clip's
    'plasticbox': [15, 26, 1, 24, 8, 21, 23, 14, 19, 20, 22, 31, 4, 2, 18, 11, 3, 16, 6, 5, 10, 25, 28, 7, 30, 12, 29, 27],
    'smallbox': [2, 3, 31, 10, 30, 24, 12, 27, 20, 13, 1, 25, 21, 19, 8, 5, 4, 6, 23, 29, 7, 26, 11, 14, 17],
    'trashcan': [25, 0, 23, 30, 28, 21, 18, 22, 26, 16, 9, 17, 1, 4, 8, 27, 14],
}


def _make(obj):
    v = VAR
    sc = g1_scene(f"s43_g1_{obj}_pickup", obj, stage=43, windows=WINDOWS[obj], arm_kp=ARM_KP, arm_lim=ARM_LIM,
                  max_contacts=MAXCON.get(obj, 96),
                  what=f"G1 with Inspire hands picks {LABEL[obj]} up from the floor with both hands (OMOMO clips, pelvis on "
                       f"the servo base); arm servos 10 times stiffer at the G1's own torque limits")
    return dataclasses.replace(
        sc, what=f"{sc.what}. Stiff contact ({v}: timestep / {contactvar.mult(v)}, time constant = the scene's timestep).",
        xml=contactvar.apply(sc.xml, v), viz_xml=contactvar.apply(sc.viz_xml, v, need_pairs=False),
        substeps=sc.substeps * contactvar.mult(v), meta=dict(sc.meta, contact=v, grad_eps=1e-7, arm_kp=ARM_KP))


def stage43():
    return {f"s43_g1_{o}_pickup": (lambda o=o: _make(o)) for o in WINDOWS}
