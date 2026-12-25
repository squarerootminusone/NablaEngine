"""Free-body lane spreading in the forest adjoint's contact reduction (adj_contacts, guarded by FEAT_ROOT_SPREAD)."""
import mujoco
import numpy as np


def spread_bodies(m):
    """The free bodies whose rotation dofs 1, 2 go to spare lanes: ascending, one pair of spare lanes (0, 31, 30, ..,
    NB) each while pairs last; [] for 32 or more bodies."""
    free = [b for b in range(1, m.nbody) if m.body_jntnum[b] >= 1
            and int(m.jnt_type[m.body_jntadr[b]]) == int(mujoco.mjtJoint.mjJNT_FREE)]
    spare = 1 + 32 - m.nbody if m.nbody <= 32 else 0
    return free[:spare // 2]


def _macros(bodies):
    sel = str(bodies[-1])
    for k in range(len(bodies) - 2, -1, -1):
        sel = f"((k) == {k} ? {bodies[k]} : {sel})"
    mask = int(np.bitwise_or.reduce([1 << b for b in bodies]))
    return (f"#define ADJ_SPREAD 0x{mask:x}u  // (root_spread) the free bodies with helper lanes\n"
            f"#define ADJ_SPREAD_N {len(bodies)}\n#define ADJ_SPREAD_BODY(k) {sel}\n")


def apply(src, m):
    """adjoint.cuda_source's text with FEAT_ROOT_SPREAD enabled in adj_contacts; unchanged without spread bodies."""
    bodies = spread_bodies(m)
    if not bodies:
        return src
    head = ("#define FEAT_ROOT_SPREAD 1\n"
            "#ifndef DK_ADJ_SPREAD\n#define DK_ADJ_SPREAD 1\n#endif\n"
            + _macros(bodies))
    return head + src
