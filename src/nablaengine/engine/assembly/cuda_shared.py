"""CUDA device code fragments shared verbatim by both g1_engine and forest_engine."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

MATH_DEVICE = _cu.load("math_prim.cuh")

# Shared primitive narrow-phase collisions (segment_point, capcap_*, sphere_box, capsule_box, box_box core),
# used verbatim by g1_engine.step and with 3 MuJoCo C parity refinements by forest_engine.step.
PRIM_COLLIDE_DEVICE = _cu.load("contact/shapes/prim_collide.cuh")

_FOREST_PRIM_EDITS = (
    ('  *gam = RADD(dot3_rn(ab, ab), 1e-6f);\n',
     '  // MuJoCo Warp adds 1e-6 here; MuJoCo C projects exactly (mjc_SphereCapsule), and for a short capsule the constant\n  // moves the contact along the axis (0.25% of the length at 2 cm). The floor only guards a capsule of zero length.\n  *gam = fmaxf(dot3_rn(ab, ab), 1e-30f);\n', 1),
    ('      if (dsq < bestdist - 1e-15f) {\n',
     '      bool take = dsq < bestdist - 1e-15f;\n      if (cltype >= 0 && cltype / 3 == 1 && ct / 3 == 1 && fabsf(dsq - bestdist) <= 1e-6f * bestdist) {\n        // two box edges at the same distance within float32 rounding (a capsule parallel to a face that it overhangs\n        // on both sides): exact arithmetic picks the edge the capsule leans towards, which is the one a second contact\n        // starts from; the first one found may be the other, and the second contact is then lost (MuJoCo C in float64\n        // returns both)\n        const int co = (axisdir ^ clcorner) & (7 - (1 << cledge));\n        const int cn = (axisdir ^ (i + (1 << j) * (ct / 6))) & (7 - (1 << j));\n        const bool ho = co == 1 || co == 2 || co == 4, hn = cn == 1 || cn == 2 || cn == 4;\n        if (ho != hn) take = hn;\n      }\n      if (take) {\n', 1),
    ('    if (n > BB_MAXPT) atomicOr(&s.unsupported, 2);\n',
     '    if (n > BB_MAXPT) flag_unsupported(s, 2);\n', 1),
)


def prim_collide_device(forest=False):
    if not forest:
        return PRIM_COLLIDE_DEVICE
    from nablaengine.codegen.text import patch as _patch
    return _patch.apply(PRIM_COLLIDE_DEVICE, _FOREST_PRIM_EDITS, what="forest prim_collide")
