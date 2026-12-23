# Third-party code: the collision primitives in STEP_DEVICE (plane against sphere / capsule / box, sphere-sphere,
# sphere-capsule, capsule-capsule, sphere-box, capsule-box, box-box) are translated to CUDA from MuJoCo Warp,
# mujoco_warp/_src/collision_primitive_core.py, and make_frame from mujoco_warp/_src/math.py (github.com/google-deepmind/
# mujoco_warp; the version used here: etaoxing/mujoco_warp 357a75d, the head of google-deepmind/mujoco_warp pull
# request 1535), Copyright 2025 The Newton Developers, Apache License 2.0; parts of those follow MuJoCo's C
# implementation (Copyright DeepMind Technologies Limited, Apache License 2.0). Modified: float32 with explicit
# roundings where the adjoint replays them, the pairs spread over a warp's lanes, margins by forest_engine.margin. The constraint rows and
# the Newton solver implement MuJoCo's / MuJoCo Warp's definitions (constraint.py, solver.py) and are this engine's own
# code.
"""CUDA source of one G1 physics substep (block per world): collision, constraints, Newton solver, implicitfast update."""

import math
import warnings

import mujoco
import numpy as np

from nablaengine.forest_engine import convex
from nablaengine import engines as _engines
from nablaengine.model import invweight as _invw
from nablaengine._shared import dof_body_root6  # noqa: F401 (also this module's API)
from nablaengine import _cuh, config
_cu = _cuh.here(__file__)
from nablaengine.engine_common import rigid_body as _rb, structs as _structs

NEFC = 192


MAX_CONTACTS = 511  # (above 255: forest_engine.con512, not with noslip or terrain; rows above 1023: rows4095)
MAX_ROWS = 1023  # the default row capacity's cap (step.nefc)
MAX_ROWS_BIG = 4095  # an explicit max_rows above 1023: forest_engine.rows4095 (not with noslip or terrain)


def rows_needed(max_contacts, m=None):
    """The constraint rows max_contacts contacts can take, uncapped: 4 rows per contact (condim 3 pyramids; 6 with
    condim-4 pairs in the model m) and the dof rows' reserve (the limits and frictionloss of up to 64 dofs: 64; beyond
    64 dofs, forest_engine.nv128, a frictionloss and a limit row per dof: 2 nv). A row capacity below it can fill
    before the contact capacity does (the rows beyond are dropped, unsupported bit 16)."""
    per = 6 if m is not None and bool((m.pair_dim == 4).any()) else 4
    return per * int(max_contacts) + (2 * m.nv if m is not None and m.nv > 64 else 64)


def nefc(max_contacts, m=None, max_rows=None):
    """Constraint row capacity per world for a contact capacity: max_rows when given, else rows_needed (at least 192)
    up to 1023 (the tape header's 10 bits; rows beyond are dropped, unsupported bit 16). A G1-class model (m None, or
    engines.is_g1_class) without condim-4 pairs keeps 192 rows up to 64 contacts, the tree engine's capacity: its
    contacts (feet, hands) stay well below the 32 that fill 192 rows. Multi-tree models get rows for every contact
    (they once had 192 rows up to 64 contacts too: a G1 in a 9-piece mesh tub ran out of rows at ~48
    contacts and its hand went through the wall)."""
    if max_rows is not None:
        return int(max_rows)
    if m is not None and (m.nv > 64 or bool((m.pair_dim == 4).any())):
        return min(rows_needed(max_contacts, m), MAX_ROWS)
    if max_contacts <= 64 and (m is None or _engines.is_g1_class(m)):
        return NEFC
    return min(max(rows_needed(max_contacts, m), NEFC), MAX_ROWS)

def check_capacity(m, max_contacts=None, max_rows=None, terrain=None):
    """Raise ValueError unless max_contacts (1 .. MAX_CONTACTS) and max_rows (1 .. MAX_ROWS) fit this engine (terrain:
    (TerrainConfig, robot geoms), forest_engine.terrain.check)."""
    if terrain is not None:
        from nablaengine.forest_engine.features import terrain as _terrain
        _terrain.check(m, terrain)
    if max_contacts is not None and not 1 <= int(max_contacts) <= MAX_CONTACTS:
        raise ValueError(f"max_contacts={max_contacts}: the forest engine holds 1 .. {MAX_CONTACTS} contacts per world")
    if max_rows is not None and not 1 <= int(max_rows) <= MAX_ROWS_BIG:
        raise ValueError(f"max_rows={max_rows}: the forest engine holds 1 .. {MAX_ROWS_BIG} constraint rows per world")


CON_WORDS = 12
PROF_PHASES = ("smooth", "qacc_smooth", "collision", "contact_jac", "rows", "newton_init", "newton_grad",
               "newton_hessian", "newton_chol", "newton_linesearch", "newton_update", "integrate", "ls_jv_Mp",
               "count_ls_steps",
               "sm_kin", "sm_force", "sm_accum", "sm_crb",
               "ni_matvec", "ni_rowsjv",
               "ng_rows", "ng_jtf_conf", "ng_jtf_dof", "ng_jtf_scatter",
               "ls_rowsjv", "ls_matvec",
               "col_geom", "nh_conC", "nh_copy_dof", "col_broad")
PROF_PARTITION = 12
PAIR_LAYOUT = (
    ("c_pword", "u", 1),
)
PSET_WIDTH = 9
GEOM_LAYOUT = (
    ("c_gbody", "i", 1), ("c_gtype", "i", 1), ("c_gsize", "f", 3), ("c_gpos", "f", 3), ("c_gquat", "f", 4),
    ("c_grbound", "f", 1), ("c_gaabb", "f", 6),
)
SOLVER_LAYOUT = (
    ("c_binvw", "f", "nb"), ("c_dinvw", "f", "nv"), ("c_floss", "f", "nv"), ("c_jrange", "f", "nv2"),
    ("c_jlim", "f", "nv"), ("c_jsolref", "f", 2), ("c_jsolimp", "f", 5), ("c_dsolref", "f", 2), ("c_dsolimp", "f", 5),
    ("c_sopt", "f", 4))
GEOM_TYPE = {int(mujoco.mjtGeom.mjGEOM_PLANE): 0, int(mujoco.mjtGeom.mjGEOM_SPHERE): 1,
             int(mujoco.mjtGeom.mjGEOM_CAPSULE): 2, int(mujoco.mjtGeom.mjGEOM_BOX): 3,
             int(mujoco.mjtGeom.mjGEOM_MESH): convex.MESH,
             int(mujoco.mjtGeom.mjGEOM_CYLINDER): 5,
             int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): 7}


def pair_order(m, g1, g2):
    """The pair's geoms (g1, g2) in MuJoCo's collision-table order (by MuJoCo geom type: plane, sphere, capsule,
    ellipsoid, cylinder, box, mesh), the order the engine's contact code and MuJoCo Warp's collision functions take them
    in (an ellipsoid or a cylinder before a box or a mesh; the engine codes are monotone in MuJoCo's types except the
    cylinder's 5 and the ellipsoid's 7)."""
    return (g2, g1) if int(m.geom_type[g1]) > int(m.geom_type[g2]) else (g1, g2)


def maxcon(m):
    """Contact capacity per world: 32 up to 64 pairs, 64 up to 4096 pairs, 255 beyond (scenes of objects composed
    of boxes: some 90 contacts at rest and up to 239 while the objects land after a reset; at 128 the dropped contacts
    let objects sink, up to 7 cm). $DK_MAXCON overrides it (experiments); it changes every
    build, the FFI library included, so it warns."""
    default = 32 if m.npair <= 64 else 64 if m.npair <= 4096 else 255
    if config.env.get("DK_MAXCON"):
        warnings.warn(f"DK_MAXCON={config.env['DK_MAXCON']} overrides the contact capacity (default {default}) of the "
                      "engine builds and the FFI library (an experiment switch)", RuntimeWarning, stacklevel=2)
        return int(config.env["DK_MAXCON"])
    return default


def max_support(m):
    """Largest number of dofs a contact Jacobian can touch: the dofs on exactly one of the two bodies' chains, over all
    pairs (16 for both G1 models: a hand on the floor, root 6 + waist 3 + arm 7)."""
    dofbody, mask = extra_constants(m)
    return max((sum(1 for i in range(m.nv) if ((mask[b1] >> int(dofbody[i])) ^ (mask[b2] >> int(dofbody[i]))) & 1)
                for b1, b2 in ((m.geom_bodyid[m.pair_geom1[p]], m.geom_bodyid[m.pair_geom2[p]])
                               for p in range(m.npair))), default=0)


def collision_geoms(m):
    """The geoms that appear in a contact pair, in model order (index into the geom table)."""
    return sorted(set(int(g) for g in m.pair_geom1) | set(int(g) for g in m.pair_geom2))


GROUP_PAIRS = 2048
NCAND = 2048
NARROW_GEOMS = 256  # (feat/geoms-4096) up to this many collision geoms the pair word holds 8-bit geom indices


def wide(m):
    """More collision geoms than the 8-bit pair word holds: two words per pair (g1 | g2 << 16; then pset, condim and
    flags as in the narrow word) and 16-bit geom indices in the broad-phase group words."""
    return len(collision_geoms(m)) > NARROW_GEOMS


def broad_groups(m):
    """The pair groups of the two-level broad phase (models with more than GROUP_PAIRS pairs, else None): runs of
    consecutive pairs with the same first geom and the same body of the second geom, as (words g1 | body << 8 | plane
    << 16 (g1: geom table index), first pairs (n + 1: the last is NPAIR), body bounding radii about the body frame's
    origin (NB: the largest |local position| + bounding radius of the body's collision geoms))."""
    if m.npair <= GROUP_PAIRS:
        return None
    table = {g: i for i, g in enumerate(collision_geoms(m))}
    words, start = [], []
    for p in range(m.npair):
        g1, b2 = table[int(m.pair_geom1[p])], int(m.geom_bodyid[m.pair_geom2[p]])
        assert b2 != 0, "pair groups: the second geom on a body (explicit pairs: world geoms first)"
        sh = 16 if wide(m) else 8  # (GW_SHIFT: the group word's geom index width)
        assert g1 < 1 << sh and b2 < 256
        w = g1 | b2 << sh | int(m.geom_type[m.pair_geom1[p]] == mujoco.mjtGeom.mjGEOM_PLANE) << (sh + 8)
        if not words or words[-1] != w:
            words.append(w)
            start.append(p)
    start.append(m.npair)
    rad = np.zeros(m.nbody)
    for g in collision_geoms(m):
        b = m.geom_bodyid[g]
        rad[b] = max(rad[b], float(np.linalg.norm(m.geom_pos[g])) + float(m.geom_rbound[g]))
    return words, start, rad


def pair_word(g1, g2, pset, dim, foot, plane=0, frozen=0, wide=False):
    """A contact pair as one 32-bit word: geom table indices g1, g2 (8 bits each), parameter set (8 bits), condim (4 bits),
    foot-floor flag (1 bit), plane flag (1 bit: g1 is a plane), frozen flag (1 bit: the adjoint has no derivative of
    this geom-type pair, its contacts are frozen there; every pair type has its VJP now: 0); decoded on the device by
    PG1 / PG2 / PSET / PDIM / PFOOT / PPLANE / PFROZEN."""
    if wide:  # (two words: geom indices 16 bits each, then the narrow word without them)
        assert g1 < 65536 and g2 < 65536 and pset < 256 and dim < 16
        return [g1 | g2 << 16, pset << 16 | dim << 24 | foot << 28 | plane << 29 | frozen << 30]
    assert g1 < 256 and g2 < 256 and pset < 256 and dim < 16
    return g1 | g2 << 8 | pset << 16 | dim << 24 | foot << 28 | plane << 29 | frozen << 30


def pair_param_sets(m):
    """(unique (mu, solref, solimp) rows as an (n, PSET_WIDTH) array, index of each pair's row): the 502 mjlab pairs
    share a handful of parameter sets, so the pair table is one word per pair."""
    keys, index = {}, []
    ell = int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    fl = (lambda x: max(float(x), 1e-5)) if ell else float
    for i in range(m.npair):
        key = (fl(m.pair_friction[i, 0]), *map(float, m.pair_solref[i]), *map(float, m.pair_solimp[i]),
               fl(m.pair_friction[i, 2]) if m.pair_dim[i] >= 4 else 0.0)
        index.append(keys.setdefault(key, len(keys)))
    return np.asarray(list(keys), np.float64).reshape(len(keys), PSET_WIDTH), index


def const_layout(m):
    """[(symbol, kind, length)] of pair_constants(m, ...) in packing order."""
    ng = len(collision_geoms(m))
    sizes = {"nb": m.nbody, "nv": m.nv, "nv2": 2 * m.nv}
    npset = len(pair_param_sets(m)[0])
    pw = 2 if wide(m) else 1
    return ([(s, k, m.npair * w * pw) for s, k, w in PAIR_LAYOUT] + [("c_pset", "f", npset * PSET_WIDTH)]
            + [(s, k, ng * w) for s, k, w in GEOM_LAYOUT]
            + [(s, k, sizes[w] if isinstance(w, str) else w) for s, k, w in SOLVER_LAYOUT]
            + convex.layout(m, collision_geoms(m))
            + ([("c_ginvw", "f", ng)] if _invw.table(m, collision_geoms(m)) is not None else []))


def pair_constants(m, foot_pairs):
    """Contact-pair arrays (geoms ordered by type, as MuJoCo's collision table expects), the collision-geom table and
    the solver constants, as one float32 array in const_layout(m) order."""
    geoms = collision_geoms(m)
    gid = {g: i for i, g in enumerate(geoms)}
    sets, words = pair_param_sets(m), []
    foot = set(int(x) for x in foot_pairs)
    assert foot <= set(range(m.npair)), f"foot pairs {sorted(foot)}: not all contact pair indices (0..{m.npair - 1})"
    from nablaengine.forest_engine.features import margin as _margin
    mbad = _margin.problems(m)
    assert not mbad, f"contact margins / gaps: {mbad[:4]}"
    for i in range(m.npair):
        g1, g2 = pair_order(m, int(m.pair_geom1[i]), int(m.pair_geom2[i]))
        assert m.pair_friction[i, 0] == m.pair_friction[i, 1]
        t1, t2 = GEOM_TYPE[int(m.geom_type[g1])], GEOM_TYPE[int(m.geom_type[g2])]
        w = pair_word(gid[g1], gid[g2], sets[1][i], int(m.pair_dim[i]), int(i in foot), int(t1 == 0), 0, wide(m))
        words.extend(w) if isinstance(w, list) else words.append(w)
    words = np.asarray(words, np.int64)
    out = [np.stack([words & 0xFFFF, words >> 16], 1).ravel(), np.asarray(sets[0], np.float64).ravel()]
    out += [m.geom_bodyid[geoms], [GEOM_TYPE[int(m.geom_type[g])] for g in geoms], m.geom_size[geoms],
            m.geom_pos[geoms], m.geom_quat[geoms], m.geom_rbound[geoms], m.geom_aabb[geoms]]
    jr = np.zeros((m.nv, 2))
    jlim = np.zeros(m.nv)
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            jr[m.jnt_dofadr[j]], jlim[m.jnt_dofadr[j]] = m.jnt_range[j], m.jnt_limited[j]
    lj = limit_joints(m)
    assert not m.jnt_margin.any()
    fd = floss_dof0(m)
    if m.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
        from nablaengine.engine_common import elliptic as _ell
        ok, why = _ell.supported(m)
        assert ok, f"elliptic cone: {why}"
    out += [m.body_invweight0[:, 0], m.dof_invweight0, m.dof_frictionloss, jr, jlim, m.jnt_solref[lj[0]],
            m.jnt_solimp[lj[0]],
            m.dof_solref[fd], m.dof_solimp[fd],
            [m.opt.impratio, m.stat.meaninertia, m.opt.tolerance, m.npair]]
    out += convex.constants(m, geoms)
    tab = _invw.table(m, geoms)
    if tab is not None:
        out += [tab]
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in out]).astype(np.float32)


def limit_joints(m):
    """The joints whose solref / solimp the joint-limit rows use: the limited hinge / slide joints, else [1] (joint 1,
    the G1 class's first hinge; or 0 in a one-joint model). The first one's set is c_jsolref / c_jsolimp; when they
    have more than one set, limit_hooks gives every dof its own (limit_sets)."""
    lim = [j for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    return lim or [min(1, m.njnt - 1)]


def limit_sets(m):
    """Whether the limited hinge / slide joints have more than one solref / solimp set (limit_hooks; one set: the text
    and the constants unchanged)."""
    lj = limit_joints(m)
    return any((m.jnt_solref[j] != m.jnt_solref[lj[0]]).any() or (m.jnt_solimp[j] != m.jnt_solimp[lj[0]]).any()
               for j in lj)


def limit_constants(m):
    """(c_jsolrefv and c_jsolimpv as one float32 array, their layout entries) for limit_hooks' models: each hinge /
    slide dof's joint solref (2) and solimp (5); dofs without a limit row (free joints, unlimited joints) the first
    limited joint's set (unused). None for one set."""
    if not limit_sets(m):
        return None
    lj = limit_joints(m)
    ref, imp = np.tile(m.jnt_solref[lj[0]], (m.nv, 1)), np.tile(m.jnt_solimp[lj[0]], (m.nv, 1))
    for j in lj:
        ref[m.jnt_dofadr[j]], imp[m.jnt_dofadr[j]] = m.jnt_solref[j], m.jnt_solimp[j]
    return (np.concatenate([ref.ravel(), imp.ravel()]).astype(np.float32),
            [("c_jsolrefv", "f", "nv", 2), ("c_jsolimpv", "f", "nv", 5)])


def limit_hooks(m):
    """The (anchor, replacement, count) edits of the engine text for joint limits with more than one solref / solimp
    set (limit_sets; none for one set: the text unchanged): c_jsolrefv / c_jsolimpv (limit_constants), read per dof by
    the forward's limit row (substep_pre) and the adjoint's (adj_limits)."""
    if not limit_sets(m):
        return ()
    return (("    c_dsolref[2], c_dsolimp[5], c_sopt[4];  // impratio, meaninertia, tolerance, npair\n",
             "    c_dsolref[2], c_dsolimp[5], c_sopt[4];  // impratio, meaninertia, tolerance, npair\n"
             "DKC float c_jsolrefv[NV * 2], c_jsolimpv[NV * 5];  // joint-limit solref / solimp per dof "
             "(step.limit_hooks)\n", 1),
            ("        sref = fl ? c_dsolref : c_jsolref; simp = fl ? c_dsolimp : c_jsolimp;\n",
             "        sref = fl ? c_dsolref : c_jsolrefv + 2 * i;  // (step.limit_hooks: per dof)\n"
             "        simp = fl ? c_dsolimp : c_jsolimpv + 5 * i;\n", 1),
            ("      if (act || dbg) adj_row_impedance(c_jsolref, c_jsolimp, pos, c_dinvw[i], ri);\n",
             "      if (act || dbg) adj_row_impedance(c_jsolrefv + 2 * i, c_jsolimpv + 5 * i, pos, c_dinvw[i], ri);  // (step.limit_hooks)\n",
             1))


def floss_dof0(m):
    """The dof whose solref / solimp is c_dsolref / c_dsolimp: the first dof with a frictionloss row (0 without one; no
    other row reads dof_solref / dof_solimp, so the other dofs' values are not used)."""
    fl = np.flatnonzero(m.dof_frictionloss > 0)
    return int(fl[0]) if len(fl) else 0


def floss_sets(m):
    """Whether the frictionloss rows' dofs have more than one dof_solref / dof_solimp set (MuJoCo's solreffriction /
    solimpfriction per joint; floss_hooks). One set: the text and the constants unchanged."""
    fl = np.flatnonzero(m.dof_frictionloss > 0)
    return len(fl) > 1 and bool((m.dof_solref[fl] != m.dof_solref[fl[0]]).any()
                                or (m.dof_solimp[fl] != m.dof_solimp[fl[0]]).any())


def floss_constants(m):
    """(c_dsolrefv and c_dsolimpv as one float32 array, their layout entries) for floss_hooks' models: each dof's
    dof_solref (2) and dof_solimp (5) (the dofs without a frictionloss row: the first row's set, unused). None for one
    set."""
    if not floss_sets(m):
        return None
    ref, imp = np.tile(m.dof_solref[floss_dof0(m)], (m.nv, 1)), np.tile(m.dof_solimp[floss_dof0(m)], (m.nv, 1))
    fl = np.flatnonzero(m.dof_frictionloss > 0)
    ref[fl], imp[fl] = m.dof_solref[fl], m.dof_solimp[fl]
    return (np.concatenate([ref.ravel(), imp.ravel()]).astype(np.float32),
            [("c_dsolrefv", "f", "nv", 2), ("c_dsolimpv", "f", "nv", 5)])


def floss_hooks(m):
    """The edits of the engine text for frictionloss rows with more than one solref / solimp set (floss_sets; none for
    one set): c_dsolrefv / c_dsolimpv (floss_constants), read per dof by the forward's frictionloss row (substep_pre)
    and the adjoint's (model_hooks.ENGINE_FLOSS). Composes with limit_hooks (either order)."""
    if not floss_sets(m):
        return ()
    return (("    c_dsolref[2], c_dsolimp[5], c_sopt[4];  // impratio, meaninertia, tolerance, npair\n",
             "    c_dsolref[2], c_dsolimp[5], c_sopt[4];  // impratio, meaninertia, tolerance, npair\n"
             "DKC float c_dsolrefv[NV * 2], c_dsolimpv[NV * 5];  // frictionloss solref / solimp per dof "
             "(step.floss_hooks)\n", 1),
            ("sref = fl ? c_dsolref : ", "sref = fl ? c_dsolrefv + 2 * i : ", 1),
            ("simp = fl ? c_dsolimp : ", "simp = fl ? c_dsolimpv + 5 * i : ", 1),
            ("        adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);\n",
             "        adj_row_impedance(c_dsolrefv + 2 * i, c_dsolimpv + 5 * i, 0.f, c_dinvw[i], ri);  // (step.floss_hooks)\n",
             1))


def hess_columns(kdof, passes=3):
    """Support pairs (a, b), b <= a < kdof, of the Hessian assembly per lane: one fixed column b per lane and set, so
    that a lane computes G_b = C J_b once per contact. Set k covers the rows lo_k <= a < lo_(k+1), the largest range
    whose columns (each split over ceil(rows / passes) lanes, rows interleaved) fit 32 lanes. Returns [(lo, hi, table)],
    table[pass][lane] = (a, b, thr), the pair valid when a < nd, i.e. nd > thr (thr = 255: none)."""
    sets, lo = [], 0
    while lo < kdof:
        def lanes(hi):
            return sum(math.ceil((hi - max(lo, b)) / passes) for b in range(hi))
        assert lanes(lo + 1) <= 32, f"KDOF {kdof} > 32 (capability T11)"
        hi = max(h for h in range(lo + 1, kdof + 1) if lanes(h) <= 32)
        tab = [[(0, 0, 255)] * 32 for _ in range(passes)]
        lane = 0
        for b in range(hi):
            rows = math.ceil((hi - max(lo, b)) / passes)
            for j in range(rows):
                for t in range(passes):
                    a = max(lo, b) + j + rows * t
                    tab[t][lane] = (a, b, a) if a < hi else (b, b, 255)
                lane += 1
        sets.append((lo, hi, tab))
        lo = hi
    return sets


def defer_boxes():
    """$DK_DEFER_BOX (default 0): 1 also the box-box and capsule-box pairs in the split forward's k_ccd (V100: 9-13%
    faster at 16384 worlds; RTX PRO 6000: 5-12% slower on the box scenes: the extra launches and the recomputed smooth
    phase); 0 only the mesh pairs."""
    return config.env.get("DK_DEFER_BOX", "0") not in ("", "0")


def has_defer(m):
    """Whether the model has pairs the split forward computes in k_ccd (host.py): mesh pairs, with defer_boxes()
    box-box and capsule-box pairs, the convex cylinder pairs (forest_engine.defer_cyl)."""
    for p in range(m.npair):
        t = sorted((GEOM_TYPE[int(m.geom_type[m.pair_geom1[p]])], GEOM_TYPE[int(m.geom_type[m.pair_geom2[p]])]))
        if convex.MESH in t or (defer_boxes() and t in ([3, 3], [2, 3])):
            return True
    from nablaengine.forest_engine import defer_cyl
    return bool(defer_cyl.active(m))


def floor_geom(m):
    """Index in the collision-geom table of the model's only plane, or -1 (none or several)."""
    planes = [i for i, g in enumerate(collision_geoms(m)) if GEOM_TYPE[int(m.geom_type[g])] == 0]
    return planes[0] if len(planes) == 1 else -1


def solimp_pow2(m):
    """Whether every solimp power the rows use (contact pairs, joint limits, dof frictionloss) is 2."""
    pw = list(m.pair_solimp[:, 4]) + list(m.jnt_solimp[1:, 4]) + list(m.dof_solimp[m.dof_frictionloss > 0, 4])
    if m.neq or m.ntendon:
        from nablaengine.forest_engine.features import equality
        pw += equality.solimp_powers(m)
    return all(float(x) == 2.0 for x in pw)


def fixture_groups(m):
    """The model's fixtures with per-world placements (a text element nablaengine_fixtures): [dict(name, geoms: collision-geom table indices, roots: body ids, export)], [] without."""
    import json
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, "nablaengine_fixtures")
    if k < 0:
        return []
    raw = bytes(m.text_data[m.text_adr[k]:m.text_adr[k] + m.text_size[k] - 1]).decode()
    table = {g: i for i, g in enumerate(collision_geoms(m))}
    out = []
    for f in json.loads(raw):
        gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in f["geoms"]]
        out.append(dict(name=f["name"], export=f["export"], geoms=[table[g] for g in gid if g in table],
                        roots=[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in f["roots"]]))
        assert all(b > 0 and m.body_parentid[b] == 0 for b in out[-1]["roots"]), "fixture roots: children of the world"
    return out


def com_words(m):
    """Per-world com input words: the COM offset (3), then per fixture its placement relative to the exported one
    (translation 3, quaternion 4; zeros: none)."""
    return 3 + 7 * len(fixture_groups(m))


def _fixtures_header(m):
    fx = fixture_groups(m)
    nb, ng = m.nbody, len(collision_geoms(m))
    fb, fg = [-1] * nb, [-1] * ng
    for i, f in enumerate(fx):
        for b in f["roots"]:
            fb[b] = i
        for g in f["geoms"]:
            fg[g] = i
    h = f"#define NFIX {len(fx)}  // fixtures with per-world placements (step.fixture_groups)\n#define COM_WORDS {3 + 7 * len(fx)}\n"
    if fx:
        h += (f"__device__ const int c_fixb[{nb}] = {{{', '.join(map(str, fb))}}};  // body -> fixture (its parent frame)\n"
              f"__device__ const int c_fixg[{ng}] = {{{', '.join(map(str, fg))}}};  // collision geom -> fixture\n")
    return h


def _groups_header(m):
    bg = broad_groups(m)
    if bg is None:
        return "#define BROAD_GROUPS 0  // the broad phase over every pair (step.broad_groups)\n"
    w, st, rad = bg
    return (f"#define BROAD_GROUPS 1  // the two-level broad phase (step.broad_groups)\n#define NGRP {len(w)}\n"
            f"#define NCAND {min(NCAND, m.npair)}\n"
            f"__device__ const unsigned c_grp[{len(w)}] = {{{', '.join(map(str, w))}}};  // g1 | body << GW_SHIFT | plane << (GW_SHIFT + 8)\n"
            f"#define GW_SHIFT {16 if wide(m) else 8}  // (c_grp: the geom index's bits)\n"
            f"__device__ const unsigned short c_gstart[{len(st)}] = {{{', '.join(map(str, st))}}};\n"
            f"__device__ const float c_brad[{len(rad)}] = {{{', '.join(repr(float(np.float32(r * (1 + 1e-5) + 1e-6))) + 'f' for r in rad)}}};\n")


def _pword_header(m, p):
    """The pair words' declaration and decode macros (narrow: one word per pair; wide(m): two)."""
    ns = str(max(len(pair_param_sets(m)[0]), 1) * PSET_WIDTH)
    if not wide(m):
        return PWORD_NARROW.replace("@NP@", str(max(p, 1))).replace("@NS@", ns)
    return PWORD_WIDE.replace("@NP@", str(2 * max(p, 1))).replace("@NS@", ns)


PWORD_NARROW = 'DKC unsigned int c_pword[@NP@];  // pair_word(): g1 | g2 << 8 | pset << 16 | dim << 24 | foot << 28 | plane << 29 | frozen << 30\nDKC float c_pset[@NS@];  // per parameter set: mu, solref[2], solimp[5]\n#define PG1(pr) ((int)(c_pword[pr] & 255u))\n#define PG2(pr) ((int)((c_pword[pr] >> 8) & 255u))\n#define PSET(pr) ((int)((c_pword[pr] >> 16) & 255u))\n#define PDIM(pr) ((int)((c_pword[pr] >> 24) & 15u))\n#define PFOOT(pr) ((int)((c_pword[pr] >> 28) & 1u))\n#define PPLANE(pr) ((int)((c_pword[pr] >> 29) & 1u))\n#define PFROZEN(pr) ((int)((c_pword[pr] >> 30) & 1u))\n'
PWORD_WIDE = (
    "DKC unsigned int c_pword[@NP@];  // pair_word(wide): per pair g1 | g2 << 16, then pset << 16 | dim << 24 | foot << 28 | plane << 29 | frozen << 30\n"
    "DKC float c_pset[@NS@];  // per parameter set: mu, solref[2], solimp[5]\n"
    "#define PG1(pr) ((int)(c_pword[2 * (pr)] & 65535u))\n"
    "#define PG2(pr) ((int)(c_pword[2 * (pr)] >> 16))\n"
    "#define PSET(pr) ((int)((c_pword[2 * (pr) + 1] >> 16) & 255u))\n"
    "#define PDIM(pr) ((int)((c_pword[2 * (pr) + 1] >> 24) & 15u))\n"
    "#define PFOOT(pr) ((int)((c_pword[2 * (pr) + 1] >> 28) & 1u))\n"
    "#define PPLANE(pr) ((int)((c_pword[2 * (pr) + 1] >> 29) & 1u))\n"
    "#define PFROZEN(pr) ((int)((c_pword[2 * (pr) + 1] >> 30) & 1u))\n")


def step_header(m, max_contacts=None, max_rows=None):
    p, g, kdof = m.npair, len(collision_geoms(m)), max(max_support(m), 1)
    hs = hess_columns(kdof)
    hcol = [a | b << 8 | thr << 16 for _, _, tab in hs for row in tab for a, b, thr in row]
    return f"""
#define NPAIR {p}
#define NGEOMC {g}
#define HFC_ITERATIONS {int(m.opt.ccd_iterations)}  // (NablaMimic 0012: the heightfield's deep contacts by GJK, EPA)
#define HFC_CCD_TOLERANCE {float(m.opt.ccd_tolerance):.9g}f
#define MAXCON {max_contacts or maxcon(m)}
#define CPL ((MAXCON + 31) / 32)  // contacts per lane (lane l: contacts l, l + 32, ..)
#define HAS_CONDIM4 {int(bool((m.pair_dim == 4).any()))}  // pairs with torsional friction: 6 pyramid rows, a 4th frame row
#define CD (HAS_CONDIM4 ? 4 : 3)  // frame rows per contact: normal, two tangents (, the normal's angular row)
#define CC (HAS_CONDIM4 ? 7 : 5)  // Hessian coefficients per contact
#ifdef CON512
#define CON_BITS 9
#define MAXCON_CAP 511
#else
#define CON_BITS (MAXCON > 127 ? 8 : 7)  // uniform_int's widths of a contact count (at most MAXCON) and a row count
#define MAXCON_CAP 255
#endif
#define KDOF {kdof}
#define HSETS {len(hs)}  // Hessian assembly (hess_columns(KDOF)): sets of 3 passes, their first rows, pairs per lane
#define HSET_LO {{{", ".join(str(lo) for lo, _, _ in hs)}}}
__device__ const unsigned c_hcol[{len(hcol or [0])}] = {{{", ".join(map(str, hcol or [0]))}}};  // a | b << 8 | thr << 16
{_groups_header(m)}{_fixtures_header(m)}#define HAS_BOX {int(any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in collision_geoms(m)))}  // compile box code
#define BOX_BOX_CCD {0 if m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD else 1}  // the model's box-box: native CCD (MuJoCo Warp's default) or the separating-axis primitive
#define FLOOR_G {floor_geom(m)}  // the geom table index of the only plane (-1: none or several)
{convex.header(m, collision_geoms(m))}#define HAS_DEFER {int(has_defer(m))}  // pairs for the split forward's k_ccd (step.has_defer)
#define DEFER_BOX {int(defer_boxes())}  // box-box and capsule-box pairs among them ($DK_DEFER_BOX)
#define NEFC {nefc(max_contacts or maxcon(m), m, max_rows)}
#define EFC_BITS (NEFC > 255 ? 10 : 8)
#define CON_WORDS 12  // the forward's contact table per contact: pair, dist, pos 3, normal 3, force 3 (world), normal force
#define DOF_BODY_ROOT6 {int(dof_body_root6(m))}  // step.dof_body_root6 (support_mask in closed form)
#define NFLOSS {int((m.dof_frictionloss > 0).sum())}  // dofs with a frictionloss row (the first rows)
#define SOLIMP_POW2 {int(solimp_pow2(m))}  // every solimp power of the model is 2 (kbimp without the general powers)
#define NPROF {len(PROF_PHASES)}
{_pword_header(m, p)}#define PMU(pr) (c_pset[PSET_WIDTH * PSET(pr)])
#define PSOLREF(pr) (c_pset + PSET_WIDTH * PSET(pr) + 1)
#define PSOLIMP(pr) (c_pset + PSET_WIDTH * PSET(pr) + 3)
#define PSET_WIDTH {PSET_WIDTH}
#define PMUS(pr) (c_pset[PSET_WIDTH * PSET(pr) + 8])  // spin friction (condim 4)
DKC int c_gbody[{max(g, 1)}], c_gtype[{max(g, 1)}];  // (sizes >= 1: a model without contact pairs)
DKC float c_gsize[{max(g, 1) * 3}], c_gpos[{max(g, 1) * 3}], c_gquat[{max(g, 1) * 4}], c_grbound[{max(g, 1)}],
    c_gaabb[{max(g, 1) * 6}];
DKC float c_binvw[NB], c_dinvw[NV], c_floss[NV], c_jrange[NV * 2], c_jlim[NV], c_jsolref[2], c_jsolimp[5],
    c_dsolref[2], c_dsolimp[5], c_sopt[4];  // impratio, meaninertia, tolerance, npair
{_invw.header(m, collision_geoms(m))}"""


STEP_DEVICE = (
    _cu.render("engine_common/step_core.cuh", "dev_head", FOREST=True)
    + _structs.sim_struct(forest=True)
    + _cu.render("engine_common/step_core.cuh", "dev_collide", FOREST=True)
    + _rb.STEP_IMPEDANCE_DEVICE
    + _cu.render("engine_common/step_core.cuh", "dev_pre_conjv", FOREST=True)
    + _rb.con_jv_device(forest=True)
    + _cu.render("engine_common/step_core.cuh", "dev_pre_roweval", FOREST=True)
    + _rb.ROW_EVAL_DEVICE
    + _cu.render("engine_common/step_core.cuh", "dev_hess", FOREST=True)
    + _rb.newton_common_device(forest=True)
    + _cu.render("engine_common/step_core.cuh", "dev_tail", FOREST=True)
)

from nablaengine._cuda_shared import prim_collide_device as _prim_collide_device
STEP_DEVICE = STEP_DEVICE.replace("@@OBB_DEVICE@@", convex.COMMON).replace("@@CONVEX_DEVICE@@", convex.DEVICE).replace("@@PRIM_COLLIDE_DEVICE@@", _prim_collide_device(forest=True))

STEP_KERNEL = (
    _cu.render("engine_common/step_core.cuh", "kern_pre", FOREST=True)
    + _cu.load("engine_common/newton_ls.cuh")
    + _cu.render("engine_common/step_core.cuh", "kern_post", FOREST=True)
    + _structs.split_structs(forest=True)
)



def extra_constants(m):
    """dof -> body map and per-body ancestor bitmasks (bit k: body k is the body or one of its ancestors)."""
    dofbody = np.asarray(m.dof_bodyid, np.float64)
    mask = [0] * m.nbody
    for b in range(m.nbody):
        k = b
        while k > 0:
            mask[b] |= 1 << k
            k = int(m.body_parentid[k])
    if m.nbody > 64:
        return dofbody, np.asarray(mask, object)
    return dofbody, np.asarray(mask, np.uint64 if m.nbody > 32 else np.int64)


EXTRA_HEADER = "DKC int c_dofbody[NV];\nDKC unsigned int c_ancmask[NB];\n"


OBJECT_HOST_HOOKS, OBJECT_ADJ_HOOKS, OBJECT_KIN_HOOKS = "host", "adjoint", "kinematics"


def object_hooks(src, hooks, terrain, m=None):
    """src with the object hooks (OBJECT_*_HOOKS) of a terrain build with object slots, else unchanged (m: the model;
    the host text of a terrain build with deferred pairs gets forest_engine.terrain's Hand hooks too)."""
    if terrain is None:
        return src
    from nablaengine.forest_engine.features import terrain as _terrain
    return _terrain.object_hooks(src, hooks, terrain, m)
