# Third-party code: the collision primitives in STEP_DEVICE (plane against sphere / capsule / box, sphere-sphere,
# sphere-capsule, capsule-capsule, sphere-box, capsule-box, box-box) are translated to CUDA from MuJoCo Warp,
# mujoco_warp/_src/collision_primitive_core.py, and make_frame from mujoco_warp/_src/math.py (github.com/google-deepmind/
# mujoco_warp; the version used here: etaoxing/mujoco_warp 357a75d, the head of google-deepmind/mujoco_warp pull
# request 1535), Copyright 2025 The Newton Developers, Apache License 2.0; parts of those follow MuJoCo's C
# implementation (Copyright DeepMind Technologies Limited, Apache License 2.0). Modified: float32 with explicit
# roundings where the adjoint replays them, the pairs spread over a warp's lanes, margin 0 only. The constraint rows and
# the Newton solver implement MuJoCo's / MuJoCo Warp's definitions (constraint.py, solver.py) and are this engine's own
# code.
"""CUDA source of one G1 physics substep (block per world): collision, constraints, Newton solver, implicitfast update."""

import math
import warnings

import mujoco
import numpy as np

from nablaengine.model import invweight as _invw
from nablaengine import _patch
from nablaengine import _cuh
_cu = _cuh.here(__file__)
from nablaengine._shared import dof_body_root6  # noqa: F401 (also this module's API)
from nablaengine import config
from nablaengine.engine_common import rigid_body as _rb, structs as _structs

NEFC = 192
MAX_CONTACTS = 64
MAX_ROWS = 1023
WIDE_PAIRS = 512


def nefc(max_rows=None):
    """Constraint row capacity per world: max_rows (1 .. MAX_ROWS), else NEFC."""
    return NEFC if max_rows is None else int(max_rows)


def check_capacity(m, max_contacts=None, max_rows=None, terrain=None):
    """Raise ValueError unless max_contacts (1 .. MAX_CONTACTS) and max_rows (1 .. MAX_ROWS) fit this engine; with a
    terrain build ((TerrainConfig, robot geoms)) the model's pairs and the terrain's virtual pairs below 1024 (the
    tape's 10-bit pair index there)."""
    if max_contacts is not None and not 1 <= int(max_contacts) <= MAX_CONTACTS:
        raise ValueError(f"max_contacts={max_contacts}: the G1-class engine holds 1 .. {MAX_CONTACTS} contacts per world")
    if max_rows is not None and not 1 <= int(max_rows) <= MAX_ROWS:
        raise ValueError(f"max_rows={max_rows}: the G1-class engine holds 1 .. {MAX_ROWS} constraint rows per world")
    if terrain is not None and m.npair + len(terrain[1]) >= 1024:
        raise ValueError(f"{m.npair} contact pairs and {len(terrain[1])} terrain geoms: a terrain build holds fewer "
                         "than 1024 pairs (the tape's 10-bit pair index)")


_WIDE_ROWS_HOOKS = (
    ("      unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 16\n",
     "      unsigned hd = (unsigned)ncon | (unsigned)min(s.nefc, 255) << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 16\n"),
    ("      __stcs(rec + OFF_RESERVED, 0.f);\n",
     "      __stcs(rec + OFF_RESERVED, __uint_as_float((unsigned)s.nefc));  // (the header's row count saturates)\n"),
)
_WIDE_PAIRS_HOOKS = (
    ("  if (rec)  // tape: the contact table in contact (= row) order, two 16-bit entries pair | slot << 9 per word\n"
     "    for (int i = lane; i < (MAXCON + 1) / 2; i += 32) {\n"
     "      unsigned e0 = 2 * i < ncon ? (unsigned)s.con_pair[2 * i] | (unsigned)s.con_slot[2 * i] << 9 : TAPE_CON_NONE;\n"
     "      unsigned e1 = 2 * i + 1 < ncon ? (unsigned)s.con_pair[2 * i + 1] | (unsigned)s.con_slot[2 * i + 1] << 9\n"
     "                                     : TAPE_CON_NONE;\n"
     "      __stcs(rec + OFF_CON + i, __uint_as_float(e0 | e1 << 16));\n"
     "    }\n",
     "  if (rec)  // tape: the contact table in contact (= row) order, one 32-bit entry pair | slot << 16 per contact\n"
     "    for (int i = lane; i < MAXCON; i += 32)\n"
     "      __stcs(rec + OFF_CON + i, __uint_as_float(i < ncon ? (unsigned)s.con_pair[i] | (unsigned)s.con_slot[i] << 16\n"
     "                                                         : TAPE_CON_NONE));\n"),
    ("  unsigned con[(MAXCON + 1) / 2];  // the record's contact table: pair | slot << 9 per 16 bits\n",
     "  unsigned con[MAXCON];  // the record's contact table: pair | slot << 16 per contact (step.capacity_hooks)\n"),
    ("  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));\n",
     "  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));\n"),
    ("    const unsigned e = on ? (s.con[c >> 1] >> (16 * (c & 1))) & 0xFFFFu : 0u;\n"
     "    const int pair = e & 511u, slot = e >> 9, dim = on ? PDIM(pair) : 0;\n",
     "    const unsigned e = on ? s.con[c] : 0u;\n"
     "    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;\n"),
    ("      const int pair = (s.con[c >> 1] >> (16 * (c & 1))) & 511u;\n",
     "      const int pair = s.con[c] & 0xFFFFu;\n"),
)


def wide_pairs(m, terrain=None):
    """The tape records (pair, slot) in 32 bits: WIDE_PAIRS pairs or more, no terrain."""
    return terrain is None and m.npair >= WIDE_PAIRS


def capacity_hooks(m, max_rows=None, terrain=None):
    """Edits (anchor, replacement) of the forward and adjoint text (adjoint.cuda_source) for capacities beyond the
    tape's default field widths; none for the default ones (the text unchanged):
     - more than 255 rows: the record header's row count (8 bits) saturates at 255 and the record's reserved word holds
       the count (tape.decode reads it there; the adjoint does not read it);
     - WIDE_PAIRS pairs or more (no terrain): the contact table holds one 32-bit entry pair | slot << 16 per contact
       instead of two 16-bit entries pair | slot << 9 per word (tape.py)."""
    hooks = ()
    if nefc(max_rows) > 255:
        hooks += _WIDE_ROWS_HOOKS
    if wide_pairs(m, terrain):
        hooks += _WIDE_PAIRS_HOOKS
    return hooks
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
PSET_WIDTH = 8
GEOM_LAYOUT = (
    ("c_gbody", "i", 1), ("c_gtype", "i", 1), ("c_gsize", "f", 3), ("c_gpos", "f", 3), ("c_gquat", "f", 4),
    ("c_grbound", "f", 1),
)
SOLVER_LAYOUT = (
    ("c_binvw", "f", "nb"), ("c_dinvw", "f", "nv"), ("c_floss", "f", "nv"), ("c_jrange", "f", "nv2"),
    ("c_jlim", "f", "nv"), ("c_jsolref", "f", 2), ("c_jsolimp", "f", 5), ("c_dsolref", "f", 2), ("c_dsolimp", "f", 5),
    ("c_sopt", "f", 4))
GEOM_TYPE = {int(mujoco.mjtGeom.mjGEOM_PLANE): 0, int(mujoco.mjtGeom.mjGEOM_SPHERE): 1,
             int(mujoco.mjtGeom.mjGEOM_CAPSULE): 2, int(mujoco.mjtGeom.mjGEOM_BOX): 3,
             int(mujoco.mjtGeom.mjGEOM_CYLINDER): 5,
             int(mujoco.mjtGeom.mjGEOM_MESH): 6}


def maxcon(m):
    """Contact capacity per world: 32 for the Menagerie model (49 pairs, at most 11 contacts seen), 64 for the mjlab
    model (502 pairs; up to 28 foot contacts alone). $DK_MAXCON overrides it (experiments); it
    changes every build, the FFI library included, so it warns."""
    default = 32 if m.npair <= 64 else 64
    if config.env.get("DK_MAXCON"):
        warnings.warn(f"DK_MAXCON={config.env['DK_MAXCON']} overrides the contact capacity (default {default}) of the "
                      "engine builds and the FFI library (an experiment switch)", RuntimeWarning, stacklevel=2)
        return int(config.env["DK_MAXCON"])
    return default


def max_support(m):
    """Largest number of dofs a contact Jacobian can touch: the dofs on exactly one of the two bodies' chains, over all
    pairs (16 for both G1 models: a hand on the floor, root 6 + waist 3 + arm 7)."""
    dofbody, mask = extra_constants(m)
    return max(sum(1 for i in range(m.nv) if ((mask[b1] >> int(dofbody[i])) ^ (mask[b2] >> int(dofbody[i]))) & 1)
               for b1, b2 in ((m.geom_bodyid[m.pair_geom1[p]], m.geom_bodyid[m.pair_geom2[p]]) for p in range(m.npair)))


from nablaengine.engine_common.helpers import collision_geoms  # noqa: F401


def pair_word(g1, g2, pset, dim, foot, plane=0):
    """A contact pair as one 32-bit word: geom table indices g1, g2 (8 bits each), parameter set (8 bits), condim (4 bits),
    foot-floor flag (1 bit), plane flag (1 bit: g1 is a plane); decoded on the device by PG1 / PG2 / PSET / PDIM /
    PFOOT / PPLANE."""
    assert g1 < 256 and g2 < 256 and pset < 256 and dim < 16
    return g1 | g2 << 8 | pset << 16 | dim << 24 | foot << 28 | plane << 29


def pair_param_sets(m):
    """(unique (mu, solref, solimp) rows as an (n, PSET_WIDTH) array, index of each pair's row): the 502 mjlab pairs
    share a handful of parameter sets, so the pair table is one word per pair."""
    keys, index = {}, []
    for i in range(m.npair):
        key = (float(m.pair_friction[i, 0]), *map(float, m.pair_solref[i]), *map(float, m.pair_solimp[i]))
        index.append(keys.setdefault(key, len(keys)))
    return np.asarray(list(keys), np.float64).reshape(len(keys), PSET_WIDTH), index


def const_layout(m, terrain=None):
    """[(symbol, kind, length)] of pair_constants(m, ..., terrain) in packing order (terrain: (TerrainConfig, the
    robot geoms of terrain.robot_terrain_geoms): NTG more pairs and one more geom, the terrain's pseudo geom)."""
    ng = len(collision_geoms(m)) + (1 if terrain else 0)
    npair = m.npair + (len(terrain[1]) if terrain else 0)
    sizes = {"nb": m.nbody, "nv": m.nv, "nv2": 2 * m.nv}
    npset = len(pair_param_sets(m)[0])
    return ([(s, k, npair * w) for s, k, w in PAIR_LAYOUT] + [("c_pset", "f", npset * PSET_WIDTH)]
            + [(s, k, ng * w) for s, k, w in GEOM_LAYOUT]
            + [(s, k, sizes[w] if isinstance(w, str) else w) for s, k, w in SOLVER_LAYOUT]
            + ([("c_ginvw", "f", ng)] if _invw.table(m, collision_geoms(m)) is not None else []))


def pair_constants(m, foot_pairs, terrain=None):
    """Contact-pair arrays (geoms ordered by type, as MuJoCo's collision table expects), the collision-geom table and
    the solver constants, as one float32 array in const_layout(m, terrain) order. terrain: (TerrainConfig, [(robot
    geom, floor pair, foot)]): after the model's pairs, one virtual pair per such geom (g1 = the terrain's pseudo geom
    on the world body, the last geom table row; the floor pair's parameter set, condim and foot flag)."""
    geoms = collision_geoms(m)
    gid = {g: i for i, g in enumerate(geoms)}
    sets, words = pair_param_sets(m), []
    foot = set(int(x) for x in foot_pairs)
    assert foot <= set(range(m.npair)), f"foot pairs {sorted(foot)}: not all contact pair indices (0..{m.npair - 1})"
    for i in range(m.npair):
        g1, g2 = int(m.pair_geom1[i]), int(m.pair_geom2[i])
        if int(m.geom_type[g1]) > int(m.geom_type[g2]):
            g1, g2 = g2, g1
        assert m.pair_margin[i] == 0 and m.pair_gap[i] == 0 and m.pair_friction[i, 0] == m.pair_friction[i, 1]
        words.append(pair_word(gid[g1], gid[g2], sets[1][i], int(m.pair_dim[i]), int(i in foot),
                               int(GEOM_TYPE[int(m.geom_type[g1])] == 0)))
    if terrain:
        tg = len(geoms)
        for g, p, ft in terrain[1]:
            words.append(pair_word(tg, gid[g], sets[1][p], int(m.pair_dim[p]), ft, 0))
    words = np.asarray(words, np.int64)
    out = [np.stack([words & 0xFFFF, words >> 16], 1).ravel(), np.asarray(sets[0], np.float64).ravel()]
    gtab = [m.geom_bodyid[geoms], [GEOM_TYPE[int(m.geom_type[g])] for g in geoms], m.geom_size[geoms],
            m.geom_pos[geoms], m.geom_quat[geoms], m.geom_rbound[geoms]]
    if terrain:
        extra = [[0], [4], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]], [0.0]]
        gtab = [np.concatenate([np.asarray(a, np.float64).reshape(len(geoms), -1),
                                np.asarray(b, np.float64).reshape(1, -1)]) for a, b in zip(gtab, extra)]
    out += gtab
    jr = np.zeros((m.nv, 2))
    jlim = np.zeros(m.nv)
    for j in range(1, m.njnt):
        jr[m.jnt_dofadr[j]], jlim[m.jnt_dofadr[j]] = m.jnt_range[j], m.jnt_limited[j]
    assert not m.jnt_margin.any() and (m.jnt_solref[1:] == m.jnt_solref[1]).all()
    assert (m.jnt_solimp[1:] == m.jnt_solimp[1]).all() and (m.dof_solref == m.dof_solref[0]).all()
    assert (m.dof_solimp == m.dof_solimp[0]).all() and (m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
                                                         or m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC)
    out += [m.body_invweight0[:, 0], m.dof_invweight0, m.dof_frictionloss, jr, jlim, m.jnt_solref[1], m.jnt_solimp[1],
            m.dof_solref[0], m.dof_solimp[0],
            [m.opt.impratio, m.stat.meaninertia, m.opt.tolerance, m.npair]]
    tab = _invw.table(m, geoms, 1 if terrain else 0)
    if tab is not None:
        out += [tab]
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in out]).astype(np.float32)


def hess_columns(kdof, passes=3):
    """Support pairs (a, b), b <= a < kdof, of the Hessian assembly per lane: one fixed column b per lane and set, so
    that a lane computes G_b = C J_b once per contact. Set k covers the rows lo_k <= a < lo_(k+1), the largest range
    whose columns (each split over ceil(rows / passes) lanes, rows interleaved) fit 32 lanes. Returns [(lo, hi, table)],
    table[pass][lane] = (a, b, thr), the pair valid when a < nd, i.e. nd > thr (thr = 255: none)."""
    sets, lo = [], 0
    while lo < kdof:
        def lanes(hi):
            return sum(math.ceil((hi - max(lo, b)) / passes) for b in range(hi))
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


def floor_geom(m):
    """Index in the collision-geom table of the model's only plane, or -1 (none or several)."""
    planes = [i for i, g in enumerate(collision_geoms(m)) if GEOM_TYPE[int(m.geom_type[g])] == 0]
    return planes[0] if len(planes) == 1 else -1


def solimp_pow2(m):
    """Whether every solimp power the rows use (contact pairs, joint limits, dof frictionloss) is 2."""
    pw = list(m.pair_solimp[:, 4]) + list(m.jnt_solimp[1:, 4]) + list(m.dof_solimp[m.dof_frictionloss > 0, 4])
    return all(float(x) == 2.0 for x in pw)


def tree_chol():
    """The tree-sparse Cholesky mode from $DK_TREE_CHOL at source generation (docs/configuration.md; experimental):
      0 (default)  the dense factorizations (CHOL_SOLVE): the source text unchanged
      mass         the mass-matrix factorizations (substep_pre's qacc_smooth: M; implicitfast: M + h diag(kv),
                   the tape's L_Q) and the adjoint's L_Q solve as A = R' R on the tree pattern (source.tree_chol_device)
      1            those, and where tree_hessian(m) holds: the Newton factorization, its re-use
                   (NEWTON_REUSE: chol_resolve) and the adjoint's L_H solve too (the tape's L_H = R)
    Not bitwise against the dense path (rounding)."""
    raw = config.env.get("DK_TREE_CHOL", "") or "0"
    if raw not in ("0", "1", "mass"):
        raise ValueError(f"DK_TREE_CHOL={raw!r}: 0, 1 or mass")
    return raw


def tree_hessian(m):
    """Whether every contact pair of model m is with the world or between two bodies on one root-to-leaf chain: a
    contact's Jacobian columns are then one chain's dofs, and the Newton Hessian M + J' D J (with the limit and
    frictionloss rows, single dofs) keeps the tree pattern of M. False for a model without pairs (nothing to gain).
    Terrain builds add only pairs with the (static) terrain."""
    def chain(b):
        out = set()
        while b > 0:
            out.add(b)
            b = int(m.body_parentid[b])
        return out
    for p in range(m.npair):
        b1, b2 = int(m.geom_bodyid[m.pair_geom1[p]]), int(m.geom_bodyid[m.pair_geom2[p]])
        if b1 and b2:
            a1, a2 = chain(b1), chain(b2)
            if not (a1 <= a2 or a2 <= a1):
                return False
    return m.npair > 0


def tree_chol_stages(m):
    """The tree-sparse factorizations a build of model m uses under $DK_TREE_CHOL: None (off), or {"mass": True,
    "newton": tree_hessian(m) with DK_TREE_CHOL=1} (jax_ffi / torch_ffi info "tree_chol"; tape.factor_forms)."""
    mode = tree_chol()
    if mode == "0":
        return None
    return {"mass": True, "newton": mode == "1" and tree_hessian(m)}


TREE_CHOL_HOOKS = (
    ("  CHOL_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);\n",
     "  chol_tree_factor(s.M, s.L, 1, lane);  // (DK_TREE_CHOL: M = R' R)\n  chol_tree_solve(s.L, s.qacc0, lane);\n"),
    ("  CHOL_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n",
     "  chol_tree_factor(s.L, s.L, 0, lane);  // (DK_TREE_CHOL: the tape's L_Q = R)\n"
     "  chol_tree_solve(s.L, s.tmp, lane);\n"),
)
TREE_CHOL_NEWTON_HOOKS = (
    ("      chol_resolve(s.L, s.p, lane, s.cbuf);\n",
     "      chol_tree_solve(s.L, s.p, lane);  // (DK_TREE_CHOL stage 1a)\n"),
    ("      CHOL_SOLVE(s.L, s.L, s.p, lane, s.cbuf);\n",
     "      chol_tree_factor(s.L, s.L, 0, lane);  // (DK_TREE_CHOL stage 1a: the tape's L_H = R)\n"
     "      chol_tree_solve(s.L, s.p, lane);\n"),
)
TREE_CHOL_ANCHOR = "// which Cholesky the engine uses: CHOL_SOLVE("


def tree_chol_hooks(m):
    """The forward's DK_TREE_CHOL hooks for model m (() when off): the device code (source.tree_chol_device) before
    CHOL_SOLVE's definition, the mass-matrix sites, and with the tree-pattern factor the Newton sites (the chol_resolve call is in the
    text of every build; NEWTON_REUSE decides whether it is compiled)."""
    st = tree_chol_stages(m)
    if st is None:
        return ()
    from nablaengine.g1_engine import source
    hooks = ((TREE_CHOL_ANCHOR, source.tree_chol_device(m) + TREE_CHOL_ANCHOR),) + TREE_CHOL_HOOKS
    return hooks + (TREE_CHOL_NEWTON_HOOKS if st["newton"] else ())


def step_header(m, max_contacts=None, terrain=None, max_rows=None):
    p, g, kdof = m.npair, len(collision_geoms(m)), max_support(m)
    hs = hess_columns(kdof)
    hcol = [a | b << 8 | thr << 16 for _, _, tab in hs for row in tab for a, b, thr in row]
    ter, pt = "", p
    if terrain:
        cfg, tg = terrain
        ter = (f"#define HAS_TERRAIN 1\n#define NTG {len(tg)}  // robot geoms that collide with the terrain\n"
               f"#define TERRAIN_FLOOR {int(cfg.floor)}  // keep the model's floor plane pairs\n"
               f"#define TERRAIN_CAP_PTS {int(cfg.cap_points)}  // heightfield samples per capsule\n"
               f"#define TERRAIN_HF_NATIVE {int(cfg.mode == 'native')}  // heightfield contacts per prism\n"
               f"#define TERRAIN_NOBJ {int(cfg.objects)}  // per-world object slots (after the COM offset in com)\n"
               f"#define COM_WORDS {cfg.com_words()}  // floats per world of the com input\n"
               f"#define OBJ_E0 {_terrain_mod().OBJ_E0}  // the element index of object slot 0\n"
               "#ifndef TERRAIN_SORT\n#define TERRAIN_SORT 1  // contacts sorted by (pair, element, slot)\n#endif\n")
        pt, g = p + len(tg), g + 1
    return ter + f"""
#define NPAIR {p}
#define NGEOMC {g}
#define MAXCON {max_contacts or maxcon(m)}
#define KDOF {kdof}
#define HSETS {len(hs)}  // Hessian assembly (hess_columns(KDOF)): sets of 3 passes, their first rows, pairs per lane
#define HSET_LO {{{", ".join(str(lo) for lo, _, _ in hs)}}}
__device__ const unsigned c_hcol[{len(hcol)}] = {{{", ".join(map(str, hcol))}}};  // a | b << 8 | thr << 16
#define HAS_BOX {int(any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in collision_geoms(m)))}  // compile box code
#define FLOOR_G {floor_geom(m)}  // the geom table index of the only plane (-1: none or several)
#define NEFC {nefc(max_rows)}
#define DOF_BODY_ROOT6 {int(dof_body_root6(m))}  // step.dof_body_root6 (support_mask in closed form)
#define NFLOSS {int((m.dof_frictionloss > 0).sum())}  // dofs with a frictionloss row (the first rows)
#define SOLIMP_POW2 {int(solimp_pow2(m))}  // every solimp power of the model is 2 (kbimp without the general powers)
#define NPROF {len(PROF_PHASES)}
DKC unsigned int c_pword[{pt}];  // pair_word(): g1 | g2 << 8 | pset << 16 | dim << 24 | foot << 28 | plane << 29
DKC float c_pset[{len(pair_param_sets(m)[0]) * PSET_WIDTH}];  // per parameter set: mu, solref[2], solimp[5]
#define PG1(pr) ((int)(c_pword[pr] & 255u))
#define PG2(pr) ((int)((c_pword[pr] >> 8) & 255u))
#define PSET(pr) ((int)((c_pword[pr] >> 16) & 255u))
#define PDIM(pr) ((int)((c_pword[pr] >> 24) & 15u))
#define PFOOT(pr) ((int)((c_pword[pr] >> 28) & 1u))
#define PPLANE(pr) ((int)((c_pword[pr] >> 29) & 1u))
#define PMU(pr) (c_pset[PSET_WIDTH * PSET(pr)])
#define PSOLREF(pr) (c_pset + PSET_WIDTH * PSET(pr) + 1)
#define PSOLIMP(pr) (c_pset + PSET_WIDTH * PSET(pr) + 3)
#define PSET_WIDTH {PSET_WIDTH}
DKC int c_gbody[{g}], c_gtype[{g}];
DKC float c_gsize[{g * 3}], c_gpos[{g * 3}], c_gquat[{g * 4}], c_grbound[{g}];
DKC float c_binvw[NB], c_dinvw[NV], c_floss[NV], c_jrange[NV * 2], c_jlim[NV], c_jsolref[2], c_jsolimp[5],
    c_dsolref[2], c_dsolimp[5], c_sopt[4];  // impratio, meaninertia, tolerance, npair
{_invw.header(m, collision_geoms(m))}"""


STEP_DEVICE = (
    _cu.render("engine_common/step_core.cuh", "dev_head", FOREST=False)
    + _structs.sim_struct(forest=False)
    + _cu.render("engine_common/step_core.cuh", "dev_collide", FOREST=False)
    + _rb.STEP_IMPEDANCE_DEVICE
    + _cu.render("engine_common/step_core.cuh", "dev_pre_conjv", FOREST=False)
    + _rb.con_jv_device(forest=False)
    + _cu.render("engine_common/step_core.cuh", "dev_pre_roweval", FOREST=False)
    + _rb.ROW_EVAL_DEVICE
    + _cu.render("engine_common/step_core.cuh", "dev_hess", FOREST=False)
    + _rb.newton_common_device(forest=False)
    + _cu.render("engine_common/step_core.cuh", "dev_tail", FOREST=False)
)
from nablaengine._cuda_shared import prim_collide_device as _prim_collide_device
STEP_DEVICE = STEP_DEVICE.replace("@@PRIM_COLLIDE_DEVICE@@", _prim_collide_device(forest=False))

STEP_KERNEL = (
    _cu.render("engine_common/step_core.cuh", "kern_pre", FOREST=False)
    + _cu.load("engine_common/newton_ls.cuh")
    + _cu.render("engine_common/step_core.cuh", "kern_post", FOREST=False)
    + _structs.split_structs(forest=False)
)



from nablaengine.engine_common.terrain_device import (  # noqa: F401
    TERRAIN_DEVICE,
    TERRAIN_HOOKS,
    TERRAIN_NATIVE_HOOKS,
    _hf_ccd_text,
)
from nablaengine.engine_common.helpers import capbox_segs_source  # noqa: F401

def terrain_source(src, terrain=None):
    """src (STEP_DEVICE + STEP_KERNEL, or text containing them) with the terrain hooks for a terrain build; unchanged
    when terrain is None."""
    if terrain is None:
        return src
    dev = capbox_segs_source() + "\n" + TERRAIN_DEVICE.lstrip("\n") + "\n"
    src = _patch.apply(src, [(a, dev + a if b is None else b) for a, b in TERRAIN_HOOKS])
    if terrain[0].mode == "native":
        src = _patch.apply(src, TERRAIN_NATIVE_HOOKS)
    return src


def extra_constants(m):
    """dof -> body map and per-body ancestor bitmasks (bit k: body k is the body or one of its ancestors)."""
    dofbody = np.asarray(m.dof_bodyid, np.float64)
    mask = np.zeros(m.nbody, np.int64)
    for b in range(m.nbody):
        k = b
        while k > 0:
            mask[b] |= 1 << k
            k = int(m.body_parentid[k])
    return dofbody, mask


EXTRA_HEADER = "DKC int c_dofbody[NV];\nDKC unsigned int c_ancmask[NB];\n"


def ancmask_packed(m, mask):
    """(c_ancmask packed for host.loader's "u" kind as float32, its layout entry): one 32-bit word per body, two (low,
    high: the device's unsigned long long, model_hooks.ENGINE_NB64) for more than 32 bodies."""
    mask = np.asarray(mask, np.int64)
    width = 2 if m.nbody > 32 else 1
    words = np.stack([mask & 0xFFFFFFFF, mask >> 32], 1).ravel() if width == 2 else mask
    return np.stack([words & 0xFFFF, words >> 16], 1).ravel().astype(np.float32), ("c_ancmask", "u", "nb", width)


def _terrain_mod():
    from nablaengine import terrain
    return terrain


OBJECT_HOST_HOOKS = (
    ("  if (lane < 3) s.com[lane] = com[w * 3 + lane];\n",
     "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];\n"
     "  dk_obj = com + (size_t)w * COM_WORDS + 3;  // the world's object slots (terrain objects)\n", 2),
)
OBJECT_ADJ_HOOKS = (
    ("  if (lane < 3) s.com[lane] = com[w * 3 + lane];\n",
     "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];\n"
     "  dk_obj = com + (size_t)w * COM_WORDS + 3;  // the world's object slots (terrain objects)\n", 1),
)
OBJECT_KIN_HOOKS = (
    ("  if (lane < 3) s.com[lane] = com[(size_t)w * 3 + lane];\n",
     "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];  // (terrain objects: com's stride)\n", 1),
)


def object_hooks(src, hooks, terrain):
    """src with hooks ((anchor, replacement, count)) for a terrain build with objects, else unchanged."""
    if terrain is None or not terrain[0].objects:
        return src
    for a, b, n in hooks:
        if src.count(a) != n:
            raise RuntimeError(f"object hook anchor found {src.count(a)} times, expected {n}: {a[:70]!r}")
        src = src.replace(a, b)
    return src
