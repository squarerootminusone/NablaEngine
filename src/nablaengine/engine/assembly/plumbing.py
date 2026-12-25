"""Shared Python plumbing (constants, layouts, decoders, CUDA assembly) for forest_engine and g1_engine."""

import math
import warnings

import numpy as np

from nablaengine import config
from nablaengine.engine.assembly.cuda_shared import prim_collide_device as _prim_collide_device
from nablaengine.solver.linalg import linalg as _linalg
from nablaengine.components.bodies import rigid_body as _rb
from nablaengine.engine.assembly import structs as _structs
from nablaengine.engine.assembly.helpers import collision_geoms

# --- Tape constants & helpers ---

TAPE_ALIGN = 32
FLAG_UNSUPPORTED = 31
FLAG_REFACT = 1 << 8
FLAG_NONCONV = 1 << 9
FLAG_SINGULAR = 1 << 10
FLAG_VERIFY_DIFF = 1 << 11
SINGULAR_NU = 5e-3


def tape_header(tab, total, con_none):
    """#define OFF_* / REC_WORDS / TAPE_* for the engine's CUDA code."""
    lines = [f"#define REC_WORDS {total}  // tape record (tape.py): words per world and substep"]
    lines += [f"#define {define} {off}  // {name}, {n} words" for name, define, off, n in tab]
    lines += [f"#define TAPE_REFACT {FLAG_REFACT}u", f"#define TAPE_NONCONV {FLAG_NONCONV}u",
              f"#define TAPE_SINGULAR {FLAG_SINGULAR}u", f"#define TAPE_VERIFY_DIFF {FLAG_VERIFY_DIFF}u",
              f"#define TAPE_SINGULAR_NU {SINGULAR_NU}f", f"#define TAPE_CON_NONE {con_none}u"]
    return "\n" + "\n".join(lines) + "\n"


def tape_decode_masks(u, sl, nv, nefc):
    """Unpack the record's clamp and zone bitmasks into dict(clamp, clamp_dof, zone)."""
    cw = u[..., sl("clamp")].astype(np.uint64)
    clamp = sum(cw[..., k] << np.uint64(32 * k) for k in range(cw.shape[-1]))
    clamp_dof = ((cw[..., :, None] >> np.arange(32, dtype=np.uint64)) & np.uint64(1)).astype(bool).reshape(
        cw.shape[:-1] + (-1,))[..., :nv]
    zw = u[..., sl("zone")].astype(np.uint64)
    zone = ((zw[..., :, None] >> np.arange(32, dtype=np.uint64)) & np.uint64(1)).astype(bool).reshape(
        zw.shape[:-1] + (-1,))[..., :nefc]
    return dict(clamp=clamp, clamp_dof=clamp_dof, zone=zone)


# --- Adjoint constants, debug layout & CUDA assembly ---

ADJ_ROWS_SKIPPED = 1 << 12
ADJ_REPLAY_MISMATCH = 1 << 13
NO_ROW = 1e30

ADJ_PROF_PHASES = ("record", "poses", "integrator", "solve_Q", "solve_H", "tree_down", "limits", "contact_setup",
                   "contact_rows", "contact_reduce", "tree_up", "compose", "io", "count_contacts",
                   "count_contacts_active", "count_limit_rows")
ADJ_PROF_PARTITION = 13
ADJ_PROF_DESIGN = dict(record="A0", poses="A3", integrator="A1", solve_Q="A1", solve_H="A2", tree_down="A3+A4",
                       limits="A5+A6", contact_setup="A5", contact_rows="A5+A6", contact_reduce="A6", tree_up="A7",
                       compose="A8", io="kernel")

DEBUG_FIELDS = (
    ("g_qpos_out", "nq"), ("g_qvel_out", "nv"),
    ("adj_qpos_int", "nq"), ("adj_qvel_int", "nv"), ("adj_qacc_adv", "nv"),
    ("y", "nv"), ("adj_qacc", "nv"), ("lam", "nv"), ("w_dir", "nv"),
    ("adj_qpos_M", "nq"), ("res_qpos_rne", "nq"), ("res_qpos_act", "nq"), ("res_qvel_rne", "nv"), ("res_qvel_act", "nv"),
    ("res_qpos_contact", "nq"), ("res_qvel_contact", "nv"), ("res_qpos_limit", "nq"), ("res_qvel_limit", "nv"),
    ("grad_qpos_in", "nq"), ("grad_qvel_in", "nv"), ("grad_ctrl_k", "nu"),
    ("resid", "nv"), ("resid_norm", 1), ("tau_norm", 1), ("id_norm", 1),
    ("ma_norm", 1),
    ("jtf_norm", 1),
    ("con_dist", "mc"), ("con_pos", ("mc", 3)), ("con_dist_bar", "mc"), ("con_pos_bar", ("mc", 3)),
    ("con_frame_bar", ("mc", 9)), ("con_x", ("mc", 4)), ("con_force", ("mc", 3)), ("con_br", "mc"),
    ("con_kink", "mc"), ("con_basis", "mc"), ("con_sin_free", "mc"),
    ("lim_x", "nv"), ("lim_force", "nv"), ("lim_kink", "nv"),
    ("body_q", ("nb", 4)), ("body_x", ("nb", 3)), ("geom_x", ("ng", 3)), ("geom_q", ("ng", 4)),
)


def debug_layout(m, maxcon_fn, max_contacts=None):
    """{name: (offset, length, shape)} of a -DDK_ADJ_DEBUG record (words; shape: decoded trailing shape), and length."""
    sizes = {"nq": m.nq, "nv": m.nv, "nu": m.nv - 6, "mc": max_contacts or maxcon_fn(m), "nb": m.nbody,
             "ng": len(collision_geoms(m))}
    out, off = {}, 0
    for name, n in DEBUG_FIELDS:
        unit, width = n if isinstance(n, tuple) else (n, 1)
        cnt = sizes[unit] if isinstance(unit, str) else unit
        shape = () if (cnt == 1 and width == 1) else ((cnt,) if width == 1 else (cnt, width))
        out[name], off = (off, cnt * width, shape), off + cnt * width
    return out, off


def decode_debug(arr, lay, nw):
    """-DDK_ADJ_DEBUG records (..., debug words) -> dict of arrays."""
    a = np.asarray(arr, np.float32)
    assert a.shape[-1] == nw, (a.shape, nw)
    return {k: a[..., o:o + n].reshape(a.shape[:-1] + shape) for k, (o, n, shape) in lay.items()}


def adj_header(lay, nw, hinge_dof0_line, pw):
    """Format the #define block of the adjoint header."""
    lines = [f"#define ADJ_ROWS_SKIPPED {ADJ_ROWS_SKIPPED}u", f"#define ADJ_REPLAY_MISMATCH {ADJ_REPLAY_MISMATCH}u",
             f"#define DBG_NO_ROW {NO_ROW:.0e}f", f"#define DBG_WORDS {nw}  // -DDK_ADJ_DEBUG record",
             f"#define NAPROF {len(ADJ_PROF_PHASES)}  // -DDK_PROFILE: PROF_PHASES"]
    lines += [f"#define APROF_{k.upper()} {i}" for i, k in enumerate(ADJ_PROF_PHASES)]
    lines.append(hinge_dof0_line)
    if len(pw) == 1:
        lines.append(f"#define ADJ_SOLIMP_POWER {pw[0].hex()}f  // {pw[0]:g}, every row's solimp power")
    lines += [f"#define DBG_{k.upper()} {o}" for k, (o, n, _) in lay.items()]
    return "\n" + "\n".join(lines) + "\n"


def build_adj_device(cu, forest=False):
    """Assemble ADJ_DEVICE from engine_common/adjoint_core.cuh and shared device fragments."""
    mid_b = (cu.load("components/bodies/free_gyro.cuh")
             + cu.section("engine/backward/adjoint_core.cuh", "mid_b_forest")) if forest else ""
    return (
        cu.render("engine/backward/adjoint_core.cuh", "head", FOREST=forest)
        + _structs.adj_struct(forest=forest)
        + "\n"
        + _linalg.adj_tri_device(forest=forest)
        + "\n"
        + _rb.ADJ_MATH_DEVICE
        + cu.render("engine/backward/adjoint_core.cuh", "pre_body_vjp", FOREST=forest)
        + _rb.body_local_vjp_device(gravcomp=forest)
        + cu.render("engine/backward/adjoint_core.cuh", "mid_a", FOREST=forest)
        + mid_b
        + _rb.adj_limits_device(forest=forest)
        + cu.render("engine/backward/adjoint_core.cuh", "contacts", FOREST=forest)
        + _rb.adj_debug_device(forest=forest)
        + cu.render("engine/backward/adjoint_core.cuh", "substep", FOREST=forest)
    )


# --- Step constants, helpers & CUDA assembly ---

STEP_PROF_PHASES = ("smooth", "qacc_smooth", "collision", "contact_jac", "rows", "newton_init", "newton_grad",
                    "newton_hessian", "newton_chol", "newton_linesearch", "newton_update", "integrate", "ls_jv_Mp",
                    "count_ls_steps",
                    "sm_kin", "sm_force", "sm_accum", "sm_crb",
                    "ni_matvec", "ni_rowsjv",
                    "ng_rows", "ng_jtf_conf", "ng_jtf_dof", "ng_jtf_scatter",
                    "ls_rowsjv", "ls_matvec",
                    "col_geom", "nh_conC", "nh_copy_dof", "col_broad")
STEP_PROF_PARTITION = 12
PAIR_LAYOUT = (("c_pword", "u", 1),)
SOLVER_LAYOUT = (
    ("c_binvw", "f", "nb"), ("c_dinvw", "f", "nv"), ("c_floss", "f", "nv"), ("c_jrange", "f", "nv2"),
    ("c_jlim", "f", "nv"), ("c_jsolref", "f", 2), ("c_jsolimp", "f", 5), ("c_dsolref", "f", 2), ("c_dsolimp", "f", 5),
    ("c_sopt", "f", 4))
EXTRA_HEADER = "DKC int c_dofbody[NV];\nDKC unsigned int c_ancmask[NB];\n"


def maxcon_override(default):
    """Return $DK_MAXCON override (with RuntimeWarning) or default."""
    if config.env.get("DK_MAXCON"):
        warnings.warn(f"DK_MAXCON={config.env['DK_MAXCON']} overrides the contact capacity (default {default}) of the "
                      "engine builds and the FFI library (an experiment switch)", RuntimeWarning, stacklevel=3)
        return int(config.env["DK_MAXCON"])
    return default


def max_support(m, extra_constants_fn, *, allow_empty=False):
    """Largest number of dofs a contact Jacobian can touch across all contact pairs."""
    dofbody, mask = extra_constants_fn(m)
    gen = (sum(1 for i in range(m.nv) if ((mask[b1] >> int(dofbody[i])) ^ (mask[b2] >> int(dofbody[i]))) & 1)
           for b1, b2 in ((m.geom_bodyid[m.pair_geom1[p]], m.geom_bodyid[m.pair_geom2[p]]) for p in range(m.npair)))
    return max(gen, default=0) if allow_empty else max(gen)


def hess_columns(kdof, passes=3, *, check_kdof=False):
    """Support pairs (a, b), b <= a < kdof, of the Hessian assembly per lane: [(lo, hi, table)]."""
    sets, lo = [], 0
    while lo < kdof:
        def lanes(hi):
            return sum(math.ceil((hi - max(lo, b)) / passes) for b in range(hi))
        if check_kdof:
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


def floor_geom(m, geom_type):
    """Index in the collision-geom table of the model's only plane, or -1 (none or several)."""
    planes = [i for i, g in enumerate(collision_geoms(m)) if geom_type[int(m.geom_type[g])] == 0]
    return planes[0] if len(planes) == 1 else -1


def extra_constants(m, *, allow_wide=False):
    """dof -> body map and per-body ancestor bitmasks (bit k: body k is the body or one of its ancestors)."""
    dofbody = np.asarray(m.dof_bodyid, np.float64)
    mask = [0] * m.nbody
    for b in range(m.nbody):
        k = b
        while k > 0:
            mask[b] |= 1 << k
            k = int(m.body_parentid[k])
    if allow_wide:
        if m.nbody > 64:
            return dofbody, np.asarray(mask, object)
        return dofbody, np.asarray(mask, np.uint64 if m.nbody > 32 else np.int64)
    return dofbody, np.asarray(mask, np.int64)


def build_step_device(cu, forest=False, *, obb_device="", convex_device=""):
    """Assemble STEP_DEVICE from engine_common/step_core.cuh and shared device fragments."""
    src = (
        cu.render("engine/forward/step_core.cuh", "dev_head", FOREST=forest)
        + _structs.sim_struct(forest=forest)
        + cu.render("engine/forward/step_core.cuh", "dev_collide", FOREST=forest)
        + _rb.STEP_IMPEDANCE_DEVICE
        + cu.render("engine/forward/step_core.cuh", "dev_pre_conjv", FOREST=forest)
        + _rb.con_jv_device(forest=forest)
        + cu.render("engine/forward/step_core.cuh", "dev_pre_roweval", FOREST=forest)
        + _rb.ROW_EVAL_DEVICE
        + cu.render("engine/forward/step_core.cuh", "dev_hess", FOREST=forest)
        + _rb.newton_common_device(forest=forest)
        + cu.render("engine/forward/step_core.cuh", "dev_tail", FOREST=forest)
    )
    if forest:
        src = src.replace("@@OBB_DEVICE@@", obb_device).replace("@@CONVEX_DEVICE@@", convex_device)
    return src.replace("@@PRIM_COLLIDE_DEVICE@@", _prim_collide_device(forest=forest))


def build_step_kernel(cu, forest=False):
    """Assemble STEP_KERNEL from engine_common/step_core.cuh, newton_ls.cuh, and split_structs."""
    return (
        cu.render("engine/forward/step_core.cuh", "kern_pre", FOREST=forest)
        + cu.load("solver/newton/newton_ls.cuh")
        + cu.render("engine/forward/step_core.cuh", "kern_post", FOREST=forest)
        + _structs.split_structs(forest=forest)
    )
