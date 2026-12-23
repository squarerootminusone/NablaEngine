"""CUDA source of the G1 engine's analytic adjoint: the VJP of a control step from its forward tape."""

import numpy as np

from nablaengine.dual import DUAL_DEVICE
from nablaengine.engine_common import linalg as _linalg, rigid_body as _rb, structs as _structs
from nablaengine.g1_engine import adjoint_contact, condim4, elliptic, model_hooks, motor_hooks, source, step, tape
from nablaengine import _patch

ADJ_ROWS_SKIPPED = 1 << 12
ADJ_REPLAY_MISMATCH = 1 << 13
NO_ROW = 1e30

PROF_PHASES = ("record", "poses", "integrator", "solve_Q", "solve_H", "tree_down", "limits", "contact_setup",
               "contact_rows", "contact_reduce", "tree_up", "compose", "io", "count_contacts",
               "count_contacts_active", "count_limit_rows")
PROF_PARTITION = 13
PROF_DESIGN = dict(record="A0", poses="A3", integrator="A1", solve_Q="A1", solve_H="A2", tree_down="A3+A4",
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


def debug_layout(m, max_contacts=None):
    """{name: (offset, length, shape)} of a -DDK_ADJ_DEBUG record (words; shape: the decoded trailing shape), and its
    length."""
    sizes = {"nq": m.nq, "nv": m.nv, "nu": m.nv - 6, "mc": max_contacts or step.maxcon(m), "nb": m.nbody,
             "ng": len(step.collision_geoms(m))}
    out, off = {}, 0
    for name, n in DEBUG_FIELDS:
        unit, width = n if isinstance(n, tuple) else (n, 1)
        cnt = sizes[unit] if isinstance(unit, str) else unit
        shape = () if (cnt == 1 and width == 1) else ((cnt,) if width == 1 else (cnt, width))
        out[name], off = (off, cnt * width, shape), off + cnt * width
    return out, off


def decode_debug(arr, m, max_contacts=None):
    """-DDK_ADJ_DEBUG records (..., debug words) -> dict of arrays (leading shape kept; scalars per record, per-contact
    vectors as (..., maxcon, width))."""
    lay, nw = debug_layout(m, max_contacts)
    a = np.asarray(arr, np.float32)
    assert a.shape[-1] == nw, (a.shape, nw)
    return {k: a[..., o:o + n].reshape(a.shape[:-1] + shape) for k, (o, n, shape) in lay.items()}


def solimp_powers(m):
    """The solimp powers of the model's constraint rows as the engine packs them (float32): the hinge limits'
    (step.pair_constants: c_jsolimp, one set for all joints) and the contact pairs' parameter sets (c_pset)."""
    sets = np.asarray(step.pair_param_sets(m)[0], np.float32)
    fl = {float(np.float32(x)) for x in m.dof_solimp[m.dof_frictionloss > 0, 4]}
    return sorted({float(np.float32(m.jnt_solimp[1][4]))} | {float(x) for x in sets[:, 3 + 4]} | fl)


def header(m):
    """#defines of the adjoint (stage, options, debug layout, the model's solimp power); asserts the mjlab-only scope."""
    has_box, box_ok, _ = model_hooks.box_pairs(m)
    assert not has_box or box_ok, "the adjoint has box contacts with planes and boxes only (model_hooks)"
    assert m.nu == m.nv - 6, "one position actuator per hinge dof"
    lay, nw = debug_layout(m)
    lines = [f"#define ADJ_ROWS_SKIPPED {ADJ_ROWS_SKIPPED}u", f"#define ADJ_REPLAY_MISMATCH {ADJ_REPLAY_MISMATCH}u",
             f"#define DBG_NO_ROW {NO_ROW:.0e}f", f"#define DBG_WORDS {nw}  // -DDK_ADJ_DEBUG record",
             f"#define NAPROF {len(PROF_PHASES)}  // -DDK_PROFILE: PROF_PHASES"]
    lines += [f"#define APROF_{k.upper()} {i}" for i, k in enumerate(PROF_PHASES)]
    dof0 = int(m.body_dofadr[2]) - 2
    assert m.body_dofadr[1] == 0 and m.body_dofnum[1] == 6 and all(
        m.body_dofnum[b] == 1 and m.body_dofadr[b] == b + dof0 for b in range(2, m.nbody)), \
        "a free root (dofs 0-5), then one hinge dof per body, in body order"
    lines.append(f"#define ADJ_HINGE_DOF0 {dof0}  // the hinge dof of body b >= 2 is b + ADJ_HINGE_DOF0")
    pw = solimp_powers(m)
    if len(pw) == 1:
        lines.append(f"#define ADJ_SOLIMP_POWER {pw[0].hex()}f  // {pw[0]:g}, every row's solimp power")
    lines += [f"#define DBG_{k.upper()} {o}" for k, (o, n, _) in lay.items()]
    return "\n" + "\n".join(lines) + "\n"


from nablaengine import _cuh
_cu = _cuh.here(__file__)

ADJ_DEVICE = (
    _cu.render("engine_common/adjoint_core.cuh", "head", FOREST=False)
    + _structs.adj_struct(forest=False)
    + "\n"
    + _linalg.adj_tri_device(forest=False)
    + "\n"
    + _rb.ADJ_MATH_DEVICE
    + _cu.render("engine_common/adjoint_core.cuh", "pre_body_vjp", FOREST=False)
    + _rb.body_local_vjp_device(gravcomp=False)
    + _cu.render("engine_common/adjoint_core.cuh", "mid_a", FOREST=False)
    + _rb.adj_limits_device(forest=False)
    + _cu.render("engine_common/adjoint_core.cuh", "contacts", FOREST=False)
    + _rb.adj_debug_device(forest=False)
    + _cu.render("engine_common/adjoint_core.cuh", "substep", FOREST=False)
)

ADJ_KERNEL = _cu.render("engine_common/adjoint_core.cuh", "kernel", FOREST=False)



from nablaengine.engine_common.capbox_dual import (  # noqa: F401
    ADJ_CAPBOX_DUAL,
    ADJ_CAPBOX_DUAL_LOOP,
    ADJ_CAPBOX_DUAL_TREE,
    CBTER_DIR_VJP,
    CBTER_DIR_VJP_TREE,
    capbox_dual_source,
)

ADJ_TERRAIN_HOOKS = (
    ("""// adj_contact_geom for contact (pair, slot) of the engine's pair table""",
     adjoint_contact.TERRAIN_DEVICE.lstrip("\n") + """
// adj_contact_geom for contact (pair, slot) of the engine's pair table"""),
    ("""  int g1 = PG1(pair), g2 = PG2(pair);
  return adj_contact_geom(""",
     """  if (pair >= NPAIR)
    return adj_terrain_geom(slot, 0u, c_gtype[PG2(pair)], c_gsize + 3 * PG2(pair), gx[PG2(pair)], gq[PG2(pair)], dist,
                            pos, fr, nu, cot, gb);
  int g1 = PG1(pair), g2 = PG2(pair);
  return adj_contact_geom("""),
    ("""  unsigned con[(MAXCON + 1) / 2];  // the record's contact table: pair | slot << 9 per 16 bits
""",
     """  unsigned con[(MAXCON + 1) / 2];  // the record's contact table: pair | slot << 10 per 16 bits (terrain build)
  unsigned telem[(MAXCON + 1) / 2];  // the contacts' terrain elements, 16 bits each
"""),
    ("""  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
""",
     """  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));
  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.telem[i] = __float_as_uint(__ldcs(rec + OFF_TELEM + i));
"""),
    ("""    const int pair = e & 511u, slot = e >> 9, dim = on ? PDIM(pair) : 0;""",
     """    const unsigned x = on ? (s.telem[c >> 1] >> (16 * (c & 1))) & 0xFFFFu : 0u;
    const int pair = e & 1023u, slot = (int)(e >> 10 | x << 8), dim = on ? PDIM(pair) : 0;"""),
    ("""      const int pair = (s.con[c >> 1] >> (16 * (c & 1))) & 511u;""",
     """      const int pair = (s.con[c >> 1] >> (16 * (c & 1))) & 1023u;"""),
)


ADJ_NATIVE_HOOKS = (
    ("""  unsigned telem[(MAXCON + 1) / 2];  // the contacts' terrain elements, 16 bits each
""",
     """  unsigned telem[(MAXCON + 1) / 2];  // the contacts' terrain elements, 16 bits each
  unsigned taux[MAXCON];  // native heightfield contacts: the candidate ids
"""),
    ("""  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.telem[i] = __float_as_uint(__ldcs(rec + OFF_TELEM + i));
""",
     """  for (int i = lane; i < (MAXCON + 1) / 2; i += 32) s.telem[i] = __float_as_uint(__ldcs(rec + OFF_TELEM + i));
  for (int i = lane; i < MAXCON; i += 32) s.taux[i] = __float_as_uint(__ldcs(rec + OFF_TAUX + i));
"""),
    ("""// a geom's pose cotangent (xbar, tbar = gb + 6 j of adj_contact_geom) onto its body's:""",
     """// adj_pair_geom with a terrain contact's candidate id
__device__ __forceinline__ int adj_pair_geom_aux(int pair, int slot, unsigned aux, const float (*gx)[3],
                                                 const float (*gq)[4], float* dist, float* pos, float* fr, float* nu,
                                                 const float* cot, float* gb) {
  if (pair >= NPAIR)
    return adj_terrain_geom(slot, aux, c_gtype[PG2(pair)], c_gsize + 3 * PG2(pair), gx[PG2(pair)], gq[PG2(pair)], dist,
                            pos, fr, nu, cot, gb);
  return adj_pair_geom(pair, slot, gx, gq, dist, pos, fr, nu, cot, gb);
}

// a geom's pose cotangent (xbar, tbar = gb + 6 j of adj_contact_geom) onto its body's:"""),
    ("""adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr)""",
     """adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr)"""),
    ("""adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb)""",
     """adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb)"""),
)

ADJ_TREE_CHOL_HOOKS = (
    ("  tri_solve_packed(s.L, s.y, lane);\n", "  chol_tree_solve(s.L, s.y, lane);  // (DK_TREE_CHOL: L_Q is R)\n"),
    ("    tri_mul_llt(s.L, s.a, s.tmp, s.did, lane);\n",
     "    tri_mul_rtr(s.L, s.a, s.tmp, s.did, lane);  // (DK_TREE_CHOL: L_Q is R)\n"),
)
ADJ_TREE_CHOL_NEWTON_HOOKS = (
    ("  tri_solve_packed(s.L, s.lam, lane);\n", "  chol_tree_solve(s.L, s.lam, lane);  // (DK_TREE_CHOL: L_H is R)\n"),
)


def tree_chol_hooks(m):
    """The adjoint's DK_TREE_CHOL hooks for model m (() when off; the forward's: step.tree_chol_hooks)."""
    st = step.tree_chol_stages(m)
    if st is None:
        return ()
    return ADJ_TREE_CHOL_HOOKS + (ADJ_TREE_CHOL_NEWTON_HOOKS if st["newton"] else ())


from nablaengine.engine_common.helpers import (  # noqa: F401 (re-exported API)
    ADJ_BOUNDS_BLOCK,
    ADJ_KERNEL_DECL,
    with_adj_bounds,
)


def cuda_source(m, max_contacts=None, terrain=None, params=None, max_rows=None, motor=None, bam=None):
    """The device code of the forward and the adjoint as one compilation unit, with k_adjoint's launch helpers
    (adj_launch_smem; no __global__ forward kernel, no host main). terrain: (TerrainConfig, robot geoms) for a terrain
    build (nablaengine.terrain; step.step_header). Models outside the G1's structure get model_hooks' edits. params:
    a nablaengine.params.PhysicsParams (per-world parameters: world_params; none: the text unchanged). max_contacts,
    max_rows: the capacities per world (step.check_capacity; None: the defaults, the text unchanged). motor: a
    nablaengine.motor.MotorLimits (torque-speed limits: motor_hooks; None: the text unchanged). $DK_TREE_CHOL
    (step.tree_chol; default 0: the text unchanged) applies the tree-sparse factorizations' hooks. bam: a
    nablaengine.actuators.Bam (the BAM servo model's forward: bam_hooks; None: the text unchanged)."""
    step.check_capacity(m, max_contacts, max_rows, terrain)
    condim4.check(m, terrain, params)
    maxd = source.max_depth(m)
    adj = adjoint_contact.source(m) + ADJ_DEVICE + ADJ_KERNEL
    if terrain is not None:
        adj = _patch.apply(adj, ADJ_TERRAIN_HOOKS)
        adj = _patch.apply(adj, (
            ("__device__ __noinline__ int adj_terrain_geom(", DUAL_DEVICE + capbox_dual_source() + CBTER_DIR_VJP_TREE
             + "__device__ __noinline__ int adj_terrain_geom("),
            ("  if (!cot) return br;\n  const float* pb = cot + 1;\n",
             "  if (!cot) return br;\n" + ADJ_CAPBOX_DUAL_TREE + "  const float* pb = cot + 1;\n")))
        adj = step.object_hooks(adj, step.OBJECT_ADJ_HOOKS, terrain)
        if terrain[0].mode == "native":
            adj = _patch.apply(adj, ADJ_NATIVE_HOOKS)
    src = model_hooks.apply(condim4.apply(_patch.apply(
        source.header(m, maxd, 1) + step.EXTRA_HEADER + step.step_header(m, max_contacts, terrain, max_rows)
        + tape.header(m, max_contacts, tape.kind(terrain), max_rows, motor is not None) + header(m) + source.DEVICE
        + step.terrain_source(step.STEP_DEVICE + step.STEP_KERNEL, terrain) + adj,
        step.capacity_hooks(m, max_rows, terrain) + elliptic.hooks(m, step.STEP_DEVICE + step.STEP_KERNEL)
        + elliptic.adj_hooks(m) + motor_hooks.hooks(m, motor)), m), m)
    import mujoco
    if terrain is not None and any(int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_BOX for g, _, _ in terrain[1]):
        src = _patch.apply(src, model_hooks.terrain_box_geom_hooks(m))
    robot_cb, terrain_cb = "cbt_dir_vjp(" in src, "cbter_dir_vjp(" in src
    if robot_cb or terrain_cb:
        src = _patch.apply(src, model_hooks.capbox_coop_hooks(model_hooks.tree_coop_dispatch(robot_cb, terrain_cb),
                                                                    model_hooks.tree_coop_dev(robot_cb)))
    src = _patch.apply(src, step.tree_chol_hooks(m) + tree_chol_hooks(m))
    from nablaengine.g1_engine import world_params
    from nablaengine.model import invweight
    src = invweight.apply(src, m, step.collision_geoms(m))
    src = world_params.apply(src, m, params, "engine", terrain[0].com_words() if terrain is not None else 3)
    if bam is not None:
        from nablaengine._optional import BAM, load
        bam_hooks = load("nablaengine.g1_engine", BAM, "bam_hooks")
        src = bam_hooks.engine(src, bam, m.nv)
    from nablaengine.g1_engine import exact_replay, replay_guard
    src = exact_replay.apply(src, m)
    return replay_guard.apply(src, m, terrain)


def engine_constants(m, foot_pairs, terrain=None, com_body=None):
    """(constants as one float32 array, [(symbol, kind, count, width)] in packing order, sizes) for the host loader
    (scripts/engine_step_check.py loader()), as engine_step_check packs them (terrain: as cuda_source; com_body:
    source.constants')."""
    c1, _ = source.constants(m, com_body)
    c2 = step.pair_constants(m, foot_pairs, terrain)
    dofbody, mask = step.extra_constants(m)
    halves, alay = step.ancmask_packed(m, mask)
    consts = np.concatenate([c1, c2, dofbody.astype(np.float32), halves])
    sizes = {"nb": m.nbody, "nv": m.nv, "one": 1, "nv2": 2 * m.nv}
    lays = (list(source.const_layout(m)) + [(s, k, n, 1) for s, k, n in step.const_layout(m, terrain)]
            + [("c_dofbody", "i", "nv", 1), alay])
    from nablaengine.g1_engine import mesh
    mc = mesh.constants(m)
    if mc:
        consts = np.concatenate([consts] + mc)
        lays += [(s, k, n, 1) for s, k, n in mesh.layout(m)]
    return consts, lays, sizes
