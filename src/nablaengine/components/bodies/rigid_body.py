"""Shared rigid-body, solver, adjoint, and split-ordering CUDA primitives for forest_engine and g1_engine."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

ACCUMULATE_DEVICE = _cu.section("rigid_body.cuh", "accumulate")
BODY_INERTIA_DEVICE = _cu.section("rigid_body.cuh", "body_inertia")
BODY_IPOS_DEVICE = _cu.section("rigid_body.cuh", "body_ipos")
ORDER_WORLD_DEVICE = _cu.section("rigid_body.cuh", "order_world")

STEP_IMPEDANCE_DEVICE = _cu.section("solver/newton/solver_common.cuh", "step_impedance")
ROW_EVAL_DEVICE = _cu.section("solver/newton/solver_common.cuh", "row_eval")

ADJ_MATH_DEVICE = _cu.section("engine/backward/adjoint_common.cuh", "adj_math")


def body_force_device(gravcomp=False):
    """body_force: Newton-Euler force F and moment N about the body origin for body b."""
    force_lines = (
        "  float m = c_mass[b], gc = c_gcomp[b];  // gravcomp: the force m (a - g) + gc m g (A holds a - g)\n"
        "  for (int k = 0; k < 3; k++) F[k] = m * (A[k] + u[k] + u2[k] + gc * c_grav[k]);\n"
    ) if gravcomp else (
        "  float m = c_mass[b];\n"
        "  for (int k = 0; k < 3; k++) F[k] = m * (A[k] + u[k] + u2[k]);\n"
    )
    return _cu.section("rigid_body.cuh", "body_force").replace("@@FORCE_LINES@@", force_lines, 1)


def body_local_vjp_device(gravcomp=False):
    """inert_mul + body_local_vjp (A4 per-body RNE VJP)."""
    f1_line = (
        "  for (int k = 0; k < 3; k++) F1[k] = m * (A[k] + t[k] + wwc[k] + c_gcomp[b] * c_grav[k]);  // (gravcomp: body_force)\n"
    ) if gravcomp else (
        "  for (int k = 0; k < 3; k++) F1[k] = m * (A[k] + t[k] + wwc[k]);\n"
    )
    return _cu.section("engine/backward/adjoint_common.cuh", "body_local_vjp").replace("@@F1_LINE@@", f1_line, 1)


def adj_limits_device(forest=False):
    """adj_row_impedance + adj_limits<DBG>."""
    q_idx = "DQADR(i)" if forest else "i + 1"
    on_cond = (
        "i0 + lane < NV && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f"
        if forest else
        "i0 + lane < NV && i >= 6 && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f"
    )
    hdr_expr = "((unsigned)s.hdr >> 18) & 63u" if forest else "((unsigned)s.hdr >> 16) & 255u"
    return (
        _cu.section("engine/backward/adjoint_common.cuh", "adj_limits")
        .replace("@@Q_IDX@@", q_idx, 1)
        .replace("@@ON_COND@@", on_cond, 1)
        .replace("@@HDR_EXPR@@", hdr_expr, 1)
    )


def adj_debug_device(forest=False):
    """dbg_put, dbg_qpos, adj_residual under #ifdef DK_ADJ_DEBUG."""
    stride = "NCH" if forest else "3"
    return _cu.section("engine/backward/adjoint_common.cuh", "adj_debug").replace("@@STRIDE@@", stride, 1)


def con_jv_device(forest=False):
    """efc_D, dk_is_ptr, and con_jv (contact Jacobian-vector product)."""
    cd = "CD" if forest else "3"
    return _cu.section("solver/newton/solver_common.cuh", "con_jv").replace("@@CD@@", cd)


def newton_common_device(forest=False):
    """row_zone, zone_word, tape_put, newton_grad, matvec."""
    efc_bits = "EFC_BITS" if forest else "8"
    return _cu.section("solver/newton/solver_common.cuh", "newton_common").replace("@@EFC_BITS@@", efc_bits, 1)
