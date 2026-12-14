"""Mixed precision in the forest engine's forward step ($DK_MIXED=n, off by default).

After the float32 Newton solve, n steps of iterative refinement: the residual of MuJoCo's primal problem,
r = M qacc - qfrc_smooth - J' f(J qacc - aref), is computed with its cancelling sums in double precision (J qacc - aref
of the dof and contact rows, M qacc and J' f), and the correction H dq = -r is solved with the engine's own float32
Hessian factor at the current zones. This is the standard way to recover double-precision accuracy from a
single-precision solver; the inputs (M, J, aref, D, qfrc_smooth) stay float32. Equality and tendon rows enter the
residual in float32. The forward only: a step that records a tape (the adjoint's) is not refined, so the gradient is
the unrefined step's. Builds with NV <= 64 only (the nv128 path keeps its own solver)."""
import os

DEVICE = r"""
#ifndef DK_MIXED_DEVICE
#define DK_MIXED_DEVICE  // (forest_engine.mixed: iterative refinement of the Newton solve from a double residual)
#if DK_MIXED_DEBUG
__device__ unsigned dk_mx_dbg = 0u;
#endif
template <class S>
__device__ double mx_cdot(const S& s, int c, int d) {  // contact c's Jacobian row d times qacc, in double
  const int nd = s.con_nd[c];
  const float* J = s.con_J[c][d];
  const unsigned char* dof = s.con_dof[c];
  double a = 0.0;
  for (int k = 0; k < nd; k++) a += (double)J[k] * (double)s.qacc[dof[k]];
  return a;
}
template <class S>
__device__ void mx_jar(S& s, int lane) {  // jar = J qacc - aref of the dof and contact rows, in double, rounded once
  for (int r = lane; r < s.nefc; r += 32) {
    const int kind = s.efc_kind[r], a = s.efc_a[r], b = s.efc_b[r];
    double v;
    if (kind == 0) v = (double)s.qacc[a];
    else if (kind == 1) v = (double)b * (double)s.qacc[a];
    else if (kind == 2) {
      const double sg = (b & 1) ? -1.0 : 1.0;
#if HAS_CONDIM4
      if (b >= 4) v = mx_cdot(s, a, 0) + sg * (double)PMUS(s.con_pair[a]) * mx_cdot(s, a, 3);
      else
#endif
      v = mx_cdot(s, a, 0) + sg * (double)s.con_mu[a] * mx_cdot(s, a, 1 + (b >> 1));
    } else if (kind == 3) v = mx_cdot(s, a, 0);
    else if (kind == 4) v = mx_cdot(s, a, b);
    else continue;  // equality and tendon rows: refresh's float jar
    s.efc_jar[r] = (float)(v - (double)s.efc_aref[r]);
  }
  __syncwarp();
}
template <class S>
__device__ void mx_residual(S& s, int ncon, int lane, double (&res)[(NV + 31) / 32]) {
  // res = M qacc - qfrc_smooth - J' f for this lane's dofs, the forces in efc_jv (which this zeroes for the dof and contact
  // rows: newton_grad again before the Hessian). Before hessian(): its con_C shares storage with efc_jv and con_dot
  constexpr int ND = (NV + 31) / 32;
  double acc[ND];
#pragma unroll
  for (int t = 0; t < ND; t++) {
    const int i = lane + 32 * t;
    double a = 0.0;
#if DK_MIXED_DEBUG
    double ma_d = 0.0;
#endif
    if (i < NV) {
      const int ri = TRI(i, 0);
      for (int j = 0; j < NV; j++) a += (double)s.M[j <= i ? ri + j : TRI(j, 0) + i] * (double)s.qacc[j];
#if DK_MIXED_DEBUG
      ma_d = a;
#endif
      a -= (double)s.qsm[i];
      for (int r = 0; r < s.nefc_dof; r++) {
        if (s.efc_a[r] != i) continue;
        const int kind = s.efc_kind[r];
        if (kind == 0) a -= (double)s.efc_jv[r];
        else if (kind == 1) a -= (double)s.efc_b[r] * (double)s.efc_jv[r];
      }
      for (int c = 0; c < ncon; c++) {
        const int nd = s.con_nd[c];
        const unsigned char* dof = s.con_dof[c];
        for (int k = 0; k < nd; k++) {
          if (dof[k] != i) continue;
          float g[CD];
          con_force(s, s.efc_jv, c, g);
          for (int d = 0; d < CD; d++) a -= (double)s.con_J[c][d][k] * (double)g[d];
        }
      }
    }
#if DK_MIXED_DEBUG
    if (i < NV) {
      const double jtf_d = (ma_d - (double)s.qsm[i]) - a;   // J'f of the dof and contact rows, double
      const double dma = fabs(ma_d - (double)s.Ma[i]), djt = fabs(jtf_d - (double)s.tmp[i]);
      if ((dma > 1e-3 * (1.0 + fabs(ma_d)) || djt > 1e-3 * (1.0 + fabs(jtf_d))) && atomicAdd(&dk_mx_dbg, 1u) < 40u)
        printf("DK_MIXED_DEBUG block %d dof %d: Ma double %.6e float %.6e | J'f(dof+contact rows) double %.6e, all rows float %.6e | ncon %d nefc %d nefc_dof %d\n",
               (int)blockIdx.x, i, ma_d, (double)s.Ma[i], jtf_d, (double)s.tmp[i], ncon, s.nefc, s.nefc_dof);
    }
#endif
    acc[t] = a;
  }
  __syncwarp();
  // the remaining rows (equality, tendon) in float: their forces alone through rows_jtf
  for (int r = lane; r < s.nefc; r += 32)
    if (s.efc_kind[r] <= 4) s.efc_jv[r] = 0.f;
  __syncwarp();
  rows_jtf(s, s.efc_jv, s.tmp, lane);
#pragma unroll
  for (int t = 0; t < ND; t++) {
    const int i = lane + 32 * t;
    res[t] = i < NV ? acc[t] - (double)s.tmp[i] : 0.0;
  }
  __syncwarp();
}
#endif
"""

REFINE = r"""#if DK_MIXED
  if (!rec) {  // forest_engine.mixed: iterative refinement from a double residual (the forward without a tape)
    for (int pass = 0; pass < DK_MIXED; pass++) {
      refresh(s, lane);
#if !DK_MIXED_NOJAR
      mx_jar(s, lane);
#endif
      newton_grad(s, lane);  // the rows' forces at that jar into efc_jv, grad (float), J'f (float) into tmp
      double res[(NV + 31) / 32];
#if DK_MIXED_FGRAD  // (debug: the float gradient, i.e. one more plain Newton step)
#pragma unroll
      for (int t = 0; t < (NV + 31) / 32; t++) res[t] = lane + 32 * t < NV ? (double)s.grad[lane + 32 * t] : 0.0;
#else
      mx_residual(s, ncon, lane, res);
      newton_grad(s, lane);  // the forces again (mx_residual zeroed some), as the Hessian assembly finds them in the loop
#endif
      hessian(s, ncon, world, grp, lane);  // (its con_C shares storage with efc_jv and con_dot: last)
#pragma unroll
      for (int t = 0; t < (NV + 31) / 32; t++)
        if (lane + 32 * t < NV) s.p[lane + 32 * t] = (float)(-res[t]);
      __syncwarp();
      CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);
      for (int i = lane; i < NV; i += 32) s.qacc[i] += s.p[i];
      __syncwarp();
    }
    refresh(s, lane);  // Ma (implicitfast) and jar (the contact forces) at the refined qacc
#if !DK_MIXED_NOJAR
    mx_jar(s, lane);
#endif
  }
#endif
"""

POST_ANCHOR = "template <class S>\n__device__ void substep_post(S& s, int iterations, int lane, int* niter_out, float* rec) {\n"
NITER = "  if (niter_out && lane == 0) *niter_out = it;\n"


def passes():
    """$DK_MIXED: the number of refinement steps (0: off)."""
    try:
        return max(0, int(os.environ.get("DK_MIXED", "0") or 0))
    except ValueError:
        return 0


def hooks(m, part):
    """(anchor, replacement, count) for model_hooks.apply; nothing when off, for the nv128 path or the kinematics."""
    n = passes()
    if n <= 0 or part not in ("engine", "forward") or m.nv > 64:
        return ()
    dbg = "".join(f"#define {k} 1\n" for k in ("DK_MIXED_FGRAD", "DK_MIXED_NOJAR", "DK_MIXED_DEBUG") if os.environ.get(k, "0") not in ("", "0"))
    return ((POST_ANCHOR, f"#ifndef DK_MIXED\n#define DK_MIXED {n}\n#endif\n" + dbg + DEVICE + POST_ANCHOR, 1),
            (NITER, REFINE + NITER, 1))
