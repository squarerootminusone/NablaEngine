"""Elliptic friction cones in the G1-class engine: text edits of the forward for a model with
opt.cone = elliptic (none otherwise: the pyramidal text unchanged). MuJoCo Warp 3.17's semantics (mujoco_warp/_src
constraint.py _efc_contact, solver.py _eval_constraint, _eval_elliptic_*, curvature_terms,
_elliptic_hessian_entry_from_projections; Copyright 2025 The Newton Developers, Apache License 2.0), translated to this
engine's row-oriented Newton solver:"""
import mujoco
import numpy as np
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)


def applies(m):
    return int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)


def supported(m):
    """(ok, reason): the elliptic builds' model conditions."""
    for p in range(m.npair):
        d = int(m.pair_dim[p])
        if d not in (1, 3, 4):
            return False, f"pair {p}: condim {d} with the elliptic cone (1, 3 and 4 only)"
        if d >= 3 and m.pair_friction[p, 0] != m.pair_friction[p, 1]:
            return False, f"pair {p}: anisotropic sliding friction"
        if np.any(m.pair_solreffriction[p] != 0.0):
            return False, f"pair {p}: solreffriction"
    return True, ""


def isq(m):
    """MuJoCo Warp's opt.impratio_invsqrt as float32."""
    return np.float32(1.0 / np.sqrt(max(float(m.opt.impratio), mujoco.mjMINVAL)))


DEVICE = _cu.section("elliptic.cuh", "fwd_device")

ROWS3 = """        int nr = max(0, min(tri ? 3 : 1, NEFC - r0));  // rows beyond NEFC are dropped
        s.con_row[c] = r0; s.con_nrow[c] = nr;
        const float Dt = D / RMUL(ELL_ISQ, ELL_ISQ);  // friction rows: invweight / impratio (MuJoCo Warp's elliptic D)
// @slot anchor_rows
#pragma unroll
        for (int t = 0; t < 3; t++) {
          if (t >= nr) break;
          s.efc_kind[r0 + t] = tri ? 4 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = t ? Dt : D;
#if DK_ANCHOR
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] - ANC_K * k * imp * ast[t] : -k * imp * pos - bb * s.con_dot[c][0];
#else
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] : -k * imp * pos - bb * s.con_dot[c][0];
#endif
        }
"""
ROWS4 = """        int nr = max(0, min(tri ? (s.con_dim[c] == 4 ? 4 : 3) : 1, NEFC - r0));  // rows beyond NEFC are dropped
        s.con_row[c] = r0; s.con_nrow[c] = nr;
        const float Dt = D / RMUL(ELL_ISQ, ELL_ISQ);  // friction rows: invweight / impratio (MuJoCo Warp's elliptic D)
// @slot anchor_rows
#if ANC_SPIN
        const float f3 = PMUS(s.con_pair[c]) * s.con_anc[c][13];
#else
        const float f3 = PMUS(s.con_pair[c]);
#endif
        const float Dr = D / RMUL(RMUL(ELL_ISQ, ELL_ISQ), RMUL(mu, mu) / RMUL(f3, f3));  // the torsional row's
#pragma unroll
        for (int t = 0; t < 4; t++) {
          if (t >= nr) break;
          s.efc_kind[r0 + t] = tri ? 4 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = t == 3 ? Dr : (t ? Dt : D);
#if DK_ANCHOR
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] - ANC_K * k * imp * ast[t] : -k * imp * pos - bb * s.con_dot[c][0];
#else
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] : -k * imp * pos - bb * s.con_dot[c][0];
#endif
        }
"""


def hooks(m, step_text=None):
    """(anchor, replacement) edits of the composed forward + adjoint text for an elliptic model; () otherwise."""
    if not applies(m):
        return ()
    ok, why = supported(m)
    if not ok:
        raise ValueError(f"elliptic cone: {why}")
    v = isq(m)
    c4 = bool((np.asarray(m.pair_dim) == 4).any())
    nt, nc = (4, 10) if c4 else (3, 6)
    return (
        ("#define NPAIR ", f"#define ELLIPTIC 1  // elliptic friction cones (g1_engine.elliptic)\n"
                           f"#define ELL_ISQ {float(v)!r}f  // MuJoCo Warp's impratio_invsqrt (float32)\n"
                           f"#define ELL_NT {nt}  // frame rows per contact (4: condim 4)\n"
                           f"#define ELL_NC {nc}  // Hessian coefficients per contact\n"
                           f"#define NPAIR "),
        ("    float con_C[MAXCON][5];    // Hessian coefficients on (n n, n t1, t1 t1, n t2, t2 t2), see the Newton loop\n",
         f"    float con_C[MAXCON][{nc}];    // Hessian coefficients (elliptic: ell_coef's order)\n"),
        ("    float con_C[NC][5];  // the Hessian assembly only",
         f"    float con_C[NC][{nc}];  // (elliptic: ell_coef's coefficients) the Hessian assembly only"),
        ("// row cost derivative s'(x), curvature (D on the quadratic zone, else 0) and cost s(x)\n",
         DEVICE + "// row cost derivative s'(x), curvature (D on the quadratic zone, else 0) and cost s(x)\n"),
        ("  float D = s.efc_D[r], F = row_floss(s, r);\n  *cost = row_cost(row_piece(r, x, D, F, ds, dd), x, D, F);\n",
         "  if (s.efc_kind[r] == 4) {  // elliptic: per contact (at the rows' jar in s)\n"
         "    float f;\n    ell_row(s, r, &f, cost);\n    *ds = -f; *dd = 0.f;\n    return;\n  }\n"
         "  float D = s.efc_D[r], F = row_floss(s, r);\n  *cost = row_cost(row_piece(r, x, D, F, ds, dd), x, D, F);\n"),
        ("  float mu = s.con_dim[c] == 3 ? s.con_mu[c] : 0.f;\n  g[0] = f0 + f1 + f2 + f3; g[1] = mu * (f0 - f1); "
         "g[2] = mu * (f2 - f3);\n",
         ("  g[0] = f0; g[1] = f1; g[2] = f2; g[3] = nr > 3 ? fr[3] : 0.f;  // elliptic rows: one per frame direction\n"
          if c4 else "  (void)f3;\n  g[0] = f0; g[1] = f1; g[2] = f2;  // elliptic rows: one per frame direction\n")),
        ("    } else val = s.con_dot[a][0];\n",
         "    } else if (kind == 4) val = s.con_dot[a][b];  // elliptic: the frame row\n    else val = s.con_dot[a][0];\n"),
        ("  float ds, dd;\n  return row_piece(r, x, s.efc_D[r], row_floss(s, r), &ds, &dd);\n",
         "  if (s.efc_kind[r] == 4) {  // elliptic (tape bits): normal row = bottom zone, first tangent row = cone zone\n"
         "    float f, c;\n    const int z = ell_row(s, r, &f, &c), t = s.efc_b[r];\n"
         "    return (t == 0 && z == 1) || (t == 1 && z == 2) ? 1 : 0;\n  }\n"
         "  float ds, dd;\n  return row_piece(r, x, s.efc_D[r], row_floss(s, r), &ds, &dd);\n"),
        ("    int r0 = ndof + c + 3 * (ntri + __popc(b3 & below));\n",
         "    int r0 = ndof + c + 2 * (ntri + __popc(b3 & below));  // (elliptic: 3 rows per condim-3 contact)\n"),
        ("    int need = ndof + ncon + 3 * ntri;\n", "    int need = ndof + ncon + 2 * ntri;\n"),
        ("        iw = contact_invw(pr, mu);\n",
         "        iw = RADD(c_binvw[c_gbody[PG1(pr)]], c_binvw[c_gbody[PG2(pr)]]);  // elliptic: no pyramid scaling\n"),
        ("""        int nr = max(0, min(tri ? 4 : 1, NEFC - r0));  // rows beyond NEFC are dropped
        s.con_row[c] = r0; s.con_nrow[c] = nr;
#pragma unroll
        for (int t = 0; t < 4; t++) {
          if (t >= nr) break;
          float sg = (t & 1) ? -1.f : 1.f;
          float vel = tri ? s.con_dot[c][0] + sg * mu * s.con_dot[c][1 + (t >> 1)] : s.con_dot[c][0];
          s.efc_kind[r0 + t] = tri ? 2 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = D; s.efc_aref[r0 + t] = -k * imp * pos - bb * vel;
        }
""",
         ROWS4 if c4 else ROWS3),
        ("""      int r0 = s.con_row[c], nr = s.con_nrow[c];
      float d[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {  // curvatures; the loads read a valid row either way (con_row is set only when
        int r = nr > k ? r0 + k : 0;  // nr > 0), so there are no branches
        float jar = s.efc_jar[r], D = s.efc_D[r];
        d[k] = nr > k && jar < 0.f ? D : 0.f;
      }
      float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3], mu = s.con_dim[c] == 3 ? s.con_mu[c] : 0.f;
      s.con_C[c][0] = d0 + d1 + d2 + d3;
      s.con_C[c][1] = mu * (d0 - d1); s.con_C[c][2] = mu * mu * (d0 + d1);
      s.con_C[c][3] = mu * (d2 - d3); s.con_C[c][4] = mu * mu * (d2 + d3);
      on = d0 + d1 + d2 + d3 != 0.f;  // C_nn is the sum of the curvatures
""",
         """      on = ell_coef(s, c, s.con_C[c]);  // elliptic: the contact's block (g1_engine.elliptic)
"""),
        ("        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2, g1 = C[1] * j0 + C[2] * j1, g2 = C[3] * j0 + C[4] * j2;\n",
         ("        const float* Jr = s.con_J[cc][3];  // condim 4: the torsional row's couplings (C[6..9])\n"
          "        const float j3 = Jr[b];\n"
          "        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2 + C[6] * j3, g1 = C[1] * j0 + C[2] * j1 + C[5] * j2 + C[8] * j3,\n"
          "              g2 = C[3] * j0 + C[4] * j2 + C[5] * j1 + C[9] * j3, g3 = C[6] * j0 + C[8] * j1 + C[9] * j2 + C[7] * j3;\n")
         if c4 else
         ("        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2, g1 = C[1] * j0 + C[2] * j1 + C[5] * j2,\n"
          "              g2 = C[3] * j0 + C[4] * j2 + C[5] * j1;  // (elliptic: the cone's t1 t2 coupling)\n")),
        ("        refact = zchanged;\n",
         "        refact = zchanged || ell_any_cone(s, lane);  // (a cone contact's curvature: re-factor at the final point)\n"),
    )


ADJ_CORE = _cu.section("elliptic.cuh", "adj_core")
ADJ_DEVICE = ADJ_CORE + _cu.section("elliptic.cuh", "adj")
ADJ_DEVICE4 = ADJ_CORE + _cu.section("elliptic.cuh", "adj4")


def adj_hooks(m):
    """The adjoint's edits for an elliptic model (adjoint.cuda_source, with hooks()); () otherwise."""
    if not applies(m):
        return ()
    c4 = bool((np.asarray(m.pair_dim) == 4).any())
    call = ("  float AWv[3], AWa[3], AWl[3];  // (condim 4: the torsional row's angular weights, condim4's cs words)\n"
            "  contact_psi_vjp_ell4(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,"
            " Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n" if c4 else
            "  contact_psi_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n")
    return (
        ("__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,\n",
         (ADJ_DEVICE4 if c4 else ADJ_DEVICE) + "__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair,"
         " int slot, unsigned zone, float* cs,\n"),
        ("  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);\n",
         "  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, RADD(c_binvw[b1], c_binvw[b2]), ri);  // (elliptic invweight)\n"),
        ("  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n",
         call),
        ("    const int r0 = nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row\n",
         "    const int r0 = nlim + c + 2 * (ntri + __popc(b3 & below));  // the contact's first row (elliptic: 3 rows)\n"),
        ("      const int nr = min(dim == 3 ? 4 : 1, NEFC - r0), w = r0 >> 5;\n",
         "      const int nr = min(dim == 3 ? 3 : 1, NEFC - r0), w = r0 >> 5;\n"),
    )
