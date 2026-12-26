"""Elliptic friction cones: MuJoCo Warp 3.17's semantics translated to the row-oriented Newton solver.
Applied by adjoint.cuda_source after model_hooks for models with opt.cone = elliptic (pyramidal text unchanged).
step.pair_param_sets floors friction values at MJ_MINMU = 1e-5 for elliptic models."""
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
        if d not in (1, 3, 4, 6):
            return False, f"pair {p}: condim {d} with the elliptic cone (1, 3, 4 and 6 only)"
        if d >= 3 and m.pair_friction[p, 0] != m.pair_friction[p, 1]:
            return False, f"pair {p}: anisotropic sliding friction"
        if np.any(m.pair_solreffriction[p] != 0.0):
            return False, f"pair {p}: solreffriction"
    return True, ""


def isq(m):
    """MuJoCo Warp's opt.impratio_invsqrt as float32."""
    return np.float32(1.0 / np.sqrt(max(float(m.opt.impratio), mujoco.mjMINVAL)))


DEVICE = _cu.section("elliptic.cuh", "fwd_device")
ADJ_CORE = _cu.section("elliptic.cuh", "adj_core")
ADJ_DEVICE = ADJ_CORE + _cu.section("elliptic.cuh", "adj")
ADJ_DEVICE4 = ADJ_CORE + _cu.section("elliptic.cuh", "adj4")
ADJ_DEVICE6 = _cu.section("elliptic.cuh", "adj6")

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
# condim-6 builds: ROWS4 with the rolling rows (no anchors there)
ROWS6 = """        int nr = max(0, min(tri ? (s.con_dim[c] == 4 ? 4 ROLL_NR(s.con_pair[c]) : 3) : 1, NEFC - r0));  // rows beyond NEFC are dropped
        s.con_row[c] = r0; s.con_nrow[c] = nr;
        const float Dt = D / RMUL(ELL_ISQ, ELL_ISQ);  // friction rows: invweight / impratio (MuJoCo Warp's elliptic D)
#pragma unroll
        for (int t = 0; t < 6; t++) {
          if (t >= nr) break;
          const float ft = t < 3 ? mu : (t == 3 ? PMUS(s.con_pair[c]) : PMUR(s.con_pair[c]));  // the row's friction
          s.efc_kind[r0 + t] = tri ? 4 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = t == 0 ? D : (t < 3 ? Dt : D / RMUL(RMUL(ELL_ISQ, ELL_ISQ), RMUL(mu, mu) / RMUL(ft, ft)));
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] : -k * imp * pos - bb * s.con_dot[c][0];
        }
"""

CON_FORCE_OLD = """  float mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f;
  g[0] = f0 + f1 + f2 + f3; g[1] = mu * (f0 - f1); g[2] = mu * (f2 - f3);
#if HAS_CONDIM4
  float f4 = nr > 4 ? fr[4] : 0.f, f5 = nr > 5 ? fr[5] : 0.f;
  g[0] += f4 + f5; g[3] = PMUS(s.con_pair[c]) * (f4 - f5);
#endif
"""
CON_FORCE_NEW = """  g[0] = f0; g[1] = f1; g[2] = f2;  // elliptic rows: one per frame direction
#if HAS_CONDIM4
  g[3] = f3;  // (condim 4: the torsional row)
#else
  (void)f3;
#endif
"""

CON_FORCE_NEW6 = CON_FORCE_NEW.replace("  g[3] = f3;  // (condim 4: the torsional row)\n",
                                       "  g[3] = f3;  // (condim 4: the torsional row)\n"
                                       "  g[4] = nr > 4 ? fr[4] : 0.f; g[5] = nr > 5 ? fr[5] : 0.f;  // (condim 6: the rolling rows)\n")

COEF_OLD = """      int r0 = s.con_row[c], nr = s.con_nrow[c];
      float d[2 * CD - 2];
#pragma unroll
      for (int k = 0; k < 2 * CD - 2; k++) {  // curvatures; the loads read a valid row either way (con_row is set only when
        int r = nr > k ? r0 + k : 0;  // nr > 0), so there are no branches
        float jar = s.efc_jar[r], D = s.efc_D[r];
        d[k] = nr > k && jar < 0.f ? D : 0.f;
      }
      float d0 = d[0], d1 = d[1], d2 = d[2], d3 = d[3], mu = s.con_dim[c] >= 3 ? s.con_mu[c] : 0.f;
      s.con_C[c][0] = d0 + d1 + d2 + d3;
      s.con_C[c][1] = mu * (d0 - d1); s.con_C[c][2] = mu * mu * (d0 + d1);
      s.con_C[c][3] = mu * (d2 - d3); s.con_C[c][4] = mu * mu * (d2 + d3);
#if HAS_CONDIM4  // the spin rows n +- mus r (r: the normal's angular row)
      {
        const float mus = s.con_dim[c] == 4 ? PMUS(s.con_pair[c]) : 0.f;
        s.con_C[c][0] += d[4] + d[5];
        s.con_C[c][5] = mus * (d[4] - d[5]); s.con_C[c][6] = mus * mus * (d[4] + d[5]);
      }
#endif
#if HAS_CONDIM6 && !defined(ELLIPTIC)  // the rolling rows n +- mur r_t (r_t: the tangents' angular rows)
      {
        const float mur = nr > 6 ? PMUR(s.con_pair[c]) : 0.f;
        s.con_C[c][0] += d[6] + d[7] + d[8] + d[9];
        s.con_C[c][7] = mur * (d[6] - d[7]); s.con_C[c][8] = mur * mur * (d[6] + d[7]);
        s.con_C[c][9] = mur * (d[8] - d[9]); s.con_C[c][10] = mur * mur * (d[8] + d[9]);
      }
#endif
      on = s.con_C[c][0] != 0.f;  // C_nn is the sum of the curvatures
"""
COEF_NEW = "      on = ell_coef(s, c, s.con_C[c]);  // elliptic: the contact's block (g1_engine.elliptic)\n"

ASM_OLD = """        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2, g1 = C[1] * j0 + C[2] * j1, g2 = C[3] * j0 + C[4] * j2;
#if HAS_CONDIM4
        const float* Jr = s.con_J[cc][3];
        const float j3 = Jr[b], g3 = C[5] * j0 + C[6] * j3;
        g0 += C[5] * j3;
#endif
"""
ROWS_OLD = """        int nr = max(0, min(tri ? (HAS_CONDIM4 && s.con_dim[c] == 4 ? 6 ROLL_NR(s.con_pair[c]) : 4) : 1, NEFC - r0));  // rows beyond NEFC: dropped
        s.con_row[c] = r0; s.con_nrow[c] = nr;
#pragma unroll
        for (int t = 0; t < 2 * CD - 2; t++) {
          if (t >= nr) break;
          float sg = (t & 1) ? -1.f : 1.f;
          float vel = tri ? s.con_dot[c][0] + sg * mu * s.con_dot[c][1 + (t >> 1)] : s.con_dot[c][0];
#if HAS_CONDIM4
          if (t >= 4) vel = s.con_dot[c][0] + sg * PMUS(s.con_pair[c]) * s.con_dot[c][3];
#endif
#if HAS_CONDIM6
          if (t >= 6) vel = s.con_dot[c][0] + sg * PMUR(s.con_pair[c]) * s.con_dot[c][1 + (t >> 1)];
#endif
          s.efc_kind[r0 + t] = tri ? 2 : 3; s.efc_a[r0 + t] = c; s.efc_b[r0 + t] = t;
          s.efc_D[r0 + t] = D; s.efc_aref[r0 + t] = -k * imp * pos - bb * vel;
        }
"""


# condim-6 builds: G_b = C J_b from ell_coef's factors
ASM6 = """        const float *Jr = s.con_J[cc][3], *Jp = s.con_J[cc][4], *Jq = s.con_J[cc][5];  // the angular rows
        const float j3 = Jr[b], j4 = Jp[b], j5 = Jq[b];
        const float hj = C[2] * j1 + C[3] * j2 + C[4] * j3 + C[5] * j4 + C[6] * j5;
        const float g0 = C[0] * (j0 - hj), sh = g0 + C[1] * hj;
        const float g1 = C[7] * j1 - C[2] * sh, g2 = C[8] * j2 - C[3] * sh, g3 = C[9] * j3 - C[4] * sh,
                    g4 = C[10] * j4 - C[5] * sh, g5 = C[11] * j5 - C[6] * sh;
"""


def hooks(m):
    v = isq(m)
    c4, c6 = bool((np.asarray(m.pair_dim) == 4).any()), bool((np.asarray(m.pair_dim) == 6).any())
    nt, nc = (6, 12) if c6 else (4, 10) if c4 else (3, 6)
    asm_new = (("        const float* Jr = s.con_J[cc][3];  // condim 4: the torsional row's couplings (C[6..9])\n"
                "        const float j3 = Jr[b];\n"
                "        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2 + C[6] * j3, g1 = C[1] * j0 + C[2] * j1 + C[5] * j2 + C[8] * j3,\n"
                "              g2 = C[3] * j0 + C[4] * j2 + C[5] * j1 + C[9] * j3, g3 = C[6] * j0 + C[8] * j1 + C[9] * j2 + C[7] * j3;\n")
               if c4 and not c6 else ASM6 if c6 else
               ("        float g0 = C[0] * j0 + C[1] * j1 + C[3] * j2, g1 = C[1] * j0 + C[2] * j1 + C[5] * j2,\n"
                "              g2 = C[3] * j0 + C[4] * j2 + C[5] * j1;  // (elliptic: the cone's t1 t2 coupling)\n"))
    return (
        ("#define NPAIR ", f"#define ELLIPTIC 1  // elliptic friction cones (forest port of g1_engine.elliptic)\n"
                           f"#define ELL_ISQ {float(v)!r}f  // MuJoCo Warp's impratio_invsqrt (float32)\n"
                           f"#define ELL_NT {nt}  // frame rows per contact (4: condim 4, 6: condim 6)\n"
                           f"#define ELL_NC {nc}  // Hessian coefficients per contact\n#define NPAIR "),
        ("#define CC 11  // Hessian coefficients per contact\n" if c6 else
         "#define CC (HAS_CONDIM4 ? 7 : 5)  // Hessian coefficients per contact\n",
         "#define CC ELL_NC  // Hessian coefficients per contact (elliptic: ell_coef's order)\n"),
        ("// row cost derivative s'(x), curvature (D on the quadratic zone, else 0) and cost s(x)\n",
         DEVICE + "// row cost derivative s'(x), curvature (D on the quadratic zone, else 0) and cost s(x)\n"),
        ("  float D = s.efc_D[r], F = row_floss(s, r);\n  *cost = row_cost(row_piece(r, x, D, F, ds, dd), x, D, F);\n",
         "  if (s.efc_kind[r] == 4) {  // elliptic: per contact (at the rows' jar in s)\n"
         "    float f;\n    ell_row(s, r, &f, cost);\n    *ds = -f; *dd = 0.f;\n    return;\n  }\n"
         "  float D = s.efc_D[r], F = row_floss(s, r);\n  *cost = row_cost(row_piece(r, x, D, F, ds, dd), x, D, F);\n"),
        (CON_FORCE_OLD, CON_FORCE_NEW6 if c6 else CON_FORCE_NEW),
        ("    } else val = s.con_dot[a][0];\n",
         "    } else if (kind == 4) val = s.con_dot[a][b];  // elliptic: the frame row\n    else val = s.con_dot[a][0];\n"),
        ("  float ds, dd;\n  return row_piece(r, x, s.efc_D[r], row_floss(s, r), &ds, &dd);\n",
         "  if (s.efc_kind[r] == 4) {  // elliptic (tape bits): normal row = bottom zone, first tangent row = cone zone\n"
         "    float f, c;\n    const int z = ell_row(s, r, &f, &c), t = s.efc_b[r];\n"
         "    return (t == 0 && z == 1) || (t == 1 && z == 2) ? 1 : 0;\n  }\n"
         "  float ds, dd;\n  return row_piece(r, x, s.efc_D[r], row_floss(s, r), &ds, &dd);\n"),
        ("    int r0 = ndof + c + 3 * (ntri + __popc(b3 & below));\n",
         "    int r0 = ndof + c + 2 * (ntri + __popc(b3 & below));  // (elliptic: 3 rows per condim-3 contact)\n"),
        ("    r0 += 2 * (nquad + __popc(b4 & below)) ROLL_SKIP(nroll, b6);\n",
         "    r0 += nquad + __popc(b4 & below) ROLL_SKIP(nroll, b6);  // (elliptic condim 4: the torsional row)\n"),
        ("    int need = ndof + ncon + 3 * ntri + 2 * nquad;\n", "    int need = ndof + ncon + 2 * ntri + nquad;\n"),
        ("        iw = contact_invw(pr, mu);\n",
         "        iw = RADD(c_binvw[c_gbody[PG1(pr)]], c_binvw[c_gbody[PG2(pr)]]);  // elliptic: no pyramid scaling\n"),
        (ROWS_OLD, ROWS6 if c6 else ROWS4 if c4 else ROWS3),
        (COEF_OLD, COEF_NEW),
        (ASM_OLD, asm_new),
        ("        refact = zchanged;\n",
         "        refact = zchanged || ell_any_cone(s, lane);  // (a cone contact's curvature: re-factor at the final point)\n"),
    )


ADJ_CALL_OLD = """#if HAS_CONDIM4
  float AWv[3], AWa[3], AWl[3];
  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4, Ov, Oa, Ol,
"""


def adj_hooks(m, src):
    """The adjoint's edits (the elliptic contact VJP, invweight, row offsets)."""
    c4, c6 = bool((np.asarray(m.pair_dim) == 4).any()), bool((np.asarray(m.pair_dim) == 6).any())
    i = src.index(ADJ_CALL_OLD)
    j = src.index("#endif\n", i) + len("#endif\n")
    call_old = src[i:j]
    call_new = ("#if HAS_CONDIM4\n  float AWv[3], AWa[3], AWl[3];\n"
                "#if DK_ANCHOR\n"
                "  contact_psi_vjp_ell4(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,"
                " Ov, Oa, Ol, dim == 4 ? PMUS(pair) * ANC_GT(c) : 0.f, AWv, AWa, AWl,\n"
                "                       ANC_K * s.anc[c][0], ANC_K * s.anc[c][1], ANC_K * s.anc[c][2]);  // (anchor)\n"
                "#else\n"
                "  contact_psi_vjp_ell4(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,"
                " Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n"
                "#endif\n#else\n#if DK_ANCHOR\n"
                "  contact_psi_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,\n"
                "                      ANC_K * s.anc[c][0], ANC_K * s.anc[c][1]);  // (anchor)\n"
                "#else\n"
                "  contact_psi_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
                "#endif\n#endif\n")
    if c6:
        call_new = ("  float AWv[3], AWa[3], AWl[3];\n"
                    "  contact_psi_vjp_ell6(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,"
                    " Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f ROLL_ARG(pair), AWv, AWa, AWl);\n")
    hdr = "__device__ __forceinline__ float adj_contact_one("
    src.index(hdr)
    return (
        (hdr, (ADJ_DEVICE6 if c6 else ADJ_DEVICE4 if c4 else ADJ_DEVICE) + hdr),
        ("  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);\n",
         "  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, RADD(c_binvw[b1], c_binvw[b2]), ri);  // (elliptic invweight)\n"),
        (call_old, call_new),
        ("c + 3 * (ntri + __popc(b3 & below));  // the contact's first row",
         "c + 2 * (ntri + __popc(b3 & below));  // the contact's first row (elliptic: 3 rows)"),
        ("    const int r0x = r0 + 2 * (nquad + __popc(b4 & below)) ROLL_SKIP(nroll, b6);",
         "    const int r0x = r0 + nquad + __popc(b4 & below) ROLL_SKIP(nroll, b6);  // (elliptic condim 4: the torsional row)"),
        ("      const int nr = min(dim >= 3 ? (dim == 4 ? 6 ROLL_NR(pair) : 4) : 1, NEFC - r0x), w = r0x >> 5;\n",
         "      const int nr = min(dim >= 3 ? (dim == 4 ? 4 ROLL_NR(pair) : 3) : 1, NEFC - r0x), w = r0x >> 5;\n"),
    )


# contact_coop's cy_pool pre pass (CY_NT >= 2) repeats adj_contacts' row lines (its job mask reads each contact's zone
# bits): the elliptic rows go there too, or its jobs and adj_contacts' would read different rows
PRE_HDR = "__device__ __noinline__ void cyp_pre(Adj& s, const float* rec, int lane, int wk) {"
PRE_MARK = "// (forest_engine.elliptic: the cy_pool pre pass goes back here)\n"
PRE_ROW = ("c + 3 * (ntri + __popc(b3 & below));", "c + 2 * (ntri + __popc(b3 & below));  // (elliptic: 3 rows)")


def _pre_rows(pre, rows):
    """the pre pass's text with the elliptic contact rows: its first-row line (adjoint.contact_row_line, without
    adj_contacts' comment) and adj_hooks' r0x / nr lines (rows), each found once."""
    for a, b in (PRE_ROW,) + tuple(rows):
        k = pre.count(a)
        if k != 1:
            raise RuntimeError(f"forest elliptic: cy_pool pre pass anchor found {k} times, expected 1: {a[:100]!r}")
        pre = pre.replace(a, b)
    return pre


def apply(src, m):
    """src (adjoint.cuda_source's unit, after model_hooks) with the elliptic edits (m elliptic), else src unchanged."""
    if not applies(m):
        return src
    ok, why = supported(m)
    if not ok:
        raise ValueError(f"elliptic cone: {why}")
    pre = None
    if PRE_HDR in src:  # the pre pass aside while the edits below look for adj_contacts' lines
        assert src.count(PRE_HDR) == 1 and PRE_MARK not in src, "cy_pool's pre pass"
        i = src.index(PRE_HDR)
        j = src.index("\n}\n", i) + len("\n}\n")
        pre, src = src[i:j], src[:i] + PRE_MARK + src[j:]
    ah = adj_hooks(m, src)
    for a, b in hooks(m) + ah:
        k = src.count(a)
        if k != 1:
            raise RuntimeError(f"forest elliptic: anchor found {k} times, expected 1: {a[:100]!r}")
        src = src.replace(a, b)
    if pre is not None:
        src = src.replace(PRE_MARK, _pre_rows(pre, [h for h in ah if "r0x" in h[0]]))
    return src
