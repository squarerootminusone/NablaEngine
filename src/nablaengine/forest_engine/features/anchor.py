"""Friction anchors (DK_ANCHOR=k, k > 0): a position term on the friction rows of every elliptic contact.

MuJoCo's soft contact gives a friction row no position term: its reference acceleration is -b v_t, so a steady
tangential load f_t inside the friction cone makes the contact slide at v_t = R_t f_t / b (a held object creeps). With
an anchor the row's reference acceleration becomes

    aref_t = -b v_t - k K I s_t

with K, I the contact's normal stiffness and impedance (kbimp at its distance), k = $DK_ANCHOR (1: the normal row's own
stiffness) and s_t the contact's offset along the row: a steady load then gives a steady offset R_t f_t / (k K I) in
place of a speed.

The offset of a contact is a world vector s in its tangent plane, kept per world in a table of MAXCON entries
(key, s_x, s_y, s_z, theta) carried from substep to substep and from call to call in the warm buffer, which grows from NV
to NWARM = NV + 5 MAXCON words (jax_ffi.warm_words(); a zero table: no anchors; key = 256 pair + slot + 1, the contact's
pair and its slot in the pair as the forward's contact table and the tape name it). Per substep:
  substep_pre (rows): the contact's entry is looked up by its key (0 if none), projected into its current tangent
    plane, and k K I (s . t_j) taken off the friction rows' aref (a condim-4 contact's torsional row: k K I theta, theta
    its spin offset about the normal); the projections go to the tape (OFF_ANC: 3 words per contact, the adjoint
    rebuilds the same rows).
  substep_post (after implicitfast): s += h (J_t1 v' t1 + J_t2 v' t2) with J at the substep's start and v' the new
    velocity (the contact point's slip: a rolling contact accumulates nothing), then capped at
    |s| <= mu f_n R_t / (k K I) (f_n the solved normal force; a sliding contact drags its anchor along), and the table
    rewritten with the substep's contacts. A condim-4 contact also takes theta += h (J_r v') (its spin rate) and caps
    the springs' friction vector on the elliptic cone, |(k K I s_t / (R_t mu), k K I theta / (R_r mu_spin))| <= f_n.
The split forward (k_pre / k_post) keeps the table in Hand: the call's input table is copied in before substep 0, the
post half of the last substep writes it to owarm. The fused k_substep keeps it in Sim.

The adjoint takes s_t as a constant of the substep (the memory carries no gradient, as the warm start): it adds
k K I s_t to the friction rows' x = J a* - aref and k dI/dd s_t to the distance's cotangent; the path through the
contact frame's rotation of s and through earlier substeps' slip is not differentiated.

Applies to the forest engine in float32 with the elliptic cone, condim-3 and condim-4 contacts. Prototype and design
choices: play2perfect bptt/tools/anchorpyr.py (MuJoCo C, step split with mj_step1 / mj_step2); slip and twist onset:
bptt/tools/anchorslip.py, anchortwist.py."""
import re
from nablaengine import config


def stiffness():
    """$DK_ANCHOR as a float (> 0: anchors on), else 0."""
    v = (config.env.get("DK_ANCHOR") or "").strip()
    if not v:
        return 0.0
    k = float(v)
    if not k > 0:
        raise ValueError(f"$DK_ANCHOR={v!r}: a positive stiffness factor (1: the normal row's own), or unset")
    return k


def enabled():
    return stiffness() > 0


def spin():
    """$DK_ANCHOR_SPIN = "kappa[,f0]": a soft fingertip's load-dependent twist (with DK_ANCHOR). kappa > 0 (m/rad): a
    condim-4 contact's spin spring is kappa x its normal force at the last substep, in place of k K I (a Hertz contact
    of an incompressible gel twists with stiffness 16/3 G a^3 = R f_n, R the relative radius: kappa = R). f0 > 0 (N):
    its torsional friction is the pair's x cbrt(f_n / f0), f_n again the last substep's (the patch radius grows as
    f_n^(1/3), and the spin slip torque, 3 pi/16 mu a f_n, with it), clamped to [1/4, 4] x; 0 for a contact new this
    substep is the pair's. Both are constants of the substep (the solve stays convex; the adjoint takes them as given).
    (0, 0): off."""
    v = (config.env.get("DK_ANCHOR_SPIN") or "").strip()
    if not v:
        return 0.0, 0.0
    parts = [float(x) for x in v.split(",")]
    kappa, f0 = parts[0], (parts[1] if len(parts) > 1 else 0.0)
    if kappa < 0 or f0 < 0 or len(parts) > 2:
        raise ValueError(f"$DK_ANCHOR_SPIN={v!r}: kappa[,f0], both >= 0")
    return kappa, f0


def spin_on():
    k, f = spin()
    return k > 0 or f > 0


TW = 5  # table words per entry: key, s (3), theta (+ the last normal force with DK_ANCHOR_SPIN)


def tw():
    return TW + (1 if spin_on() else 0)


def tape_words():
    """Tape words per contact: the offsets along t1, t2 and the spin (+ the torsional friction's scale with
    DK_ANCHOR_SPIN)."""
    return 3 + (1 if spin_on() else 0)


def words(maxcon):
    """The anchor table's words per world."""
    return tw() * int(maxcon)


SIM_MEMBER = "  float anc_tab[MAXCON][ANC_TW], con_anc[MAXCON][15];  // (anchor) the world's table; the contacts' s, kKI, f_n, key, t1, t2, theta, spin scale, spin spring\n"
PTR_MEMBER = "  float (*anc_tab)[ANC_TW], (*con_anc)[15];  // (anchor) in Hand\n"

ROWS_LOOKUP = r"""#if DK_ANCHOR
        float ast[4] = {0.f, 0.f, 0.f, 0.f};  // (anchor) the contact's offset along its frame rows (3: spin)
        if (tri) {
          const float key = (float)(256 * s.con_pair[c] + (int)s.con_slot[c] + 1);
          float sw[3] = {0.f, 0.f, 0.f}, th = 0.f;
          int hit = s.anc_tab[c][0] == key ? c : -1;  // the slot the contact had last substep (keys are unique)
          if (hit < 0)
            for (int e = 0; e < MAXCON; e++)
              if (s.anc_tab[e][0] == key) { hit = e; break; }
          float fnp = 0.f;  // (spin) the contact's normal force at the last substep
          if (hit >= 0) {
            sw[0] = s.anc_tab[hit][1]; sw[1] = s.anc_tab[hit][2]; sw[2] = s.anc_tab[hit][3]; th = s.anc_tab[hit][4];
#if ANC_SPIN
            fnp = s.anc_tab[hit][5];
#endif
          }
          if (s.con_dim[c] != 4) th = 0.f;
          ast[3] = th;
          float ang = 1.f, aks = 0.f;  // (spin) the torsional friction's scale, the spin spring per rad
#if ANC_SPIN && HAS_CONDIM4
          if (s.con_dim[c] == 4) {
            if (ANC_F0 > 0.f && fnp > 0.f) ang = fminf(fmaxf(cbrtf(fnp / ANC_F0), 0.25f), 4.f);
            if (ANC_KAPPA > 0.f) {  // the row's position term ks theta / Dr (its force ~ D_r x that = ks theta)
              const float f3g = PMUS(s.con_pair[c]) * ang;
              const float Drr = D / RMUL(RMUL(ELL_ISQ, ELL_ISQ), RMUL(mu, mu) / RMUL(f3g, f3g));
              aks = ANC_KAPPA * fnp;
              ast[3] = Drr > 0.f ? th * aks / (Drr * ANC_K * k * imp) : 0.f;
            }
          }
#endif
          const float* fr = s.con_frame[c];
          const float sn = sw[0] * fr[0] + sw[1] * fr[1] + sw[2] * fr[2];
          sw[0] -= sn * fr[0]; sw[1] -= sn * fr[1]; sw[2] -= sn * fr[2];  // into the current tangent plane
          ast[1] = sw[0] * fr[3] + sw[1] * fr[4] + sw[2] * fr[5];
          ast[2] = sw[0] * fr[6] + sw[1] * fr[7] + sw[2] * fr[8];
          float* ca = s.con_anc[c];
          ca[0] = sw[0]; ca[1] = sw[1]; ca[2] = sw[2]; ca[3] = ANC_K * k * imp; ca[4] = 0.f; ca[5] = key;
          for (int j = 0; j < 6; j++) ca[6 + j] = fr[3 + j];
          ca[12] = th; ca[13] = ang; ca[14] = aks;
        } else {
          s.con_anc[c][5] = 0.f; s.con_anc[c][13] = 1.f; s.con_anc[c][14] = 0.f;
        }
        if (rec) {
          __stcs(rec + OFF_ANC + ANC_TP * c, ast[1]); __stcs(rec + OFF_ANC + ANC_TP * c + 1, ast[2]);
          __stcs(rec + OFF_ANC + ANC_TP * c + 2, ast[3]);
#if ANC_SPIN
          __stcs(rec + OFF_ANC + ANC_TP * c + 3, tri ? s.con_anc[c][13] : 1.f);
#endif
        }
#endif
"""
ROWS_AREF_NEW = """#if DK_ANCHOR
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] - ANC_K * k * imp * ast[t] : -k * imp * pos - bb * s.con_dot[c][0];
#else
          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] : -k * imp * pos - bb * s.con_dot[c][0];
#endif
"""
POST_FORCE = r"""#if DK_ANCHOR
  {  // (anchor) the contacts' normal forces at the solution (their normal rows' forces, as the oforce block), for the cap
    for (int c = lane; c < ncon; c += 32) {
      float fn = 0.f;
      if (s.con_dim[c] >= 3) {
        const int r = s.con_row[c];
        float ds, dd, cst;
        row_eval(s, r, s.efc_jar[r], &ds, &dd, &cst);
        fn = -ds;
      }
      s.con_anc[c][4] = fn;
    }
    __syncwarp();
  }
#endif
"""
POST_UPDATE = r"""#if DK_ANCHOR
  con_jv(s, s.qvel, lane);  // (anchor) J at the substep's start times the new velocity: the contacts' slip
  for (int c = lane; c < MAXCON; c += 32) {
    float* tab = s.anc_tab[c];
    const bool on = c < ncon && s.con_dim[c] >= 3 && s.con_anc[c][5] > 0.f;
    float sw[3] = {0.f, 0.f, 0.f}, th = 0.f;
    if (on) {
      const float* ca = s.con_anc[c];
      const float v1 = s.con_dot[c][1], v2 = s.con_dot[c][2];
      for (int j = 0; j < 3; j++) sw[j] = ca[j] + h * (v1 * ca[6 + j] + v2 * ca[9 + j]);
      const float kki = ca[3], Dt = s.efc_D[s.con_row[c] + 1];
      const float n2 = sw[0] * sw[0] + sw[1] * sw[1] + sw[2] * sw[2];
#if HAS_CONDIM4
      if (s.con_dim[c] == 4 && s.con_nrow[c] == 4) {  // the spin offset, and one cap on the springs' friction vector
        th = ca[12] + h * s.con_dot[c][3];
        const float Dr = s.efc_D[s.con_row[c] + 3], mu = s.con_mu[c], mus = PMUS(s.con_pair[c]) * ca[13], fn = fmaxf(ca[4], 0.f);
        const float ft = kki * Dt;
#if ANC_SPIN
        const float fs = ANC_KAPPA > 0.f ? ca[14] * th : kki * Dr * th;
#else
        const float fs = kki * Dr * th;
#endif
        const float q = (mu > 0.f ? ft * ft * n2 / (mu * mu) : 0.f) + (mus > 0.f ? fs * fs / (mus * mus) : 0.f);
        if (q > fn * fn) {
          const float f = q > 0.f ? fn * rsqrtf(q) : 0.f;
          sw[0] *= f; sw[1] *= f; sw[2] *= f; th *= f;
        }
      } else
#endif
      {
        const float smax = kki > 0.f && Dt > 0.f ? s.con_mu[c] * fmaxf(ca[4], 0.f) / (Dt * kki) : 0.f;
        if (n2 > smax * smax) {
          const float f = n2 > 0.f ? smax * rsqrtf(n2) : 0.f;
          sw[0] *= f; sw[1] *= f; sw[2] *= f;
        }
      }
    }
    tab[0] = on ? s.con_anc[c][5] : 0.f; tab[1] = sw[0]; tab[2] = sw[1]; tab[3] = sw[2]; tab[4] = th;
#if ANC_SPIN
    tab[5] = on ? fmaxf(s.con_anc[c][4], 0.f) : 0.f;
#endif
  }
  __syncwarp();
#endif
"""
SPLIT_LOAD = r"""#if DK_ANCHOR
  cudaMemcpy2DAsync(reinterpret_cast<char*>(hand) + offsetof(Hand, anc_tab), sizeof(Hand), warm + NV,
                    NWARM * sizeof(float), ANC_TW * MAXCON * sizeof(float), nw, cudaMemcpyDeviceToDevice, st);  // (anchor)
#endif
"""

ADJ_SIG_NEW = ("                                                    float* Wl, float* dbar, float* frbar\n"
               "#if DK_ANCHOR\n                                                    , float as1, float as2  // (anchor) k s_t\n#endif\n"
               "                                                    ) {\n  float vf[3], af[3], lf[3];\n")
ADJ_X_NEW = """#if DK_ANCHOR  // (anchor) the friction rows' position term k K I s_t
  const float x[3] = {af[0] + g + b * vf[0], af[1] + b * vf[1] + k * imp * as1, af[2] + b * vf[2] + k * imp * as2};
  const float ga1 = k * dimp * as1, ga2 = k * dimp * as2;  // its derivative in the distance
#else
  const float x[3] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2]};
#endif
"""
ADJ_DB_BOTTOM_NEW = """    db = lf[0] * (dD * x[0] + D * gd) + dDt * (lf[1] * x[1] + lf[2] * x[2]);
#if DK_ANCHOR
    db += Dt * (lf[1] * ga1 + lf[2] * ga2);
#endif
"""
ADJ_CALL4 = ("  contact_psi_vjp_ell4(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,"
             " Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n")
ADJ_CALL4_NEW = ("#if DK_ANCHOR\n" + ADJ_CALL4[:-3].replace("dim == 4 ? PMUS(pair) : 0.f", "dim == 4 ? PMUS(pair) * ANC_GT(c) : 0.f")
                 + ",\n                       ANC_K * s.anc[c][0], ANC_K * s.anc[c][1],"
                 " ANC_K * s.anc[c][2]);  // (anchor)\n#else\n" + ADJ_CALL4 + "#endif\n")
ADJ_SIG4 = "float* AWl) {\n  float vf[4], af[4], lf[4];\n"
ADJ_SIG4_NEW = ("float* AWl\n#if DK_ANCHOR\n                                                     , float as1, float as2, float as3"
                "  // (anchor) k s_t, k theta\n#endif\n                                                     ) {\n"
                "  float vf[4], af[4], lf[4];\n")
ADJ_X4 = "  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2], af[3] + b * vf[3]};\n"
ADJ_X4_NEW = """#if DK_ANCHOR  // (anchor) the friction rows' position terms k K I s_t, the torsional row's k K I theta
  const float x[4] = {af[0] + g + b * vf[0], af[1] + b * vf[1] + k * imp * as1, af[2] + b * vf[2] + k * imp * as2,
                      af[3] + b * vf[3] + k * imp * as3};
  const float ga1 = k * dimp * as1, ga2 = k * dimp * as2;  // their derivatives in the distance
#if ANC_SPIN  // the spin spring kappa f_n theta enters as k K I as3 = kappa f_n theta / D_r, D_r ~ I / (1 - I)
  const float ga3 = ANC_KAPPA > 0.f ? -k * dimp * as3 / fmaxf(1.f - imp, 1e-6f) : k * dimp * as3;
#else
  const float ga3 = k * dimp * as3;
#endif
#else
""" + ADJ_X4 + "#endif\n"
ADJ_DB_TOR4 = "      db += dDr * lf[3] * x[3];\n"
ADJ_DB_TOR4_NEW = ADJ_DB_TOR4 + "#if DK_ANCHOR\n      db += Dr * lf[3] * ga3;\n#endif\n"
ADJ_DB_CONE4_NEW = """      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)
#if DK_ANCHOR
      db += ca[1] * ga1 + ca[2] * ga2 + ca[3] * ga3;
#endif
"""
ADJ_DB_CONE_NEW = """      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)
#if DK_ANCHOR
      db += ca[1] * ga1 + ca[2] * ga2;
#endif
"""
ADJ_CALL = "  contact_psi_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
ADJ_CALL_NEW = ("#if DK_ANCHOR\n  contact_psi_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4,\n"
                "                      ANC_K * s.anc[c][0], ANC_K * s.anc[c][1]);  // (anchor)\n#else\n" + ADJ_CALL + "#endif\n")

EDITS = (  # (name, old, new): new may use {old}
    ("sim", "  float (*oforce)[3];  // null, or con_fo\n", "{old}" + SIM_MEMBER),
    ("hand", "  float con_force[MAXCON][3];  // the last substep's contact forces in the contact frames (substep_post)\n",
     "{old}" + SIM_MEMBER),
    ("simp", "  float *con_dist, (*con_pos)[3], (*con_frame)[9];  // in Hand\n", "{old}" + PTR_MEMBER),
    ("simn", "  float (*oforce)[3];  // the contacts' frame forces at the solution (null: not wanted; Hand::con_force)\n",
     "{old}" + PTR_MEMBER),
    ("pre_world", "    s.M = g.M; s.con_dist = g.con_dist; s.con_pos = g.con_pos; s.con_frame = g.con_frame;\n",
     "{old}    s.anc_tab = g.anc_tab; s.con_anc = g.con_anc;  // (anchor)\n"),
    ("post_world", "    s.con_pair = g.con_pair; s.con_J = g.con_J; s.con_dof = g.con_dof; s.con_mask = g.con_mask;\n"
                   "    s.kvoff = g.kvoff;\n",  # (not the oforce line: hscale rewrites it)
     "{old}    s.anc_tab = const_cast<Hand&>(g).anc_tab; s.con_anc = const_cast<Hand&>(g).con_anc;  // (anchor)\n"),
    ("ks_load", "  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NV + i]; }\n",
     "  for (int i = lane; i < NV; i += 32) { s.qvel[i] = qvel[(size_t)w * NV + i]; s.qacc[i] = warm[(size_t)w * NWARM + i]; }\n"
     "  for (int i = lane; i < ANC_TW * MAXCON; i += 32) (&s.anc_tab[0][0])[i] = warm[(size_t)w * NWARM + NV + i];  // (anchor)\n"),
    ("ks_store", "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NV + i] = s.qacc[i]; }\n",
     "  for (int i = lane; i < NV; i += 32) { oqvel[(size_t)w * NV + i] = s.qvel[i]; owarm[(size_t)w * NWARM + i] = s.qacc[i]; }\n"
     "  for (int i = lane; i < ANC_TW * MAXCON; i += 32) owarm[(size_t)w * NWARM + NV + i] = (&s.anc_tab[0][0])[i];  // (anchor)\n"),
    ("pw_load", "  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NV + i];\n",
     "  for (int i = lane; i < NV; i += 32) s.qacc[i] = warm[(size_t)w * NWARM + i];\n"),
    ("pw_store", "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NV + i] = s.qacc[i];\n",
     "  for (int i = lane; i < NV; i += 32) owarm[(size_t)w * NWARM + i] = s.qacc[i];\n"
     "  if (k == nsub - 1)  // (anchor) the table after the call\n"
     "    for (int i = lane; i < ANC_TW * MAXCON; i += 32) owarm[(size_t)w * NWARM + NV + i] = (&s.anc_tab[0][0])[i];\n"),
    ("split_loop", "  for (int k = 0; k < nsub; k++) {\n#if CV_DEFER\n    if (dk_split_only != 2) {\n", SPLIT_LOAD + "{old}"),
    ("rows_dt", "        const float Dt = D / RMUL(ELL_ISQ, ELL_ISQ);  // friction rows: invweight / impratio (MuJoCo Warp's elliptic D)\n",
     "{old}" + ROWS_LOOKUP),
    ("rows_aref", "          s.efc_aref[r0 + t] = t ? -bb * s.con_dot[c][t] : -k * imp * pos - bb * s.con_dot[c][0];\n",
     ROWS_AREF_NEW),
    ("post_force", "  if (rec) {  // tape: the final zones and their Hessian factor, before the implicitfast solve overwrites L\n",
     POST_FORCE + "{old}"),
    ("post_end", "  PROF(11);\n}\n", POST_UPDATE + "{old}"),
    ("adj_member", "  unsigned con[MAXCON];  // the record's contact table: pair | slot << 16\n",
     "{old}  float anc[MAXCON][ANC_TP];  // (anchor) the record's anchor offsets along t1, t2 and the spin (+ spin scale)\n"),
    ("adj_load", "  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));\n",
     "{old}  for (int i = lane; i < ANC_TP * MAXCON; i += 32) (&s.anc[0][0])[i] = __ldcs(rec + OFF_ANC + i);  // (anchor)\n"),
    ("adj_call", ADJ_CALL, ADJ_CALL_NEW),
    ("adj_sig", "                                                    float* Wl, float* dbar, float* frbar) {\n  float vf[3], af[3], lf[3];\n",
     ADJ_SIG_NEW),
    ("adj_x", "  const float x[3] = {af[0] + g + b * vf[0], af[1] + b * vf[1], af[2] + b * vf[2]};\n", ADJ_X_NEW),
    ("adj_db_bottom", "    db = lf[0] * (dD * x[0] + D * gd) + dDt * (lf[1] * x[1] + lf[2] * x[2]);\n", ADJ_DB_BOTTOM_NEW),
    ("adj_db_cone", "      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)\n", ADJ_DB_CONE_NEW),
)
SPIN_EDITS = (  # the elliptic solver and rows read the contact's scaled torsional friction (DK_ANCHOR_SPIN)
    ("ell_fj", "      const float fj = j == 3 ? PMUS(s.con_pair[c]) : f;",
     "      const float fj = j == 3 ? PMUS(s.con_pair[c]) * s.con_anc[c][13] : f;"),
    ("ell_f3", "  const float f3 = nr > 3 ? PMUS(s.con_pair[c]) : 0.f,",
     "  const float f3 = nr > 3 ? PMUS(s.con_pair[c]) * s.con_anc[c][13] : 0.f,"),
    ("ell_e3", "  e.f3 = PMUS(s.con_pair[c]);\n", "  e.f3 = PMUS(s.con_pair[c]) * s.con_anc[c][13];\n"),
    ("rows_f3", "        const float f3 = PMUS(s.con_pair[c]);\n", "        const float f3 = PMUS(s.con_pair[c]) * s.con_anc[c][13];\n"),
)
EDITS4 = tuple(e for e in EDITS if e[0] not in ("adj_sig", "adj_x", "adj_db_cone")) + (  # a unit with condim-4 contacts
    ("adj_call4", ADJ_CALL4, ADJ_CALL4_NEW),
    ("adj_sig4", ADJ_SIG4, ADJ_SIG4_NEW),
    ("adj_x4", ADJ_X4, ADJ_X4_NEW),
    ("adj_db_tor4", ADJ_DB_TOR4, ADJ_DB_TOR4_NEW),
    ("adj_db_cone4", "      db = ca[0] * gd + psi * dD / D;  // (Psi_c is proportional to D through dm)\n", ADJ_DB_CONE4_NEW),
)
# edits that must land together in a unit (each exactly once there): the structs, the rows and the post-half update
# (every unit carries the engine's device code), the launch code (the forward unit only) and the adjoint
GROUPS = dict(
    device=("sim", "hand", "simp", "simn", "rows_dt", "rows_aref", "post_force", "post_end"),
    host=("pre_world", "post_world", "ks_load", "ks_store", "pw_load", "pw_store", "split_loop"),
    adjoint=("adj_member", "adj_load", "adj_call", "adj_sig", "adj_x", "adj_db_bottom", "adj_db_cone"),
)
GROUPS4 = dict(GROUPS, adjoint=("adj_member", "adj_load", "adj_call", "adj_call4", "adj_sig4", "adj_x4", "adj_db_bottom",
                                "adj_db_tor4", "adj_db_cone4"))
FFI_EDITS = (("dims_are(warm, {B, NV})", "dims_are(warm, {B, NV + ANC_W})"),
             ("dims_are(*wo, {B, NV})", "dims_are(*wo, {B, NV + ANC_W})"),
             ("warm (B, nv)", "warm (B, nv + anchor table)"), ("warm' (B, nv)", "warm' (B, nv + anchor table)"))


def apply(units):
    """The build's source units with friction anchors (stiffness()); raises where an edit does not land as expected or
    the build is not one the anchors support."""
    k = stiffness()
    assert k > 0
    out, maxcon, seen = {}, None, {g: 0 for g in GROUPS}
    for n, t in units.items():
        if n == "dk_ffi.cu":
            continue
        if "#define ELLIPTIC 1" not in t:
            raise RuntimeError(f"anchor: {n} is not an elliptic-cone build (the anchors need cone=elliptic)")
        c4 = "void contact_psi_vjp_ell4(" in t  # (the adjoint's condim-4 contact VJP in place of the condim-3 one)
        edits, groups = (EDITS4, GROUPS4) if c4 else (EDITS, GROUPS)
        if spin_on():
            if not c4:
                raise RuntimeError(f"anchor: DK_ANCHOR_SPIN needs condim-4 contacts ({n} has none)")
            edits = edits + SPIN_EDITS
        m = re.search(r"#define MAXCON (\d+)", t)
        if m:
            mc = int(m.group(1))
            if maxcon is not None and mc != maxcon:
                raise RuntimeError(f"anchor: units disagree on MAXCON ({maxcon}, {mc})")
            maxcon = mc
        got = {}
        for name, old, new in edits:
            got[name] = t.count(old)
            if got[name] > 1:
                raise RuntimeError(f"anchor: edit {name} matches {got[name]} times in {n}")
            if got[name]:
                t = t.replace(old, new.replace("{old}", old))
        for g, names in groups.items():
            hit = [x for x in names if got.get(x)]
            if hit and len(hit) != len(names):
                raise RuntimeError(f"anchor: in {n} the {g} edits landed only partly: missing "
                                   f"{[x for x in names if not got.get(x)]}")
            seen[g] += bool(hit)
        if got.get("sim") and not got.get("rows_dt"):
            raise RuntimeError(f"anchor: {n} has the structs but not the elliptic rows")
        kap, f0 = spin()
        sp = (f"#define ANC_SPIN 1\n#define ANC_KAPPA {kap!r}f\n#define ANC_F0 {f0!r}f\n#define ANC_GT(c) (s.anc[c][3])\n"
              if spin_on() else "#define ANC_SPIN 0\n#define ANC_GT(c) 1.f\n")
        out[n] = (f"#define DK_ANCHOR 1\n#define ANC_K {k!r}f\n#define ANC_TW {tw()}\n#define ANC_TP {tape_words()}\n" + sp
                  + "#define NWARM (NV + ANC_TW * MAXCON)\n" + t)
    if maxcon is None:
        raise RuntimeError("anchor: no unit defines MAXCON")
    if not seen["host"] or not seen["device"] or not seen["adjoint"]:
        raise RuntimeError(f"anchor: units with each group of edits: {seen} (each needs at least one)")
    if "dk_ffi.cu" in units:
        t = units["dk_ffi.cu"]
        for old, new in FFI_EDITS[:2]:
            if t.count(old) != 1:
                raise RuntimeError(f"anchor: FFI check {old!r} found {t.count(old)} times (want 1)")
        for old, new in FFI_EDITS:
            t = t.replace(old, new)
        out["dk_ffi.cu"] = f"#define ANC_W {words(maxcon)}\n" + t
    return out
