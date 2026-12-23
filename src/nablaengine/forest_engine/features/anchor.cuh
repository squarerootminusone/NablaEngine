// @section rows_lookup
#if DK_ANCHOR
        float ast[4] = {0.f, 0.f, 0.f, 0.f};  // (anchor) the contact's offset along its frame rows (3: spin)
        if (tri && nr >= 2) {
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
// @section post_force
#if DK_ANCHOR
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
// @section post_update
#if DK_ANCHOR
  con_jv(s, s.qvel, lane);  // (anchor) J at the substep's start times the new velocity: the contacts' slip
  for (int c = lane; c < MAXCON; c += 32) {
    float* tab = s.anc_tab[c];
    const bool on = c < ncon && s.con_dim[c] >= 3 && s.con_nrow[c] >= 2 && s.con_anc[c][5] > 0.f;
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
        if (mu <= 0.f) { sw[0] = sw[1] = sw[2] = 0.f; }
        if (mus <= 0.f) { th = 0.f; }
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
