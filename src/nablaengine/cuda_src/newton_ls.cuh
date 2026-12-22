// Shared exact 1-D Newton line search (g1_engine, forest_engine, ELLIPTIC, ROWS4095).
#ifdef ROWS4095
    // >1023 rows: read rows from state on each pass and recompute previous piece
    const int nefc = s.nefc;
#else
    constexpr int RT = (NEFC + 31) / 32;
    typedef typename ZWord<(RT <= 16)>::T ZT;  // 2 bits per row
    static_assert(RT <= 32, "the rows' piece codes in 64 bits");
    const int nefc = s.nefc;
    float rx[RT], rj[RT], rD[RT], rF[RT];
#ifdef ELLIPTIC
    unsigned ellm = 0u;  // the lane's elliptic rows (kind 4): their cost per contact (EllLs) below
#endif
#pragma unroll
    for (int t = 0; t < RT; t++) {
      int r = lane + 32 * t;
      bool v = r < nefc;
      rx[t] = v ? s.efc_jar[r] : 0.f; rj[t] = v ? s.efc_jv[r] : 0.f; rD[t] = v ? s.efc_D[r] : 0.f;
      rF[t] = row_floss(s, r);
#ifdef ELLIPTIC
      if (v && s.efc_kind[r] == 4) ellm |= 1u << t;
#endif
    }
#endif
#ifdef ELLIPTIC
#ifdef CPL
    constexpr int LS_CPL = CPL;
#else
    constexpr int LS_CPL = 2;  // g1_engine: lane, lane + 32
#endif
    const int ncon_e = min(s.ncon, MAXCON);
    EllLs el[LS_CPL];  // the lane's contacts lane + 32 h
#pragma unroll
    for (int h2 = 0; h2 < LS_CPL; h2++) ell_ls_load(s, lane + 32 * h2, ncon_e, el[h2]);
#endif
    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f;
#ifdef ROWS4095
    float aprev = 0.f;
#else
    ZT zprev = 0u;
#endif
#ifdef ELLIPTIC
    unsigned zeprev = 0u;  // the contacts' zones, 2 bits each (LS_CPL <= 16)
#endif
    bool newton = false;
    for (int k = 0; k <= 40; k++) {
      float fd = 0.f, fdd = 0.f;
#ifdef ROWS4095
      bool same = true;
#else
      ZT z = 0u;
#endif
#ifdef ELLIPTIC
      bool cone = false;
#endif
#ifdef ROWS4095
#pragma unroll 1
      for (int t = 0; 32 * t < nefc; t++) {
        const int r = lane + 32 * t;
        const bool v = r < nefc;
#ifdef ELLIPTIC
        if (v && s.efc_kind[r] == 4) continue;
#endif
        const float x = v ? s.efc_jar[r] : 0.f, jv = v ? s.efc_jv[r] : 0.f, D = v ? s.efc_D[r] : 0.f, F = row_floss(s, r);
        float ds, dd, ds0, dd0;
        const int zc = row_piece(r, x + alpha * jv, D, F, &ds, &dd);
        if (k > 0) same &= zc == row_piece(r, x + aprev * jv, D, F, &ds0, &dd0);
        fd += ds * jv; fdd += dd * jv * jv;
      }
#else
#pragma unroll
      for (int t = 0; t < RT; t++) {
        if (32 * t >= nefc) break;
#ifdef ELLIPTIC
        if ((ellm >> t) & 1u) continue;
#endif
        float ds, dd, jv = rj[t];
        z |= (ZT)row_piece(lane + 32 * t, rx[t] + alpha * jv, rD[t], rF[t], &ds, &dd) << (2 * t);
        fd += ds * jv; fdd += dd * jv * jv;
      }
#endif
#ifdef ELLIPTIC
      unsigned ze = 0u;
#pragma unroll
      for (int h2 = 0; h2 < LS_CPL; h2++) {
        float e1, e2, ec;
        const int zz = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);
        ze |= (unsigned)zz << (2 * h2);
        cone |= zz == 2;
        fd += e1; fdd += e2;
      }
#endif
#if defined(ROWS4095) && defined(ELLIPTIC)
      if (__all_sync(0xffffffffu, newton && same && ze == zeprev && !cone)) break;
#elif defined(ROWS4095)
      if (__all_sync(0xffffffffu, newton && same)) break;
#elif defined(ELLIPTIC)
      if (__all_sync(0xffffffffu, newton && z == zprev && ze == zeprev && !cone)) break;  // every row / contact kept
#else
      if (__all_sync(0xffffffffu, newton && z == zprev)) break;  // the last Newton step kept every row on its piece
#endif
      if (k == 40) break;
#ifdef DK_PROFILE
      if (lane == 0) s.prof[13]++;
#endif
      fd = warp_sum(fd) + a1 + alpha * a2;
      fdd = warp_sum(fdd) + a2;
      if (k == 0) { d0 = fd; if (UNIFORM(d0 >= 0.f)) break; }
      if (UNIFORM(fabsf(fd) <= 1e-7f * fabsf(d0))) break;
      if (fd < 0.f) lo = alpha; else hi = alpha;
      float nx = alpha - fd / fdd;
      newton = nx > lo && nx < hi;
      if (!newton) nx = hi < 1e29f ? 0.5f * (lo + hi) : 2.f * fmaxf(alpha, 1e-6f);
#ifdef ROWS4095
      aprev = alpha;
#else
      zprev = z;
#endif
#ifdef ELLIPTIC
      zeprev = ze;
#endif
      alpha = nx;
    }
    // move along p: qacc, M qacc and J qacc - aref are linear in alpha; with the new cost (as total_cost) and the rows'
    // forces for newton_grad
    float g = 0.f;
    for (int i = lane; i < NV; i += 32) {
      float qa = s.qacc[i] + alpha * s.p[i], ma = s.Ma[i] + alpha * s.Mp[i];
      s.qacc[i] = qa; s.Ma[i] = ma;
      g += 0.5f * (ma - s.qsm[i]) * (qa - s.qacc0[i]);
    }
    bool chg = false;  // a row of this lane changes its zone (tape: the Hessian factored above is then out of date)
#ifdef ROWS4095
#pragma unroll 1
    for (int t = 0; 32 * t < nefc; t++) {
      const int r = lane + 32 * t;
      if (r < nefc) {
        const float x = s.efc_jar[r], jv = s.efc_jv[r];
        float xn = x + alpha * jv, ds, dd;
#ifdef ELLIPTIC
        if (s.efc_kind[r] == 4) { s.efc_jar[r] = xn; continue; }
#endif
        const float D = s.efc_D[r], F = row_floss(s, r);
        int z0 = row_piece(r, x, D, F, &ds, &dd), z1 = row_piece(r, xn, D, F, &ds, &dd);
        chg |= z0 != z1;
        g += row_cost(z1, xn, D, F);
        s.efc_jar[r] = xn;
        s.efc_jv[r] = -ds;
      }
    }
#else
#pragma unroll
    for (int t = 0; t < RT; t++) {
      int r = lane + 32 * t;
      if (32 * t >= nefc) break;
      if (r < nefc) {
        float xn = rx[t] + alpha * rj[t], ds, dd;
#ifdef ELLIPTIC
        if ((ellm >> t) & 1u) { s.efc_jar[r] = xn; continue; }
#endif
        int z0 = row_piece(r, rx[t], rD[t], rF[t], &ds, &dd), z1 = row_piece(r, xn, rD[t], rF[t], &ds, &dd);
        chg |= z0 != z1;
        g += row_cost(z1, xn, rD[t], rF[t]);
        s.efc_jar[r] = xn;
        s.efc_jv[r] = -ds;  // the line search's J p is not needed any more
      }
    }
#endif
#ifdef ELLIPTIC
    __syncwarp();
    bool econe = false;
#pragma unroll
    for (int h2 = 0; h2 < LS_CPL; h2++) {
      float e1, e2, ec0, ec;
      const int z0 = ell_ls_eval(el[h2], 0.f, &e1, &e2, &ec0), z1 = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);
      chg |= z0 != z1;
      econe |= z1 == 2;
      g += ec;
      ell_forces(s, lane + 32 * h2, ncon_e);
    }
    zsame = !__any_sync(0xffffffffu, chg || econe);  // then the next H is this one (a cone contact's changes with jar)
#else
    zsame = !__any_sync(0xffffffffu, chg);  // then the next H is this one
#endif
