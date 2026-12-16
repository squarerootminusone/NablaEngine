"""Constraint-row capacities above 1023 per world (max_rows 1024 .. 4095), with forest_engine.con512's encodings.

A build of at most 1023 rows is not touched: apply() returns its text unchanged, so it stays byte-identical. Above
1023 rows, on adjoint.cuda_source's final text (after con512, whose edits such a build always takes, whatever its
contact capacity: 16-bit row contact index, k_post's shared state at 128 contacts / 512 rows, bigger worlds in
Hand::big):
  - the tape header ncon(9) | nefc(12) << 9 | nlim(6) << 21 | niter(5, saturating at 31) << 27, and its device reads;
  - EFC_BITS 12 (the warp-uniform row count);
  - the tape's zone words (one bit per row, 32 rows per word): written and read lane-strided over all
    ceil(NEFC / 32) words instead of one word per lane;
  - the Newton line search (pyramidal and elliptic): the rows are read from the world's state on every pass instead
    of kept in registers (RT = NEFC / 32 per lane, at most 32, with 2-bit piece codes in 64 bits); a row's piece at the
    last step is recomputed instead of kept, so the stopping test is the same (every row kept its piece).
Refused above 1023 rows (check()): noslip (its pass packs row indices in 10 bits) and terrain builds. tape.decode
reads the header with con512.header_shifts(max_contacts, nefc)."""
from nablaengine.forest_engine import con512

MAX_ROWS = 4095
NOTE = "  // (rows4095)"


def needed(nefc):
    """True when a build of nefc constraint rows per world needs these edits (more than 1023)."""
    return nefc is not None and int(nefc) > 1023


def check(m, max_contacts, terrain=None, noslip=False, nefc=None):
    """Raise ValueError where a build of more than 1023 rows per world is not supported."""
    if not needed(nefc):
        return
    if int(nefc) > MAX_ROWS:
        raise ValueError(f"{nefc} constraint rows per world: the forest engine holds at most {MAX_ROWS}")
    bad = [k for k, v in (("noslip (opt.noslip_iterations > 0)", noslip), ("terrain", terrain is not None)) if v]
    if bad:
        raise ValueError(f"{nefc} constraint rows per world (above 1023): not with {', '.join(bad)}")


PYR_OLD = '    constexpr int RT = (NEFC + 31) / 32;\n    typedef typename ZWord<(RT <= 16)>::T ZT;  // 2 bits per row\n    static_assert(RT <= 32, "the rows\' piece codes in 64 bits");\n    const int nefc = s.nefc;\n    float rx[RT], rj[RT], rD[RT], rF[RT];\n#pragma unroll\n    for (int t = 0; t < RT; t++) {\n      int r = lane + 32 * t;\n      bool v = r < nefc;\n      rx[t] = v ? s.efc_jar[r] : 0.f; rj[t] = v ? s.efc_jv[r] : 0.f; rD[t] = v ? s.efc_D[r] : 0.f;\n      rF[t] = row_floss(s, r);\n    }\n    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f;\n    ZT zprev = 0u;\n    bool newton = false;\n    for (int k = 0; k <= 40; k++) {\n      float fd = 0.f, fdd = 0.f;\n      ZT z = 0u;\n#pragma unroll\n      for (int t = 0; t < RT; t++) {\n        if (32 * t >= nefc) break;\n        float ds, dd, jv = rj[t];\n        z |= (ZT)row_piece(lane + 32 * t, rx[t] + alpha * jv, rD[t], rF[t], &ds, &dd) << (2 * t);\n        fd += ds * jv; fdd += dd * jv * jv;\n      }\n      if (__all_sync(0xffffffffu, newton && z == zprev)) break;  // the last Newton step kept every row on its piece\n      if (k == 40) break;\n#ifdef DK_PROFILE\n      if (lane == 0) s.prof[13]++;\n#endif\n      fd = warp_sum(fd) + a1 + alpha * a2;\n      fdd = warp_sum(fdd) + a2;\n      if (k == 0) { d0 = fd; if (UNIFORM(d0 >= 0.f)) break; }\n      if (UNIFORM(fabsf(fd) <= 1e-7f * fabsf(d0))) break;\n      if (fd < 0.f) lo = alpha; else hi = alpha;\n      float nx = alpha - fd / fdd;\n      newton = nx > lo && nx < hi;\n      if (!newton) nx = hi < 1e29f ? 0.5f * (lo + hi) : 2.f * fmaxf(alpha, 1e-6f);\n      zprev = z;\n      alpha = nx;\n    }\n    // move along p: qacc, M qacc and J qacc - aref are linear in alpha; with the new cost (as total_cost) and the rows\'\n    // forces for newton_grad\n    float g = 0.f;\n    for (int i = lane; i < NV; i += 32) {\n      float qa = s.qacc[i] + alpha * s.p[i], ma = s.Ma[i] + alpha * s.Mp[i];\n      s.qacc[i] = qa; s.Ma[i] = ma;\n      g += 0.5f * (ma - s.qsm[i]) * (qa - s.qacc0[i]);\n    }\n    bool chg = false;  // a row of this lane changes its zone (tape: the Hessian factored above is then out of date)\n#pragma unroll\n    for (int t = 0; t < RT; t++) {\n      int r = lane + 32 * t;\n      if (32 * t >= nefc) break;\n      if (r < nefc) {\n        float xn = rx[t] + alpha * rj[t], ds, dd;\n        int z0 = row_piece(r, rx[t], rD[t], rF[t], &ds, &dd), z1 = row_piece(r, xn, rD[t], rF[t], &ds, &dd);\n        chg |= z0 != z1;\n        g += row_cost(z1, xn, rD[t], rF[t]);\n        s.efc_jar[r] = xn;\n        s.efc_jv[r] = -ds;  // the line search\'s J p is not needed any more\n      }\n    }\n    zsame = !__any_sync(0xffffffffu, chg);  // then the next H is this one\n'

PYR_NEW = """    // (rows4095) more than 1023 rows: each pass reads the lane's rows r = lane + 32 t from the world's state (jar,
    // J p, D, frictionloss bound; zeros past nefc), and a row's piece at the last step is recomputed, not kept as a code
    const int nefc = s.nefc;
    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f, aprev = 0.f;
    bool newton = false;
    for (int k = 0; k <= 40; k++) {
      float fd = 0.f, fdd = 0.f;
      bool same = true;  // every row of the lane on the piece it had at the last step
#pragma unroll 1
      for (int t = 0; 32 * t < nefc; t++) {
        const int r = lane + 32 * t;
        const bool v = r < nefc;
        const float x = v ? s.efc_jar[r] : 0.f, jv = v ? s.efc_jv[r] : 0.f, D = v ? s.efc_D[r] : 0.f, F = row_floss(s, r);
        float ds, dd, ds0, dd0;
        const int zc = row_piece(r, x + alpha * jv, D, F, &ds, &dd);
        if (k > 0) same &= zc == row_piece(r, x + aprev * jv, D, F, &ds0, &dd0);
        fd += ds * jv; fdd += dd * jv * jv;
      }
      if (__all_sync(0xffffffffu, newton && same)) break;  // the last Newton step kept every row on its piece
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
      aprev = alpha;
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
#pragma unroll 1
    for (int t = 0; 32 * t < nefc; t++) {
      const int r = lane + 32 * t;
      if (r < nefc) {
        const float x = s.efc_jar[r], jv = s.efc_jv[r], D = s.efc_D[r], F = row_floss(s, r);
        float xn = x + alpha * jv, ds, dd;
        int z0 = row_piece(r, x, D, F, &ds, &dd), z1 = row_piece(r, xn, D, F, &ds, &dd);
        chg |= z0 != z1;
        g += row_cost(z1, xn, D, F);
        s.efc_jar[r] = xn;
        s.efc_jv[r] = -ds;  // the line search's J p is not needed any more
      }
    }
    zsame = !__any_sync(0xffffffffu, chg);  // then the next H is this one
"""

ELL_NEW = """    // (rows4095) more than 1023 rows: each pass reads the lane's rows from the world's state, the elliptic rows (kind 4)
    // skipped there (their cost per contact: EllLs below); a row's piece at the last step is recomputed, not kept
    const int nefc = s.nefc;
    const int ncon_e = min(s.ncon, MAXCON);
    EllLs el[CPL];  // the lane's contacts lane + 32 h
#pragma unroll
    for (int h2 = 0; h2 < CPL; h2++) ell_ls_load(s, lane + 32 * h2, ncon_e, el[h2]);
    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f, aprev = 0.f;
    unsigned zeprev = 0u;  // the contacts' zones, 2 bits each (CPL <= 16)
    bool newton = false;
    for (int k = 0; k <= 40; k++) {
      float fd = 0.f, fdd = 0.f;
      bool same = true, cone = false;
#pragma unroll 1
      for (int t = 0; 32 * t < nefc; t++) {
        const int r = lane + 32 * t;
        const bool v = r < nefc;
        if (v && s.efc_kind[r] == 4) continue;
        const float x = v ? s.efc_jar[r] : 0.f, jv = v ? s.efc_jv[r] : 0.f, D = v ? s.efc_D[r] : 0.f, F = row_floss(s, r);
        float ds, dd, ds0, dd0;
        const int zc = row_piece(r, x + alpha * jv, D, F, &ds, &dd);
        if (k > 0) same &= zc == row_piece(r, x + aprev * jv, D, F, &ds0, &dd0);
        fd += ds * jv; fdd += dd * jv * jv;
      }
      unsigned ze = 0u;
#pragma unroll
      for (int h2 = 0; h2 < CPL; h2++) {
        float e1, e2, ec;
        const int zz = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);
        ze |= (unsigned)zz << (2 * h2);
        cone |= zz == 2;
        fd += e1; fdd += e2;
      }
      if (__all_sync(0xffffffffu, newton && same && ze == zeprev && !cone)) break;  // every row / contact kept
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
      zeprev = ze;
      aprev = alpha;
      alpha = nx;
    }
    // move along p: qacc, M qacc and J qacc - aref are linear in alpha; with the new cost (as total_cost) and the rows'
    // forces for newton_grad (the elliptic rows' per contact, after their rows' jar are all written)
    float g = 0.f;
    for (int i = lane; i < NV; i += 32) {
      float qa = s.qacc[i] + alpha * s.p[i], ma = s.Ma[i] + alpha * s.Mp[i];
      s.qacc[i] = qa; s.Ma[i] = ma;
      g += 0.5f * (ma - s.qsm[i]) * (qa - s.qacc0[i]);
    }
    bool chg = false;  // a row of this lane changes its zone (tape: the Hessian factored above is then out of date)
#pragma unroll 1
    for (int t = 0; 32 * t < nefc; t++) {
      const int r = lane + 32 * t;
      if (r < nefc) {
        const float x = s.efc_jar[r], jv = s.efc_jv[r];
        float xn = x + alpha * jv, ds, dd;
        if (s.efc_kind[r] == 4) { s.efc_jar[r] = xn; continue; }
        const float D = s.efc_D[r], F = row_floss(s, r);
        int z0 = row_piece(r, x, D, F, &ds, &dd), z1 = row_piece(r, xn, D, F, &ds, &dd);
        chg |= z0 != z1;
        g += row_cost(z1, xn, D, F);
        s.efc_jar[r] = xn;
        s.efc_jv[r] = -ds;  // the line search's J p is not needed any more
      }
    }
    __syncwarp();
    bool econe = false;
#pragma unroll
    for (int h2 = 0; h2 < CPL; h2++) {
      float e1, e2, ec0, ec;
      const int z0 = ell_ls_eval(el[h2], 0.f, &e1, &e2, &ec0), z1 = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);
      chg |= z0 != z1;
      econe |= z1 == 2;
      g += ec;
      ell_forces(s, lane + 32 * h2, ncon_e);
    }
    zsame = !__any_sync(0xffffffffu, chg || econe);  // then the next H is this one (a cone contact's changes with jar)
"""

ZONE_W_OLD = ("    unsigned z = zone_word(s, lane);\n"
              "    if (lane < (NEFC + 31) / 32) __stcs(rec + OFF_ZONE + lane, __uint_as_float(z));\n")
ZONE_W_NEW = ("    {  // (rows4095) every zone word: rows 32 w .. 32 w + 31 into word w (0 past nefc)\n"
              "      const int nefc_z = s.nefc;\n"
              "      for (int r0 = 0; r0 < NEFC; r0 += 32) {\n"
              "        const int r = r0 + lane;\n"
              "        const unsigned b = __ballot_sync(0xffffffffu, r < nefc_z && row_zone(s, r, s.efc_jar[r]) == 1);\n"
              "        if (lane == 0) __stcs(rec + OFF_ZONE + (r0 >> 5), __uint_as_float(b));\n"
              "      }\n"
              "    }\n")
ZONE_R_OLD = "if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));"
ZONE_R_NEW = ("for (int zw_ = lane; zw_ < (NEFC + 31) / 32; zw_ += 32) s.zone[zw_] = __float_as_uint(__ldcs(rec + OFF_ZONE + zw_));"
              + NOTE)

EDITS = (  # (anchor, replacement, at least this many times; all replaced) on con512's text
    ("#define EFC_BITS (NEFC > 255 ? 10 : 8)", "#define EFC_BITS 12" + NOTE + " ", 1),
    ("(unsigned)s.nefc << 9 | (unsigned)(s.nefc_dof - NFLOSS) << 19\n                    | (unsigned)min(it, 127) << 25;",
     "(unsigned)s.nefc << 9 | (unsigned)(s.nefc_dof - NFLOSS) << 21\n                    | (unsigned)min(it, 31) << 27;", 0),
    ("(unsigned)ncon | (unsigned)s.nefc << 9 | (unsigned)min(it, 127) << 25;",
     "(unsigned)ncon | (unsigned)s.nefc << 9 | (unsigned)min(it, 31) << 27;", 0),
    ("((unsigned)s.hdr >> 19) & 63", "((unsigned)s.hdr >> 21) & 63", 0),
    (ZONE_W_OLD, ZONE_W_NEW, 1),
    (ZONE_R_OLD, ZONE_R_NEW, 1),
)


def apply(src, max_contacts, nefc):
    """adjoint.cuda_source's final text for a build of nefc rows per world: unchanged up to 1023 rows."""
    if not needed(nefc):
        return src
    src = con512.apply(src, max(int(max_contacts), 256))
    from nablaengine.forest_engine import elliptic
    if elliptic.LS_NEW in src:
        if src.count(elliptic.LS_NEW) != 1:
            raise RuntimeError("rows4095: the elliptic line search not found once")
        src = src.replace(elliptic.LS_NEW, ELL_NEW)
    else:
        if src.count(PYR_OLD) != 1:
            raise RuntimeError("rows4095: the line search not found once (edited by another module?)")
        src = src.replace(PYR_OLD, PYR_NEW)
    for a, b, n in EDITS:
        k = src.count(a)
        if k < n:
            raise RuntimeError(f"rows4095: anchor found {k} times, expected at least {n}: {a[:70]!r}")
        src = src.replace(a, b)
    if src.count("<< 27;") < 1:
        raise RuntimeError("rows4095: the tape header's write not found")
    left = [p for p in ("float rx[RT]", "if (lane < (NEFC + 31) / 32)", "s.hdr >> 19)", "<< 25;", "min(it, 127)")
            if p in src]
    if left:
        raise RuntimeError(f"rows4095: sites of the 1023-row layout left in the text: {left}")
    return src
