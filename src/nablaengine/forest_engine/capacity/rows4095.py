"""Constraint-row capacities above 1023 per world (max_rows 1024 .. 4095), with forest_engine.con512's encodings.

A build of at most 1023 rows is not touched: apply() returns its text unchanged, so it stays byte-identical. Above
1023 rows, on adjoint.cuda_source's final text (after con512, whose edits such a build always takes, whatever its
contact capacity: 16-bit row contact index, k_post's shared state at 128 contacts / 512 rows, bigger worlds in
Hand::big):
  - defines ROWS4095=1, selecting the register-free Newton line search in engine_common/newton_ls.cuh (pyramidal & elliptic);
  - the tape header ncon(9) | nefc(12) << 9 | nlim(6) << 21 | niter(5, saturating at 31) << 27, and its device reads;
  - EFC_BITS 12 (the warp-uniform row count);
  - the tape's zone words (one bit per row, 32 rows per word): written and read lane-strided over all
    ceil(NEFC / 32) words instead of one word per lane.
Refused above 1023 rows (check()): noslip (its pass packs row indices in 10 bits) and terrain builds. tape.decode
reads the header with con512.header_shifts(max_contacts, nefc)."""
from nablaengine.forest_engine.capacity import con512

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
    src = "#define ROWS4095 1" + NOTE + "\n" + con512.apply(src, max(int(max_contacts), 256))
    for a, b, n in EDITS:
        k = src.count(a)
        if k < n:
            raise RuntimeError(f"rows4095: anchor found {k} times, expected at least {n}: {a[:70]!r}")
        src = src.replace(a, b)
    if src.count("<< 27;") < 1:
        raise RuntimeError("rows4095: the tape header's write not found")
    left = [p for p in ("if (lane < (NEFC + 31) / 32)", "s.hdr >> 19)", "<< 25;", "min(it, 127)")
            if p in src]
    if left:
        raise RuntimeError(f"rows4095: sites of the 1023-row layout left in the text: {left}")
    return src
