"""Contact capacities above 255 per world (max_contacts 256 .. 511), with constraint rows up to 1023 (or up to 4095
when combined with forest_engine.rows4095).

A build of at most 255 contacts is not touched: apply() returns its text unchanged, so it stays byte-identical. Above
255, the edits on adjoint.cuda_source's final text:
  - a row's contact index (efc_a) in 16 bits instead of 8; uniform_int's contact-count width CON_BITS 9;
  - the tape header ncon(9) | nefc(10) << 9 | nlim(6) << 19 | niter(7, saturating at 127) << 25 (nv128: nlim in the
    reserved word, ncon | nefc << 9 | niter << 25; rows4095 widens nefc to 12 bits), and every device read of it;
  - k_post's shared-memory state at the capacity of 128 contacts and 512 rows: a world with more uses the
    full-capacity state in global memory (Hand::big), the same code (DK_SPLIT_ALL_BIG's path), so the shared memory
    per world stays that of a 128-contact build.
Refused above 255 (check()): noslip (its pass packs contact indices in 8 bits and caps its directions at 128), terrain
builds (their slot tables), and rows above 4095 (forest_engine.rows4095's cap). tape.decode reads the header with
header_shifts()."""
import re

MAX_CONTACTS = 511
NOTE = "  // (con512)"


def needed(max_contacts):
    """True when a build of max_contacts contacts per world needs these edits (more than 255)."""
    return max_contacts is not None and int(max_contacts) > 255


def header_shifts(max_contacts, nefc=None):
    """The tape header's (ncon mask, nefc shift, nlim shift, niter shift, nefc mask) for a build of max_contacts
    contacts and nefc rows (above 1023 rows: forest_engine.rows4095's layout)."""
    if nefc is not None and int(nefc) > 1023:
        return (511, 9, 21, 27, 4095)
    return (511, 9, 19, 25, 1023) if needed(max_contacts) else (255, 8, 18, 24, 1023)


def check(m, max_contacts, terrain=None, noslip=False, nefc=None):
    """Raise ValueError where a build of more than 255 contacts per world is not supported."""
    if not needed(max_contacts):
        return
    if int(max_contacts) > MAX_CONTACTS:
        raise ValueError(f"max_contacts={max_contacts}: the forest engine holds 1 .. {MAX_CONTACTS} contacts per world")
    bad = [k for k, v in (("noslip (opt.noslip_iterations > 0)", noslip), ("terrain", terrain is not None)) if v]
    if bad:
        raise ValueError(f"max_contacts={max_contacts} (above 255): not with {', '.join(bad)}")
    if nefc is not None and nefc > 4095:
        raise ValueError(f"max_contacts={max_contacts}: {nefc} constraint rows, at most 4095 (rows4095)")


EDITS = (  # (anchor, replacement, at least this many times; all replaced)
    ("#define CON_BITS (MAXCON > 127 ? 8 : 7)", "#define CON_BITS 9" + NOTE + " ", 1),
    ("unsigned char efc_kind[NEFC], efc_a[NEFC];", "unsigned char efc_kind[NEFC]; unsigned short efc_a[NEFC];" + NOTE, 2),
    ("unsigned char efc_kind[NR], efc_a[NR];", "unsigned char efc_kind[NR]; unsigned short efc_a[NR];" + NOTE, 1),
    ("unsigned char *efc_kind, *efc_a;", "unsigned char* efc_kind; unsigned short* efc_a;" + NOTE, 1),
    ("MAXCON <= 255, \"two dofs per lane; contact counts in 8 bits\"",
     "MAXCON <= 511, \"two dofs per lane; contact counts in 9 bits (con512)\"", 0),
    ("MAXCON <= 255, \"NDL dofs per lane (nv128); contact counts in 8 bits\"",
     "MAXCON <= 511, \"NDL dofs per lane (nv128); contact counts in 9 bits (con512)\"", 0),
    ("unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)(s.nefc_dof - NFLOSS) << 18\n"
     "                    | (unsigned)min(it, 255) << 24;",
     "unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 9 | (unsigned)(s.nefc_dof - NFLOSS) << 19\n"
     "                    | (unsigned)min(it, 127) << 25;" + NOTE, 0),
    ("unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 8 | (unsigned)min(it, 255) << 24;",
     "unsigned hd = (unsigned)ncon | (unsigned)s.nefc << 9 | (unsigned)min(it, 127) << 25;" + NOTE, 0),
    ("#ifndef SPLIT_NCON\n", "#ifndef SPLIT_NCON\n#define SPLIT_NCON 128" + NOTE + ": more contacts or rows: Hand::big\n"
     "#endif\n#ifndef SPLIT_NEFC\n#define SPLIT_NEFC 512\n#endif\n#ifndef SPLIT_NCON\n", 1),
)
NCON_RE = re.compile(r"\bs\.hdr & 255\b")
NCON8_RE = re.compile(r"uniform_int\(s\.hdr & 511, 8\)")
NLIM_RE = re.compile(r"\(\(unsigned\)s\.hdr >> 18\) & 63(u?)")


def apply(src, max_contacts):
    """adjoint.cuda_source's final text for a build of max_contacts contacts per world: unchanged up to 255."""
    if not needed(max_contacts):
        return src
    for a, b, n in EDITS:
        k = src.count(a)
        if k < n:
            raise RuntimeError(f"con512: anchor found {k} times, expected at least {n}: {a[:70]!r}")
        src = src.replace(a, b)
    if src.count("(unsigned)s.nefc << 9") != 1:
        raise RuntimeError("con512: the tape header's write not found once")
    if "MAXCON <= 511" not in src:
        raise RuntimeError("con512: the contact-count static_assert not found")
    src = NCON_RE.sub("s.hdr & 511", src)
    src = NCON8_RE.sub("uniform_int(s.hdr & 511, 9)", src)
    src = NLIM_RE.sub(lambda mt: f"((unsigned)s.hdr >> 19) & 63{mt.group(1)}", src)
    left = [p for p in (r"\bs\.hdr & 255\b", r"s\.hdr >> 18\)", r"MAXCON <= 255", r"unsigned char efc_kind\[[A-Z]+\], efc_a",
                        r"\(unsigned\)s\.nefc << 8\b", r"\bs\.hdr >> 8\b", r"\bs\.hdr >> 24\b") if re.search(p, src)]
    if left:
        raise RuntimeError(f"con512: 8-bit contact sites left in the text: {left}")
    return src
