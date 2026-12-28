"""Pooled contact-geometry dual passes outside k_adjoint (on by default; DK_ADJ_GEOM_POOL=0: off, the text unchanged).

On models with box-box (bb_box_box_t<D1>) or sphere/capsule-box (cb_segs_t<D1>) contacts, compiling those dual
replays inside k_adjoint's call graph drives k_adjoint to 255 registers/thread (8 worlds/SM = 1,056 worlds/wave on
GH200) and ~360-400 KB SASS (above Hopper's 128 KB L1 I-cache, 70%+ instruction-fetch stalls).

Because contact-geometry replay and its 12 pose-direction tangents depend only on the forward tape's qpos, contact
table, zone bits and per-world object_size (not on reverse cotangents), this pass lifts them into standalone kernels
launched before k_adjoint inside the same CUDA graph:
  1. k_agp_prep (grid nw * nsub, 32 threads/block): queues active quadratic-zone box-box and sphere/capsule-box contacts
     into separate contiguous queues (zero warp divergence across pair classes; capacity nw * nsub * MAXCON, no overflow
     possible). The geoms' poses are the forward's, on the tape (OFF_GPOSE).
  2. k_agp_bb / k_agp_cb (grid-stride, 64 threads/block, 12 threads per active contact): each kernel compiles only its
     own primitive's D1 pass (fits inside L1 I-cache), writing values (dist, pos, frame, br) and 12 * 7 tangents.
  3. k_adjoint: has all call edges to bb_slot_t<D1>, cb_slot_t<D1>, bb_coop and cb_coop stripped (in production; debug
     builds keep them), loads values and tangents from the pool, contracts with (cot, nbar) in the exact same order,
     and stays in the ~128-register forest_adj_light regime (up to 16 worlds/SM = 2,112 worlds/wave on GH200).

Bitwise equal to the unpooled adjoint (exact same D1/RF arithmetic and contact reduction order), except for contacts
with smooth surfaces, which start from the forward's point (rounding)."""
import re

from nablaengine import config
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

VAR = "DK_ADJ_GEOM_POOL"


def enabled():
    """$DK_ADJ_GEOM_POOL: 1 (default) lifts box-box and sphere/capsule-box duals out of k_adjoint, 0 leaves them."""
    v = (config.env.get(VAR) or "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: must be 0 or 1")
    return v == "1"


def pairs(m):
    """True when the pool is on and forest model m has pairs for it (then the tape holds the geoms' poses: tape.py)."""
    from nablaengine.contact.friction import noslip
    from nablaengine.model import topology
    if not enabled() or noslip.enabled(m):
        return False
    return bool(topology.box_prim(m) or topology.has_sphere_box(m) or topology.has_capsule_box(m))


def active(m, terrain=None, surrogate=False, noslip=False):
    """True when the pool applies to forest model m."""
    return pairs(m) and terrain is None and not surrogate and not noslip


HEAD = _cu.section("adj_geom_pool.cuh", "head")

POOL_DEVICE = _cu.section("adj_geom_pool.cuh", "dev")


def _wrap_geom_branch(src, start_anchor, macro_guard, what):
    """Wrap an `if (...) { ... return br;\n  }\n` branch inside adj_contact_geom with `#if !<macro> || defined(DK_ADJ_DEBUG)`."""
    if src.count(start_anchor) != 1:
        raise RuntimeError(f"adj_geom_pool: {what} branch found {src.count(start_anchor)} times")
    i = src.index(start_anchor)
    end_tok = "    return br;\n  }\n"
    j = src.index(end_tok, i) + len(end_tok)
    body = src[i:j]
    return src[:i] + f"#if !{macro_guard} || defined(DK_ADJ_DEBUG)\n" + body + "#endif\n" + src[j:]


def apply(src, m, terrain=None, surrogate=False, noslip=False):
    """Apply pooled box-box / sphere-capsule-box contact-geometry VJPs to adjoint.cuda_source's text
    (placed after elliptic / equality / world_params / body_params and BEFORE object_size / rows4095 / con512)."""
    if not active(m, terrain=terrain, surrogate=surrogate, noslip=noslip):
        return src
    from nablaengine.model import topology
    bb = bool(topology.box_prim(m))
    cb = bool(topology.has_sphere_box(m) or topology.has_capsule_box(m))

    # 1. Extract the contact row/zone calculation from adj_contacts (already edited by elliptic/equality)
    adj_fn = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
    if src.count(adj_fn) != 1:
        raise RuntimeError("adj_geom_pool: adj_contacts not found once")
    ia = src.index(adj_fn)
    b3_tok = "    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);\n"
    rz_start = src.index(b3_tok, ia) + len(b3_tok)
    rz_end = src.index("    bool bad = false;\n", rz_start)
    row_zone = src[rz_start:rz_end]

    # 2. Insert HEAD macros before adj_contact_geom (and before BB_COOP_ON / CB_COOP_ON checks)
    if bb and "// MuJoCo Warp's box_box (" in src:
        anchor_bb = "// MuJoCo Warp's box_box ("
        src = src.replace(anchor_bb, "#if !BOX_BOX_CCD\n#define DK_AGP_BB_INLINE 1\n#endif\n" + anchor_bb, 1)
    head = HEAD.replace("@BB@", str(int(bb))).replace("@CB@", str(int(cb)))
    geom_decl = "__device__ __noinline__ int adj_contact_geom("
    # Put HEAD right before the earliest of CYC_FN / CB_COOP_ON / BB_COOP_ON / adj_contact_geom
    anchors = [a for a in (
        "#ifndef DK_CAPBOX_COOP\n",
        "#ifndef DK_CONTACT_COOP\n",
        geom_decl,
    ) if a in src]
    pos = min(src.index(a) for a in anchors)
    src = src[:pos] + head + src[pos:]

    # 3. Disable in-kernel bb_coop and cb_coop when AGP handles those pair classes (removes their call edges + dead code)
    if bb and "#define BB_COOP_ON 1  // box-box contacts" in src:
        src = src.replace("#define BB_COOP_ON 1  // box-box contacts",
                          "#define BB_COOP_ON (!AGP_BB_ON)  // (adj_geom_pool disables in-kernel bb_coop)")
    if cb and "#define CB_COOP_ON DK_CAPBOX_COOP\n" in src:
        src = src.replace("#define CB_COOP_ON DK_CAPBOX_COOP\n",
                          "#define CB_COOP_ON (DK_CAPBOX_COOP && !AGP_CB_ON)  // (adj_geom_pool disables in-kernel cb_coop)\n")

    # 4. Strip inline box-box and sphere/capsule-box branches from adj_contact_geom in production (!DK_ADJ_DEBUG)
    if bb:
        src = _wrap_geom_branch(src, "  if (t1 == 3 && t2 == 3) {  // box-box, the separating-axis primitive",
                                "AGP_BB_ON", "box-box primitive")
    if cb:
        src = _wrap_geom_branch(src, "  if ((t1 == 1 || t1 == 2) && t2 == 3) {  // sphere-box / capsule-box contact",
                                "AGP_CB_ON", "capbox")

    # 5. Add s.agp_wk to struct Adj and populate in k_adjoint's substep loop
    hdr_field = re.findall(r"  int hdr;  // the record's header: [^\n]*\n", src)  # (nv128 has its own comment there)
    if len(hdr_field) != 1:
        raise RuntimeError("adj_geom_pool: Adj::hdr not found once")
    src = src.replace(hdr_field[0], hdr_field[0] + "  int agp_wk;  // (adj_geom_pool) the record's index w * nsub + k\n", 1)

    r_set = "    const size_t r = (size_t)w * nsub + k;\n"
    if src.count(r_set) != 1:
        raise RuntimeError("adj_geom_pool: k_adjoint substep record index not found once")
    src = src.replace(r_set, r_set + "    s.agp_wk = (int)r;  // (adj_geom_pool)\n", 1)

    # 6. Hook adj_contact_one: load replay values & contract tangents from g_agp for pooled pairs
    mt_rep = re.search(r"\n( *)(const int br = (adj_pair_geom(?:_aux)?\(pair, slot, [^\n]*\));\n)", src)
    if mt_rep is None or src.count(mt_rep.group(2)) != 1:
        raise RuntimeError("adj_geom_pool: no single replay call in adj_contact_one")
    ind = mt_rep.group(1)
    call_rep = mt_rep.group(3)
    rep_new = (
        f"{ind}int br = -1;\n"
        f"{ind}int agp_slot = -1;\n"
        f"#if AGP_ON\n"
        f"{ind}if (!dbg && AGP_PAIR(pair) && g_agp.idx) {{\n"
        f"{ind}  agp_slot = g_agp.idx[(size_t)s.agp_wk * MAXCON + c];\n"
        f"{ind}  if (agp_slot >= 0) {{\n"
        f"{ind}    const float* ar_ = g_agp.res + (size_t)agp_slot * AGP_RW;\n"
        f"{ind}    if (__ldcs(ar_ + 13) > 0.f) {{\n"
        f"{ind}      d = __ldcs(ar_ + 0);\n"
        f"{ind}      for (int t = 0; t < 3; t++) p[t] = __ldcs(ar_ + 1 + t);\n"
        f"{ind}      for (int t = 0; t < 9; t++) fr[t] = __ldcs(ar_ + 4 + t);\n"
        f"{ind}      nu = __int_as_float(0x7f800000);\n"
        f"{ind}      br = (int)__ldcs(ar_ + 14);\n"
        f"{ind}    }}\n"
        f"{ind}  }}\n"
        f"{ind}}} else\n"
        f"#endif\n"
        f"{ind}{{ br = {call_rep}; }}\n"
    )
    src = src[:mt_rep.start() + 1] + rep_new + src[mt_rep.end():]

    mt_vjp = re.search(r"\n( *)__syncwarp\(__activemask\(\)\);\n\1(adj_pair_geom(?:_aux)?\(pair, slot, [^\n]*cot, gb[^\n]*\);)\n", src)
    if mt_vjp is None:
        raise RuntimeError("adj_geom_pool: no VJP adj_pair_geom call in adj_contact_one")
    ind2 = mt_vjp.group(1)
    call_vjp = mt_vjp.group(2)
    vjp_new = (
        f"#if AGP_ON\n"
        f"{ind2}if (agp_slot >= 0) {{\n"
        f"{ind2}  const float* at_ = g_agp.res + (size_t)agp_slot * AGP_RW + 16;\n"
        f"{ind2}  float nbar[3];\n"
        f"{ind2}  make_frame_vjp(fr, cot + 4, nbar);\n"
        f"{ind2}  for (int j = 0; j < 12; j++) {{\n"
        f"{ind2}    float gv_ = cot[0] * __ldcs(at_ + 7 * j);\n"
        f"{ind2}    for (int q = 0; q < 3; q++)\n"
        f"{ind2}      gv_ += cot[1 + q] * __ldcs(at_ + 7 * j + 1 + q) + nbar[q] * __ldcs(at_ + 7 * j + 4 + q);\n"
        f"{ind2}    gb[j] = gv_;\n"
        f"{ind2}  }}\n"
        f"{ind2}}} else\n"
        f"#endif\n"
        f"{ind2}{{\n"
        f"{ind2}  __syncwarp(__activemask());\n"
        f"{ind2}  {call_vjp}\n"
        f"{ind2}}}\n"
    )
    src = src[:mt_vjp.start() + 1] + vjp_new + src[mt_vjp.end():]

    # 7. Emit pool kernels right before k_adjoint
    pool_code = POOL_DEVICE.replace("@ROW_ZONE@\n", row_zone)
    fields, loads = "", ""  # what k_agp_prep's state needs besides the header, the contacts and the zone bits
    if m.nv > 64:  # (nv128: the active limits are counted in the record's reserved word, not in its header)
        from nablaengine.engine.capacity import nv128
        if len(nv128.NLIM_RE.findall(pool_code)) != 1:
            raise RuntimeError("adj_geom_pool: k_agp_prep's nlim not found once")
        pool_code = nv128.NLIM_RE.sub("s.nlimw", pool_code)
        fields, loads = " int nlimw;", nv128.PRE_NLIM
    if "s.q" in row_zone:  # (tendon limits: whether a row is there depends on the pose)
        fields += " float q[NQ];"
        loads += "  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);\n"
    for old, new in ((" int hdr; };\n", f" int hdr;{fields} }};\n"), ("  if (lane == 0) s.hdr = ", loads + "  if (lane == 0) s.hdr = ")):
        if pool_code.count(old) != 1:
            raise RuntimeError("adj_geom_pool: k_agp_prep's state not found once")
        pool_code = pool_code.replace(old, new)
    k_decl = "__global__ void k_adjoint("
    if src.count(k_decl) != 1:
        raise RuntimeError("adj_geom_pool: k_adjoint declaration not found once")
    return src.replace(k_decl, pool_code + k_decl, 1)


# ---- FFI unit launch & buffer reservation (exact analogue of contact_coop.pool_unit / FFI_POOL) ------------------
LAUNCH = "  k_adjoint<<<nw, 32, g_adj_smem[dev], st>>>(nw, nsub, "
LAUNCH_PRE = _cu.section("adj_geom_pool.cuh", "launch_pre")
# k_adjoint's steps before the contacts (tape loads, solves, the first tree pass) run while the pools do
LAUNCH_EARLY = "  DK_LAUNCH(AGP_ON, -1, k_adjoint, nw, 32, g_adj_smem[dev], st, nw, nsub, "

UNIT_DECL = ('extern "C" __attribute__((weak)) void* dk_agp_buf(int dev, long long* bytes);  '
             '// (forest_engine.adj_geom_pool: the FFI unit\'s)\n'
             'extern "C" __attribute__((weak)) int dk_agp_reserve(int dev, long long bytes);  '
             '// (forest_engine.adj_geom_pool: lazy reserve outside CUDA graph capture)\n')


def pool_unit(t):
    """A variant unit's text with adj_geom_pool's pre-kernel launches and <pfx>_agp_bytes(nw, nsub)."""
    if t.count(LAUNCH) != 1:
        raise RuntimeError("adj_geom_pool.pool_unit: k_adjoint launch not found once")
    i = t.index(LAUNCH)
    launch = LAUNCH if "#define CY_POOL 1" in t else LAUNCH_EARLY  # (cy_pool: contact_coop launches k_adjoint itself)
    t = t[:i] + LAUNCH_PRE + launch + t[i + len(LAUNCH):]
    k = t.index('extern "C" int ')
    pfx = t[k:].split("(", 1)[0].split()[-1].rsplit("_", 1)[0]
    exp = (f'extern "C" long long {pfx}_agp_bytes(int nw, int nsub) {{ return agp_bytes(nw, nsub); }}  '
           '// (forest_engine.adj_geom_pool)\n')
    return t[:k] + UNIT_DECL + exp + t[k:]


FFI_POOL = _cu.section("adj_geom_pool.cuh", "ffi")
