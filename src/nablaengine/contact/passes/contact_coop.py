"""Cooperative VJP passes of the forest engine's adjoint for the costly contact replays.

adj_contacts runs one lane per contact, and adj_contact_one replays each contact's collision over duals on its own lane:
a box-box contact of the separating-axis primitive (model_hooks.ADJ_BOX_BOX_PRIM) once per pose direction (12 D1 runs
of bb_slot_t), a convex pair with a cylinder (g1_engine.cylccd, kind-0 record: the full GJK / EPA search) in
12 / CY_NT dual passes (DN; D1 with CY_NT 1). The warp waits for its slowest lane, so these lanes set the kernel's
time. Here the VJP call of such a contact returns at once and adj_contact_one keeps its record (cot[0..3],
nbar = make_frame_vjp(fr, cot + 4), a marker in cw[19]); after the batch's calls

  bb_coop: the batch's box-box contacts' 12 directions as one job each, spread over the warp (bb_dir: the loop body of
           ADJ_BOX_BOX_PRIM for one direction);
  cy_coop: per cylinder pair of the batch, its 12 / CY_NT dual passes as one job each (cy_dir: cyc_adj's pass, the
           full search, rec null), every one of the pair's contacts in the batch read from the same pass,

and each contact's lane gathers its 12 directions and applies geom_to_body_vjp as adj_contact_one did. Every value is
computed by the same expressions on the same inputs as before, so the gradients are the lane-serial ones' (bitwise
where nvcc contracts the same FMAs). $DK_FOREST_CONTACT_COOP=0 leaves the text unchanged (the previous build)."""
import re
from nablaengine import config
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

VAR = "DK_FOREST_CONTACT_COOP"

CYL_T = "((t1) == 2 && (t2) == 5) || ((t1) == 5 && ((t2) == 5 || (t2) == 3))"  # forest_engine.cylinder.CCD_COND

HEAD = _cu.section("contact_coop.cuh", "head")

BB_DEFER = """#if BB_COOP_ON
    if (cot) return 0;  // (the VJP: adj_contacts' cooperative pass, bb_coop; forest_engine.contact_coop)
#endif
"""

CY_DEFER = """#if CY_COOP_ON
    if (cot && CY_COOP_T(t1, t2)) return br;  // (the VJP: adj_contacts' cooperative pass, cy_coop; a cylinder pair's
    // record is kind 0: cyc_adj's passes run the full search; forest_engine.contact_coop)
#endif
"""

G2B = ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
       "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n")
G2B_NEW = ("#if CT_COOP_ON\n"
           "    if (BB_COOP_PAIR(pair) || CY_COOP_PAIR(pair)) {  // the record for bb_coop / cy_coop "
           "(forest_engine.contact_coop),\n"
           "      for (int t = 0; t < 4; t++) fg[t] = cot[t];   // marked in fg[7]\n"
           "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
           "      fg[7] = 1.f;\n"
           "    } else\n"
           "#endif\n"
           "    {\n" + G2B + "    }\n")

SKIP = "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n"
CALLS = ("#if CT_COOP_ON  // (forest_engine.contact_coop: the deferred VJPs, marked in cw[19] by adj_contact_one)\n"
         "    bb_coop(s, lane, on && BB_COOP_PAIR(pair) && cw[19] != 0.f, pair, slot, cw);\n"
         "#if CY_PRE_ON\n"
         "    if (cyp) cy_post(s, lane, use && (zone || dbg) && CY_COOP_PAIR(pair), pair, cw, cyt);\n"
         "    else\n"
         "#endif\n"
         "    cy_coop(s, lane, on && CY_COOP_PAIR(pair) && cw[19] != 0.f, pair, slot, cw);\n"
         "#endif\n")

CW = ("    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles\n#pragma unroll\n"
      "    for (int k = 0; k < CS_N; k++) cw[k] = 0.f;\n")
PRE_CALL = ("#if CY_PRE_ON  // (forest_engine.contact_coop) the batch's cylinder pairs' passes: values into cw[0..13], "
            "tangents into cyt\n"
            "    float cyt[CY_PRE_R][4][7][CY_NT];\n"
            "    const bool cyp = cy_pre(s, lane, use && (zone || dbg) && CY_COOP_PAIR(pair), pair, slot, cw, cyt, c0 >> 5);\n"
            "#endif\n")
REC = "  if (!rec) { rec = &lrec; rec->kind = -1; }\n"
REC_PRE = """#if CY_PRE_ON
  if (!cot && rec->kind == 3) {  // (forest_engine.contact_coop) cy_pre's values: the replay's (its pass' values)
    *dist = rec->dist;
    for (int k = 0; k < 3; k++) pos[k] = rec->pos[k];
    for (int k = 0; k < 9; k++) fr[k] = rec->fr[k];
    return 0;
  }
  if (!cot && rec->kind == -3) { rec->kind = -1; return -1; }  // (cy_pre: no contact `slot`)
#endif
"""
ONE_PRE = """#if CY_PRE_ON
@I@if (CY_COOP_PAIR(pair) && cs[13] != 0.f) {  // (forest_engine.contact_coop) cy_pre's values for the replay call
@I@  crec.kind = cs[13] > 0.f ? 3 : -3;
@I@  crec.dist = cs[0];
@I@  for (int k = 0; k < 3; k++) crec.pos[k] = cs[1 + k];
@I@  for (int k = 0; k < 9; k++) crec.fr[k] = cs[4 + k];
@I@  for (int k = 0; k < 14; k++) cs[k] = 0.f;
@I@}
#endif
"""

DEVICE = _cu.section("contact_coop.cuh", "dev")

BB_ANCHOR = "    // about the world axes, dR = [e] R), with the collision's branches fixed by the values\n"
CY_ANCHOR = ("    if (cyc_adj(CYT(t1), p1, q1, sz1, CYT(t2), p2, q2, sz2, slot, cot, gb, dist, pos, fr, crec) < 0) "
             "return -1;\n")
ADJ = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
GEOM = "__device__ __noinline__ int adj_contact_geom("
CYC_FN = ("// the forward's contact `slot` of a convex pair with a cylinder (dist, pos, fr: its bits) and, with cot, its "
          "VJP")


def enabled():
    """$DK_FOREST_CONTACT_COOP: 1 (default) the passes, 0 the text unchanged."""
    v = (config.env.get(VAR) or "1").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: must be 0 or 1")
    return v == "1"


def apply(src, bb, cy):
    """src (the forest engine text after model_hooks' other edits: cylccd.apply_rec, capbox and ccd_coop's) with the
    passes for box-box primitive contacts (bb: model_hooks.box_prim) and convex cylinder pairs (cy:
    forest_engine.cylinder.ccd_pairs); unchanged with neither or with $DK_FOREST_CONTACT_COOP=0."""
    if not (bb or cy) or not enabled():
        return src

    def one(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError(f"contact_coop.apply: anchor found {s.count(a)} times: {a[:70]!r}")
        return s.replace(a, b)

    if bb:
        src = one(src, BB_ANCHOR, BB_ANCHOR + BB_DEFER)
    if cy:
        src = one(src, CY_ANCHOR, CY_DEFER + CY_ANCHOR)
        src = one(src, REC, REC + REC_PRE)
        mt = re.search(r"\n( *)(const int br = adj_pair_geom(_aux)?\(pair, slot, [^\n]*&crec\);\n)", src)
        if mt is None or src.count(mt.group(2)) != 1:
            raise RuntimeError("contact_coop.apply: no single replay call in adj_contact_one")
        src = src[:mt.start() + 1] + ONE_PRE.replace("@I@", mt.group(1)) + src[mt.start() + 1:]
        src = one(src, CW, CW + PRE_CALL)
    src = one(src, G2B, G2B_NEW)
    src = one(src, SKIP, CALLS + SKIP)
    head = HEAD.replace("@BB@", str(int(bool(bb)))).replace("@CY@", str(int(bool(cy)))).replace("@CYL_T@", CYL_T)
    if cy and pool_enabled():
        head = "#define CY_POOL 1  // (contact_coop.pool_enabled)\n" + head
    if cy:  # (ahead of cyc_adj, which reads CY_PRE_ON)
        src = one(src, CYC_FN, head + CYC_FN)
    else:
        src = one(src, GEOM, head + GEOM)
    src = one(src, ADJ, DEVICE + ADJ)
    return pool(src) if cy and pool_enabled() else src


# ---- cy_pool (CY_NT >= 2): the pre pass and its launch --------------------------------------------------------------


def pool_enabled():
    """cy_pool on: with CY_NT >= 2 ($DK_CCD_NT, default 4); k_cyp_job needs 2 tangents per pass. ($DK_CY_POOL=0, the
    dual passes inside k_adjoint at any CY_NT, was removed 21 Dec 2026.)"""
    from nablaengine.contact.ccd import convex_ccd as cylccd
    return int(cylccd.ccd_nt()) > 1


PRE_HDR = "__device__ __noinline__ void cyp_pre(Adj& s, const float* rec, int lane, int wk) {"
PRE_MARK = "// (forest_engine.contact_coop: cy_pool's pre pass goes back here)\n"


def pre_aside(src):
    """(src without cy_pool's pre pass, the pre pass; "" if there is none), for edits of adj_substep's record loads that
    the pre pass repeats but does not need; put it back with pre_back."""
    if PRE_HDR not in src:
        return src, ""
    assert src.count(PRE_HDR) == 1 and PRE_MARK not in src, "cy_pool's pre pass"
    i = src.index(PRE_HDR)
    j = src.index("\n}\n", i) + len("\n}\n")
    return src[:i] + PRE_MARK + src[j:], src[i:j]


def pre_back(src, pre):
    return src.replace(PRE_MARK, pre) if pre else src


PRE_PASS = _cu.section("contact_coop.cuh", "pre_pass")
ADJ_STATE = "  int hdr;  // the record's header: ncon | nefc << 8 | nlim << 18 | niter << 24\n"
ADJ_STATE_NEW = ADJ_STATE + "  int cyp_wk;  // (contact_coop cy_pool) the record's index w nsub + k\n"
ADJ_SET = "    const size_t r = (size_t)w * nsub + k;\n"
ADJ_SET_NEW = ADJ_SET + "    s.cyp_wk = (int)r;  // (contact_coop cy_pool)\n"
ADJ_TOP = "  const int lane = threadIdx.x & 31, w = blockIdx.x;  // (& 31: see host.py k_substep)\n  if (w >= nw) return;\n"
ADJ_TOP_NEW = ("  const int cyp_k = (nsub >> 17) & 1 ? (int)(blockIdx.x % (nsub & 0xFFFF)) : -1;  // (cy_pool: the pre pass)\n"
               "  const int lane = threadIdx.x & 31, w = cyp_k >= 0 ? (int)(blockIdx.x / (nsub & 0xFFFF)) : (int)blockIdx.x;\n"
               "  if (w >= nw) return;\n")
ADJ_LOOP = "  APROF(APROF_IO);\n  for (int k = nsub - 1; UNIFORM(k >= 0); k--) {\n"
ADJ_PRE = ("#if CY_POOL_ON\n"
           "  if (cyp_k >= 0) {  // (contact_coop cy_pool) the pre pass of record (w, cyp_k)\n"
           "    __syncwarp();\n"
           "    if (threadIdx.x >= 32) return;\n"
           "    const int ns = nsub & 0xFFFF;\n"
           "    cyp_pre(s, tape + ((size_t)w * ns + cyp_k) * REC_WORDS, lane, w * ns + cyp_k);\n"
           "    return;\n"
           "  }\n"
           "#endif\n")


def pool(src):
    """cy_pool's edits of the engine text (after apply's)."""
    from nablaengine.codegen.text import patch as _patch
    i = src.index(ADJ)
    j = src.index("  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)\n", i)
    k = src.index("\n  }\n", j) + len("\n  }\n")
    poses = src[j:k].replace("// geom_poses (step.py)", "// (cy_pool: adj_contacts' geom poses)")
    pre = PRE_PASS.replace("@GEOM_POSES@\n", poses).replace("@ROW0@", _patch.contact_row_line(src))

    def one(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError(f"contact_coop.pool: anchor found {s.count(a)} times: {a[:70]!r}")
        return s.replace(a, b)
    src = one(src, ADJ_STATE, ADJ_STATE_NEW)
    src = one(src, ADJ_SET, ADJ_SET_NEW)
    src = one(src, ADJ_TOP, ADJ_TOP_NEW)
    # the pre pass's early return goes ahead of the line before the substep loop (the warps' sync)
    a = src.index(ADJ_LOOP)
    b = src.rindex("\n", 0, a - 1) + 1
    if src.count(ADJ_LOOP) != 1:
        raise RuntimeError("contact_coop.pool: k_adjoint's substep loop")
    src = src[:b] + ADJ_PRE + src[b:]
    return one(src, "__global__ void k_adjoint(", pre + "__global__ void k_adjoint(")


LAUNCH = "  k_adjoint<<<nw, 32, g_adj_smem[dev], st>>>(nw, nsub, "
LAUNCH_HEAD = _cu.section("contact_coop.cuh", "launch_head")[:-1]
UNIT_DECL = ('extern "C" __attribute__((weak)) void* dk_cyp_buf(int dev, long long* bytes);  // (contact_coop cy_pool: '
             'the FFI unit\'s)\n')


def pool_unit(t):
    """A variant unit's text (jax_ffi.VARIANT_UNIT after its edits) with cy_pool's launch; also exports
    <unit>_cyp_bytes(nw, nsub)."""
    launch, head = LAUNCH, LAUNCH_HEAD
    if t.count(launch) != 1:
        raise RuntimeError("contact_coop.pool_unit: k_adjoint's launch not found")
    i = t.index(launch)
    j = t.index(";\n", i) + 2
    t = t[:i] + head + t[i + len(launch):j] + "  }\n" + t[j:]
    k = t.index('extern "C" int ')
    pfx = t[k:].split("(", 1)[0].split()[-1].rsplit("_", 1)[0]  # (the unit's prefix: <pfx>_upload)
    exp = (f'extern "C" long long {pfx}_cyp_bytes(int nw, int nsub) {{ return cyp_bytes(nw, nsub); }}  '
           '// (contact_coop cy_pool)\n')
    return t[:k] + UNIT_DECL + exp + t[k:]


FFI_POOL = _cu.section("contact_coop.cuh", "ffi_pool")

