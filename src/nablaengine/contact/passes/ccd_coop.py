"""The cooperative VJP pass of the forest engine's native-CCD box-box contacts (with CY_NT > 1)."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

HEAD = r"""#define CC_COOP_ON (CY_NT > 1)
#ifndef CC_TEST_RECHECK
#define CC_TEST_RECHECK 0  // (tests: 1 fails every record's check in cc_dir: cc_full's path)
#endif
#define CC_COOP_PAIR(pair) (BOX_BOX_CCD && c_gtype[PG1(pair)] == 3 && c_gtype[PG2(pair)] == 3)
#if CC_COOP_ON
#define CC_REC_PARAM , CyRec& crec
#define CC_REC_ARG , crec
#else
#define CC_REC_PARAM
#define CC_REC_ARG
#endif
"""

DEFER = """#if CC_COOP_ON
    if (cot && crec && crec->kind == 1 && t1 == 3 && t2 == 3) return br;  // (ADJ_CCD_DEFER: forest_engine.ccd_coop's
    // pass, cc_coop, takes its VJP)
#endif
"""

DEVICE = _cu.load("ccd_coop.cuh")

G2B = ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
       "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n")
G2B_NEW = ("#if CC_COOP_ON\n"
           "    if (CC_COOP_PAIR(pair) && crec.kind == 1) {  // the record for cc_coop (forest_engine.ccd_coop)\n"
           "      for (int t = 0; t < 4; t++) fg[t] = cot[t];\n"
           "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
           "    } else\n"
           "#endif\n"
           "    {\n" + G2B + "    }\n")

ONE_HEAD = ("__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,\n"
            "                                                 float* dbg) {\n")
REC_DECL = ("  CyRec crec;  // (g1_engine.cylccd: the replay's record for the VJP's call)\n"
            "  crec.kind = -1;\n")
CALL = "adj_contact_one(s, c, pair, slot, zone, cw, dbg)"
BATCH = "    bool bad = false;\n    int cb = -1;"
SKIP = "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n"


def apply(src):
    """src (an adjoint text after g1_engine.cylccd.apply_rec, with model_hooks' ADJ_CCD branch for box-box) with the
    pass: HEAD and DEVICE ahead of adj_contacts, DEFER in the branch, the record hoisted to adj_contacts' batch, the
    deferred contact's record in adj_contact_one and cc_coop after the batch's calls."""
    def one(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError(f"ccd_coop.apply: anchor found {s.count(a)} times: {a[:70]!r}")
        return s.replace(a, b)
    ver = "    if (rec->kind > 0) {  // the record's contact `slot` over RF: the forward's bits, else the full replay\n"
    src = one(src, ver, "#if CC_COOP_ON  // (box-box with adj_contact_one's record: cc_dir checks it, forest_engine.ccd_coop)\n"
                        "    if (rec->kind > 0 && !(!cot && rec != &lrec && t1 == 3 && t2 == 3 && BOX_BOX_CCD)) {\n#else\n"
                        + ver + "#endif\n")
    cyc = "    if (cyc_adj(CYT(t1), p1, q1, sz1, CYT(t2), p2, q2, sz2, slot, cot, gb, dist, pos, fr, crec) < 0) return -1;\n"
    src = one(src, cyc, DEFER + cyc)
    fn = "// the forward's contact `slot` of a convex pair with a cylinder (dist, pos, fr: its bits) and, with cot, its VJP"
    src = one(src, fn, HEAD + fn)
    src = one(src, ONE_HEAD, ONE_HEAD.replace("float* dbg) {", "float* dbg CC_REC_PARAM) {"))
    src = one(src, REC_DECL, "#if !CC_COOP_ON\n" + REC_DECL + "#endif\n")
    src = one(src, G2B, G2B_NEW)
    src = one(src, CALL, "adj_contact_one(s, c, pair, slot, zone, cw, dbg CC_REC_ARG)")
    src = one(src, BATCH, "#if CC_COOP_ON\n    CyRec crec;  // (forest_engine.ccd_coop: adj_contact_one's record, read by "
                          "cc_coop)\n    crec.kind = -1;\n#endif\n" + BATCH)
    src = one(src, SKIP, "#if CC_COOP_ON\n    cc_coop(s, lane, cb >= 0 && CC_COOP_PAIR(pair) && crec.kind == 1, pair, slot, "
                         "cw, crec);  // (forest_engine.ccd_coop)\n#endif\n" + SKIP)
    adj = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
    return one(src, adj, DEVICE + adj)
