"""The forest engine's convex cylinder pairs (capsule-, cylinder-, box-cylinder: MuJoCo Warp's CCD, forest_engine.cylinder)
in the split forward's k_ccd (always since 21 Dec 2026; $DK_DEFER_CYL=0, on their world's lanes, was removed).

k_pre collides a world's candidate pairs on its warp's lanes, so a world's cylinder pairs (GJK, EPA, multicontact) run
on a few lanes while the others wait, after or before the other pair types' branches. Instead k_pre_a queues them past
their OBB test (cv_defer), into a queue of their own (step.defer_queues), so that k_ccd's warps each take pairs of one
collision routine from 32 worlds; k_ccd dispatches them to cyl_ccd_pair (the same function as collide_pair's branch: the
same contacts), and k_pre sorts the contacts canonically (step.sort_contacts) as for every deferred pair. The contacts
are the inline ones; only their order in the table changes (canonical instead of the collision's), which changes the
solve at float rounding."""
COND = "(((t1) == 2 && (t2) == 5) || ((t1) == 5 && ((t2) == 5 || (t2) == 3)))"  # cylinder.CCD_COND


def active(m):
    """Model m has convex cylinder pairs, and this build defers them."""
    from nablaengine.contact.shapes import cylinder
    return cylinder.ccd_pairs(m)


ENG_COLLIDE = "template <class S>\n__device__ DK_INL_COLLIDE void collide_pair(S& s, int pair) {"


def hooks(m, part, fn):
    """The (anchor, replacement, count) edits of the forest text (part "engine" or "forward") after cylinder.hooks: the
    branch queues its pair (cv_defer), cyl_ccd_pair for k_ccd (fn: the forward's CCD function, model_hooks._ccd_fwd)."""
    if part not in ("engine", "forward") or not active(m):
        return ()
    obb = f"    if (obb_separated(g1, p1, q1, g2, p2, q2)) return;\n    CSink o;\n    {fn}(t1, g1, p1, q1, sz1, t2,"
    wrap = (f"#define CY_DEFER_T(t1, t2) {COND}  // (forest_engine.defer_cyl)\n"
            "// (forest_engine.defer_cyl) the contacts of convex cylinder pair (g1, g2) into o: collide_pair's branch, for k_ccd\n"
            "__device__ __noinline__ void cyl_ccd_pair(int g1, int t1, const float* p1, const float* q1, int g2, int t2,\n"
            "                                          const float* p2, const float* q2, CSink& o) {\n"
            f"  {fn}(t1, g1, p1, q1, c_gsize + 3 * g1, t2, g2, p2, q2, c_gsize + 3 * g2, o);\n}}\n")
    return ((ENG_COLLIDE, wrap + ENG_COLLIDE, 1),
            (obb, obb.replace("q2)) return;\n", "q2) || cv_defer(s, pair)) return;  // (forest_engine.defer_cyl: "
                              "k_ccd)\n"), 1))


HOST = (
    ("#if HAS_MESH\n  if (t2 == 4) {",
     "  if (CY_DEFER_T(t1, t2)) cyl_ccd_pair(g1, t1, g.gx[g1], g.gq[g1], g2, t2, g.gx[g2], g.gq[g2], o);  "
     "// (forest_engine.defer_cyl)\n  else {\n#if HAS_MESH\n  if (t2 == 4) {"),
    ("#if HAS_BOX\n  if (t2 == 3) box_pair(g1, t1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o);\n#endif\n",
     "#if HAS_BOX\n  if (t2 == 3) box_pair(g1, t1, g.gx[g1], g.gq[g1], g2, g.gx[g2], g.gq[g2], o);\n#endif\n  }\n"),
)


def host(src, m):
    """The host kernels' text (forest_engine.host), where active(m) with k_ccd's cylinder branch (HOST)."""
    if not active(m):
        return src
    for a, b in HOST:
        if src.count(a) != 1:
            raise RuntimeError(f"defer_cyl.host: anchor found {src.count(a)} times: {a[:60]!r}")
        src = src.replace(a, b)
    return src
