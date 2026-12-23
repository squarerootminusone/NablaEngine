"""Backward-only contact-gradient surrogates of the forest engine's adjoint (an opt-in build: init(contact_surrogate=True)).

The fixed code (Adj's fields, the device functions, the relaxed solve, k_adjoint's set-up) is in forest_engine.adjoint
under #if FEAT_SURROGATE, adj_sur_hessian is generated into the slot surrogate_hessian. Still edits of the text: the
contact wrapper (it shares its lines with world_params, noslip and replay_guard), the parameter partials and
k_adjoint's arguments (bam_hooks edits the same line)."""
from nablaengine import _cuh
_cu = _cuh.here(__file__)

PSI_CALL4 = (
    "  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4, Ov, Oa, Ol,\n"
    "                  dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl);\n")
PSI_CALL3 = "  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
SUR_CALL = r"""  if (s.sur_on) {  // the surrogates (surrogate.py): relaxed partials, then the impulse clip
    const float fm = contact_psi_vjp_sur(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot,
                                         cot + 4, s.sur_mu@ARGS4@);
    const float imp_c = c_misc[0] * fm;  // the contact's impulse over the substep, h |F|
    if (imp_c > s.sur_clip) {
      const float kap = s.sur_clip / imp_c;
      for (int t = 0; t < 3; t++) { Wv[t] *= kap; Wa[t] *= kap; Wl[t] *= kap; }
      cot[0] *= kap;
      for (int t = 4; t < 13; t++) cot[t] *= kap;
@CLIP4@    }
  } else {
@CALL@  }
"""
ARGS4 = ", Ov, Oa, Ol, dim == 4 ? PMUS(pair) : 0.f, AWv, AWa, AWl"
CLIP4 = "      for (int t = 0; t < 3; t++) { AWv[t] *= kap; AWa[t] *= kap; AWl[t] *= kap; }\n"


def _sur_call(call, cond4):
    body = "".join("  " + line + "\n" for line in call.rstrip("\n").split("\n"))
    return (SUR_CALL.replace("@ARGS4@", ARGS4 if cond4 else "").replace("@CLIP4@", CLIP4 if cond4 else "")
            .replace("@CALL@", body))


PRIMITIVE = ("  if (zone) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents on their bodies\n",
             "  if (zone || s.sur_mu > 0.f) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents on "
             "their bodies (surrogate: also contacts without a quadratic row)\n")
CONTACTS_USE = (
    "    if (use && (zone || dbg)) {  // a contact without a quadratic row adds nothing (MuJoCo Warp's _contact_any_active)\n"
    "      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg) < 0.f);\n"
    "      if (zone) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;\n"
    "    }\n",
    "    if (use && (zone || dbg || s.sur_mu > 0.f)) {  // a contact without a quadratic row adds nothing (MuJoCo Warp's\n"
    "      // _contact_any_active), except with the cone relaxation (surrogate.py: every row has a slope weight)\n"
    "      const float d_ = adj_contact_one(s, c, pair, slot, zone, cw, dbg);\n"
    "      bad = (zone || dbg) && !(d_ < 0.f);  // (the replay check: contacts with a quadratic row, as without it)\n"
    "      if (zone || s.sur_mu > 0.f) cb = c_gbody[PG1(pair)] | c_gbody[PG2(pair)] << 8;\n"
    "    }\n")

HESSIAN = _cu.load("surrogate.cuh")

KERNEL_SIG = ("                          const float* ctrl ADJ_SOFT_PARAM) {\n",
              "                          const float* ctrl ADJ_SOFT_PARAM, float cone_mu, float impulse_clip) {\n")


import re
from nablaengine import _patch


PARAM_EDITS3 = (
    ("__device__ __noinline__ void contact_param_vjp(", "__device__ __noinline__ void contact_param_vjp_sur("),
    ("                                               float* pp) {",
     "                                               float* pp, float smu) {"),
    ("    if (!((zone >> e) & 1u) || (e > 0 && dim != 3)) continue;\n", "    if (e > 0 && dim != 3) continue;\n"),
)
PARAM_EDITS4 = (
    ("__device__ __noinline__ void contact_param_vjp4(", "__device__ __noinline__ void contact_param_vjp4_sur("),
    ("                                               const float* Ol, float mus) {",
     "                                               const float* Ol, float mus, float smu) {"),
    ("    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;\n", "    if (e > 0 && dim < 3) continue;\n"),
    ("      if (!((zone >> e) & 1u)) continue;\n", ""),
    ("      pp[6] += dDdmu * xe * ul;\n      pp[7] += D * se * ((wa + b * wv) * ul + xe * wl);\n",
     "      pp[6] += zf * (dDdmu * xe * ul);\n      pp[7] += D * se * (wz * ((wa + b * wv) * ul) + zf * (xe * wl));\n"),
)
PARAM_XE = "const float xe = ua + k * imp * d + b * uv;\n"
PARAM_ROW = ("for (int q = 0; q < 6; q++) pp[q] += ul * (dDdi * di[q] * xe + D * (d * (dk[q] * imp + k * di[q]) + db[q] "
             "* uv));\n")


def _param_row(ind):
    return ((ind + PARAM_XE + ind + PARAM_ROW),
            (ind + PARAM_XE + ind + "const float zf = ((zone >> e) & 1u) ? 1.f : 0.f, wz = smu > 0.f ? sur_weight(xe, smu)"
             " : zf;\n" + ind + "for (int q = 0; q < 6; q++)\n" + ind + "  pp[q] += ul * (zf * (dDdi * di[q] * xe) + wz * "
             "(D * (d * (dk[q] * imp + k * di[q]) + db[q] * uv)));\n"))


PARAM_MU = ("    pp[6] += dDdmu * xe * ul + D * se * ((af[t] + b * vf[t]) * ul + xe * lf[t]);\n",
            "    pp[6] += zf * (dDdmu * xe * ul) + D * se * (wz * ((af[t] + b * vf[t]) * ul) + zf * (xe * lf[t]));\n")
PARAM_ANCHOR = "__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone,"
PARAM_CALL_HEAD = "  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"
PARAM_CALL_SUR = (
    "  if (PFOOT(pair) && (zone || s.sur_mu > 0.f)) {  // the foot pair's parameters (world_params; surrogate.py)\n"
    "   if (s.sur_on) {  // the surrogates' row weights, the impulse clip's factor\n"
    "    float pq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n"
    "#if HAS_CONDIM4\n"
    "    contact_param_vjp4_sur(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, pq,"
    " Ov, Oa, Ol, dim == 4 ? @MUS@ : 0.f, s.sur_mu);\n"
    "#else\n"
    "    contact_param_vjp_sur(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, pq,"
    " s.sur_mu);\n"
    "#endif\n"
    "    for (int q = 0; q < 8; q++) pp[q] += sur_kap * pq[q];\n"
    "   } else {\n")
PARAM_CALL_TAIL = ("  }\n  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
                   "   }\n  }\n  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n")


def _param_device(src):
    from nablaengine.engine_common import world_params as G
    out = ""
    for dev, edits, n in ((G.PARTIALS_DEVICE, PARAM_EDITS3, 1), (G.PARTIALS4_DEVICE, PARAM_EDITS4, 2)):
        if dev not in src:
            continue
        for a, b in edits:
            dev = _patch.sub(dev, a, b)
        for ind in ("    ", "      ")[:n]:
            dev = _patch.sub(dev, *_param_row(ind))
        dev = _patch.sub(dev, *PARAM_MU)
        assert "zone >> e" not in dev.replace("((zone >> e) & 1u) ? 1.f : 0.f", ""), "surrogate: a zone test left"
        out += dev
    assert out, "surrogate: world_params' contact_param_vjp not found"
    return out


def _params(src, m, params):
    tors = "foot_torsional" in params.fields
    mus = "(PFOOT(pair) ? s.musw : PMUS(pair))" if tors else "PMUS(pair)"
    src = _patch.sub(src, PARAM_ANCHOR, _param_device(src) + PARAM_ANCHOR)
    i = src.index(PARAM_CALL_HEAD)
    j = src.index(PARAM_CALL_TAIL[0], i)
    body = src[i + len(PARAM_CALL_HEAD):j]
    assert body.count("contact_param_vjp") == 2 and src.count(PARAM_CALL_HEAD) == 1
    src = src[:i] + PARAM_CALL_SUR.replace("@MUS@", mus) + body + PARAM_CALL_TAIL[1] + src[j + len(PARAM_CALL_TAIL[0]):]
    return src


def _kap(call, params):
    if not params:
        return call
    call = _patch.sub(call, "  if (s.sur_on) {", "  float sur_kap = 1.f;  // the impulse clip's factor (the parameter partials)\n"
                "  if (s.sur_on) {")
    return _patch.sub(call, "      const float kap = s.sur_clip / imp_c;\n", "      const float kap = s.sur_clip / imp_c;\n      sur_kap = kap;\n")


def apply(src, m, params=None):
    """The engine source (adjoint.cuda_source's full text, after forest_engine.world_params' edits of a build with
    per-world parameters params) with the surrogates; asserts every anchor once."""
    import mujoco
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        raise ValueError("contact_surrogate: the pyramidal friction cone only (the model has opt.cone = elliptic)")
    tors = bool(params) and "foot_torsional" in params.fields
    mus = "(PFOOT(pair) ? s.musw : PMUS(pair))" if tors else "PMUS(pair)"
    src = _patch.feature(src, "SURROGATE")  # (the Adj fields, DEVICE, the relaxed solve, k_adjoint's set-up: in
    # forest_engine.adjoint under #if FEAT_SURROGATE)
    call4 = PSI_CALL4.replace("PMUS(pair)", mus)
    if src.count(call4):
        src = _patch.sub(src, call4, _kap(_sur_call(call4, True).replace(ARGS4, ARGS4.replace("PMUS(pair)", mus)), params))
    src = _patch.sub(src, PSI_CALL3, _kap(_sur_call(PSI_CALL3, False), params))
    src = _patch.sub(src, *PRIMITIVE)
    cu = CONTACTS_USE if not params else tuple(x.replace("cw, dbg)", "cw, dbg, pp)") for x in CONTACTS_USE)
    if src.count(cu[0]) == 0 and "CC_REC_ARG" in src:
        cu = tuple(re.sub(r"(adj_contact_one\([^)]+)\)", r"\1 CC_REC_ARG)", x) for x in cu)
    src = _patch.sub(src, *cu)
    if params:
        src = _params(src, m, params)
    mt = re.search(r"  float d, p\[3\], fr\[9\], nu;\n((?:(?:  [^\n]*|#[^\n]*)\n)*?)  const int br = adj_pair_geom(_aux)?\(pair, slot, "
                   r"(s\.taux\[c\], )?s\.gx, s\.gq, &d, p, fr, &nu, nullptr, nullptr([^)]*)\);\n", src)
    assert mt, "surrogate: adj_contact_one's replay call"
    from nablaengine.forest_engine import adjoint
    aux_sfx, aux_arg = mt.group(2) or "", mt.group(3) or ""
    pre_decl = re.sub(r"#if CY_PRE_ON\n.*?#endif\n", "", mt.group(1), flags=re.S)
    pre_decl = pre_decl.replace("#if !CC_COOP_ON\n", "").replace("#endif\n", "")
    hess = (HESSIAN.replace("adj_pair_geom(pair, slot, s.sgx,", f"adj_pair_geom{aux_sfx}(pair, slot, {aux_arg}s.sgx,")
            .replace("@MVID@", mt.group(4)).replace("@ROW0@", adjoint.contact_row_line(src)))
    if params:
        from nablaengine.engine_common import world_params as G
        hess = _patch.sub(hess, G.FOOT[2][0], G.FOOT[2][1])
        if tors:
            hess = _patch.sub(hess, "const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), mus = PMUS(pair);", f"const float wv = dot3(fr, Ov), wa = dot3(fr, Oa), mus = {mus};")
            hess = _patch.sub(hess, "const float musj = dm == 4 ? PMUS(pj) : 0.f;", "const float musj = dm == 4 ? (PFOOT(pj) ? s.musw : PMUS(pj)) : 0.f;")
    hess = hess.replace(f"  float d, p[3], fr[9], nu;\n  adj_pair_geom{aux_sfx}(",
                        f"  float d, p[3], fr[9], nu;\n{pre_decl}  adj_pair_geom{aux_sfx}(")
    src = _patch.slot(src, "surrogate_hessian", hess)
    src = _patch.sub(src, *KERNEL_SIG)
    return src
