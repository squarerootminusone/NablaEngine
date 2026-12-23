"""The VJP of the contact output (init(contact_grad=True), the forest engine): a loss on the contact table's forces and
geometry words and on the per-foot wrenches gets its gradients with respect to the control step's qpos, qvel and ctrl
(and the per-world parameters / object-slot words where the build has them). Applied to the generated text only for a
contact_grad build (jax_ffi.library_sources, after forest_engine.contact_forces); every other build is unchanged."""
import re

import mujoco
from nablaengine import _patch
from nablaengine import _cuh
_cu = _cuh.here(__file__)


def check(m, spec, terrain=None, surrogate=False, bam=None):
    """ValueError where a contact_grad build does not fit forest model m (spec: its contact_forces Spec)."""
    if spec is None:
        raise ValueError("contact_grad: needs the contact output (internal: no contact_forces Spec)")
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        raise ValueError("contact_grad: the elliptic friction cone is not supported (pyramidal only)")
    if any(int(d) == 4 for d in m.pair_dim[:m.npair]):
        raise ValueError("contact_grad: condim-4 (torsional) contacts are not supported (condim 1 and 3)")
    if surrogate:
        raise ValueError("contact_grad: not with contact_surrogate")
    if bam is not None:
        raise ValueError("contact_grad: not with the BAM servo model")
    if int(m.opt.noslip_iterations) > 0:
        raise ValueError("contact_grad: not with the noslip pass (opt.noslip_iterations > 0): the contact output's VJP "
                         "does not include the noslip rows' forces")


DEVICE = _cu.section("contact_vjp.cuh", "dev")

PRE = _cu.section("contact_vjp.cuh", "pre")

_GEOM_HEAD = "  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)\n"


def _pair_slot(src):
    i = src.index("void adj_contacts(Adj& s, int lane, float* dbg_in) {")
    a = "    const unsigned e = on ? s.con[c] : 0u;\n"
    j = src.index(a, i) + len(a)
    k = src.index("    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);\n", j)
    out = src[j:k].rstrip("\n")
    if "const int pair = " not in out or "dim = " not in out:
        raise RuntimeError("contact_vjp: adj_contacts' pair / slot lines")
    return out


def _row_line(src):
    from nablaengine.forest_engine import adjoint
    return adjoint.contact_row_line(src)


def _geom_poses(src):
    i = src.index("void adj_contacts(Adj& s, int lane, float* dbg_in) {")
    j = src.index(_GEOM_HEAD, i)
    k = src.index("\n  }\n", j) + len("\n  }\n")
    return src[j:k].rstrip("\n")


def _ncon_nlim(src):
    i = src.index("void adj_contacts(Adj& s, int lane, float* dbg_in) {")
    j = src.index("  const int ncon = uniform_int(", i)
    k = src.index("\n", j)
    return src[j:k]


def engine(src, spec, m):
    """The engine text (adjoint.cuda_source's unit after forest_engine.contact_forces.engine) with the contact output's
    VJP."""
    assert spec is not None
    if "#define HAS_CONDIM4 1" in src:
        raise ValueError("contact_grad: condim-4 (torsional) contacts are not supported (condim 1 and 3)")
    gl = "          float gx[NGEOMC][3], gq[NGEOMC][4];  // world poses of the collision geoms (the forward's geom_poses)\n"
    src = _patch.sub(src, gl, "          float cg_unused;  // (contact_vjp: gx, gq out of the union)\n", 1, what="Adj's geom poses")
    flags = "  int flags;  // union of the records' flags (tape.py), ADJ_ROWS_SKIPPED, ADJ_REPLAY_MISMATCH\n"
    src = _patch.sub(src, flags, flags
               + "  const float *cgt, *cgw;  // (contact_vjp) the substep's table / wrench cotangents (null: none)\n"
               "  float cga[NV];  // (contact_vjp) the contacts' a* bar term (cg_pre)\n"
               "  float gx[NGEOMC][3], gq[NGEOMC][4];  // world poses of the collision geoms (the forward's geom_poses)\n", 1, what="struct Adj")
    src = _patch.sub(src, "                                                float* dbar, float* frbar\n", "                                                float* dbar, float* frbar, const float* fbe\n", 1, what="contact_psi_vjp's signature")
    src = _patch.sub(src, "    float x = ua + g + b * uv, Dx = D * x, Dl = D * ul;\n", "    float x = ua + g + b * uv, Dx = D * x, Dl = D * (ul + fbe[e]);  // (contact_vjp: + fbe)\n", 1, what="contact_psi_vjp's rows")
    src = _patch.sub(src, "    db += ul * (dD * x + D * gd);\n  }\n", "    db += (ul + fbe[e]) * (dD * x + D * gd);  // (contact_vjp: + fbe)\n  }\n", 1, what="contact_psi_vjp's d bar")
    head = "__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone,"
    if src.count(head) != 1:
        raise RuntimeError("contact_vjp: adj_contact_one's head")
    src = src.replace(head, DEVICE + "template <bool CGPRE>\n" + head)
    sig = "                                                 float* dbg"
    i = src.index(head)
    j = src.index(sig, i)
    if j - i > 400:
        raise RuntimeError("contact_vjp: adj_contact_one's dbg parameter")
    src = src[:j] + sig + ", float* cgx" + src[j + len(sig):]
    k = src.index(") {", j)
    extra = re.findall(r"float\* (\w+)", src[j + len(sig) + len(", float* cgx"):k])
    has_pp = "pp" in extra
    has_mg = "mg" in extra
    calls = src.count("adj_contact_one(s, c, pair, slot, zone, cw, dbg")
    if calls != 1:
        raise RuntimeError(f"contact_vjp: adj_contact_one's calls ({calls})")
    src = src.replace("adj_contact_one(s, c, pair, slot, zone, cw, dbg",
                      "adj_contact_one<false>(s, c, pair, slot, zone, cw, dbg, cgx")
    wv = "  float Wv[3], Wa[3], Wl[3], cot[13], fg[12];  // cot = (d bar, p bar, frame bar): adj_contact_geom's cotangent\n"
    src = _patch.sub(src, wv, "  float cg_fbe[4] = {0.f, 0.f, 0.f, 0.f}, cg_Ft[3] = {0.f, 0.f, 0.f}, cg_pb[3] = {0.f, 0.f, 0.f};\n"
               "  float cg_dmu = 0.f;  // (contact_vjp) the explicit friction derivative\n"
               "  const bool cgo = s.cgt || s.cgw;  // (contact_vjp) the substep has cotangents\n"
               "  if (cgo) cg_row(s, c, pair, dim, mu, fr, p, cg_fbe, cg_Ft, cg_pb);\n"
               "  if (CGPRE) {  // (contact_vjp) the pre-pass: w = -D sum_e fbe_e u_e and the contact point\n"
               "    cg_wa(fr, mu, dim, zone, D, cg_fbe, cs);\n"
               "    for (int t = 0; t < 3; t++) cs[3 + t] = p[t];\n"
               "    (void)br; (void)nu; (void)dimp; (void)dD;\n"
               "    return d;\n"
               "  }\n" + wv, 1, what="adj_contact_one's cotangents")
    n = src.count("Wv, Wa, Wl, cot, cot + 4")
    if n not in (1, 2):
        raise RuntimeError(f"contact_vjp: contact_psi_vjp calls ({n})")
    src = src.replace("Wv, Wa, Wl, cot, cot + 4", "Wv, Wa, Wl, cot, cot + 4, cg_fbe")
    pb = "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
    src = _patch.sub(src, pb, pb + "  if (cgo)  // (contact_vjp) the words' geometry, F's frame, the moments' arm\n"
               "    cg_dmu = cg_geom(s, c, pair, dim, mu, zone, fr, p, Vv, Va, d, D, k, b, imp, cg_Ft, cg_pb, cot, cgx);\n"
               + ("  if (PFOOT(pair) && zone" + (" && !em_mu" if "const bool em_mu" in src else "")
                  + ") pp[6] -= cg_dmu;  // (contact_vjp: the frame forces' mu, world_params)\n" if has_pp else "")
               + ("  if (om_e >= 0 && zone) mg[6] -= cg_dmu;  // (contact_vjp: the frame forces' mu, OBJ_MAT)\n"
                  if has_mg else "")
               + "  (void)cg_dmu;\n", 1, what="adj_contact_one's geometry cotangent")
    src = _patch.sub(src, "  if (zone) {  // the primitive's VJP", "  if (zone || cgo) {  // the primitive's VJP", 1, what="adj_contact_one's primitive VJP")
    if has_pp or has_mg:
        for x in ("pp", "mg"):
            a = f"imp, contact_invw(pair, mu), sref, simp, {x});\n"
            if src.count(a) != (1 if x in extra else 0):
                raise RuntimeError(f"contact_vjp: contact_param_vjp's call with {x}")
            src = src.replace(a, a.replace(f"{x});", f"{x}, cg_fbe);"))
        for a_, b_, what in (
                ("const float* solimp,\n                                               float* pp) {",
                 "const float* solimp,\n                                               float* pp, const float* fbe) {",
                 "signature"),
                ("    for (int q = 0; q < 6; q++) pp[q] += ul * (dDdi",
                 "    for (int q = 0; q < 6; q++) pp[q] += (ul + fbe[e]) * (dDdi", "rows"),
                ("    pp[6] += dDdmu * xe * ul + D * se * ((af[t] + b * vf[t]) * ul + xe * lf[t]);\n",
                 "    pp[6] += dDdmu * xe * (ul + fbe[e]) + D * se * ((af[t] + b * vf[t]) * (ul + fbe[e]) + xe * lf[t]);\n",
                 "mu")):
            if src.count(a_) < 1:
                raise RuntimeError(f"contact_vjp: contact_param_vjp's {what}")
            src = src.replace(a_, b_)
    src = _patch.sub(src, "    if (use && (zone || dbg)) {", "    if (use && (zone || dbg || s.cgt || s.cgw)) {", 1, what="adj_contacts' gate")
    gate = re.findall(r"\n      if \(zone(?:\)| &&)[^\n]*cb = c_gbody\[PG1\(pair\)\] \| c_gbody\[PG2\(pair\)\] << 8;", src)
    if len(gate) != 1:
        raise RuntimeError(f"contact_vjp: adj_contacts' reduction gate found {len(gate)} times")
    src = src.replace(gate[0], gate[0].replace("if (zone", "if ((zone || s.cgt || s.cgw)", 1)
                      .replace("if ((zone || s.cgt || s.cgw))", "if (zone || s.cgt || s.cgw)", 1) + "  // (contact_vjp)")
    cw = "    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles\n"
    src = _patch.sub(src, cw, cw + "    float cgx[CF_NFOOT ? 3 * CF_NFOOT : 1];  // (contact_vjp) the feet's origin cotangents\n"
               "    for (int k = 0; k < (CF_NFOOT ? 3 * CF_NFOOT : 1); k++) cgx[k] = 0.f;\n", 1, what="adj_contacts' words")
    red = "    __syncwarp();\n    APROF(APROF_CONTACT_REDUCE);\n"
    src = _patch.sub(src, red, "    __syncwarp();\n"
               "#if CF_NFOOT\n"
               "    if (s.cgw) {  // (contact_vjp) the feet's origin cotangents, summed over the batch (a fixed order)\n"
               "      for (int q = 0; q < 3 * CF_NFOOT; q++) {\n"
               "        const float v = warp_sum(cgx[q]);\n"
               "        if (lane == 0) s.fb[cg_foot(q / 3)][q % 3] += v;\n"
               "      }\n"
               "    }\n"
               "#endif\n" + red, 1, what="adj_contacts' batch end")
    pre = (PRE.replace("@GEOM_POSES@", _geom_poses(src)).replace("@NCON_NLIM@", _ncon_nlim(src))
           .replace("@PAIR_SLOT@", _pair_slot(src)).replace("@ROW0@", _row_line(src))
           .replace("@PP_DECL@", "".join(f"      float {x}_[8] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};\n"
                                         for x in extra).rstrip("\n"))
           .replace("@PP_ARG@", "".join(f", {x}_" for x in extra)))
    lim = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {"
    src = _patch.sub(src, lim, lim, 1, what="adj_contacts' head")
    ps = "  adj_poses(s, lane);  // A3: poses and channel 1\n  APROF(APROF_POSES);\n"
    src = _patch.sub(src, ps, ps + "  cg_pre(s, lane);  // (contact_vjp) the contacts' a* bar term\n", 1, what="adj_substep's poses")
    lam = "  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];\n"
    src = _patch.sub(src, lam, "  for (int i = lane; i < NV; i += 32)  // (contact_vjp) + the contacts' a* bar term\n"
               "    s.lam[i] = s.cgt || s.cgw ? s.abar[i] + s.cga[i] : s.abar[i];\n", 1, what="adj_solves' lambda")
    end = ("\n#endif\n\n// (forest_engine.surrogate: adj_sur_hessian, generated for the build)\n"
           "// @slot surrogate_hessian\n#ifdef DK_ADJ_DEBUG\n__device__ void dbg_put(")
    stub = ("#else\n__device__ void cg_pre(Adj& s, int lane) {  // (contact_vjp; DK_ADJ_STAGE 1: no contacts)\n"
            "  for (int i = lane; i < NV; i += 32) s.cga[i] = 0.f;\n  __syncwarp();\n}\n")
    src = _patch.sub(src, end, "\n" + pre + stub + end[1:], 1, what="cg_pre's place")
    kp = "                          const float* ctrl ADJ_SOFT_PARAM) {"
    src = _patch.sub(src, kp, "                          const float* ctrl ADJ_SOFT_PARAM, const float* gcon) {", 1, what="k_adjoint's signature")
    kr = "    const size_t r = (size_t)w * nsub + k;\n"
    src = _patch.sub(src, kr, kr + "    cg_set(s, gcon, w, k, nsub, lane);  // (contact_vjp)\n", 1, what="k_adjoint's substeps")
    return src


def width_expr(spec):
    """The C++ expression of the contact output's words per world (substeps: the handler's attribute)."""
    nf = len(spec.feet)
    t = "(int64_t)substeps * " if spec.mode == "substeps" else ""
    return f"({t}MAXCON * {spec.con_words}" + (f" + (int64_t)substeps * {6 * nf} + {nf}" if nf else "") + ")"


FFI = _cu.section("contact_vjp.cuh", "ffi")


def units(units_, spec, nvariants, ffi_unit="dk_ffi.cu"):
    """A contact_grad build's edits of the library's units (in place): every variant unit's <unit>_adjoint takes gcon
    after clamp_soft and passes it to k_adjoint; the FFI unit's declarations, bwd_impl (gcon: null for the existing
    handlers) and the handlers FFI (absent: the PyTorch library)."""
    sig = "int* info, const float* ctrl, float clamp_soft) {"
    for u in list(units_):
        t = units_[u]
        if sig in t:
            assert t.count(sig) == 1 and t.count("ADJ_SOFT_ARG(clamp_soft));") == 1
            units_[u] = (t.replace(sig, "int* info, const float* ctrl, float clamp_soft, const float* gcon) {")
                         .replace("ADJ_SOFT_ARG(clamp_soft));", "ADJ_SOFT_ARG(clamp_soft), gcon);"))
    if ffi_unit in units_:
        t = units_[ffi_unit]
        n = t.count("int*, const float*, float);")
        assert n == 1 + nvariants, n
        t = t.replace("int*, const float*, float);", "int*, const float*, float, const float*);")
        a = "ffi::ScratchAllocator* scratch = nullptr) {"
        b = "               clamp_soft);\n  if (rc) return cuda_error((cudaError_t)rc, \"k_adjoint launch\");"
        c = "  AdjointFn adj = kAdjoint[clamp_kv][normal];\n"
        assert t.count(a) == 1 and t.count(b) == 1 and t.count(c) == 1
        t = t.replace(a, "ffi::ScratchAllocator* scratch = nullptr,\n"
                         "                           const ffi::Buffer<ffi::F32>* gcon = nullptr) {  // (contact_vjp)")
        t = t.replace(b, b.replace("clamp_soft);", "clamp_soft, gcon ? gcon->typed_data() : nullptr);"))
        t = t.replace(c, f"  if (gcon && !dims_are(*gcon, {{B, {width_expr(spec)}}}))\n"
                         "    return bad(\"the contact output's cotangent must be (B, contact output width) float32\");\n"
                      + c)
        units_[ffi_unit] = t + FFI
