"""Shared dual-number capsule-box terrain VJP code generation for both engines."""


def capbox_dual_source():
    """step.py's capsule-box terrain geometry (terrain_capbox_segs with capbox_segs, capbox_point, terrain_sphere_box
    with sphere_box) as templates over the scalar type (name_t), generated from their text: with T = D1
    (nablaengine.dual) the contact adjoint replays a capsule-box terrain contact once per pose direction of the capsule
    (ADJ_CAPBOX_DUAL), the candidate parameter's slide included."""
    import re
    names = ("sphere_box", "capbox_segs", "capbox_point", "terrain_sphere_box", "terrain_capbox_segs")
    texts = []
    from nablaengine.engine.assembly.cuda_shared import PRIM_COLLIDE_DEVICE
    from nablaengine.engine.assembly import helpers
    from nablaengine.contact.terrain import terrain_device
    src = PRIM_COLLIDE_DEVICE + terrain_device.TERRAIN_DEVICE + helpers.capbox_segs_source()
    for nm in names:
        m = re.search(r"__device__ (?:__noinline__ )?(?:void|int) " + nm + r"\(", src)
        if m is None:
            raise RuntimeError(f"capbox_dual_source: no {nm}")
        a = m.start()
        b = src.index("\n}\n", a) + 3
        texts.append(src[a:b])
    body = "\n".join(texts)
    body = re.sub(r"\bfloat\b", "T", body)
    body = re.sub(r"\b(fabs|sqrt|fmin|fmax)f\(", r"t_\1(", body)
    body = re.sub(r"\b(mv3|mtv3|mm3|mmt3|dot3|safe_div)\(", r"t_\1(", body)
    for nm in names:
        body = re.sub(r"\b" + nm + r"\(", nm + "_t(", body)
    body = re.sub(r"__device__ (__noinline__ )?(void|int) ", r"template <class T>\n__device__ \1\2 ", body)
    return "// step.py's capsule-box terrain geometry over a scalar type (adjoint.capbox_dual_source)\n" + body + "\n"


ADJ_CAPBOX_DUAL = """  if (box && gt == 2 && cot) {  // capsule-box (adjoint.ADJ_CAPBOX_DUAL): the contact replayed over duals (D1) once per
    // pose direction of the capsule (cbter_dir_vjp; DK_CAPBOX_COOP: in adj_contacts' cooperative pass instead)
#if !CB_COOP_ON
    const float* b = ter_box(e);
    float nbar[3];
    make_frame_vjp(fr, cot + 4, nbar);
    for (int j = 0; j < 6; j++) gb[6 + j] = cbter_dir_vjp(j, k, b, p2, axis, sz, cot, nbar);
#endif
    return br;
  }
"""

ADJ_CAPBOX_DUAL_LOOP = ("""    for (int j = 0; j < 6; j++) gb[6 + j] = cbter_dir_vjp(j, k, b, p2, axis, sz, cot, nbar);
""", """    D1 B[15];  // (adjoint.ADJ_CAPBOX_DUAL_LOOP: cbter_dir_vjp's body, the duals of the box once)
    for (int t = 0; t < 15; t++) B[t] = D1(b[t]);
    for (int j = 0; j < 6; j++) {
      D1 P[3], A[3], segs[2], C[3], dd, pp[3], nn[3];
      float ea[3] = {0.f, 0.f, 0.f}, ta[3];
      ea[j % 3] = 1.f;
      cross(ea, axis, ta);
      for (int t = 0; t < 3; t++) {
        P[t] = D1(p2[t], j < 3 && t == j ? 1.f : 0.f);
        A[t] = D1(axis[t], j >= 3 ? ta[t] : 0.f);
      }
      terrain_capbox_segs_t<D1>(P, A, D1(sz[1]), B, segs);
      capbox_point_t<D1>(P, A, D1(sz[1]), B, segs[k], C);
      terrain_sphere_box_t<D1>(C, D1(sz[0]), B, &dd, pp, nn);
      float g = cot[0] * dd.d;
      for (int t = 0; t < 3; t++) g += cot[1 + t] * pp[t].d + nbar[t] * nn[t].d;
      gb[6 + j] = g;
    }
""")
ADJ_CAPBOX_DUAL_TREE = ADJ_CAPBOX_DUAL.replace(*ADJ_CAPBOX_DUAL_LOOP)
assert ADJ_CAPBOX_DUAL_TREE != ADJ_CAPBOX_DUAL

CBTER_DIR_VJP = """// (adjoint.CBTER_DIR_VJP) pose direction j of the capsule in a terrain capsule-box contact, gb[6 + j]
__device__ __noinline__ float cbter_dir_vjp(int j, int k, const float* b, const float* p2, const float* axis,
                                            const float* sz, const float* cot, const float* nbar) {
  D1 B[15];
  for (int t = 0; t < 15; t++) B[t] = D1(b[t]);
  D1 P[3], A[3], segs[2], C[3], dd, pp[3], nn[3];
  float ea[3] = {0.f, 0.f, 0.f}, ta[3];
  ea[j % 3] = 1.f;
  cross(ea, axis, ta);
  for (int t = 0; t < 3; t++) {
    P[t] = D1(p2[t], j < 3 && t == j ? 1.f : 0.f);
    A[t] = D1(axis[t], j >= 3 ? ta[t] : 0.f);
  }
  terrain_capbox_segs_t<D1>(P, A, D1(sz[1]), B, segs);
  capbox_point_t<D1>(P, A, D1(sz[1]), B, segs[k], C);
  terrain_sphere_box_t<D1>(C, D1(sz[0]), B, &dd, pp, nn);
  float g = cot[0] * dd.d;
  for (int t = 0; t < 3; t++) g += cot[1 + t] * pp[t].d + nbar[t] * nn[t].d;
  return g;
}

"""

CBTER_DIR_VJP_TREE = CBTER_DIR_VJP.replace("__device__ __noinline__ float cbter_dir_vjp(",
                                           "__device__ __forceinline__ float cbter_dir_vjp(")
assert CBTER_DIR_VJP_TREE != CBTER_DIR_VJP
