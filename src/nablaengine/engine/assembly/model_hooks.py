"""Model-dependent CUDA kernel text edits (small NV, frictionloss, integrators, springs, and contact hooks)."""
from nablaengine.codegen.text import patch as _patch
from nablaengine.contact.ccd.dual import DUAL_DEVICE
from nablaengine.engine.assembly import contact_hooks as _ch
from nablaengine.engine.assembly.contact_hooks import (  # noqa: F401 (re-exported)
    ADJ_BOX_BOX_PRIM, ADJ_CAPBOX, ADJ_MESH, CB_COOP_DISPATCH, CB_DIR_VJP,
    ENGINE_PLANE_BOX, MESH_MVID, MESH_MVID_AUX,
    boxbox_fwd_hooks, capbox_hooks, capbox_source, ccd_pairs,
    convex_dual_source, convex_mj_header, convex_mj_hooks, plane_mesh_hooks, sbb_device,
)
from nablaengine.model.topology import (  # noqa: F401 (re-exported)
    _has_pair, box_pairs, box_prim, has_capsule_box, has_floss, has_mesh, has_sphere_box, has_spring,
    integrator, sbb_boxbox, soft_joint, soft_joint_constants,
)

ENGINE_SMALL_NV = (
    ("  const int r0 = lane, r1 = lane + 32;\n  const bool has1 = r1 < NV;",
     "  const int r0 = min(lane, NV - 1), r1 = lane + 32;  // lanes >= NV repeat row NV - 1 (model_hooks)\n"
     "  const bool has1 = r1 < NV;", 2),
    ("  const int r0 = lane, r1 = min(lane + 32, NV - 1);",
     "  const int r0 = min(lane, NV - 1), r1 = min(lane + 32, NV - 1);  // (model_hooks)", 1),
)

ENGINE_FLOSS = (
    ("      const int r = nl + __popc(bal & below);",
     "      const int r = NFLOSS + nl + __popc(bal & below);  // after the frictionloss rows (model_hooks)", 1),
    ("    const int r0 = nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row",
     "    const int r0 = NFLOSS + nlim + c + 3 * (ntri + __popc(b3 & below));  // the contact's first row (model_hooks)",
     1),
    ("""  const unsigned below = (1u << lane) - 1u;
  int nl = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch (as the forward)""",
     """  const unsigned below = (1u << lane) - 1u;
  // the frictionloss rows (model_hooks): row r = the number of frictionloss dofs before (dof order, the first rows),
  // J = e_i, pos 0, aref = -b v_i (substep_pre), constant D; on its quadratic zone (the tape's bit) the row force
  // -D (a_i + b v_i) gives P_v += D b lam (limit_row_vjp without the position terms); its linear pieces are constant
  int nf = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = i0 + lane;
    const bool on = i < NV && c_floss[i] > 0.f;
    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      const int r = nf + __popc(bal & below);
      if ((s.zone[r >> 5] >> (r & 31)) & 1u) {
        float ri[6];
        adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
        s.Pv[i] += ri[4] * ri[1] * s.lam[i];
      }
    }
    nf += __popc(bal);
  }
  int nl = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {
    const int i = min(i0 + lane, NV - 1);  // clamped so that the loads need no branch (as the forward)""", 1),
)

_L_IMPLICIT = """    s.L[TRI(i, i)] += h * ((off ? 0.f : c_kv[i]) + c_damp[i]);
"""
_Q_IMPLICIT = """    const float kv = ((s.kvoff[i >> 5] >> (i & 31)) & 1u) ? 0.f : c_kv[i];
    s.abar[i] -= h * (kv + c_damp[i]) * s.y[i];
"""
ENGINE_EULER = (
    (_L_IMPLICIT, "    (void)off;\n    s.L[TRI(i, i)] += h * c_damp[i];  // Euler, eulerdamp (model_hooks)\n", 1),
    (_Q_IMPLICIT, "    s.abar[i] -= h * c_damp[i] * s.y[i];  // Euler, eulerdamp: Q = M + h damping (model_hooks)\n", 1),
)
ENGINE_EXPLICIT = (
    (_L_IMPLICIT, "    (void)off;  // explicit Euler (model_hooks): qacc' = qacc after the solve\n", 1),
    ("  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n",
     "  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n"
     "  for (int i = lane; i < NV; i += 32) s.tmp[i] = s.qacc[i];  // explicit Euler (model_hooks)\n  __syncwarp();\n", 1),
    (_Q_IMPLICIT, "    // explicit Euler (model_hooks): Q = M, a* bar = a_adv bar\n", 1),
)

ENGINE_SPRING = (
    ("DKC float c_kq[NV], c_afrc[NV], c_ctrlr[NV * 2], c_damp[NV], c_gcomp[NB];\n",
     "DKC float c_kq[NV], c_afrc[NV], c_ctrlr[NV * 2], c_damp[NV], c_gcomp[NB];\n"
     "DKC float c_stiff[NV], c_sref[NV];  // joint stiffness, spring reference (model_hooks)\n", 1),
    ("      s.qsm[i] = act - c_damp[i] * s.qvel[i] - s.qsm[i];\n",
     "      s.qsm[i] = act - c_damp[i] * s.qvel[i] - c_stiff[i] * (s.qpos[c_dqadr[i]] - c_sref[i]) - s.qsm[i];"
     "  // spring (model_hooks)\n", 1),
    ("    s.Pv[i] += c_damp[i] * s.lam[i];\n    if (a < 0) continue;\n",
     "    s.Pv[i] += c_damp[i] * s.lam[i];\n    s.Pq[i] += c_stiff[i] * s.lam[i];  // joint spring (model_hooks)\n"
     "    if (a < 0) continue;\n", 1),
)

# DK_SOFT_JOINT=1 (soft objects: foam, paper): hardening cubic spring k d + k3 d^3 and proportional dry friction
# frictionloss + eta |k d + k3 d^3|, backward-Euler linearized at predicted position d_p = d + h v.
ENGINE_SOFT = (
    ("DKC float c_stiff[NV], c_sref[NV];  // joint stiffness, spring reference (model_hooks)\n",
     "DKC float c_stiff[NV], c_sref[NV];  // joint stiffness, spring reference (model_hooks)\n"
     "DKC float c_k3[NV], c_eta[NV];  // hardening spring, proportional frictionloss (model_hooks: DK_SOFT_JOINT)\n"
     "// (k3 = 0 dofs never read d: a free joint's dof has no scalar position, its d may be anything, 0 * inf = NaN)\n"
     "__device__ __forceinline__ float soft_spring(float d, int i) {\n"
     "  return c_k3[i] != 0.f ? c_stiff[i] * d + c_k3[i] * d * d * d : c_stiff[i] * d;\n}\n"
     "__device__ __forceinline__ float soft_dspring(float d, int i) {\n"
     "  return c_k3[i] != 0.f ? c_stiff[i] + 3.f * c_k3[i] * d * d : c_stiff[i];\n}\n"
     "// a soft dof's spring is backward Euler linearized at the predicted position d_p = d + h v: force -F(d_p), and\n"
     "// h^2 k_t(d_p) in Q = M + h D, stable at any step and through impacts (the other dofs never read d)\n"
     "__device__ __forceinline__ bool soft_dof(int i) { return c_k3[i] != 0.f || c_eta[i] != 0.f; }\n"
     "// d_p from q + h v, held inside a limited joint's range (the stop, not the cubic, takes a segment there; past it\n"
     "// the cubic would blow up); on: not held (d_p then depends on q and v)\n"
     "// (the range constants are declared after this point: a macro reads them where it is used)\n"
     "__device__ __forceinline__ float soft_dp_(float q, float v, int i, bool* on, bool lim, float lo, float hi) {\n"
     "  float qp = q + c_misc[0] * v;\n"
     "  bool in = true;\n"
     "  if (lim) {\n"
     "    in = qp > lo && qp < hi;\n"
     "    qp = fminf(fmaxf(qp, lo), hi);\n"
     "  }\n"
     "  if (on) *on = in;\n"
     "  return qp - c_sref[i];\n}\n"
     "#define soft_dp(q, v, i, ...) soft_dp_((q), (v), (i), soft_on_ptr(__VA_ARGS__), c_jlim[(i)] != 0.f, "
     "c_jrange[2 * (i)], c_jrange[2 * (i) + 1])\n"
     "__device__ __forceinline__ bool* soft_on_ptr() { return nullptr; }\n"
     "__device__ __forceinline__ bool* soft_on_ptr(bool* p) { return p; }\n"
     "__device__ __forceinline__ float on_kt(float dp, int i, bool on) { return on ? soft_dspring(dp, i) : 0.f; }\n", 1),
    ("c_stiff[i] * (s.qpos[c_dqadr[i]] - c_sref[i]) - s.qsm[i];",
     "(soft_dof(i) ? soft_spring(soft_dp(s.qpos[c_dqadr[i]], s.qvel[i], i), i)\n"
     "                                : c_stiff[i] * (s.qpos[c_dqadr[i]] - c_sref[i])) - s.qsm[i];", 1),
    ("    s.tmp[i] = s.Ma[i];\n",
     "    if (soft_dof(i))  // (model_hooks: DK_SOFT_JOINT)\n"
     "      s.L[TRI(i, i)] += h * h * soft_dspring(soft_dp(s.qpos[DQADR(i)], s.qvel[i], i), i);\n"
     "    s.tmp[i] = s.Ma[i];\n", 1),
    ("    s.abar[i] -= h * (kv + c_damp[i]) * s.y[i];\n",
     "    s.abar[i] -= h * (kv + c_damp[i]) * s.y[i];\n"
     "    if (soft_dof(i)) {  // Q's h^2 k_t(d_p): its share of abar, its q and v derivatives (model_hooks: DK_SOFT_JOINT)\n"
     "      bool on;\n"
     "      const float dp = soft_dp(s.q[DQADR(i)], s.v[i], i, &on);\n"
     "      s.abar[i] -= h * h * soft_dspring(dp, i) * s.y[i];\n"
     "      const float g = on ? s.y[i] * h * h * 6.f * c_k3[i] * dp * (s.a[i] - s.at[i]) : 0.f;\n"
     "      s.qbar[DQADR(i)] -= g;\n"
     "      s.vbar[i] -= h * g;\n"
     "    }\n", 1),
    ("    s.Pq[i] += c_stiff[i] * s.lam[i];  // joint spring (model_hooks)\n",
     "    if (soft_dof(i)) {  // joint spring at d_p = d + h v (model_hooks: DK_SOFT_JOINT)\n"
     "      bool on;\n"
     "      const float kt = on_kt(soft_dp(s.q[DQADR(i)], s.v[i], i, &on), i, on);\n"
     "      s.Pq[i] += kt * s.lam[i];\n"
     "      s.Pv[i] += c_misc[0] * kt * s.lam[i];\n"
     "    } else {\n"
     "      s.Pq[i] += c_stiff[i] * s.lam[i];  // joint spring (model_hooks)\n"
     "    }\n",
     1),
    ("__device__ __forceinline__ float row_floss(const S& s, int r) {  // frictionloss bound of row r (0 for the others)\n",
     "__device__ __forceinline__ float row_floss(const S& s, int r) {  // frictionloss bound of row r (0 for the others)\n"
     "  if (NFLOSS > 0 && r < NFLOSS) {  // (model_hooks: DK_SOFT_JOINT, the bound grows with the spring force)\n"
     "    const int i = s.efc_a[r];\n"
     "    if (c_eta[i] > 0.f) return c_floss[i] + c_eta[i] * fabsf(soft_spring(s.qpos[DQADR(i)] - c_sref[i], i));\n"
     "  }\n", 1),
    ("""      if ((s.zone[r >> 5] >> (r & 31)) & 1u) {
        float ri[6];
        adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
        s.Pv[i] += ri[4] * ri[1] * s.lam[i];
      }
""", """      float ri[6];
      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
      if ((s.zone[r >> 5] >> (r & 31)) & 1u) {
        s.Pv[i] += ri[4] * ri[1] * s.lam[i];
      } else if (c_eta[i] > 0.f) {  // a linear piece, f = -F sign(x): the bound's position derivative (DK_SOFT_JOINT)
        const float d = s.q[DQADR(i)] - c_sref[i];
        const float x = s.a[i] + ri[1] * s.v[i];
        s.Pq[i] += copysignf(1.f, x) * c_eta[i] * copysignf(1.f, soft_spring(d, i)) * soft_dspring(d, i) * s.lam[i];
      }
""", 1),
)


def spring_constants(m):
    """(c_stiff, c_sref) per dof for ENGINE_SPRING."""
    import numpy as np
    k, ref = np.zeros(m.nv), np.zeros(m.nv)
    for j in range(m.njnt):
        if m.jnt_stiffness[j] > 0:
            k[m.jnt_dofadr[j]], ref[m.jnt_dofadr[j]] = m.jnt_stiffness[j], m.qpos_spring[m.jnt_qposadr[j]]
    return k, ref


def needed(m):
    """Always applied for the engine."""
    return True


def apply(src, m, part="engine", damped=False):
    """Apply all model-dependent edits to `src` for `part` in {"engine", "forward", "kinematics"}."""
    hooks = ()
    if part == "kinematics":
        from nablaengine.engine.capacity import nb64, nb128
        src = nb128.apply(nb64.apply(src, m, "kinematics"), m, "kinematics")
    if m.nv < 32 and part in ("engine", "forward"):
        hooks += ENGINE_SMALL_NV if part == "engine" else ENGINE_SMALL_NV[:1]
    if part == "engine":
        from nablaengine.engine.assembly import source
        from nablaengine.engine.forward import step
        hooks += source.anc_hooks(m)
        hooks += source.gcoff_hooks(m)
        hooks += step.limit_hooks(m)
    if has_floss(m) and part == "engine":
        from nablaengine.engine.forward import step
        hooks += ENGINE_FLOSS + (
            ('static_assert(NFLOSS == 0, "the forest adjoint: no frictionloss rows yet");',
             '// (model_hooks: the frictionloss rows in the adjoint)', 1),
            ('static_assert(NFLOSS == 0, "(the forest engine: the contact adjoint is not used, '
             'DK_ADJ_CONTACTS 0)");', '// (model_hooks: the contact rows after the frictionloss rows)', 1),
        )
        hooks += step.floss_hooks(m)
    if part == "engine" and integrator(m) != "implicitfast":
        hooks += ENGINE_EULER if integrator(m) == "euler" or damped else ENGINE_EXPLICIT
    if part == "engine" and has_spring(m):
        hooks += ENGINE_SPRING
        if soft_joint(m):
            hooks += ENGINE_SOFT if has_floss(m) else tuple(
                h for h in ENGINE_SOFT if "row_floss" not in h[0] and "s.zone[r >> 5]" not in h[0]
            )
    if box_pairs(m)[0] and part == "engine":
        hooks += ENGINE_PLANE_BOX
    mesh = has_mesh(m)
    if (box_prim(m) or mesh) and part == "engine":
        extra = DUAL_DEVICE + (convex_dual_source() + ADJ_MESH if mesh else "")
        hooks += (("__device__ __noinline__ int adj_contact_geom(", extra + "__device__ __noinline__ int adj_contact_geom(", 1),)
    if mesh and part in ("engine", "forward"):
        hooks += plane_mesh_hooks(part)
    capbox = has_sphere_box(m) or has_capsule_box(m)
    from nablaengine.engine.assembly import hooks as engine_hooks
    if capbox and part in ("engine", "forward"):
        hooks += capbox_hooks(m)
    if capbox and part == "engine":
        hooks += (
            ("  if (t1 != 2 || t2 != 2) return -1;\n", ADJ_CAPBOX + "  if (t1 != 2 || t2 != 2) return -1;\n", 1),
            ("__device__ __noinline__ int adj_contact_geom(", CB_DIR_VJP + "__device__ __noinline__ int adj_contact_geom(", 1),
        ) + engine_hooks.capbox_coop_hooks(CB_COOP_DISPATCH)
    if box_prim(m) and part in ("engine", "forward"):
        hooks += boxbox_fwd_hooks()
    if box_prim(m) and part == "engine":
        hooks += (("  float n[3], c1b[3] = {0.f, 0.f, 0.f}, c2b[3] = {0.f, 0.f, 0.f}, nb[3];\n",
                   ADJ_BOX_BOX_PRIM + "  float n[3], c1b[3] = {0.f, 0.f, 0.f}, c2b[3] = {0.f, 0.f, 0.f}, nb[3];\n", 1),)
    if mesh and part == "engine":
        hooks += (("  int g1 = PG1(pair), g2 = PG2(pair);\n  return adj_contact_geom(",
                   "  int g1 = PG1(pair), g2 = PG2(pair);\n#if HAS_MESH\n  if (c_gtype[g2] == 4 && c_gtype[g1] == 0)  // (model_hooks: "
                   "plane-mesh)\n"
                   "    return adj_mesh_geom(g1, c_gtype[g1], g2, c_gtype[g2], slot, gx[g1], gq[g1], gx[g2], gq[g2], dist, "
                   "pos, fr, nu, cot, gb, mvid);\n#endif\n  return adj_contact_geom(", 1),)
        hooks += tuple((a, b, 1) for a, b in (MESH_MVID_AUX if "adj_pair_geom_aux(pair, slot, s.taux[c]" in src
                                              else MESH_MVID))
    from nablaengine.contact.shapes import cylinder, ellipsoid
    from nablaengine.contact.passes import defer_cyl
    fwd = _ch.ccd_fwd()
    hooks += cylinder.hooks(m, part, fwd)
    hooks += defer_cyl.hooks(m, part, fwd)
    hooks += ellipsoid.hooks(m, part, fwd)
    if part in ("engine", "forward"):
        hooks += convex_mj_hooks(m, part)
    src = _patch.apply(src, hooks)
    if part == "engine" and (any(ccd_pairs(m)) or cylinder.ccd_pairs(m) or ellipsoid.ccd_pairs(m)):
        from nablaengine.contact.ccd import convex_ccd
        src = convex_ccd.apply_rec(src)
        if ccd_pairs(m)[1] and not sbb_boxbox(m):
            from nablaengine.contact.passes import ccd_coop
            src = ccd_coop.apply(src)
    if part == "engine":
        from nablaengine.contact.passes import contact_coop
        src = contact_coop.apply(src, box_prim(m), cylinder.ccd_pairs(m) or ccd_pairs(m)[0])
    if part == "forward":
        from nablaengine.contact.gradients import exact_replay
        src = exact_replay.apply(src, m)
    return src
