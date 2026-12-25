"""Shared model hooks (damping, box-box CCD, NB>32 kinematics/debug, terrain box geoms, capbox coop)."""
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

ENGINE_DAMPING = (
    ("    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];\n",
     "    c_inert[NB * 3], c_grav[3], c_armature[NV], c_kp[NV], c_kv[NV], c_frclim[NV], c_misc[2];\n"
     "DKC float c_damp[NV];  // joint damping (model_hooks)\n", 1),
    ("      s.qsm[i] = act - s.qsm[i];",
     "      s.qsm[i] = act - c_damp[i] * s.qvel[i] - s.qsm[i];  // the passive damping force (model_hooks)", 1),
    ("{ s.L[TRI(i, i)] += h * KVI(i); s.tmp[i] = s.Ma[i]; }",
     "{ s.L[TRI(i, i)] += h * (KVI(i) + c_damp[i]); s.tmp[i] = s.Ma[i]; }", 1),
    ("{ s.abar[i] -= h * KVI(i) * s.y[i]; s.ny[i] = -s.y[i]; }",
     "{ s.abar[i] -= h * (KVI(i) + c_damp[i]) * s.y[i]; s.ny[i] = -s.y[i]; }", 1),
    ("{ float x = s.did[i] - h * KVI(i) * s.a[i]; acc += x * x; }",
     "{ float x = s.did[i] - h * (KVI(i) + c_damp[i]) * s.a[i]; acc += x * x; }", 1),
    ("    s.ubar[i - 6] += kl;\n  }\n  __syncwarp();\n",
     "    s.ubar[i - 6] += kl;\n  }\n  __syncwarp();\n"
     "  for (int i = lane; i < NV; i += 32) s.Pv[i] += c_damp[i] * s.lam[i];  // joint damping (model_hooks)\n"
     "  __syncwarp();\n", 1),
    ("    float r = s.did[i] + c_armature[i] * s.a[i] - tau - s.jtf[i];",
     "    float r = s.did[i] + c_armature[i] * s.a[i] - tau + c_damp[i] * s.v[i] - s.jtf[i];", 1),
)


def box_box_hook(step_device=None):
    """(the text of step.py's box_box, its replacement): MuJoCo Warp's native CCD for box-box (nablaengine.ccd,
    ccd_box_box: up to 4 contacts by multicontact) through a CSink into the world's contacts."""
    from nablaengine.contact.ccd import ccd
    wrapper = """
// two boxes (centres p, rotations R row major, half sizes h) are separated: a separating-axis test on the 15 axes
// with a slack of 1e-6 (+1e-6 on |R|: parallel edges), conservative, so a pair it drops has no contact at zero margin
// (the CCD's result is then empty too: dropping it changes no output)
__device__ bool boxes_separated(const float* p1, const float* R1, const float* h1, const float* p2, const float* R2,
                                const float* h2) {
  const float tw[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
  float t[3], R[3][3], A[3][3];
  for (int i = 0; i < 3; i++) t[i] = R1[i] * tw[0] + R1[3 + i] * tw[1] + R1[6 + i] * tw[2];  // in frame 1
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      R[i][j] = R1[i] * R2[j] + R1[3 + i] * R2[3 + j] + R1[6 + i] * R2[6 + j];
      A[i][j] = fabsf(R[i][j]) + 1e-6f;
    }
  const float slack = 1e-6f;
  for (int i = 0; i < 3; i++)
    if (fabsf(t[i]) > h1[i] + h2[0] * A[i][0] + h2[1] * A[i][1] + h2[2] * A[i][2] + slack) return true;
  for (int j = 0; j < 3; j++)
    if (fabsf(t[0] * R[0][j] + t[1] * R[1][j] + t[2] * R[2][j]) > h1[0] * A[0][j] + h1[1] * A[1][j] + h1[2] * A[2][j] + h2[j] + slack)
      return true;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      const int i1 = (i + 1) % 3, i2 = (i + 2) % 3, j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      const float ra = h1[i1] * A[i2][j] + h1[i2] * A[i1][j], rb = h2[j1] * A[i][j2] + h2[j2] * A[i][j1];
      if (fabsf(t[i2] * R[i1][j] - t[i1] * R[i2][j]) > ra + rb + slack) return true;
    }
  return false;
}
template <class S>
__device__ void box_box(S& s, int pair, const float* p1, const float* R1, const float* s1, const float* p2,
                        const float* R2, const float* s2) {  // (model_hooks: MuJoCo Warp's native CCD, nablaengine.ccd)
  if (boxes_separated(p1, R1, s1, p2, R2, s2)) return;  // (no contact: the CCD is skipped)
  CSink o;
  ccd_box_box(p1, R1, s1, p2, R2, s2, o);
  for (int i = 0; i < o.n; i++) add_contact(s, pair, o.slot[i], o.dist[i], o.pos[i], o.fr[i]);
  if (o.unsupported) atomicOr(&s.unsupported, o.unsupported);
}
"""
    if step_device is None:
        return "", ccd.DEVICE + wrapper
    head = ("template <class S>\n__device__ void box_box(S& s, int pair, const float* p1, const float* R1, "
            "const float* s1, const float* p2,\n                        const float* R2, const float* s2) {\n")
    i = step_device.index(head)
    k = step_device.index("#else\n  for (int i = 0; i < n; i++) {\n    if (!(depth[i] < 0.f)) continue;", i)
    return step_device[i:step_device.index("\n}\n", k) + 3], ccd.DEVICE + wrapper


ADJ_DEBUG_NB64 = (
    ("  if (b >= 1 && b < NB)\n    for (int k = 0; k < 3; k++) { s.dF[b][k] = s.bVl[b][k]; s.dN[b][k] = s.bWl[b][k]; }\n",
     "  for (int b = lane; b < NB; b += 32)  // (model_hooks: NB > 32)\n    if (b >= 1)\n"
     "      for (int k = 0; k < 3; k++) { s.dF[b][k] = s.bVl[b][k]; s.dN[b][k] = s.bWl[b][k]; }\n", 1),
    ("    if (d == L)\n      for (int i = 0; i < c_nchild[b]; i++) {\n",
     "    for (int b = lane; b < NB; b += 32) if (c_depth[b] == L)  // (model_hooks: NB > 32)\n"
     "      for (int i = 0; i < c_nchild[b]; i++) {\n", 1),
    ("  if (b >= 1 && b < NB) torques(b, s.Q[b], s.dF[b], s.dN[b], s.did);\n",
     "  for (int b = lane; b < NB; b += 32) if (b >= 1) torques(b, s.Q[b], s.dF[b], s.dN[b], s.did);  // (model_hooks)\n", 1),
)


def kin_nb64_hooks():
    from nablaengine.components.bodies import kinematics_common as kinematics
    src = kinematics.KIN_DEVICE

    def span(start, end, keep_end=False):
        a = src.index(start)
        e = src.index(end, a)
        assert src.count(start) == 1
        return src[a:e + (len(end) if keep_end else 0)]
    return ((span("template <class S>\n__device__ __forceinline__ void kin_state(", "\n}\n", True)[:-1], KIN_STATE_NB64, 1),
            (span("  const int b = lane;\n  float o[6]", "  float* oq = qn"), KIN_OUT_NB64, 1),
            (span("  const int b = lane, d = b < NB ? c_depth[b] : -1, p = b < NB ? c_parent[b] : 0;\n  const bool body",
                  "  const float* cq = gqn"), KIN_VJP_NB64, 1))


KIN_STATE_NB64 = _cu.section("common_hooks.cuh", "kin_state_nb64")

KIN_OUT_NB64 = _cu.section("common_hooks.cuh", "kin_out_nb64")

KIN_VJP_NB64 = _cu.section("common_hooks.cuh", "kin_vjp_nb64")


TERRAIN_BOX_GEOMS = (
    ("""      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, k | e << 8, dist, pos, fr); }
    }
  }
""", """      if (dist < 0.f) { make_frame(n, fr); add_contact(s, pair, k | e << 8, dist, pos, fr); }
    }
  } else if (c_gtype[g] == 3) {  // a box: native CCD (model_hooks.TERRAIN_BOX_GEOMS)
    float R2[9];
    quat2mat(s.gq[g], R2);
    if (boxes_separated(b, b + 3, b + 12, p, R2, sz)) return;
    CSink o;
    ccd_box_box(b, b + 3, b + 12, p, R2, sz, o);
    for (int i = 0; i < o.n; i++) add_contact(s, pair, o.slot[i] | e << 8, o.dist[i], o.pos[i], o.fr[i]);
    if (o.unsupported) atomicOr(&s.unsupported, o.unsupported);
  }
""", 1),
    ("  const int gt = c_gtype[g], npts = gt == 2 ? TERRAIN_CAP_PTS : 1;",
     "  const int gt = c_gtype[g], npts = gt == 2 ? TERRAIN_CAP_PTS : (gt == 3 ? 8 : 1);  // (a box: its corners)", 1),
    ("""  for (int i = 0; i < 3; i++) q[i] += w * sz[1] * al[i];
  float h, n[3];
  if (!hfield_surface(hh + 12, g_ter.hfd + hi[2], hi[0], hi[1], q[0], q[1], &h, n)) return false;
  *dist = (q[2] - h) * n[2] - sz[0];
  float posl[3];
  for (int i = 0; i < 3; i++) posl[i] = q[i] - (sz[0] + 0.5f * (*dist)) * n[i];""",
     """  for (int i = 0; i < 3; i++) q[i] += w * sz[1] * al[i];
  float rad = sz[0];
  if (gt == 3) {  // a box: corner k (model_hooks.TERRAIN_BOX_GEOMS), radius 0
    float cl[3] = {(k & 1) ? sz[0] : -sz[0], (k & 2) ? sz[1] : -sz[1], (k & 4) ? sz[2] : -sz[2]}, cw[3], ch[3];
    qrot(gq, cl, cw);
    mtv3(R, cw, ch);
    for (int i = 0; i < 3; i++) q[i] += ch[i];
    rad = 0.f;
  }
  float h, n[3];
  if (!hfield_surface(hh + 12, g_ter.hfd + hi[2], hi[0], hi[1], q[0], q[1], &h, n)) return false;
  *dist = (q[2] - h) * n[2] - rad;
  float posl[3];
  for (int i = 0; i < 3; i++) posl[i] = q[i] - (rad + 0.5f * (*dist)) * n[i];""", 1),
    ("""  float n[3], c[3] = {p2[0], p2[1], p2[2]}, axis[3] = {0.f, 0.f, 0.f}, w = 0.f, qp[3];
""", """  if (gt == 3 && box) {  // a box against a terrain box: the CCD contact `k` and its VJP (model_hooks.TERRAIN_BOX_GEOMS)
    const float* b = ter_box(e);
    float R2[9], g12[12];
    quat2mat(q2, R2);
    if (!ccd_box_box_vjp(b, b + 3, b + 12, p2, R2, sz, k, cot, g12, dist, pos, fr)) return -1;
    if (cot)
      for (int t = 0; t < 6; t++) gb[6 + t] = g12[6 + t];
    return (-0.5f < fr[1] && fr[1] < 0.5f) ? 0 : ADJ_BR_FRAME_Z;
  }
  float n[3], c[3] = {p2[0], p2[1], p2[2]}, axis[3] = {0.f, 0.f, 0.f}, w = 0.f, qp[3];
""", 1),
    ("""    if (!terrain_hfield_point(e - nbox, gt, sz, p2, q2, k, dist, pos, n)) return -1;
""", """    if (!terrain_hfield_point(e - nbox, gt, sz, p2, q2, k, dist, pos, n)) return -1;
    if (gt == 3) {  // the box corner k, a material point
      float cl[3] = {(k & 1) ? sz[0] : -sz[0], (k & 2) ? sz[1] : -sz[1], (k & 4) ? sz[2] : -sz[2]}, cw[3];
      qrot(q2, cl, cw);
      for (int t = 0; t < 3; t++) c[t] = p2[t] + cw[t];
    }
""", 1),
    ("""  for (int t = 0; t < 3; t++) gb[6 + t] = cb[t];
  if (gt == 2) {""", """  for (int t = 0; t < 3; t++) gb[6 + t] = cb[t];
  if (gt == 3) {  // the box corner c = x + R c_l: tbar = (c - x) x cbar
    float rc[3] = {c[0] - p2[0], c[1] - p2[1], c[2] - p2[2]};
    cross(rc, cb, gb + 9);
  }
  if (gt == 2) {""", 1),
)


def tree_coop_dispatch(robot, terrain):
    """capbox_coop_hooks' dispatch for the tree engine: the robot's own capsule-box pairs (robot: CBT_DIR_VJP in the
    text) and the terrain's capsule-box contacts (terrain: adjoint.CBTER_DIR_VJP in the text; pair >= NPAIR, a
    terrain box or object slot, directions 6..11 = the capsule's, 0..5 = 0)."""
    conds = []
    body = ""
    if terrain:
        conds.append("((pair) >= NPAIR && c_gtype[PG2(pair)] == 2 && CB_TER_BOX((slot) >> 8))")
        body += """  if (pair >= NPAIR) {  // a terrain capsule-box contact: the capsule's 6 directions (gb[6..11])
    if (j < 6) return 0.f;
    const int g2 = PG2(pair);
    float axis[3];
    zaxis_rn(gq[g2], axis);
    return cbter_dir_vjp(j - 6, slot & 255, ter_box(slot >> 8), gx[g2], axis, c_gsize + 3 * g2, rec, rec + 4);
  }
"""
    if robot:
        conds.append("((pair) < NPAIR && c_gtype[PG1(pair)] == 2 && c_gtype[PG2(pair)] == 3)")
        body += """  {  // the robot's own capsule-box pair
    const int g1 = PG1(pair), g2 = PG2(pair);
    float axis[3], R2[9];
    zaxis_rn(gq[g1], axis);
    quat2mat(gq[g2], R2);
    return cbt_dir_vjp(slot, j, gx[g1], axis, c_gsize + 3 * g1, gx[g2], R2, c_gsize + 3 * g2, rec, rec + 4);
  }
"""
    else:
        body += "  return 0.f;\n"
    head = ("#define CB_TER_BOX(e) ((e) < (g_ter.grid ? int(g_ter.grid[5]) : 0) || (e) >= OBJ_E0)  // (adj_terrain_geom's box)\n"
            if terrain else "")
    return (head + "#define CB_COOP_PAIR(pair, slot) (" + " || ".join(conds) + ")  // (model_hooks.tree_coop_dispatch)\n"
            "#define CB_COOP_WIDE(pair, slot) ((pair) < NPAIR)  // (both geoms' 12 directions; terrain: the capsule's 6)\n"
            "// (model_hooks.tree_coop_dispatch) direction j's gb[j] of contact (pair, slot), rec: cot[0..3], nbar\n"
            "__device__ __forceinline__ float cb_coop_dir(const float (*gx)[3], const float (*gq)[4], int pair, int slot,"
            " int j,\n                                             const float* rec) {\n" + body + "}\n\n")


CAPBOX_COOP_DEV = _cu.section("common_hooks.cuh", "capbox_coop")


TREE_COOP_DEV = _cu.section("common_hooks.cuh", "tree_coop")


def tree_coop_dev(wide):
    """TREE_COOP_DEV with CB_COOP_ANY_WIDE (wide: the model has robot capsule-box pairs, contacts with 12 directions)."""
    return f"#define CB_COOP_ANY_WIDE {int(bool(wide))}  // (model_hooks.tree_coop_dev)\n" + TREE_COOP_DEV


def capbox_coop_hooks(dispatch, dev=CAPBOX_COOP_DEV):
    """The (anchor, replacement, count) edits of DK_CAPBOX_COOP (see CAPBOX_COOP_DEV) for an adjoint text with a box
    contact VJP branch over CB_COOP_ON; dispatch: the engine's #define CB_COOP_PAIR(pair, slot) and cb_coop_dir (text
    placed before adj_contact_one); dev: the pass' cb_coop (CAPBOX_COOP_DEV; the tree engine: tree_coop_dev)."""
    head = "__device__ __noinline__ int adj_contact_geom("
    one = "__device__ __forceinline__ float adj_contact_one("
    adj = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
    return (
        (head, "#ifndef DK_CAPBOX_COOP\n#define DK_CAPBOX_COOP 1  // (g1_engine.model_hooks.capbox_coop_hooks)\n#endif\n"
               "#define CB_COOP_ON DK_CAPBOX_COOP\n" + head, 1),
        (one, "#if CB_COOP_ON\n" + dispatch + "#endif\n" + one, 1),
        (adj, dev + adj, 1),
        ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
         "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n",
         "#if CB_COOP_ON\n"
         "    if (CB_COOP_PAIR(pair, slot)) {  // the record for cb_coop (model_hooks.capbox_coop_hooks)\n"
         "      for (int t = 0; t < 4; t++) fg[t] = cot[t];\n"
         "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
         "    } else\n"
         "#endif\n"
         "    {\n"
         "    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
         "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n"
         "    }\n", 1),
        ("    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n",
         "#if CB_COOP_ON\n"
         "    cb_coop(s, lane, cb >= 0 && CB_COOP_PAIR(pair, slot), pair, slot, cw);  // (model_hooks.capbox_coop_hooks)\n"
         "#endif\n"
         "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n",
         1),
    )
