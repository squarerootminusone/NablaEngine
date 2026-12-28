"""Contact-geometry and convex CCD CUDA text patches assembled by `model_hooks.apply`."""
import re

from nablaengine.model import topology as _topology
from nablaengine.codegen.text import cuh as _cuh
from nablaengine.contact.ccd.dual import DUAL_DEVICE, RF_DEVICE
from nablaengine.model.topology import box_pairs, has_sphere_box, sbb_boxbox

_cu = _cuh.here(__file__)

ENGINE_PLANE_BOX = (
    ("    if (t2 != 2) return -1;\n",
     """    if (t2 == 3) {  // plane-box corner `slot` (model_hooks): the forward's collide_pair arithmetic, then its VJP
      float cl[3] = {(slot & 1) ? sz2[0] : -sz2[0], (slot & 2) ? sz2[1] : -sz2[1], (slot & 4) ? sz2[2] : -sz2[2]}, cw[3];
      qrot(q2, cl, cw);
      float cd = dot3(p2, n) - dot3(p1, n);
      *dist = cd + dot3(n, cw);
      for (int k = 0; k < 3; k++) pos[k] = cw[k] + p2[k] - 0.5f * n[k] * (*dist);
      make_frame(n, fr);
      if (!(-0.5f < n[1] && n[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
      if (cot) {  // c = x + cw: xbar = cbar, tbar = cw x cbar; cbar = pbar - n (n . pbar) / 2 + n dbar
        float pn = dot3(n, cot + 1);
        for (int k = 0; k < 3; k++) gb[6 + k] = cot[1 + k] + n[k] * (cot[0] - 0.5f * pn);
        cross(cw, gb + 6, gb + 9);
      }
      return br;
    }
    if (t2 != 2) return -1;\n""", 1),
)


def capbox_source():
    """step.py's sphere_box and capsule_box's candidate search (capbox_segs_source on the engine's text) as templates
    over the scalar type, generated from their text, with the candidate's sphere centre and a contact slot's replay:
    cb_sphere_box_t, cb_segs_t, cb_point_t, cb_slot_t. Over RF the forward computes the bits that the adjoint's D1
    replay (ADJ_CAPBOX) takes, its branches included (nablaengine.contact.ccd.dual)."""
    from nablaengine.engine.forward import step
    from nablaengine.contact.shapes.box_box import ROLL_DEVICE
    from nablaengine.contact.terrain.capbox_dual import capbox_segs_source
    src = step.STEP_DEVICE
    a = re.search(r"__device__ void sphere_box\(", src).start()
    body = src[a:src.index("\n}\n", a) + 3] + capbox_segs_source(src)
    body = re.sub(r"\bfloat\b", "T", body)
    body = re.sub(r"\b(fabs|sqrt|fmin|fmax)f\(", r"t_\1(", body)
    body = re.sub(r"\b(mv3|mtv3|mm3|mmt3|dot3|safe_div)\(", r"t_\1(", body)
    body = re.sub(r"\bsphere_box\(", "cb_sphere_box_t(", body)
    body = re.sub(r"\bcapbox_segs\(", "cb_segs_t(", body)
    body = re.sub(r"__device__ (__noinline__ )?(void|int) ", r"template <class T>\n__device__ \1\2 ", body)
    body = body.replace(
        "template <class T>\n__device__ __noinline__ int cb_segs_t(",
        "template <class T>\n__device__ __forceinline__ int cb_segs_t(",
        1,
    )
    if "add_contact" in body or "atomic" in body:
        raise RuntimeError("capbox_source: unexpected side effects in the generated text")
    for loop, prag in (
        ("  for (int i = -1; i < 2; i += 2) {  // a capsule end closest to a face\n", "  DK_ROLL\n"),
        ("  for (int i = 0; i < 8; i++)  // a box edge closest\n", "  DK_ROLL\n"),
        ("    for (int j = 0; j < 3; j++) {\n      if (i & (1 << j)) continue;\n", "#pragma unroll\n"),
    ):
        if body.count(loop) != 1:  # (DK_CONTACT_ROLL, boxbox.ROLL_DEVICE: outer loops rolled, inner j<3 unrolled)
            raise RuntimeError(f"capbox_source: {loop[:50]!r}")
        body = body.replace(loop, prag + loop)
    rf = "#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n" + RF_DEVICE + "#endif\n"
    return ("// sphere-box and capsule-box contacts over a scalar type (model_hooks.capbox_source: step.py's sphere_box"
            " and\n// capsule_box's candidate search, generated from their text)\n" + DUAL_DEVICE + rf + ROLL_DEVICE + body + r"""
// the centre of capsule_box's candidate sphere at segment parameter seg (cb_segs_t), capsule_box's arithmetic
template <class T>
__device__ void cb_point_t(const T* cp, const T* axisw, T hl, const T* bp, const T* R, T seg, T* ce) {
  T d[3] = {cp[0] - bp[0], cp[1] - bp[1], cp[2] - bp[2]}, pos[3], axis[3], lc[3], t[3];
  t_mtv3(R, d, pos);
  t_mtv3(R, axisw, axis);
  for (int k = 0; k < 3; k++) lc[k] = pos[k] + axis[k] * hl * seg;
  t_mv3(R, lc, t);
  for (int k = 0; k < 3; k++) ce[k] = bp[k] + t[k];
}

// contact `slot` of a sphere (t1 1: slot 0) or capsule (t1 2: candidate slot; a1 its axis) against a box (R2 row
// major, sz2 its half sizes): 1 and its distance, position, normal (from geom 1 towards the box) when it exists
template <class T>
__device__ int cb_slot_t(int t1, int slot, const T* p1, const T* a1, const float* sz1, const T* p2, const T* R2,
                         const float* sz2, T* dist, T* pos, T* nrm) {
#if FEAT_SURFACES
  if (const int sc = surf_of(sz2); sc >= 0) {
    const int ok = surf_slot<T, RF>(sc, t1 == 1 ? 1 : 2, slot, p1, a1, sz1, p2, R2, dist, pos, nrm);  // (never a box: a1 has 3 numbers)
    for (int k = 0; k < 3; k++) nrm[k] = -nrm[k];
    return ok;
  }
#endif
  T Z[3] = {T(sz2[0]), T(sz2[1]), T(sz2[2])};
  if (t1 == 1) {
    if (slot != 0) return 0;
    cb_sphere_box_t<T>(p1, T(sz1[0]), p2, R2, Z, dist, pos, nrm);
    return 1;
  }
  T sg[2], C[3];
  if (slot >= cb_segs_t<T>(p1, a1, T(sz1[1]), p2, R2, Z, sg)) return 0;
  cb_point_t<T>(p1, a1, T(sz1[1]), p2, R2, sg[slot], C);
  cb_sphere_box_t<T>(C, T(sz1[0]), p2, R2, Z, dist, pos, nrm);
  return 1;
}

// the forward's sphere-box (t1 1) and capsule-box (t1 2) contacts over RF (the adjoint's replay takes its branches)
template <class S>
__device__ void cb_contacts(S& s, int pair, int t1, const float* p1, const float* a1, const float* sz1, const float* p2,
                            const float* R2, const float* sz2) {
  RF P1[3], A1[3], P2[3], Q2[9], Z[3], sg[2] = {RF(0.f), RF(0.f)};
  for (int k = 0; k < 3; k++) { P1[k] = RF(p1[k]); A1[k] = RF(a1[k]); P2[k] = RF(p2[k]); Z[k] = RF(sz2[k]); }
  for (int k = 0; k < 9; k++) Q2[k] = RF(R2[k]);
  const int ns = t1 == 1 ? 1 : cb_segs_t<RF>(P1, A1, RF(sz1[1]), P2, Q2, Z, sg);
  for (int e = 0; e < ns; e++) {
    RF C[3], dd, pp[3], nn[3];
    if (t1 == 1) for (int k = 0; k < 3; k++) C[k] = P1[k];
    else cb_point_t<RF>(P1, A1, RF(sz1[1]), P2, Q2, sg[e], C);
    cb_sphere_box_t<RF>(C, RF(sz1[0]), P2, Q2, Z, &dd, pp, nn);
    if (dd.v < 0.f) {
      float pos[3] = {pp[0].v, pp[1].v, pp[2].v}, n[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];
      make_frame(n, fr);
      add_contact(s, pair, e, dd.v, pos, fr);
    }
  }
}

""")


ENGINE_SPHERE_BOX = (
    ("  if ((t1 == 2 || t1 == 3) && t2 == 3) {  // capsule-box, box-box: past the OBB test, in k_ccd (the split forward)\n",
     """  if (t1 == 1 && t2 == 3) {  // sphere-box (MuJoCo Warp's sphere_box; model_hooks.capbox_hooks: over RF)
    float R2[9];
    quat2mat(q2, R2);
    cb_contacts(s, pair, 1, p1, p1, sz1, p2, R2, sz2);
    return;
  }
  if ((t1 == 2 || t1 == 3) && t2 == 3) {  // capsule-box, box-box: past the OBB test, in k_ccd (the split forward)\n""", 1),
)


def capbox_hooks(m):
    """Sphere-box and capsule-box pairs (MuJoCo Warp's sphere_box, capsule_box_witness + capsule_box): the forward's
    contacts over RF (cb_contacts; ahead of box_pair, outside HAS_BOX), and the contact adjoint's replay and VJP
    (ADJ_CAPBOX, part "engine")."""
    hooks = (("#if HAS_BOX\n// capsule-box (t1 2) or box-box (t1 3) into o:",
              capbox_source() + "#if HAS_BOX\n// capsule-box (t1 2) or box-box (t1 3) into o:", 1),
             ("    capsule_box(o, 0, p1, a1, c_gsize[3 * g1], c_gsize[3 * g1 + 1], p2, R2, c_gsize + 3 * g2);\n",
              "    cb_contacts(o, 0, 2, p1, a1, c_gsize + 3 * g1, p2, R2, c_gsize + 3 * g2);  // (model_hooks.capbox_hooks)\n",
              1))
    return hooks + (ENGINE_SPHERE_BOX if has_sphere_box(m) else ())


ADJ_CAPBOX = _cu.section("forest_hooks.cuh", "adj_capbox")
CB_DIR_VJP = _cu.section("forest_hooks.cuh", "cb_dir_vjp")

CB_COOP_DISPATCH = """#define CB_COOP_PAIR(pair, slot) ((c_gtype[PG1(pair)] == 1 || c_gtype[PG1(pair)] == 2) && c_gtype[PG2(pair)] == 3)
#define CB_COOP_WIDE(pair, slot) 1  // (12 directions: both geoms move)
// (model_hooks.CB_DIR_VJP) cb_dir_vjp of contact (pair, slot) from the geoms' world poses, rec: cot[0..3], nbar
__device__ __forceinline__ float cb_coop_dir(const float (*gx)[3], const float (*gq)[4], int pair, int slot, int j,
                                             const float* rec) {
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1];
  float R2[9], a1[3] = {0.f, 0.f, 1.f};
  quat2mat(gq[g2], R2);
  if (t1 == 2) zaxis_rn(gq[g1], a1);
  return cb_dir_vjp(t1, slot, j, gx[g1], a1, c_gsize + 3 * g1, gx[g2], R2, c_gsize + 3 * g2, rec, rec + 4);
}

"""


def plane_mesh_hooks(part="engine"):
    """Plane-mesh contacts as MuJoCo Warp 3.17's plane_convex (the deepest vertex, the incident polygon pruned to 4 by
    hull4, the mesh-centre filter), in place of the older plane_mesh: CV_PLANE becomes plane_mesh_mj over RF
    (msh_plane), and (part "engine") the adjoint replays msh_plane_t over D1 in adj_mesh_geom once and evaluates
    msh_slot_t per pose direction (SEARCH_ONCE; MESH_MVID)."""
    from nablaengine.contact.shapes import mesh
    head = ("// box-box (MuJoCo Warp's box_box, margin 0): separating-axis test, then face-vertex or edge-edge clipping\n"
            "#define BB_MAXPT 24\n")
    rf = "#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n" + RF_DEVICE + "#endif\n"
    wrap = """// plane-mesh (model_hooks.plane_mesh_hooks): CV_PLANE's signature, MuJoCo Warp 3.17's plane_convex
__device__ __noinline__ void plane_mesh_mj(const float* pp, const float* n, int g2i, const float* p2, const float* q2,
                                           CSink& o) {
  o.n = 0; o.unsupported = 0;
  float d4[4], p4[12], fr[9];
  int vid_[4];
  msh_plane(pp, n, c_gmesh[g2i], p2, q2, d4, p4, vid_);
  make_frame(n, fr);
  for (int i = 0; i < 4; i++)
    if (d4[i] < 0.f) add_contact(o, 0, i, d4[i], p4 + 3 * i, fr);
}
"""
    adj_old = "      cvd::plane_mesh(P1, nn, g2i, P2, Q2, o);\n"
    adj_new = ("      D1 d4[4], p4[12];  // (model_hooks.plane_mesh_hooks: the forward's msh_plane over D1)\n"
               "      if (j < 0) {\n"
               "        int vid[4] = {-1, -1, -1, -1};\n"
               "        msh_plane_t<D1>(P1, nn, c_gmesh[g2i], P2, Q2, d4, p4, vid);\n"
               "        *mvid = vid[slot & 3];\n"
               "        cvd::real f9[9];\n        cvd::make_frame(nn, f9);\n        o.n = 0; o.unsupported = 0;\n"
               "        for (int i = 0; i < 4; i++)\n          if (d4[i] < 0.f) cvd::add_contact(o, 0, i, d4[i], p4 + 3 * i, f9);\n"
               "      } else {  // (the slot only, from the replay's vertex)\n"
               "        msh_slot_t<D1>(P1, nn, c_mvadr[c_gmesh[g2i]], *mvid, P2, Q2, d4 + (slot & 3), p4 + 3 * (slot & 3));\n"
               "        cvd::real f9[9];\n        cvd::make_frame(nn, f9);\n        o.n = 0; o.unsupported = 0;\n"
               "        cvd::add_contact(o, 0, slot, d4[slot & 3], p4 + 3 * (slot & 3), f9);\n"
               "      }\n")
    mdev = mesh.DEVICE
    for a, b in mesh.SEARCH_ONCE[:5] + mesh.SEARCH_ONCE[6:7]:
        if mdev.count(a) != 1:
            raise RuntimeError(f"plane_mesh_hooks: no {a!r} in mesh.DEVICE")
        mdev = mdev.replace(a, b)
    return ((head, "#if HAS_MESH\n" + DUAL_DEVICE + rf + mdev + wrap + "#endif\n" + head, 1),
            ("#define CV_PLANE plane_mesh\n", "#define CV_PLANE plane_mesh_mj  // (model_hooks.plane_mesh_hooks)\n", 1)
            ) + (((adj_old, adj_new, 1),) if part == "engine" else ())


def boxbox_fwd_hooks():
    """The forward's box-box primitive (BOX_BOX_CCD 0): MuJoCo Warp's box_box (up to 8 contacts) over RF, so that the
    adjoint's D1 replay (ADJ_BOX_BOX_PRIM: bb_slot_t) takes its branches bit for bit."""
    from nablaengine.contact.shapes import box_box as boxbox
    head = ("// box-box (MuJoCo Warp's box_box, margin 0): separating-axis test, then face-vertex or edge-edge clipping\n"
            "#define BB_MAXPT 24\n")
    start = ("                        const float* R2, const float* s2) {\n  const float margin = 0.f;\n")
    body = """#if !BOX_BOX_CCD
  {  // MuJoCo Warp's box_box (nablaengine.boxbox; model_hooks.boxbox_fwd_hooks) over RF
    RF P1[3], Q1[9], P2[3], Q2[9], cd[BB_MAXVERT], cp[BB_MAXVERT][3], cn[3];
    for (int k = 0; k < 3; k++) { P1[k] = RF(p1[k]); P2[k] = RF(p2[k]); }
    for (int k = 0; k < 9; k++) { Q1[k] = RF(R1[k]); Q2[k] = RF(R2[k]); }
    const int nb = bb_box_box_t<RF>(P1, Q1, s1, P2, Q2, s2, 0.f, cd, cp, cn);
    if (nb > 0) {
      float nrm[3] = {cn[0].v, cn[1].v, cn[2].v}, fr[9];
      make_frame(nrm, fr);
      for (int i = 0; i < nb; i++)
        if (cd[i].v < 0.f) {
          float pos[3] = {cp[i][0].v, cp[i][1].v, cp[i][2].v};
          add_contact(s, pair, i, cd[i].v, pos, fr);
        }
    }
    return;
  }
#endif
"""
    rf = "#ifndef DK_RF_DEVICE\n#define DK_RF_DEVICE\n" + RF_DEVICE + "#endif\n"
    return ((head, rf + boxbox.DEVICE + head, 1), (start, start + body, 1))


ADJ_BOX_BOX_PRIM = _cu.section("forest_hooks.cuh", "adj_box_box_prim")


def convex_dual_source(ns="cvd", real="D1"):
    """contact.shapes.convex.instantiate (kept for the adjoint's callers)."""
    from nablaengine.contact.shapes import convex
    return convex.instantiate(ns, real)


ADJ_MESH = _cu.section("forest_hooks.cuh", "adj_mesh")

MESH_MVID = (
    ("__device__ __forceinline__ int adj_pair_geom(int pair, int slot, const float (*gx)[3], const float (*gq)[4],\n"
     "                                             float* dist, float* pos, float* fr, float* nu, const float* cot,\n"
     "                                             float* gb) {\n",
     "__device__ __forceinline__ int adj_pair_geom(int pair, int slot, const float (*gx)[3], const float (*gq)[4],\n"
     "                                             float* dist, float* pos, float* fr, float* nu, const float* cot,\n"
     "                                             float* gb, int* mvid) {  // mvid: model_hooks.ADJ_MESH\n"),
    ("  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr);\n",
     "  int mvid = -1;  // (model_hooks.ADJ_MESH: the replay's plane-mesh vertex for the VJP's call)\n"
     "  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr, &mvid);\n"),
    ("    adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb);\n",
     "    adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb, &mvid);\n"),
)

# MESH_MVID on a native terrain build, whose adjoint calls adj_pair_geom through adj_pair_geom_aux.
MESH_MVID_AUX = (
    MESH_MVID[0],
    ("                                                 const float* cot, float* gb) {\n  if (pair >= NPAIR)\n",
     "                                                 const float* cot, float* gb, int* mvid) {\n  if (pair >= NPAIR)\n"),
    ("  return adj_pair_geom(pair, slot, gx, gq, dist, pos, fr, nu, cot, gb);\n}\n",
     "  return adj_pair_geom(pair, slot, gx, gq, dist, pos, fr, nu, cot, gb, mvid);\n}\n"),
    ("  const int br = adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr);\n",
     "  int mvid = -1;  // (model_hooks.ADJ_MESH: the replay's plane-mesh vertex for the VJP's call)\n"
     "  const int br = adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr, &mvid);\n"),
    ("    adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb);\n",
     "    adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb, &mvid);\n"),
)


def ccd_pairs(m):
    """(the model has a mesh pair other than plane-mesh, it has a box-box pair collided by native CCD): the pairs
    collided by MuJoCo Warp 3.17's convex collision (GJK, EPA, multicontact) via convex_mj_hooks."""
    import mujoco
    G = mujoco.mjtGeom
    mesh, plane = int(G.mjGEOM_MESH), int(G.mjGEOM_PLANE)
    types = [(int(m.geom_type[m.pair_geom1[p]]), int(m.geom_type[m.pair_geom2[p]])) for p in range(m.npair)]
    return (any(mesh in t and plane not in t for t in types),
            box_pairs(m)[2] and not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD))


def _ccd_double():
    """Run forward convex CCD (GJK, EPA, multicontact) in double precision when the build itself is float32."""
    from nablaengine.engine.assembly import fp64
    return not fp64.enabled()


def _ccd_c_thresholds():
    """Use MuJoCo C's double thresholds when DK_FP64=1."""
    from nablaengine.engine.assembly import fp64
    return fp64.enabled()


def ccd_fwd():
    """The forward's convex pair function."""
    return "cyc_pair_b" if _ccd_double() else "cyc_pair_r"


def convex_mj_header(m):
    """The #defines of convex_ccd's templated convex CCD for model m."""
    import mujoco
    from nablaengine.contact.shapes import cylinder, ellipsoid
    from nablaengine.contact.shapes.mesh_tables import mesh_tables as _mesh_tables
    meshes, _ = ccd_pairs(m)
    mt = _mesh_tables(m, _topology.collision_geoms(m))
    it = int(m.opt.ccd_iterations)
    multi = int(not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD))
    cyl = cylinder.ccd_with_cylinder(m)
    ell = ellipsoid.ccd_pairs(m)
    return (f"#define CY_GJK_ITERATIONS {it}\n#define CY_EPA_ITERATIONS {it if meshes or cyl or ell else 16}\n"
            f"#define CY_CCD_TOLERANCE {float(m.opt.ccd_tolerance):.9g}f\n"
            f"#define CY_NPOLY {max(16 if cyl else 4, mt['poly_max'] if mt else 0)}\n#define CY_NDEG {max(3, mt['deg_max'] if mt else 0)}\n"
            f"#define CY_HAS_MESH {int(mt is not None)}\n#define CY_HAS_ELLIPSOID {int(ellipsoid.has_ellipsoid(m))}\n"
            f"#define CY_DOUBLE_TOL {int(_ccd_c_thresholds())}\n#define CY_HAS_DOUBLE {int(_ccd_double())}\n"
            f"#define CY_MULTICCD {multi}\n")


_CYT = "#define CYT(t) ((t) == 4 ? 6 : (t))  // (model_hooks.convex_mj_hooks: the forest's mesh type 4 as cylccd's 6)\n"

CONVEX_MJ_WRAP = r"""// convex pairs (model_hooks.convex_mj_hooks): CV_PAIR's signature, g1_engine.cylccd's MuJoCo Warp 3.17 CCD over RF
__device__ __noinline__ void convex_pair_mj(int g1i, int t1, const float* p1, const float* q1, int g2i, int t2,
                                            const float* p2, const float* q2, CSink& o) {
  cyc_pair_r(CYT(t1), g1i, p1, q1, c_gsize + 3 * g1i, CYT(t2), g2i, p2, q2, c_gsize + 3 * g2i, o);
}
"""

ADJ_CCD = """  if ((t2 == 4 && t1 != 0) || (BOX_BOX_CCD && t1 == 3 && t2 == 3)) {  // native CCD pairs (model_hooks.convex_mj_hooks:
    // g1_engine.cylccd): the forward's contact `slot` replayed, its VJP by D1 along the 12 pose directions
    if (cyc_adj(CYT(t1), p1, q1, sz1, CYT(t2), p2, q2, sz2, slot, cot, gb, dist, pos, fr, crec) < 0) return -1;
    if (!(-0.5f < fr[1] && fr[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    return br;
  }
"""


def sbb_device(m):
    """box_box_ccd's CCD in namespace sbb (shared ccd_tpl at file scope), its #defines, and boxes_separated."""
    from nablaengine.contact.ccd import box_box_ccd as ccd
    from nablaengine.engine.assembly import hooks as engine_hooks
    wrap = engine_hooks.box_box_hook()[1][len(ccd.DEVICE):]
    sep = wrap[:wrap.index("template <class S>\n__device__ void box_box(")]
    assert "__device__ bool boxes_separated(" in sep
    hdr = "".join(f"#ifndef {l.split()[1]}\n{l}\n#endif\n" for l in ccd.header(m).splitlines())
    return ("// a G1-class model's box-box pairs (forest_engine.model_hooks.sbb_device: nablaengine.ccd's CCD, the tree\n"
            "// engine's)\n" + hdr + ccd.TPL + "namespace sbb {\n" + ccd.BOXBOX + sep + "}  // namespace sbb\n")


def _sbb_adj_device():
    from nablaengine.contact.ccd import box_box_ccd as ccd
    return ccd.ADJ_DEVICE


ADJ_SBB = """  if (BOX_BOX_CCD && t1 == 3 && t2 == 3) {  // box-box of a G1-class model (model_hooks.sbb_boxbox): the forward's
    // CCD contact `slot` and its exact VJP (nablaengine.ccd ccd_box_box_vjp), as the tree engine's ADJ_BOX_BOX
    float R1[9], R2[9];
    quat2mat(q1, R1);
    quat2mat(q2, R2);
    if (!sbb::ccd_box_box_vjp(p1, R1, sz1, p2, R2, sz2, slot, cot, gb, dist, pos, fr)) return -1;
    if (!(-0.5f < fr[1] && fr[1] < 0.5f)) br |= ADJ_BR_FRAME_Z;
    return br;
  }
"""


def convex_mj_hooks(m, part):
    """Native CCD pairs (ccd_pairs: mesh, box-box, cylinder, ellipsoid) through convex_ccd's unified templated CCD."""
    from nablaengine.contact.ccd import convex_ccd as cylccd
    from nablaengine.contact.shapes import cylinder, ellipsoid
    meshes, boxbox = ccd_pairs(m)
    cyl = cylinder.ccd_pairs(m)
    ell = ellipsoid.ccd_pairs(m)
    if not (meshes or boxbox or cyl or ell):
        return ()
    dev = cylccd.device(cylccd.grad64(m))
    wrap, adj_fn = CONVEX_MJ_WRAP, cylccd.ADJ_FN
    if _ccd_double():
        wrap = wrap.replace("cyc_pair_r(", "cyc_pair_b(")
    dev = convex_mj_header(m) + cylccd.flat_head(m) + _CYT + dev + wrap
    sbb = boxbox and sbb_boxbox(m)
    if sbb:
        dev += sbb_device(m)
    anchor = "#if HAS_BOX\n// capsule-box (t1 2) or box-box (t1 3) into o:"
    hooks = ((anchor, dev + anchor, 1),)
    if meshes:
        hooks += (("#define CV_PAIR convex_pair\n", "#define CV_PAIR convex_pair_mj  // (model_hooks.convex_mj_hooks)\n", 1),)
    if sbb:
        old = "    box_box(o, 0, p1, R1, c_gsize + 3 * g1, p2, R2, c_gsize + 3 * g2);\n"
        hooks += ((old, "#if BOX_BOX_CCD  // (model_hooks.sbb_device: nablaengine.ccd's box-box CCD, the tree engine's)\n"
                        "    if (!sbb::boxes_separated(p1, R1, c_gsize + 3 * g1, p2, R2, c_gsize + 3 * g2))\n"
                        "      sbb::ccd_box_box(p1, R1, c_gsize + 3 * g1, p2, R2, c_gsize + 3 * g2, o);\n#else\n"
                   + old + "#endif\n", 1),)
    elif boxbox:
        old = "    box_box(o, 0, p1, R1, c_gsize + 3 * g1, p2, R2, c_gsize + 3 * g2);\n"
        hooks += ((old, "#if BOX_BOX_CCD  // (model_hooks.convex_mj_hooks: MuJoCo Warp 3.17's CCD)\n"
                        f"    {ccd_fwd()}(3, g1, p1, q1, c_gsize + 3 * g1, 3, g2, p2, q2, "
                        "c_gsize + 3 * g2, o);\n#else\n"
                   + old + "#endif\n", 1),)
    if part == "engine":
        head = "__device__ __noinline__ int adj_contact_geom("
        adj = ADJ_CCD
        if cyl:
            old = "(BOX_BOX_CCD && t1 == 3 && t2 == 3)) {"
            adj = adj.replace(old, "(BOX_BOX_CCD && t1 == 3 && t2 == 3)\n      || " + cylinder.CCD_COND + ") {")
        if ell:
            old = "(BOX_BOX_CCD && t1 == 3 && t2 == 3)"
            adj = adj.replace(old, old + "\n      || " + ellipsoid.CCD_COND, 1)
        if sbb:
            adj_fn = "namespace sbb {\n" + _sbb_adj_device() + "}  // namespace sbb\n" + adj_fn
            adj = ADJ_SBB + adj
        hooks += ((head, adj_fn + head, 1),
                  ("  if (t1 != 2 || t2 != 2) return -1;\n", adj + "  if (t1 != 2 || t2 != 2) return -1;\n", 1))
        if meshes:
            hooks += (("      cvd::convex_pair(g1i, t1, P1, Q1, g2i, t2, P2, Q2, o);\n",
                       "      return -1;  // (model_hooks.convex_mj_hooks: the convex pairs in cyc_adj)\n", 1),)
    return hooks
