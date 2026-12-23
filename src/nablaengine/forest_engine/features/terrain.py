"""Terrain builds on the forest engine (nablaengine.terrain; the tree engine's g1_engine.step.TERRAIN_DEVICE text)."""

import mujoco
import numpy as np

from nablaengine.forest_engine import step
from nablaengine import _patch
from nablaengine import _cuh
_cu = _cuh.here(__file__)

TERRAIN_GTYPE = 6


def _g1_step():
    from nablaengine.engine_common import terrain_device as g1_step
    return g1_step


def _cfg(terrain):
    return terrain[0] if isinstance(terrain, tuple) else terrain


def check(m, terrain):
    """ValueError where a terrain build ((TerrainConfig, robot geoms)) does not fit the forest build of m."""
    cfg, tg = terrain
    geoms = step.collision_geoms(m)
    if not tg:
        raise ValueError("terrain build: no robot geom collides with the terrain")
    if m.npair + len(tg) >= 65536:
        raise ValueError(f"{m.npair} pairs and {len(tg)} terrain geoms: a forest terrain build holds fewer than 65536")
    if len(geoms) + 1 > 255:
        raise ValueError(f"{len(geoms)} collision geoms: a forest terrain build holds at most 254 (8-bit geom index)")
    # (NablaMimic 0025: a terrain build takes the two-level broad phase too; its terrain pass runs after the shared
    # collide loop over s.cand, which both broad phases fill)
    box_ok = {int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_BOX)}
    ok = set(box_ok)
    if cfg.mode == "native":  # (NablaMimic 0014: meshes on the native heightfield)
        ok.add(int(mujoco.mjtGeom.mjGEOM_MESH))
        ok |= {int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)}  # (NablaMimic 0016)
    for g, _, _ in tg:
        gt = int(m.geom_type[g])
        if gt not in ok:
            raise ValueError(f"terrain geom {m.geom(g).name}: spheres, capsules and boxes collide with the terrain")
        if int(cfg.objects) > 0 and gt not in box_ok:
            raise ValueError(f"terrain geom {m.geom(g).name}: TerrainConfig.objects (dynamic box slots) supports "
                             "spheres, capsules and boxes only")


def has_box_geoms(m, terrain):
    """Whether a box robot geom collides with the terrain (box_geom_hooks)."""
    box = int(mujoco.mjtGeom.mjGEOM_BOX)
    return any(int(m.geom_type[g]) == box for g, _, _ in terrain[1])


def com_words(m, terrain):
    """Per-world com words of a terrain build: the forest's (COM offset, fixtures) and the object slots."""
    from nablaengine import terrain as T
    cfg = _cfg(terrain)
    return (step.com_words(m) + (T.OBJ_WORDS + (T.OBJ_VEL_WORDS if cfg.object_velocity else 0)) * int(cfg.objects)
            + (T.OBJ_MAT_WORDS * int(cfg.objects) if getattr(cfg, "object_material", False) else 0))


def const_layout(m, terrain):
    """step.const_layout(m) with NTG more pairs (c_pword) and one more collision-geom row (the pseudo geom)."""
    ntg, ng = len(terrain[1]), len(step.collision_geoms(m))
    if ng == 0:
        raise ValueError("terrain build: the model has no collision geoms (floor pairs)")
    geom_syms = {s for s, _, _ in step.GEOM_LAYOUT} | {"c_ginvw"}
    out = []
    for s, k, n in step.const_layout(m):
        if s == "c_pword":
            n = n + ntg
        elif s in geom_syms:
            assert n % ng == 0, (s, n, ng)
            n = n + n // ng
        out.append((s, k, n))
    return out


def pair_constants(m, foot_pairs, terrain):
    """step.pair_constants(m, foot_pairs) in const_layout(m, terrain) order: after the model's pairs one virtual pair per
    terrain geom (g1 = the terrain's pseudo geom, the last geom-table row; the geom's floor pair's parameter set,
    condim and foot flag), and the pseudo geom's row (world body, type TERRAIN_GTYPE, at the origin, zero sizes and
    bounds, inverse weight 0)."""
    base = step.pair_constants(m, foot_pairs)
    geoms = step.collision_geoms(m)
    gid = {g: i for i, g in enumerate(geoms)}
    sets = step.pair_param_sets(m)[1]
    tg = len(geoms)
    words = np.asarray([step.pair_word(tg, gid[g], sets[p], int(m.pair_dim[p]), int(ft), 0, 0)
                        for g, p, ft in terrain[1]], np.int64)
    extra = {"c_pword": np.stack([words & 0xFFFF, words >> 16], 1).ravel(),
             "c_gbody": [0], "c_gtype": [TERRAIN_GTYPE], "c_gsize": [0.0] * 3, "c_gpos": [0.0] * 3,
             "c_gquat": [1.0, 0.0, 0.0, 0.0], "c_grbound": [0.0], "c_gaabb": [0.0] * 6, "c_ginvw": [0.0]}
    parts, off = [], 0
    for s, k, n in step.const_layout(m):
        nf = 2 * n if k == "u" else n
        parts.append(base[off:off + nf])
        if s in extra:
            parts.append(np.asarray(extra[s], np.float64).astype(np.float32))
        off += nf
    assert off == len(base), (off, len(base))
    return np.concatenate(parts).astype(np.float32)


def defines(m, terrain):
    """The terrain's #defines (the tree engine's step_header terrain block; COM_WORDS: the forest's com_words)."""
    from nablaengine import terrain as T
    cfg, tg = terrain
    return (f"#define HAS_TERRAIN 1\n#define NTG {len(tg)}  // robot geoms that collide with the terrain\n"
            f"#define TERRAIN_FLOOR {int(cfg.floor)}  // keep the model's floor plane pairs\n"
            f"#define TERRAIN_CAP_PTS {int(cfg.cap_points)}  // heightfield samples per capsule\n"
            f"#define TERRAIN_HF_NATIVE {int(cfg.mode == 'native')}  // heightfield contacts per prism\n"
            f"#define TERRAIN_NOBJ {int(cfg.objects)}  // per-world object slots (in com after the COM offset)\n"
            f"#define OBJ_E0 {T.OBJ_E0}  // the element index of object slot 0\n"
            "#ifndef TERRAIN_SORT\n#define TERRAIN_SORT 1  // contacts sorted by (pair, element, slot)\n#endif\n"
            + ("#define OBJ_VEL 1  // the object slots' velocities (com after the slots) enter their contacts\n"
               if cfg.object_velocity else ""))


def header(text, m, terrain):
    """step.step_header(m, ...)'s text for a terrain build: NGEOMC + 1, c_pword with the virtual pairs, the geom
    arrays with the pseudo geom's row, COM_WORDS with the object slots; the terrain's #defines first."""
    p, g, ntg = m.npair, len(step.collision_geoms(m)), len(terrain[1])
    text = _patch.sub(text, f"#define NGEOMC {g}\n", f"#define NGEOMC {g + 1}  // (the terrain's pseudo geom last)\n", what="header")
    text = _patch.sub(text, f"DKC unsigned int c_pword[{max(p, 1)}];", f"DKC unsigned int c_pword[{p + ntg}];  // (terrain: NTG virtual pairs from NPAIR on)\n//", what="header")
    text = _patch.sub(text, f"DKC int c_gbody[{max(g, 1)}], c_gtype[{max(g, 1)}];", "DKC int c_gbody[NGEOMC], c_gtype[NGEOMC];", what="header")
    text = _patch.sub(text, f"DKC float c_gsize[{max(g, 1) * 3}], c_gpos[{max(g, 1) * 3}], c_gquat[{max(g, 1) * 4}], "
                       f"c_grbound[{max(g, 1)}],\n    c_gaabb[{max(g, 1) * 6}];", "DKC float c_gsize[NGEOMC * 3], c_gpos[NGEOMC * 3], c_gquat[NGEOMC * 4], c_grbound[NGEOMC],\n"
                 "    c_gaabb[NGEOMC * 6];", what="header")
    if step.fixture_groups(m):
        a = f"__device__ const int c_fixg[{g}] = {{"
        i = text.index(a)
        j = text.index("};", i)
        text = _patch.sub(text, text[i:j + 2], f"__device__ const int c_fixg[{g + 1}] = {{" + text[i + len(a):j] + ", -1};", what="header (fixtures)")
    text = _patch.sub(text, f"#define COM_WORDS {step.com_words(m)}\n", f"#define COM_WORDS {com_words(m, terrain)}  "
                 "// (the COM offset, then the terrain's object slots)\n", what="header")
    return defines(m, terrain) + text


SORT_DEVICE = _cu.section("terrain_forest.cuh", "sort")


def device_text(src):
    """The tree engine's TERRAIN_DEVICE with capbox_segs generated from the forest text src and the forest's
    terrain_sort_contacts."""
    g1 = _g1_step()
    dev = g1.TERRAIN_DEVICE
    a = dev.index("// permutation of a per-contact array: contact c (lanes c, c - 32) moves to rk[c / 32]")
    b = dev.index("// the terrain's contacts of the robot geoms (virtual pairs NPAIR .. NPAIR + NTG - 1)")
    dev = dev[:a] + SORT_DEVICE + dev[b:]
    return g1.capbox_segs_source(src) + "\n" + dev.lstrip("\n") + "\n"


OBJ_VEL_SLOT = _cu.section("terrain_forest.cuh", "obj_vel")


MAT_DECL = _cu.section("terrain_forest.cuh", "mat_decl")
_MAT_DECL_AT = ("// slot: which contact of the pair this is (the tape's contact table, tape.py): the end e of a plane-capsule "
                "pair\n")
_MAT_MU = "  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);\n"
_MAT_MU_NEW = ("  s.con_mu[c] = el_mu(pair, slot >> 8, PFOOT(pair) ? s.fric : PMU(pair));  // (forest_engine.terrain, "
               "OBJ_MAT / TER_MAT)\n")
_EL_MU_AT = "  return 0;\n}\n\n"
_EL_MU = """  return 0;
}
// (forest_engine.terrain, OBJ_MAT / TER_MAT) the friction of a new contact of pair with element e, mu the pair's (or
// the foot pair's per-world friction): an override's mu, max(mu, the element's) for mode 1, else mu
__device__ __noinline__ float el_mu(int pair, int e, float mu) {
  const float* em;
  const int md = el_mat(pair, e, &em);
  return md == 2 ? em[0] : (md == 1 ? fmaxf(mu, em[0]) : mu);
}

"""
_MAT_KB = "      float k, bb, imp;\n      kbimp(sref, simp, pos, h, &k, &bb, &imp);\n"
_MAT_KB_NEW = """      float omsi[5];  // (forest_engine.terrain, OBJ_MAT / TER_MAT) an overriding material's impedance
      if (con) {
        const float* em;
        if (el_mat(s.con_pair[c], s.con_elem[c], &em) == 2) {
          for (int t = 0; t < 4; t++) omsi[t] = em[3 + t];
          omsi[4] = simp[4];
          sref = em + 1;
          simp = omsi;
        }
      }
"""
_MAT_ADJ_MU = "  const float mu = PFOOT(pair) ? s.fric : PMU(pair);\n"
_MAT_ADJ_MU_NEW = """  const int om_e = pair >= NPAIR && (slot >> 8) >= OBJ_E0 ? (slot >> 8) - OBJ_E0 : -1;  // (OBJ_MAT) its slot
  const float* em;  // (OBJ_MAT / TER_MAT) the element's material and mode (el_mat)
  const int em_md = el_mat(pair, slot >> 8, &em);
  const float mu_b = PFOOT(pair) ? s.fric : PMU(pair);
  const float mu = em_md == 2 ? em[0] : (em_md == 1 ? fmaxf(mu_b, em[0]) : mu_b);
  const bool em_mu = em_md == 2 || (em_md == 1 && em[0] > mu_b);  // (the friction is the element's)
  (void)om_e; (void)em_mu;
"""
_MAT_ADJ_SEL = """  float omsi[5];  // (forest_engine.terrain, OBJ_MAT / TER_MAT) an overriding material's impedance
  if (em_md == 2) {
    for (int t = 0; t < 4; t++) omsi[t] = em[3 + t];
    omsi[4] = simp[4];
    sref = em + 1;
    simp = omsi;
  }
"""
_MAT_ADJ_IMP_P = "  adj_row_impedance(sref, simp, d, contact_invw(pair, mu), ri);\n"
_MAT_ADJ_IMP = "  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), ri);\n"
_MAT_PB = "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
_MAT_PARTIALS = ("  if (om_e >= 0 && zone)  // (OBJ_MAT) the slot material's partials (P sign)\n"
                 "    contact_param_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, mg);\n")
_MAT_REDUCE = _cu.section("terrain_forest.cuh", "mat_reduce")


def material_engine(src, m, terrain):
    """The final engine text (adjoint.cuda_source, after world_params / world_forces / velocity_grad_out) with the
    contact materials of the object slots (TerrainConfig.object_material, OBJ_MAT) and of the static terrain's elements
    (TerrainConfig.terrain_material, TER_MAT); else unchanged."""
    cfg = _cfg(terrain) if terrain is not None else None
    objm, term = (bool(getattr(cfg, "object_material", False)), bool(getattr(cfg, "terrain_material", False))) \
        if cfg is not None else (False, False)
    sand = bool(getattr(cfg, "terrain_sand", False)) if cfg is not None else False
    if not (objm or term or sand):
        return src
    what = "TerrainConfig." + ("object_material" if objm else "terrain_material")
    if (objm or term) and "#define HAS_CONDIM4 1" in src:
        raise ValueError(f"{what}: not with condim-4 (torsional) contact pairs")
    if (objm or term) and int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        raise ValueError(f"{what}: the pyramidal cone only")
    from nablaengine.engine_common import world_params as G
    decl = MAT_DECL.replace("@OBJ@", str(int(objm))).replace("@TER@", str(int(term or sand)))
    if sand:
        from nablaengine.forest_engine.params import foot_offset as _fo
        decl = _patch.sub(decl, "#define TER_MW 8\n", f"#define TER_MW {_fo.sand_words(cfg)}  // (with the sand fields: "
                     "TerrainConfig.terrain_sand)\n", what="TER_MW (terrain_sand)")
    src = _patch.sub(src, _MAT_DECL_AT, decl + _MAT_DECL_AT, what="forward (contact material)")
    if not (objm or term):
        return src
    if src.count(_MAT_MU) != 2:
        raise RuntimeError(f"forest terrain (contact material): contact friction sites {src.count(_MAT_MU)}, expected 2")
    src = src.replace(_MAT_MU, _MAT_MU_NEW)
    src = _patch.sub(src, decl, decl.replace(_EL_MU_AT, _EL_MU), what="forward (contact material: el_mu)")
    src = _patch.sub(src, _MAT_KB, _MAT_KB_NEW + _MAT_KB, what="forward (contact material impedance)")
    src = G.enable_direct_solref(src, "(terrain: contact material)")
    src = _patch.sub(src, _MAT_ADJ_MU, _MAT_ADJ_MU_NEW, what="adjoint (contact material mu)")
    if _MAT_ADJ_IMP_P in src:
        src = _patch.sub(src, _MAT_ADJ_IMP_P, _MAT_ADJ_SEL + _MAT_ADJ_IMP_P, what="adjoint (contact material impedance)")
    else:
        src = _patch.sub(src, _MAT_ADJ_IMP, "  const float *sref = PSOLREF(pair), *simp = PSOLIMP(pair);\n" + _MAT_ADJ_SEL
                    + _MAT_ADJ_IMP_P, what="adjoint (contact material impedance)")
    pf = "  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"
    if pf in src:
        src = _patch.sub(src, pf, pf.replace("zone) {", "zone && em_md != 2) {"), what="adjoint (contact material, foot "
                    "parameters)")
        src = _patch.sub(src, _MAT_PB, "  if (PFOOT(pair) && zone && em_mu) pp[6] = 0.f;  // (OBJ_MAT / TER_MAT)\n" + _MAT_PB, what="adjoint (contact material, foot friction)")
    if not objm:
        return src
    head = "__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone,"
    if "void contact_param_vjp(" not in src:
        src = _patch.sub(src, head, G.PARTIALS_DEVICE.lstrip("\n") + head, what="adjoint (object material partials)")
    sig = "                                                 float* dbg"
    i = src.index(head)
    j = src.index(sig, i)
    if j - i > 400:
        raise RuntimeError("forest terrain (object material): adj_contact_one's dbg parameter")
    src = src[:j] + sig + ", float* mg" + src[j + len(sig):]
    src = _patch.sub(src, "adj_contact_one(s, c, pair, slot, zone, cw, dbg", "adj_contact_one(s, c, pair, slot, zone, cw, dbg, mg", what="adjoint (object material call)")
    src = _patch.sub(src, _MAT_PB, _MAT_PARTIALS + _MAT_PB, what="adjoint (object material partials)")
    cw = "    float cw[CS_N];  // the lane's contact (adj_contact_one), read by the body lanes by shuffles\n"
    src = _patch.sub(src, cw, cw + "    float mg[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // (OBJ_MAT) its slot material's "
                "partials\n", what="adjoint (object material words)")
    src = _patch.sub(src, "    APROF(APROF_CONTACT_ROWS);\n", "    APROF(APROF_CONTACT_ROWS);\n" + _MAT_REDUCE, what="adjoint (object material reduction)")
    ub = "  float qbar[NQ], vbar[NV], ubar[NU];  // cotangents of the substep's output, then of its input; ctrl (summed)\n"
    src = _patch.sub(src, ub, ub + "  float omg[OBJ_MW * TERRAIN_NOBJ];  // (forest_engine.terrain, OBJ_MAT) the slots' material "
                "cotangents (summed)\n", what="adjoint (object material state)")
    z = "  for (int i = lane; i < NU; i += 32) s.ubar[i] = 0.f;\n"
    src = _patch.sub(src, z, z + "  for (int i = lane; i < OBJ_MW * TERRAIN_NOBJ; i += 32) s.omg[i] = 0.f;  // (OBJ_MAT)\n", what="adjoint (object material zero)")
    return material_grad_out(src, terrain)


def material_grad_out(src, terrain):
    """k_adjoint's gctrl rows with the slots' material cotangents last (after ctrl's, the parameters' and the motion
    words')."""
    vel = _cfg(terrain).object_velocity
    pw = "NPARAM" in src and "gctrl[(size_t)w * (NU + NPARAM + 1" in src
    x = "NU" + (" + NPARAM + 1" if pw else "") + (" + OBJ_VW * TERRAIN_NOBJ" if vel else "")
    old = "gctrl[(size_t)w * NU + " if x == "NU" else f"gctrl[(size_t)w * ({x}) + "
    new = f"gctrl[(size_t)w * ({x} + OBJ_MW * TERRAIN_NOBJ) + "
    n = src.count(old)
    if n < 1:
        raise RuntimeError(f"forest terrain (object material): k_adjoint's gctrl rows not found ({old!r})")
    src = src.replace(old, new)
    a = "  if (lane == 0) info[w] = s.flags;\n"
    return _patch.sub(src, a, "  __syncwarp();\n  for (int i = lane; i < OBJ_MW * TERRAIN_NOBJ; i += 32) "
                 f"gctrl[(size_t)w * ({x} + OBJ_MW * TERRAIN_NOBJ) + {x} + i] = s.omg[i];  // (OBJ_MAT)\n" + a, what="adjoint (object material cotangents)")


def velocity_grad_out(src, terrain):
    """k_adjoint's gctrl rows with the slots' motion cotangents last (TerrainConfig.object_velocity; on the final
    text: after world_params' row width NU + NPARAM + 1); else unchanged."""
    if terrain is None or not _cfg(terrain).object_velocity:
        return src
    a = "  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];\n"
    if a in src:
        return _patch.sub(src, a, "  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * (NU + OBJ_VW * TERRAIN_NOBJ) + i] = "
                     "s.ubar[i];\n  __syncwarp();\n  for (int i = lane; i < OBJ_VW * TERRAIN_NOBJ; i += 32) "
                     "gctrl[(size_t)w * (NU + OBJ_VW * TERRAIN_NOBJ) + NU + i] = s.ovbar[i];  // (OBJ_VEL)\n", what="adjoint (object velocity cotangents)")
    p = "gctrl[(size_t)w * (NU + NPARAM + 1) + "
    if src.count(p) != 2:
        raise RuntimeError(f"forest terrain: k_adjoint's gctrl rows not found ({src.count(p)} parameter writes)")
    src = src.replace(p, "gctrl[(size_t)w * (NU + NPARAM + 1 + OBJ_VW * TERRAIN_NOBJ) + ")
    a = "NU + i] = s.gpw[i];\n"
    return _patch.sub(src, a, a + "  __syncwarp();\n  for (int i = lane; i < OBJ_VW * TERRAIN_NOBJ; i += 32) gctrl[(size_t)w * "
                 "(NU + NPARAM + 1 + OBJ_VW * TERRAIN_NOBJ) + NU + NPARAM + 1 + i] = s.ovbar[i];  // (OBJ_VEL)\n", what="adjoint (object velocity cotangents)")


def step_source(src, terrain, m=None):
    """The forest's STEP_DEVICE + STEP_KERNEL (src) with the terrain's device code (m: the model, for box
    robot geoms' CCD text, box_ccd_device); struct/loop hooks live under #if HAS_TERRAIN / TERRAIN_HF_NATIVE / OBJ_VEL."""
    dev = device_text(src)
    if m is not None and has_box_geoms(m, terrain):
        dev = box_ccd_device(m) + dev
    if _cfg(terrain).object_velocity:
        dev = dev + OBJ_VEL_SLOT
    return _patch.slot(src, "terrain_dev", dev)


_COM_LOAD = "  if (lane < 3) s.com[lane] = com[(size_t)w * COM_WORDS + lane];\n"
_OBJ_PTR = ("  dk_obj = com + (size_t)w * COM_WORDS + 3 + 7 * NFIX;  // the world's object slots (terrain objects, "
            "forest_engine.terrain)\n")
OBJECT_HOOKS = {"host": ((_COM_LOAD, _COM_LOAD + _OBJ_PTR, 3),),
                "adjoint": ((_COM_LOAD, _COM_LOAD + _OBJ_PTR, 1),),
                "kinematics": ()}


def object_hooks(src, hooks, terrain, m=None):
    """src with OBJECT_HOOKS[hooks] (step.OBJECT_*_HOOKS) for a terrain build with object slots, else unchanged."""
    if not _cfg(terrain).objects:
        return src
    vel, mat = _cfg(terrain).object_velocity, getattr(_cfg(terrain), "object_material", False)
    ptr = _OBJ_PTR + ("  dk_objc = dk_obj;  // (OBJ_VEL: obj_advance's source)\n" if vel else "")
    if mat:
        from nablaengine import terrain as T
        off = (T.OBJ_WORDS + (T.OBJ_VEL_WORDS if vel else 0)) * int(_cfg(terrain).objects)
        ptr += f"  dk_omat = dk_obj + {off};  // the world's slot materials (forest_engine.terrain, OBJ_MAT)\n"
    for a, b, n in tuple((a, b.replace(_OBJ_PTR, ptr), n) for a, b, n in OBJECT_HOOKS[hooks]):
        if src.count(a) != n:
            raise RuntimeError(f"forest object hook anchor found {src.count(a)} times, expected {n}: {a[:70]!r}")
        src = src.replace(a, b)
    return src


def _adj_hooks():
    from nablaengine.dual import DUAL_DEVICE
    from nablaengine.engine_common import capbox_dual as g1_adj, adjoint_contact as g1_ac
    return (
        ("// adj_contact_geom for contact (pair, slot) of the engine's pair table",
         DUAL_DEVICE + g1_adj.capbox_dual_source() + g1_adj.CBTER_DIR_VJP_TREE + g1_ac.TERRAIN_DEVICE.lstrip("\n")
         + "\n// adj_contact_geom for contact (pair, slot) of the engine's pair table"),
        ("  if (!cot) return br;\n  const float* pb = cot + 1;\n",
         "  if (!cot) return br;\n" + g1_adj.ADJ_CAPBOX_DUAL_TREE + "  const float* pb = cot + 1;\n"),
        ("""  int g1 = PG1(pair), g2 = PG2(pair);
  return adj_contact_geom(""",
         """  if (pair >= NPAIR)  // a terrain contact (forest_engine.terrain)
    return adj_terrain_geom(slot, 0u, c_gtype[PG2(pair)], c_gsize + 3 * PG2(pair), gx[PG2(pair)], gq[PG2(pair)], dist,
                            pos, fr, nu, cot, gb);
  int g1 = PG1(pair), g2 = PG2(pair);
  return adj_contact_geom("""),
    )


ADJ_NATIVE_HOOKS = (
    ("""// a geom's pose cotangent (xbar, tbar = gb + 6 j of adj_contact_geom) onto its body's:""",
     """// adj_pair_geom with a terrain contact's candidate id
__device__ __forceinline__ int adj_pair_geom_aux(int pair, int slot, unsigned aux, const float (*gx)[3],
                                                 const float (*gq)[4], float* dist, float* pos, float* fr, float* nu,
                                                 const float* cot, float* gb) {
  if (pair >= NPAIR)
    return adj_terrain_geom(slot, aux, c_gtype[PG2(pair)], c_gsize + 3 * PG2(pair), gx[PG2(pair)], gq[PG2(pair)], dist,
                            pos, fr, nu, cot, gb);
  return adj_pair_geom(pair, slot, gx, gq, dist, pos, fr, nu, cot, gb);
}

// a geom's pose cotangent (xbar, tbar = gb + 6 j of adj_contact_geom) onto its body's:"""),
    ("""adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr)""",
     """adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr)"""),
    ("""adj_pair_geom(pair, slot, s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb)""",
     """adj_pair_geom_aux(pair, slot, s.taux[c], s.gx, s.gq, &d2, p2, fr2, &nu2, cot, gb)"""),
)


def adjoint_source(src, terrain):
    """The forest's contact adjoint (adjoint_contact.source(m) + ADJ_DEVICE + ADJ_KERNEL) with the terrain contacts and
    the object pointer."""
    src = _patch.apply(src, _adj_hooks(), "adjoint")
    if _cfg(terrain).mode == "native":
        src = _patch.apply(src, ADJ_NATIVE_HOOKS, "adjoint (native)")
    return object_hooks(src, "adjoint", terrain)


def coop_dispatch(src):
    """capbox_coop_hooks' dispatch for a terrain build: the terrain capsule-box contacts (g1_engine.model_hooks.
    tree_coop_dispatch's terrain part: pair >= NPAIR, the capsule's 6 directions) and, if the model has its own
    sphere-box / capsule-box pairs (forest_engine.model_hooks.CB_COOP_DISPATCH in src), theirs (pair < NPAIR, 12
    directions) in one cb_coop_dir."""
    from nablaengine.engine_common import hooks as g1_hooks
    from nablaengine.forest_engine import model_hooks as fh
    ter = g1_hooks.tree_coop_dispatch(False, True)
    if fh.CB_COOP_DISPATCH not in src:
        return ter
    sig = "                                             const float* rec) {\n"
    p0, p1 = "#define CB_COOP_PAIR(pair, slot) (", ")  // (model_hooks.tree_coop_dispatch)\n"
    head, tcond = ter[:ter.index(p0)], ter[ter.index(p0) + len(p0):ter.index(p1)]
    tbody = ter[ter.index(sig) + len(sig):ter.rindex("  return 0.f;\n}\n")]
    f = fh.CB_COOP_DISPATCH
    f0, f1 = "#define CB_COOP_PAIR(pair, slot) ", "\n#define CB_COOP_WIDE"
    fcond = f[len(f0):f.index(f1)]
    fsig = "const float* rec) {\n"
    fbody = f[f.index(fsig) + len(fsig):f.rindex("}\n")]
    assert f.startswith(f0) and tbody.startswith("  if (pair >= NPAIR) {"), (f[:40], tbody[:40])
    return (head + f"#define CB_COOP_PAIR(pair, slot) (((pair) < NPAIR && {fcond}) || {tcond})  "
            "// (forest_engine.terrain.coop_dispatch)\n"
            "#define CB_COOP_WIDE(pair, slot) ((pair) < NPAIR)  // (the model's pairs: both geoms' 12 directions; "
            "terrain: the capsule's 6)\n"
            "// (forest_engine.terrain.coop_dispatch) direction j's gb[j] of contact (pair, slot), rec: cot[0..3], nbar\n"
            "__device__ __forceinline__ float cb_coop_dir(const float (*gx)[3], const float (*gq)[4], int pair, int slot,"
            " int j,\n" + sig + tbody + fbody + "}\n\n")


def coop_hooks(src):
    """The cooperative pass over the terrain capsule-box contacts' pose directions (DK_CAPBOX_COOP;
    g1_engine.model_hooks.capbox_coop_hooks with coop_dispatch), on the full text after model_hooks: the tree engine's
    cb_coop (g1_engine.model_hooks.TREE_COOP_DEV, tree_coop_dev: the batch's directions spread evenly over the warp,
    ceil(6 n / 32) dual replays for n terrain contacts, geom_to_body_vjp once per contact; each direction the same
    cb_coop_dir on the same inputs as the earlier packing CAPBOX_COOP_DEV, so the same gradients bit for bit). A model
    whose own pairs already have the pass (sphere-box / capsule-box pairs: forest_engine.model_hooks' capbox_coop_hooks
    with CAPBOX_COOP_DEV) gets its dispatch replaced by coop_dispatch's (both kinds in one cb_coop_dir) and its cb_coop
    by tree_coop_dev(True) (contacts with 12 directions); the forest's builds without terrain keep CAPBOX_COOP_DEV."""
    from nablaengine.engine_common import hooks as g1_hooks
    from nablaengine.forest_engine import model_hooks as fh
    disp = coop_dispatch(src)
    if fh.CB_COOP_DISPATCH in src:
        for a, b in ((fh.CB_COOP_DISPATCH, disp), (g1_hooks.CAPBOX_COOP_DEV, g1_hooks.tree_coop_dev(True))):
            if src.count(a) != 1:
                raise RuntimeError(f"forest terrain coop: the model's pass found {src.count(a)} times: {a[:70]!r}")
            src = src.replace(a, b)
        return src
    if "CB_COOP_PAIR" in src:
        raise RuntimeError("forest terrain coop: a cooperative pass with an unknown dispatch")
    for a, b, n in g1_hooks.capbox_coop_hooks(disp, g1_hooks.tree_coop_dev(False)):
        if src.count(a) != n:
            raise RuntimeError(f"forest terrain coop hook anchor found {src.count(a)} times, expected {n}: {a[:70]!r}")
        src = src.replace(a, b)
    return src


def box_ccd_device(m):
    """The forward's text for box robot geoms against terrain boxes: nablaengine.ccd's native box-box CCD
    (shared ccd_tpl at file scope, box-box wrapper in namespace tccd) with its #defines and boxes_separated."""
    from nablaengine import ccd
    from nablaengine.engine_common import hooks as g1_hooks
    wrap = g1_hooks.box_box_hook()[1][len(ccd.DEVICE):]
    sep = wrap[:wrap.index("template <class S>\n__device__ void box_box(")]
    assert "__device__ bool boxes_separated(" in sep
    return ("// box robot geoms against the terrain (forest_engine.terrain.box_ccd_device: nablaengine.ccd's box-box CCD, in\n"
            "// namespace tccd: its vector helpers are named as the forest's own)\n"
            + ccd.header(m) + ccd.TPL + "namespace tccd {\n" + ccd.BOXBOX + "}  // namespace tccd\nusing tccd::ccd_box_box;\n" + sep)


def box_geom_hooks(src, m, terrain):
    """Box robot geoms against the terrain (the tree engine's g1_engine.model_hooks.TERRAIN_BOX_GEOMS on the full text:
    against a terrain box or object slot MuJoCo Warp's native CCD, ccd_box_box, and its VJP ccd_box_box_vjp; against a
    heightfield the box's 8 corners as sample points), with ccd.ADJ_DEVICE before adj_contact_geom. Unchanged unless a
    box robot geom collides with the terrain."""
    if not has_box_geoms(m, terrain):
        return src
    from nablaengine import ccd
    from nablaengine.engine_common import hooks as g1_hooks
    head = "__device__ __noinline__ int adj_contact_geom("
    adj = "namespace tccd {\n" + ccd.ADJ_DEVICE + "}  // namespace tccd\nusing tccd::ccd_box_box_vjp;\n"
    for a, b, n in ((head, adj + head, 1),) + g1_hooks.TERRAIN_BOX_GEOMS:
        if src.count(a) != n:
            raise RuntimeError(f"forest terrain box hook anchor found {src.count(a)} times, expected {n}: {a[:70]!r}")
        src = src.replace(a, b)
    return src
