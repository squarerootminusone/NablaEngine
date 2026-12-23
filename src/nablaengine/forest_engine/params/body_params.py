"""Per-world body inertials, sole thickness and per-world constraint inverse weights (nablaengine.params: the fields
body_inertial and sole_thickness, PhysicsParams(invweight0="per_world")) in the forest engine's text. A build without
them is unchanged (every function here returns its text as is)."""
import numpy as np
from nablaengine import _patch
from nablaengine import config
from nablaengine import _cuh
_cu = _cuh.here(__file__)

INERTIAL, SOLE = "body_inertial", "sole_thickness"


def inertial_active(params):
    return bool(params) and INERTIAL in params.fields


def sole_active(params):
    return bool(params) and SOLE in params.fields


def iw_active(params):
    return bool(params) and getattr(params, "invweight0", "model") in ("per_world", "per_world_mass")


def iw_mass(params):
    """invweight0="per_world_mass" (module docstring)."""
    return bool(params) and getattr(params, "invweight0", "model") == "per_world_mass"


def iw_mass_targets(m, params, com_body):
    """[(body, mass word)] of invweight0="per_world_mass": the targets of iw_targets (the torso fields' body: com_body)
    with a mass word; ValueError where a target is not a free-floating single body (module docstring)."""
    import mujoco
    cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if isinstance(com_body, str) else (
        -1 if com_body is None else int(com_body))
    out = []
    for b, om, _, _ in iw_targets(m, params, None):
        b = cb if b == -1 else b
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) if b >= 0 else None
        ja = int(m.body_jntadr[b]) if b >= 1 else -1
        ok = (b >= 1 and int(m.body_parentid[b]) == 0 and int(m.body_jntnum[b]) == 1
              and int(m.jnt_type[ja]) == mujoco.mjtJoint.mjJNT_FREE
              and not any(int(m.body_parentid[k]) == b for k in range(1, m.nbody))
              and not np.any(m.dof_armature[m.jnt_dofadr[ja]:m.jnt_dofadr[ja] + 6]))
        if not ok:
            raise ValueError(f"PhysicsParams invweight0='per_world_mass': body {name!r} (a parameter target) is not a "
                             "free-floating single body (free joint, parent the world, no child bodies, zero armature); "
                             "use invweight0='per_world'")
        if om >= 0:
            out.append((b, om))
    if not out:
        raise ValueError("PhysicsParams invweight0='per_world_mass': no per-world mass (torso_mass or body_inertial)")
    return out


def active(params):
    return inertial_active(params) or sole_active(params) or iw_active(params)


def inertial_ids(m, params):
    """The model ids of PhysicsParams.inertial_bodies (ValueError where one is not a moving body)."""
    import mujoco
    out = []
    for b in params.inertial_bodies:
        bid = b if isinstance(b, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if not 1 <= bid < m.nbody:
            raise ValueError(f"PhysicsParams inertial_bodies: {b!r} is not a moving body of the model")
        out.append(int(bid))
    if len(set(out)) != len(out):
        raise ValueError(f"PhysicsParams inertial_bodies {params.inertial_bodies}: a body more than once")
    return out


def sole_ids(m, params, foot_pairs):
    """The sole geoms' model ids: PhysicsParams.sole_geoms, else the geoms on moving bodies of the foot pairs (ValueError
    where one is not a collision geom on a moving body, or there is none)."""
    import mujoco
    from nablaengine.forest_engine import step
    cg = set(step.collision_geoms(m))
    if params.sole_geoms:
        out = []
        for g in params.sole_geoms:
            gid = g if isinstance(g, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if not 0 <= gid < m.ngeom:
                raise ValueError(f"PhysicsParams sole_geoms: no geom {g!r}")
            out.append(int(gid))
    else:
        out = sorted({int(g) for p in foot_pairs for g in (m.pair_geom1[p], m.pair_geom2[p])
                      if int(m.geom_bodyid[g]) != 0})
        if not out:
            raise ValueError("PhysicsParams sole_thickness: no sole geoms (name them with PhysicsParams(sole_geoms=...) "
                             "or pass the foot pairs as init(foot_pairs=...))")
    for g in out:
        if g not in cg:
            raise ValueError(f"PhysicsParams sole_geoms: geom {g} is in no contact pair")
        if int(m.geom_bodyid[g]) == 0:
            raise ValueError(f"PhysicsParams sole_geoms: geom {g} is a world geom")
    if len(set(out)) != len(out):
        raise ValueError(f"PhysicsParams sole_geoms {params.sole_geoms}: a geom more than once")
    return out


def check(m, params, foot_pairs, com_body, terrain=None, surrogate=False):
    """ValueError where these options do not apply to forest model m (surrogate: a contact_surrogate build)."""
    import mujoco
    if not active(params):
        return
    if inertial_active(params):
        ids = inertial_ids(m, params)
        torso = "torso_mass" in params.fields or "torso_inertia" in params.fields
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if com_body else -1
        if torso and cb in ids:
            raise ValueError(f"PhysicsParams body_inertial: body {com_body!r} is also the torso fields' body (init's "
                             "com_body with torso_mass / torso_inertia); give it in one of them")
    if sole_active(params):
        sole_ids(m, params, foot_pairs)
        if terrain is not None:
            raise ValueError("PhysicsParams sole_thickness: not in a terrain build yet")
    if iw_active(params) and surrogate:
        raise ValueError("PhysicsParams invweight0='per_world' with contact_surrogate: not supported (the invweight0 "
                         "derivative takes the exact rows' active set, the surrogates relax it)")
    if iw_mass(params):
        if "dof_armature" in params.fields:
            raise ValueError("PhysicsParams invweight0='per_world_mass': not with dof_armature (use 'per_world')")
        iw_mass_targets(m, params, com_body)
    if iw_active(params):
        from nablaengine.forest_engine.features import equality, tendon
        from nablaengine.model import invweight
        if m.nbody > 64:
            raise ValueError("PhysicsParams invweight0='per_world': at most 64 bodies (its subtree sets are 64-bit "
                             "masks)")
        if m.neq:
            raise ValueError("PhysicsParams invweight0='per_world': not with equality constraints (their inverse "
                             "weights stay the model's)")
        # frictionloss rows on a tree without a per-world mass keep the model's invweight0 in every world (the
        # inverse weights of a kinematic tree depend on that tree's bodies only), so only those on such a tree are
        # refused: e.g. a robot hand with joint friction next to a free object of per-world mass builds
        floss = np.nonzero(m.dof_frictionloss > 0)[0]
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if isinstance(com_body, str) else (
            -1 if com_body is None else int(com_body))
        roots = {int(m.body_rootid[cb if b == -1 else b]) for b, _, _, _ in iw_targets(m, params, None)
                 if (cb if b == -1 else b) >= 1}
        if "dof_armature" in params.fields:
            roots |= {int(m.body_rootid[m.dof_bodyid[d]]) for d in range(m.nv)}
        if any(int(m.body_rootid[m.dof_bodyid[d]]) in roots for d in floss):
            raise ValueError("PhysicsParams invweight0='per_world': not with frictionloss (its rows' invweight0 path "
                             "has no gradient yet)")
        if any(m.tendon_limited):
            raise ValueError("PhysicsParams invweight0='per_world': not with limited tendons (tendon_invweight0)")
        tab = invweight.table(m, step_geoms(m))
        if tab is not None:
            # per-geom values (fused bodies) stay the model's; refused only where such a geom is on a tree with a
            # per-world mass (its value would then change per world); other geoms read their body's (per world)
            sg = np.asarray(step_geoms(m), int)
            fused = sg[np.asarray(tab[:len(sg)]) >= 0]
            if any(int(m.body_rootid[m.geom_bodyid[g]]) in roots for g in fused):
                raise ValueError("PhysicsParams invweight0='per_world': not with per-geom inverse weights "
                                 "(nablaengine.model.invweight) on a tree with a per-world mass")
        del equality, tendon


def step_geoms(m):
    from nablaengine.forest_engine import step
    return step.collision_geoms(m)


def resolve(m, params, foot_pairs):
    """params with sole_geoms as the sole geoms' model ids (sole_ids()); params itself without sole_thickness."""
    if not sole_active(params):
        return params
    import dataclasses
    return dataclasses.replace(params, sole_geoms=tuple(sole_ids(m, params, foot_pairs)))


def defines(m, params, foot_pairs=()):
    """#defines of a build with these options (prepended to the engine's text; empty without)."""
    if not active(params):
        return ""
    lay = params.layout(m.nv)
    out = ""
    if inertial_active(params):
        ids = inertial_ids(m, params)
        slot = "".join(f"(b) == {b} ? {k} : " for k, b in enumerate(ids)) + "-1"
        out += (f"#define NIB {len(ids)}  // the per-world inertial bodies (forest_engine.body_params)\n"
                f"#define PW_INERTIAL {lay[INERTIAL][0]}  // their words in the world's parameters\n"
                f"#define CIPW (7 + 7 * NIB)  // the state's com array: COM offset, torso, the bodies' inertials\n"
                f"#define IB_SLOT(b) ({slot})  // body -> its inertial slot, -1 none\n")
        if "torso_mass" not in lay and "torso_inertia" not in lay:
            out += "#define PW_TMASS -1\n#define PW_TINERT -1\n"
    if sole_active(params):
        from nablaengine.forest_engine import step
        cg = step.collision_geoms(m)
        ids = [cg.index(g) for g in sole_ids(m, params, foot_pairs)]
        slot = "".join(f"(g) == {g} ? {k} : " for k, g in enumerate(ids)) + "-1"
        n = ", ".join(f"{x!r}f" for x in [float(np.float32(v)) for v in params.sole_normal] * len(ids))
        out += (f"#define PW_SOLE {lay[SOLE][0]}  // the sole thickness (forest_engine.body_params)\n"
                f"#define SOLE_SLOT(g) ({slot})  // engine geom -> its sole slot, -1 none\n"
                f"__device__ const float c_sole_n[{3 * len(ids)}] = {{{n}}};  // the soles' normals (body frame)\n")
    return out


BODY_IPOS_TORSO = r"""__device__ __forceinline__ void body_ipos(int b, const float* com, float* out) {  // (world_params: out[7], com[7])
  for (int k = 0; k < 3; k++) out[k] = c_ipos[3 * b + k] + (b == (int)c_misc[1] ? com[k] : 0.f);
  out[3] = b == (int)c_misc[1] ? com[3] : c_mass[b];  // mass
  for (int k = 0; k < 3; k++) out[4 + k] = b == (int)c_misc[1] ? com[4 + k] : c_inert[3 * b + k];  // principal moments
}
"""
BODY_IPOS_INERTIAL = r"""__device__ __forceinline__ void body_ipos(int b, const float* com, float* out) {  // (world_params: out[7], com[CIPW])
  for (int k = 0; k < 3; k++) out[k] = c_ipos[3 * b + k] + (b == (int)c_misc[1] ? com[k] : 0.f);
  out[3] = b == (int)c_misc[1] ? com[3] : c_mass[b];  // mass
  for (int k = 0; k < 3; k++) out[4 + k] = b == (int)c_misc[1] ? com[4 + k] : c_inert[3 * b + k];  // principal moments
  const int j = IB_SLOT(b);  // (body_params: a per-world inertial body: mass, moments, COM offset)
  if (j >= 0) {
    const float* x = com + 7 + 7 * j;
    out[3] = x[0];
    for (int k = 0; k < 3; k++) { out[4 + k] = x[1 + k]; out[k] = out[k] + x[4 + k]; }
  }
}
"""
TORSO_PARAM_GUARD = ("  const int b = (int)c_misc[1];\n  if (k == 0) return PW_TMASS",
                     "  const int b = (int)c_misc[1];\n  if (b < 1) return 0.f;  // (body_params: no torso body)\n"
                     "  if (k == 0) return PW_TMASS")
TORSO_LOAD_LINE = ("  if (lane < 4) s.com[3 + lane] = torso_param(com + (size_t)w * COM_STRIDE + PW_OFF, lane);  "
                   "// (world_params)\n")
INERTIAL_LOAD_LINE = ("  for (int i = lane; i < 7 * NIB; i += 32) s.com[7 + i] = com[(size_t)w * COM_STRIDE + PW_OFF + "
                      "PW_INERTIAL + i];  // (body_params)\n")
COM_VJP = _cu.section("body_params.cuh", "com_vjp")
TORSO_GRAD_TAIL = ("      if (PW_TINERT >= 0) for (int k = 0; k < 3; k++) s.gpw[(PW_TINERT >= 0 ? PW_TINERT : 0) + k] -= dI[k];\n"
                   "    }\n")
INERTIAL_GRAD = r"""    if (IB_SLOT(b) >= 0) {  // a per-world inertial body's values: -d psi (body_params)
      float dm, dI[3], dc[3];
      torso_param_vjp(b, s.Q[b], ip, s.W[b], s.AL[b], s.A[b], s.AL2[b], s.A2[b], s.Wl[b], s.Vl[b], s.Wy[b], s.Vy[b],
                      &dm, dI);
      inertial_com_vjp(b, s.Q[b], ip, s.W[b], s.AL[b], s.A[b], s.AL2[b], s.A2[b], s.Wl[b], s.Vl[b], s.Wy[b], s.Vy[b],
                       dc);
      float* gi = s.gpw + PW_INERTIAL + 7 * IB_SLOT(b);
      gi[0] -= dm;
      for (int k = 0; k < 3; k++) { gi[1 + k] -= dI[k]; gi[4 + k] -= dc[k]; }
    }
"""


_sub = _patch.sub


def inertial(src, part):
    """The body_inertial edits of the engine / host / kinematics text after world_params' torso edits."""
    if part == "host":
        return _sub(src, TORSO_LOAD_LINE, TORSO_LOAD_LINE + INERTIAL_LOAD_LINE, 3, "the host's torso loads")
    if part == "kinematics":
        src = _sub(src, "float qpos[NQ], qvel[NV], com[7];", "float qpos[NQ], qvel[NV], com[CIPW];", 2)
        return _sub(src, TORSO_LOAD_LINE, TORSO_LOAD_LINE + INERTIAL_LOAD_LINE, 1, "the kinematics' torso loads")
    src = _sub(src, "  float com[7], fric;", "  float com[CIPW], fric;", 3)
    src = _sub(src, BODY_IPOS_TORSO, BODY_IPOS_INERTIAL)
    src = _sub(src, *TORSO_PARAM_GUARD)
    src = _sub(src, TORSO_LOAD_LINE, TORSO_LOAD_LINE + INERTIAL_LOAD_LINE, 1, "the adjoint's torso load")
    src = _sub(src, "__device__ void body_local_vjp(", COM_VJP + "__device__ void body_local_vjp(")
    return _sub(src, TORSO_GRAD_TAIL, TORSO_GRAD_TAIL + INERTIAL_GRAD)


SOLE_DEVICE = r"""
// body_params: a geom's pose with the world's sole thickness th: a sole geom (SOLE_SLOT) at geom_pos + th n (body frame)
__device__ __forceinline__ void geom_pose_sole(int g, const float* Qb, const float* Xb, float* gx, float* gq, float th) {
  const int k = SOLE_SLOT(g);
  if (k < 0) { geom_pose(g, Qb, Xb, gx, gq); return; }
  float p[3], t[3];
  for (int i = 0; i < 3; i++) p[i] = RFMA(th, c_sole_n[3 * k + i], c_gpos[3 * g + i]);
  qrot_rn(Qb, p, t);
  for (int i = 0; i < 3; i++) gx[i] = RADD(Xb[i], t[i]);
  qmul_rn(Qb, c_gquat + 4 * g, gq);
}
"""
SOLE_POSE = ("    geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);\n",
             "    geom_pose_sole(g, s.Q[b], s.X[b], s.gx[g], s.gq[g], s.pw[PW_SOLE]);  // (body_params)\n")
SOLE_VJP_DEVICE = r"""
// body_params: a contact's geom-position cotangent xbar on geom g of body b into the sole thickness's (this lane's sum)
__device__ __forceinline__ void sole_vjp(Adj& s, int g, int b, const float* xbar) {
  const int k = SOLE_SLOT(g);
  if (k < 0) return;
  float n[3];
  qrot(s.Q[b], c_sole_n + 3 * k, n);
  s.sole_acc[threadIdx.x & 31] += dot3(xbar, n);
}
"""
SOLE_GTB = (("if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);",
             "if (b1) { geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3); sole_vjp(s, g1, b1, gb); }"),
            ("geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);",
             "geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9); sole_vjp(s, g2, b2, gb + 6);"))
SOLE_ADJ_STATE = ("  float gpw[NPARAM + 1];",
                  "  float sole_acc[32];  // the sole thickness's cotangent per contact lane (body_params)\n"
                  "  float gpw[NPARAM + 1];")
SOLE_ADJ_ZERO = ("  for (int i = lane; i <= NPARAM; i += 32) s.gpw[i] = 0.f;  // (world_params)\n",
                 "  for (int i = lane; i <= NPARAM; i += 32) s.gpw[i] = 0.f;  // (world_params)\n"
                 "  s.sole_acc[lane] = 0.f;  // (body_params)\n")
SOLE_ADJ_OUT = ("  __syncwarp();\n  for (int i = lane; i <= NPARAM; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + NU + i] = s.gpw[i];\n",
                "  __syncwarp();\n"
                "  if (lane == 0) {  // the sole thickness's cotangent: -sum of the lanes' P terms, in lane order (body_params)\n"
                "    float t = 0.f;\n"
                "    for (int l = 0; l < 32; l++) t += s.sole_acc[l];\n"
                "    s.gpw[PW_SOLE] -= t;\n"
                "  }\n"
                "  __syncwarp();\n"
                "  for (int i = lane; i <= NPARAM; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + NU + i] = s.gpw[i];\n")

def sole(src):
    """The sole_thickness edits of the final engine text."""
    src = _sub(src, "// world poses of the collision geoms (position, rotation quaternion) from the body poses\n",
               SOLE_DEVICE + "// world poses of the collision geoms (position, rotation quaternion) from the body poses\n")
    n = 3 if "void cyp_pre(" in src else 2  # (contact_coop's cy_pool pre pass poses the geoms as well)
    src = _sub(src, *SOLE_POSE, n, "the geom poses (forward, adjoint, cy_pool's pre pass)")
    n = src.count(SOLE_GTB[0][0])
    if n < 1 or src.count(SOLE_GTB[1][0]) != n:
        raise RuntimeError("body_params: the contact VJP's geom_to_body_vjp calls not found in pairs")
    for a, b in SOLE_GTB:
        src = src.replace(a, b)
    i = src.find("__device__ __forceinline__ float adj_contact_one(")
    if i < 0:
        raise RuntimeError("body_params: adj_contact_one not found")
    src = src[:i] + SOLE_VJP_DEVICE.lstrip("\n") + "\n" + src[i:]
    src = _sub(src, *SOLE_ADJ_STATE)
    src = _sub(src, *SOLE_ADJ_ZERO)
    return _sub(src, *SOLE_ADJ_OUT)


def iw_tables(m):
    """qpos0's kinematics and the dof structure for iw0_world (float64 / int arrays)."""
    import mujoco
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    nv, nb = m.nv, m.nbody
    cdof = np.zeros((nv, 6))
    for j in range(m.njnt):
        b, a, t = int(m.jnt_bodyid[j]), int(m.jnt_dofadr[j]), int(m.jnt_type[j])
        if t == int(mujoco.mjtJoint.mjJNT_FREE):
            for k in range(3):
                cdof[a + k, 3 + k] = 1.0
                w = d.xmat[b].reshape(3, 3)[:, k]
                cdof[a + 3 + k, :3] = w
                cdof[a + 3 + k, 3:] = np.cross(d.xpos[b], w)
        elif t == int(mujoco.mjtJoint.mjJNT_HINGE):
            cdof[a, :3] = d.xaxis[j]
            cdof[a, 3:] = np.cross(d.xanchor[j], d.xaxis[j])
        elif t == int(mujoco.mjtJoint.mjJNT_SLIDE):
            cdof[a, 3:] = d.xaxis[j]
        else:
            raise ValueError("invweight0='per_world': ball joints are not supported")
    par = m.dof_parentid.astype(int)
    chains = []
    for i in range(nv):
        c, k = [], i
        while k >= 0:
            c.append(k)
            k = int(par[k])
        chains.append(c)
    maxdep = max(len(c) for c in chains)
    chain = np.zeros((nv, maxdep), int)
    for i, c in enumerate(chains):
        chain[i, :len(c)] = c
    dd = np.array([len(c) - 1 for c in chains])
    blast = np.zeros(nb, int)
    for b in range(1, nb):
        assert m.body_dofnum[b] >= 1, "invweight0='per_world': every moving body has a joint (the forest engine's)"
        blast[b] = int(m.body_dofadr[b] + m.body_dofnum[b] - 1)
    sub = np.zeros(nb, np.uint64)
    for c in range(1, nb):
        k = c
        while k >= 1:
            sub[k] |= np.uint64(1) << np.uint64(c)
            k = int(m.body_parentid[k])
    tasks = []
    for j in range(m.njnt):
        a, t = int(m.jnt_dofadr[j]), int(m.jnt_type[j])
        if t == int(mujoco.mjtJoint.mjJNT_FREE):
            tasks += [(a + 2, a, 3, a, 3), (a + 5, a + 3, 3, a + 3, 3)]
        else:
            tasks.append((a, a, 1, a, 1))
    return dict(xpos=d.xpos.copy(), xmat=d.xmat.copy(), ximat=d.ximat.copy(), cdof=cdof, dbody=m.dof_bodyid.astype(int),
                mass=m.body_mass.copy(), inert=m.body_inertia.copy(), ipos=m.body_ipos.copy(), arm=m.dof_armature.copy(),
                chain=chain, dd=dd, maxdep=maxdep, blast=blast, sub=sub, tasks=np.array(tasks, int))


def _dtab(name, x):
    v = np.asarray(x, np.float64).ravel()
    return f"__device__ const double {name}[{max(v.size, 1)}] = {{{', '.join(repr(float(t)) for t in v) or '0.0'}}};\n"


def _itab(name, x, kind="int"):
    v = np.asarray(x).ravel()
    suf = "ull" if kind == "unsigned long long" else ""
    return f"__device__ const {kind} {name}[{max(v.size, 1)}] = {{{', '.join(f'{int(t)}{suf}' for t in v) or '0'}}};\n"


def iw_header(m):
    """The constants and #defines of iw0_world."""
    t = iw_tables(m)
    return ("// invweight0 per world (forest_engine.body_params): qpos0's kinematics, the model's inertials (double) and\n"
            "// the dof chains\n"
            f"#define IW_MAXDEP {t['maxdep']}\n#define IW_NTD {len(t['tasks'])}\n"
            "#define IW_NH ((NV + 31) / 32)\n#define IW_NBH ((NB + 31) / 32)\n"
            "#ifdef NIB\n#define IW_INR (PW_OFF + PW_INERTIAL)\n#else\n#define IW_INR 0\n#endif\n"
            + _dtab("c_iw_mass", t["mass"]) + _dtab("c_iw_inert", t["inert"]) + _dtab("c_iw_ipos", t["ipos"])
            + _dtab("c_iw_arm", t["arm"]) + _dtab("c_iw_xpos", t["xpos"]) + _dtab("c_iw_xmat", t["xmat"]) + _dtab("c_iw_ximat", t["ximat"])
            + _dtab("c_iw_cdof", t["cdof"]) + _itab("c_iw_dbody", t["dbody"]) + _itab("c_iw_chain", t["chain"])
            + _itab("c_iw_dd", t["dd"]) + _itab("c_iw_blast", t["blast"])
            + _itab("c_iw_sub", t["sub"], "unsigned long long") + _itab("c_iw_task", t["tasks"])
            + "__shared__ float dk_biw[NB], dk_diw[NV];  // the world's body / dof inverse weights (iw0_world)\n")


def iw_header_mass(m, params):
    """The constants and #defines of the light iw0_world / iw0_grad (invweight0="per_world_mass")."""
    t = [(b, om) for b, om, _, _ in iw_targets(m, params, None) if om >= 0]
    return ("// invweight0 per world, 1 / m of free-floating bodies (forest_engine.body_params: per_world_mass)\n"
            "#define IW_MAXDEP 1\n#define IWM_N " + str(len(t)) + "\n"
            "#ifdef NIB\n#define IW_INR (PW_OFF + PW_INERTIAL)\n#else\n#define IW_INR 0\n#endif\n"
            + _dtab("c_iw_mass", np.asarray(m.body_mass, np.float64))
            + _itab("c_iwm_b", [x for bt in t for x in bt])
            + "__shared__ float dk_biw[NB], dk_diw[NV];  // the world's body / dof inverse weights (iw0_world)\n")


IW_DEVICE_MASS = _cu.section("body_params.cuh", "iw_mass")
IW_GRAD_DEVICE_MASS = r"""
// body_params: per_world_mass's cotangents: d (1 / m) / d m = -1 / m^2 on each target's mass word (Adj.giw: dL / d iw)
__device__ __noinline__ void iw0_grad(Adj& s, int lane) {
  __syncwarp();
  if (lane == 0)
    for (int j = 0; j < IWM_N; j++) {
      const int b = c_iwm_b[2 * j] >= 0 ? c_iwm_b[2 * j] : (int)c_misc[1];
      const double m = iw0_mass(b, s.com + 7, s.pw);
      s.gpw[c_iwm_b[2 * j + 1]] += (float)(-(double)s.giw[b] / (m * m));
    }
  __syncwarp();
}
"""
IW_DEVICE = _cu.section("body_params.cuh", "iw")
IW_GRAD_DEVICE = _cu.section("body_params.cuh", "iw_grad")
IW_CONTACT_DEVICE = _cu.section("body_params.cuh", "iw_contact")
IW_CONTACT_ELL_DEVICE = _cu.section("body_params.cuh", "iw_contact_ell")
IW_CONTACT_CALL = ("  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
                   "  if (zone) {  // dL / d (iw_b1 + iw_b2) of this contact (body_params)\n"
                   "    s.iwg[threadIdx.x & 31] = contact_iw_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, Ov, Oa, Ol,\n"
                   "                                             dim == 4 ? IW_MUS(pair) : 0.f) / RADD(dk_biw[b1], dk_biw[b2]);\n"
                   "    s.iwp[threadIdx.x & 31] = pair;\n"
                   "  }\n"
                   "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n")
IW_BATCH = ("    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n",
            "    __syncwarp();  // the batch's invweight0 cotangents onto the pairs' bodies, in lane order (body_params)\n"
            "    if (lane == 0)\n"
            "      for (int l = 0; l < 32; l++)\n"
            "        if (s.iwg[l] != 0.f) {\n"
            "          const int pr = s.iwp[l];\n"
            "          s.giw[c_gbody[PG1(pr)]] += s.iwg[l];\n"
            "          s.giw[c_gbody[PG2(pr)]] += s.iwg[l];\n"
            "        }\n"
            "    __syncwarp();\n"
            "    s.iwg[lane] = 0.f;\n"
            "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n")
IW_LIMIT = ("        s.Pq[i] += pq;\n        s.Pv[i] += pv;\n",
            "        s.Pq[i] += pq;\n        s.Pv[i] += pv;\n"
            "        if (D < 1e15f)  // dL / d dof_invweight0 (body_params)\n"
            "          s.gdiw[i] += sg * s.lam[i] * (sg * s.a[i] + k * imp * pos + b * (sg * s.v[i])) * D / dk_diw[i];\n")
IW_ADJ_STATE = ("  float gpw[NPARAM + 1];",
                "  double iwsh[NV * IW_MAXDEP];  // the invweight0 factor's rows (iw0_world / iw0_grad, body_params)\n"
                "  float giw[NB], gdiw[NV], iwg[32];  // dL / d invweight0 per body / dof; a batch's per contact lane\n"
                "  int iwp[32];  // (body_params)\n  float gpw[NPARAM + 1];")
IW_ADJ_ZERO = ("  for (int i = lane; i <= NPARAM; i += 32) s.gpw[i] = 0.f;  // (world_params)\n",
               "  for (int i = lane; i <= NPARAM; i += 32) s.gpw[i] = 0.f;  // (world_params)\n"
               "  for (int i = lane; i < NB; i += 32) s.giw[i] = 0.f;  // (body_params)\n"
               "  for (int i = lane; i < NV; i += 32) s.gdiw[i] = 0.f;\n"
               "  s.iwg[lane] = 0.f;\n")
IW_ADJ_OUT = ("  for (int i = lane; i <= NPARAM; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + NU + i] = s.gpw[i];\n",
              "  iw0_grad(s, lane);  // (body_params: the invweight0 path's cotangents)\n"
              "  for (int i = lane; i <= NPARAM; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + NU + i] = s.gpw[i];\n")


def iw_targets(m, params, com_body_fields):
    """[(body, mass word, moments word, COM word)] of the invweight0 gradient's targets (-1: none; body -1: the torso
    fields' body)."""
    lay = params.layout(m.nv)
    out = []
    if "torso_mass" in lay or "torso_inertia" in lay:
        out.append((-1, lay["torso_mass"][0] if "torso_mass" in lay else -1,
                    lay["torso_inertia"][0] if "torso_inertia" in lay else -1, -1))
    if INERTIAL in lay:
        o = lay[INERTIAL][0]
        out += [(b, o + 7 * k, o + 7 * k + 1, o + 7 * k + 4) for k, b in enumerate(inertial_ids(m, params))]
    return out


def iw_grad(src, m, params):
    """The invweight0 gradient's edits of the final engine text (after iw()); per_world_mass: its light iw0_grad."""
    import mujoco
    from nablaengine.model import invweight
    tg = iw_targets(m, params, None)
    tors = "foot_torsional" in params.fields
    ell = int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    has_ginvw = invweight.table(m, step_geoms(m)) is not None
    head = (f"#define IW_NTG {max(len(tg), 1)}  // the invweight0 gradient's target bodies (body_params)\n"
            + _itab("c_iw_tg", [x for t in (tg or [(0, -1, -1, -1)]) for x in t])
            + ("#define IW_MUS(p) (PFOOT(p) ? s.musw : PMUS(p))\n" if tors else
               "#define IW_MUS(p) (PMUS(p))\n"))
    src = _sub(src, "template <int PHASE = 0, class S>\n__device__ void substep_pre(",
               head + "template <int PHASE = 0, class S>\n__device__ void substep_pre(")
    cdev = IW_CONTACT_ELL_DEVICE if ell else IW_CONTACT_DEVICE
    src = _sub(src, "__device__ __forceinline__ float adj_contact_one(",
               cdev.lstrip("\n") + "\n__device__ __forceinline__ float adj_contact_one(")
    call_new = IW_CONTACT_CALL[1]
    batch_new = IW_BATCH[1]
    if has_ginvw:
        call_new = call_new.replace(
            "RADD(dk_biw[b1], dk_biw[b2])",
            "RADD((c_ginvw[g1] >= 0.f ? c_ginvw[g1] : dk_biw[b1]), (c_ginvw[g2] >= 0.f ? c_ginvw[g2] : dk_biw[b2]))")
        batch_new = batch_new.replace(
            "          s.giw[c_gbody[PG1(pr)]] += s.iwg[l];\n"
            "          s.giw[c_gbody[PG2(pr)]] += s.iwg[l];\n",
            "          if (c_ginvw[PG1(pr)] < 0.f) s.giw[c_gbody[PG1(pr)]] += s.iwg[l];\n"
            "          if (c_ginvw[PG2(pr)] < 0.f) s.giw[c_gbody[PG2(pr)]] += s.iwg[l];\n")
    src = _sub(src, IW_CONTACT_CALL[0], call_new)
    src = _sub(src, IW_BATCH[0], batch_new)
    src = _sub(src, *IW_LIMIT)
    src = _sub(src, *IW_ADJ_STATE)
    src = _sub(src, *IW_ADJ_ZERO)
    dev = IW_GRAD_DEVICE_MASS if iw_mass(params) else IW_GRAD_DEVICE
    src = _sub(src, "__global__ void k_adjoint(", dev.lstrip("\n") + "\n__global__ void k_adjoint(")
    return _sub(src, *IW_ADJ_OUT)


IW_SUBSTEP = ("  __syncwarp();\n  int nit = 0;\n  for (int k = 0; k < nsub; k++) {\n",
              "  __syncwarp();\n  iw0_world(s.com, s.com + 7, s.pw, lane, dk_biw, dk_diw, nullptr);  // (body_params)\n  int nit = 0;\n"
              "  for (int k = 0; k < nsub; k++) {\n")
IW_PRE = ("  __syncwarp();\n#if CV_DEFER\n  {  // the contacts of k_pre_a and k_ccd\n",
          "  for (int i = lane; i < NB; i += 32) dk_biw[i] = g.iwb[i];  // the world's inverse weights (body_params: k_iw)\n"
          "  for (int i = lane; i < NV; i += 32) dk_diw[i] = g.iwd[i];\n"
          "  __syncwarp();\n#if CV_DEFER\n  {  // the contacts of k_pre_a and k_ccd\n")
IW_KERNEL = ("static inline size_t dk_order_bytes(int nw) {",
             "__global__ void __launch_bounds__(128) k_iw(int nw, const float* com, Hand* work) {  // (body_params)\n"
             "  const int lane = threadIdx.x & 31, w = blockIdx.x * 4 + (threadIdx.x >> 5);\n"
             "  if (w >= nw) return;  // (a whole warp)\n"
             "  __shared__ double sh[4][NV * IW_MAXDEP];  // the warps' factor rows\n"
             "  const float* row = com + (size_t)w * COM_STRIDE;\n"
             "  iw0_world(row, row + IW_INR, row + PW_OFF, lane, work[w].iwb, work[w].iwd, sh[threadIdx.x >> 5]);\n"
             "}\n"
             "static inline size_t dk_order_bytes(int nw) {")
IW_LAUNCH = ("  for (int k = 0; k < nsub; k++) {\n#if CV_DEFER\n    if (dk_split_only != 2) {",
             "  if (dk_split_only != 2) k_iw<<<(nw + 3) / 4, 128, 0, st>>>(nw, com, hand);  // (body_params)\n"
             "  for (int k = 0; k < nsub; k++) {\n#if CV_DEFER\n    if (dk_split_only != 2) {")
IW_ADJ = ("  __syncwarp();\n  APROF(APROF_IO);\n  for (int k = nsub - 1; k >= 0; k--) {\n",
          "  __syncwarp();\n  iw0_world(s.com, s.com + 7, s.pw, lane, dk_biw, dk_diw, s.iwsh);  // (body_params)\n  APROF(APROF_IO);\n"
          "  for (int k = nsub - 1; k >= 0; k--) {\n")
IW_HAND = ("struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n",
           "struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n"
           "  float iwb[NB], iwd[NV];  // the world's inverse weights (body_params: invweight0 per world)\n")
IW_DECL = "DKC float c_binvw[NB], c_dinvw[NV],"


def iw(src, m, params=None):
    """The per-world invweight0 edits of the final engine text: the constants, iw0_world, the reads, k_adjoint's call,
    struct Hand's copy (per_world_mass: its light constants and iw0_world)."""
    if src.count(IW_DECL) != 1:
        raise RuntimeError("body_params: c_binvw / c_dinvw's declaration not found")
    i = src.index(IW_DECL)
    rest = src[i + len(IW_DECL):]
    n = rest.count("c_binvw[") + rest.count("c_dinvw[")
    if n < 2:
        raise RuntimeError(f"body_params: {n} inverse-weight reads")
    rest = rest.replace("c_binvw[", "dk_biw[").replace("c_dinvw[", "dk_diw[")
    src = src[:i + len(IW_DECL)] + rest
    j = src.index("\n", src.index(";", src.index(IW_DECL))) + 1
    mass = iw_mass(params)
    src = src[:j] + (iw_header_mass(m, params) if mass else iw_header(m)) + src[j:]
    src = _sub(src, "template <int PHASE = 0, class S>\n__device__ void substep_pre(",
               (IW_DEVICE_MASS if mass else IW_DEVICE).lstrip("\n") + "\ntemplate <int PHASE = 0, class S>\n__device__ void substep_pre(")
    src = _sub(src, *IW_HAND)
    return _sub(src, *IW_ADJ)


def iw_host(src):
    src = _sub(_sub(src, *IW_SUBSTEP), *IW_PRE)
    if src.count(IW_LAUNCH[0]) == 1:
        src = _sub(_sub(src, *IW_KERNEL), *IW_LAUNCH)
    else:
        src = _sub(_sub(src, *IW_KERNEL), IW_LAUNCH[0].replace("\n#if CV_DEFER\n    if (dk_split_only != 2) {", "\n"),
                   IW_LAUNCH[1].replace("\n#if CV_DEFER\n    if (dk_split_only != 2) {", "\n"))
    return hoist_host(src)


def engine(src, m, params, foot_pairs=()):
    """The final engine text's edits (adjoint.cuda_source, after world_forces): sole_thickness, invweight0; the
    defines. Unchanged without these options (body_inertial's edits come with world_params' torso edits)."""
    if not active(params):
        return src
    if sole_active(params):
        src = sole(src)
    if iw_active(params):
        src = hoist_engine(iw_grad(iw(src, m, params), m, params), m, params)
    return defines(m, params, foot_pairs) + src


# ---- per_world / per_world_mass: the inverse weights out of the per-step path (DK_IW_HOIST, always since 21 Dec) ------
# - k_iw keeps each world's values in a device cache (g_iwc, by world index up to IWC_CAP) keyed by the world's whole com
#   row (bitwise): it runs iw0_world only when the row changed (a reset with another object), else it copies.
# - k_iw writes the values into the first substep's tape record (OFF_IW, NB + NV words): k_adjoint loads them there
#   in place of its own iw0_world at qpos0 (the same function of the same row: the same bits).
# - k_adjoint skips iw0_grad (the invweight0 path's parameter cotangents) when its caller says the parameter
#   cotangents are not wanted: jax_ffi's step VJP passes that flag in bit 16 of the substeps attribute when com is not
#   perturbed (custom_vjp symbolic zeros); every other output is unchanged, and with com perturbed nothing changes.


def hoist_active(params):
    return iw_active(params)


def iw_tape_words(m, params):
    """Words each tape record gets with DK_IW_HOIST (NB + NV, padded to the record alignment; else 0)."""
    if not hoist_active(params):
        return 0
    from nablaengine.forest_engine import tape
    return -(-(int(m.nbody) + int(m.nv)) // tape.ALIGN) * tape.ALIGN


IWH_LOAD_DEVICE = r"""
// body_params (DK_IW_HOIST): the world's inverse weights from the first record of the call (k_iw's)
__device__ __forceinline__ void iw_load(const float* rec0, int lane, float* biw, float* diw) {
  __syncwarp();
  for (int i = lane; i < NB; i += 32) biw[i] = __ldcs(rec0 + OFF_IW + i);
  for (int i = lane; i < NV; i += 32) diw[i] = __ldcs(rec0 + OFF_IW + NB + i);
  __syncwarp();
}
"""
IWH_ADJ_CALL = "iw0_world(s.com, s.com + 7, s.pw, lane, dk_biw, dk_diw, s.iwsh);"
IWH_ADJ_NEW = "iw_load(tape + (size_t)w * nsub * REC_WORDS, lane, dk_biw, dk_diw);  /* (DK_IW_HOIST) */"
IWH_ADJ_TOP = "  if (w >= nw) return;\n#ifdef DK_PROFILE\n  if (lane < NAPROF) s.aprof[lane] = 0;\n"
IWH_ADJ_TOP_NEW = ("  if (w >= nw) return;\n" + "  const int iw_nopg = (nsub >> 16) & 1;  // (body_params DK_IW_HOIST: no parameter "
                   "cotangents wanted)\n  nsub &= 0xFFFF;\n" + IWH_ADJ_TOP[len("  if (w >= nw) return;\n"):])
IWH_GRAD = "  iw0_grad(s, lane);  // (body_params: the invweight0 path's cotangents)\n"
IWH_GRAD_NEW = ("  if (!iw_nopg) iw0_grad(s, lane);  // (body_params: the invweight0 path's cotangents; DK_IW_HOIST: "
                "skipped when unused)\n")


def hoist_engine(src, m, params):
    """DK_IW_HOIST's edits of the final engine text (after iw / iw_grad)."""
    import re
    mt = re.search(r"^#define REC_WORDS (\d+)", src, re.M)
    if mt is None or len(re.findall(r"^#define REC_WORDS ", src, re.M)) != 1:
        raise RuntimeError("body_params (DK_IW_HOIST): the tape's REC_WORDS")
    src = re.sub(r"REC_WORDS - (OFF_\w+)", r"OFF_IW - \1", src)
    old, w = int(mt.group(1)), iw_tape_words(m, params)
    src = src.replace(mt.group(0), f"#define OFF_IW {old}  // the world's inverse weights, first record only "
                                   f"(body_params DK_IW_HOIST), NB + NV words\n#define REC_WORDS {old + w}", 1)
    src = _sub(src, "__global__ void k_adjoint(", IWH_LOAD_DEVICE.lstrip("\n") + "\n__global__ void k_adjoint(")
    src = _sub(src, IWH_ADJ_CALL, IWH_ADJ_NEW)
    src = _sub(src, IWH_ADJ_TOP, IWH_ADJ_TOP_NEW)
    return _sub(src, IWH_GRAD, IWH_GRAD_NEW)


IWH_KERNEL_OLD = ("__global__ void __launch_bounds__(128) k_iw(int nw, const float* com, Hand* work) {  // (body_params)\n"
                  "  const int lane = threadIdx.x & 31, w = blockIdx.x * 4 + (threadIdx.x >> 5);\n"
                  "  if (w >= nw) return;  // (a whole warp)\n"
                  "  __shared__ double sh[4][NV * IW_MAXDEP];  // the warps' factor rows\n"
                  "  const float* row = com + (size_t)w * COM_STRIDE;\n"
                  "  iw0_world(row, row + IW_INR, row + PW_OFF, lane, work[w].iwb, work[w].iwd, sh[threadIdx.x >> 5]);\n"
                  "}\n")
IWH_KERNEL_NEW = _cu.section("body_params.cuh", "iwh")


def hoist_host(src):
    src = _sub(src, IWH_KERNEL_OLD, IWH_KERNEL_NEW)
    return _sub(src, "k_iw<<<(nw + 3) / 4, 128, 0, st>>>(nw, com, hand);",
                "k_iw<<<(nw + 3) / 4, 128, 0, st>>>(nw, com, hand, tape, nsub);  /* (DK_IW_HOIST) */")


IWH_FFI = ("  auto d = tape.dimensions();\n  if (substeps < 1 || d.size() != 2 || d[1] != (int64_t)substeps * REC_WORDS)\n",
           "  const int32_t iw_pf = (substeps >> 16) & 1;  // (body_params DK_IW_HOIST: no parameter cotangents wanted)\n"
           "  substeps &= 0xFFFF;\n"
           "  auto d = tape.dimensions();\n  if (substeps < 1 || d.size() != 2 || d[1] != (int64_t)substeps * REC_WORDS)\n")
IWH_FFI_CALL = ("  int rc = adj(st, (int)B, substeps, tape.typed_data(),",
                "  int rc = adj(st, (int)B, substeps | (iw_pf << 16), tape.typed_data(),")


def hoist_ffi(t):
    t = _sub(t, *IWH_FFI)
    return _sub(t, *IWH_FFI_CALL)
