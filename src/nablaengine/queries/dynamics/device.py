"""CUDA source of the forest engine's dynamics queries (nablaengine.dyn_query): the joint-space mass matrix M(q)
(MuJoCo's mj_fullM of qM), the bias force qfrc_bias (Coriolis, centrifugal and gravity: MuJoCo's mj_rne at qacc = 0,
no passive forces) and the Jacobians of world points on bodies (MuJoCo's mj_jac: jacp, jacr, 3 x nv each), with the
VJP of the Jacobians with respect to qpos and the points."""
import mujoco
import numpy as np
from nablaengine.codegen.text import cuh as _cuh
_cu = _cuh.here(__file__)

KQ_WPB = 4


def wpb():
    """Worlds per block of the query kernels. Their shared memory is static (48 KB at most); the double build
    (forest_engine.fp64) at most doubles a world's bytes, so it takes half as many worlds as the float32 build."""
    from nablaengine.engine.assembly import fp64
    return KQ_WPB // 2 if fp64.enabled() else KQ_WPB

_DEVICE_END = "\n// in-place Cholesky"


def device_text():
    """source.DEVICE up to body_ipos (the dynamics' device functions; the solves after it are not needed)."""
    from nablaengine.engine.assembly import source
    i = source.DEVICE.find(_DEVICE_END)
    assert i > 0 and "body_ipos(int b" in source.DEVICE[:i], "forest source.DEVICE: body_ipos before the solves"
    return source.DEVICE[:i] + "\n"


def tendon_armature(m):
    """The fixed tendons' armature as a dense (nv, nv) matrix sum_t a_t c_t c_t' (None without any): MuJoCo adds it to
    qM (mj_tendonArmature)."""
    if not m.ntendon or not np.any(m.tendon_armature > 0):
        return None
    out = np.zeros((m.nv, m.nv))
    for t in range(m.ntendon):
        a = float(m.tendon_armature[t])
        if a <= 0:
            continue
        if int(m.wrap_type[m.tendon_adr[t]]) != int(mujoco.mjtWrap.mjWRAP_JOINT):
            raise ValueError(f"dyn_query: tendon {t} has armature and is not a fixed tendon")
        c = np.zeros(m.nv)
        for k in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
            j = int(m.wrap_objid[k])
            c[m.jnt_dofadr[j]] += m.wrap_prm[k]
        out += a * np.outer(c, c)
    anc = np.zeros((m.nv, m.nv), bool)
    for i in range(m.nv):
        b = int(m.dof_bodyid[i])
        while b > 0:
            for j in range(m.nv):
                if int(m.dof_bodyid[j]) == b:
                    anc[i, j] = anc[j, i] = True
            b = int(m.body_parentid[b])
    return np.where(anc, out, 0.0)


def constants(m, com_body=None):
    """(packed constants float32, loader layout, sizes): source.constants with gravcomp 0 (and gravity 0 under
    mjDSBL_GRAVITY), then c_dofbody, c_doft (the dof's index in its joint) and, with tendon armature, c_tarm."""
    from nablaengine.engine.assembly import source
    c, maxd = source.constants(m, com_body)
    c = c.copy()
    lay = list(source.const_layout(m))
    sizes = {"nb": m.nbody, "nv": m.nv, "one": 1}
    off = {}
    o = 0
    for sym, _, cnt, width in lay:
        n = sizes[cnt] * width
        off[sym] = (o, n)
        o += n
    assert o == len(c), (o, len(c))
    o, n = off["c_gcomp"]
    c[o:o + n] = 0.0
    if m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY):
        o, n = off["c_grav"]
        c[o:o + n] = 0.0
    dofbody = np.asarray(m.dof_bodyid, np.float32)
    doft = np.asarray([i - m.jnt_dofadr[m.dof_jntid[i]] for i in range(m.nv)], np.float32)
    parts = [c, dofbody, doft]
    lay += [("c_dofbody", "i", "nv", 1), ("c_doft", "i", "nv", 1)]
    ta = tendon_armature(m)
    if ta is not None:
        parts.append(np.asarray(ta, np.float32).ravel())
        lay.append(("c_tarm", "f", "nv2", 1))
        sizes["nv2"] = m.nv * m.nv
    return np.concatenate(parts).astype(np.float32), lay, sizes, maxd


def header(m, maxd, params=None, pw_off=3):
    """The model header (source.header with this unit's extra tables) and the parameters' offsets (-1: absent)."""
    from nablaengine.engine.assembly import source
    h = source.header(m, maxd, wpb())
    w = source.anc_width(m)
    if w != 12:
        a = "    c_anc[NB * 12];\n"
        assert h.count(a) == 1
        h = h.replace(a, f"    c_anc[NB * {w}];\n")
    lay = params.layout(m.nv) if params else {}
    off = lambda f: lay[f][0] if f in lay else -1
    npw = params.width(m.nv) if params else 0
    h += ("DKC int c_dofbody[NV], c_doft[NV];  // (dyn_query) dof -> body, dof -> index in its joint\n"
          + ("DKC float c_tarm[NV * NV];  // the fixed tendons' armature\n#define TARM(i) (c_tarm[i])\n"
             if tendon_armature(m) is not None else "#define TARM(i) 0.f\n")
          + f"#define KQ_WPB {wpb()}\n#define PW_OFF {pw_off}\n#define NPARAM {npw}\n"
          f"#define COMW (PW_OFF + NPARAM)  // floats per world of the com input\n"
          f"#define PW_ARM {off('dof_armature')}\n#define PW_TMASS {off('torso_mass')}\n"
          f"#define PW_TINERT {off('torso_inertia')}\n#define PW_GRAV {off('gravity')}  // the world's gravity\n"
          f"#define KQ_GRAV_ON {int(not m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY))}\n"
          f"#define KQ_TORSO {int('torso_mass' in lay or 'torso_inertia' in lay or 'body_inertial' in lay)}\n")
    if "body_inertial" in lay:
        from nablaengine.components.bodies import inertials as body_params
        ids = body_params.inertial_ids(m, params)
        slot = "".join(f"(b) == {b} ? {k} : " for k, b in enumerate(ids)) + "-1"
        h += (f"#define NIB {len(ids)}\n#define PW_INERTIAL {lay['body_inertial'][0]}\n#define CIPW (7 + 7 * NIB)\n"
              f"#define IB_SLOT(b) ({slot})  // body -> its inertial slot, -1 none\n")
    return h


def device(params=None):
    """device_text() with the torso fields' edits of body_ipos, body_force and body_inertia (forest_engine.world_params'
    TORSO_ENGINE entries whose anchors are in this text; ip[7]: offset, mass, moments) and, with the gravity field, a
    free root's acceleration from the world body's (fwd_body: A = qacc - g read as qacc - (-Ap), Ap = -g the world's;
    forest_engine.world_forces' ROOT_GRAV edit, the same bits), else unchanged."""
    src = device_text()
    if params and "gravity" in params.fields:
        from nablaengine.components.bodies import world_forces as WF
        a, b = WF.ROOT_GRAV
        if src.count(a) != 1:
            raise RuntimeError(f"dyn_query: the free root's gravity read found {src.count(a)} times, expected 1")
        src = src.replace(a, b)
    inertial = bool(params) and "body_inertial" in params.fields
    if not (params and ("torso_mass" in params.fields or "torso_inertia" in params.fields or inertial)):
        return src
    from nablaengine.engine.per_world import world_params as W
    used = 0
    for a, b, n in W.TORSO_ENGINE:
        if a in src:
            if src.count(a) != n:
                raise RuntimeError(f"dyn_query: torso edit anchor found {src.count(a)} times, expected {n}: {a[:60]!r}")
            src = src.replace(a, b)
            used += 1
    if used != 5:
        raise RuntimeError(f"dyn_query: the torso edits of the device functions did not apply ({used} of 5)")
    if inertial:
        from nablaengine.components.bodies import inertials as BP
        for a, b in ((BP.BODY_IPOS_TORSO, BP.BODY_IPOS_INERTIAL), BP.TORSO_PARAM_GUARD):
            if src.count(a) != 1:
                raise RuntimeError(f"dyn_query: body_inertial anchor found {src.count(a)} times: {a[:60]!r}")
            src = src.replace(a, b)
    return src


INERTIAL_KERNELS = (
    ("  float com[7];  // the COM offset, the COM-offset body's mass and principal moments (KQ_TORSO)\n",
     "  float com[CIPW];  // the COM offset, the COM-offset body's mass and moments, the inertial bodies' words\n", 1),
    ("  float qpos[NQ], qvel[NV], zero[NV], gq[NQ], gv[NV];\n  float com[7];\n",
     "  float qpos[NQ], qvel[NV], zero[NV], gq[NQ], gv[NV];\n  float com[CIPW];\n", 1),
    ("  if (lane < 4 && com) s.com[3 + lane] = torso_param(com + (size_t)w * COMW + PW_OFF, lane);  // (the Jacobians: none)\n",
     "  if (lane < 4 && com) s.com[3 + lane] = torso_param(com + (size_t)w * COMW + PW_OFF, lane);  // (the Jacobians: none)\n"
     "  if (com) for (int i = lane; i < 7 * NIB; i += 32) s.com[7 + i] = com[(size_t)w * COMW + PW_OFF + PW_INERTIAL + i];\n",
     1),
)


KERNELS = _cu.load("device.cuh")


def cuda_source(m, com_body=None, params=None, pw_off=3):
    """(the unit's text, packed constants): header, the device functions, the kernels and their C entries."""
    from nablaengine.engine.forward import host
    import re
    consts, lay, sizes, maxd = constants(m, com_body)
    load = host.loader(lay, sizes)
    load = re.sub(r"cudaMemcpyToSymbol\(([^;]*)\);", r"cudaMemcpyToSymbolAsync(\1, 0, cudaMemcpyHostToDevice, st);",
                  load)
    assert "cudaMemcpyToSymbol(" not in load
    kern = KERNELS
    if params and "body_inertial" in params.fields:
        for a, b, n in INERTIAL_KERNELS:
            if kern.count(a) != n:
                raise RuntimeError(f"dyn_query: body_inertial kernel anchor found {kern.count(a)} times: {a[:60]!r}")
            kern = kern.replace(a, b)
    src = header(m, maxd, params, pw_off) + device(params) + kern.replace("@LOAD_CONSTS@", load)
    return src, consts
