"""Per-world gravity and external wrenches (nablaengine.engine.per_world.params fields gravity and xfrc) in the forest engine's text
via #if FEAT_WORLD_FORCES."""
import numpy as np
from nablaengine.codegen.text import patch as _patch

FIELDS = ("gravity", "xfrc")


def active(params):
    return bool(params) and any(f in params.fields for f in FIELDS)


def body_ids(m, params):
    """The model ids of PhysicsParams.xfrc_bodies (ValueError where one is not a moving body)."""
    import mujoco
    out = []
    for b in params.xfrc_bodies:
        bid = b if isinstance(b, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
        if not 1 <= bid < m.nbody:
            raise ValueError(f"PhysicsParams xfrc_bodies: {b!r} is not a moving body of the model")
        out.append(int(bid))
    if len(set(out)) != len(out):
        raise ValueError(f"PhysicsParams xfrc_bodies {params.xfrc_bodies}: a body more than once")
    return out


def gcoff(m):
    from nablaengine.model import gravcomp
    return gravcomp.offsets(m) is not None


def check(m, params):
    """ValueError where gravity / xfrc do not apply to forest model m."""
    if not active(params):
        return
    if "xfrc" in params.fields:
        body_ids(m, params)
    if "gravity" in params.fields and gcoff(m):
        raise ValueError("PhysicsParams gravity: not with gravcomp applied off the COM (fused bodies of different "
                         "gravcomp, nablaengine.model.gravcomp)")


def defines(m, params):
    lay = params.layout(m.nv)
    gr = lay["gravity"][0] if "gravity" in lay else -1
    xo = lay["xfrc"][0] if "xfrc" in lay else -1
    ids = body_ids(m, params) if "xfrc" in lay else []
    slot = "".join(f"(b) == {b} ? {k} : " for k, b in enumerate(ids)) + "-1"
    return (f"#define PW_GRAV {gr}  // the world's gravity in its parameters (forest_engine.world_forces)\n"
            f"#define PW_XFRC {xo}  // the external wrenches (forest_engine.world_forces)\n"
            f"#define XFRC_SLOT(b) ({slot})  // body -> its wrench's slot, -1 none\n")


FWD_CALL = "    body_force(b, Qb, Wb, ALb, Ab, ip, Fb, Nb);\n"


def _function_span(src, head):
    i = src.find(head)
    if i < 0 or src.find(head, i + 1) >= 0:
        raise RuntimeError(f"world_forces: function {head[:60]!r} not found once")
    j = src.find("\n}\n", i)
    return i, j + 3


def _gravcomp_gw(src, head, call_old, call_new):
    i, j = _function_span(src, head)
    body = src[i:j]
    k = body.find(") {\n")
    body = body[:k] + ", const float* gwld" + body[k:]
    body = body.replace("c_grav[", "gwld[")
    src = src[:i] + body + src[j:]
    return _patch.sub(src, call_old, call_new)


def engine(src, m, params):
    """The final engine text (adjoint.cuda_source) of a build with gravity / xfrc (unchanged without)."""
    if not active(params):
        return src
    lay = params.layout(m.nv)
    if "gravity" in lay and np.any(np.asarray(m.body_gravcomp) != 0):
        gw = "s.pw + (PW_GRAV >= 0 ? PW_GRAV : 0)"
        src = _gravcomp_gw(src, "__device__ __forceinline__ void body_force(int b,", FWD_CALL,
                           FWD_CALL.replace("Fb, Nb);", f"Fb, Nb, {gw});"))
        src = _gravcomp_gw(src, "__device__ void body_local_vjp(int b,", "s.bWy[b], s.bVy[b], s.tb[b]);\n",
                           f"s.bWy[b], s.bVy[b], s.tb[b], {gw});\n")
    return _patch.feature(defines(m, params) + src, "WORLD_FORCES")
