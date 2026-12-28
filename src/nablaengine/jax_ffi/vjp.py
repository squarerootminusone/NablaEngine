"""The differentiable functions for rollouts (jax.custom_vjp): the control step (step, make_step) and the kinematics outputs
(kinematics), with the gradient decay (scale_grad) and the checkpoint policy (remat_policy)."""
import functools

import numpy as np

from nablaengine.codegen.sources import VARIANTS

from .calls import (_act_check, _soft, _sur, _sur_lib, backward, forward, kinematics_backward, kinematics_forward)
from .library import CLAMP_KV, GRAD_DECAY, ITERATIONS, NORMAL, SUBSTEPS, _STATE, init, warm_words

TAPE_NAME, OUT_NAME = "dk_tape", "dk_out"
KIN_NAME = "dk_kin"
REMAT_NAMES = (TAPE_NAME, OUT_NAME, KIN_NAME)


@functools.lru_cache(maxsize=1)
def _kinematics_fn():
    import jax
    import jax.numpy as jnp
    from jax.ad_checkpoint import checkpoint_name

    @jax.custom_vjp
    def kin(qpos, qvel, com):
        return kinematics_forward(qpos, qvel, com)

    def kin_fwd(qpos, qvel, com):
        out = tuple(checkpoint_name(x, KIN_NAME) for x in kinematics_forward(qpos, qvel, com))
        return out, (checkpoint_name(qpos, KIN_NAME), checkpoint_name(qvel, KIN_NAME), com)

    def kin_bwd(res, cot):
        qpos, qvel, com = res
        g_q, g_v = kinematics_backward(qpos, qvel, com, *cot)
        return g_q, g_v, jnp.zeros_like(com)

    kin.defvjp(kin_fwd, kin_bwd)
    return kin


def kinematics(qpos, qvel, com):
    """Differentiable kinematics outputs of states not produced by the engine (e.g. initial or externally supplied
    states): (qpos_n, xpos, xquat, cvel, subtree_com), as MJX's mjx.kinematics + smooth.com_pos + smooth.com_vel on
    the model with the torso COM offset com added to the torso's body_ipos (as step's); a jax.custom_vjp whose backward
    (dk_kin_bwd) returns the cotangents of qpos (through the quaternion's normalization: its radial part removed) and
    qvel, zeros for com. The same kernels as step(..., kinematics=True): kinematics(q', v', com) of a step's output is
    bitwise its kinematics outputs. Accepts any batch size B in float32 (or float64 when DK_FP64=1)."""
    return _kinematics_fn()(qpos, qvel, com)


def make_step(iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV, normal=NORMAL, clamp_soft=None,
              grad_decay=GRAD_DECAY, kinematics=False, contacts=False, cone_mu=0.0, impulse_clip=None):
    """step(qpos, qvel, warm, ctrl, friction, com) -> (qpos', qvel', warm') with these static options, a
    jax.custom_vjp function (one per option set, so jit caches stay valid: the options are normalized first, so every
    spelling of a set gives the same function). kinematics=True: -> (qpos', qvel', warm', qpos_n, xpos, xquat,
    cvel, subtree_com), the output state's kinematics in the same call and the same VJP. cone_mu, impulse_clip: the
    contact-gradient surrogates of the backward (backward(); a contact_surrogate build)."""
    if (int(clamp_kv), int(normal)) not in VARIANTS:
        raise ValueError(f"nablaengine.jax_ffi: no adjoint variant clamp_kv={clamp_kv} normal={normal}")
    gd = float(np.float32(grad_decay))
    if not np.isfinite(gd):
        raise ValueError(f"nablaengine.jax_ffi: grad_decay must be finite, got {grad_decay}")
    if int(init().get("act_words", 0)):
        if kinematics:
            raise ValueError("nablaengine.jax_ffi: kinematics=True is not available with the BAM servo model yet")
        if int(clamp_kv) == 2:
            raise ValueError("nablaengine.jax_ffi: the BAM servo model's adjoint takes clamp_kv 0 or 1 (the same "
                             "there: its servo force has no kv), not the soft clamp 2")
        return _make_step_act(int(iterations), int(substeps), int(clamp_kv), int(normal), gd, bool(contacts))
    sur = _sur(cone_mu, impulse_clip)
    _sur_lib(init(), sur)
    return _make_step(int(iterations), int(substeps), int(clamp_kv), int(normal), _soft(clamp_kv, clamp_soft), gd,
                      bool(kinematics), bool(contacts), *(sur if sur is not None else ()))


@functools.lru_cache(maxsize=None)
def _make_step_act(iterations, substeps, clamp_kv, normal, grad_decay, con=False):
    import jax
    import jax.numpy as jnp
    gd = np.float32(grad_decay)

    @jax.custom_vjp
    def step_fn(qpos, qvel, warm, ctrl, friction, com, act):
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, contacts=con,
                    act=act)
        return tuple(r[:4]) + ((r[5],) if con else ())

    def step_fwd(qpos, qvel, warm, ctrl, friction, com, act):
        from jax.ad_checkpoint import checkpoint_name
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=True,
                    contacts=con, act=act)
        outs = tuple(checkpoint_name(x, OUT_NAME) for x in tuple(r[:4]) + ((r[5],) if con else ()))
        return outs, (checkpoint_name(r[-1], TAPE_NAME), friction, com, act)

    def step_bwd(res, cot):
        tp, friction, com, act = res
        g_q, g_v, g_a = cot[0], cot[1], cot[3]
        dq, dv, du, da, _ = backward(tp, friction, com, g_q, g_v, substeps=substeps, clamp_kv=clamp_kv, normal=normal,
                                     act=act, g_act=g_a)
        if grad_decay != 1.0:
            dq, dv, da = dq * gd, dv * gd, da * gd
        return dq, dv, jnp.zeros((dv.shape[0], warm_words()), dv.dtype), du, jnp.zeros_like(friction), jnp.zeros_like(com), da

    step_fn.defvjp(step_fwd, step_bwd)
    return step_fn


@functools.lru_cache(maxsize=None)
def _make_step(iterations, substeps, clamp_kv, normal, clamp_soft, grad_decay, kin=False, con=False, cone_mu=0.0,
               impulse_clip=None):
    import jax
    import jax.numpy as jnp
    soft = clamp_soft is not None
    gd = np.float32(grad_decay)

    @jax.custom_vjp
    def step_fn(qpos, qvel, warm, ctrl, friction, com):
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, kinematics=kin,
                    contacts=con)
        return tuple(r[:3]) + tuple(r[4:])

    def step_fwd(qpos, qvel, warm, ctrl, friction, com):
        from jax.ad_checkpoint import checkpoint_name
        r = forward(qpos, qvel, warm, ctrl, friction, com, iterations=iterations, substeps=substeps, tape=True,
                    kinematics=kin, contacts=con)
        if con:
            ctab = checkpoint_name(r[4], OUT_NAME)  # (unnamed, a reward that reads it would rerun the forward for it)
            r = tuple(r[:4]) + tuple(r[5:])
        outs = tuple(checkpoint_name(x, OUT_NAME) for x in tuple(r[:3]) + tuple(r[5:]))
        if con:
            outs = outs[:3] + (ctab,) + outs[3:]
        res = (checkpoint_name(r[4], TAPE_NAME), friction, com) + (outs[:2] if kin else ()) + ((ctrl,) if soft else ())
        return outs, res

    def step_bwd(res, cot, param_grad=True):
        tp, friction, com = res[:3]
        g_q, g_v = cot[:2]
        kc = tuple(res[3:5]) + tuple(cot[3 + con:]) if kin else None
        r = backward(tp, friction, com, g_q, g_v, substeps=substeps, clamp_kv=clamp_kv, normal=normal,
                     ctrl=res[-1] if soft else None, clamp_soft=clamp_soft, kinematics=kc, cone_mu=cone_mu,
                     impulse_clip=impulse_clip, param_grad=param_grad)
        dq, dv, du = r[:3]
        if grad_decay != 1.0:
            dq, dv = dq * gd, dv * gd
        gcom, gfr = jnp.zeros_like(com), jnp.zeros_like(friction)
        npw, nov = int(_STATE["info"].get("param_words", 0)), int(_STATE["info"].get("obj_vel_words", 0))
        nom = int(_STATE["info"].get("obj_mat_words", 0))
        if npw:
            gcom = gcom.at[:, com.shape[1] - npw:].set(r[4])
            gfr = r[5]
        if nov:
            gcom = gcom.at[:, com.shape[1] - npw - nom - nov:com.shape[1] - npw - nom].set(r[-1 - (nom > 0)])
        if nom:
            gcom = gcom.at[:, com.shape[1] - npw - nom:com.shape[1] - npw].set(r[-1])
        return dq, dv, jnp.zeros((dv.shape[0], warm_words()), dv.dtype), du, gfr, gcom  # (warm: no gradient)

    if not _STATE["info"].get("iw_hoist") or kin:
        step_fn.defvjp(step_fwd, step_bwd)
        return step_fn

    # DK_IW_HOIST: custom_vjp with symbolic zeros tells whether com (the per-world parameters) is perturbed; when it is
    # not, the backward skips the invweight0 path's parameter cotangents (nothing reads them)
    from jax.custom_derivatives import SymbolicZero

    def fwd_sz(*args):
        pg = bool(args[5].perturbed)
        outs, res = step_fwd(*(a.value for a in args))
        return outs, (res, (jnp.zeros((0,), jnp.float32),) if pg else ())

    def bwd_sz(res2, cot):
        res, mk = res2
        cot = tuple(jnp.zeros(c.shape, c.dtype) if isinstance(c, SymbolicZero) else c for c in cot)
        return step_bwd(res, cot, param_grad=len(mk) > 0)

    step_fn.defvjp(fwd_sz, bwd_sz, symbolic_zeros=True)
    return step_fn


def step(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV,
         normal=NORMAL, clamp_soft=None, grad_decay=GRAD_DECAY, kinematics=False, contacts=False, act=None, cone_mu=0.0,
         impulse_clip=None):
    """One differentiable control step (analytic VJP; see docs/api.md): (qpos', qvel', warm'); kinematics=True:
    (qpos', qvel', warm', qpos_n, xpos, xquat, cvel, subtree_com), the kinematics of the output state (qpos', qvel')
    computed in the same FFI call after the last substep, their cotangents in the same VJP; contacts=True: the last
    substep's contact table after warm' (forward's; not differentiated: its cotangent is ignored). act: the BAM
    servo model's state (B, info["act_words"]) in a BAM build (required there, refused elsewhere): (qpos', qvel',
    warm', act'[, contacts]), differentiable in act too (docs/actuators.md). cone_mu, impulse_clip: the backward's
    contact-gradient surrogates (backward(); a contact_surrogate build)."""
    fn = make_step(iterations, substeps, clamp_kv, normal, clamp_soft, grad_decay, kinematics, contacts, cone_mu,
                   impulse_clip)
    aw = int(init().get("act_words", 0))
    if aw or act is not None:
        import jax.numpy as jnp
        _act_check(init(), None if act is None else jnp.asarray(act), qpos.shape[0])
        return fn(qpos, qvel, warm, ctrl, friction, com, act)
    return fn(qpos, qvel, warm, ctrl, friction, com)


def scale_grad(tree, gamma):
    """The identity on a pytree whose cotangent the backward multiplies by gamma (a Python float, static; the multiply
    in each leaf's dtype): the gradient decay of the module docstring, for any differentiable function. Only the leaves
    with an inexact dtype (float, complex) go through the custom_vjp; the others (ints, bools, PRNG keys, Python
    scalars and other non-array leaves) are returned untouched, so it can wrap a whole carried state (the full-state
    form of the module docstring: at the top of the scan body, every derivative across n step boundaries gets
    gamma^n). On the state arguments of a physics call
    alone (qpos, qvel: the physics-only form) it gives the gradients of make_step(grad_decay=gamma) bitwise
    (scripts/jax_ffi_check.py, section options). gamma = 1.0 returns tree itself."""
    g = float(gamma)
    if not np.isfinite(g):
        raise ValueError(f"nablaengine.jax_ffi: scale_grad's gamma must be finite, got {gamma}")
    if g == 1.0:
        return tree
    import jax
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    idx = [i for i, x in enumerate(leaves)
           if hasattr(x, "dtype") and jax.dtypes.issubdtype(x.dtype, np.inexact)]
    if not idx:
        return tree
    scaled = _scale_grad_fn(g)([leaves[i] for i in idx])
    for i, x in zip(idx, scaled):
        leaves[i] = x
    return jax.tree_util.tree_unflatten(treedef, leaves)


@functools.lru_cache(maxsize=None)
def _scale_grad_fn(gamma):
    import jax

    @jax.custom_vjp
    def ident(tree):
        return tree

    def fwd(tree):
        return tree, None

    def bwd(_, cot):
        return (jax.tree_util.tree_map(lambda c: c * np.asarray(gamma, c.dtype), cot),)

    ident.defvjp(fwd, bwd)
    return ident


def remat_policy(*extra_names):
    """The jax.checkpoint policy for a BPTT body that calls step: save the tape and the step's outputs (REMAT_NAMES,
    plus extra_names of the caller's own checkpoint_name values), recompute the rest. A plain jax.checkpoint(body)
    saves nothing, so the backward reruns dk_step_fwd for the tape (2 forward calls per control step); with this policy
    each step runs dk_step_fwd once; the gradients equal those without remat up to XLA's rounding of the recomputed body
    (~1e-7 relative; bitwise for jax_ffi_check's rollout body). step(..., kinematics=True)'s kinematics outputs are
    named OUT_NAME with the step's outputs, jax_ffi.kinematics's outputs and residual state KIN_NAME ("dk_kin"): saved
    too, so neither kernel reruns in the backward (step: B x 532 float32 per call, 8.7 MB at B = 4096; kinematics
    called inside the body: B x 603, its residual qpos, qvel included, 9.9 MB)."""
    import jax
    return jax.checkpoint_policies.save_only_these_names(*REMAT_NAMES, *extra_names)
