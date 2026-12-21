"""MJX (mujoco.mjx, its JAX implementation), float32: H vmapped mjx.step calls in a lax.scan; the gradient with
jax.value_and_grad.

MJX's constraint solver runs its Newton iterations in a lax.while_loop, which JAX cannot differentiate in reverse mode.
For the gradient that one loop runs as MJX's own scan-based loop (solver._while_loop_scan, which MJX already uses for
its line search), with the same cap (the scene's 10 iterations), and each step is rematerialized (jax.checkpoint) so
that the residuals of one step at a time are kept. The forward runs MJX unchanged. Matmuls run in full float32
(jax_default_matmul_precision "highest"; MJX_PRECISION=default keeps the GPU's default, TF32 on Hopper)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def scan_solver(iterations):
    """Replace the solver's Newton while_loop (the one whose carry is a solver Context) with a fixed-length scan."""
    import jax
    from mujoco.mjx._src import solver
    real = jax.lax.while_loop

    def while_loop(cond, body, init):
        if isinstance(init, solver.Context):
            return solver._while_loop_scan(cond, body, init, iterations)
        return real(cond, body, init)
    jax.lax.while_loop = while_loop


def main(a):
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    B = a.worlds
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    it, z = int(m.opt.iterations), common.tool_z(m)
    prec = os.environ.get("MJX_PRECISION", "highest")              # highest: float32 matmuls, not TF32 (GPU default)
    if prec != "default":
        jax.config.update("jax_default_matmul_precision", prec)
    if a.mode == "grad":
        scan_solver(it)
    t0 = time.perf_counter()
    mx = mjx.put_model(m)
    d0 = mjx.make_data(mx)
    put_s = time.perf_counter() - t0
    st = common.states(B)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    d = jax.vmap(lambda q, v, w, c: d0.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=c))(
        f32(st["qpos"]), f32(st["qvel"]), f32(st["warm"]), f32(st["ctrl"]))
    U = f32(common.controls(m, st["ctrl"]))
    step = jax.vmap(mjx.step, in_axes=(None, 0))

    def one(d, u):
        return step(mx, d.replace(ctrl=u)), None

    def roll(d, U):
        return jax.lax.scan(one, d, U)[0]

    def loss(U, d):
        d1 = jax.lax.scan(jax.checkpoint(one), d, U)[0]
        return jnp.sum(d1.qpos[:, z]) + 1e-3 * jnp.sum(d1.qvel ** 2)

    if a.mode == "fwd":
        f = jax.jit(roll)
        call = lambda: f(d, U).qpos
    else:
        f = jax.jit(jax.value_and_grad(loss))
        call = lambda: f(U, d)
    first, per, ts = common.timeit(call, jax.block_until_ready, min_s=a.min_s)
    out = call()
    extra = dict(put_s=put_s, jax=jax.__version__, mujoco=mujoco.__version__, iterations=it,
                 ls_iterations=int(m.opt.ls_iterations), impl="jax", matmul_precision=prec,
                 peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"))
    if a.mode == "fwd":
        q1 = np.asarray(out)
        extra.update(finite=bool(np.all(np.isfinite(q1))), **common.plausible(q1[:, z], st["qpos"][:, z]))
        dd = f(d, U)
        extra["ncon_mean"] = float(np.mean(np.sum(np.asarray(dd._impl.contact.dist) < 0, -1))) if hasattr(dd, "_impl") else None
    else:
        g = np.asarray(out[1])
        extra.update(finite=bool(np.all(np.isfinite(g))), grad_abs_mean=float(np.mean(np.abs(g))))
    common.record(a.out, "MJX", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "MJX", a.mode, a.worlds, e)
