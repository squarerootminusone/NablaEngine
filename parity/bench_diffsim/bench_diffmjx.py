"""DiffMJX (Paulus et al., ICLR 2026, "Hard Contacts with Soft Gradients", github.com/martius-lab/diffmjx: the MJX fork
martius-lab/mujoco@diffmjx on MuJoCo 3.3.1, and mjx_diffrax), float32, in its own environment. Contacts From Distance
on (cfd_solimp 0, 0.01, 0.1, 1, 2 as the repository's billiard config: contacts within 10 cm get rows that only the
derivative sees). DIFFMJX_ADAPTIVE=1: its adaptive integration (mjx_diffrax: Tsit5 with a PID step controller,
rtol = atol = 1e-4 in float32, the repository's 1e-6 being a float64 value; one solve over the 16 steps with the
controls interpolated, recursive checkpointing for the gradient); else MJX's fixed 6.67 ms step. The gradient runs the
solver loops as scans (the fork's scan_loop option). Matmuls in full float32."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

CFD_SOLIMP = (0.0, 0.01, 0.1, 1.0, 2.0)


def main(a, adaptive):
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx
    jax.config.update("jax_default_matmul_precision", "highest")
    B, grad = a.worlds, a.mode == "grad"
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    z = common.tool_z(m)
    t0 = time.perf_counter()
    mx = mjx.put_model(m)
    opts = dict(cfd_enable=True, cfd_solimp=jnp.asarray(CFD_SOLIMP, jnp.float32), col_soft_enable=False,
                softjax_mode="hard", col_softness=0.1, scan_loop=grad or adaptive)
    mx = mx.tree_replace({f"opt.{k}": v for k, v in opts.items()})
    d0 = mjx.make_data(mx)
    put_s = time.perf_counter() - t0
    st = common.states(B)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    d = jax.vmap(lambda q, v, w, c: d0.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=c))(
        f32(st["qpos"]), f32(st["qvel"]), f32(st["warm"]), f32(st["ctrl"]))
    U = f32(common.controls(m, st["ctrl"]))                 # (H, B, nu)
    tol = float(os.environ.get("DIFFMJX_TOL", "1e-4"))
    if adaptive:
        import mjx_diffrax
        if mx.mesh_convex == ():
            mx = mx.replace(mesh_convex=None)
        cfg = mjx_diffrax.DiffraxConfig(solver="Tsit5", stepsize_controller="PID", pid_atol=tol, pid_rtol=tol,
                                        max_ode_steps=4096, exact_quat_integration=True,
                                        adjoint="RecursiveCheckpoint", recursive_ncheckpoints=None)

        def roll(d, U):
            one = lambda dd, uu: mjx_diffrax.multistep(mx, dd.replace(ctrl=uu[0]), nsteps=common.H, cfg=cfg, ctrls=uu)[0]
            return jax.vmap(one, in_axes=(0, 1))(d, U)
    else:
        step = jax.vmap(mjx.step, in_axes=(None, 0))
        body = lambda dd, u: (step(mx, dd.replace(ctrl=u)), None)

        def roll(d, U):
            return jax.lax.scan(jax.checkpoint(body) if grad else body, d, U)[0]

    def loss(U, d):
        d1 = roll(d, U)
        return jnp.sum(d1.qpos[:, z]) + 1e-3 * jnp.sum(d1.qvel ** 2)

    if grad:
        f = jax.jit(jax.value_and_grad(loss))
        call = lambda: f(U, d)
    else:
        f = jax.jit(roll)
        call = lambda: f(d, U).qpos
    first, per, ts = common.timeit(call, jax.block_until_ready, min_reps=5 if adaptive else 10, min_s=a.min_s)
    out = call()
    extra = dict(put_s=put_s, jax=jax.__version__, mujoco=mujoco.__version__, iterations=int(m.opt.iterations),
                 variant="cfd + adaptive (Tsit5, PID)" if adaptive else "cfd", tol=tol if adaptive else None,
                 matmul_precision="highest", peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"))
    if grad:
        g = np.asarray(out[1])
        extra.update(finite=bool(np.all(np.isfinite(g))), grad_abs_mean=float(np.nanmean(np.abs(g))))
    else:
        q1 = np.asarray(out)
        extra.update(finite=bool(np.all(np.isfinite(q1))), **common.plausible(q1[:, z], st["qpos"][:, z]))
    common.record(a.out, "DiffMJX", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    adaptive = os.environ.get("DIFFMJX_ADAPTIVE") == "1"
    a = common.args()
    try:
        main(a, adaptive)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "DiffMJX", a.mode, a.worlds, e, variant="cfd + adaptive (Tsit5, PID)" if adaptive else "cfd")
