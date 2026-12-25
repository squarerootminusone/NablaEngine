"""MuJoCo C on the GH200's Grace CPU (float64), with the 16-step control gradient by finite differences: per world,
the rollout with mjd_transitionFD at every step (forward differences, eps 1e-6: the one-step Jacobians A of the state
and B of the controls), then the chain rule backwards (lambda_t = lambda_{t+1} A_t, dL/du_t = lambda_{t+1} B_t).
Worlds are split over --procs worker processes (rollout-style pooling, one MjData per process; default every core of
the node). Forward: the same rollout without the derivatives. Steps/s count world steps, as on the GPU."""
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

_W = {}


def _init(xml):
    import mujoco
    m = mujoco.MjModel.from_xml_path(xml)
    _W.update(m=m, d=mujoco.MjData(m), z=common.tool_z(m))


def _work(job):
    """Worlds [a, b): forward (grad False) or forward + backward; returns (tool z at the end, gradients or None)."""
    import mujoco
    a, b, grad, Q, V, W, U = job
    m, d, z = _W["m"], _W["d"], _W["z"]
    nv, nu = m.nv, m.nu
    ns = 2 * nv + m.na
    zs, gs = np.zeros(b - a), (np.zeros((b - a, common.H, nu)) if grad else None)
    A = np.zeros((common.H, ns, ns))
    Bm = np.zeros((common.H, ns, nu))
    dof = int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]) + 2   # tool height in the tangent
    for i in range(b - a):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = Q[i], V[i], W[i]
        for t in range(common.H):
            d.ctrl[:] = U[t, i]
            if grad:
                mujoco.mjd_transitionFD(m, d, 1e-6, 0, A[t], Bm[t], None, None)
            mujoco.mj_step(m, d)
        zs[i] = d.qpos[z]
        if grad:
            lam = np.zeros(ns)
            lam[dof] = 1.0
            lam[nv:2 * nv] = 2e-3 * d.qvel
            for t in range(common.H - 1, -1, -1):
                gs[i, t] = lam @ Bm[t]
                lam = lam @ A[t]
    return zs, gs


def main(a):
    import mujoco
    B, grad = a.worlds, a.mode == "grad"
    procs = int(os.environ.get("FD_PROCS") or os.cpu_count())
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    st = common.states(B)
    U = common.controls(m, st["ctrl"])
    chunks = np.array_split(np.arange(B), procs)
    jobs = [(int(c[0]), int(c[-1]) + 1, grad, st["qpos"][c], st["qvel"][c], st["warm"][c], U[:, c]) for c in chunks if len(c)]
    t0 = time.perf_counter()
    ctx = mp.get_context("fork")
    with ctx.Pool(procs, initializer=_init, initargs=(str(common.XML),)) as pool:
        pool_s = time.perf_counter() - t0
        call = lambda: pool.map(_work, jobs, chunksize=1)
        first, per, ts = common.timeit(call, lambda _: None, min_reps=3, min_s=a.min_s)
        out = call()
    zs = np.concatenate([o[0] for o in out])
    extra = dict(procs=procs, pool_s=pool_s, mujoco=mujoco.__version__, precision="float64", fd="forward, eps 1e-6",
                 device="Grace CPU", **common.plausible(zs, st["qpos"][:, common.tool_z(m)]))
    if grad:
        g = np.concatenate([o[1] for o in out])
        extra.update(finite=bool(np.all(np.isfinite(g))), grad_abs_mean=float(np.mean(np.abs(g))))
        common.dump(a.dump, g.transpose(1, 0, 2))
    common.record(a.out, "MuJoCo C (CPU, FD)", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "MuJoCo C (CPU, FD)", a.mode, a.worlds, e)
