"""MuJoCo Warp (mujoco_warp), float32: H mjw.step calls captured in one CUDA graph (with the copy of each step's
controls), replayed. Gradient: MuJoCo Warp's kernels are built without adjoints; its differentiability API
(mujoco_warp._src.diff) records a function on a wp.Tape only where an adjoint rule is registered, and step has none
in this release. The grad mode records what step under a tape does."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main(a):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    B = a.worlds
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    st = common.states(B)
    U = common.controls(m, st["ctrl"]).astype(np.float32)
    wp.init()
    t0 = time.perf_counter()
    mw = mjw.put_model(m)
    dw = mjw.make_data(m, nworld=B, nconmax=64, njmax=320)
    put_s = time.perf_counter() - t0
    q0 = wp.array(st["qpos"].astype(np.float32), dtype=float)
    v0 = wp.array(st["qvel"].astype(np.float32), dtype=float)
    w0 = wp.array(st["warm"].astype(np.float32), dtype=float)
    Uw = [wp.array(U[t], dtype=float) for t in range(common.H)]
    extra = dict(put_s=put_s, warp=wp.__version__, mujoco_warp=getattr(mjw, "__version__", None),
                 mujoco=mujoco.__version__, iterations=int(m.opt.iterations), nconmax=64, njmax=320)
    if a.mode == "grad":
        for x in (dw.qpos, dw.qvel, dw.ctrl):
            x.requires_grad = True
        try:
            with wp.Tape():
                mjw.step(mw, dw)
            raise RuntimeError("mjw.step recorded on a wp.Tape without an error (no adjoint rule was expected)")
        except NotImplementedError as e:
            common.fail(a.out, "MuJoCo Warp", "grad", B, e, **extra)
            return

    def roll():
        wp.copy(dw.qpos, q0)
        wp.copy(dw.qvel, v0)
        wp.copy(dw.qacc_warmstart, w0)
        for t in range(common.H):
            wp.copy(dw.ctrl, Uw[t])
            mjw.step(mw, dw)

    t0 = time.perf_counter()
    roll()                                             # kernel compilation (module load)
    wp.synchronize()
    load_s = time.perf_counter() - t0
    with wp.ScopedCapture() as cap:
        roll()
    graph = cap.graph
    first, per, ts = common.timeit(lambda: wp.capture_launch(graph), lambda _: wp.synchronize(), min_s=a.min_s)
    q1 = dw.qpos.numpy()
    z = common.tool_z(m)
    extra.update(first_call_load_s=load_s, finite=bool(np.all(np.isfinite(q1))), **common.plausible(q1[:, z], st["qpos"][:, z]),
                 ncon_mean=float(dw.nacon.numpy()[0]) / B if hasattr(dw, "nacon") else None)
    common.record(a.out, "MuJoCo Warp", a.mode, B, first + load_s, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "MuJoCo Warp", a.mode, a.worlds, e)
