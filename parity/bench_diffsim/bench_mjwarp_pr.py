"""MuJoCo Warp with a backward pass from an open or closed pull request, float32, each in its own environment:

  MJW_PR=1535  google-deepmind/mujoco_warp#1535, "hybrid analytic differentiability" (etaoxing/mujoco_warp@adjoint,
               87e99b4; Warp 1.20.0, MuJoCo 4.2). An analytic backward per step (implicit differentiation of the
               Newton solve, autodiff and hand-written adjoints), recorded on a wp.Tape with mjw.step(m, d, d_out,
               bc=bc). The gradient is checkpointed as in the PR's own rollouts (contrib/diffsim/_rollout.py): the
               forward rollout keeps each step's state, then each step is re-run on a tape and taken back, last first;
               the forward and the one-step backward are CUDA graphs.
  MJW_PR=1423  google-deepmind/mujoco_warp#1423, "differentiable stepping" (johnnynunez/mujoco_warp@
               feature/differentiability, eeac6f2, closed unmerged; Warp 1.14.0, MuJoCo 3.10). Warp's autodiff with
               backward kernels compiled in (mjw.make_diff_data), the Newton solve by implicit differentiation; the
               16 steps recorded on one wp.Tape, as in its multi-step tests. Graph capture under a tape raises.
  MJW_PR=1535fix  etaoxing/mujoco_warp 4af093f: #1535 as of 357a75d (MuJoCo Warp 3.12) with etaoxing/mujoco_warp#1
               (c8c8890, a pyramidal-contact fix in the constraint adjoint; 4af093f, the multiplier zeroed on dofs whose
               actuator force is clamped). Warp 1.18.0, MuJoCo 3.17.0 (NablaPO's pins). The older API:
               mjw.enable_grad(), and mjw.step(m, d, d_out) on a tape inside mjw.backward_context(bc).
  MJW_PR=nablapo  the same tree with NablaPO 0.1.1's patches 0001-0004 (patches/mujoco_warp: backward switches read
               from MJW_* variables when mujoco_warp is imported; the forward is unchanged). Unless set, NablaPO's
               training configuration: MJW_ADJ_NORMAL=3 MJW_ADJ_PARALLEL=1 MJW_IFT_SOLVE=1 MJW_CLAMP_KV_FIX=0.

Forward (both): the 16 steps in one CUDA graph, as bench_mjwarp.py. MJW_CONE=elliptic switches the scene's friction
cone (a side note: the scene is pyramidal). The loss and the controls are those of every bench; --dump saves the
gradient for gradcheck.py."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

PR = os.environ.get("MJW_PR", "1535")
CONE = os.environ.get("MJW_CONE", "")
SIM = {"1535fix": "MuJoCo Warp #1535 + fixes", "nablapo": "MuJoCo Warp, NablaPO patch"}.get(PR, f"MuJoCo Warp #{PR}")
OLD_API = PR in ("1535fix", "nablapo")
SWITCHES = ("MJW_ADJ_NORMAL", "MJW_ADJ_PARALLEL", "MJW_IFT_SOLVE", "MJW_CLAMP_KV_FIX", "MJW_CLAMP_SOFT")
if PR == "nablapo":
    for k, v in (("MJW_ADJ_NORMAL", "3"), ("MJW_ADJ_PARALLEL", "1"), ("MJW_IFT_SOLVE", "1"), ("MJW_CLAMP_KV_FIX", "0"),
                 ("MJW_CLAMP_SOFT", "0")):
        os.environ.setdefault(k, v)


def main(a):
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    B, H, grad = a.worlds, common.H, a.mode == "grad"
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    if CONE == "elliptic":
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    st = common.states(B)
    U = common.controls(m, st["ctrl"]).astype(np.float32)
    z = common.tool_z(m)
    wp.init()
    t0 = time.perf_counter()
    mw = mjw.put_model(m)
    mk = (mjw.make_diff_data if (grad and PR == "1423") else mjw.make_data)
    d = mk(m, nworld=B, nconmax=64, njmax=320)
    put_s = time.perf_counter() - t0
    q0 = wp.array(st["qpos"].astype(np.float32), dtype=float)
    v0 = wp.array(st["qvel"].astype(np.float32), dtype=float)
    w0 = wp.array(st["warm"].astype(np.float32), dtype=float)
    Uw = [wp.array(U[t], dtype=float, requires_grad=grad) for t in range(H)]
    extra = dict(put_s=put_s, warp=wp.__version__, mujoco=mujoco.__version__, pr=PR, iterations=int(m.opt.iterations),
                 switches={k: os.environ[k] for k in SWITCHES if PR == "nablapo" and k in os.environ},
                 scene=common.XML.stem,
                 cone="elliptic" if CONE == "elliptic" else "pyramidal", nconmax=64, njmax=320)

    def start(dd):
        wp.copy(dd.qpos, q0)
        wp.copy(dd.qvel, v0)
        wp.copy(dd.qacc_warmstart, w0)
        dd.time.zero_()

    @wp.kernel
    def loss_k(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), zi: int, out: wp.array(dtype=float)):
        w = wp.tid()
        s = qpos[w, zi]
        for i in range(qvel.shape[1]):
            s += 1e-3 * qvel[w, i] * qvel[w, i]
        wp.atomic_add(out, 0, s)

    @wp.kernel
    def seed_k(qvel: wp.array2d(dtype=float), zi: int, gq: wp.array2d(dtype=float), gv: wp.array2d(dtype=float)):
        w, i = wp.tid()
        gv[w, i] = 2e-3 * qvel[w, i]
        if i == 0:
            for k in range(gq.shape[1]):
                gq[w, k] = 0.0
            gq[w, zi] = 1.0

    if not grad:
        def roll():
            start(d)
            for t in range(H):
                wp.copy(d.ctrl, Uw[t])
                mjw.step(mw, d)
        t0 = time.perf_counter()
        roll()
        wp.synchronize()
        load_s = time.perf_counter() - t0
        with wp.ScopedCapture() as cap:
            roll()
        graph = cap.graph
        first, per, ts = common.timeit(lambda: wp.capture_launch(graph), lambda _: wp.synchronize(), min_s=a.min_s)
        q1 = d.qpos.numpy()
        extra.update(first_call_load_s=load_s, finite=bool(np.all(np.isfinite(q1))),
                     **common.plausible(q1[:, z], st["qpos"][:, z]))
        common.record(a.out, SIM, a.mode, B, first + load_s, per, ts, **extra)
        return

    if PR == "1535" or OLD_API:
        d_out = mjw.make_data(m, nworld=B, nconmax=64, njmax=320)
        if OLD_API:
            mjw.enable_grad()
        bc = mjw.create_backward_context(mw, d)
        for x in (d.qpos, d.qvel, d.ctrl, d_out.qpos, d_out.qvel):
            if x.grad is None:
                x.requires_grad = True
        snap = {k: wp.zeros((H + 1,) + getattr(d, k).shape, dtype=getattr(d, k).dtype)
                for k in ("qpos", "qvel", "qacc_warmstart", "time")}
        GQ, GV = wp.zeros_like(d.qpos), wp.zeros_like(d.qvel)
        CP = wp.zeros_like(d.ctrl, requires_grad=True)       # this step's controls, the tape's input
        GC = [wp.zeros_like(d.ctrl) for _ in range(H)]

        def save(t):
            for k, x in snap.items():
                wp.copy(x[t], getattr(d, k))

        def forward():
            start(d)
            for t in range(H):
                wp.copy(d.ctrl, Uw[t])
                save(t)
                mjw.step(mw, d)
            save(H)
            wp.launch(seed_k, dim=(B, m.nv), inputs=[d.qvel, z], outputs=[GQ, GV])

        def bstep():
            tape = wp.Tape()
            if OLD_API:                                  # its step adjoint writes d.ctrl.grad itself
                wp.copy(d.ctrl, CP)
                with mjw.backward_context(bc):
                    with tape:
                        mjw.step(mw, d, d_out)
                    tape.zero()
                    wp.copy(d_out.qpos.grad, GQ)
                    wp.copy(d_out.qvel.grad, GV)
                    tape.backward()
                wp.copy(CP.grad, d.ctrl.grad)
            else:
                with tape:
                    wp.copy(d.ctrl, CP)
                    mjw.step(mw, d, d_out, bc=bc)
                tape.zero()
                wp.copy(d_out.qpos.grad, GQ)
                wp.copy(d_out.qvel.grad, GV)
                tape.backward()
            wp.copy(GQ, d.qpos.grad)
            wp.copy(GV, d.qvel.grad)
            return tape

        t0 = time.perf_counter()
        forward()
        keep = [bstep()]                                 # kernel builds; the tape must outlive a captured graph
        wp.synchronize()
        load_s = time.perf_counter() - t0
        with wp.ScopedCapture() as cap:
            forward()
        fgraph = cap.graph
        try:
            with wp.ScopedCapture() as cap:
                keep.append(bstep())
            bgraph = cap.graph
        except Exception as e:                           # (then the backward runs uncaptured)
            print("backward capture:", type(e).__name__, e, flush=True)
            bgraph = None
        extra.update(backward_graph=bgraph is not None)

        def call():
            wp.capture_launch(fgraph)
            for t in range(H - 1, -1, -1):
                for k, x in snap.items():
                    wp.copy(getattr(d, k), x[t])
                wp.copy(CP, Uw[t])
                if bgraph is None:
                    bstep()
                else:
                    wp.capture_launch(bgraph)
                wp.copy(GC[t], CP.grad)
            return GC

        def grads():
            return np.stack([g.numpy() for g in GC])
    else:
        loss = wp.zeros(1, dtype=float, requires_grad=True)
        tape = wp.Tape()

        def call():
            start(d)
            loss.zero_()
            tape.reset()
            with tape:
                for t in range(H):
                    wp.copy(d.ctrl, Uw[t])
                    mjw.step(mw, d)
                wp.launch(loss_k, dim=B, inputs=[d.qpos, d.qvel, z], outputs=[loss])
            tape.backward(loss=loss)
            return loss

        def grads():
            return np.stack([u.grad.numpy() for u in Uw])
        t0 = time.perf_counter()
        call()
        wp.synchronize()
        load_s = time.perf_counter() - t0

    first, per, ts = common.timeit(call, lambda _: wp.synchronize(), min_reps=5, min_s=a.min_s)
    if PR == "1423":
        tape.zero()
        call()
    else:
        call()
    wp.synchronize()
    g = grads()
    q1 = (d.qpos if PR == "1423" else snap["qpos"][H]).numpy()
    extra.update(first_call_load_s=load_s, finite=bool(np.all(np.isfinite(g))), grad_abs_mean=float(np.mean(np.abs(g))),
                 **common.plausible(q1[:, z], st["qpos"][:, z]))
    common.dump(a.dump, g)
    common.record(a.out, SIM, a.mode, B, first + load_s, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, SIM, a.mode, a.worlds, e, pr=PR, cone=CONE or "pyramidal", scene=common.XML.stem)
