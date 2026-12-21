"""Newton (newton-physics on Warp), float32: its differentiable articulated solver, SolverFeatherstone, with its
collision pipeline (CollisionPipeline, requires_grad for the gradient) on the scene's MJCF (position servos become
joint-target drives). Featherstone integrates explicitly with penalty contacts, which is not stable at the scene's
6.67 ms: each step runs --substeps substeps (default 8, 0.83 ms) with one collision pass per step. Gradient: wp.Tape
over the whole rollout, tape.backward of the loss, with respect to the joint targets."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main(a, k):
    import mujoco
    import warp as wp
    import newton
    B, H = a.worlds, common.H
    grad = a.mode == "grad"
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    dt = float(m.opt.timestep) / k
    wp.init()
    t0 = time.perf_counter()
    robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
    robot.add_mjcf(str(common.XML), enable_self_collisions=False, parse_visuals=False)
    nq1, nv1 = robot.joint_coord_count, robot.joint_dof_count
    scene = newton.ModelBuilder(up_axis=newton.Axis.Z)
    scene.replicate(robot, B)
    model = scene.finalize(requires_grad=grad)
    solver = newton.solvers.SolverFeatherstone(model, use_tile_gemm=True)
    pipe = newton.CollisionPipeline(model, requires_grad=grad)
    build_s = time.perf_counter() - t0
    assert (nq1, nv1) == (m.nq, m.nv), f"Newton coordinates {nq1}, {nv1} against MuJoCo's {m.nq}, {m.nv}"
    print("Newton: bodies", robot.body_count, "shapes", robot.shape_count, "joints", robot.joint_count, flush=True)
    st = common.states(B)
    q = st["qpos"].astype(np.float32).copy()
    oq = common.tool_z(m) - 2
    q[:, oq + 3:oq + 7] = q[:, [oq + 4, oq + 5, oq + 6, oq + 3]]      # free joint quaternion: Newton's xyzw
    U = common.controls(m, st["ctrl"]).astype(np.float32)             # (H, B, nu) -> joint targets per coordinate
    tq = np.zeros((H, B, nq1), np.float32)
    tq[:] = q[None]
    for i in range(m.nu):
        if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
            tq[:, :, m.jnt_qposadr[m.actuator_trnid[i, 0]]] = U[:, :, i]
    n_states = H * k + 1 if grad else 2
    states = [model.state(requires_grad=grad) for _ in range(n_states)]
    ctrls = [model.control(requires_grad=grad) for _ in range(H)]
    targets = [wp.array(tq[t].ravel(), dtype=float, requires_grad=grad) for t in range(H)]
    cts = [pipe.contacts() for _ in range(H if grad else 1)]
    q0 = wp.array(q.ravel(), dtype=float)
    v0 = wp.array(st["qvel"].astype(np.float32).ravel(), dtype=float)
    loss = wp.zeros(1, dtype=float, requires_grad=True)
    z = common.tool_z(m)

    @wp.kernel
    def loss_k(jq: wp.array[float], jqd: wp.array[float], nq: int, nv: int, zi: int, out: wp.array[float]):
        w = wp.tid()
        s = jq[w * nq + zi]
        for i in range(nv):
            s += 1e-3 * jqd[w * nv + i] * jqd[w * nv + i]
        wp.atomic_add(out, 0, s)

    def start():
        wp.copy(states[0].joint_q, q0)
        wp.copy(states[0].joint_qd, v0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])

    def roll():
        i = 0
        for t in range(H):
            wp.copy(ctrls[t].joint_target_q, targets[t])
            c = cts[t if grad else 0]
            s = states[i] if grad else states[0]
            pipe.collide(s, c)
            for _ in range(k):
                if grad:
                    solver.step(states[i], states[i + 1], ctrls[t], c, dt)
                    i += 1
                else:
                    solver.step(states[0], states[1], ctrls[t], c, dt)
                    states[0], states[1] = states[1], states[0]
        return states[i] if grad else states[0]

    if grad:
        tape = wp.Tape()

        def call():
            start()
            loss.zero_()
            with tape:
                s = roll()
                wp.launch(loss_k, dim=B, inputs=[s.joint_q, s.joint_qd, nq1, nv1, z], outputs=[loss])
            tape.backward(loss)
            g = targets[0].grad
            tape.zero()
            return g
        first, per, ts = common.timeit(call, lambda _: wp.synchronize(), min_s=a.min_s)
        out = None
        start()
        loss.zero_()
        with tape:
            s = roll()
            wp.launch(loss_k, dim=B, inputs=[s.joint_q, s.joint_qd, nq1, nv1, z], outputs=[loss])
        tape.backward(loss)
        g = np.stack([targets[t].grad.numpy() for t in range(H)])
        extra = dict(finite=bool(np.all(np.isfinite(g))), grad_abs_mean=float(np.mean(np.abs(g))))
        tape.zero()
    else:
        def call():
            start()
            return roll()
        call()
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            call()
        graph = cap.graph
        first, per, ts = common.timeit(lambda: wp.capture_launch(graph), lambda _: wp.synchronize(), min_s=a.min_s)
        jq = states[0].joint_q.numpy().reshape(B, nq1)
        extra = dict(finite=bool(np.all(np.isfinite(jq))), **common.plausible(jq[:, z], st["qpos"][:, z]))
    extra.update(build_s=build_s, newton=newton.__version__, warp=wp.__version__, substeps=k, substep_s=dt,
                 solver="SolverFeatherstone")
    common.record(a.out, "Newton", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    k = int(os.environ.get("NEWTON_SUBSTEPS", "8"))
    a = common.args()
    try:
        main(a, k)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "Newton", a.mode, a.worlds, e, substeps=k)
