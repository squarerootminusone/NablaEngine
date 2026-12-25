"""Rewarped (Xing et al., ICLR 2025, github.com/rewarped/rewarped: differentiable multiphysics on warp.sim), float32,
with the settings of its own Allegro hand task: its patched warp.sim (parse_mjcf, ModelBuilder, FeatherstoneIntegrator,
collide), Featherstone with 32 substeps per step (here 0.21 ms; Rewarped's hand runs 0.13 ms), angular damping 0.01,
penalty contacts ke 500, kd 100, kf 100, mu 0.5, collision at every substep as Rewarped does. The MJCF's servos become
joint-target drives with MuJoCo's kp and kv (Rewarped's MJCF importer reads no actuators); floating=None keeps the
tool's free joint (False would weld it to the world). Gradient: one wp.Tape over
the rollout, tape.backward of the loss, with respect to the joint targets.

It needs warp-lang 1.3.3 (warp.sim was removed from later Warp); its pinned usd-core 24.5 has no aarch64 / Python 3.12
wheel, so it is installed with --no-deps (USD is only for rendering)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

K = int(os.environ.get("REWARPED_SUBSTEPS", "32"))
NO_CONTACT = os.environ.get("REWARPED_NO_CONTACT") == "1"          # diagnosis: the articulation alone


def main(a):
    import mujoco
    import warp as wp
    import rewarped  # noqa: F401  (patches warp.sim)
    import warp.sim
    B, H, grad = a.worlds, common.H, a.mode == "grad"
    wp.init()
    dev = os.environ.get("REWARPED_DEVICE") or ("cuda:0" if wp.is_cuda_available() else "cpu")
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    dt = float(m.opt.timestep) / K
    t0 = time.perf_counter()
    robot = wp.sim.ModelBuilder(up_vector=(0.0, 0.0, 1.0))
    wp.sim.parse_mjcf(str(common.XML), robot, up_axis="Z", floating=None, contact_ke=5.0e2, contact_kd=1.0e2,
                      contact_kf=1.0e2, contact_mu=0.5, contact_restitution=0.0, armature_scale=1.0, hide_visuals=True)
    nq1, nv1 = robot.joint_coord_count, robot.joint_dof_count
    assert (nq1, nv1) == (m.nq, m.nv), f"Rewarped coordinates {nq1}, {nv1} against MuJoCo's {m.nq}, {m.nv}"
    # servos -> target drives: joint axis index = dof index for hinge joints
    names = list(robot.joint_name)
    for i in range(m.nu):
        j = int(m.actuator_trnid[i, 0])
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        ax = robot.joint_axis_start[names.index(jn)]
        robot.joint_axis_mode[ax] = wp.sim.JOINT_MODE_TARGET_POSITION
        robot.joint_target_ke[ax] = float(m.actuator_gainprm[i, 0])
        robot.joint_target_kd[ax] = float(-m.actuator_biasprm[i, 2])
    scene = wp.sim.ModelBuilder(up_vector=(0.0, 0.0, 1.0))
    for _ in range(B):
        scene.add_builder(robot, update_num_env_count=True, separate_collision_group=True)
    model = scene.finalize(device=dev, requires_grad=grad)
    model.ground = False
    integ = wp.sim.FeatherstoneIntegrator(model, angular_damping=0.01, update_mass_matrix_every=K)
    build_s = time.perf_counter() - t0
    print("Rewarped: bodies", robot.body_count, "shapes", robot.shape_count, "joints", robot.joint_count,
          "device", dev, flush=True)
    st = common.states(B)
    q = st["qpos"].astype(np.float32).copy()
    oq = common.tool_z(m) - 2
    q[:, oq + 3:oq + 7] = q[:, [oq + 4, oq + 5, oq + 6, oq + 3]]      # free joint quaternion: Warp's xyzw
    U = common.controls(m, st["ctrl"]).astype(np.float32)
    na = len(robot.joint_act)
    act = np.zeros((H, B, na), np.float32)
    for i in range(m.nu):
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[i, 0]))
        act[:, :, robot.joint_axis_start[names.index(jn)]] = U[:, :, i]
    with wp.ScopedDevice(dev):
        n_states = H * K + 1 if grad else 2
        states = [model.state(requires_grad=grad) for _ in range(n_states)]
        ctrls = [model.control() for _ in range(H)]
        targets = [wp.array(act[t].ravel(), dtype=float, requires_grad=grad) for t in range(H)]
        for t in range(H):
            ctrls[t].joint_act = targets[t]
        q0 = wp.array(q.ravel(), dtype=float)
        v0 = wp.array(st["qvel"].astype(np.float32).ravel(), dtype=float)
        loss = wp.zeros(1, dtype=float, requires_grad=True)
    z = common.tool_z(m)

    @wp.kernel
    def loss_k(jq: wp.array(dtype=float), jqd: wp.array(dtype=float), nq: int, nv: int, zi: int,
               out: wp.array(dtype=float)):
        w = wp.tid()
        s = jq[w * nq + zi]
        for i in range(nv):
            s += 1e-3 * jqd[w * nv + i] * jqd[w * nv + i]
        wp.atomic_add(out, 0, s)

    def start():
        wp.copy(states[0].joint_q, q0)
        wp.copy(states[0].joint_qd, v0)
        wp.sim.eval_fk(model, states[0].joint_q, states[0].joint_qd, None, states[0])

    def roll():
        i = 0
        for t in range(H):
            for _ in range(K):
                s0, s1 = (states[i], states[i + 1]) if grad else (states[0], states[1])
                s0.clear_forces()
                if not NO_CONTACT:
                    wp.sim.collide(model, s0)
                integ.simulate(model, s0, s1, dt, control=ctrls[t])
                if grad:
                    i += 1
                else:
                    states[0], states[1] = states[1], states[0]
        return states[i] if grad else states[0]

    with wp.ScopedDevice(dev):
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
            first, per, ts = common.timeit(call, lambda _: wp.synchronize(), min_reps=3, min_s=a.min_s)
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
            first, per, ts = common.timeit(call, lambda _: wp.synchronize(), min_reps=3, min_s=a.min_s)
            call()
            jq = states[0].joint_q.numpy().reshape(B, nq1)
            extra = dict(finite=bool(np.all(np.isfinite(jq))), **common.plausible(jq[:, z], st["qpos"][:, z]))
    extra.update(build_s=build_s, warp=wp.__version__, substeps=K, no_contact=NO_CONTACT, substep_s=dt, device=dev,
                 solver="FeatherstoneIntegrator (Rewarped)")
    common.record(a.out, "Rewarped", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "Rewarped", a.mode, a.worlds, e, substeps=K)
