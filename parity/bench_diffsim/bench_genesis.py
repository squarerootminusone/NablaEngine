"""Genesis (genesis-world, rigid solver), float32: the scene's MJCF as one entity, H scene.step calls with the servo
targets set through control_dofs_position before each; the gradient through Genesis's autograd bridge
(SimOptions(requires_grad=True), scene.backward) with respect to the targets. Genesis reads the MJCF's position servos
(gains, force ranges), not its explicit contact pairs (it collides by contype / conaffinity) nor its fixed tendon (the
inert pad joint's servo is left out). Genesis differentiates only its approximate_implicitfast integrator: the gradient
runs use it, the forward runs MuJoCo's implicitfast as the scene says (GS_APPROX=1: the forward with the approximate
one too)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main(a):
    import mujoco
    import torch
    import genesis as gs
    B = a.worlds
    grad = a.mode == "grad"
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    approx = grad or os.environ.get("GS_APPROX") == "1"
    integ = gs.integrator.approximate_implicitfast if approx else gs.integrator.implicitfast
    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=0)
    t0 = time.perf_counter()
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=float(m.opt.timestep), substeps=1, requires_grad=grad),
        rigid_options=gs.options.RigidOptions(
            iterations=int(m.opt.iterations), ls_iterations=int(m.opt.ls_iterations),
            constraint_solver=gs.constraint_solver.Newton, integrator=integ,
            friction_cone=gs.friction_cone.pyramidal, max_collision_pairs=300),
        show_viewer=False)
    ent = scene.add_entity(gs.morphs.MJCF(file=str(common.XML)))
    scene.build(n_envs=B)
    build_s = time.perf_counter() - t0
    # joints by name: Genesis's qpos / dof order against MuJoCo's
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    gj = {j.name: j for j in ent.joints}
    missing = [n for n in names if n not in gj]
    assert not missing, f"joints Genesis does not have: {missing}"
    extra_j = [n for n in gj if n not in names]
    print("Genesis entity: n_qs", ent.n_qs, "n_dofs", ent.n_dofs, "joints not in the MJCF", extra_j, flush=True)
    assert (ent.n_qs, ent.n_dofs) == (m.nq, m.nv), "Genesis has other coordinates than MuJoCo"
    qmap, vmap = np.zeros(m.nq, np.int64), np.zeros(m.nv, np.int64)
    for j, n in enumerate(names):
        J = gj[n]
        nq = {0: 7, 1: 4, 2: 1, 3: 1}[int(m.jnt_type[j])]
        nv = {0: 6, 1: 3, 2: 1, 3: 1}[int(m.jnt_type[j])]
        qs = list(range(J.q_start - ent.q_start, J.q_start - ent.q_start + nq))
        ds = list(range(J.dof_start - ent.dof_start, J.dof_start - ent.dof_start + nv))
        qmap[m.jnt_qposadr[j]:m.jnt_qposadr[j] + nq] = qs
        vmap[m.jnt_dofadr[j]:m.jnt_dofadr[j] + nv] = ds
    acts = [i for i in range(m.nu) if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)]
    adofs = [int(vmap[m.jnt_dofadr[m.actuator_trnid[i, 0]]]) for i in acts]
    st = common.states(B)
    dev = gs.device
    q0 = np.zeros((B, ent.n_qs), np.float32)
    v0 = np.zeros((B, ent.n_dofs), np.float32)
    q0[:, qmap] = st["qpos"]
    v0[:, vmap] = st["qvel"]
    q0, v0 = torch.tensor(q0, device=dev), torch.tensor(v0, device=dev)
    U = torch.tensor(common.controls(m, st["ctrl"])[:, :, acts].astype(np.float32), device=dev, requires_grad=grad)
    zq = int(qmap[common.tool_z(m)])

    def start():
        ent.set_qpos(q0, zero_velocity=False)
        ent.set_dofs_velocity(v0)

    def roll():
        for t in range(common.H):
            ent.control_dofs_position(U[t], adofs)
            scene.step()
        return ent.get_qpos()

    def fwd():
        start()
        return roll()

    def fwdbwd():
        start()
        q1 = roll()
        loss = q1[:, zq].sum() + 1e-3 * (ent.get_dofs_velocity() ** 2).sum()
        if U.grad is not None:
            U.grad = None
        scene.backward(loss)
        return U.grad

    call = fwdbwd if grad else fwd
    first, per, ts = common.timeit(call, lambda _: torch.cuda.synchronize(), min_s=a.min_s)
    out = call()
    torch.cuda.synchronize()
    extra = dict(build_s=build_s, integrator=str(integ), genesis=gs.__version__, torch=torch.__version__, iterations=int(m.opt.iterations),
                 actuated_dofs=len(adofs), finite=bool(torch.isfinite(out).all()) if out is not None else False,
                 kp=[float(x) for x in ent.get_dofs_kp()[adofs[:3]].cpu().numpy().ravel()[:3]] if hasattr(ent, "get_dofs_kp") else None)
    if grad:
        extra["grad_abs_mean"] = float(out.abs().mean()) if out is not None else None
    else:
        extra.update(common.plausible(out[:, zq].cpu().numpy(), st["qpos"][:, common.tool_z(m)]))
    common.record(a.out, "Genesis", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "Genesis", a.mode, a.worlds, e)
