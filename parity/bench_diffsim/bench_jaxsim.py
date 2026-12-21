"""JaxSim (ami-iit/jaxsim), float32: the arm and hand as SDF (make_sdf.py: no tool, no table, the joint armature in
the link inertias), fixed base, its relaxed-rigid contacts between the hand's collision points and its ground plane at
the table top's height, with MuJoCo's solref / solimp of the hand (time constant 2 steps as MuJoCo clamps it, d 0.5 to
0.99, width 0.1 mm) and friction 0.5. JaxSim has no servos or gravity compensation: each step applies MuJoCo's servo
law as joint torques (gain * ctrl + bias0 + bias1 * q + bias2 * qdot, clipped to the force range) plus the gravity
torques (MuJoCo compensates the arm and the palm). Semi-implicit Euler at the scene's 6.67 ms. H vmapped js.model.step
calls in a lax.scan; the gradient with jax.value_and_grad. The loss has no tool: the sum of the hand's joint angles plus
1e-3 times the squared joint velocities. JaxSim turns each sphere into points sampled on its lower half (50 by
default, $JAXSIM_COLLISION_SPHERE_POINTS); its contact solve is dense over all points, which at 50 needs more than
the GPU's 96 GB at 1,024 worlds, so the runs use 8 (about 4 per sphere, 130 points per hand)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

SDF = common.HERE / "p2p_sharpa_iiwa_arm_hand.sdf"


def main(a):
    os.environ.setdefault("JAXSIM_COLLISION_SPHERE_POINTS", "8")
    import jax
    import jax.numpy as jnp
    import mujoco
    import jaxsim
    import jaxsim.api as js
    from jaxsim.rbda.contacts import RelaxedRigidContacts, RelaxedRigidContactsParams
    B = a.worlds
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    dt = float(m.opt.timestep)
    t0 = time.perf_counter()
    cp = RelaxedRigidContactsParams.build(time_constant=2 * dt, damping_coefficient=1.0, d_min=0.5, d_max=0.99,
                                          width=1e-4, midpoint=0.5, power=2.0, mu=0.5)
    kw = {}
    try:
        from jaxsim.rbda.actuation import ActuationParams
        kw["actuation_params"] = ActuationParams(enable_friction=False)
    except Exception as e:                              # (older or newer jaxsim without it)
        print("no ActuationParams:", e)
    model = js.model.JaxSimModel.build_from_model_description(
        model_description=SDF, time_step=dt, contact_model=RelaxedRigidContacts.build(), contact_params=cp,
        integrator=js.model.IntegratorType.SemiImplicitEuler, **kw)
    build_s = time.perf_counter() - t0
    jn = list(model.joint_names())
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jn]
    assert min(jid) >= 0, "a joint MuJoCo does not have"
    qa = np.array([m.jnt_qposadr[j] for j in jid])
    va = np.array([m.jnt_dofadr[j] for j in jid])
    act = [int(np.nonzero((m.actuator_trnid[:, 0] == j) & (m.actuator_trntype == 0))[0][0]) for j in jid]
    gain, bias = m.actuator_gainprm[act, 0], m.actuator_biasprm[act, :3]
    frc = m.actuator_forcerange[act]
    st = common.states(B)
    U = common.controls(m, st["ctrl"])[:, :, act]
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    gain, b0, b1, b2, lo, hi = (f32(x) for x in (gain, bias[:, 0], bias[:, 1], bias[:, 2], frc[:, 0], frc[:, 1]))
    q0, v0, U = f32(st["qpos"][:, qa]), f32(st["qvel"][:, va]), f32(U)
    hand = jnp.asarray([n.startswith("left_") for n in jn])
    data0 = jax.vmap(lambda q, v: js.data.JaxSimModelData.build(model=model, joint_positions=q, joint_velocities=v))(q0, v0)

    def one(data, u):
        q, v = data.joint_positions, data.joint_velocities
        tau = jnp.clip(gain * u + b0 + b1 * q + b2 * v, lo, hi)
        g = js.model.free_floating_gravity_forces(model=model, data=data)[-len(jn):]
        return js.model.step(model=model, data=data, joint_force_references=tau + g), None

    step = jax.vmap(one)

    def roll(data, U):
        return jax.lax.scan(lambda d, u: step(d, u), data, U)[0]

    def loss(U, data):
        d1 = roll(data, U)
        return jnp.sum(jnp.where(hand, d1.joint_positions, 0.0)) + 1e-3 * jnp.sum(d1.joint_velocities ** 2)

    if a.mode == "fwd":
        f = jax.jit(roll)
        call = lambda: f(data0, U).joint_positions
    else:
        f = jax.jit(jax.value_and_grad(loss))
        call = lambda: f(U, data0)
    first, per, ts = common.timeit(call, jax.block_until_ready, min_s=a.min_s)
    out = call()
    extra = dict(build_s=build_s, jaxsim=jaxsim.__version__, jax=jax.__version__, dofs=len(jn),
                 contact="relaxed rigid, ground plane only", integrator="semi-implicit Euler",
                 sphere_points=int(os.environ["JAXSIM_COLLISION_SPHERE_POINTS"]),
                 peak_bytes=jax.devices()[0].memory_stats().get("peak_bytes_in_use"))
    if a.mode == "fwd":
        q1 = np.asarray(out)
        dev = np.abs(q1 - np.asarray(q0)).max(1)
        extra.update(finite=bool(np.all(np.isfinite(q1))), joint_moved_max_median=float(np.median(dev)),
                     joint_moved_02rad=float(np.mean(~np.isfinite(dev) | (dev > 0.2))))
    else:
        g = np.asarray(out[1])
        extra.update(finite=bool(np.all(np.isfinite(g))), grad_abs_mean=float(np.mean(np.abs(g))))
    common.record(a.out, "JaxSim", a.mode, B, first, per, ts, **extra)


if __name__ == "__main__":
    a = common.args()
    try:
        main(a)
    except Exception as e:
        import traceback
        traceback.print_exc()
        common.fail(a.out, "JaxSim", a.mode, a.worlds, e)
