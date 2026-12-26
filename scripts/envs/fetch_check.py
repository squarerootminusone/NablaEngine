"""envs' fetch-slide against the published environment (gymnasium_robotics' FetchSlide-v4 in MuJoCo C): one control step
from the benchmark's own states, whole episodes under the same actions, gradients against finite differences in MuJoCo C,
and the time per step."""
import argparse
import json
import time
import warnings

warnings.filterwarnings("ignore")
import gymnasium as gym
import gymnasium_robotics
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from nablaengine.envs.env import Task, TaskState
from nablaengine.envs.tasks.fetch import FetchSlide

gym.register_envs(gymnasium_robotics)


def policy(rng, mode, t, d, grip, a, goal, mem):
    """An action from one of four kinds of motion: random, one-directional, wandering, striking the puck to the goal."""
    p, e = d.qpos[a:a + 3], d.site_xpos[grip]
    if mode == 0:
        u = rng.uniform(-1, 1, 3)
    elif mode == 1:
        u = mem["bias"] + 0.3 * rng.normal(size=3)
    elif mode == 2:
        mem["w"] = 0.9 * mem["w"] + 0.45 * rng.normal(size=3)
        u = mem["w"]
    else:
        g = (goal[:2] - p[:2]) / np.linalg.norm(goal[:2] - p[:2])
        back = p[:2] - 0.11 * g
        far = np.linalg.norm(back - e[:2]) > 0.03 and t < 18
        z = 0.5 if far and np.linalg.norm(p[:2] - e[:2]) < 0.1 else 0.425
        if far or t < 6:
            u = np.r_[(back - e[:2]) * 20, (z - e[2]) * 20]
        else:
            u = np.r_[g * mem["speed"], (0.425 - e[2]) * 20]
    return np.r_[np.clip(u, -1, 1), 0.0]


def record(G, a, episodes, seed):
    """The published environment's episodes: states before and after every step, actions, goals, contacts."""
    rng, out = np.random.default_rng(seed), {k: [] for k in ("q", "v", "u", "goal", "qn", "vn", "touch", "r")}
    grip = G.model.site("robot0:grip").id
    puck = G.model.geom("object0").id
    for ep in range(episodes):
        G.reset(seed=seed * 1000 + ep)
        mem = dict(bias=rng.uniform(-1, 1, 3), w=np.zeros(3), speed=rng.uniform(0.6, 1))
        for t in range(50):
            u = policy(rng, ep % 4, t, G.data, grip, a, G.goal, mem)
            q, v = G.data.qpos.copy(), G.data.qvel.copy()
            _, r, _, _, _ = G.step(u)
            c = G.data.contact
            fingers = [G.model.geom(f"robot0:{s}_gripper_finger_link").id for s in "lr"]
            hit = any((x == puck and y in fingers) or (y == puck and x in fingers) for x, y in zip(c.geom1, c.geom2))
            for k, x in zip(out, (q, v, u, G.goal.copy(), G.data.qpos.copy(), G.data.qvel.copy(), hit, r)):
                out[k].append(x)
    return {k: np.array(x) for k, x in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="touching", choices=("touching", "all"))
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--grad-states", type=int, default=64)
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    G = gym.make("FetchSlide-v4").unwrapped
    t0 = time.time()
    env = Task(FetchSlide(a.pairs))
    sp, rep = env.spec, dict(pairs=a.pairs, npair=int(env.model.npair), nv=int(env.nv), build_s=time.time() - t0)
    A, nq0, nv0 = sp.puck_q, sp.nq0, sp.nv0
    R = record(G, A, a.episodes, 1)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    grip = env.kin.site("robot0:grip")

    def state(q, v, goal, warm=None):
        n = len(q)
        tgt = np.tile(np.r_[sp.grip0, 1, 0, 0, 0], (n, 1))
        return TaskState(f32(np.c_[q, tgt]), f32(np.c_[v, np.zeros((n, 6))]), jnp.zeros((n, env.warm_words)),
                         jnp.zeros(n, jnp.int32), {"goal": f32(goal)})

    step = jax.jit(env.step)
    s = step(state(R["q"], R["v"], R["goal"]), f32(R["u"]))
    q = np.asarray(s.qpos, float)[:, :nq0]
    gx = np.asarray(env.kin.fk(env.o, s.qpos, s.qvel).site_xpos(grip), float)
    d = mujoco.MjData(G.model)
    gc = []
    for w in range(len(q)):
        d.qpos[:] = R["qn"][w]
        mujoco.mj_kinematics(G.model, d)
        gc.append(d.site_xpos[G.model.site("robot0:grip").id].copy())
    st = lambda x: dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x)), n=len(x)) if len(x) else None
    eg, ep = np.abs(gx - gc).max(1), np.abs(q[:, A:A + 3] - R["qn"][:, A:A + 3]).max(1)
    ev = np.abs(np.asarray(s.qvel, float)[:, nv0 - 6:nv0 - 3] - R["vn"][:, nv0 - 6:nv0 - 3]).max(1)
    hit = R["touch"].astype(bool)
    rep["one_step"] = dict(gripper_m=st(eg), puck_m_free=st(ep[~hit]), puck_m_pushed=st(ep[hit]),
                           puck_mps_free=st(ev[~hit]), puck_mps_pushed=st(ev[hit]))
    rw = np.asarray(env.reward(s, f32(R["u"]), None)[0]) - 1.0
    rep["reward_differs"] = [int((rw != R["r"]).sum()), len(rw)]

    # whole episodes from the benchmark's resets under its actions
    E = lambda k: R[k].reshape(a.episodes, 50, -1)
    s = state(E("q")[:, 0], E("v")[:, 0], E("goal")[:, 0])
    dp, end = [], []
    for t in range(50):
        s = step(s, f32(E("u")[:, t]))
        dp.append(np.linalg.norm(np.asarray(s.qpos, float)[:, A:A + 2] - E("qn")[:, t, A:A + 2], axis=1))
    dp = np.array(dp)
    rep["episodes"] = {name: st(dp[-1][np.arange(a.episodes) % 4 == k]) for k, name in
                       enumerate(("random", "one_direction", "wandering", "striking"))}
    rep["finite"] = bool(np.isfinite(np.asarray(s.qpos)).all())

    # gradients of the puck's and gripper's next state in the action and the puck's velocity
    h = env.original
    mm = h.__copy__()
    # (C scales its tolerance by the mean inertia, the heavy target body included)
    mm.opt.tolerance, mm.opt.ls_tolerance, mm.opt.iterations, mm.opt.ls_iterations = 1e-22, 1e-10, 200, 100
    rng = np.random.default_rng(3)
    pick = np.concatenate([rng.permutation(np.nonzero(x)[0])[:a.grad_states // 2] for x in (hit, ~hit)])
    W = rng.normal(size=(len(pick), 9))
    S0 = state(R["q"][pick], R["v"][pick], R["goal"][pick])

    def loss(u, v3):
        s0 = S0._replace(qvel=S0.qvel.at[:, nv0 - 6:nv0 - 3].set(v3))
        s1 = env.step(s0, u)
        F = env.kin.fk(env.o, s1.qpos, s1.qvel)
        y = jnp.concatenate([s1.qpos[:, A:A + 3], s1.qvel[:, nv0 - 6:nv0 - 3] * 0.1, F.site_xpos(grip)], -1)
        return jnp.sum(y * f32(W))

    u0, v0 = np.clip(R["u"][pick], -0.95, 0.95), R["v"][pick][:, nv0 - 6:nv0 - 3]
    gu, gv = (np.asarray(x, float) for x in jax.jit(jax.grad(loss, (0, 1)))(f32(u0), f32(v0)))
    dd = mujoco.MjData(mm)
    b, sg = h.body("robot0:gripper_link").id, h.site("robot0:grip").id

    def c_loss(w, u, v3):
        i = pick[w]
        mujoco.mj_resetData(mm, dd)
        dd.qpos[:nq0], dd.qvel[:nv0] = R["q"][i], R["v"][i]
        dd.qvel[nv0 - 6:nv0 - 3] = v3
        dd.qpos[nq0 + 3] = 1
        mujoco.mj_kinematics(mm, dd)
        tq = dd.xquat[b] + np.array([1.0, 0, 1, 0])
        dd.qpos[nq0:] = np.r_[dd.xpos[b] + sp.REACH * u[:3], tq / np.linalg.norm(tq)]
        mujoco.mj_step(mm, dd, nstep=20)
        dd.qpos[sp.finger_q] = 0
        mujoco.mj_kinematics(mm, dd)
        return W[w] @ np.r_[dd.qpos[A:A + 3], dd.qvel[nv0 - 6:nv0 - 3] * 0.1, dd.site_xpos[sg]]

    # (the puck's contact points jump under tiny changes: the better of two steps, both far above the jumps; its vertical
    # speed is left out, a step of it lifts the puck off the table)
    eu, evv = [], []
    for w in range(len(pick)):
        du, dv = [], []
        for eps in (1e-4, 1e-3):
            fu = [(c_loss(w, u0[w] + eps * e, v0[w]) - c_loss(w, u0[w] - eps * e, v0[w])) / (2 * eps) for e in np.eye(4)[:3]]
            fv = [(c_loss(w, u0[w], v0[w] + eps * e) - c_loss(w, u0[w], v0[w] - eps * e)) / (2 * eps) for e in np.eye(3)[:2]]
            du.append(np.abs(gu[w, :3] - fu).max() / max(np.abs(fu).max(), 1e-3))
            dv.append(np.abs(gv[w, :2] - fv).max() / max(np.abs(fv).max(), 1e-3))
        eu.append(min(du))
        evv.append(min(dv))
    n1 = int(hit[pick].sum())
    rep["gradient_vs_C"] = dict(action_pushed=st(eu[:n1]), action_free=st(eu[n1:]), puck_velocity_pushed=st(evv[:n1]),
                                puck_velocity_free=st(evv[n1:]))

    # time per control step, forward and with the gradient of a 12-step rollout
    s = env.reset(jax.random.PRNGKey(0), a.worlds)
    U = jax.random.uniform(jax.random.PRNGKey(1), (12, a.worlds, 4), minval=-1, maxval=1)

    def roll(U, s):
        for t in range(12):
            s = env.step(s, U[t])
        return jnp.sum(s.qpos[:, A:A + 3]), s

    f, g = jax.jit(roll), jax.jit(jax.value_and_grad(roll, has_aux=True))
    for name, fn in (("forward", f), ("forward_and_gradient", g)):
        jax.block_until_ready(fn(U, s))
        t0 = time.time()
        for _ in range(5):
            jax.block_until_ready(fn(U, s))
        rep[f"ms_per_control_step_{name}"] = (time.time() - t0) / 5 / 12 * 1e3
    gr = np.abs(np.asarray(g(U, s)[1])).max((0, 2))
    rep["rollout_gradient"] = dict(finite=bool(np.isfinite(gr).all()), worlds_over_1=int((gr > 1).sum()),
                                   **st(gr))
    from nablaengine import jax_ffi
    rep["diagnostics"] = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in jax_ffi.read_diagnostics().items()}
    txt = json.dumps(rep, indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)


if __name__ == "__main__":
    main()
