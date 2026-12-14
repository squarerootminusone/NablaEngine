"""Float64 MuJoCo C reference: free-running rollouts and single control steps, with per-pair contact summaries."""
import mujoco
import numpy as np


def pair_lookup(m):
    """(geom1, geom2) -> contact pair index, both orders."""
    look = {}
    for p in range(m.npair):
        a, b = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        look[(a, b)] = look[(b, a)] = p
    return look


def contact_summary(m, d, look):
    """Per contact pair: number of contacts, summed normal force, smallest distance (0 without contact)."""
    n = np.zeros(m.npair, np.int32)
    f = np.zeros(m.npair)
    dist = np.full(m.npair, np.inf)
    w = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        p = look.get((int(c.geom1), int(c.geom2)), -1)
        if p < 0:
            continue
        n[p] += 1
        if c.efc_address >= 0:
            mujoco.mj_contactForce(m, d, i, w)
            f[p] += w[0]
        dist[p] = min(dist[p], c.dist)
    return n, f, np.where(n > 0, dist, 0.0)   # (no contact: 0)


def _set(m, d, q, v, warm):
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = q, v
    d.qacc_warmstart[:] = warm


NOISE = 1e-7   # absolute error a float32 simulator carries on a pose of order 1 (float32 resolves 6e-8 near 1)


def jitter(rng, x, noise=NOISE):
    return x + noise * rng.standard_normal(x.shape)


def rollout(m, qpos0, qvel0, ctrl, substeps, round_f32=False, noise=0.0, seed=0):
    """Open-loop rollouts of B worlds. Returns states before every control step and after the last (T + 1 entries),
    the warm start before every control step, and the contact summary of each control step's last substep.
    round_f32: store the state as float32 after every control step. noise: also add Gaussian noise of this size to
    positions and velocities after every control step. Together they give the drift MuJoCo shows against itself at
    the precision of a float32 simulator, the floor for any comparison of free-running clips."""
    T, B, _ = ctrl.shape
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    look = pair_lookup(m)
    Q = np.zeros((T + 1, B, m.nq))
    V = np.zeros((T + 1, B, m.nv))
    W = np.zeros((T + 1, B, m.nv))
    N = np.zeros((T, B, m.npair), np.int32)
    F = np.zeros((T, B, m.npair))
    D = np.zeros((T, B, m.npair))
    for b in range(B):
        _set(m, d, qpos0[b].astype(np.float64), qvel0[b].astype(np.float64), 0.0)
        for t in range(T):
            Q[t, b], V[t, b], W[t, b] = d.qpos, d.qvel, d.qacc_warmstart
            d.ctrl[:] = ctrl[t, b]
            for _ in range(substeps):
                mujoco.mj_step(m, d)
            N[t, b], F[t, b], D[t, b] = contact_summary(m, d, look)
            if noise:
                d.qpos[:] = jitter(rng, d.qpos, noise)
                d.qvel[:] = jitter(rng, d.qvel, noise)
            if round_f32:
                d.qpos[:] = d.qpos.astype(np.float32)
                d.qvel[:] = d.qvel.astype(np.float32)
                d.qacc_warmstart[:] = d.qacc_warmstart.astype(np.float32)
        Q[T, b], V[T, b], W[T, b] = d.qpos, d.qvel, d.qacc_warmstart
    return dict(qpos=Q, qvel=V, warm=W, ncon=N, fn=F, dist=D)


POS_ULPS = 0.5   # displacement of collision shapes in the position floor, in float32 units of their distance from the origin
ULP32 = 2.0 ** -23


def one_step(m, qpos, qvel, warm, ctrl, substeps, displace=0.0, seed=0):
    """One control step from each of N given states (already rounded to float32 by the caller). niter: the largest
    number of solver iterations MuJoCo used in a substep (equal to opt.iterations: it stopped at the cap).

    displace > 0: before the step every collision shape is moved by a random vector of displace * 2^-23 * (its
    distance from the world origin). A float32 simulator carries world positions with such an error, two shapes in
    contact get independent ones, and a stiff contact turns the error in depth into a force error. Noise on the
    generalised coordinates does not contain this (1e-7 rad on a finger joint moves a 2 cm link by 2e-9 m)."""
    N_ = len(qpos)
    if displace:
        m = m.__copy__()
        gp0 = m.geom_pos.copy()
        rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    look = pair_lookup(m)
    Q = np.zeros((N_, m.nq))
    V = np.zeros((N_, m.nv))
    Wo = np.zeros((N_, m.nv))
    N = np.zeros((N_, m.npair), np.int32)
    F = np.zeros((N_, m.npair))
    D = np.zeros((N_, m.npair))
    It = np.zeros(N_, np.int32)
    for i in range(N_):
        _set(m, d, qpos[i].astype(np.float64), qvel[i].astype(np.float64), warm[i].astype(np.float64))
        d.ctrl[:] = ctrl[i]
        if displace:
            m.geom_pos[:] = gp0
            mujoco.mj_kinematics(m, d)
            r = np.linalg.norm(d.geom_xpos, axis=1, keepdims=True)
            m.geom_pos[:] = gp0 + rng.standard_normal(gp0.shape) * (displace * ULP32 * r)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
            It[i] = max(It[i], int(d.solver_niter[0]))
        Q[i], V[i], Wo[i] = d.qpos, d.qvel, d.qacc_warmstart
        N[i], F[i], D[i] = contact_summary(m, d, look)
    return dict(qpos=Q, qvel=V, warm=Wo, ncon=N, fn=F, dist=D, niter=It)


def tight(m, iterations=200):
    """A copy with a converged constraint solver (the reference for finite differences)."""
    mm = m.__copy__()
    mm.opt.tolerance = 1e-12
    mm.opt.ls_tolerance = 1e-12
    mm.opt.iterations = max(int(mm.opt.iterations), iterations)
    mm.opt.ls_iterations = 100
    return mm
