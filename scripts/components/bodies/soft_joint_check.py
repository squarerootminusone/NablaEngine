"""DK_SOFT_JOINT check: a hinge and a slide with a hardening spring (k q + k3 q^3) and a frictionloss bound that grows
with the spring force (frictionloss + eta |k q + k3 q^3|), loaded and unloaded by a motor torque, in the forest engine
against MuJoCo C (float64) running the same model, its spring's cubic term as qfrc_applied and its frictionloss reset
from the step's start position every step (the engine's semantics: the bound is a constant of the solve).

Reported per world (one load amplitude each) and joint: the largest gap of q over the cycle against MuJoCo C's peak
|q|, the loop area (energy lost) of both, and the step's VJP against the engine's own central differences at a loaded
state (on the frictionloss rows' linear pieces, where the bound's position term acts), along random directions of
(qpos, qvel, ctrl). Exit status 0 when every gate passes (GATE_Q, GATE_LOOP, GATE_GRAD), 1 otherwise.

  DK_SOFT_JOINT=1 PYTHONPATH=src python scripts/components/bodies/soft_joint_check.py --out runs/soft_joint.json
"""

import argparse
import json
import os
import sys

import numpy as np

H = 0.002   # --h overrides (P2P's substep is 1/150 s)
GATE_Q, GATE_LOOP, GATE_GRAD = 0.02, 0.05, 0.02     # share of the peak |q|, of the loop, median relative VJP error
JOINTS = dict(hinge=dict(k=0.6, k3=40.0, eta=0.3, f0=0.002, amp=(0.05, 0.12, 0.2)),
              slide=dict(k=150.0, k3=2e6, eta=0.4, f0=0.05, amp=(2.0, 5.0, 9.0)))


def toy_xml(k3_scale=1.0, eta_scale=1.0):
    j = {n: dict(v, k3=v["k3"] * k3_scale, eta=v["eta"] * eta_scale, f0=v["f0"] if eta_scale > 0 else 0.0)
         for n, v in JOINTS.items()}   # (no eta: no frictionloss rows, whose stick / slip switches are kinks)
    sol = 'solreffriction="0.02 1" solimpfriction="0.9999 0.9999 0.001"'
    return f"""<mujoco><compiler angle="radian"/><size nuser_jnt="2"/>
<option timestep="{H}" integrator="implicitfast" gravity="0 0 0"/>
<worldbody>
<body name="free" pos="0.5 0 0.3"><freejoint/><geom type="box" size="0.02 0.02 0.02" mass="0.05" contype="0"
  conaffinity="0"/></body>
<body name="h" pos="0 0 0.3"><joint name="hinge" type="hinge" axis="0 0 1" stiffness="{j['hinge']['k']}"
  frictionloss="{j['hinge']['f0']}" damping="0.001" {sol} user="{j['hinge']['k3']} {j['hinge']['eta']}"/>
  <geom type="box" size="0.03 0.005 0.005" mass="0.02" contype="0" conaffinity="0"/></body>
<body name="s" pos="0.2 0 0.3"><joint name="slide" type="slide" axis="1 0 0" stiffness="{j['slide']['k']}"
  frictionloss="{j['slide']['f0']}" damping="0.05" {sol} user="{j['slide']['k3']} {j['slide']['eta']}"/>
  <geom type="sphere" size="0.01" mass="0.02" contype="0" conaffinity="0"/></body>
</worldbody>
<actuator><motor name="hinge" joint="hinge" ctrlrange="-10 10"/><motor name="slide" joint="slide" ctrlrange="-50 50"/>
</actuator></mujoco>"""


def load(t, amp, T):
    """A triangle from 0 to amp over T, back to 0 over T, then 0."""
    return amp * max(0.0, 1.0 - abs(t - T) / T)


def ctrl_table(steps, T):
    amps = np.array([[JOINTS["hinge"]["amp"][w], JOINTS["slide"]["amp"][w]] for w in range(3)])
    return np.array([[[load(i * H, a, T) for a in amps[w]] for w in range(3)] for i in range(steps)])   # (S, B, 2)


def run_mujoco(xml, U):
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    sj = [j for j in range(m.njnt) if m.jnt_type[j] in (2, 3)]          # the soft hinge and slide
    dof = np.array([m.jnt_dofadr[j] for j in sj])
    qad = np.array([m.jnt_qposadr[j] for j in sj])
    k, k3, eta = m.jnt_stiffness[sj].copy(), m.jnt_user[sj, 0].copy(), m.jnt_user[sj, 1].copy()
    f0, c0 = m.dof_frictionloss[dof].copy(), m.dof_damping[dof].copy()
    out = []
    for w in range(U.shape[1]):
        d = mujoco.MjData(m)
        qs = []
        for i in range(U.shape[0]):
            q, v, h = d.qpos[qad].copy(), d.qvel[dof].copy(), m.opt.timestep
            dp = q + h * v                                   # the engine's spring: backward Euler at d + h v
            lim = m.jnt_limited[sj].astype(bool)               # (held inside a limited joint's range)
            dp = np.where(lim, np.clip(dp, m.jnt_range[sj, 0], m.jnt_range[sj, 1]), dp)
            kt = k + 3 * k3 * dp ** 2
            d.qfrc_applied[dof] = -(k * dp + k3 * dp ** 3) + k * q + h * kt * v   # (MuJoCo's own -k q, -h kt v undone)
            m.dof_frictionloss[dof] = f0 + eta * np.abs(k * q + k3 * q ** 3)
            m.dof_damping[dof] = c0 + h * kt                 # h^2 kt in M + h D
            d.ctrl[:] = U[i, w]
            mujoco.mj_step(m, d)
            qs.append(d.qpos[qad].copy())
        m.dof_frictionloss[dof], m.dof_damping[dof] = f0, c0
        out.append(np.array(qs))
    return np.stack(out, 1)   # (S, B, 2)


def engine_setup(xml):
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from nablaengine.model import topology
    from nablaengine.envs import convert
    m = convert.to_engine(xml, {}).model
    topology.no_com_body(m)
    jax_ffi.init(model=m, foot_pairs=[])
    RD = jax_ffi.real_dtype()
    return m, jax_ffi, RD, jnp


QAD = [7, 8]   # the hinge's and the slide's qpos (after the free body's 7)


def run_engine(xml, U, iterations):
    import jax
    m, jax_ffi, RD, jnp = engine_setup(xml)
    B = U.shape[1]
    q = jnp.asarray(np.tile(m.qpos0, (B, 1)), RD)
    v = jnp.zeros((B, m.nv), RD)
    w = jnp.zeros((B, jax_ffi.warm_words()), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jax_ffi._com_words()), RD)
    step = jax.jit(lambda q, v, w, c: jax_ffi.step(q, v, w, c, fr, com, iterations=iterations, substeps=1))
    qs = []
    for i in range(U.shape[0]):
        q, v, w = step(q, v, w, jnp.asarray(U[i], RD))
        qs.append(np.asarray(q, np.float64)[:, QAD])
    return np.array(qs), (m, jax_ffi, RD, jnp, fr, com, q, v, w)


def loop_area(q, u):
    """Energy lost over the cycle, the integral of u dq (closed loop: back near 0 at the end)."""
    return float(np.sum(0.5 * (u[1:] + u[:-1]) * np.diff(q)))


def grad_check(xml, U, iterations, n_dir, eps, point, seed=0):
    """At the load's peak (frictionloss rows saturated while the spring winds up), one step's VJP of r . (q', v') over
    (qpos, qvel, ctrl) against central differences of the same step, per world."""
    import jax
    m, jax_ffi, RD, jnp = engine_setup(xml)
    B = U.shape[1]
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jax_ffi._com_words()), RD)
    q = jnp.asarray(np.tile(m.qpos0, (B, 1)), RD)
    v = jnp.zeros((B, m.nv), RD)
    w = jnp.zeros((B, jax_ffi.warm_words()), RD)
    step = jax.jit(lambda q, v, w, c: jax_ffi.step(q, v, w, c, fr, com, iterations=iterations, substeps=1))
    i_pk = int(point * U.shape[0])     # (0.267: on the way up, before the peak, rows saturated; 0.4: unloading)
    for i in range(i_pk):
        q, v, w = step(q, v, w, jnp.asarray(U[i], RD))
    c0 = jnp.asarray(U[i_pk], RD)
    rng = np.random.default_rng(seed)
    rq = jnp.asarray(rng.standard_normal((B, m.nq)), RD)
    rv = jnp.asarray(rng.standard_normal((B, m.nv)) * H, RD)

    def loss(qq, vv, cc):
        q1, v1, _ = jax_ffi.step(qq, vv, w, cc, fr, com, iterations=iterations, substeps=1)
        return jnp.sum(rq * q1, axis=1) + jnp.sum(rv * v1, axis=1)

    gq, gv, gc = jax.grad(lambda a, b, c: jnp.sum(loss(a, b, c)), argnums=(0, 1, 2))(q, v, c0)
    lf = jax.jit(loss)
    qa, va = np.abs(np.asarray(q)) + 1e-3, np.abs(np.asarray(v)) + 1e-2
    ca = np.abs(np.asarray(c0)) + 1e-3
    errs = [[] for _ in range(B)]
    blk = {k: [[] for _ in range(B)] for k in ("q", "v", "u")}
    J = lambda s: jnp.asarray(s, RD)
    G = dict(q=np.asarray(gq), v=np.asarray(gv), u=np.asarray(gc))
    for _ in range(n_dir):
        dq, dv, dc = (rng.standard_normal(x.shape) * x for x in (qa, va, ca))
        dq[:, :7] = 0.0    # not the free body (its quaternion's perturbation leaves the unit sphere)
        dv[:, :6] = 0.0
        an = (np.sum(G["q"] * dq, 1) + np.sum(G["v"] * dv, 1) + np.sum(G["u"] * dc, 1))
        fd = (np.asarray(lf(q + eps * J(dq), v + eps * J(dv), c0 + eps * J(dc)))
              - np.asarray(lf(q - eps * J(dq), v - eps * J(dv), c0 - eps * J(dc)))) / (2 * eps)
        for b in range(B):
            errs[b].append(float(abs(an[b] - fd[b]) / max(abs(fd[b]), abs(an[b]), 1e-12)))
        for k, dd in (("q", dq), ("v", dv), ("u", dc)):   # one block at a time
            z = [np.zeros_like(dq), np.zeros_like(dv), np.zeros_like(dc)]
            z[("q", "v", "u").index(k)] = dd
            a1 = np.sum(G[k] * dd, 1)
            f1 = (np.asarray(lf(q + eps * J(z[0]), v + eps * J(z[1]), c0 + eps * J(z[2])))
                  - np.asarray(lf(q - eps * J(z[0]), v - eps * J(z[1]), c0 - eps * J(z[2])))) / (2 * eps)
            for b in range(B):
                blk[k][b].append(float(abs(a1[b] - f1[b]) / max(abs(f1[b]), abs(a1[b]), 1e-12)))
    out = [dict(median=round(float(np.median(e)), 6), max=round(float(np.max(e)), 6),
                **{f"{k}_median": round(float(np.median(blk[k][b])), 6) for k in blk}) for b, e in enumerate(errs)]
    return out, str(RD)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=float, default=1.0, help="the load's rise time, s")
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--grad", type=int, default=16, help="random directions of the VJP check (0: none)")
    ap.add_argument("--grad_eps", type=float, default=1e-3)
    ap.add_argument("--h", type=float, default=0.002, help="the step, s")
    ap.add_argument("--k3_scale", type=float, default=1.0)
    ap.add_argument("--eta_scale", type=float, default=1.0)
    ap.add_argument("--point", type=float, default=0.4, help="the gradient check's state, a share of the run")
    a = ap.parse_args()
    global H
    H = a.h
    if os.environ.get("DK_SOFT_JOINT") != "1":
        sys.exit("soft_joint_check: set DK_SOFT_JOINT=1")
    if os.environ.get("DK_FP64") == "1":
        import jax
        jax.config.update("jax_enable_x64", True)
    xml = toy_xml(a.k3_scale, a.eta_scale)
    steps = int(3 * a.T / H)
    U = ctrl_table(steps, a.T)
    qm = run_mujoco(xml, U)
    qe, _ = run_engine(xml, U, a.iterations)
    rows, ok = [], True
    for w in range(U.shape[1]):
        for j, name in enumerate(("hinge", "slide")):
            pk = float(np.abs(qm[:, w, j]).max())
            gap = float(np.abs(qe[:, w, j] - qm[:, w, j]).max()) / max(pk, 1e-12)
            lm, le = loop_area(qm[:, w, j], U[:, w, j]), loop_area(qe[:, w, j], U[:, w, j])
            dl = (le - lm) / max(abs(lm), 1e-12)
            good = gap <= GATE_Q and abs(dl) <= GATE_LOOP
            ok &= good
            rows.append(dict(world=w, joint=name, load=JOINTS[name]["amp"][w], peak_q=round(pk, 6),
                             q_gap=round(gap, 5), loop_mujoco=round(lm, 7), loop_engine=round(le, 7),
                             loop_err=round(dl, 5), status="pass" if good else "FAIL"))
    res = dict(rows=rows, gates=dict(q=GATE_Q, loop=GATE_LOOP, grad=GATE_GRAD))
    if a.grad:
        g, rd = grad_check(xml, U, a.iterations, a.grad, a.grad_eps, a.point)
        res["grad"], res["real_dtype"] = g, rd
        for b, e in enumerate(g):
            e["status"] = "pass" if e["median"] <= GATE_GRAD else "FAIL"
            ok &= e["status"] == "pass"
    res["ok"] = bool(ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for r in rows:
        print(r)
    print("grad", res.get("grad"), "ok", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
