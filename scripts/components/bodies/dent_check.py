"""forest_engine.dent check: a squash ball (sphere, 6 whole-body modes, a soft law per contact) squeezed by six
fingertip spheres on position-controlled slides (+-x, +-y, +-z), no gravity, against a numpy equilibrium of the same
model (modes, laws, sphere-sphere normals along the line of centres).

Worlds: (0) z 2 mm, x and y 0.5 mm; (1) all 1 mm; (2) z 3 mm, x and y at the rigid surface (they touch only through
the bulge: the margin's reach and the dropped-contact rule). After settling, per finger: the actuator force
kp (target - q) against the numpy normal force at the engine's own finger and ball positions, and the modes against
numpy's. Then one step's VJP against central differences at a loaded state (random directions of qpos, qvel, ctrl;
the free joint's quaternion left out). condim 1 (frictionless rows) by default, --condim 3 the pyramid's 4 rows (the
law's normalisation by the row count).

  DK_SOFT_JOINT=1 PYTHONPATH=src python scripts/components/bodies/dent_check.py --out runs/dent.json
Exit 0 when every gate passes (GATE_F share of the largest finger force, GATE_Q of the largest mode, GATE_GRAD the
median relative VJP error).
"""
import argparse
import json
import os
import sys

import numpy as np

R, RF, MASS = 0.02, 0.0075, 0.024
KAPPA = (72866.4 + 12264.6, 14263.6)          # breathing (rubber + air), quadrupole: N/m (deform/out/ball_rig_fit.json)
LAWS = [(0.0075, 3.841e4, 1.291), (0.0095, 5.029e4, 1.318), (0.0, 7.878e5, 1.623)]  # partner radius (0: flat), a, p
KP = 2e4
DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
DEPTH_MM = np.array([[0.5, 0.5, 0.5, 0.5, 2.0, 2.0], [1.0] * 6, [0.0, 0.0, 0.0, 0.0, 3.0, 3.0]])
GATE_F, GATE_Q, GATE_GRAD = 0.02, 0.03, 0.02


def ball_xml(condim, h, damping, armature, mu=0.5):
    names = ["m0", "m1", "m2", "m3", "m4", "m5"]
    jnt = lambda n, k: (f'<joint name="{n}" type="slide" axis="0 0 1" stiffness="{k}" damping="{damping}" '
                        f'armature="{armature}" user="1e-6 0"/>')
    kap = [KAPPA[0]] + [KAPPA[1]] * 5
    tiny = '<inertial pos="0 0 0" mass="1e-6" diaginertia="1e-12 1e-12 1e-12"/>'
    inner = (f'<geom name="ball" type="sphere" size="{R}" mass="{MASS}" condim="{condim}" friction="{mu} 0.005 0.0001" '
             f'margin="0.002"/>')
    for i in reversed(range(6)):
        inner = f'<body name="b{names[i]}">{"" if i == 5 else tiny}{jnt(names[i], kap[i])}{inner}</body>'
    fingers, acts = [], []
    for i, e in enumerate(DIRS):
        p = (R + RF + 0.004) * e                          # the slide's zero: 4 mm off the rest surface
        ax = -e
        fingers.append(f'<body name="f{i}" pos="{p[0]} {p[1]} {p[2]}"><joint name="f{i}" type="slide" '
                       f'axis="{ax[0]} {ax[1]} {ax[2]}" damping="60" range="-0.01 0.02"/>'
                       f'<geom type="sphere" size="{RF}" mass="0.1" condim="{condim}" friction="{mu} 0.005 0.0001"/>'
                       f'</body>')
        acts.append(f'<position name="a{i}" joint="f{i}" kp="{KP}" ctrlrange="-0.01 0.02"/>')
    law = " ".join(f"{r} {a} {p}" for r, a, p in LAWS)
    return f"""<mujoco><size nuser_jnt="2"/>
<option timestep="{h}" integrator="implicitfast" gravity="0 0 0" cone="pyramidal"/>
<custom><numeric name="dent_modes:ball" data="1"/><numeric name="dent_law:ball" data="{law}"/></custom>
<worldbody><body name="obj"><freejoint/>{tiny}{inner}</body>{''.join(fingers)}</worldbody>
<actuator>{''.join(acts)}</actuator></mujoco>"""


def sh(e):
    x, y, z = e
    c, c20, y00 = 1.0925484305920792, 0.31539156525252005, 0.28209479177387814
    return np.array([y00, c * x * y, c * y * z, c20 * (3 * z * z - 1), c * x * z, 0.5 * c * (x * x - y * y)])


def law(r):
    t = np.array(LAWS)
    for rr, a, p in t:
        if abs(rr - r) < 1e-9:
            return a, p
    raise ValueError(r)


def numpy_eq(cen, t0):
    """Ball translation t and modes q in equilibrium with fingertip centres cen (6, 3), the ball not rotated: forces."""
    kap = np.array([KAPPA[0]] + [KAPPA[1]] * 5)
    a, p = law(RF)

    def state(x):
        q, t = x[:6], x[6:]
        v = cen - t
        dist = np.linalg.norm(v, axis=1)
        n = v / dist[:, None]
        Y = np.array([sh(e) for e in n])                  # (6 fingers, 6 modes)
        dl = R + RF - dist + Y @ q
        f = np.where(dl > 0, a * np.maximum(dl, 0) ** p, 0.0)
        return np.concatenate([kap * q + Y.T @ f, n.T @ f]), f, q, n

    x = np.concatenate([np.zeros(6), t0])
    for _ in range(80):
        r = state(x)[0]
        J = np.zeros((9, 9))
        for k in range(9):
            e = np.zeros(9)
            e[k] = 1e-10
            J[:, k] = (state(x + e)[0] - state(x - e)[0]) / 2e-10
        dx = np.linalg.lstsq(J, -r, rcond=1e-12)[0]
        x = x + dx
        if np.max(np.abs(dx)) < 1e-14:
            break
    _, f, q, n = state(x)
    return f, q, x[6:], n


def setup(xml):
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from nablaengine.model import topology
    from nablaengine.envs import convert
    from nablaengine.components.bodies import deformable as dent
    m = convert.to_engine(xml, {}).model
    dent.prepare(m)
    topology.no_com_body(m)
    jax_ffi.init(model=m, foot_pairs=[])
    return m, jax_ffi, jax_ffi.real_dtype(), jnp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--condim", type=int, default=1)
    ap.add_argument("--h", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--damping", type=float, default=50.0, help="mode damping (fast settling)")
    ap.add_argument("--armature", type=float, default=0.12)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--every", type=int, default=1000, help="progress print interval (steps)")
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--grad", type=int, default=16)
    ap.add_argument("--grad_eps", type=float, default=1e-3)
    a = ap.parse_args()
    if os.environ.get("DK_SOFT_JOINT") != "1":
        sys.exit("dent_check: set DK_SOFT_JOINT=1 (the modes' implicit springs)")
    import jax
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    xml = ball_xml(a.condim, a.h, a.damping, a.armature, a.mu)
    m, jf, RD, jnp = setup(xml)
    B = len(DEPTH_MM)
    fq = np.array([m.jnt_qposadr[m.joint(f"f{i}").id] for i in range(6)])
    mq = np.array([m.jnt_qposadr[m.joint(f"m{i}").id] for i in range(6)])
    U = 0.004 + DEPTH_MM * 1e-3                           # the slide travel that reaches each depth (rigid ball at 0)
    q = jnp.asarray(np.tile(m.qpos0, (B, 1)), RD)
    v = jnp.zeros((B, m.nv), RD)
    w = jnp.zeros((B, jf.warm_words()), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jf._com_words()), RD)
    step = jax.jit(lambda q, v, w, c: jf.step(q, v, w, c, fr, com, iterations=a.iterations, substeps=1))
    ramp = min(a.steps // 3, 500)
    for i in range(a.steps):
        c = U * min(1.0, (i + 1) / ramp)
        q, v, w = step(q, v, w, jnp.asarray(c, RD))
        if (i + 1) % a.every == 0:
            qq = np.asarray(q, np.float64)
            vv = np.abs(np.asarray(v, np.float64)[0])
            print(f"step {i + 1}: finger forces {np.round(KP * (U[0] - qq[0, fq]), 4).tolist()}  q3 {qq[0, mq[3]]:.6e}  "
                  f"|v| ball lin {vv[:3].max():.1e} ang {vv[3:6].max():.1e} modes {vv[6:12].max():.1e} "
                  f"fingers {vv[12:18].max():.1e}  ball quat {np.round(qq[0, 3:7], 5).tolist()}", flush=True)
    qn, vn = np.asarray(q, np.float64), np.asarray(v, np.float64)
    rows, ok = [], True
    for b in range(B):
        sl = qn[b, fq]
        cen = np.array([(R + RF + 0.004) * e - s * e for e, s in zip(DIRS, sl)])
        t0 = qn[b, :3]
        f_np, q_np, t_np, n_np = numpy_eq(cen, t0)
        f_axis_np = np.array([f * (n @ e) for f, n, e in zip(f_np, n_np, DIRS)])   # along each slide
        f_eng = KP * (U[b] - sl)
        fmax = max(np.abs(f_axis_np).max(), 1e-9)
        ef = float(np.abs(f_eng - f_axis_np).max() / fmax)
        qmax = max(np.abs(q_np).max(), 1e-12)
        eq = float(np.abs(qn[b, mq] - q_np).max() / qmax)
        good = ef <= GATE_F and eq <= GATE_Q
        ok &= good
        rows.append(dict(world=b, depth_mm=DEPTH_MM[b].tolist(), f_engine=np.round(f_eng, 4).tolist(),
                         f_numpy=np.round(f_axis_np, 4).tolist(), f_err=round(ef, 5), q_engine=qn[b, mq].tolist(),
                         q_numpy=q_np.tolist(), q_err=round(eq, 5), ball_t_mm=(qn[b, :3] * 1e3).round(4).tolist(),
                         numpy_t_mm=(t_np * 1e3).round(4).tolist(), max_v=float(np.abs(vn[b]).max()),
                         status="pass" if good else "FAIL"))
        print(rows[-1], flush=True)
    res = dict(rows=rows, condim=a.condim, gates=dict(f=GATE_F, q=GATE_Q, grad=GATE_GRAD))
    if a.grad:
        rng = np.random.default_rng(0)
        c0 = jnp.asarray(U, RD)
        rq = jnp.asarray(rng.standard_normal((B, m.nq)), RD)
        rv = jnp.asarray(rng.standard_normal((B, m.nv)) * a.h, RD)

        def loss(qq, vv, cc):
            q1, v1, _ = jf.step(qq, vv, w, cc, fr, com, iterations=a.iterations, substeps=1)
            return jnp.sum(rq * q1, axis=1) + jnp.sum(rv * v1, axis=1)

        gq, gv, gc = jax.grad(lambda x, y, z: jnp.sum(loss(x, y, z)), argnums=(0, 1, 2))(q, v, c0)
        lf = jax.jit(loss)
        G = [np.asarray(x) for x in (gq, gv, gc)]
        errs = [[] for _ in range(B)]
        for _ in range(a.grad):
            dq = rng.standard_normal((B, m.nq)) * 1e-3
            dq[:, 3:7] = 0.0
            dv = rng.standard_normal((B, m.nv)) * 1e-2
            dc = rng.standard_normal((B, 6)) * 1e-3
            an = sum(np.sum(g * d, 1) for g, d in zip(G, (dq, dv, dc)))
            J = lambda x: jnp.asarray(x, RD)
            fd = (np.asarray(lf(q + a.grad_eps * J(dq), v + a.grad_eps * J(dv), c0 + a.grad_eps * J(dc)))
                  - np.asarray(lf(q - a.grad_eps * J(dq), v - a.grad_eps * J(dv), c0 - a.grad_eps * J(dc)))) / (2 * a.grad_eps)
            for b in range(B):
                errs[b].append(float(abs(an[b] - fd[b]) / max(abs(fd[b]), abs(an[b]), 1e-12)))
        res["grad"] = [dict(median=round(float(np.median(e)), 6), max=round(float(np.max(e)), 6),
                            status="pass" if np.median(e) <= GATE_GRAD else "FAIL") for e in errs]
        ok &= all(g["status"] == "pass" for g in res["grad"])
        res["real_dtype"] = str(RD)
        print("grad", res["grad"], flush=True)
    res["ok"] = bool(ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("ok", ok)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
