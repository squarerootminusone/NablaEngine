"""forest_engine.dent check: a squash ball (sphere, 6 whole-body modes, a soft law per contact) squeezed by six
fingertip spheres on position-controlled slides (+-x, +-y, +-z), no gravity, against a numpy equilibrium of the same
model (modes, laws, sphere-sphere normals along the line of centres).

Worlds: (0) z 2 mm, x and y 0.5 mm; (1) all 1 mm; (2) z 3 mm, x and y at the rigid surface (they touch only through
the bulge: the margin's reach and the dropped-contact rule). After settling, per finger: the actuator force
kp (target - q) against the numpy normal force at the engine's own finger and ball positions, and the modes against
numpy's. Then one step's VJP against central differences at a loaded state (random directions of qpos, qvel, ctrl;
the free joint's quaternion left out). condim 1 (frictionless rows) by default, --condim 3 the pyramid's 4 rows (the
law's normalisation by the row count). --cone elliptic: one normal row (without DK_ANCHOR here: held friction forces
would add to the fingers' normal ones). --grad_ref compares the float32 gradient with the float64 one at the same state.

--part hold: the ball without modes, on a slide between two pads (boxes, the law's flat row) on position-controlled
slides, elliptic cone: a slow steady pull along the slide against mu x the pads' forces (GATE_SLIP), then 80% of it held:
the creep (GATE_CREEP, mm/s; needs DK_ANCHOR), and there one step's VJP against central differences.

  DK_SOFT_JOINT=1 PYTHONPATH=src python scripts/components/bodies/dent_check.py --out runs/dent.json [--cone elliptic]
  DK_ANCHOR=3 PYTHONPATH=src python scripts/components/bodies/dent_check.py --part hold --condim 4 --out runs/hold.json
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
GATE_SLIP, GATE_CREEP = 0.02, 0.01


def ball_xml(condim, h, damping, armature, mu=0.5, cone="pyramidal", impratio=1.0):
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
<option timestep="{h}" integrator="implicitfast" gravity="0 0 0" cone="{cone}" impratio="{impratio}"/>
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


PAD_KP, PULL_KP, PULL_KV = 2e4, 2e5, 900.0        # the pads' servos, the pull's (the ball's slide: 1 kg)


def hold_xml(condim, h, mu, impratio):
    law_ = " ".join(f"{r} {a} {p}" for r, a, p in LAWS)
    con = f'condim="{condim}" friction="{mu} 0.004 0.0001" solref="{2 * h} 1"'
    pads = "".join(f'<body name="p{i}" pos="0 {s * (R + 0.012)} 0">'
                   f'<joint name="p{i}" type="slide" axis="0 {-s} 0" damping="60"/>'
                   f'<geom type="box" size="0.02 0.01 0.02" mass="0.2" contype="2" conaffinity="1" {con}/></body>'
                   for i, s in enumerate((1, -1)))
    return f"""<mujoco>
<option timestep="{h}" integrator="implicitfast" gravity="0 0 0" cone="elliptic" impratio="{impratio}"/>
<custom><numeric name="dent_law:ball" data="{law_}"/></custom>
<worldbody><body name="obj"><joint name="x" type="slide" axis="1 0 0"/>
<geom name="ball" type="sphere" size="{R}" mass="1" contype="1" conaffinity="2" {con}/></body>{pads}</worldbody>
<actuator><position joint="x" kp="{PULL_KP}" kv="{PULL_KV}"/><position joint="p0" kp="{PAD_KP}"/>
<position joint="p1" kp="{PAD_KP}"/></actuator></mujoco>"""


def hold(a):
    import jax
    depth = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0]) * 1e-3
    m, jf, RD, jnp = setup(hold_xml(a.condim, a.h, a.mu, a.impratio))
    B = len(depth)
    fr, com = jnp.ones((B,), RD), jnp.zeros((B, jf._com_words()), RD)
    pad = 0.002 + depth + LAWS[2][1] * depth ** LAWS[2][2] / PAD_KP     # the pads' targets: these depths at rest

    def body(c, x):
        (q, v, w), (u, f, p) = c, x
        u = jnp.where(jnp.isnan(u), q[:, 0] + (PULL_KV * v[:, 0] + f) / PULL_KP, u)   # (nan: a pull of force f)
        F = PULL_KP * (u - q[:, 0]) - PULL_KV * v[:, 0]
        c = jf.step(q, v, w, jnp.stack([u, p, p], 1), fr, com, iterations=a.iterations, substeps=1)[:3]
        return c, (F, c[0][:, 0], jnp.stack([p - c[0][:, 1], p - c[0][:, 2]]) * PAD_KP)
    scan = jax.jit(lambda c, *x: jax.lax.scan(body, c, x))

    def run(c, u, f=None, p=None):
        n = len(u)
        full = lambda x: jnp.asarray(np.broadcast_to(x, (n, B)), RD)
        c, out = scan(c, full(u), full(0.0 if f is None else f), full(pad if p is None else p))
        return (c,) + tuple(np.asarray(o, np.float64) for o in out)
    c = (jnp.zeros((B, m.nq), RD), jnp.zeros((B, m.nv), RD), jnp.zeros((B, jf.warm_words()), RD))
    ramp = lambda n: np.minimum(1.0, (np.arange(n) + 1) / 200)[:, None]
    st, _, _, N = run(c, np.zeros((600, 1)), p=pad * ramp(600))
    N0 = N[-1]
    law_n = LAWS[2][1] * np.maximum(pad - 0.002 - N0 / PAD_KP, 0) ** LAWS[2][2]
    v = np.concatenate([np.full(150, 2e-3), np.full(150, 2e-4)])
    _, F, _, N = run(st, (np.cumsum(v) * a.h)[:, None])
    pull, lim = F[-20:].mean(0), a.mu * N[-20:].mean(0).sum(0)
    held, _, x, _ = run(st, np.full((600, 1), np.nan), f=0.8 * pull * ramp(600))
    creep = (x[-1] - x[-251]) / (250 * a.h) * 1e3
    rng = np.random.default_rng(0)
    q, v, w = held
    ct = jnp.asarray(np.stack([np.asarray(q)[:, 0] + 0.8 * pull / PULL_KP, pad, pad], 1), RD)
    rq, rv = jnp.asarray(rng.standard_normal((B, m.nq)), RD), jnp.asarray(rng.standard_normal((B, m.nv)) * a.h, RD)

    def loss(q_, v_, c_):
        q1, v1, _ = jf.step(q_, v_, w, c_, fr, com, iterations=a.iterations, substeps=1)
        return jnp.sum(rq * q1, 1) + jnp.sum(rv * v1, 1)
    g = jax.grad(lambda *x: jnp.sum(loss(*x)), argnums=(0, 1, 2))(q, v, ct)
    lf, errs = jax.jit(loss), []
    for _ in range(a.grad):
        d = [rng.standard_normal(t.shape) * e for t, e in ((q, 1e-6), (v, 1e-3), (ct, 1e-6))]
        an = sum((np.asarray(gi, np.float64) * di).sum(1) for gi, di in zip(g, d))
        lo, hi = [np.asarray(lf(*(t + s * jnp.asarray(di, RD) for t, di in zip((q, v, ct), d))), np.float64)
                  for s in (-1, 1)]
        errs.append(np.abs(an - (hi - lo) / 2) / np.maximum(np.abs(an), 1e-12))
    e_n, e_slip, med = np.abs(N0 / law_n - 1).max(), np.abs(pull / lim - 1).max(), np.median(errs, 0)
    ok = dict(normal=e_n <= GATE_F, slip=e_slip <= GATE_SLIP, grad=np.median(med) <= GATE_GRAD)
    if os.environ.get("DK_ANCHOR"):
        ok["creep"] = np.abs(creep).max() <= GATE_CREEP
    return dict(part="hold", condim=a.condim, impratio=a.impratio, anchor=os.environ.get("DK_ANCHOR"),
                depth_mm=(depth * 1e3).tolist(), normal_N=N0[0].round(4).tolist(), normal_err_max=float(e_n),
                pull_N=pull.round(4).tolist(), limit_N=lim.round(4).tolist(),
                slip_err_max=float(e_slip), creep_mm_s=creep.round(6).tolist(),
                moved_mm=(x[-1] * 1e3).round(5).tolist(), grad_median=med.round(5).tolist(),
                gates={k: bool(b) for k, b in ok.items()}, ok=bool(all(ok.values())))


def write(res, out):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print("ok", res["ok"])
    sys.exit(0 if res["ok"] else 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=("press", "hold"), default="press")
    ap.add_argument("--condim", type=int, default=1)
    ap.add_argument("--cone", choices=("pyramidal", "elliptic"), default="pyramidal")
    ap.add_argument("--impratio", type=float, default=None, help="default 1; 5 with --part hold")
    ap.add_argument("--h", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--damping", type=float, default=50.0, help="mode damping (fast settling)")
    ap.add_argument("--armature", type=float, default=0.12)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--every", type=int, default=1000, help="progress print interval (steps)")
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--grad", type=int, default=16)
    ap.add_argument("--grad_eps", type=float, default=None, help="default 1e-3 with DK_FP64=1, else 1e-2 (at 1e-3 the "
                    "differences' own float32 rounding is 2 to 5%% of them)")
    ap.add_argument("--grad_ref", help="with DK_FP64=1: write the state and its gradient here; in float32: take that "
                    "state, and gate this build's gradient against that one")
    a = ap.parse_args()
    a.impratio = a.impratio or (5.0 if a.part == "hold" else 1.0)
    a.grad_eps = a.grad_eps or (1e-3 if os.environ.get("DK_FP64") == "1" else 1e-2)
    import jax
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    if a.part == "hold":
        a.condim = max(a.condim, 3)
        res = hold(a)
        print(json.dumps(res), flush=True)
        write(res, a.out)
    if os.environ.get("DK_SOFT_JOINT") != "1":
        sys.exit("dent_check: set DK_SOFT_JOINT=1 (the modes' implicit springs)")
    xml = ball_xml(a.condim, a.h, a.damping, a.armature, a.mu, a.cone, a.impratio)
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
    res = dict(rows=rows, condim=a.condim, cone=a.cone, gates=dict(f=GATE_F, q=GATE_Q, grad=GATE_GRAD))
    if a.grad:
        rng = np.random.default_rng(0)
        c0 = jnp.asarray(U, RD)
        rq = jnp.asarray(rng.standard_normal((B, m.nq)), RD)
        rv = jnp.asarray(rng.standard_normal((B, m.nv)) * a.h, RD)
        fp64 = os.environ.get("DK_FP64") == "1"
        ref = np.load(a.grad_ref) if a.grad_ref and not fp64 else None
        if ref is not None:
            q, v, w = (jnp.asarray(ref[k], RD) for k in ("q", "v", "w"))

        def loss(qq, vv, cc):
            q1, v1, _ = jf.step(qq, vv, w, cc, fr, com, iterations=a.iterations, substeps=1)
            return jnp.sum(rq * q1, axis=1) + jnp.sum(rv * v1, axis=1)

        gq, gv, gc = jax.grad(lambda x, y, z: jnp.sum(loss(x, y, z)), argnums=(0, 1, 2))(q, v, c0)
        lf = jax.jit(loss)
        G = [np.asarray(x) for x in (gq, gv, gc)]
        if a.grad_ref and fp64:
            np.savez(a.grad_ref, q=q, v=v, w=w, gq=G[0], gv=G[1], gc=G[2])
        errs, off = [[] for _ in range(B)], [[] for _ in range(B)]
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
            if ref is not None:
                an64 = sum(np.sum(ref[k] * d, 1) for k, d in zip(("gq", "gv", "gc"), (dq, dv, dc)))
                for b in range(B):
                    off[b].append(float(abs(an[b] - an64[b]) / max(abs(an64[b]), 1e-12)))
        res["grad"] = [dict(median=round(float(np.median(e)), 6), max=round(float(np.max(e)), 6),
                            status="pass" if np.median(e) <= GATE_GRAD else "FAIL") for e in errs]
        if ref is not None:  # (the central differences above are then only reported)
            res["grad_fd"], res["grad"] = res["grad"], [
                dict(median=round(float(np.median(e)), 6), max=round(float(np.max(e)), 6),
                     status="pass" if np.median(e) <= GATE_GRAD else "FAIL") for e in off]
            print("against central differences", res["grad_fd"], flush=True)
        ok &= all(g["status"] == "pass" for g in res["grad"])
        res["real_dtype"] = str(RD)
        print("grad", res["grad"], flush=True)
    res["ok"] = bool(ok)
    write(res, a.out)


if __name__ == "__main__":
    main()
