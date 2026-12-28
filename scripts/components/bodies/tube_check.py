"""forest_engine.dent tube check: a fixed toilet roll (cylinder R 55 mm, half-height 50 mm, bore 21 mm; tilted) pressed by
six fingers on position-controlled slides, against a numpy model of the same contacts (the tube's (rho, z) distance
field, the capsule candidates, the side and end-face laws).

Fingers (roll frame, axis z): 0 a capsule across the outer side (one contact, its free point); 1 a capsule end-on on the
top end face (its end, the end-face law); 2 a capsule lying on the top end face (both ends); 3 a capsule in the bore,
pushed against its wall (both ends, the side law); 4 a sphere on the top rim, 30 deg above the radial (the rim's
normal, the side law); 5 a capsule across the side, tilted 30 deg towards the axis (its free point); 6 a box pressed
flat on the top end face (its corners and the tube's points inside it); 7 a box pressed on the outer side (the side
point at its height and its corners). Worlds: depths
1, 3, 0.5 mm (rigid geometry). After settling, per finger: the actuator force kp (target - q) against numpy's contact
force along the slide at the engine's own finger position. Then one step's VJP against central differences.
--modes 1: the roll also has its two ring modes (dent_modes kind 2: W (cos 2 theta, sin 2 theta), W the radial part of
the contact's outward normal, b on the bore; stiffness KMODE), the fingers share them: numpy solves the modes' equilibrium
with every contact (also those only the bulge closes, within the roll's margin) and the modes are gated as well.

  [DK_SOFT_JOINT=1] PYTHONPATH=src python scripts/components/bodies/tube_check.py --out runs/tube.json [--modes 1]
Exit 0 when every gate passes (GATE_F share of the largest finger force, GATE_GRAD the median relative VJP error).
"""
import argparse
import json
import os
import sys

import numpy as np

R, H, RIN = 0.055, 0.05, 0.021
RC, LC = 0.0081, 0.008                       # capsule radius, half-length
SIDE = [(0.0075, 4831.161, 1.356219), (0.0095, 8463.973, 1.420523), (0.0, 227376.7, 1.641532)]
END = [(0.0075, 17441.95, 1.334992), (0.0095, 29998.86, 1.394806), (0.0, 3.4715029e8, 1.897270)]
KP, GAP = 2e4, 0.004
B6, B7 = np.array([0.010, 0.006, 0.008]), np.array([0.008, 0.006, 0.012])   # box fingers' half sizes
EPS_SLAB = 0.01
DEPTH_MM = np.array([1.0, 3.0, 0.5])
GATE_F, GATE_GRAD, GATE_Q = 0.02, 0.02, 0.03
KMODE, BORE, MARGIN = 66082.0, 0.86, 0.003   # ring modes (P2P bptt/deform/roll_modes.py), the roll's margin with them
ROLL_QUAT = np.array([0.9238795, 0.2209424, 0.2209424, 0.2209424])   # the roll tilted (axis off every world axis)
ROLL_QUAT = ROLL_QUAT / np.linalg.norm(ROLL_QUAT)


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def fingers():
    """[(kind, centre at zero slide, slide axis into the roll, capsule axis)] in the roll frame."""
    c30, s30 = np.cos(np.pi / 6), np.sin(np.pi / 6)
    rim_n = np.array([0.0, c30, s30])                      # azimuth 90 deg, 30 deg above the radial
    return [
        ("capsule", np.array([R + RC + GAP, 0, 0]), np.array([-1.0, 0, 0]), np.array([0, 1.0, 0])),
        ("capsule", np.array([0.038, 0, H + LC + RC + GAP]), np.array([0, 0, -1.0]), np.array([0, 0, 1.0])),
        ("capsule", np.array([-0.038, 0, H + RC + GAP]), np.array([0, 0, -1.0]), np.array([1.0, 0, 0])),
        ("capsule", np.array([0, -(RIN - RC - GAP), 0]), np.array([0, -1.0, 0]), np.array([0, 0, 1.0])),
        ("sphere", np.array([0, R, H]) + (RC + GAP) * rim_n, -rim_n, None),
        ("capsule", np.array([-(R + RC + GAP), 0, 0]), np.array([1.0, 0, 0]), np.array([0, c30, s30])),
        ("box", np.array([0, 0.035, H + B6[2] + GAP]), np.array([0, 0, -1.0]), B6),
        ("box", np.array([0, -(R + B7[1] + GAP), 0]), np.array([0, 1.0, 0]), B7),
    ]


def law_of(table, r):
    from nablaengine.components.bodies import deformable as dent
    return dent.law_of(table, r)


def sdf(P):
    """The tube's distance at local P and its outward normal (forest_engine.dent's dent_tube_sdf)."""
    rho = np.hypot(P[0], P[1])
    e = np.array([P[0] / rho, P[1] / rho]) if rho > 1e-12 else np.array([1.0, 0.0])
    rc, w = 0.5 * (R + RIN), 0.5 * (R - RIN)
    dr = rho - rc
    sr, sz = (1.0 if dr >= 0 else -1.0), (1.0 if P[2] >= 0 else -1.0)
    qx, qy = abs(dr) - w, abs(P[2]) - H
    if qx > 0 and qy > 0:
        sd = np.hypot(qx, qy)
        gr, gz = sr * qx / sd, sz * qy / sd
    elif qx >= qy:
        sd, gr, gz = qx, sr, 0.0
    else:
        sd, gr, gz = qy, 0.0, sz
    return sd, np.array([gr * e[0], gr * e[1], gz])


def contacts(kind, c, a):
    """[(dist, outward normal, pos)] of a finger at centre c (capsule axis a), roll frame (dent_tube_fwd's slots; pos
    the midpoint between the surfaces)."""
    if kind == "sphere":
        sd, n = sdf(c)
        return [(sd - RC, n, c - n * (RC + 0.5 * (sd - RC)))]
    Pm, Pp = c - LC * a, c + LC * a
    sm, sp = sdf(Pm)[0], sdf(Pp)[0]
    best, sb = (1 if sp < sm else 0), min(sm, sp)
    D2 = a[0] ** 2 + a[1] ** 2
    if D2 > 1e-6:
        ui = -(c[0] * a[0] + c[1] * a[1]) / (LC * D2)
        if -1 < ui < 1 and sdf(c + ui * LC * a)[0] < sb:
            best = 2
    pts = {0: Pm, 1: Pp}
    out = []
    if best == 2:
        P = c + ui * LC * a
        sd, n = sdf(P)
        out.append((sd - RC, n, P - n * (RC + 0.5 * (sd - RC))))
    else:
        for k in (best, 1 - best):
            sd, n = sdf(pts[k])
            out.append((sd - RC, n, pts[k] - n * (RC + 0.5 * (sd - RC))))
    return out


def box_sdf(P, sz, kf, sf):
    """The engine's dent_box_sdf: outside exact; inside, the depth below face kf (sign sf)."""
    q = np.abs(P) - sz
    if np.all(q <= 0):
        n = np.zeros(3)
        n[kf] = sf
        return sf * P[kf] - sz[kf], n
    m = np.where(q > 0, np.sign(P) * np.maximum(q, 0), 0.0)
    L = np.linalg.norm(m)
    return L, m / L


def box_contacts(c, sz):
    """[(dist, normal from the tube to the box)] of a box finger at centre c (axes the roll's): dent_tbox_fwd's slots."""
    k = int(np.argmax(np.abs(-c) / sz))
    nf = np.zeros(3)
    nf[k] = 1.0 if -c[k] >= 0 else -1.0
    rf = 0.5 * (R + RIN)
    pts = [np.array([rf * np.cos(t), rf * np.sin(t), zz]) for zz in (-H, H) for t in np.radians([0, 90, 180, 270])]
    npp = nf - nf[2] * np.array([0, 0, 1.0])
    soft = -R * npp / np.sqrt(npp @ npp + EPS_SLAB ** 2)
    zb = float(np.clip(c[2], -H / 2, H / 2))
    pts += [np.array([0, 0, -H]) + soft, np.array([0, 0, H]) + soft, np.array([0, 0, zb]) + soft]
    out = []
    for P in pts:
        sd, nl = box_sdf(P - c, sz, k, nf[k])
        out.append((sd, -nl, P + 0.5 * sd * nl))
    for k in range(8):
        v = np.array([(1 if k & 1 else -1) * sz[0], (1 if k & 2 else -1) * sz[1], (1 if k & 4 else -1) * sz[2]])
        sd, n = sdf(c + v)
        out.append((sd, n, c + v - 0.5 * sd * n))
    return out


def phi(pos, n):
    """The ring modes at contact position pos with the roll's outward normal n (forest_engine.dent's dent_basis, kind 2)."""
    rho = np.hypot(pos[0], pos[1])
    er = np.array([pos[0], pos[1], 0.0]) / rho
    nr = float(n @ er)
    W = nr * (1.0 if nr >= 0 else BORE)
    return W * np.array([(pos[0] ** 2 - pos[1] ** 2) / rho ** 2, 2 * pos[0] * pos[1] / rho ** 2])


def all_contacts(F, cens, modes):
    """[(finger, dist, n, pos, a, p)] of every finger's contacts (those within the margin when the modes may close them)."""
    out = []
    for i, ((kind, _, ax, ca), c) in enumerate(zip(F, cens)):
        r = 0.0 if kind == "box" else RC
        for dist, n, pos in (box_contacts(c, ca) if kind == "box" else contacts(kind, c, ca)):
            if dist >= (MARGIN if modes else 0.0):
                continue
            end = abs(n[2]) > 1 / np.sqrt(2)
            la, lp = law_of(END if end else SIDE, r)
            out.append((i, dist, n, pos, la, lp, "end" if end else "side"))
    return out


def numpy_eq(F, cens, modes):
    """Finger forces along their slides, the modes q (2) in equilibrium, the contacts."""
    cons = all_contacts(F, cens, modes)
    Ph = np.array([phi(c[3], c[2]) for c in cons]) if (modes and cons) else np.zeros((len(cons), 2))

    def forces(q):
        dl = np.array([-c[1] for c in cons]) + Ph @ q
        return np.array([c[4] * max(x, 0.0) ** c[5] for c, x in zip(cons, dl)]), dl

    q = np.zeros(2)
    if modes:
        for _ in range(80):
            r = KMODE * q + Ph.T @ forces(q)[0]
            J = np.zeros((2, 2))
            for k in range(2):
                e = np.zeros(2)
                e[k] = 1e-10
                J[:, k] = (KMODE * (q + e) + Ph.T @ forces(q + e)[0] - KMODE * (q - e) - Ph.T @ forces(q - e)[0]) / 2e-10
            dq = np.linalg.solve(J, -r)
            q = q + dq
            if np.abs(dq).max() < 1e-14:
                break
    f, dl = forces(q)
    fing = np.zeros(len(F))
    rows = [[] for _ in F]
    for (i, dist, n, pos, la, lp, law), fi, x in zip(cons, f, dl):
        if x <= 0:
            continue
        fing[i] += fi * float(-(n @ F[i][2]))
        rows[i].append(dict(depth_mm=round(x * 1e3, 4), law=law, F=round(fi, 4)))
    return fing, q, rows


def tube_xml(condim, h, mu, modes=False, damping=50.0, armature=0.65, cone="pyramidal", impratio=1.0):
    Rm = qmat(ROLL_QUAT)
    body, acts = [], []
    for i, (kind, c, ax, a) in enumerate(fingers()):
        cw, axw = Rm @ c, Rm @ ax
        if kind == "box":
            q = ROLL_QUAT
            g = (f'<geom type="box" size="{a[0]} {a[1]} {a[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" mass="0.1" '
                 f'condim="{condim}" friction="{mu} 0.005 0.0001"/>')
        elif kind == "sphere":
            g = f'<geom type="sphere" size="{RC}" mass="0.1" condim="{condim}" friction="{mu} 0.005 0.0001"/>'
        else:
            aw = Rm @ a
            p0, p1 = -LC * aw, LC * aw
            g = (f'<geom type="capsule" size="{RC}" fromto="{p0[0]} {p0[1]} {p0[2]} {p1[0]} {p1[1]} {p1[2]}" '
                 f'mass="0.1" condim="{condim}" friction="{mu} 0.005 0.0001"/>')
        body.append(f'<body name="f{i}" pos="{cw[0]} {cw[1]} {cw[2]}"><joint name="f{i}" type="slide" '
                    f'axis="{axw[0]} {axw[1]} {axw[2]}" damping="60" range="-0.01 0.02"/>{g}</body>')
        acts.append(f'<position name="a{i}" joint="f{i}" kp="{KP}" ctrlrange="-0.01 0.02"/>')
    side = " ".join(f"{r} {a} {p}" for r, a, p in SIDE)
    end = " ".join(f"{r} {a} {p}" for r, a, p in END)
    q = ROLL_QUAT
    mg = f' margin="{MARGIN}"' if modes else ""
    geom = (f'<geom name="roll" type="cylinder" size="{R} {H}" mass="0.13" condim="{condim}" '
            f'friction="{mu} 0.005 0.0001"{mg}/>')
    body_q = f' quat="{q[0]} {q[1]} {q[2]} {q[3]}"'
    if modes:      # world -> rm0 -> rm1 (the geom, tilted): the ring modes' slides at their parent's frame (a fixed body
        # with the tilt would be fused into the world, its rotation onto rm0), implicit springs (DK_SOFT_JOINT)
        tiny = '<inertial pos="0 0 0" mass="1e-6" diaginertia="1e-12 1e-12 1e-12"/>'
        jnt = lambda n: (f'<joint name="{n}" type="slide" axis="0 0 1" stiffness="{KMODE}" damping="{damping}" '
                         f'armature="{armature}" user="1e-6 0"/>')
        geom = geom.replace('<geom name="roll"', f'<geom name="roll"{body_q}')
        geom = f'<body name="rm0">{tiny}{jnt("m0")}<body name="rm1">{jnt("m1")}{geom}</body></body>'
        body_q = ""
    num = f'<numeric name="dent_modes:roll" data="2 {BORE}"/>' if modes else ""
    return f"""<mujoco>{'<size nuser_jnt="2"/>' if modes else ""}
<option timestep="{h}" integrator="implicitfast" gravity="0 0 0" cone="{cone}" impratio="{impratio}"/>
<custom><numeric name="dent_tube:roll" data="{RIN}"/><numeric name="dent_law:roll" data="{side}"/>
<numeric name="dent_law_end:roll" data="{end}"/>{num}</custom>
<worldbody><body name="obj"{body_q}>{geom}</body>{''.join(body)}</worldbody>
<actuator>{''.join(acts)}</actuator></mujoco>"""


def setup(xml, contact_forces=False):
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from nablaengine.model import topology
    from nablaengine.envs import convert
    from nablaengine.components.bodies import deformable as dent
    m = convert.to_engine(xml, {}).model
    dent.prepare(m)
    topology.no_com_body(m)
    jax_ffi.init(model=m, foot_pairs=[], **({"contact_forces": True} if contact_forces else {}))
    return m, jax_ffi, jax_ffi.real_dtype(), jnp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--condim", type=int, default=1)
    ap.add_argument("--cone", choices=("pyramidal", "elliptic"), default="pyramidal")
    ap.add_argument("--impratio", type=float, default=1.0)
    ap.add_argument("--h", type=float, default=0.002)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--grad", type=int, default=16)
    ap.add_argument("--grad_eps", type=float, default=1e-3)
    ap.add_argument("--modes", type=int, default=0, help="1: the roll's two ring modes (DK_SOFT_JOINT=1)")
    ap.add_argument("--dump", type=int, default=0, help="1: the engine's contacts after settling, and with --modes the "
                    "modes' load from them (numpy's phi at the engine's positions and normals) against K q")
    a = ap.parse_args()
    if a.modes and os.environ.get("DK_SOFT_JOINT") != "1":
        sys.exit("tube_check --modes: set DK_SOFT_JOINT=1 (the modes' implicit springs)")
    import jax
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    m, jf, RD, jnp = setup(tube_xml(a.condim, a.h, a.mu, a.modes, cone=a.cone, impratio=a.impratio), contact_forces=bool(a.dump))
    F = fingers()
    nf, B = len(F), len(DEPTH_MM)
    fq = np.array([m.jnt_qposadr[m.joint(f"f{i}").id] for i in range(nf)])
    mq = np.array([m.jnt_qposadr[m.joint(f"m{i}").id] for i in range(2)]) if a.modes else None
    U = np.tile(GAP + DEPTH_MM[:, None] * 1e-3, (1, nf))  # the slide travel that reaches each depth (rigid)
    q = jnp.asarray(np.tile(m.qpos0, (B, 1)), RD)
    v = jnp.zeros((B, m.nv), RD)
    w = jnp.zeros((B, jf.warm_words()), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jf._com_words()), RD)
    step = jax.jit(lambda q, v, w, c: jf.step(q, v, w, c, fr, com, iterations=a.iterations, substeps=1))
    ramp = min(a.steps // 3, 300)
    for i in range(a.steps):
        c = U * min(1.0, (i + 1) / ramp)
        q, v, w = step(q, v, w, jnp.asarray(c, RD))
        if (i + 1) % a.every == 0:
            qq = np.asarray(q, np.float64)
            print(f"step {i + 1}: finger forces w0 {np.round(KP * (U[0] - qq[0, fq]), 4).tolist()}  "
                  f"max |v| {float(np.abs(np.asarray(v)).max()):.1e}", flush=True)
    qn, vn = np.asarray(q, np.float64), np.asarray(v, np.float64)
    if a.dump:
        from nablaengine.engine.forward.step import pair_order
        _, _, _, ct = jf.step(q, v, w, jnp.asarray(U, RD), fr, com, iterations=a.iterations, substeps=1, contacts=True)
        ct = {k: np.asarray(x, np.float64) for k, x in jf.contact_table(ct).items()}
        Rm = qmat(ROLL_QUAT)
        pg = [tuple(pair_order(m, int(m.pair_geom1[i]), int(m.pair_geom2[i]))) for i in range(m.npair)]
        roll = m.geom("roll").id
        for b in range(B):
            Q = np.zeros(2)
            print(f"world {b}: q_engine mm {np.round(qn[b, mq] * 1e3, 5).tolist() if a.modes else None}", flush=True)
            for j in np.where(ct["pair"][b] >= 0)[0]:
                pr = int(ct["pair"][b][j])
                g1, g2 = pg[pr] if pr < len(pg) else (-1, -1)
                n = ct["normal"][b][j]
                sgo = 1.0 if g1 == roll else -1.0
                pos_l = Rm.T @ ct["pos"][b][j]            # the roll's frame (its origin at the world's)
                n_l = Rm.T @ (sgo * n)
                ph = phi(pos_l, n_l) if a.modes else np.zeros(2)
                fn = float(ct["force_normal"][b][j]) if "force_normal" in ct else float(np.linalg.norm(ct["force"][b][j]))
                Q += -fn * ph
                print(f"  pair {pr} g {g1},{g2} d mm {ct['dist'][b][j] * 1e3:.4f} pos_l mm {np.round(pos_l * 1e3, 3).tolist()} "
                      f"n_out_l {np.round(n_l, 4).tolist()} f {fn:.4f} phi {np.round(ph, 4).tolist()}", flush=True)
            if a.modes:
                print(f"  modes' load from these contacts {np.round(Q, 4).tolist()} N, K q {np.round(KMODE * qn[b, mq], 4).tolist()} N",
                      flush=True)
    rows, ok = [], True
    for b in range(B):
        f_eng = KP * (U[b] - qn[b, fq])
        cens = [c + qn[b, fq[i]] * ax for i, (kind, c, ax, ca) in enumerate(F)]
        f_np, q_np, cons = numpy_eq(F, cens, a.modes)
        ef = float(np.abs(f_eng - f_np).max() / max(np.abs(f_np).max(), 1e-9))
        row = dict(world=b, depth_mm=float(DEPTH_MM[b]), f_engine=np.round(f_eng, 4).tolist(),
                   f_numpy=np.round(f_np, 4).tolist(), f_err=round(ef, 5))
        good = ef <= GATE_F
        if a.modes:
            q_eng = qn[b, mq]
            eq = float(np.abs(q_eng - q_np).max() / max(np.abs(q_np).max(), 1e-12))
            good &= eq <= GATE_Q
            row.update(q_engine_mm=np.round(q_eng * 1e3, 5).tolist(), q_numpy_mm=np.round(q_np * 1e3, 5).tolist(),
                       q_err=round(eq, 5))
        ok &= good
        row.update(contacts=cons, max_v=float(np.abs(vn[b]).max()), status="pass" if good else "FAIL")
        rows.append(row)
        print(rows[-1], flush=True)
    res = dict(rows=rows, condim=a.condim, cone=a.cone, h=a.h, modes=a.modes, gates=dict(f=GATE_F, grad=GATE_GRAD, q=GATE_Q))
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
            dv = rng.standard_normal((B, m.nv)) * 1e-2
            dc = rng.standard_normal((B, nf)) * 1e-3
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
