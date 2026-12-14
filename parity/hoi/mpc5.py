"""(fix 2b) Annealed sampling MPC (MPPI in the style of DIAL-MPC / SPIDER) over residuals on the servo targets, so that
the simulated object follows GRAB's. Forward simulation only: no contact gradients.

For the windows of a stage 5 GRAB scene in which GRAB's object rises (grablift.LIFT), receding horizon: the residual
on every servo target (fingers and the six wrist servos) over the next H control steps is a piecewise-linear curve
through knots every `knot` steps. Each replanning takes `iters` annealing iterations: N samples per window around the
current plan (noise sigma, halved over the iterations; sample 0 is the plan itself), every sample rolled out in
NablaEngine from the window's true state, and the plan set to the cost-weighted mean (weights exp(-(c - c_min) /
(temp * (c_mean - c_min)))). Cost per sample:

  sum_t |p_obj - g_obj|^2 + alpha |(p_obj - p_wrist) - (g_obj - g_wrist)|^2 + beta |D|^2 + gamma (1 - <q_obj, g_q>^2)

  + kappa [GRAB's grasp phase] ((1 - thumb touches the object) + (1 - another finger touches it))

(gamma: the object's orientation against GRAB's, 0.01 makes 30 degrees cost about as much as 3 cm; kappa: contact
guidance from 0.2 s before GRAB's lift to its last frame up, rewarding only contacts the simulated physics makes,
1e-3 makes a missing contact cost about as much as 3 cm)

Then the first `commit` steps are applied, the state advanced, and the plan shifted on. Real physics throughout, no
assist forces. --plant mujoco: the committed steps run in float64 MuJoCo C, and each replanning starts from MuJoCo's
state (planning stays in the engine), so the closed-loop result is MuJoCo's. Judge: float64 MuJoCo C replays the planned targets open loop; "held" as grablift (object within 5 cm
of GRAB's while GRAB has it up).

  python -m hoi.mpc5 --scene s5_grab_phone --windows 8 --out ../out/mpc5 [--N 256 --H 25 --iters 4]
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from . import scenes
from .grablift import LIFT, ctrl_bounds, grab_windows
from .track5 import held, opposition_pairs


def mpc(name, nwin=8, N=256, H=25, knot=5, commit=5, iters=4, temp=0.1, alpha=1.0, beta=1e-3,
        sig_f=0.15, sig_p=0.02, sig_r=0.1, seed=0, plant="engine", gamma=0.0, kappa=0.0):
    import jax
    from .engine import engine_model, fp64, narrow_variants, scene_kw
    if fp64():
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    W = grab_windows(sc)
    B0 = sc.qpos0.shape[0]
    rise = W["obj_pos"][:B0, :, 2].max(1) - W["obj_pos"][:B0, 0, 2]
    wins = [int(b) for b in np.argsort(-rise) if rise[b] > LIFT][:nwin]
    T, _, nu = sc.ctrl.shape
    B = len(wins)
    R = np.float64 if fp64() else np.float32
    U = sc.ctrl[:, wins].astype(np.float64)                                    # (T, B, nu)
    lo, hi = ctrl_bounds(m)
    oa = m.jnt_qposadr[m.joint("obj").id]
    bq = np.array([m.jnt_qposadr[m.joint(f"base_{n}").id] for n in ("x", "y", "z")])
    ba = np.array([m.actuator(f"base_a{n}").id for n in ("x", "y", "z")])
    br = np.array([m.actuator(f"base_a{n}").id for n in ("rx", "ry", "rz")])
    sig = np.full(nu, sig_f)
    sig[ba], sig[br] = sig_p, sig_r
    Go = np.transpose(W["obj_pos"][wins, 1:T + 1], (1, 0, 2))                  # GRAB's object after step t
    Gq = W["obj_quat"][wins, 1:T + 1].astype(np.float64)
    Gq = np.transpose(Gq / np.linalg.norm(Gq, axis=-1, keepdims=True), (1, 0, 2))
    Gw = U[:, :, ba]
    # GRAB's grasp phase per window: from 10 steps (0.2 s) before the object first rises past LIFT to its last frame up
    zg = W["obj_pos"][wins, 1:T + 1, 2] - W["obj_pos"][wins, :1, 2]             # (B, T)
    Gp = np.zeros((T, B))
    for i in range(B):
        upi = np.nonzero(zg[i] > LIFT)[0]
        if len(upi):
            Gp[max(upi[0] - 10, 0):upi[-1] + 1, i] = 1.0
    th_p, fi_p = opposition_pairs(m)
    TH = np.zeros(m.npair + 1, bool)
    FI = np.zeros(m.npair + 1, bool)
    TH[th_p], FI[fi_p] = True, True
    nk = H // knot + 1
    # (H, nk) linear interpolation from knots to steps
    tt = np.arange(1, H + 1) / knot
    Mi = np.maximum(0.0, 1.0 - np.abs(tt[:, None] - np.arange(nk)[None, :]))

    narrow_variants([(1, 0)])
    info = jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc))
    cw = int(info.get("com_words", 3))
    it = int(m.opt.iterations)
    S = sc.substeps
    BN = B * N
    jlo = jnp.asarray(np.where(np.isfinite(lo), lo, -1e9), R)
    jhi = jnp.asarray(np.where(np.isfinite(hi), hi, 1e9), R)

    jTH, jFI = jnp.asarray(TH), jnp.asarray(FI)

    def roll_cost(q, v, w, Uc, go, gw, gq, gp, D):
        """q, v, w: (BN, .); Uc, go, gw: (h, BN, .); D: (h, BN, nu). Returns the cost per world."""
        fr = jnp.ones((q.shape[0],), R)
        com = jnp.zeros((q.shape[0], cw), R)

        def body(c, x):
            q, v, w = c
            u, g_o, g_w, g_q, g_p, d = x
            if kappa:
                q, v, w, con = jax_ffi.step(q, v, w, jnp.clip(u + d, jlo, jhi), fr, com, substeps=S, iterations=it,
                                            contacts=True)
                ct = jax_ffi.contact_table(con)
                pid = jnp.where(ct["valid"], ct["pair"], m.npair)               # invalid rows -> the spare index
                pid = jnp.clip(pid, 0, m.npair)
                th = (jTH[pid] & ct["valid"]).any(-1)
                fi = (jFI[pid] & ct["valid"]).any(-1)
            else:
                q, v, w = jax_ffi.step(q, v, w, jnp.clip(u + d, jlo, jhi), fr, com, substeps=S, iterations=it)[:3]
            po, pw, pq = q[:, oa:oa + 3], q[:, bq], q[:, oa + 3:oa + 7]
            cost = ((po - g_o) ** 2).sum(-1) + alpha * (((po - pw) - (g_o - g_w)) ** 2).sum(-1) + beta * (d ** 2).sum(-1)
            cost = cost + gamma * (1.0 - ((pq * g_q).sum(-1) / jnp.linalg.norm(pq, axis=-1)) ** 2)
            if kappa:
                cost = cost + kappa * g_p * ((1.0 - th) + (1.0 - fi))
            return (q, v, w), cost
        _, cs = jax.lax.scan(body, (q, v, w), (Uc, go, gw, gq, gp, D))
        return jnp.nan_to_num(cs.sum(0), nan=1e9, posinf=1e9)

    rc = jax.jit(roll_cost)

    def advance(q, v, w, Uc):
        fr = jnp.ones((q.shape[0],), R)
        com = jnp.zeros((q.shape[0], cw), R)
        P = []
        for t in range(Uc.shape[0]):
            q, v, w = jax_ffi.step(q, v, w, jnp.clip(Uc[t], jlo, jhi), fr, com, substeps=S, iterations=it)[:3]
            P.append(q[:, oa:oa + 3])
        return q, v, w, jnp.stack(P)
    adv = jax.jit(advance)

    rng = np.random.default_rng(seed)
    if plant == "mujoco":   # the true system is float64 MuJoCo C: every replanning starts from its state
        ds = [mujoco.MjData(m) for _ in wins]
        for i, b in enumerate(wins):
            ds[i].qpos[:] = sc.qpos0[b]
            ds[i].qvel[:] = sc.qvel0[b]
            mujoco.mj_forward(m, ds[i])
    q = jnp.asarray(sc.qpos0[wins], R)
    v = jnp.asarray(sc.qvel0[wins], R)
    w = jnp.zeros((B, m.nv), R)
    K = np.zeros((nk, B, nu))                                                   # the plan's knots (residuals)
    C = U.copy()
    Pe = np.zeros((T, B, 3))                                                    # the plant's object after step t
    t0 = time.time()
    log = []
    t = 0
    pad = lambda x, h: np.concatenate([x, np.repeat(x[-1:], H - h, 0)], 0) if h < H else x
    while t < T:
        h = min(H, T - t)
        Uc = pad(U[t:t + h], h)
        go, gw, gq, gp = pad(Go[t:t + h], h), pad(Gw[t:t + h], h), pad(Gq[t:t + h], h), pad(Gp[t:t + h], h)
        rep = lambda x: jnp.asarray(np.repeat(x, N, axis=1), R)                 # (H, B, .) -> (H, BN, .)
        Ucr, gor, gwr, gqr = rep(Uc), rep(go), rep(gw), rep(gq)
        gpr = jnp.asarray(np.repeat(gp, N, axis=1), R)                          # (H, BN)
        qr, vr, wr = (jnp.repeat(x, N, axis=0) for x in (q, v, w))
        first = best = None
        for i in range(iters):
            s = sig * 0.5 ** i
            eps = rng.standard_normal((nk, B, N, nu)) * s
            eps[:, :, 0] = 0.0
            Ks = K[:, :, None, :] + eps                                         # (nk, B, N, nu)
            D = np.einsum("hk,kbnu->hbnu", Mi, Ks).reshape(H, BN, nu)
            c = np.asarray(rc(qr, vr, wr, Ucr, gor, gwr, gqr, gpr, jnp.asarray(D, R)), np.float64).reshape(B, N)
            cmin = c.min(1, keepdims=True)
            wt = np.exp(-(c - cmin) / (temp * (c.mean(1, keepdims=True) - cmin) + 1e-12))
            wt /= wt.sum(1, keepdims=True)
            K = np.einsum("bn,kbnu->kbu", wt, Ks)
            first = c[:, 0].copy() if first is None else first
            best = c.min(1)
        Dp = Mi @ K.reshape(nk, -1)
        Dp = Dp.reshape(H, B, nu)
        k = min(commit, h)
        C[t:t + k] = np.clip(U[t:t + k] + Dp[:k], lo, hi)
        if plant == "mujoco":
            for i, d in enumerate(ds):
                for j in range(k):
                    d.ctrl[:] = C[t + j, i]
                    for _ in range(S):
                        mujoco.mj_step(m, d)
                    Pe[t + j, i] = d.qpos[oa:oa + 3]
            q = jnp.asarray(np.stack([d.qpos for d in ds]), R)
            v = jnp.asarray(np.stack([d.qvel for d in ds]), R)
            w = jnp.asarray(np.stack([d.qacc_warmstart for d in ds]), R)
        else:
            q, v, w, P = adv(q, v, w, jnp.asarray(C[t:t + k], R))
            Pe[t:t + k] = np.asarray(P, np.float64)
        log.append(dict(t=t, cost_plan_start=float(np.median(first)), cost_best=float(np.median(best))))
        print(f"  t {t * 0.02:4.2f}s  median cost {np.median(first):9.4f} -> best {np.median(best):9.4f}  "
              f"({time.time() - t0:5.0f} s)", flush=True)
        # shift the plan by `commit` steps (knots every `knot` steps; commit is a multiple of knot)
        sh = k // knot
        K = np.concatenate([K[sh:], np.repeat(K[-1:], sh, 0)], 0) if sh else K
        t += k
    up = Go[:, :, 2] - W["obj_pos"][wins, 0, 2][None] > LIFT                  # (T, B)
    err = np.linalg.norm(Pe - Go, axis=2)
    engine = [dict(win=b, track=float(np.median(err[up[:, i], i])) if up[:, i].any() else float("nan"))
              for i, b in enumerate(wins)]
    base = held(m, sc, W, wins, U)
    tracked = held(m, sc, W, wins, C)
    return dict(scene=name, plant=plant, gamma=gamma, kappa=kappa, wins=wins, N=N, H=H, knot=knot, commit=commit, iters=iters, temp=temp, alpha=alpha,
                beta=beta, sigma=dict(fingers=sig_f, wrist_pos=sig_p, wrist_rot=sig_r), seconds=time.time() - t0,
                log=log, base=base, tracked=tracked, engine=engine,
                residual_rms=float(np.sqrt(((C - U)[np.isfinite(C - U)] ** 2).mean()))), C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--H", type=int, default=25)
    ap.add_argument("--knot", type=int, default=5)
    ap.add_argument("--commit", type=int, default=5)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--plant", default="engine", choices=("engine", "mujoco"),
                    help="the system the plan is applied to between replannings (planning is always in the engine)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.commit % a.knot == 0 and a.H % a.knot == 0
    res, C = mpc(a.scene, a.windows, a.N, a.H, a.knot, a.commit, a.iters, a.temp, a.alpha, plant=a.plant, gamma=a.gamma, kappa=a.kappa)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.scene}{a.tag}"
    (out / f"{tag}.mpc.json").write_text(json.dumps(res, indent=1))
    np.save(out / f"{tag}.mpc_ctrl.npy", C)
    hb = np.mean([r["track"] < 0.05 for r in res["base"]])
    ht = np.mean([r["track"] < 0.05 for r in res["tracked"]])
    print(f"{tag}: held {hb:.0%} -> {ht:.0%} (MuJoCo C replay); median distance to GRAB's object "
          f"{np.median([r['track'] for r in res['base']]) * 100:.1f} -> {np.median([r['track'] for r in res['tracked']]) * 100:.1f} cm; "
          f"per window {[round(r['track'] * 100, 1) for r in res['tracked']]} cm; {res['seconds']:.0f} s", flush=True)
    gb = np.mean([r["grasped"] for r in res["base"]])
    gt = np.mean([r["grasped"] for r in res["tracked"]])
    print(f"{tag}: grasped (within 5 cm and 30 degrees of GRAB's, thumb opposing a finger in half the lift) {gb:.0%} -> {gt:.0%}; "
          f"per window rot {[round(r['rot']) for r in res['tracked']]} deg, opposition "
          f"{[round(r['opposition'], 2) for r in res['tracked']]}", flush=True)
    he = np.mean([r["track"] < 0.05 for r in res["engine"]])
    print(f"{tag}: closed loop in the plant ({a.plant}) held {he:.0%}, median distance "
          f"{np.median([r['track'] for r in res['engine']]) * 100:.1f} cm, per window "
          f"{[round(r['track'] * 100, 1) for r in res['engine']]} cm", flush=True)


if __name__ == "__main__":
    main()
