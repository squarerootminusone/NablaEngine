"""(fix 2) Closed-loop tracking of a GRAB clip by gradient descent through NablaEngine: residuals on the servo targets
so that the simulated object follows GRAB's.

For the windows of a stage 5 GRAB scene in which GRAB's object rises (grablift.LIFT), receding horizon: over the next
H control steps a residual D on every servo target (fingers and the six wrist servos; the retargeted targets are the
starting point) takes `iters` Adam steps on

  L = sum_t |p_obj - g_obj|^2 + alpha |(p_obj - p_wrist) - (g_obj - g_wrist)|^2 + beta |D|^2

(p: the engine's object and wrist positions after each step, g: GRAB's object and the retargeted wrist), through the
engine's exact backward pass in its default precision (float64); then the first `commit` steps are kept, the state
advanced, and the horizon moves on. The second term pulls the hand to where the object really is (it has a gradient
while the object rests untouched), the first carries the object along GRAB's path once it is held.

Judge: float64 MuJoCo C replays the tracked targets open loop. "held": the object within 5 cm of GRAB's (median over
the frames where GRAB has it up), as grablift.

  python -m hoi.track5 --scene s5_grab_phone --windows 8 --out ../out/track5 [--H 15 --commit 5 --iters 30]
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .grablift import LIFT, ctrl_bounds, grab_windows


def opposition_pairs(m):
    """Contact pairs between the object and the thumb, and between the object and the other four fingers."""
    ob = m.body("obj").id
    thumb, fing = [], []
    for p in range(m.npair):
        g1, g2 = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        if m.geom_bodyid[g1] == ob or m.geom_bodyid[g2] == ob:
            h = m.body(int(m.geom_bodyid[g2 if m.geom_bodyid[g1] == ob else g1])).name
            if h.startswith("rh_th"):
                thumb.append(p)
            elif h.startswith(("rh_ff", "rh_mf", "rh_rf", "rh_lf")):
                fing.append(p)
    return thumb, fing


def held(m, sc, W, wins, C):
    """MuJoCo C replay of controls C (T, B, nu): per window, over the frames where GRAB has the object up, the median
    distance of the object to GRAB's (track) and the median angle between their orientations (rot, degrees), the
    share of those frames with the thumb and another finger both touching the object (opposition), the highest rise,
    and grasped: track < 5 cm, rot < 30 degrees and opposition in at least half of the frames."""
    r = mjc.rollout(m, sc.qpos0[wins].astype(np.float64), sc.qvel0[wins].astype(np.float64), C, sc.substeps)
    oa = m.jnt_qposadr[m.joint("obj").id]
    thumb, fing = opposition_pairs(m)
    T = C.shape[0]
    out = []
    for i, b in enumerate(wins):
        g = W["obj_pos"][b, :T + 1].astype(np.float64)
        gq = W["obj_quat"][b, :T + 1].astype(np.float64)
        gq /= np.linalg.norm(gq, axis=1, keepdims=True)
        up = g[:, 2] - g[0, 2] > LIFT
        p = r["qpos"][:, i, oa:oa + 3]
        pq = r["qpos"][:, i, oa + 3:oa + 7]
        err = np.linalg.norm(p - g, axis=1)
        rot = np.degrees(2 * np.arccos(np.clip(np.abs((pq * gq).sum(1)), 0, 1)))
        nc = r["ncon"][:, i]                                                    # after step t = frame t + 1
        opp = np.concatenate([[False], (nc[:, thumb].sum(1) > 0) & (nc[:, fing].sum(1) > 0)])
        u = up.any()
        tr = float(np.median(err[up])) if u else float("nan")
        ro = float(np.median(rot[up])) if u else float("nan")
        op = float(opp[up].mean()) if u else float("nan")
        out.append(dict(win=int(b), track=tr, rot=ro, opposition=op, grasped=bool(u and tr < 0.05 and ro < 30 and op >= 0.5),
                        lift=float(p[:, 2].max() - p[0, 2]), glift=float(g[:, 2].max() - g[0, 2])))
    return out


def track(name, nwin=8, H=15, commit=5, iters=30, lr=0.02, alpha=1.0, beta=1e-3):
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
    U = sc.ctrl[:, wins].astype(np.float64)                                  # (T, B, nu)
    lo, hi = ctrl_bounds(m)
    oa = m.jnt_qposadr[m.joint("obj").id]
    bq = np.array([m.jnt_qposadr[m.joint(f"base_{n}").id] for n in ("x", "y", "z")])
    ba = np.array([m.actuator(f"base_a{n}").id for n in ("x", "y", "z")])
    Go = np.transpose(W["obj_pos"][wins, 1:T + 1].astype(np.float64), (1, 0, 2))   # GRAB's object after step t
    Gw = U[:, :, ba]                                                           # the retargeted wrist (base targets)

    narrow_variants([(1, 0)])
    info = jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc))
    cw = int(info.get("com_words", 3))
    it = int(m.opt.iterations)
    S = sc.substeps
    kw = dict(clamp_kv=1, normal=0)                                            # the exact backward pass
    jlo, jhi = jnp.asarray(lo, R), jnp.asarray(hi, R)

    def roll(D, q, v, w, Uc):
        fr = jnp.ones((B,), R)
        com = jnp.zeros((B, cw), R)
        Q = []
        for t in range(Uc.shape[0]):
            q, v, w = jax_ffi.step(q, v, w, jnp.clip(Uc[t] + D[t], jlo, jhi), fr, com, substeps=S, iterations=it, **kw)[:3]
            Q.append(q)
        return jnp.stack(Q), (q, v, w)

    def loss(D, q, v, w, Uc, go, gw):
        Q, _ = roll(D, q, v, w, Uc)
        po, pw = Q[:, :, oa:oa + 3], Q[:, :, bq]
        L = ((po - go) ** 2).sum() + alpha * (((po - pw) - (go - gw)) ** 2).sum() + beta * (D ** 2).sum()
        return L

    vg = jax.jit(jax.value_and_grad(loss))
    adv = jax.jit(lambda D, q, v, w, Uc: roll(D, q, v, w, Uc)[1])
    q = jnp.asarray(sc.qpos0[wins], R)
    v = jnp.asarray(sc.qvel0[wins], R)
    w = jnp.zeros((B, m.nv), R)
    D = np.zeros((T, B, nu))
    t0 = time.time()
    curve = []
    seen = []
    t = 0
    while t < T:
        h = min(H, T - t)
        Dc = D[t:t + h].copy()
        m1, m2 = np.zeros_like(Dc), np.zeros_like(Dc)
        args = tuple(jnp.asarray(x, R) for x in (U[t:t + h], Go[t:t + h], Gw[t:t + h]))
        first = last = None
        for i in range(iters):
            L, g = vg(jnp.asarray(Dc, R), q, v, w, *args)
            g = np.nan_to_num(np.asarray(g, np.float64))
            # stiff contacts make the exact gradient blow up in some windows (trackgrad: 1e3-1e5 times the finite
            # difference at contact onset): cap each window's gradient norm at 10 times the median of all window norms
            # seen so far (every window and iteration, so a batch of blown-up windows cannot set its own cap)
            nb = np.sqrt((g ** 2).sum(axis=(0, 2)))
            seen.extend(nb[np.isfinite(nb) & (nb > 0)].tolist())
            if len(seen) >= 4 * B:
                cap = 10.0 * np.median(seen)
                g *= np.minimum(1.0, cap / np.maximum(nb, 1e-30))[None, :, None]
            first = float(L) if first is None else first
            last = float(L)
            m1 = 0.9 * m1 + 0.1 * g
            m2 = 0.999 * m2 + 0.001 * g * g
            Dc -= lr * (m1 / (1 - 0.9 ** (i + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (i + 1))) + 1e-12)
            Dc = np.clip(U[t:t + h] + Dc, lo, hi) - U[t:t + h]
        D[t:t + h] = Dc
        k = min(commit, h)
        q, v, w = adv(jnp.asarray(Dc[:k], R), q, v, w, jnp.asarray(U[t:t + k], R))
        curve.append((t, first, last))
        print(f"  t {t * 0.02:4.2f}s  loss {first:9.4f} -> {last:9.4f}  ({time.time() - t0:5.0f} s)", flush=True)
        t += k
    C = np.clip(U + D, lo, hi)
    base = held(m, sc, W, wins, U)
    tracked = held(m, sc, W, wins, C)
    return dict(scene=name, wins=wins, H=H, commit=commit, iters=iters, lr=lr, alpha=alpha, beta=beta,
                seconds=time.time() - t0, curve=curve, base=base, tracked=tracked,
                residual_rms=float(np.sqrt((D ** 2).mean())), residual_max=float(np.abs(D).max())), C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--H", type=int, default=15)
    ap.add_argument("--commit", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, C = track(a.scene, a.windows, a.H, a.commit, a.iters, a.lr, a.alpha, a.beta)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.scene}.track.json").write_text(json.dumps(res, indent=1))
    np.save(out / f"{a.scene}.track_ctrl.npy", C)
    hb = np.mean([r["track"] < 0.05 for r in res["base"]])
    ht = np.mean([r["track"] < 0.05 for r in res["tracked"]])
    print(f"{a.scene}: held {hb:.0%} -> {ht:.0%} (MuJoCo C replay); median distance to GRAB's object "
          f"{np.median([r['track'] for r in res['base']]) * 100:.1f} -> {np.median([r['track'] for r in res['tracked']]) * 100:.1f} cm; "
          f"residual rms {res['residual_rms']:.3f} max {res['residual_max']:.3f}; {res['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
