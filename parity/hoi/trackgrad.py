"""Is track5's gradient right, and where does it vanish? For a short horizon of a stage 5 GRAB scene, the engine's
gradient of track5's loss against central finite differences of the same loss (the engine's forward, float64), and
the gradient split by servo group (wrist, fingers) and by loss term, with and without the clip to the control range.

At two moments per window: GRAB's first hand-object contact and 0.5 s after the lift onset (by then the simulated
object is usually left behind). The simulated state at each moment comes from the engine replaying the retargeted
targets from the window's start.

  python -m hoi.trackgrad --scene s5_grab_phone --windows 8 --H 5 --out ../out/trackgrad
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import scenes
from .grablift import LIFT, ctrl_bounds, grab_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--H", type=int, default=5)
    ap.add_argument("--eps", default="1e-5", help="finite-difference steps, comma separated")
    ap.add_argument("--only_first", action="store_true", help="only the moment before the object moves, no clip")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import jax
    from .engine import engine_model, fp64, narrow_variants, scene_kw
    if fp64():
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    W = grab_windows(sc)
    B0 = sc.qpos0.shape[0]
    rise = W["obj_pos"][:B0, :, 2].max(1) - W["obj_pos"][:B0, 0, 2]
    wins = [int(b) for b in np.argsort(-rise) if rise[b] > LIFT][:a.windows]
    T, _, nu = sc.ctrl.shape
    B, H = len(wins), a.H
    R = np.float64 if fp64() else np.float32
    U = sc.ctrl[:, wins].astype(np.float64)
    lo, hi = ctrl_bounds(m)
    oa = m.jnt_qposadr[m.joint("obj").id]
    bq = np.array([m.jnt_qposadr[m.joint(f"base_{n}").id] for n in ("x", "y", "z")])
    names = ("x", "y", "z", "rx", "ry", "rz")
    wrist = np.array([m.actuator(f"base_a{n}").id for n in names])
    fing = np.array([i for i in range(nu) if i not in set(wrist)])
    Go = np.transpose(W["obj_pos"][wins, 1:T + 1].astype(np.float64), (1, 0, 2))
    Gw = U[:, :, wrist[:3]]
    narrow_variants([(1, 0)])
    info = jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc))
    cw = int(info.get("com_words", 3))
    it = int(m.opt.iterations)
    S = sc.substeps
    kw = dict(clamp_kv=1, normal=0)
    jlo, jhi = jnp.asarray(lo, R), jnp.asarray(hi, R)
    fr = jnp.ones((B,), R)
    com = jnp.zeros((B, cw), R)

    def roll(D, q, v, w, Uc, clip):
        Q = []
        for t in range(Uc.shape[0]):
            u = Uc[t] + D[t]
            u = jnp.clip(u, jlo, jhi) if clip else u
            q, v, w = jax_ffi.step(q, v, w, u, fr, com, substeps=S, iterations=it, **kw)[:3]
            Q.append(q)
        return jnp.stack(Q), (q, v, w)

    def terms(D, q, v, w, Uc, go, gw, clip):
        Q, _ = roll(D, q, v, w, Uc, clip)
        po, pw = Q[:, :, oa:oa + 3], Q[:, :, bq]
        return ((po - go) ** 2).sum(), a.alpha * (((po - pw) - (go - gw)) ** 2).sum()

    total = lambda *x: sum(terms(*x))
    g_tot = jax.jit(jax.grad(total), static_argnums=7)
    g_obj = jax.jit(jax.grad(lambda *x: terms(*x)[0]), static_argnums=7)
    g_hand = jax.jit(jax.grad(lambda *x: terms(*x)[1]), static_argnums=7)
    f_tot = jax.jit(total, static_argnums=7)
    adv = jax.jit(lambda q, v, w, u: jax_ffi.step(q, v, w, u, fr, com, substeps=S, iterations=it, **kw)[:3])

    # the state at every step of the replay of the retargeted targets
    q = jnp.asarray(sc.qpos0[wins], R)
    v = jnp.asarray(sc.qvel0[wins], R)
    w = jnp.zeros((B, m.nv), R)
    states = [(q, v, w)]
    for t in range(T):
        q, v, w = adv(q, v, w, jnp.asarray(U[t], R))
        states.append((q, v, w))
    # the moments: two steps before GRAB's object first moves, and 0.5 s after the lift onset (medians over the windows)
    z = W["obj_pos"][wins, :, 2] - W["obj_pos"][wins, :1, 2]
    k_move = int(np.median([np.argmax(np.linalg.norm(np.diff(W["obj_pos"][b], axis=0), axis=1) > 0.002) for b in wins]))
    k_lift = int(np.median([np.argmax(zz > 0.01) for zz in z]))
    at_lim = np.mean((np.abs(U - lo) < 1e-9) | (np.abs(U - hi) < 1e-9), axis=(0, 1))
    res = dict(scene=a.scene, wins=wins, H=H, eps=a.eps, k_move=k_move, k_lift=k_lift,
               at_limit_wrist=float(at_lim[wrist].mean()), at_limit_fingers=float(at_lim[fing].mean()), moments={})
    print(f"{a.scene}: {B} windows; targets exactly at their limit: wrist {at_lim[wrist].mean():.0%}, fingers "
          f"{at_lim[fing].mean():.0%}; moments: object starts moving at step {k_move}, lift + 0.5 s at step {k_lift + 25}")
    rng = np.random.default_rng(0)
    for lab, t0 in (("object starts moving", int(np.clip(k_move - 2, 0, T - H))), ("lift + 0.5 s", int(np.clip(k_lift + 25, 0, T - H)))):
        q0, v0, w0 = states[t0]
        args = (q0, v0, w0) + tuple(jnp.asarray(x, R) for x in (U[t0:t0 + H], Go[t0:t0 + H], Gw[t0:t0 + H]))
        D0 = jnp.zeros((H, B, nu), R)
        row = {}
        if a.only_first and lab != "object starts moving":
            continue
        for clip in ((False,) if a.only_first else (True, False)):
            g = np.asarray(g_tot(D0, *args, clip), np.float64)
            go_ = np.asarray(g_obj(D0, *args, clip), np.float64)
            gh_ = np.asarray(g_hand(D0, *args, clip), np.float64)
            # directional finite differences along 4 random directions (wrist only, fingers only)
            fd = []
            epss = [float(e) for e in a.eps.split(",")]
            for grp in (wrist, fing):
                for _ in range(2):
                    r = np.zeros((H, B, nu))
                    r[:, :, grp] = rng.standard_normal((H, B, len(grp)))
                    r /= np.linalg.norm(r)
                    for e in epss:
                        lp = float(f_tot(jnp.asarray(e * r, R), *args, clip))
                        lm = float(f_tot(jnp.asarray(-e * r, R), *args, clip))
                        fd.append(((lp - lm) / (2 * e), float((g * r).sum()), e))
            L0 = float(f_tot(D0, *args, clip))
            row["clip" if clip else "noclip"] = dict(
                loss=L0, grad_wrist=float(np.linalg.norm(g[:, :, wrist])), grad_fingers=float(np.linalg.norm(g[:, :, fing])),
                obj_term_grad=float(np.linalg.norm(go_)), hand_term_grad=float(np.linalg.norm(gh_)),
                fd_vs_grad=[(x, y, e) for x, y, e in fd])
            print(f"  {lab:22s} {'clip' if clip else 'no clip':8s} loss {L0:9.4f}  |grad| wrist {row['clip' if clip else 'noclip']['grad_wrist']:.3e} "
                  f"fingers {row['clip' if clip else 'noclip']['grad_fingers']:.3e}  object term {np.linalg.norm(go_):.3e} "
                  f"hand term {np.linalg.norm(gh_):.3e}", flush=True)
            ne = len(epss)
            for k, (x, y, e) in enumerate(fd):
                grp = "wrist" if k < 2 * ne else "fingers"
                print(f"      {grp:8s} direction {k // ne % 2}  eps {e:.0e}  finite difference {x: .6e}   engine gradient {y: .6e}", flush=True)
        res["moments"][lab] = row
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.scene}.trackgrad.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
