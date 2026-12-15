"""Gradients over a rollout: the engine's backward pass over H control steps against slopes of float64 MuJoCo C.

One number per world. From MuJoCo's state at control step t0 the controls of the next H steps are shifted by s along a
fixed random direction d (largest entry 1, so s is the largest change of a target, in rad or m), and the loss is
L(s) = g . (the object's position after the H steps) with a random unit vector g. Compared at s = 0:

  slope(sigma)   (L(+sigma) - L(-sigma)) / (2 sigma) in MuJoCo C. At 1e-6 it is the derivative where it also agrees
                 with the slope at 3e-7 (elsewhere L has a kink or a jump there). At 1e-3 and 1e-2 it is the slope an
                 optimizer taking steps of that size needs.
  gradient       dL/ds through the engine's backward pass, in several modes: exact (clamp_kv 1, normal 0), the
                 engine's default, a decay of the state cotangent per control step, and for pyramidal cones the
                 backward-only surrogates (cone_mu: relaxed friction cone; impulse_clip).
  bundle(sigma)  the mean of the exact gradient at nb values of s spread evenly over [-sigma, sigma]. For a continuous
                 L it equals the engine's own slope(sigma); the difference is what jumps contribute.
  clipped        the exact gradient with each world's value clipped to 3 times the median magnitude over the worlds.

  scan           (--scan N) value and exact gradient of the engine at N points of [-sigma, sigma]. Between neighbours
                 the change of L is compared with what the two gradients predict (trapezoid). A kink leaves a rest of at
                 most |g2 - g1| ds / 2; a larger rest is a jump of L itself, which no gradient sees. Gives the part of
                 the finite slope that comes from jumps.

  python -m hoi.rollgrad --scene s2_grip_pad_cube --out ../out/rg [--H 1,5,25] [--mult 1] [--scan 252]
  python -m hoi.rollgrad --stage 2 --out ../out/rg --jobs 8

--mult k: the timestep divided by k and k times the substeps, in both simulators (a smaller step under the same
control step).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import obj_adr, stats

SIG_D, SIG_CHECK = 1e-6, 3e-7
SIGMAS = (1e-4, 1e-3, 1e-2)
BUNDLE = (1e-3, 1e-2)


def mj_final(m, q0, v0, w0, U, S):
    """qpos after the H control steps U (H, B, nu), per world."""
    H, B, _ = U.shape
    d = mujoco.MjData(m)
    out = np.zeros((B, m.nq))
    for b in range(B):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = q0[b], v0[b], w0[b]
        for t in range(H):
            d.ctrl[:] = U[t, b]
            for _ in range(S):
                mujoco.mj_step(m, d)
        out[b] = d.qpos
    return out


def cmp(a, b):
    """a against the reference b over worlds: cosine, sign agreement and relative error where b is not negligible,
    and the ratio of the norms."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not len(b) or not np.abs(b).max() > 0:
        return dict(worlds=int(len(b)))
    big = np.abs(b) > 1e-3 * np.abs(b).max()
    e = np.abs(a - b)[big] / np.abs(b)[big]
    return dict(worlds=int(len(b)), compared=int(big.sum()),
                cosine=float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)),
                same_sign=float((np.sign(a[big]) == np.sign(b[big])).mean()),
                rel_err_median=float(np.median(e)), rel_err_p90=float(np.percentile(e, 90)),
                within_10pct=float((e < 0.1).mean()), norm_ratio=float(np.linalg.norm(a) / max(np.linalg.norm(b), 1e-30)))


def run_scene(name, out, Hs=(1, 5, 25), nb=16, mult=1, seed=0, scan=0):
    import jax
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from .engine import engine_model, engine_source, narrow_variants, scene_kw
    if jax_ffi.real_dtype() == np.float64:   # the double build takes float64 arrays, which JAX makes only with x64 on
        jax.config.update("jax_enable_x64", True)
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(m.npair)]
    obj_pairs = [p for p, n in enumerate(names) if not n.startswith("floor")]
    touched = ref["ncon"][:, :, obj_pairs].sum(-1) > 0          # (T, B)
    S = sc.substeps * mult
    if mult != 1:
        m.opt.timestep /= mult
    mt = mjc.tight(m)
    pyramidal = m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    rng = np.random.default_rng(seed)
    a0, _ = obj_adr(m, sc.obj_bodies[0])
    g = np.zeros((B, m.nq))
    gv = rng.standard_normal((B, 3))
    g[:, a0:a0 + 3] = gv / np.linalg.norm(gv, axis=1, keepdims=True)
    d0 = rng.standard_normal((B, m.nu))
    d0 /= np.abs(d0).max(1, keepdims=True)
    d = d0

    exact_only = os.environ.get("HOI_RG_EXACT") == "1"   # only the exact backward pass, the engine set up as gradcheck does
    if exact_only:
        from .engine import hfield_terrain
        narrow_variants([(1, 0)])
        ter = hfield_terrain(sc, m)
        st = os.environ.get("HOI_ST")   # straight-through: MuJoCo's stiff trajectory, the soft engine's step gradients
        me = m
        if st:
            from . import contactvar
            assert not ter and mult == 1, "HOI_ST: not with a heightfield or --mult"
            me = mujoco.MjModel.from_xml_string(contactvar.apply(sc.xml, st))   # (sc.xml already carries HOI_CONTACT)
            assert abs(me.opt.timestep - m.opt.timestep) < 1e-15
        info = jax_ffi.init(model=engine_model(ter[0] if ter else me), foot_pairs=[], **scene_kw(sc),
                            **({"terrain": ter[1]} if ter else {}))
        if ter:
            jax_ffi.set_terrain(ter[2])
    else:
        narrow_variants([(1, 0), (0, 3)])
        info = jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc), **({"contact_surrogate": True} if pyramidal else {}))
    cw = int(info.get("com_words", 3))
    it = int(m.opt.iterations)
    exact = dict(clamp_kv=1, normal=0)
    modes = {"exact": exact, "default": {}, "decay 0.9": dict(exact, grad_decay=0.9), "decay 0.7": dict(exact, grad_decay=0.7)}
    if exact_only:
        modes = {"exact": exact}
    elif pyramidal:
        modes.update({"cone_mu 0.01": dict(exact, cone_mu=0.01), "cone_mu 0.1": dict(exact, cone_mu=0.1),
                      "cone_mu 1": dict(exact, cone_mu=1.0), "impulse_clip 0.02": dict(exact, impulse_clip=0.02),
                      "cone_mu 0.1 + clip": dict(exact, cone_mu=0.1, impulse_clip=0.02)})
    rd = jax_ffi.real_dtype()   # float32, or float64 in a DK_FP64=1 process (the double build)
    f32 = lambda x: jnp.asarray(np.asarray(x, rd))   # (named for the float32 build; the engine's precision)
    if exact_only and st:
        modes = {f"soft {st}": exact, f"straight-through {st}": dict(exact, st=True)}

    def st_grad(q0, v0, w0, U, dd, gg):
        """d/ds of gg . qpos_H along MuJoCo's (stiff) trajectory, chaining the soft engine's one-step vjps."""
        H_, B_ = U.shape[:2]
        dm = mujoco.MjData(mt)
        Q, V, W = np.zeros((H_, B_, m.nq)), np.zeros((H_, B_, m.nv)), np.zeros((H_, B_, m.nv))
        for b in range(B_):
            mujoco.mj_resetData(mt, dm)
            dm.qpos[:], dm.qvel[:], dm.qacc_warmstart[:] = q0[b], v0[b], w0[b]
            for t in range(H_):
                Q[t, b], V[t, b], W[t, b] = dm.qpos, dm.qvel, dm.qacc_warmstart
                dm.ctrl[:] = U[t, b]
                for _ in range(S):
                    mujoco.mj_step(mt, dm)
        fr, com = jnp.ones((B_,), rd), jnp.zeros((B_, cw), rd)

        @jax.jit
        def vjp1(q, v, w, u, lq, lv):
            f = lambda q_, v_, u_: jax_ffi.step(q_, v_, w, u_, fr, com, substeps=S, iterations=it, **exact)[:2]
            return jax.vjp(f, q, v, u)[1]((lq, lv))
        lq, lv, gs = f32(gg), f32(np.zeros((B_, m.nv))), np.zeros(B_)
        for t in reversed(range(H_)):
            lq, lv, gu = vjp1(f32(Q[t]), f32(V[t]), f32(W[t]), f32(U[t]), lq, lv)
            gs += (np.asarray(gu, np.float64) * dd).sum(-1)
        return gs

    def make(H, kw):
        def stepper(B_):
            fr, com = jnp.ones((B_,), rd), jnp.zeros((B_, cw), rd)
            return lambda q, v, w, u: jax_ffi.step(q, v, w, u, fr, com, substeps=S, iterations=it, **kw)[:3]

        def L(s, q, v, w, U, dd, gg):
            step1 = stepper(q.shape[0])
            for t in range(H):
                q, v, w = step1(q, v, w, U[t] + s[:, None] * dd)
            return (gg * q).sum(-1)

        def both(s, *a):
            (_, val), grad = jax.value_and_grad(lambda s_: (lambda l: (l.sum(), l))(L(s_, *a)), has_aux=True)(s)
            return val, grad
        return jax.jit(both)

    res = dict(scene=name, engine_source=engine_source(), worlds=B, mult=mult, substeps=S, timestep=float(m.opt.timestep),
               cone="pyramidal" if pyramidal else "elliptic", nb=nb, horizons={})
    keep = {}
    for H in Hs:
        if H > T:
            continue
        win = np.array([touched[t:t + H].any(0).sum() for t in range(T - H + 1)])
        t0 = int(np.argmax(win))                                    # the window in which most worlds touch the object
        q0 = ref["qpos"][t0].astype(rd).astype(np.float64)   # (both simulators start from the state the engine holds)
        v0 = ref["qvel"][t0].astype(rd).astype(np.float64)
        w0 = ref["warm"][t0].astype(rd).astype(np.float64)
        U = sc.ctrl[t0:t0 + H].astype(np.float64)
        # a control at its ctrlrange limit anywhere in the window is clamped there: no derivative along it (a central
        # difference gives half the inside slope), so the direction leaves it out (as gradcheck)
        lim = m.actuator_ctrllimited.astype(bool)
        at = lim & ((U <= m.actuator_ctrlrange[:, 0]) | (U >= m.actuator_ctrlrange[:, 1])).any(0)
        d = d0 * ~at
        Lm = lambda s: (g * mj_final(mt, q0, v0, w0, U + s * d[None], S)).sum(-1)
        slope = {sg: (Lm(sg) - Lm(-sg)) / (2 * sg) for sg in (SIG_D, SIG_CHECK) + SIGMAS}
        fd = slope[SIG_D]
        tol = np.maximum(np.abs(fd), 1e-3 * np.abs(fd).max() + 1e-12)
        valid = np.abs(fd - slope[SIG_CHECK]) <= 0.01 * tol
        grads, finite = {}, True
        for mode, kw in modes.items():
            if kw.get("st"):
                gr = st_grad(q0, v0, w0, U, d, g)
            else:
                f = make(H, kw)
                _, gr = f(jnp.zeros((B,), rd), f32(q0), f32(v0), f32(w0), f32(U), f32(d), f32(g))
            grads[mode] = np.asarray(gr, np.float64)
            finite = finite and bool(np.isfinite(grads[mode]).all())
        ge = grads[next(iter(modes))]
        med = np.median(np.abs(ge))
        grads["clipped 3x median"] = np.clip(ge, -3 * med, 3 * med)
        # bundles: the exact gradient at nb points of [-sigma, sigma], and the engine's own slope from its two ends
        f = make(H, next(iter(modes.values())))
        xi = (2 * np.arange(nb) + 1) / nb - 1
        til = lambda x: f32(np.concatenate([x] * (nb + 2), axis=-2 if x.ndim == 2 else 1))
        bundle, eslope = {}, {}
        for sg in BUNDLE:
            s = np.concatenate([np.full(B, sg * x) for x in xi] + [np.full(B, -sg), np.full(B, sg)])
            val, gr = f(f32(s), til(q0), til(v0), til(w0), til(U), til(d), til(g))
            val, gr = np.asarray(val, np.float64), np.asarray(gr, np.float64)
            bundle[sg] = gr[:nb * B].reshape(nb, B).mean(0)
            eslope[sg] = (val[(nb + 1) * B:] - val[nb * B:(nb + 1) * B]) / (2 * sg)
        scans = {}
        for sg in BUNDLE if scan else ():
            k = nb + 2                                              # points per call: the batch size of the bundles
            pts = np.linspace(-sg, sg, scan)
            pad = np.concatenate([pts, np.full((-len(pts)) % k, pts[-1])])
            V, G = [], []
            for i in range(0, len(pad), k):
                val, gr = f(f32(np.repeat(pad[i:i + k], B)), til(q0), til(v0), til(w0), til(U), til(d), til(g))
                V.append(np.asarray(val, np.float64).reshape(k, B))
                G.append(np.asarray(gr, np.float64).reshape(k, B))
            V, G = np.concatenate(V)[:scan], np.concatenate(G)[:scan]
            ds = pts[1] - pts[0]
            pred = 0.5 * (G[1:] + G[:-1]) * ds
            rest = V[1:] - V[:-1] - pred
            isj = np.abs(rest) > np.abs(G[1:] - G[:-1]) * ds + 4e-7 * np.maximum(1.0, np.abs(V).max(0))
            total, smooth, jump = V[-1] - V[0], pred.sum(0), (rest * isj).sum(0)
            den = max(np.abs(total).sum(), 1e-30)
            scans[f"{sg:g}"] = dict(
                points=int(scan), jumps_per_world=float(isj.sum(0).mean()), worlds_with_jump=float(isj.any(0).mean()),
                jump_share=float(np.abs(jump).sum() / den), kink_rest_share=float(np.abs((rest * ~isj).sum(0)).sum() / den),
                jump_over_total_median=float(np.median(np.abs(jump) / np.maximum(np.abs(total), 1e-30))),
                jump_over_total_p90=float(np.percentile(np.abs(jump) / np.maximum(np.abs(total), 1e-30), 90)),
                total_against_slope=cmp(total / (2 * sg), slope[sg]), smooth_against_slope=cmp(smooth / (2 * sg), slope[sg]),
                smooth_against_total=cmp(smooth, total), centre_gradient_against_smooth=cmp(ge, smooth / (2 * sg)))
            keep.update({f"H{H}_scan_{sg:g}_value": V.astype(np.float32), f"H{H}_scan_{sg:g}_grad": G.astype(np.float32)})
        hz = dict(t0=t0, worlds_touching=int(win[t0]), finite=finite, derivative_exists=float(valid.mean()), scan=scans,
                  slope_abs={f"{sg:g}": stats(np.abs(slope[sg])) for sg in (SIG_D,) + SIGMAS},
                  against_derivative={k: cmp(x[valid], fd[valid]) for k, x in grads.items()},
                  against_slope={f"{sg:g}": {k: cmp(x, slope[sg]) for k, x in grads.items()} for sg in SIGMAS},
                  bundle_against_slope={f"{sg:g}": cmp(bundle[sg], slope[sg]) for sg in BUNDLE},
                  bundle_against_engine_slope={f"{sg:g}": cmp(bundle[sg], eslope[sg]) for sg in BUNDLE},
                  engine_slope_against_slope={f"{sg:g}": cmp(eslope[sg], slope[sg]) for sg in BUNDLE},
                  largest_over_median={k: float(np.abs(x).max() / max(np.median(np.abs(x)), 1e-30)) for k, x in grads.items()})
        res["horizons"][str(H)] = hz
        keep.update({f"H{H}_slope_{sg:g}": slope[sg] for sg in slope})
        keep.update({f"H{H}_grad_{k}": x for k, x in grads.items()})
        keep.update({f"H{H}_bundle_{sg:g}": bundle[sg] for sg in BUNDLE})
        keep.update({f"H{H}_eslope_{sg:g}": eslope[sg] for sg in BUNDLE})
        keep[f"H{H}_valid"] = valid
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{name}.rg" + (f".x{mult}" if mult != 1 else "")
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"{tag}.npz", **keep)
    return res


def line(r):
    out = [f"{r['scene']:30s}"]
    for H, hz in r["horizons"].items():
        ks = list(hz["against_derivative"])
        k = next((x for x in ks if x.startswith("straight")), "exact" if "exact" in ks else ks[0])
        ad, s2 = hz["against_derivative"].get(k, {}), hz["against_slope"]["0.01"].get(k, {})
        out.append(f"H{H}: exists {hz['derivative_exists']:.2f} err {ad.get('rel_err_median', float('nan')):.1e} "
                   f"cos@1e-2 {s2.get('cosine', float('nan')):.2f}")
    return " | ".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--stage", type=int)
    p.add_argument("--match", default="")
    p.add_argument("--only", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--H", default="1,5,25")
    p.add_argument("--nb", type=int, default=16)
    p.add_argument("--mult", type=int, default=1)
    p.add_argument("--scan", type=int, default=0, help="points of the jump scan per range (0: none)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    Hs = tuple(int(x) for x in a.H.split(","))
    if a.scene:
        print(line(run_scene(a.scene, a.out, Hs, a.nb, a.mult, scan=a.scan)), flush=True)
        return
    from . import pool
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = ".rg" + (f".x{a.mult}" if a.mult != 1 else "")
    order = [n for n in scenes.names(a.stage) if a.match in n and not (a.only and n not in a.only.split(","))]

    def work(n):
        f = out / f"{n}{tag}.json"
        if a.redo or not f.exists():
            lock = out / f"{n}{tag}.lock"
            if not pool.claim(lock):
                return None
            try:
                pr = subprocess.run([sys.executable, "-m", "hoi.rollgrad", "--scene", n, "--out", str(out), "--H", a.H,
                                     "--nb", str(a.nb), "--mult", str(a.mult), "--scan", str(a.scan)],
                                    capture_output=True, text=True)
                (out / f"{n}{tag}.log").write_text(pr.stdout + "\n" + pr.stderr)
            finally:
                lock.unlink(missing_ok=True)
            if pr.returncode:
                return dict(scene=n, error=pr.stderr.strip().splitlines()[-3:])
        return json.loads(f.read_text())

    for n, r in pool.run_all(order, work, a.jobs):
        if r is None:
            continue
        print(f"{n:30s} ERROR  {r['error'][-1][:200] if r['error'] else ''}" if "error" in r else line(r), flush=True)


if __name__ == "__main__":
    main()
