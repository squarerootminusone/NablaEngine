"""Which gradient steers best: move the object to a target by descent on the controls, one problem per world.

From MuJoCo's state at control step t0 (the window in which most worlds touch the object), a constant offset delta
(one value per actuator) is added to the controls of the next H control steps. The target is where the object ends in
float64 MuJoCo under a hidden random offset, so a loss of zero is reachable. Loss: squared distance of the object's
final position to the target. delta starts at zero and takes the same Adam steps in every variant; only the gradient
estimate differs:

  exact, default, decay, cone_mu, impulse_clip   the engine's backward pass in its modes (see rollgrad.py)
  clip 3x median      the exact gradient, each world's norm clipped to 3 times the median norm over the worlds
  bundle K, sigma     mean of the exact gradient at K offsets delta + sigma * noise
  zeroth K, sigma     no gradient: K/2 antithetic pairs of loss values, the same number of rollouts as a bundle
  mix                 the mean of bundle and zeroth at the same sigma

The judge is float64 MuJoCo: the loss of the final delta there, over the loss at delta = 0.

  python -m hoi.trajopt --scene s1_push_cube --out ../out/to [--H 25] [--steps 100] [--target 0.02]
  python -m hoi.trajopt --stage 1 --out ../out/to --jobs 8
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .rollgrad import mj_final
from .validate import obj_adr


def adam(grad_fn, x0, steps, lr, record):
    x, m1, m2 = x0.copy(), np.zeros_like(x0), np.zeros_like(x0)
    hist = {}
    for i in range(steps + 1):
        if i in record:
            hist[i] = x.copy()
        if i == steps:
            break
        g = np.nan_to_num(grad_fn(x, i), nan=0.0, posinf=0.0, neginf=0.0)
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.999 * m2 + 0.001 * g * g
        x = x - lr * (m1 / (1 - 0.9 ** (i + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (i + 1))) + 1e-12)
    return hist


def run_scene(name, out, H=25, steps=100, lr=1.5e-3, target=0.02, K=8, seed=0):
    import jax
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from .engine import engine_model, engine_source, narrow_variants, scene_kw
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, nu = sc.ctrl.shape
    H = min(H, T)
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(m.npair)]
    obj_pairs = [p for p, n in enumerate(names) if not n.startswith("floor")]
    touched = ref["ncon"][:, :, obj_pairs].sum(-1) > 0
    S = sc.substeps
    pyramidal = m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    rng = np.random.default_rng(seed)
    a0, _ = obj_adr(m, sc.obj_bodies[0])
    t0 = int(np.argmax([touched[t:t + H].any(0).sum() for t in range(T - H + 1)]))
    q0 = ref["qpos"][t0].astype(np.float32).astype(np.float64)
    v0 = ref["qvel"][t0].astype(np.float32).astype(np.float64)
    w0 = ref["warm"][t0].astype(np.float32).astype(np.float64)
    U = sc.ctrl[t0:t0 + H].astype(np.float64)
    hidden = rng.uniform(-target, target, (B, nu))
    pos = lambda dl: mj_final(m, q0, v0, w0, U + dl[None], S)[:, a0:a0 + 3]
    tgt = pos(hidden)
    loss_mj = lambda dl: ((pos(dl) - tgt) ** 2).sum(-1)
    L0 = loss_mj(np.zeros((B, nu)))
    use = L0 > 1e-10                                    # worlds in which the hidden offset moved the object at all

    narrow_variants([(1, 0), (0, 3)])
    info = jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc), **({"contact_surrogate": True} if pyramidal else {}))
    cw = int(info.get("com_words", 3))
    it = int(m.opt.iterations)
    exact = dict(clamp_kv=1, normal=0)
    f32 = lambda x: jnp.asarray(np.asarray(x, np.float32))

    def make(kw):
        def L(dl, q, v, w, Uc, tg):
            fr = jnp.ones((q.shape[0],), jnp.float32)
            com = jnp.zeros((q.shape[0], cw), jnp.float32)
            for t in range(H):
                q, v, w = jax_ffi.step(q, v, w, Uc[t] + dl, fr, com, substeps=S, iterations=it, **kw)[:3]
            return ((q[:, a0:a0 + 3] - tg) ** 2).sum(-1)

        def both(dl, *a):
            (_, val), grad = jax.value_and_grad(lambda d_: (lambda l: (l.sum(), l))(L(d_, *a)), has_aux=True)(dl)
            return val, grad
        return jax.jit(both)

    rep = lambda x, k: np.concatenate([x] * k, axis=1 if x.ndim == 3 else 0)
    args = lambda k: tuple(f32(rep(x, k)) for x in (q0, v0, w0, U, tgt))
    A1, AK = args(1), args(K)

    def plain(kw):
        f = make(kw)
        return lambda x, i: np.asarray(f(f32(x), *A1)[1], np.float64)

    fe = make(exact)

    def clipped(x, i):
        g = np.asarray(fe(f32(x), *A1)[1], np.float64)
        n = np.linalg.norm(g, axis=1)
        cap = 3 * np.median(n[use]) if use.any() else np.inf
        return g * np.minimum(1.0, cap / np.maximum(n, 1e-30))[:, None]

    def bundle(sig):
        def fn(x, i):
            eps = np.random.default_rng(1000 + i).standard_normal((K, B, nu))
            g = np.asarray(fe(f32((x[None] + sig * eps).reshape(K * B, nu)), *AK)[1], np.float64)
            return g.reshape(K, B, nu).mean(0)
        return fn

    def zeroth(sig):
        def fn(x, i):
            eps = np.random.default_rng(1000 + i).standard_normal((K // 2, B, nu))
            xs = np.concatenate([x[None] + sig * eps, x[None] - sig * eps]).reshape(K * B, nu)
            val = np.asarray(fe(f32(xs), *AK)[0], np.float64).reshape(2, K // 2, B)
            return (((val[0] - val[1]) / (2 * sig))[:, :, None] * eps).mean(0)
        return fn

    def mix(sig):
        b, z = bundle(sig), zeroth(sig)
        return lambda x, i: 0.5 * (b(x, i) + z(x, i))

    variants = {"exact": plain(exact), "default": plain({}), "decay 0.9": plain(dict(exact, grad_decay=0.9)),
                "clip 3x median": clipped}
    if pyramidal:
        variants.update({"cone_mu 0.1": plain(dict(exact, cone_mu=0.1)), "cone_mu 1": plain(dict(exact, cone_mu=1.0)),
                         "impulse_clip 0.02": plain(dict(exact, impulse_clip=0.02))})
    for sig in (1e-3, 5e-3):
        variants.update({f"bundle {K}, {sig:g}": bundle(sig), f"zeroth {K}, {sig:g}": zeroth(sig), f"mix {K}, {sig:g}": mix(sig)})
    record = sorted({0, steps // 10, steps // 3, steps})
    res = dict(scene=name, engine_source=engine_source(), worlds=B, used=int(use.sum()), H=H, t0=t0, steps=steps, lr=lr,
               target=target, K=K, cone="pyramidal" if pyramidal else "elliptic", nu=nu,
               start_distance_mm=float(np.median(np.sqrt(L0[use])) * 1e3) if use.any() else None, variants={})
    keep = dict(L0=L0, use=use, hidden=hidden)
    for vn, fn in variants.items() if use.any() else ():
        hist = adam(fn, np.zeros((B, nu)), steps, lr, record)
        row = {}
        for i, x in hist.items():
            r = (loss_mj(x) / np.maximum(L0, 1e-30))[use]
            row[str(i)] = dict(ratio_median=float(np.median(r)), ratio_p90=float(np.percentile(r, 90)),
                               solved=float((r < 0.01).mean()), worse=float((r > 1.0).mean()),
                               finite=bool(np.isfinite(x).all()))
            keep[f"{vn}_{i}"] = r
        row["rollouts_per_step"] = 1 if not vn.startswith(("bundle", "zeroth", "mix")) else (2 * K if vn.startswith("mix") else K)
        row["offset_error_mm"] = float(np.median(np.abs(hist[steps] - hidden)[use]) * 1e3)
        res["variants"][vn] = row
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.to.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"{name}.to.npz", **keep)
    return res


def line(r):
    v = r["variants"]
    last = str(r["steps"])
    return f"{r['scene']:30s} used {r['used']:3d} | " + " | ".join(
        f"{k} {x[last]['ratio_median']:.1e}/{x[last]['solved']:.2f}" for k, x in v.items())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--stage", type=int)
    p.add_argument("--match", default="")
    p.add_argument("--only", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--H", type=int, default=25)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--target", type=float, default=0.02)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    if a.scene:
        print(line(run_scene(a.scene, a.out, a.H, a.steps, a.lr, a.target)), flush=True)
        return
    from . import pool
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = [n for n in scenes.names(a.stage) if a.match in n and not (a.only and n not in a.only.split(","))]

    def work(n):
        f = out / f"{n}.to.json"
        if a.redo or not f.exists():
            lock = out / f"{n}.to.lock"
            if not pool.claim(lock):
                return None
            try:
                pr = subprocess.run([sys.executable, "-m", "hoi.trajopt", "--scene", n, "--out", str(out), "--H", str(a.H),
                                     "--steps", str(a.steps), "--lr", str(a.lr), "--target", str(a.target)],
                                    capture_output=True, text=True)
                (out / f"{n}.to.log").write_text(pr.stdout + "\n" + pr.stderr)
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
