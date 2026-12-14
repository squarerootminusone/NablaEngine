"""Gradients over a rollout for the other simulators (hoi/backends.py, HOI_BACKEND): the test of hoi/rollgrad.py with
the backend's derivative in the engine's place.

Per world, L(s) = g . (the object's position after H control steps) with all controls shifted by s along a fixed
direction d. The window, g and d are drawn exactly as in rollgrad.py (same seed), and the reference slopes come from
float64 MuJoCo C of the environment the backend runs in (3.17 for mjx / mjx64, 3.3.1 for DiffMJX). The backend gives
dL/ds at s = 0 (forward mode through the H steps), its own finite slope over [-sigma, sigma], and the mean of its
derivative at nb points of that range (the bundle). The JSON has the layout of rollgrad.py with one mode, named after
the backend.

  HOI_BACKEND=mjx64 python -m hoi.rollgrad_b --scene s2_grip_pad_cube --out ../out/rgb [--H 1,5,25] [--mult 1]
  HOI_BACKEND=dmjx_cfd python -m hoi.rollgrad_b --stage 2 --out ../out/rgb --jobs 8
"""
import argparse
import inspect
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from . import backends, mjc, scenes
from .rollgrad import BUNDLE, SIG_CHECK, SIG_D, SIGMAS, cmp, mj_final
from .validate import obj_adr, stats


def run_scene(name, out, Hs=(1, 5, 25), nb=16, mult=1, seed=0):
    bk = backends.name()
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
    rng = np.random.default_rng(seed)
    a0, _ = obj_adr(m, sc.obj_bodies[0])
    g = np.zeros((B, m.nq))
    gv = rng.standard_normal((B, 3))
    g[:, a0:a0 + 3] = gv / np.linalg.norm(gv, axis=1, keepdims=True)
    d0 = rng.standard_normal((B, m.nu))
    d0 /= np.abs(d0).max(1, keepdims=True)
    d = d0

    eng = backends.make(m, S)
    kw = dict(g=g) if "g" in inspect.signature(eng.rollout_jvp).parameters else {}
    res = dict(scene=name, backend=bk, engine_source=eng.label, engine=eng.describe(), mujoco=mujoco.__version__, worlds=B,
               mult=mult, substeps=S, timestep=float(m.opt.timestep),
               cone="pyramidal" if m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL else "elliptic", nb=nb, horizons={})
    keep = {}
    for H in Hs:
        if H > T:
            continue
        win = np.array([touched[t:t + H].any(0).sum() for t in range(T - H + 1)])
        t0 = int(np.argmax(win))                                    # the window in which most worlds touch the object
        q0 = ref["qpos"][t0].astype(np.float32).astype(np.float64)
        v0 = ref["qvel"][t0].astype(np.float32).astype(np.float64)
        w0 = ref["warm"][t0].astype(np.float32).astype(np.float64)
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

        # every shift of the test in one call (k copies of the B worlds): MJX is launch-bound at small batches
        xi = (2 * np.arange(nb) + 1) / nb - 1
        shifts = [0.0] + [sg * x for sg in BUNDLE for x in xi] + [e * sg for sg in BUNDLE for e in (1.0, -1.0)]
        k = len(shifts)
        tile = lambda x, ax=0: np.concatenate([x] * k, axis=ax)
        kw2 = {key: tile(val) for key, val in kw.items()}
        qT_all, dq_all = eng.rollout_jvp(tile(q0), tile(v0), tile(w0), tile(U, 1), tile(d),
                                         np.repeat(np.asarray(shifts, np.float64), B), **kw2)
        Lk = (tile(g) * qT_all).sum(-1).reshape(k, B)
        Gk = (tile(g) * dq_all).sum(-1).reshape(k, B)
        grad, qT = Gk[0], qT_all[:B]
        qm = mj_final(m, q0, v0, w0, U, S)                          # MuJoCo at its default solver settings
        bundle, eslope = {}, {}
        for j, sg in enumerate(BUNDLE):
            bundle[sg] = Gk[1 + j * nb:1 + (j + 1) * nb].mean(0)
            a_ = 1 + len(BUNDLE) * nb + 2 * j
            eslope[sg] = (Lk[a_] - Lk[a_ + 1]) / (2 * sg)
        hz = dict(t0=t0, worlds_touching=int(win[t0]), finite=bool(np.isfinite(grad).all()), derivative_exists=float(valid.mean()),
                  final_pos_err_m=stats(np.linalg.norm((qT - qm)[:, a0:a0 + 3], axis=1)),
                  slope_abs={f"{sg:g}": stats(np.abs(slope[sg])) for sg in (SIG_D,) + SIGMAS},
                  against_derivative={bk: cmp(grad[valid], fd[valid])},
                  against_slope={f"{sg:g}": {bk: cmp(grad, slope[sg])} for sg in SIGMAS},
                  bundle_against_slope={f"{sg:g}": cmp(bundle[sg], slope[sg]) for sg in BUNDLE},
                  bundle_against_engine_slope={f"{sg:g}": cmp(bundle[sg], eslope[sg]) for sg in BUNDLE},
                  engine_slope_against_slope={f"{sg:g}": cmp(eslope[sg], slope[sg]) for sg in BUNDLE},
                  largest_over_median={bk: float(np.abs(grad).max() / max(np.median(np.abs(grad)), 1e-30))})
        res["horizons"][str(H)] = hz
        keep.update({f"H{H}_slope_{sg:g}": slope[sg] for sg in slope})
        keep[f"H{H}_grad_{bk}"] = grad
        keep.update({f"H{H}_bundle_{sg:g}": bundle[sg] for sg in BUNDLE})
        keep.update({f"H{H}_eslope_{sg:g}": eslope[sg] for sg in BUNDLE})
        keep[f"H{H}_valid"] = valid
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{name}.rgb.{bk}" + (f".x{mult}" if mult != 1 else "")
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"{tag}.npz", **keep)
    return res


def line(r):
    out = [f"{r['scene']:30s}"]
    bk = r["backend"]
    for H, hz in r["horizons"].items():
        ad, s2 = hz["against_derivative"].get(bk, {}), hz["against_slope"]["0.01"].get(bk, {})
        out.append(f"H{H}: exists {hz['derivative_exists']:.2f} err {ad.get('rel_err_median', float('nan')):.1e} "
                   f"cos {ad.get('cosine', float('nan')):.2f} cos@1e-2 {s2.get('cosine', float('nan')):.2f}")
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
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    Hs = tuple(int(x) for x in a.H.split(","))
    if a.scene:
        print(line(run_scene(a.scene, a.out, Hs, a.nb, a.mult)), flush=True)
        return
    from . import pool
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f".rgb.{backends.name()}" + (f".x{a.mult}" if a.mult != 1 else "")
    order = [n for n in scenes.names(a.stage) if a.match in n and not (a.only and n not in a.only.split(","))]

    def work(n):
        f = out / f"{n}{tag}.json"
        if a.redo or not f.exists():
            lock = out / f"{n}{tag}.lock"
            if not pool.claim(lock):
                return None
            try:
                pr = subprocess.run([sys.executable, "-m", "hoi.rollgrad_b", "--scene", n, "--out", str(out), "--H", a.H,
                                     "--nb", str(a.nb), "--mult", str(a.mult)], capture_output=True, text=True)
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
