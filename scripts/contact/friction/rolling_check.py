"""Rolling friction (condim 6): the per-world parameters' gradients against central differences of MuJoCo C, on
models/condim6_mix.xml (contacts of condim 1, 3, 4 and 6 in one world) and its elliptic copy.

The friction input (all frictional pairs as foot pairs: the sliding friction, which also sets the elliptic rows' D) and
the masses of the bodies that roll (body_inertial with invweight0="per_world_mass": the contact rows' inverse weights
move with the mass). The state gradients are parity/hoi.gradcheck's (step 53).

  DK_FP64=1 python scripts/contact/friction/rolling_check.py [--ell] [--nworld 128]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
MODELS = Path(__file__).resolve().parent / "models"
BODIES = ("b1", "cap", "box")   # condim 6, 6 and 4
SUB = 4


def states(m, B, seed=0):
    """B states of rollouts from perturbed poses and velocities, after 5 to 60 steps (the bodies on the floor)."""
    import mujoco
    rng = np.random.default_rng(seed)
    Q, V, U = [], [], []
    for _ in range(B):
        d = mujoco.MjData(m)
        d.qvel[:] = rng.normal(0, 0.3, m.nv)
        d.ctrl[:] = rng.uniform(-0.1, 0.2, m.nu)
        for _ in range(rng.integers(5, 60)):
            mujoco.mj_step(m, d)
        Q.append(d.qpos.astype(np.float32)); V.append(d.qvel.astype(np.float32)); U.append(d.ctrl.astype(np.float32))
    return [np.asarray(x, np.float64) for x in (Q, V, U)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ell", action="store_true", help="the elliptic model")
    p.add_argument("--nworld", type=int, default=128)
    p.add_argument("--eps", type=float, default=1e-5, help="relative nudge of a parameter")
    a = p.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablaengine import jax_ffi
    from nablaengine.engine.per_world.params import PhysicsParams
    m = mujoco.MjModel.from_xml_path(str(MODELS / ("condim6_mix_ell.xml" if a.ell else "condim6_mix.xml")))
    m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance, m.opt.ls_tolerance = 200, 100, 1e-12, 1e-12
    R = jax_ffi.real_dtype()
    if R == np.float64:
        jax.config.update("jax_enable_x64", True)
    B, ids = a.nworld, [m.body(b).id for b in BODIES]
    q, v, u = states(m, B)
    rng = np.random.default_rng(1)
    fric = [k for k in range(m.npair) if m.pair_dim[k] >= 3]
    mu = rng.uniform(0.3, 0.9, B).astype(np.float32).astype(np.float64)
    P = PhysicsParams(fields=("body_inertial",), inertial_bodies=BODIES, invweight0="per_world_mass")
    x = np.tile(P.defaults(m, fric)["body_inertial"].reshape(1, len(ids), -1), (B, 1, 1))
    x[:, :, 0] *= rng.uniform(0.6, 1.6, (B, len(ids)))
    block = P.pack(m.nv, body_inertial=x.reshape(B, -1))
    info = jax_ffi.init(model=m, foot_pairs=fric, params=P)
    j = lambda z: jnp.asarray(np.asarray(z, R))
    com = np.concatenate([np.zeros((B, int(info["com_words"]) - block.shape[1])), block], 1)
    gq, gv = np.zeros((B, m.nq)), rng.standard_normal((B, m.nv))
    r = jax_ffi.forward(j(q), j(v), j(np.zeros((B, m.nv))), j(u), j(mu), j(com), substeps=SUB, iterations=100, tape=True)
    g = jax_ffi.backward(r[4], j(mu), j(com), j(gq), j(gv), substeps=SUB, clamp_kv=1)
    v1, g_par, g_mu = np.asarray(r[1], np.float64), np.asarray(g[-2], np.float64), np.asarray(g[-1], np.float64)

    def step(w, mu_w, mass):
        mm = m.__copy__()
        mm.pair_friction[fric, :2] = mu_w
        for b, ms, inr in zip(ids, mass, block[w].reshape(len(ids), -1)[:, 1:4]):
            mm.body_mass[b], mm.body_inertia[b] = ms, inr
        d = mujoco.MjData(mm)
        mujoco.mj_setConst(mm, d)   # (body_invweight0, and dof_M0: the mass matrix of a simple body)
        mujoco.mj_resetData(mm, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[w], v[w], u[w]
        n = []
        for _ in range(SUB):
            mujoco.mj_step(mm, d)
            n += [d.ncon, d.nefc]
        return d.qvel.copy(), n

    out = dict(model="elliptic" if a.ell else "pyramidal", fp64=R == np.float64, worlds=B)
    rows = {k: [] for k in ("friction",) + tuple("mass_" + b for b in BODIES)}
    fwd = []
    for w in range(B):
        mass = block[w].reshape(len(ids), -1)[:, 0].astype(np.float64)
        v0, n0 = step(w, mu[w], mass)
        fwd.append(np.abs(v0 - v1[w]).max())
        for k, key in enumerate(rows):
            def fd(h):
                s = []
                for sg in (1, -1):
                    ms = mass.copy()
                    if k:
                        ms[k - 1] *= 1 + sg * h
                    s.append(step(w, mu[w] * (1 + sg * h) if k == 0 else mu[w], ms))
                x0 = mu[w] if k == 0 else mass[k - 1]
                return gv[w] @ (s[0][0] - s[1][0]) / (2 * h * x0), s[0][1] == n0 and s[1][1] == n0
            (d1, ok1), (d3, ok3) = fd(a.eps), fd(a.eps / 3)
            if ok1 and ok3 and abs(d1 - d3) <= 0.01 * max(abs(d1), 1e-3):
                rows[key].append((d1, g_mu[w] if k == 0 else g_par[w].reshape(len(ids), -1)[k - 1, 0]))
    out["forward_qvel_abs_median"], out["forward_qvel_abs_max"] = float(np.median(fwd)), float(np.max(fwd))
    ok = bool(np.isfinite(g_par).all() and np.isfinite(g_mu).all())
    for key, rr in rows.items():
        t, e = np.array(rr).reshape(-1, 2).T
        err = np.abs(e - t) / np.maximum(np.abs(t), 1e-3 * np.abs(t).max())
        out[key] = dict(n=len(t), median=float(np.median(err)), p90=float(np.quantile(err, 0.9)),
                        within_10pct=float((err < 0.1).mean()), cosine=float(t @ e / (np.linalg.norm(t) * np.linalg.norm(e))))
        ok = ok and len(t) >= B // 4 and out[key]["median"] < 1e-2 and out[key]["within_10pct"] > 0.95
    out["passed"] = bool(ok)
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
