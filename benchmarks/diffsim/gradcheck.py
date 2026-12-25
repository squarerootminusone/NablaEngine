"""Gradient check on a few worlds: each simulator's gradient of the bench loss with respect to the 16 x nu controls
against central differences of the whole 16-step rollout in MuJoCo C (float64), and against NablaEngine's gradient.

  python gradcheck.py ref OUT_DIR [--cone elliptic]      # MuJoCo C central differences, eps 1e-6 and 1e-4 (CPU)
  python gradcheck.py compare OUT_DIR results/gradcheck.json

The benches save their gradients with --worlds 16 --mode grad --dump OUT_DIR/<name>.npy (the same 16 worlds: start
states 0 to 15, the controls drawn for 16 worlds). Central differences are taken twice, at eps 1e-6 and 1e-4: a world
whose two estimates disagree (cosine under 0.9) has a contact switch or another kink within reach of the rollout, and
no gradient is well defined there; the comparison counts only the worlds where they agree. Per simulator and world:
the cosine with the reference and the relative error |g - g_ref| / |g_ref|, over all 16 x nu entries. A dump named
*_elliptic is compared with the reference of the scene with an elliptic friction cone (--cone elliptic)."""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

EPS = (1e-6, 1e-4)
_W = {}


def _init(cone):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(common.XML))
    if cone == "elliptic":
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    _W.update(m=m, d=mujoco.MjData(m), z=common.tool_z(m))


def _loss(i, u, st):
    import mujoco
    m, d, z = _W["m"], _W["d"], _W["z"]
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = st["qpos"][i], st["qvel"][i], st["warm"][i]
    for t in range(common.H):
        d.ctrl[:] = u[t]
        mujoco.mj_step(m, d)
    return d.qpos[z] + 1e-3 * float(d.qvel @ d.qvel)


def _world(job):
    i, B = job
    m = _W["m"]
    st = common.states(B)
    U = common.controls(m, st["ctrl"])[:, i]
    out = np.zeros((len(EPS), common.H, m.nu))
    for e, eps in enumerate(EPS):
        for t in range(common.H):
            for k in range(m.nu):
                up, dn = U.copy(), U.copy()
                up[t, k] += eps
                dn[t, k] -= eps
                out[e, t, k] = (_loss(i, up, st) - _loss(i, dn, st)) / (2 * eps)
    return out


def ref(out_dir, B, cone):
    with mp.get_context("fork").Pool(min(B, os.cpu_count()), initializer=_init, initargs=(cone,)) as pool:
        g = np.stack(pool.map(_world, [(i, B) for i in range(B)]))      # (B, 2, H, nu)
    for e, eps in enumerate(EPS):
        np.save(Path(out_dir) / f"fd_{cone}_{eps:g}.npy", g[:, e].transpose(1, 0, 2))
    print("reference written", g.shape)


def _cmp(g, r):
    """Per world: cosine and relative error over the H x nu entries."""
    g, r = g.transpose(1, 0, 2).reshape(g.shape[1], -1), r.transpose(1, 0, 2).reshape(r.shape[1], -1)
    nr, ng = np.linalg.norm(r, axis=1), np.linalg.norm(g, axis=1)
    cos = np.einsum("ij,ij->i", g, r) / np.maximum(nr * ng, 1e-300)
    rel = np.linalg.norm(g - r, axis=1) / np.maximum(nr, 1e-300)
    return cos, rel


def compare(out_dir, out_json):
    out_dir = Path(out_dir)
    refs = {}
    for cone in ("pyramidal", "elliptic"):
        if (out_dir / f"fd_{cone}_1e-06.npy").exists():
            f6, f4 = np.load(out_dir / f"fd_{cone}_1e-06.npy"), np.load(out_dir / f"fd_{cone}_0.0001.npy")
            refs[cone] = (f6, _cmp(f4, f6)[0] > 0.9, _cmp(f4, f6)[0])
    f6, smooth, self_cos = refs["pyramidal"]
    res = {"reference": "MuJoCo C central differences of the 16-step rollout, eps 1e-6, float64",
           "worlds": int(f6.shape[1]), "smooth_worlds": int(smooth.sum()),
           "fd_self_cosine": [round(float(x), 4) for x in self_cos], "sims": {}}
    if "elliptic" in refs:
        res["smooth_worlds_elliptic"] = int(refs["elliptic"][1].sum())
    nab = np.load(out_dir / "nablaengine.npy") if (out_dir / "nablaengine.npy").exists() else None
    for p in sorted(out_dir.glob("*.npy")):
        if p.stem.startswith("fd_"):
            continue
        g = np.load(p)
        f6, smooth, _ = refs["elliptic" if p.stem.endswith("_elliptic") else "pyramidal"]
        if g.shape != f6.shape:
            res["sims"][p.stem] = {"error": f"shape {g.shape} against {f6.shape}"}
            continue
        fin = np.isfinite(g).reshape(g.shape[0], g.shape[1], -1).all(axis=(0, 2))
        cos, rel = _cmp(np.nan_to_num(g), f6)
        k = smooth & fin
        row = {"finite_worlds": int(fin.sum()),
               "fd_cos_median": float(np.median(cos[k])) if k.any() else None,
               "fd_cos_min": float(np.min(cos[k])) if k.any() else None,
               "fd_rel_err_median": float(np.median(rel[k])) if k.any() else None,
               "fd_cos_per_world": [round(float(x), 4) for x in cos]}
        if nab is not None and p.stem != "nablaengine":
            c2, r2 = _cmp(np.nan_to_num(g), nab)
            row.update(nabla_cos_median=float(np.median(c2[fin])) if fin.any() else None,
                       nabla_rel_err_median=float(np.median(r2[fin])) if fin.any() else None)
        res["sims"][p.stem] = row
    Path(out_json).write_text(json.dumps(res, indent=1) + "\n")
    print(f"FD self-consistent worlds: {res['smooth_worlds']} of {res['worlds']}")
    for s, r in res["sims"].items():
        print(f"{s:28s}", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if "per_world" not in k})


if __name__ == "__main__":
    if sys.argv[1] == "ref":
        ref(sys.argv[2], 16, sys.argv[sys.argv.index("--cone") + 1] if "--cone" in sys.argv else "pyramidal")
    else:
        compare(sys.argv[2], sys.argv[3])
