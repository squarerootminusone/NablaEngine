"""Which MuJoCo collision path is right where they disagree? Exact penetration of two convex polyhedra by separating axes.

For a pair of convex polyhedra (mesh hulls and boxes) the penetration depth is the smallest overlap of their projections
over all directions, and it is reached on a face normal of either body or on the cross product of an edge of each. On
MuJoCo's own rollout of a scene, at every state where MuJoCo 3.17's default collision (native ccd with multiccd) and
libccd (native ccd off) disagree on a polyhedron pair (a normal more than 10 degrees apart or depths more than 2 mm
apart), this computes the exact depth and normal and says which of the two is closer.

  python -m hoi.satcheck --out ../out/satcheck.json --jobs 36 [--scene s4_ph_cuttingboard ...] [--per-scene 400]
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from . import mjc, scenes

BOX = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)


def local_hull(m, g):
    """vertices, face normals and unique edge directions of geom g in its own frame (None if not a polyhedron)"""
    t = int(m.geom_type[g])
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = int(m.geom_dataid[g])
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(np.float64)
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        v = BOX * m.geom_size[g]
    else:
        return None
    h = ConvexHull(v)
    v = v[h.vertices]
    h = ConvexHull(v)
    fn = h.equations[:, :3]
    fn = np.unique(np.round(fn, 9), axis=0)
    e = []
    for s in h.simplices:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            dvec = v[s[b]] - v[s[a]]
            dvec /= np.linalg.norm(dvec)
            e.append(dvec if dvec[np.argmax(np.abs(dvec))] > 0 else -dvec)
    e = np.unique(np.round(np.array(e), 7), axis=0)
    return v, fn, e


def exact(hA, hB, pA, RA, pB, RB):
    """penetration depth (> 0 overlap) and the normal pointing from A to B"""
    vA, vB = hA[0] @ RA.T + pA, hB[0] @ RB.T + pB
    ax = [hA[1] @ RA.T, hB[1] @ RB.T]
    eA, eB = hA[2] @ RA.T, hB[2] @ RB.T
    c = np.cross(eA[:, None, :], eB[None, :, :]).reshape(-1, 3)
    n = np.linalg.norm(c, axis=1)
    ax.append(c[n > 1e-6] / n[n > 1e-6, None])
    ax = np.concatenate(ax)
    best = (np.inf, None)
    for k in range(0, len(ax), 4096):    # in chunks: the edge-pair axes of two finger meshes run to 10^5
        x = ax[k:k + 4096]
        a, b = vA @ x.T, vB @ x.T
        o1 = a.max(0) - b.min(0)          # overlap if B is pushed along +axis
        o2 = b.max(0) - a.min(0)          # overlap if B is pushed along -axis
        i1, i2 = np.argmin(o1), np.argmin(o2)
        if o1[i1] < best[0]:
            best = (float(o1[i1]), x[i1])
        if o2[i2] < best[0]:
            best = (float(o2[i2]), -x[i2])
    return best


def ang(a, b):
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def one(args):
    name, per, budget, outdir = args
    f = Path(outdir) / f"{name}.sat.json"
    if f.exists():
        return json.loads(f.read_text())
    r = _one(name, per, budget)
    f.write_text(json.dumps(r))
    return r


def _one(name, per, budget):
    try:
        sc = scenes.get(name)
        m = mujoco.MjModel.from_xml_string(sc.xml)
        T, B, _ = sc.ctrl.shape
        ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
        t0 = time.time()
        ml = m.__copy__()
        ml.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        d, dl = mujoco.MjData(m), mujoco.MjData(ml)
        hulls = {}
        rows, agree = [], []
        order = np.random.default_rng(0).permutation(T * B)
        for s in order:
            if len(rows) >= per or time.time() - t0 > budget:
                break
            t, w = divmod(int(s), B)
            for dd, mm in ((d, m), (dl, ml)):
                dd.qpos[:] = ref["qpos"][t, w]
                dd.qvel[:] = ref["qvel"][t, w]
                mujoco.mj_kinematics(mm, dd)
                mujoco.mj_collision(mm, dd)
            P = {}
            for k, dd in ((0, d), (1, dl)):
                for c in dd.contact[:dd.ncon]:
                    P.setdefault((int(c.geom1), int(c.geom2)), [[], []])[k].append((c.frame[:3].copy(), -float(c.dist)))
            for (g1, g2), (A, L) in P.items():
                for g in (g1, g2):
                    if g not in hulls:
                        hulls[g] = local_hull(m, g)
                if hulls[g1] is None or hulls[g2] is None or not A or not L:
                    continue
                nA, dA = max(A, key=lambda x: x[1])     # the deepest contact of each path
                nL, dL = max(L, key=lambda x: x[1])
                if ang(nA, nL) <= 10 and abs(dA - dL) <= 2e-3:
                    if len(agree) < 100 and dA > 2e-4:   # self-test of the checker where both paths agree
                        dep, n = exact(hulls[g1], hulls[g2], d.geom_xpos[g1], d.geom_xmat[g1].reshape(3, 3),
                                       d.geom_xpos[g2], d.geom_xmat[g2].reshape(3, 3))
                        agree.append((1000 * abs(dep - dA), ang(nA, n)))
                    continue
                dep, n = exact(hulls[g1], hulls[g2], d.geom_xpos[g1], d.geom_xmat[g1].reshape(3, 3),
                               d.geom_xpos[g2], d.geom_xmat[g2].reshape(3, 3))
                rows.append(dict(t=t, w=w, pair=f"{m.geom(g1).name}-{m.geom(g2).name}", exact_mm=1000 * dep,
                                 default_mm=1000 * dA, libccd_mm=1000 * dL, default_deg=ang(nA, n), libccd_deg=ang(nL, n)))
        ag = np.array(agree).reshape(-1, 2)
        selftest = dict(n=len(ag), depth_err_mm_p90=float(np.percentile(ag[:, 0], 90)) if len(ag) else None,
                        normal_deg_p90=float(np.percentile(ag[:, 1], 90)) if len(ag) else None)
        if not rows:
            return dict(scene=name, n=0, selftest=selftest)
        R = {k: np.array([r[k] for r in rows]) for k in rows[0] if k not in ("t", "w", "pair")}
        eD, eL = np.abs(R["default_mm"] - R["exact_mm"]), np.abs(R["libccd_mm"] - R["exact_mm"])
        worst = max(rows, key=lambda r: abs(r["default_mm"] - r["exact_mm"]))
        return dict(scene=name, n=len(rows), selftest=selftest,
                    default_depth_err_mm=dict(median=float(np.median(eD)), p90=float(np.percentile(eD, 90)), max=float(eD.max())),
                    libccd_depth_err_mm=dict(median=float(np.median(eL)), p90=float(np.percentile(eL, 90)), max=float(eL.max())),
                    default_normal_deg=dict(median=float(np.median(R["default_deg"])), p90=float(np.percentile(R["default_deg"], 90))),
                    libccd_normal_deg=dict(median=float(np.median(R["libccd_deg"])), p90=float(np.percentile(R["libccd_deg"], 90))),
                    default_closer=float(np.mean(eD + 1e-6 * R["default_deg"] < eL + 1e-6 * R["libccd_deg"])),
                    default_normal_closer=float(np.mean(R["default_deg"] < R["libccd_deg"])),
                    worst_default=worst, sample=rows[:20])
    except Exception as e:
        return dict(scene=name, error=repr(e)[:300])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--scene", nargs="*")
    p.add_argument("--per-scene", type=int, default=400)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--budget", type=float, default=900, help="seconds of checking per scene after its rollout")
    a = p.parse_args()
    names = a.scene or [n for st in (2, 3, 4, 5) for n in scenes.names(st)]
    outdir = Path(a.out).with_suffix("")
    outdir.mkdir(parents=True, exist_ok=True)
    with Pool(a.jobs, maxtasksperchild=1) as pool:
        res = list(pool.imap_unordered(one, [(n, a.per_scene, a.budget, outdir) for n in names]))
    json.dump(res, open(a.out, "w"), indent=1)
    for r in res:
        if r.get("n"):
            print("%-30s n %4d | depth error mm median/p90/max: default %.2f %.2f %.1f  libccd %.2f %.2f %.1f | normal deg "
                  "median/p90: default %.0f %.0f  libccd %.0f %.0f | default closer %.0f%%" % (
                      r["scene"], r["n"], *r["default_depth_err_mm"].values(), *r["libccd_depth_err_mm"].values(),
                      *r["default_normal_deg"].values(), *r["libccd_normal_deg"].values(), 100 * r["default_closer"])
                  + " | self-test %s" % r["selftest"])
        elif r.get("error"):
            print(r["scene"], r["error"])


if __name__ == "__main__":
    main()
