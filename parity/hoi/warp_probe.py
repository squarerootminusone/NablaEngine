"""Three-way contact counts: MuJoCo C, NablaEngine and MuJoCo Warp at the states where the first two disagree.

The engine's convex collision is a port of MuJoCo Warp's. Where the engine and MuJoCo C return a different number of
contacts for a pair, this runs MuJoCo Warp's own collision on the same states. If Warp agrees with the engine the
difference is one between Warp and C; if Warp agrees with C it is a fault of the port.

  python -m hoi.warp_probe --scene s3_shadow_wrap_box [--states 64] [--show 4]
"""
import argparse
import inspect
from collections import Counter

import mujoco
import numpy as np

from . import mjc, scenes
from .contacts_check import mj_contacts


def warp_contacts(m, q, look):
    """MuJoCo Warp's contacts at each pose: per state a list of (pair, dist, pos, normal)."""
    import mujoco_warp as mjw
    import warp as wp
    N = len(q)
    d0 = mujoco.MjData(m)
    mujoco.mj_forward(m, d0)
    wm = mjw.put_model(m)
    kw = dict(nworld=N, nconmax=128, njmax=512, naconmax=128 * N)
    par = inspect.signature(mjw.put_data).parameters
    wd = mjw.put_data(m, d0, **{k: x for k, x in kw.items() if k in par})
    wd.qpos = wp.array(np.asarray(q, np.float32), dtype=wp.float32)
    for fn in ("kinematics", "com_pos", "camlight", "collision"):
        if hasattr(mjw, fn):
            getattr(mjw, fn)(wm, wd)
    wp.synchronize()
    nacon = wd.nacon if hasattr(wd, "nacon") else wd.ncon
    n = int(nacon.numpy().reshape(-1)[0])
    c = wd.contact
    world, geom, dist = c.worldid.numpy()[:n], c.geom.numpy()[:n], c.dist.numpy()[:n]
    pos, frame = c.pos.numpy()[:n], c.frame.numpy()[:n].reshape(n, 9)
    out = [[] for _ in range(N)]
    for k in range(n):
        g = (int(geom[k, 0]), int(geom[k, 1]))
        p = look.get(g, look.get(g[::-1], -1))
        out[int(world[k])].append((p, float(dist[k]), pos[k], frame[k, :3]))
    return out, mjw.__version__ if hasattr(mjw, "__version__") else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--states", type=int, default=64)
    ap.add_argument("--show", type=int, default=4)
    ap.add_argument("--pair", help="only pairs whose name contains this")
    ap.add_argument("--pair-exact", help="with --normals: print the contacts of this pair in the first --show states")
    ap.add_argument("--normals", action="store_true", help="for the pairs named by --pair: the angle between the "
                    "contact normals of MuJoCo C, the engine and MuJoCo Warp where all three have the same count")
    a = ap.parse_args()
    from .engine import Engine
    np.set_printoptions(precision=7, suppress=True, linewidth=220)
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(m.npair)]
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"))
    _, _, c = eng.contacts(q, v, w, u)
    maxc = c["pair"].shape[1]
    E = np.where(c["valid"], c["pair"], -1)
    C = mj_contacts(m, q, v, w, u, maxc)
    if a.normals:
        P = [p for p in range(m.npair) if a.pair and a.pair in names[p]]
        idx = np.nonzero(np.isin(C["pair"], P).any(1))[0]
        idx = np.random.default_rng(0).choice(idx, min(len(idx), a.states), replace=False)
        W, ver = warp_contacts(m, q[idx], mjc.pair_lookup(m))
        print("mujoco_warp", ver, "states", len(idx))
        def ang(x, y):   # cross-product form: arccos near 1 turns float32 length error into a false angle
            x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
            return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(x, y)), np.dot(x, y))))
        for p in P:
            ce, cw, ew, same = [], [], [], 0
            for k, i in enumerate(idx):
                jc = list(np.nonzero(C["pair"][i] == p)[0])
                je = list(np.nonzero(E[i] == p)[0])
                ws = [x for x in W[k] if x[0] == p and x[1] < 0]
                if not jc or not (len(jc) == len(je) == len(ws)):
                    continue
                same += 1
                if same <= a.show and a.pair_exact and names[p] == a.pair_exact:
                    print(f"    state {i}:")
                    for j in jc:
                        print(f"      C      dist {C['dist'][i, j]: .4e} pos {C['pos'][i, j]} n {C['normal'][i, j]}")
                    for j in je:
                        print(f"      engine dist {c['dist'][i, j]: .4e} pos {c['pos'][i, j]} n {c['normal'][i, j]}")
                    for x in ws:
                        print(f"      Warp   dist {x[1]: .4e} pos {x[2]} n {x[3]}")
                for j in jc:   # nearest by position in the other two
                    e = min(je, key=lambda t: np.linalg.norm(c["pos"][i, t] - C["pos"][i, j]))
                    x = min(ws, key=lambda t: np.linalg.norm(t[2] - C["pos"][i, j]))
                    ce.append(ang(C["normal"][i, j], c["normal"][i, e]))
                    cw.append(ang(C["normal"][i, j], x[3]))
                    ew.append(ang(c["normal"][i, e], x[3]))
            f = lambda x: f"med {np.median(x):.1e} p90 {np.percentile(x, 90):.1e} max {np.max(x):.1e}" if x else "-"
            print(f"  {names[p]}: {same} states with equal counts | normal angle, degrees: C-engine {f(ce)} | "
                  f"C-Warp {f(cw)} | engine-Warp {f(ew)}")
        return
    todo = []
    for p in range(m.npair):
        if a.pair and a.pair not in names[p]:
            continue
        nc, ne = (C["pair"] == p).sum(1), (E == p).sum(1)
        todo += [(int(i), p) for i in np.nonzero(nc != ne)[0]]
    print(f"{a.scene}: {len(todo)} (state, pair) with a count difference between MuJoCo C and the engine")
    if not todo:
        return
    rng = np.random.default_rng(0)
    pick = [todo[i] for i in sorted(rng.choice(len(todo), min(a.states, len(todo)), replace=False))]
    idx = [i for i, _ in pick]
    W, ver = warp_contacts(m, q[idx], mjc.pair_lookup(m))
    print("mujoco_warp", ver)
    tally, kinds = Counter(), Counter()
    for k, (i, p) in enumerate(pick):
        nc, ne = int((C["pair"][i] == p).sum()), int((E[i] == p).sum())
        nw = sum(1 for x in W[k] if x[0] == p and x[1] < 0)
        tally["Warp = engine" if nw == ne else ("Warp = C" if nw == nc else "Warp differs from both")] += 1
        kinds[f"C {nc} / engine {ne} / Warp {nw}"] += 1
    print(" ", dict(tally))
    for s, n in kinds.most_common(12):
        print(f"    {s}: {n}")
    for k, (i, p) in enumerate(pick[:a.show]):
        print(f"  state {i} pair {names[p]}")
        for j in np.nonzero(C["pair"][i] == p)[0]:
            print(f"    C      dist {C['dist'][i, j]: .3e} pos {C['pos'][i, j]} n {C['normal'][i, j]}")
        for j in np.nonzero(E[i] == p)[0]:
            print(f"    engine dist {c['dist'][i, j]: .3e} pos {c['pos'][i, j]} n {c['normal'][i, j]}")
        for x in W[k]:
            if x[0] == p:
                print(f"    Warp   dist {x[1]: .3e} pos {x[2]} n {x[3]}")


if __name__ == "__main__":
    main()
