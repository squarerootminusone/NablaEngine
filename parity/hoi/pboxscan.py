"""Which validated scenes can candidate patch 0004 (plane-box as MuJoCo C) change? On every saved MuJoCo C reference
trajectory (out/ne64/stage*/, out/s17f64 .. s25f64), count the states where a box touching a plane gets a different
contact set under MuJoCo C's rule (corners past the box's centre skipped, at most 4, in corner order) than under the
unpatched engine's (every corner below the plane). A scene with none cannot change in its one-step test.

  python -m hoi.pboxscan --jobs 64 > out.txt"""
import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

SIGNS = np.array([[(1 if i & 1 else -1), (1 if i & 2 else -1), (1 if i & 4 else -1)] for i in range(8)], float)   # corner i: bits x, y, z, as the engine's loop


def scan(path):
    from hoi import scenes
    name = os.path.basename(path)[:-4]
    try:
        sc = scenes.get(name)
    except Exception as e:   # noqa: BLE001
        return name, None, f"no scene: {type(e).__name__}"
    m = mujoco.MjModel.from_xml_string(sc.xml)
    P, B = int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_BOX)
    pairs = []
    for k in range(m.npair):
        g1, g2 = int(m.pair_geom1[k]), int(m.pair_geom2[k])
        t = (m.geom_type[g1], m.geom_type[g2])
        if t == (P, B):
            pairs.append((g1, g2))
        elif t == (B, P):
            pairs.append((g2, g1))
    if not pairs:
        return name, 0, "no plane-box pair"
    Q = np.load(path)["ref_qpos"]
    Q = Q.reshape(-1, Q.shape[-1])
    d = mujoco.MjData(m)
    diff = 0
    for q in Q:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        hit = False
        for gp, gb in pairs:
            n = d.geom_xmat[gp].reshape(3, 3)[:, 2]
            cd = float(np.dot(d.geom_xpos[gb] - d.geom_xpos[gp], n))
            ld = (d.geom_xmat[gb].reshape(3, 3) @ (SIGNS * m.geom_size[gb]).T).T @ n
            dist = cd + ld
            eng = [i for i in range(8) if dist[i] < 0]
            c = []
            for i in range(8):
                if len(c) == 4:
                    break
                if ld[i] > 0:
                    continue
                if dist[i] < 0:
                    c.append(i)
            if c != eng:
                hit = True
                break
        diff += hit
    return name, diff, f"{len(pairs)} plane-box pairs, {len(Q)} states"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--root", default="../out")
    a = ap.parse_args()
    paths = sorted(glob.glob(f"{a.root}/ne64/stage*/*.npz") + glob.glob(f"{a.root}/s1[7-9]f64/*.npz")
                   + glob.glob(f"{a.root}/s2[0-6]f64/*.npz"))
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(scan, paths))
    for name, n, note in res:
        print(f"{name:55s} {n if n is not None else '-':>6} {note}", flush=True)
    hit = [r for r in res if r[1]]
    print(f"\n{len(res)} scenes; {len(hit)} with states where the patch changes the plane-box contacts: "
          + json.dumps({r[0]: r[1] for r in hit}))


if __name__ == "__main__":
    main()
