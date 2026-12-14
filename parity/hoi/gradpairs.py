"""Which contact pairs are active in the states where a gradient check's velocity block fails, against those where it
passes: reads <out>/<scene>.grad.npz (hoi.gradcheck), steps MuJoCo from each compared state and counts geom pairs by
body names. A diagnostic.

  python -m hoi.gradpairs --scene s5_grab_binoculars --grad ../out/grad64all
"""
import argparse
import json
from collections import Counter

import mujoco
import numpy as np

from . import mjc, scenes
from .gradcheck import step_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--grad", required=True)
    ap.add_argument("--block", default="velocity")
    a = ap.parse_args()
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    mt = mjc.tight(m)
    d = mujoco.MjData(mt)
    z = np.load(f"{a.grad}/{a.scene}.grad.npz")
    rows = z[f"rows_{a.block}"]
    q, v = z["qpos"], z["qvel"]
    u = z["ctrl"]
    fd, eng, idx = rows[:, 0], rows[:, 1], rows[:, 4].astype(int)
    e = np.abs(eng - fd) / np.maximum(np.abs(fd), 1e-3 * np.abs(fd).max())
    bad = e > 0.1

    def body(g):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or f"b{int(m.geom_bodyid[g])}"

    def gtype(g):
        return mujoco.mjtGeom(int(m.geom_type[g])).name[len("mjGEOM_"):].lower()

    cnt = {True: Counter(), False: Counter()}
    kinds = {True: Counter(), False: Counter()}
    for k, i in enumerate(idx):
        mujoco.mj_resetData(mt, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], u[i]
        mujoco.mj_forward(mt, d)
        seen, kseen = set(), set()
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            b1, b2 = sorted((body(g1), body(g2)))
            seen.add(f"{b1}|{b2}")
            kseen.add("-".join(sorted((gtype(g1), gtype(g2)))) + (" elliptic" if c.dim > 3 or m.opt.cone else ""))
        for s_ in seen:
            cnt[bool(bad[k])][s_] += 1
        for s_ in kseen:
            kinds[bool(bad[k])][s_] += 1
    nb, ng = int(bad.sum()), int((~bad).sum())
    out = dict(scene=a.scene, block=a.block, bad=nb, good=ng,
               pairs={p: [cnt[True][p] / max(nb, 1), cnt[False][p] / max(ng, 1)] for p in set(cnt[True]) | set(cnt[False])},
               kinds={p: [kinds[True][p] / max(nb, 1), kinds[False][p] / max(ng, 1)]
                      for p in set(kinds[True]) | set(kinds[False])})
    print(json.dumps(out))
    lift = sorted(out["pairs"].items(), key=lambda x: -(x[1][0] - x[1][1]))
    print(f"{a.scene}: {nb} failing, {ng} passing directions; pairs by share of failing minus passing states:")
    for p, (fb, fg) in lift[:12]:
        print(f"  {p:50s} failing {fb:.2f} passing {fg:.2f}")
    for p, (fb, fg) in sorted(out["kinds"].items(), key=lambda x: -(x[1][0] - x[1][1])):
        print(f"  kind {p:40s} failing {fb:.2f} passing {fg:.2f}")


if __name__ == "__main__":
    main()
