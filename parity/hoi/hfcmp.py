"""(step 27) Contact by contact on a heightfield scene: in the states where the engine's one-step result differs from
MuJoCo C's (one_rel above --above in the validation's npz), the heightfield contacts of each robot geom in both
simulators at that state: count, depths and positions (the engine's from a one-substep step: the contacts it found
at the start state). Prints the geoms whose contacts differ, with both lists.

  python -m hoi.hfcmp --scene s27_g1_largebox_hf_free --dir ../out/s27f64 [--above 1e-3] [--max 20]
"""
import argparse
import json

import mujoco
import numpy as np

from . import scenes
from .engine import Engine, hfield_terrain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--above", type=float, default=1e-3)
    ap.add_argument("--max", type=int, default=20)
    a = ap.parse_args()
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    m.opt.iterations, m.opt.tolerance, m.opt.ls_iterations = 200, 0.0, 50
    m.opt.ccd_iterations, m.opt.ccd_tolerance = 200, 1e-10
    z = np.load(f"{a.dir}/{a.scene}.npz")
    one, Q = z["one_rel"], z["ref_qpos"]
    bad = np.argwhere(one > a.above)[:a.max]
    ter = hfield_terrain(sc, m)
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"), terrain=ter)
    hf = m.geom("hf").id
    hpair = {p: int(m.pair_geom2[p] if m.pair_geom1[p] == hf else m.pair_geom1[p])
             for p in range(m.npair) if hf in (m.pair_geom1[p], m.pair_geom2[p])}
    d = mujoco.MjData(m)
    R = eng.R
    q = np.asarray([Q[t, b] for t, b in bad], R)
    v = np.zeros((len(bad), m.nv), R)   # (contacts depend on the pose only)
    w = np.zeros((len(bad), m.nv), R)
    u = np.zeros((len(bad), m.nu), R)
    _, _, c = eng.contacts(q, v, w, u)
    out = []
    for i, (t, b) in enumerate(bad):
        d.qpos[:] = Q[t, b]
        mujoco.mj_forward(m, d)
        mj = {}
        for k in range(d.ncon):
            cc = d.contact[k]
            if hf in (cc.geom1, cc.geom2):
                g = cc.geom2 if cc.geom1 == hf else cc.geom1
                mj.setdefault(g, []).append((float(cc.dist), cc.pos.copy(), cc.frame[:3].copy()))
        en = {}
        for k in np.nonzero(c["valid"][i])[0]:
            p = int(c["pair"][i, k])
            if p in hpair:
                en.setdefault(hpair[p], []).append((float(c["dist"][i, k]), c["pos"][i, k].astype(float),
                                                    c["normal"][i, k].astype(float)))
        for g in sorted(set(mj) | set(en)):
            A = sorted(mj.get(g, []), key=lambda x: x[0])
            E = sorted(en.get(g, []), key=lambda x: x[0])
            same = len(A) == len(E) and all(abs(x[0] - y[0]) < 1e-9 and np.linalg.norm(x[1] - y[1]) < 1e-7
                                            for x, y in zip(A, E))
            if not same:
                out.append(dict(t=int(t), b=int(b), one_rel=float(one[t, b]), geom=m.geom(g).name,
                                deep=bool(min([x[0] for x in A] or [0.0]) < -float(m.geom_size[g][0])),
                                size=m.geom_size[g].tolist(),
                                mujoco=[(round(x[0], 7), np.round(x[1], 4).tolist(), np.round(x[2], 4).tolist()) for x in A],
                                engine=[(round(x[0], 7), np.round(x[1], 4).tolist(), np.round(x[2], 4).tolist()) for x in E]))
    states_diff = {(o["t"], o["b"]) for o in out}
    states_deep = {(o["t"], o["b"]) for o in out if o["deep"]}
    print(json.dumps(dict(scene=a.scene, states=len(bad), states_with_a_differing_geom=len(states_diff),
                          states_whose_differing_geoms_include_a_deep_contact=len(states_deep),
                          differing=len(out), deep=sum(o["deep"] for o in out), cases=out[:12]), indent=1))


if __name__ == "__main__":
    main()
