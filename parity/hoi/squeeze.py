"""Does the engine's one-step error follow the squeeze on the object? For each state of a validated scene (the npz of
hoi.validate) this replays MuJoCo's rollout, sums the magnitudes of all contact forces on the object and divides by
the magnitude of their vector sum plus gravity (the net force): a ratio of 1 is an object pushed from one side, a
ratio of 100 an object held between forces a hundred times larger than what moves it. A single-precision sum of
such forces loses about ratio * 6e-8 of the net force. Prints the rank correlation of the ratio with the engine's
one-step error and the error in bins of the ratio, next to MuJoCo's own noise floor in the same bins.

  python -m hoi.squeeze --scene s5_grab_phone --dir ../out/grab2/stage5 [--every 4]
"""
import argparse
import json

import mujoco
import numpy as np

from . import mjc, scenes


def ranks(x):
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--every", type=int, default=4)
    a = p.parse_args()
    sc = scenes.get(a.scene)
    z = np.load(f"{a.dir}/{a.scene}.npz")
    err, floor = z["one_rel"], z["one_rel_floor"]                    # (T, B)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    d = mujoco.MjData(m)
    ob = m.body("obj").id
    mass = float(m.body_subtreemass[ob])
    g = np.asarray(m.opt.gravity)
    T, B = err.shape
    rows = []
    f6 = np.zeros(6)
    for t in range(0, T, a.every):
        for b in range(B):
            d.qpos[:], d.qvel[:] = ref["qpos"][t, b], ref["qvel"][t, b]
            d.ctrl[:] = sc.ctrl[t, b]
            mujoco.mj_forward(m, d)
            tot, net = 0.0, mass * g.copy()
            for i in range(d.ncon):
                c = d.contact[i]
                b1, b2 = int(m.geom_bodyid[c.geom[0]]), int(m.geom_bodyid[c.geom[1]])
                if ob not in (b1, b2):
                    continue
                mujoco.mj_contactForce(m, d, i, f6)
                fw = c.frame.reshape(3, 3).T @ f6[:3]                 # contact frame -> world
                fw = fw if b2 == ob else -fw                          # force on the object
                tot += np.linalg.norm(fw)
                net += fw
            if tot > 0:
                rows.append((tot / max(np.linalg.norm(net), 1e-9), err[t, b], floor[t, b], tot / (mass * 9.81)))
    R = np.array(rows)
    ok = np.isfinite(R).all(1)
    R = R[ok]
    rho = float(np.corrcoef(ranks(R[:, 0]), ranks(R[:, 1]))[0, 1])
    rho_f = float(np.corrcoef(ranks(R[:, 0]), ranks(R[:, 2]))[0, 1])
    bins = [1, 3, 10, 30, 100, 1e9]
    out = dict(scene=a.scene, states=int(len(R)), rank_corr_engine=rho, rank_corr_floor=rho_f,
               squeeze_median=float(np.median(R[:, 0])), squeeze_p90=float(np.percentile(R[:, 0], 90)),
               load_over_weight_median=float(np.median(R[:, 3])), bins=[])
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if s.sum():
            out["bins"].append(dict(lo=lo, hi=hi, n=int(s.sum()), engine_med=float(np.median(R[s, 1])),
                                    floor_med=float(np.median(R[s, 2])), engine_p90=float(np.percentile(R[s, 1], 90))))
    print(json.dumps(out), flush=True)
    print(f"{a.scene}: {len(R)} touching states, squeeze median {out['squeeze_median']:.1f} p90 {out['squeeze_p90']:.1f}, "
          f"rank correlation with the engine's error {rho:.2f} (with MuJoCo's floor {rho_f:.2f})")
    for b in out["bins"]:
        print(f"  squeeze {b['lo']:>5g}-{b['hi']:<5g} n {b['n']:5d}  engine med {b['engine_med']:.1e} p90 "
              f"{b['engine_p90']:.1e}  floor med {b['floor_med']:.1e}  ratio {b['engine_med'] / max(b['floor_med'], 1e-12):.1f}")


if __name__ == "__main__":
    main()
