"""The engine's contact depth against MuJoCo C's, by pair group (hand-hand, hand-object, object-world), and what that
depth error does to each contact's softness. MuJoCo's impedance imp(depth) rises from dmin to dmax over solimp's width;
the constraint's regulariser is R = invweight (1 - imp) / imp, so a depth error e changes R by
    dR / R = -imp'(depth) e / (imp (1 - imp)).
For hand-hand pairs with a width of 0.1 mm that factor is about ten times larger than for hand-object pairs (0.6 mm).

    python -m hoi.depthcheck --scene s5_grab_phone [--out DIR]
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .contacts_check import mj_contacts


def imp_and_slope(solimp, depth):
    """MuJoCo's impedance and its derivative in depth (m) for one solimp (5,), depth >= 0 the penetration."""
    dmin, dmax, width, mid, power = solimp
    x = np.clip(depth / width, 0.0, 1.0)
    if power == 1:
        y, dy = x, np.ones_like(x)
    else:
        a = 1.0 / mid ** (power - 1)
        b = 1.0 / (1.0 - mid) ** (power - 1)
        lo = x <= mid
        y = np.where(lo, a * x ** power, 1.0 - b * (1.0 - x) ** power)
        dy = np.where(lo, a * power * x ** (power - 1), b * power * (1.0 - x) ** (power - 1))
    inside = (depth > 0) & (depth < width)
    return dmin + y * (dmax - dmin), np.where(inside, dy * (dmax - dmin) / width, 0.0)


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=int(len(x)), median=float(np.median(x)), p90=float(np.percentile(x, 90)),
                p99=float(np.percentile(x, 99)), max=float(x.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--states", type=int, default=4096)
    ap.add_argument("--out")
    a = ap.parse_args()
    from .engine import Engine
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    m.opt.ls_iterations = 50
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    rng = np.random.default_rng(0)
    pick = rng.choice(T * B, min(a.states, T * B), replace=False)
    q = ref["qpos"][:T].reshape(T * B, -1)[pick].astype(np.float32)
    v = ref["qvel"][:T].reshape(T * B, -1)[pick].astype(np.float32)
    w = ref["warm"][:T].reshape(T * B, -1)[pick].astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)[pick]
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"))
    _, _, c = eng.contacts(q, v, w, u)
    E = dict(pair=np.where(c["valid"], c["pair"], -1), dist=c["dist"].astype(np.float64), pos=c["pos"].astype(np.float64))
    C = mj_contacts(m, q, v, w, u, c["pair"].shape[1])
    objb = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in sc.obj_bodies}

    def group(p):
        b1, b2 = int(m.geom_bodyid[m.pair_geom1[p]]), int(m.geom_bodyid[m.pair_geom2[p]])
        if 0 in (b1, b2):
            return "world"
        return "hand-object" if (b1 in objb or b2 in objb) else "hand-hand"

    rows = {}
    for i in range(len(pick)):
        for k in np.nonzero(C["pair"][i] >= 0)[0]:
            p = int(C["pair"][i, k])
            js = [j for j in np.nonzero(E["pair"][i] == p)[0]]
            if not js:
                continue
            j = min(js, key=lambda j: np.linalg.norm(C["pos"][i, k] - E["pos"][i, j]))
            dm, de = C["dist"][i, k], E["dist"][i, j]
            imp, slope = imp_and_slope(m.pair_solimp[p], max(-dm - m.pair_margin[p], 0.0))
            err = de - dm
            dR = slope * abs(err) / max(imp * (1 - imp), 1e-12)
            # where the depth is: in the impedance's transition (0 < depth < width) or past it
            g = group(p)
            r = rows.setdefault(g, dict(err=[], serr=[], dR=[], ulp=[], transition=0, n=0, width=set()))
            r["err"].append(abs(err)); r["serr"].append(err); r["dR"].append(dR); r["n"] += 1
            r["ulp"].append(float(np.spacing(np.float32(np.abs(C["pos"][i, k]).max()))))   # float32 unit at the contact
            r["transition"] += int(0 < -dm < m.pair_solimp[p, 2]); r["width"].add(float(m.pair_solimp[p, 2]))
    res = dict(scene=a.scene, states=int(len(pick)), groups={})
    for g, r in rows.items():
        res["groups"][g] = dict(contacts=r["n"], in_transition=r["transition"] / max(r["n"], 1),
                                solimp_width_m=sorted(r["width"]), depth_error_m=stats(r["err"]),
                                relative_change_of_R=stats(r["dR"]),
                                signed_depth_error_m=dict(mean=float(np.mean(r["serr"])), median=float(np.median(r["serr"])),
                                                          positive=float(np.mean(np.array(r["serr"]) > 0)),
                                                          negative=float(np.mean(np.array(r["serr"]) < 0))), float32_unit_at_contact_m=stats(r["ulp"]))
        x = res["groups"][g]
        print(f"{a.scene} {g:12s} contacts {x['contacts']:6d}  in the transition {100 * x['in_transition']:5.1f}%  "
              f"width {x['solimp_width_m']}  |depth error| med {x['depth_error_m']['median']:.1e} p99 "
              f"{x['depth_error_m']['p99']:.1e} m  |dR/R| med {x['relative_change_of_R']['median']:.1e} p99 "
              f"{x['relative_change_of_R']['p99']:.1e}  signed: mean {x['signed_depth_error_m']['mean']:.1e} median "
              f"{x['signed_depth_error_m']['median']:.1e}, engine deeper {100 * x['signed_depth_error_m']['negative']:.0f}% shallower "
              f"{100 * x['signed_depth_error_m']['positive']:.0f}%  (float32 unit there {x['float32_unit_at_contact_m']['median']:.1e} m)", flush=True)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / f"{a.scene}.depth.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
