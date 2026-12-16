"""Why a held object slides under frozen controls (MuJoCo C, float64): at the moments hoi.softness counts as held, how
hard the moving bodies squeeze the object against its weight, and how close their contacts are to sliding.

  python -m hoi.holdprobe SCENE [SCENE ...] [--worlds 8] [--out DIR]

Per held moment: squeeze = sum of the normal forces of the object's contacts with moving bodies / (mass g); use = the
largest |tangential| / (mu normal) over those contacts (1 = at the friction cone's edge, sliding); the frozen-control
creep over 1 s (mm, deg) as in hoi.softness; the number of such contacts. A grip that friction can hold needs
squeeze > 1 / mu at least; real grasps squeeze several times the weight."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from hoi import scenes
from hoi.softness import _frozen, _holder, _rel


def held(m, d, o, static):
    f6 = np.zeros(6)
    fn, use, k, ft, fmu = 0.0, 0.0, 0, 0.0, 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if c.exclude or c.efc_address < 0:
            continue
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        if o not in (b1, b2):
            continue
        other = c.geom2 if b1 == o else c.geom1
        if static[other]:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        n, t = abs(f6[0]), float(np.linalg.norm(f6[1:3]))
        fn += n; k += 1; ft += t; fmu += c.friction[0] * n
        if n > 1e-9:
            use = max(use, t / (c.friction[0] * n))
    held.wuse = ft / fmu if fmu > 0 else 0.0   # force-weighted friction use (sum |ft| / sum mu fn)
    return fn, use, k


def probe(sc, worlds=8):
    m = mujoco.MjModel.from_xml_string(sc.xml)
    d = mujoco.MjData(m)
    obj = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in sc.obj_bodies} - {-1}
    static = np.array([m.body_weldid[m.geom_bodyid[g]] == 0 for g in range(m.ngeom)])
    g = float(np.linalg.norm(m.opt.gravity))
    T, B = sc.ctrl.shape[0], min(worlds, sc.ctrl.shape[1])
    rows = []
    for b in range(B):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = sc.qpos0[b], sc.qvel0[b]
        mujoco.mj_forward(m, d)
        n_hold = 0
        for t in range(T):
            d.ctrl[:] = sc.ctrl[t, b]
            if t % max(1, T // 12) == 0:
                for o in obj:
                    h = _holder(m, d, o, obj, static)
                    if h is not None and n_hold < 6:
                        n_hold += 1
                        fn, use, k = held(m, d, o, static)
                        mm_, dg_ = _frozen(m, d, sc.ctrl[t, b], lambda dd: _rel(dd, h, o), 1.0)
                        rows.append(dict(world=b, t=t, squeeze=fn / (float(m.body_subtreemass[o]) * g), use=use, wuse=held.wuse,
                                         contacts=k, creep_mm=1e3 * mm_, creep_deg=dg_))
            for _ in range(sc.substeps):
                mujoco.mj_step(m, d)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="+")
    p.add_argument("--worlds", type=int, default=8)
    p.add_argument("--out", default="")
    a = p.parse_args()
    for n in a.scenes:
        rows = probe(scenes.get(n), a.worlds)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / f"{n}.hold.json").write_text(json.dumps(rows))
        if not rows:
            print(f"{n:34s} no held moments", flush=True)
            continue
        q = lambda k: np.median([r[k] for r in rows])
        slip = [r for r in rows if r["creep_mm"] > 10]
        print(f"{n:34s} held {len(rows):3d} | squeeze/weight med {q('squeeze'):.3g} | friction use med {q('use'):.2f} (weighted {q('wuse'):.2f}) | "
              f"contacts med {q('contacts'):.0f} | creep med {q('creep_mm'):.3g} mm | creeping >10 mm: {len(slip)}, their "
              f"squeeze med {np.median([r['squeeze'] for r in slip]) if slip else float('nan'):.3g}", flush=True)


if __name__ == "__main__":
    main()
