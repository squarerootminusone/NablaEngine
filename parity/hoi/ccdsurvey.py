"""Survey: at every control-step state of MuJoCo's own rollout, compare the contacts of MuJoCo 3.17's default collision
(native ccd with multiccd) with libccd (native ccd off) on the same state. A pair counts as disagreeing when a default
contact's normal is more than 10 degrees from every libccd contact of that pair, or the deepest depths differ by > 2 mm."""
import sys, json, mujoco, numpy as np
from multiprocessing import Pool
from .  import scenes, mjc

def one(name):
    try:
        sc = scenes.get(name); m = mujoco.MjModel.from_xml_string(sc.xml)
        T, B, _ = sc.ctrl.shape
        ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
        ml = m.__copy__(); ml.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        d, dl = mujoco.MjData(m), mujoco.MjData(ml)
        gt = lambda g: int(m.geom_type[g])
        n = bad = 0; worst = (0.0, 0.0, None); kinds = {}
        for s in range(T * B):
            t, w = divmod(s, B)
            for dd, mm in ((d, m), (dl, ml)):
                dd.qpos[:] = ref["qpos"][t, w]; dd.qvel[:] = ref["qvel"][t, w]; mujoco.mj_kinematics(mm, dd); mujoco.mj_collision(mm, dd)
            P = {}
            for c in d.contact[:d.ncon]:
                P.setdefault((c.geom1, c.geom2), [[], []])[0].append((c.frame[:3].copy(), c.dist))
            for c in dl.contact[:dl.ncon]:
                P.setdefault((c.geom1, c.geom2), [[], []])[1].append((c.frame[:3].copy(), c.dist))
            for (g1, g2), (A, L) in P.items():
                if 0 in (g1, g2) and gt(0) == 0: continue      # plane pairs do not use ccd
                n += 1
                if not A or not L:
                    dep = max([-x[1] for x in A + L])
                    if dep > 2e-3: bad += 1; worst = max(worst, (90.0, dep * 1000, f"t{t} w{w} {m.geom(g1).name}-{m.geom(g2).name} only one finds it"))
                    continue
                ang = max(min(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)) for b, _ in L) for a, _ in A)
                dd_ = abs(max(-x[1] for x in A) - max(-x[1] for x in L)) * 1000
                if ang > 10 or dd_ > 2:
                    bad += 1; key = f"{mujoco.mjtGeom(gt(g1)).name[6:]}-{mujoco.mjtGeom(gt(g2)).name[6:]}"; kinds[key] = kinds.get(key, 0) + 1
                    if (ang, dd_) > worst[:2]: worst = (ang, dd_, f"t{t} w{w} {m.geom(g1).name}-{m.geom(g2).name}")
        return dict(scene=name, pair_states=n, disagree=bad, frac=bad / max(n, 1), worst_deg=worst[0], worst_depth_mm=worst[1], where=worst[2], kinds=kinds)
    except Exception as e:
        return dict(scene=name, error=repr(e)[:200])

if __name__ == "__main__":
    names = [n for st in (1, 2, 3) for n in scenes.names(st)] + [n for n in scenes.names(4)] + [n for n in scenes.names(5)]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 64) as p:
        res = p.map(one, names, chunksize=1)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    for r in sorted(res, key=lambda r: -r.get("frac", 0)):
        if r.get("disagree") or r.get("error"): print(r)
    print("scenes", len(res), "with disagreements", sum(1 for r in res if r.get("disagree")))
