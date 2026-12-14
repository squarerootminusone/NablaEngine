"""Step 4 data: 3 s windows of the G1 + Inspire OMOMO clips, packed per object next to the object's convex pieces.

Reads the clip set of ew/dexfit (one npz per clip: joint_pos, root and object poses at 50 fps, hand-object distances)
and the object assets of ew/hoir (CoACD pieces for simulation, mass and inertia). Per object it keeps the windows with
the most hand contact and the most lifting, at most one per clip while clips last. Half of the windows start with
the object standing on the floor (the pick-up is inside the window), the other half start with the object in the
hands. numpy only.

  python -m hoi.pick4 --set /scratch/misterka/dexfit/sets/g1_inspire_omomo_v3 --assets /scratch/misterka/hoir/assets \
      --out /scratch/misterka/nabla-hoi-20261209/data4
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

KEYS = ("joint_pos", "root_pos_w", "root_quat_w", "obj_pos_w", "obj_quat_w", "obj_min_height")


def best_starts(z, F, step=5, clear=-0.002):
    """Window starts of one clip, best first: (score, start, contact fraction, lifted fraction, object on the floor at
    the start). A start must have the hands no deeper than 2 mm in the object, so that the scene can begin from the
    clip's own pose."""
    T = len(z["joint_pos"])
    if T < F + 1:
        return []
    touch = z["finger_contact"].any((1, 2)) | z["contact_flags"][:, :2].any(1)
    lifted = ~z["obj_ground"][:, 0]
    sd = np.minimum(z["finger_sd"].min((1, 2)), z["palm_sd"].min(1))
    out = []
    for s in range(0, T - F, step):
        if sd[s] < clear:
            continue
        c, l = touch[s:s + F].mean(), lifted[s:s + F].mean()
        out.append((float(c + 0.5 * l), s, float(c), float(l), bool(z["obj_ground"][s, 0])))
    return sorted(out, reverse=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True)
    p.add_argument("--assets", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per", type=int, default=64)
    p.add_argument("--frames", type=int, default=150)
    a = p.parse_args()
    src, assets, out = Path(a.set), Path(a.assets), Path(a.out)
    meta = json.loads((src / "meta.json").read_text())
    summary = {}
    for obj in meta["objects"]:
        files = sorted((src / "npz").glob(f"*_{obj}_*.npz"))
        cands = {True: [], False: []}   # by "on the floor at the start": (score, clip, start, contact, lifted, rank in clip)
        for f in files:
            z = np.load(f)
            S = best_starts(z, a.frames)
            for g in (True, False):
                last, k = [], 0
                for sc, s, c, l, gr in S:
                    if gr != g or (g and l < 0.2) or (last and min(abs(s - x) for x in last) < 50):
                        continue
                    last.append(s)
                    cands[g].append((sc, f.name, s, c, l, k))
                    k += 1
                    if k == 3:
                        break
        # one window per clip first, then second and third windows; pick-ups first, at most half
        for g in cands:
            cands[g].sort(key=lambda r: (r[5], -r[0]))
        pick = cands[True][:a.per // 2]
        npick = len(pick)
        pick = pick + cands[False][:a.per - npick]
        pick = pick + cands[True][npick:npick + a.per - len(pick)]
        if len(pick) < a.per:
            print(f"{obj}: only {len(pick)} windows")
            if not pick:
                continue
        while len(pick) < a.per:                 # repeat (the scene scatters nothing, so repeats are identical worlds)
            pick = pick + pick[:a.per - len(pick)]
        arr = {k: [] for k in KEYS}
        for sc, name, s, c, l, k in pick:
            z = np.load(src / "npz" / name)
            for key in KEYS:
                arr[key].append(z[key][s:s + a.frames + 1].astype(np.float32))
        d = out / obj
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "windows.npz", **{k: np.stack(v) for k, v in arr.items()},
                            joint_names=np.array(meta["joint_names"]), clip=np.array([r[1] for r in pick]),
                            start=np.array([r[2] for r in pick]), contact=np.array([r[3] for r in pick], np.float32),
                            lifted=np.array([r[4] for r in pick], np.float32), pickup=np.arange(len(pick)) < npick,
                            fps=np.array([meta["fps"]]))
        for f in sorted((assets / obj / "sim_parts").glob("*.obj")):
            shutil.copy(f, d / f.name)
        shutil.copy(assets / obj / "asset.json", d / "asset.json")
        summary[obj] = dict(clips=len(files), windows=len(pick), pickups=npick, distinct_clips=len({r[1] for r in pick}),
                            contact=float(np.mean([r[3] for r in pick])), lifted=float(np.mean([r[4] for r in pick])),
                            parts=len(list(d.glob("part_*.obj"))))
        print(obj, summary[obj], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
