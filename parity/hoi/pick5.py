"""Step 5 data: 3 s windows of the GRAB clips retargeted to the floating Shadow hand, packed per object next to the
object's convex pieces.

Reads a clip set of ew/dexhand (one npz per clip at 50 fps: forearm pose root_pos / root_quat, the 22 finger joints q,
the 18 servo targets ctrl, object pose, GRAB's contact labels; manifest.json with GRAB's table per clip) and its
objects (CoACD pieces, mass and inertia in asset.json). Positions are shifted so GRAB's table sits at x = y = 0, as
the set's own scene does. Per object it keeps the windows with the most hand contact and lifting, at most one per
clip while clips last: half start before the hand reaches the object (the grasp is inside the window), half start
with the object already in contact. numpy only.

  python -m hoi.pick5 --set /iopsstor/scratch/cscs/paulmist/dexhand-20261208/set/grab5 \
      --out /iopsstor/scratch/cscs/paulmist/nabla-hoi-20261209/data5 --objects phone,mug,...
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

KEYS = ("root_pos", "root_quat", "q", "ctrl", "obj_pos", "obj_quat")
LIFT = 0.03     # m above the start height counts as lifted


def starts(z, F, step=5):
    """Window starts of one clip, best first: (score, start, contact fraction, lifted fraction, contact at start)."""
    T = len(z["q"])
    if T < F + 1:
        return []
    touch = z["contact_right"].astype(bool)
    lifted = z["obj_pos"][:, 2] - z["obj_pos"][0, 2] > LIFT
    out = []
    for s in range(0, T - F, step):
        c, l = touch[s:s + F].mean(), lifted[s:s + F].mean()
        if c == 0:
            continue
        out.append((float(c + 0.5 * l), s, float(c), float(l), bool(touch[s])))
    return sorted(out, reverse=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--objects", required=True)
    p.add_argument("--per", type=int, default=64)
    p.add_argument("--frames", type=int, default=150)
    a = p.parse_args()
    src, out = Path(a.set), Path(a.out)
    man = {c["id"]: c for c in json.loads((src / "manifest.json").read_text())["clips"]}
    summary = {}
    for obj in a.objects.split(","):
        ids = sorted(c for c, m in man.items() if m["object"] == obj and not m.get("table_bad") and not m.get("settle_bad"))
        cands = {False: [], True: []}   # by "contact at the start"
        for cid in ids:
            z = np.load(src / "clips" / f"{cid}.npz")
            for g in cands:
                last, k = [], 0
                for sc, s, c, l, t0 in starts(z, a.frames):
                    if t0 != g or (last and min(abs(s - x) for x in last) < 50):
                        continue
                    last.append(s)
                    cands[g].append((sc, cid, s, c, l, k))
                    k += 1
                    if k == 3:
                        break
        for g in cands:
            cands[g].sort(key=lambda r: (r[5], -r[0]))
        pick = cands[False][:a.per // 2]
        n0 = len(pick)
        pick = pick + cands[True][:a.per - n0]
        pick = pick + cands[False][n0:n0 + a.per - len(pick)]
        if not pick:
            print(f"{obj}: no windows")
            continue
        while len(pick) < a.per:
            pick = pick + pick[:a.per - len(pick)]
        arr = {k: [] for k in KEYS}
        for sc, cid, s, c, l, k in pick:
            z = np.load(src / "clips" / f"{cid}.npz")
            off = np.array([*man[cid].get("table", {}).get("xy", (z["obj_pos"][0, 0], z["obj_pos"][0, 1])), 0.0], np.float32)
            for key in KEYS:
                x = z[key][s:s + a.frames + 1].astype(np.float32)
                arr[key].append(x - off if key in ("root_pos", "obj_pos") else x)
        d = out / obj
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "windows.npz", **{k: np.stack(v) for k, v in arr.items()},
                            clip=np.array([r[1] for r in pick]), start=np.array([r[2] for r in pick]),
                            contact=np.array([r[3] for r in pick], np.float32),
                            lifted=np.array([r[4] for r in pick], np.float32), approach=np.arange(len(pick)) < n0)
        for f in sorted((src / "objects" / obj / "parts").glob("part_*.obj")):
            shutil.copy(f, d / f.name)
        shutil.copy(src / "objects" / obj / "asset.json", d / "asset.json")
        summary[obj] = dict(clips=len(ids), windows=len(pick), approach=n0, distinct_clips=len({r[1] for r in pick}),
                            contact=float(np.mean([r[3] for r in pick])), lifted=float(np.mean([r[4] for r in pick])),
                            parts=len(list(d.glob("part_*.obj"))))
        print(obj, summary[obj], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
