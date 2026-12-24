"""ParaHome objects for the G1 scenes: the scan mesh scaled 0.83 with the scene (as the G1-Inspire ParaHome set was
retargeted, ew/dexfit/refit_ph.py), cut into at most 16 convex pieces by CoACD, with mass properties of a uniform
body of a guessed mass (ParaHome records no masses). Writes the layout hoi.pick4 reads from an assets folder:
<out>/<object>/sim_parts/part_KK.obj and asset.json (mass, com, inertia_principal, inertia_quat, bounds).

Needs trimesh and coacd.

  python -m hoi.ph_assets --src $PARAHOME_OBJECTS --out $HOI_ROOT/assets_ph
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCALE = 0.83
MASS = dict(book=0.8, bowl=0.3, chair=4.0, cup=0.2, cuttingboard=1.0, kettle=1.0, knife=0.1, laptop=1.5, pan=1.0,
            pot=1.5, potlid=0.4, salt=0.2)   # kg, guesses


def quat_of(R):
    """Rotation matrix to a unit quaternion (w x y z), via Shepperd's method (exact at 180 deg)."""
    R = np.asarray(R, np.float64)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] >= R[1, 1] and R[0, 0] >= R[2, 2]:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] >= R[2, 2]:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(max(0.0, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def main():
    import coacd
    import trimesh
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--objects", default=",".join(MASS))
    p.add_argument("--hulls", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.05)
    a = p.parse_args()
    for name in a.objects.split(","):
        mesh = trimesh.load(str(Path(a.src) / name / f"{name}.obj"), force="mesh", process=True)
        mesh.apply_scale(SCALE)
        parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)), threshold=a.threshold,
                                max_convex_hull=a.hulls, resolution=2000, seed=0)
        hulls = [trimesh.Trimesh(np.asarray(v), np.asarray(f)).convex_hull for v, f in parts]
        d = Path(a.out) / name / "sim_parts"
        d.mkdir(parents=True, exist_ok=True)
        for k, h in enumerate(hulls):
            h.export(d / f"part_{k:02d}.obj")
        vol = float(sum(h.volume for h in hulls))
        rho = MASS[name] / vol
        com = sum(h.volume * h.center_mass for h in hulls) / vol
        I = np.zeros((3, 3))
        for h in hulls:   # trimesh: inertia about the part's own centre at density 1; shift to the common COM
            r = h.center_mass - com
            I += rho * (h.moment_inertia + h.volume * (r @ r * np.eye(3) - np.outer(r, r)))
        ev, V = np.linalg.eigh(I)
        if np.linalg.det(V) < 0:
            V[:, 0] *= -1
        info = dict(name=name, scale=SCALE, mass=MASS[name], mass_note="guess, ParaHome records no masses; uniform "
                    "density over the sim parts", sim_parts=len(hulls), sim_volume=vol, com=com.tolist(),
                    inertia_principal=ev.tolist(), inertia_quat=quat_of(V).tolist(),
                    bounds=[mesh.bounds[0].tolist(), mesh.bounds[1].tolist()],
                    sim_coacd=dict(threshold=a.threshold, max_convex_hull=a.hulls, resolution=2000, seed=0))
        (Path(a.out) / name / "asset.json").write_text(json.dumps(info, indent=1))
        print(name, len(hulls), f"{vol * 1e3:.3f} l", flush=True)


if __name__ == "__main__":
    main()
