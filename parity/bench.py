"""Speed of one engine build on a few scenes of the chain, as JSON (wraps hoi.bench).

  python bench.py OUT.json --scenes s1_push_cube,s5_grab_phone [--worlds 256,1024,4096]

Each scene runs in its own process. Per scene: ms per control step at each batch size, ns per world-substep, and MuJoCo C on one CPU core for scale.
Build time is not included (kernels compiled before timing).
"""
import argparse
import json
import os
import re
import subprocess
import sys


def _anon(v):
    """A recorded environment value with the user's own paths written as $SCRATCH / $HOME (no user names in results)."""
    for k in ("SCRATCH", "HOME"):
        p = os.environ.get(k)
        if p and len(p) > 1:
            v = v.replace(p, "$" + k)
    return v

DEFAULT = "s1_push_cube,s2_rod_cube,s3_shadow_poke_cube,s4_g1_smallbox,s5_grab_phone,s17_g1_largebox_rubble,s21_g1_largebox_artic"


def one(scene, worlds, reps):
    """Delegate single-scene measurement to hoi.bench.run (in the engine's own precision, with max_rows)."""
    from hoi.bench import run
    run(scene, worlds, reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--scenes", default=DEFAULT)
    ap.add_argument("--worlds", default="256,1024,4096")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    if a.one:
        return one(a.one, a.worlds, a.reps)
    rows = []
    for sc in a.scenes.split(","):
        r = subprocess.run([sys.executable, __file__, "--one", sc, "--worlds", a.worlds, "--reps", str(a.reps)],
                           capture_output=True, text=True)
        row = dict(scene=sc, worlds={}, ok=r.returncode == 0)
        for line in r.stdout.splitlines():
            m = re.search(r"worlds\s+(\d+):\s+([\d.]+) ms per step,\s+([\d.]+) ns", line)
            if m:
                row["worlds"][m.group(1)] = dict(ms_per_step=float(m.group(2)), ns_per_world_substep=float(m.group(3)))
            m = re.search(r"MuJoCo C, one core: ([\d.]+) ms per step", line)
            if m:
                row["mujoco_c_ms_per_step"] = float(m.group(1))
            m = re.search(r"substeps (\d+), nv (\d+), pairs (\d+)", line)
            if m:
                row.update(substeps=int(m.group(1)), nv=int(m.group(2)), pairs=int(m.group(3)))
        if not row["ok"]:
            row["error"] = r.stderr[-1500:]
        rows.append(row)
        print(json.dumps(row)[:300], flush=True)
    res = dict(flags={k: _anon(v) for k, v in os.environ.items() if k.startswith("DK_")},
               gpu=subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                                  capture_output=True, text=True).stdout.strip(), scenes=rows)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
