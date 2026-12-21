"""Copy finished parity results from Clariden into parity/results/ (run on the Mac, from the repo root).

  python3 parity/collect.py [--cscs /path/to/cscs.sh]

Validate/gradcheck summaries become <sha12>-fp1-w16-<mode>.json, the bench files of one commit are merged into
bench-<sha12>.json (with the precision on every row), the Play2Perfect objects verdicts become <sha12>-p2p.json.
"""
import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

P = os.environ.get("PARITY_ROOT") or f"/iopsstor/scratch/cscs/{os.environ.get('USER', 'user')}/nablaengine-parity"
OUT = Path(__file__).parent / "results"
REMOTE = r'''
import json, glob, os
P = "%s"
r = {}
for f in glob.glob(P + "/out/*/*/summary.json"):
    r["s:" + f] = json.load(open(f))
for f in glob.glob(P + "/bench/*/fp*_*.json"):
    r["b:" + f] = json.load(open(f))
for f in glob.glob(P + "/out/*-fp1-p2p/*.json"):
    try:
        r["p:" + f] = json.load(open(f))["verdict"]
    except Exception:
        pass
print(json.dumps(r))
''' % P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cscs", default=os.environ.get("CSCS_SSH", "ssh clariden"),
                    help="SSH command or wrapper script to run on Clariden (default: $CSCS_SSH or 'ssh clariden')")
    a = ap.parse_args()
    cmd = shlex.split(a.cscs) + ["python3 -"]
    o = subprocess.run(cmd, input=REMOTE, capture_output=True, text=True, timeout=180, check=True).stdout
    r = json.loads(o[o.index("{"):])
    OUT.mkdir(exist_ok=True)
    bench, p2p = {}, {}
    for k, v in r.items():
        kind, path = k.split(":", 1)
        parts = Path(path).parts
        if kind == "s":
            run, mode = parts[-3], parts[-2]
            (OUT / f"{run}-{mode}.json").write_text(json.dumps(v, indent=1))
        elif kind == "b":
            sha, fp = parts[-2], Path(path).name.startswith("fp1")
            b = bench.setdefault(sha, dict(gpu=v.get("gpu"), scenes=[]))
            for row in v["scenes"]:
                b["scenes"].append(dict(row, fp64=fp))
        else:
            sha = parts[-2].split("-")[0]
            p2p.setdefault(sha, {})[Path(path).stem] = v
    for sha, b in bench.items():
        b["scenes"].sort(key=lambda x: (x["scene"], not x["fp64"]))
        (OUT / f"bench-{sha}.json").write_text(json.dumps(b, indent=1))
    for sha, v in p2p.items():
        (OUT / f"{sha}-p2p.json").write_text(json.dumps(v, indent=1))
    print(f"{len(r)} results: {sorted(p.name for p in OUT.glob('*.json'))}")


if __name__ == "__main__":
    main()
