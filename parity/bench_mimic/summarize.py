"""Summarize one job's output directory (OUT/<engine>_<data>/ from clariden/mimic.sbatch) into results JSON and a
markdown table.

  python summarize.py OUT results/clariden_gh200.json "LAFAN1 9 min, BONES-SEED 15 min"

Per arm: the engine identity and the motion library's hash (run.jsonl), seconds per update and environment steps per
second after the first 20 updates (log.jsonl: wall clock of the training updates, evaluation excluded), the
evaluation protocol's results by update (eval_<protocol>.json: full_norm_return, failed clips) with the training time
to fixed returns, and the engine-only benchmark (bench_g1.jsonl).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

LEVELS = {"lafan1": (0.721, 0.866, 0.890), "bones": (0.80, 0.90, 0.95)}
# LAFAN1: the returns of ∇Mimic's README; BONES-SEED: 0.80 and 0.90 set before the run, 0.95 added after it (both
# engines pass the first two at their first evaluation)
PROTO = {"lafan1": "lafan1_nominal_origin", "bones": "bones_seed_subset4096"}


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip().startswith("{")] if Path(p).exists() else []


def arm(d, data):
    run = jl(d / "run.jsonl")
    head = run[0] if run else {}
    phys = (head.get("task") or {}).get("physics") or {}
    log = [r for r in jl(d / "log.jsonl") if "update" in r and "update_s" in r]
    late = [r for r in log if r["update"] >= 20]
    task = head.get("task") or {}
    lib = task.get("data_sha256") or task.get("library")   # LAFAN1: {clip: sha256}; one digest, no clip names
    out = dict(engine=dict((k, phys.get(k)) for k in ("version", "commit", "dirty", "engine", "arch")),
               library_digest=hashlib.sha256(json.dumps(lib, sort_keys=True).encode()).hexdigest()[:16] if lib else None,
               library_clips=task.get("clips"), gpu=head.get("gpu"), updates=log[-1]["update"] if log else 0,
               train_s=log[-1]["wall_s"] if log else None)
    if late:
        us = np.array([r["update_s"] for r in late])
        steps = np.diff([r["env_steps"] for r in log])
        per_update = float(np.median(steps / np.maximum(np.diff([r["update"] for r in log]), 1))) if len(steps) else None
        out.update(s_per_update=float(np.median(us)), env_steps_per_update=per_update,
                   env_steps_per_s=per_update / float(np.median(us)) if per_update else None,
                   peak_gb=max((r.get("gpu_mem_gb") or {}).get("peak_bytes_in_use", 0) for r in log))
    ev = d / f"eval_{PROTO[data]}.json"
    if ev.exists():
        res = json.loads(ev.read_text())["results"]
        rows = sorted(res.values(), key=lambda r: r["update"])
        out["eval"] = [dict(update=r["update"], train_s=r.get("wall_s"), ret=r.get("full_norm_return"),
                            failed=r.get("failed_clips"), alive=r.get("alive_frac"),
                            joint_err=float(np.mean(r["joint_abs_err"])) if r.get("joint_abs_err") else None)
                       for r in rows]
        out["to_level"] = {str(lv): next(([r["update"], r.get("wall_s")] for r in rows
                                          if (r.get("full_norm_return") or 0) >= lv), None) for lv in LEVELS[data]}
        out["final"] = out["eval"][-1] if out["eval"] else None
        if out["final"]:   # the log is written every 10 updates; the last evaluation is at the last update
            out["updates"], out["train_s"] = max(out["updates"], out["final"]["update"]), out["final"]["train_s"]
    # wall clock per update by 500-update block (wall_s differences: includes host time between updates)
    blk = {}
    for a, b in zip(log, log[1:]):
        blk.setdefault(b["update"] // 500 * 500, []).append((b["wall_s"] - a["wall_s"]) / (b["update"] - a["update"]))
    out["wall_per_update_by_500"] = {str(k): round(float(np.mean(v)), 4) for k, v in sorted(blk.items())}
    et = d / "engine.txt"
    if et.exists():
        out["engine"]["sha"] = next((ln.split()[1][:12] for ln in et.read_text().splitlines() if ln.startswith("sha ")), None)
    return out


def main():
    root, dst = Path(sys.argv[1]), Path(sys.argv[2])
    R = {"cluster": "Clariden (CSCS), GH200, one GPU per arm", "job": root.name, "arms": {},
         "budget": sys.argv[3] if len(sys.argv) > 3 else "", "clips": {}, "bench": jl(root / "bench_g1.jsonl")}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        data = d.name.split("_", 1)[1]
        R["arms"][d.name] = arm(d, data)
        ev = d / f"eval_{PROTO[data]}.json"
        if ev.exists():
            c = json.loads(ev.read_text()).get("clips")
            R["clips"][data] = c if isinstance(c, int) else len(c)
        log = (root / f"{d.name}.log").read_text() if (root / f"{d.name}.log").exists() else ""
        R["arms"][d.name]["train_rc"] = next((ln.split()[0].split("=")[1] for ln in log.splitlines()
                                              if ln.startswith("TRAIN_RC=")), None)
        err = [ln for ln in log.splitlines() if "Error" in ln or "error:" in ln][:3]
        if err:
            R["arms"][d.name]["errors"] = err
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(R, indent=1))
    print(f"| arm | engine | s / update | env steps/s | updates | train min | final return | failed | to levels |")
    print("|---|---|---|---|---|---|---|---|---|")
    for k, a in R["arms"].items():
        f = a.get("final") or {}
        lv = ", ".join(f"{l}: {v[0]} ({v[1] / 60:.1f} min)" if v else f"{l}: not reached"
                       for l, v in (a.get("to_level") or {}).items())
        print(f"| {k} | {a['engine'].get('version')} {a['engine'].get('sha')} | {a.get('s_per_update') or 0:.3f} | "
              f"{(a.get('env_steps_per_s') or 0) / 1e6:.2f} M | {a['updates']} | {(a.get('train_s') or 0) / 60:.1f} | "
              f"{f.get('ret', 0):.3f} | {f.get('failed')} | {lv} |")
    for b in R["bench"]:
        print(f"bench {b['label']} {b['mode']} {b['worlds']}: {b['steps_per_s'] / 1e6:.2f} M steps/s, finite {b['finite']}")


if __name__ == "__main__":
    main()
