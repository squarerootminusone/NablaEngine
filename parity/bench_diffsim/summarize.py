"""Summary of the runs (results/*.jsonl, one line per process) as results/clariden_gh200.json.

  python summarize.py results/full_4248630.jsonl results/extra_4249010.jsonl results/upstream_4253108.jsonl \
      results/mjwpr_4253328.jsonl results/kv_4253635.jsonl results/mjwpo_4254686.jsonl --cold results/smoke_*.jsonl

Per simulator, world count and mode: steps/s, the time to the first result (setup: kernel build or model upload, plus
the first call with its compilation), GPU memory, and the plausibility check. --cold: earlier runs whose first
process of each simulator met empty caches (kernel and compilation caches), for the cold start times.
"""
import argparse
import json
from pathlib import Path

SETUP = ("build_s", "put_s", "pool_s")


def first_result_s(r):
    return sum(float(r.get(k) or 0.0) for k in SETUP) + float(r.get("first_call_s") or 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("full", nargs="+", help="the runs to report (later files add simulators)")
    ap.add_argument("--cold", nargs="*", default=[])
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "clariden_gh200.json"))
    a = ap.parse_args()
    rows = [json.loads(l) for f in a.full for l in open(f)]
    out = {"cluster": "Clariden (CSCS)", "gpu": "NVIDIA GH200 (96 GB), one per simulator",
           "scene": "p2p_sharpa_iiwa.xml: Play2Perfect's Sharpa hand on a KUKA iiwa 14, one tool, 6.67 ms step, "
                    "10 solver iterations, pyramidal cone, 37 qpos / 36 dofs / 30 servos",
           "step": "one physics step of one world", "horizon": 16, "precision": "float32", "runs": []}
    for r in rows:
        k = {x: r.get(x) for x in ("sim", "mode", "worlds", "steps_per_s", "s_per_call", "reps", "gpu_mem_mb",
                                   "finite", "tool_z_end_median", "tool_moved_1cm", "grad_abs_mean", "error",
                                   "integrator", "substeps", "matmul_precision", "iterations", "variant", "tol", "procs", "device",
                                   "precision", "contact", "dofs", "joint_moved_02rad", "sphere_points", "source", "pr", "cone", "backward_graph", "clamp_kv",
                                   "scene", "switches")
             if r.get(x) is not None}
        if "steps_per_s" in r:
            k["first_result_s"] = round(first_result_s(r), 2)
        if k.get("scene") == "p2p_sharpa_iiwa":
            del k["scene"]                          # the scene of every run; only a variant is named
        k["versions"] = {x: r[x] for x in ("jax", "mujoco", "mujoco_warp", "warp", "newton", "genesis", "torch",
                                            "jaxsim", "engine_commit") if r.get(x)}
        out["runs"].append(k)
    cold = {}
    for f in a.cold:
        for l in open(f):
            r = json.loads(l)
            key = (r["sim"], r["mode"], r.get("variant"))
            if "steps_per_s" in r and key not in cold:
                cold[key] = dict(worlds=r["worlds"], first_result_s=round(first_result_s(r), 1), source=Path(f).name)
    out["cold_start"] = [dict(sim=s, mode=m, **({"variant": vr} if vr else {}), **v) for (s, m, vr), v in cold.items()]
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for k in out["runs"]:
        print(f'{k["sim"]:18s} {k["mode"]:4s} {k["worlds"]:5d} {k.get("variant", k.get("integrator", k.get("matmul_precision", ""))):26s} '
              f'{k.get("steps_per_s", 0) / 1e3:9.1f} k/s  first {k.get("first_result_s", "-")}  mem {k.get("gpu_mem_mb")}  '
              f'moved {k.get("tool_moved_1cm")}  {k.get("error", "")[:60]}')
    for c in out["cold_start"]:
        print("cold", c)


if __name__ == "__main__":
    main()
