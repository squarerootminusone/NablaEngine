"""Slim per-scene results for the report page, from the validate and gradcheck outputs of one stage.

  python -m hoi.collect --stage 2 --out ../out/stage2 --grad ../out/grad2 > stage2.json
"""
import argparse
import json
from pathlib import Path

from . import scenes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--grad")
    p.add_argument("--all", action="store_true", help="also list the scenes without a result (scene name only)")
    a = p.parse_args()
    rows = []
    for name in scenes.names(a.stage):
        f = Path(a.out) / f"{name}.json"
        if not f.exists():
            if a.all:
                rows.append(dict(scene=name))
            continue
        r = json.loads(f.read_text())
        o, fr = r["one_step"], r["free_run"]
        row = dict(scene=name, what=r.get("what", ""), passed=r["passed"], verdict=r.get("verdict"), gates=r["gates"],
                   engine_source=r.get("engine_source"),
                   one_step=dict(states=o["states"], states_object_touched=o["states_object_touched"],
                                 rel_qvel=o["rel_qvel"], rel_qvel_noise_floor=o["rel_qvel_noise_floor"],
                                 rel_qvel_ccd_floor=o.get("rel_qvel_ccd_floor"),
                                 rel_qvel_position_floor=o.get("rel_qvel_position_floor"),
                                 count_mismatch_ccd_floor=o.get("count_mismatch_ccd_floor"),
                                 rel_qvel_solver_floor=o.get("rel_qvel_solver_floor"),
                                 rel_qvel_vs_converged_solver=o.get("rel_qvel_vs_converged_solver"),
                                 rel_qvel_rounding_floor=o.get("rel_qvel_rounding_floor"),
                                 rel_qvel_same_counts=o.get("rel_qvel_same_counts"), count_flips=o.get("count_flips"),
                                 pairs_touching=sum(x["states_in_contact"] > 0 for x in o["pairs"].values()),
                                 pairs=len(o["pairs"]),
                                 count_mismatch=max((x["count_mismatch"] for x in o["pairs"].values()), default=0.0)),
                   free_run=dict(engine=dict(end_pos_mm=fr["engine"]["end_pos_mm"],
                                             worlds_end_within_1mm=fr["engine"]["worlds_end_within_1mm"]),
                                 float32_floor=dict(end_pos_mm=fr["float32_floor"]["end_pos_mm"],
                                                    worlds_end_within_1mm=fr["float32_floor"]["worlds_end_within_1mm"]),
                                 path_m=fr["path_m"]))
        g = Path(a.grad) / f"{name}.grad.json" if a.grad else None
        if g is not None and g.exists():
            G = json.loads(g.read_text())
            row["grad"] = dict(passed=G["passed"], blocks={
                k: dict(n=b["directions"], skip=b["skipped_contact_set_changes"] + b["skipped_fd_not_a_derivative"], median=(b["rel_err"] or {}).get("median"), p90=(b["rel_err"] or {}).get("p90"),
                        w10=b["within_10pct"]) for k, b in G["blocks"].items()})
        rows.append(row)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
