"""Add the position floor to results computed before it existed, and judge them again. MuJoCo only, no engine.

  python -m hoi.refloor --dir ../out/stage3 [--jobs 8]
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import ccd_count_mismatch, judge, rel, stats


def redo(path):
    path = Path(path)
    r = json.loads(path.read_text())
    one = r["one_step"]
    if ("count_mismatch_ccd_floor" in one and one.get("rel_qvel_position_floor")) or not np.isfinite(one["rel_qvel"]["median"]):
        return None
    sc = scenes.get(r["scene"])
    m = mujoco.MjModel.from_xml_string(sc.xml)
    m.opt.iterations = r["model"]["iterations"]
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    r1 = mjc.one_step(m, q, v, w, u, sc.substeps)
    r1d = mjc.one_step(m, q, v, w, u, sc.substeps, displace=mjc.POS_ULPS)
    one["rel_qvel_position_floor"] = stats(rel(r1d["qvel"], r1["qvel"]))
    one["position_floor_ulps"] = mjc.POS_ULPS
    mc = m.__copy__()
    mc.opt.ccd_tolerance, mc.opt.ccd_iterations = 1e-12, 1000
    one["count_mismatch_ccd_floor"] = ccd_count_mismatch(mjc.one_step(mc, q, v, w, u, sc.substeps), r1)
    mism = max((x["count_mismatch"] for x in one["pairs"].values()), default=0.0)
    old = r["verdict"]
    r["gates"], r["verdict"] = judge(one, r["free_run"], r["gates"]["finite"], r["gates"]["no_overflow"], mism)
    r["passed"] = bool(all(r["gates"].values()))
    path.write_text(json.dumps(r, indent=1))
    pf = one["rel_qvel_position_floor"]
    return (f"{r['scene']:30s} {old} -> {r['verdict']} | engine {one['rel_qvel']['median']:.1e} / {one['rel_qvel']['p99']:.1e} | "
            f"noise floor {one['rel_qvel_noise_floor']['median']:.1e} / {one['rel_qvel_noise_floor']['p99']:.1e} | "
            f"pos floor {pf['median']:.1e} / {pf['p99']:.1e} | counts differ {mism:.3f}, MuJoCo's own {one['count_mismatch_ccd_floor']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    files = sorted(f for f in Path(a.dir).glob("*.json") if f.name != "summary.json")
    with Pool(a.jobs) as pool:
        for line in pool.imap_unordered(redo, files):
            if line:
                print(line, flush=True)


if __name__ == "__main__":
    main()
