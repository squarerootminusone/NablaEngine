"""Compare NablaEngine with float64 MuJoCo C on one scene (one engine library per process), or on a whole stage.

Two comparisons per scene:
  one step   from every state of MuJoCo's own trajectory (rounded to float32), one control step in each simulator.
             Separates model differences from chaotic drift: velocity error, object pose error, contact counts and
             normal forces per contact pair.
  free run   both simulators run the whole open-loop clip from the same start. Reported next to the "float32 floor":
             MuJoCo against MuJoCo with its state rounded to float32 after every control step, which is how far a
             correct float32 simulator can be expected to drift on that scene.

  python -m hoi.validate --scene s1_push_cube --out out/stage1
  python -m hoi.validate --stage 1 --out out/stage1          # every scene of the stage, one subprocess each
"""
import argparse
import json
import subprocess
import sys
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, refcache, scenes
from .pool import atomic_write


def stats(x):
    x = np.asarray(x, np.float64).ravel()
    if not len(x):
        return None
    return dict(median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), p99=float(np.quantile(x, 0.99)),
                max=float(x.max()), n=int(len(x)))


def obj_adr(m, name):
    j = int(m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)])
    return int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])


def body_pose(m, name, Q):
    """World position (..., 3) and orientation quaternion (..., 4) of a body over states Q (..., nq): read from qpos
    for a free body; for a body on hinge or slide joints (step 18's jointed objects) by forward kinematics, the position
    being its centre of mass (its frame origin sits on the joint axis, where a hinged body does not move)."""
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    j = int(m.body_jntadr[bid])
    if m.body_jntnum[bid] == 1 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
        a = int(m.jnt_qposadr[j])
        return Q[..., a:a + 3], Q[..., a + 3:a + 7]
    d = mujoco.MjData(m)
    flat = Q.reshape(-1, m.nq)
    pos, quat = np.zeros((len(flat), 3)), np.zeros((len(flat), 4))
    for i, q in enumerate(flat):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        pos[i], quat[i] = d.xipos[bid], d.xquat[bid]
    return pos.reshape(Q.shape[:-1] + (3,)), quat.reshape(Q.shape[:-1] + (4,))


def pose_err(m, bodies, Qa, Qb):
    """Largest position error (m) and rotation error (rad) over the object bodies; arrays (..., nq). For a body on a
    hinge or slide joint the position is its centre of mass (body_pose)."""
    pos, ang = 0.0, 0.0
    for b in bodies:
        pa, qa = body_pose(m, b, Qa)
        pb, qb = body_pose(m, b, Qb)
        pos = np.maximum(pos, np.linalg.norm(pa - pb, axis=-1))
        qa = qa / np.linalg.norm(qa, axis=-1, keepdims=True)
        qb = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
        ang = np.maximum(ang, 2 * np.arccos(np.clip(np.abs((qa * qb).sum(-1)), 0, 1)))
    return pos, ang


def rel(x, ref):
    return (np.abs(x - ref) / np.maximum(np.abs(ref), 1.0)).max(-1)


def pair_names(m):
    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) or f"pair{p}" for p in range(m.npair)]


def ccd_count_mismatch(r1c, r1):
    """Largest share of states, over pairs, in which MuJoCo's own contact count changes when its convex collision
    routine is run to convergence."""
    return float((r1c["ncon"] != r1["ncon"]).mean(0).max()) if r1["ncon"].shape[1] else 0.0


def judge(one, free, finite, no_overflow, mism):
    """The gates and the verdict. The one-step floor is what single precision does to MuJoCo itself: the larger of the
    state-noise floor and the position floor."""
    med, p99 = one["rel_qvel"]["median"], one["rel_qvel"]["p99"]
    fl, pf = one["rel_qvel_noise_floor"], one.get("rel_qvel_position_floor") or dict(median=0.0, p99=0.0)
    fmed, fp99 = max(fl["median"], pf["median"]), max(fl["p99"], pf["p99"])
    gates = dict(finite=finite, no_overflow=no_overflow,
                 one_step_median=bool(med < max(1e-5, 3 * fmed)),
                 one_step_p99=bool(p99 < max(1e-3, 3 * fp99)),
                 contact_counts_match_98pct=bool(mism < 0.02),
                 free_run_within_floor=bool(free["engine"]["end_pos_mm"]["median"]
                                            <= max(1.0, 3 * free["float32_floor"]["end_pos_mm"]["median"])
                                            and free["engine"]["end_pos_mm"]["p90"]
                                            <= max(10.0, 3 * free["float32_floor"]["end_pos_mm"]["p90"])))
    # a scene that fails only the one-step gates, by less than three times what MuJoCo's own collision tolerance
    # moves the step, is reported as "within collision tolerance"
    cf = one["rel_qvel_ccd_floor"]
    loose = dict(gates, one_step_median=bool(med < max(1e-5, 3 * fmed, 3 * cf["median"])),
                 one_step_p99=bool(p99 < max(1e-3, 3 * fp99, 3 * cf["p99"])),
                 contact_counts_match_98pct=bool(mism < max(0.02, 2 * one.get("count_mismatch_ccd_floor", 0.0))))
    # and the same with what MuJoCo's solver tolerance moves the step: "within solver tolerance"
    sf = one.get("rel_qvel_solver_floor") or dict(median=0.0, p99=0.0)
    fs = (one.get("count_flips") or {}).get("solver_floor", 0.0)
    looser = dict(loose, one_step_median=bool(med < max(1e-5, 3 * fmed, 3 * cf["median"], 3 * sf["median"])),
                  one_step_p99=bool(p99 < max(1e-3, 3 * fp99, 3 * cf["p99"], 3 * sf["p99"])),
                  contact_counts_match_98pct=bool(loose["contact_counts_match_98pct"] or mism < 2 * fs))
    verdict = ("matches" if all(gates.values()) else "within collision tolerance" if all(loose.values())
               else "within solver tolerance" if all(looser.values()) else "differs")
    return gates, verdict


def _call(job):
    """(a worker process) one of reference()'s MuJoCo passes: (function name in mjc, args, kwargs)."""
    fn, args, kw = job
    return getattr(mjc, fn)(*args, **kw)


def _run(jobs):
    """reference()'s passes, each with its own inputs (a pass draws its noise from its own generator, so the order of
    the passes does not change their results): one after another, or $HOI_REF_PROCS processes at once."""
    n = int(os.environ.get("HOI_REF_PROCS") or 1)
    if n <= 1:
        return [_call(j) for j in jobs]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=min(n, len(jobs)), mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_call, jobs))


def reference(m, sc):
    """MuJoCo C's side of the scene, which does not depend on the engine: its rollout and float32 floor, and six
    one-step passes from its states (hoi.refcache keeps them under $HOI_REF_CACHE; $HOI_REF_PROCS runs the passes in
    that many processes)."""
    T, B, _ = sc.ctrl.shape
    ref, floor = _run([("rollout", (m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps), {}),
                       ("rollout", (m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps), dict(round_f32=True, noise=mjc.NOISE))])

    # one step from MuJoCo's states, rounded to float32 for both simulators
    q32 = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v32 = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w32 = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    # conditioning of the step: MuJoCo again from the same states with noise of 1e-7 added (mjc.NOISE)
    rng = np.random.default_rng(0)
    qp, vp = mjc.jitter(rng, q32.astype(np.float64)), mjc.jitter(rng, v32.astype(np.float64))
    # the same with noise of 1e-13: a change in the last digits of double precision. At a flat contact many faces of
    # the collision routine's polytope are equally deep, and which one it ends on (hence how many points the contact
    # gets) is decided by those digits. This pass shows how often MuJoCo's own step turns on them.
    qt, vt = mjc.jitter(rng, q32.astype(np.float64), 1e-13), mjc.jitter(rng, v32.astype(np.float64), 1e-13)
    # MuJoCo's convex collision routine stops at a tolerance (ccd_tolerance 1e-6, 35 iterations). The same states with
    # that routine converged show how much of a step is decided by where it stops.
    mc = m.__copy__()
    mc.opt.ccd_tolerance, mc.opt.ccd_iterations = 1e-12, 1000
    # MuJoCo's solver stops at a tolerance too (opt.tolerance 1e-8 on the scaled gradient or improvement, at most
    # opt.iterations). At a stiff, badly conditioned step that stop is far from the solution; the same states with the
    # solver run to convergence show how much.
    ms = m.__copy__()
    ms.opt.iterations, ms.opt.ls_iterations, ms.opt.tolerance, ms.opt.ls_tolerance = 200, 100, 1e-14, 1e-6
    S = sc.substeps
    r1, r1p, r1t, r1d, r1c, r1s = _run([
        ("one_step", (m, q32, v32, w32, u, S), {}),
        ("one_step", (m, qp, vp, w32, u, S), {}),
        ("one_step", (m, qt, vt, w32, u, S), {}),
        # every collision shape displaced by half a float32 unit of its distance from the origin (mjc.one_step)
        ("one_step", (m, q32, v32, w32, u, S), dict(displace=mjc.POS_ULPS)),
        ("one_step", (mc, q32, v32, w32, u, S), {}),
        ("one_step", (ms, q32, v32, w32, u, S), {})])
    return dict(ref=ref, floor=floor, r1=r1, r1p=r1p, r1t=r1t, r1d=r1d, r1c=r1c, r1s=r1s)


def run_scene(name, out, max_contacts=None, max_rows=None, iterations=None, tolerance=None, ls_iterations=None,
              ccd_iterations=None, ccd_tolerance=None):
    from .engine import Engine, box_box_pairs, box_route, engine_source
    sc = scenes.get(name)   # (HOI_WORLDS: the first n worlds only, see scenes.get)
    if max_contacts is None:
        max_contacts = sc.meta.get("max_contacts")   # a scene with more contacts than the engine's default buffer (64)
    if max_rows is None:
        max_rows = sc.meta.get("max_rows")   # (a scene with more than 1023 constraint rows: feat/rows-4095)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    if iterations:
        m.opt.iterations = iterations
    if tolerance is not None:
        m.opt.tolerance = tolerance
    if ls_iterations:   # MuJoCo's default of 20 can end its Newton solve away from the minimum (hoi.zoom)
        m.opt.ls_iterations = ls_iterations
    if ccd_iterations:   # both simulators' convex collision routine (MuJoCo's default stops at 1e-6, 35 iterations)
        m.opt.ccd_iterations = ccd_iterations
    if ccd_tolerance is not None:
        m.opt.ccd_tolerance = ccd_tolerance
    # diagnostics, in both simulators: hand-hand pairs' parameters. HOI_SELF_SOLIMP_WIDTH=w (m), or HOI_SELF_PAIR as
    # "key=value,..." with keys width, dmin, dmax, timeconst, dampratio, condim
    self_kw = dict(x.split("=") for x in os.environ.get("HOI_SELF_PAIR", "").split(",") if x)
    if os.environ.get("HOI_SELF_SOLIMP_WIDTH"):
        self_kw["width"] = os.environ["HOI_SELF_SOLIMP_WIDTH"]
    if self_kw:
        objb = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in sc.obj_bodies}
        col = dict(dmin=("pair_solimp", 0), dmax=("pair_solimp", 1), width=("pair_solimp", 2),
                   timeconst=("pair_solref", 0), dampratio=("pair_solref", 1))
        for p in range(m.npair):
            b1, b2 = int(m.geom_bodyid[m.pair_geom1[p]]), int(m.geom_bodyid[m.pair_geom2[p]])
            if b1 and b2 and b1 not in objb and b2 not in objb:
                for k, v in self_kw.items():
                    if k == "condim":
                        m.pair_dim[p] = int(v)
                    else:
                        getattr(m, col[k][0])[p, col[k][1]] = float(v)
    T, B, _ = sc.ctrl.shape
    t0 = time.time()
    R, hit = refcache.cached("validate", refcache.key(reference, [m], sc), lambda: reference(m, sc))
    ref, floor, r1, r1p, r1t, r1d, r1c, r1s = (R[k] for k in ("ref", "floor", "r1", "r1p", "r1t", "r1d", "r1c", "r1s"))
    t_ref = time.time() - t0   # MuJoCo: rollouts and the six one-step passes (or their load from the cache)
    t_one = 0.0
    if hit:
        print(f"{name}: MuJoCo reference from the cache", flush=True)
    q32 = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v32 = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w32 = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    t0 = time.time()
    from . import backends
    bk = backends.name()   # HOI_BACKEND: another simulator through the same comparison
    if bk == "nabla":
        from .engine import post_shared
        post_shared(sc, m)
    from .engine import hfield_terrain
    eng = (Engine(m, sc.substeps, max_contacts=max_contacts, max_rows=max_rows, terrain=hfield_terrain(sc, m)) if bk == "nabla"
           else backends.make(m, sc.substeps))
    t_build = time.time() - t0
    t0 = time.time()
    e1 = eng.one_step(q32, v32, w32, u)
    t_first = time.time() - t0   # includes compiling the step's kernels when they are not cached
    diag1 = eng.diagnostics()
    run = eng.rollout(sc.qpos0, sc.qvel0, sc.ctrl)
    diag2 = eng.diagnostics()
    t_eng = time.time() - t0

    names = pair_names(m)
    touching = r1["ncon"].sum(-1) > 0
    obj_pairs = [p for p, n in enumerate(names) if not n.startswith("floor")]
    pushed = r1["ncon"][:, obj_pairs].sum(-1) > 0 if obj_pairs else np.zeros(len(q32), bool)
    p1, a1 = pose_err(m, sc.obj_bodies, e1["qpos"], r1["qpos"])
    rv = rel(e1["qvel"], r1["qvel"])
    rvp = rel(r1p["qvel"], r1["qvel"])
    rvc = rel(r1c["qvel"], r1["qvel"])
    rvd = rel(r1d["qvel"], r1["qvel"])
    rvt = rel(r1t["qvel"], r1["qvel"])
    rvs = rel(r1s["qvel"], r1["qvel"])
    flip = lambda r: (r["ncon"] != r1["ncon"]).any(-1)      # states in which some pair's number of contact points differs
    fe, ft, fp = flip(e1), flip(r1t), flip(r1p)
    finite = bool(np.isfinite(e1["qvel"]).all() and np.isfinite(run["qpos"]).all())
    one = dict(states=int(T * B), states_any_contact=int(touching.sum()), states_object_touched=int(pushed.sum()),
               rel_qvel=stats(rv), rel_qvel_object_touched=stats(rv[pushed]), rel_qvel_noise_floor=stats(rvp), rel_qvel_ccd_floor=stats(rvc),
               rel_qvel_position_floor=stats(rvd), position_floor_ulps=mjc.POS_ULPS,
               count_mismatch_ccd_floor=ccd_count_mismatch(r1c, r1),
               rel_qvel_rounding_floor=stats(rvt), rel_qvel_solver_floor=stats(rvs),
               rel_qvel_vs_converged_solver=stats(rel(e1["qvel"], r1s["qvel"])),
               count_flips=dict(engine=float(fe.mean()), rounding_floor=float(ft.mean()), noise_floor=float(fp.mean()),
                                position_floor=float(flip(r1d).mean()), ccd_floor=float(flip(r1c).mean()),
                                solver_floor=float(flip(r1s).mean())),
               rel_qvel_same_counts=stats(rv[~fe]), rel_qvel_rounding_floor_same_counts=stats(rvt[~ft]),
               rel_qvel_noise_floor_same_counts=stats(rvp[~fp]),
               states_above_1e4=float((rv > 1e-4).mean()), states_above_1e4_noise_floor=float((rvp > 1e-4).mean()),
               mujoco_at_iteration_cap=float((r1["niter"] >= m.opt.iterations).mean()),
               rel_qvel_solver_converged=stats(rv[r1["niter"] < m.opt.iterations]),
               rel_qvel_at_iteration_cap=stats(rv[r1["niter"] >= m.opt.iterations]),
               obj_pos_m=stats(p1), obj_rot_rad=stats(a1), pairs={})
    for p, n in enumerate(names):
        act = r1["ncon"][:, p] > 0
        both = act & (e1["ncon"][:, p] > 0)
        one["pairs"][n] = dict(
            states_in_contact=int(act.sum()),
            count_mismatch=float((e1["ncon"][:, p] != r1["ncon"][:, p]).mean()),
            max_contacts=int(r1["ncon"][:, p].max()),
            fn_rel=stats(np.abs(e1["fn"][both, p] - r1["fn"][both, p]) / np.maximum(np.abs(r1["fn"][both, p]), 1.0)),
            fn_ref_N=stats(r1["fn"][act, p]),
            dist_abs_m=stats(np.abs(e1["dist"][both, p] - r1["dist"][both, p])))

    pe, ae = pose_err(m, sc.obj_bodies, run["qpos"], ref["qpos"])       # (T + 1, B)
    pf, af = pose_err(m, sc.obj_bodies, floor["qpos"], ref["qpos"])
    p0, _ = body_pose(m, sc.obj_bodies[0], ref["qpos"])
    path = np.linalg.norm(np.diff(p0, axis=0), axis=-1).sum(0)
    free = dict(worlds=B, steps=T, seconds=T * scenes.CONTROL_DT, path_m=stats(path),
                engine=dict(end_pos_mm=stats(1e3 * pe[-1]), max_pos_mm=stats(1e3 * pe.max(0)),
                            end_rot_deg=stats(np.degrees(ae[-1])), max_rot_deg=stats(np.degrees(ae.max(0))),
                            worlds_end_within_1mm=float((pe[-1] < 1e-3).mean()),
                            worlds_end_within_1cm=float((pe[-1] < 1e-2).mean())),
                float32_floor=dict(end_pos_mm=stats(1e3 * pf[-1]), max_pos_mm=stats(1e3 * pf.max(0)),
                                   end_rot_deg=stats(np.degrees(af[-1])), max_rot_deg=stats(np.degrees(af.max(0))),
                                   worlds_end_within_1mm=float((pf[-1] < 1e-3).mean()),
                                   worlds_end_within_1cm=float((pf[-1] < 1e-2).mean())),
                contact_count_mismatch=float((run["ncon"] != ref["ncon"]).any(-1).mean()))

    med = one["rel_qvel"]["median"]
    mism = max((x["count_mismatch"] for x in one["pairs"].values()), default=0.0)
    over = sum(diag1.get(k, 0) + diag2.get(k, 0) for k in ("fwd_contact_overflow_worlds", "fwd_row_overflow_worlds",
                                                         "fwd_unsupported_worlds"))
    gates, verdict = judge(one, free, finite, over == 0, mism)
    res = dict(scene=name, stage=sc.stage, what=sc.what, passed=bool(all(gates.values())), verdict=verdict, gates=gates,
               model=dict(nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, npair=m.npair, pairs=names, timestep=m.opt.timestep,
                          substeps=sc.substeps, iterations=int(m.opt.iterations), ccd_iterations=int(m.opt.ccd_iterations),
                          ccd_tolerance=float(m.opt.ccd_tolerance), ls_iterations=int(m.opt.ls_iterations),
                          cone="elliptic" if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else "pyramidal"),
               engine=eng.describe(), backend=bk, engine_source=engine_source() if bk == "nabla" else eng.label, box_route=box_route(), box_box_pairs=box_box_pairs(m), diagnostics=dict(one_step=diag1, free_run=diag2),
               one_step=one, free_run=free, seconds=dict(mujoco=t_ref, engine=t_eng, mujoco_one_step=t_one, engine_build=t_build,
                             engine_first_step=t_first))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / f"{name}.json", json.dumps(res, indent=1))
    worst = np.argsort(-pe.max(0))
    np.savez_compressed(out / f"{name}.npz", ref_qpos=ref["qpos"].astype(np.float32), eng_qpos=run["qpos"].astype(np.float32),
                        pos_err=pe.astype(np.float32), rot_err=ae.astype(np.float32), floor_pos_err=pf.astype(np.float32),
                        one_rel=rv.reshape(T, B).astype(np.float32),
                        one_rel_floor=rvp.reshape(T, B).astype(np.float32),
                        niter=r1["niter"].reshape(T, B), worst=worst, ref_ncon=ref["ncon"], eng_ncon=run["ncon"],
                        ref_fn=ref["fn"].astype(np.float32), eng_fn=run["fn"].astype(np.float32))
    return res


def line(r):
    o, f = r["one_step"], r["free_run"]
    fl = o["rel_qvel_noise_floor"]
    cf = o.get("rel_qvel_ccd_floor") or dict(median=0.0, p99=0.0)
    pfl = o.get("rel_qvel_position_floor") or dict(median=float("nan"), p99=float("nan"))
    tag = {"matches": "PASS", "within collision tolerance": "CTOL", "within solver tolerance": "STOL", "differs": "FAIL"}.get(
        r.get("verdict"), "PASS" if r["passed"] else "FAIL")
    return (f"{r['scene']:26s} {tag}  1-step qvel med {o['rel_qvel']['median']:.1e} "
            f"p99 {o['rel_qvel']['p99']:.1e} max {o['rel_qvel']['max']:.1e} (noise floor {fl['median']:.1e} / {fl['p99']:.1e} / "
            f"{fl['max']:.1e}; ccd floor {cf['median']:.1e} / {cf['p99']:.1e}; pos floor {pfl['median']:.1e} / {pfl['p99']:.1e}) cap {o['mujoco_at_iteration_cap']:.3f} | touched {o['states_object_touched']:5d} | "
            f"count mism {max((x['count_mismatch'] for x in o['pairs'].values()), default=0):.3f} | free-run end mm "
            f"med {f['engine']['end_pos_mm']['median']:.3g} p90 {f['engine']['end_pos_mm']['p90']:.3g} "
            f"(floor {f['float32_floor']['end_pos_mm']['median']:.3g} / {f['float32_floor']['end_pos_mm']['p90']:.3g}) "
            f"path {f['path_m']['median']:.2f} m")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--stage", type=int)
    p.add_argument("--match", default="")
    p.add_argument("--only", default="", help="comma-separated scene names")
    p.add_argument("--out", required=True)
    p.add_argument("--max-contacts", type=int)
    p.add_argument("--max-rows", type=int)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--stale", action="store_true", help="redo scenes computed with another engine source")
    p.add_argument("--reverse", action="store_true", help="last scene first (a second worker on the same stage)")
    p.add_argument("--jobs", type=int, default=0, help="scenes at once (default $HOI_JOBS or 1)")
    p.add_argument("--iterations", type=int)
    p.add_argument("--tolerance", type=float)
    p.add_argument("--ls-iterations", type=int, help="line-search steps of both simulators' model (MuJoCo's default 20)")
    p.add_argument("--ccd-iterations", type=int)
    p.add_argument("--ccd-tolerance", type=float)
    a = p.parse_args()
    if a.scene:
        r = run_scene(a.scene, a.out, a.max_contacts, a.max_rows, a.iterations, a.tolerance, a.ls_iterations,
                      a.ccd_iterations, a.ccd_tolerance)
        print(line(r), flush=True)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if not a.jobs:
        from .pool import default_jobs
        a.jobs = default_jobs()
    if a.stale:
        from .engine import engine_source
        src = engine_source()
        print("engine source", src, flush=True)
    from . import pool
    order = list(reversed(scenes.names(a.stage)) if a.reverse else scenes.names(a.stage))
    order = [n for n in order if a.match in n and not (a.only and n not in a.only.split(","))]

    def work(n):
        f = out / f"{n}.json"
        if a.redo or not f.exists() or (a.stale and json.loads(f.read_text()).get("engine_source") != src):
            lock = out / f"{n}.lock"
            if not pool.claim(lock):
                return None   # another worker has it
            if not a.redo and f.exists() and not (a.stale and json.loads(f.read_text()).get("engine_source") != src):
                lock.unlink(missing_ok=True)
                return None   # another worker finished it between the check and the claim
            try:
                cmd = [sys.executable, "-m", "hoi.validate", "--scene", n, "--out", str(out)]
                for k in ("max_contacts", "max_rows", "iterations", "tolerance", "ls_iterations", "ccd_iterations",
                          "ccd_tolerance"):
                    if getattr(a, k) is not None:   # (a tolerance of 0 is a value too)
                        cmd += [f"--{k.replace('_', '-')}", str(getattr(a, k))]
                pr = subprocess.run(cmd, capture_output=True, text=True)
                (out / f"{n}.log").write_text(pr.stdout + "\n" + pr.stderr)
            finally:
                lock.unlink(missing_ok=True)
            if pr.returncode:
                return dict(scene=n, error=pr.stderr.strip().splitlines()[-3:])
        return json.loads(f.read_text())

    for n, r in pool.run_all(order, work, a.jobs):
        if r is None:
            continue
        rows.append(r)
        if "error" in r:
            print(f"{n:26s} ERROR  {r['error'][-1][:200] if r['error'] else ''}", flush=True)
        else:
            print(line(r), flush=True)
    ok = [r for r in rows if r.get("passed")]
    print(f"{len(ok)} of {len(rows)} scenes pass", flush=True)
    (out / "summary.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
