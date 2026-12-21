"""Gradients of one control step: NablaEngine's exact-mode VJP against central differences of float64 MuJoCo C.

For K states of a scene and a random output weighting L = gq . qpos1 + gv . qvel1 (no weight on output quaternions,
as in the engine's own checks), the directional derivative of L along a random direction in each input block
(pose in tangent coordinates, velocity, control) is compared. A direction only counts where MuJoCo's contact set is
the same at -eps, 0 and +eps in every substep, the differences at eps and eps / 3 agree within 1% and the forward and
backward differences agree within 2%: elsewhere the step is not differentiable there and the finite difference is not
a derivative.

  python -m hoi.gradcheck --scene s1_push_cube --out ../out/grad1 [--states 256]
  python -m hoi.gradcheck --stage 1 --out ../out/grad1
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, refcache, scenes
from .pool import atomic_write
from .validate import stats


def quat_idx(m):
    out = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = int(m.jnt_qposadr[j])
            out += [a + 3, a + 4, a + 5, a + 6]
    return np.array(out, int)


def step_sets(mm, d, q, v, w, u, S):
    mujoco.mj_resetData(mm, d)
    d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q, v, w, u
    sets = []
    for _ in range(S):
        mujoco.mj_step(mm, d)
        sets.append(Counter(tuple(sorted(int(g) for g in c.geom)) for c in d.contact[:d.ncon]))
    return d.qpos.copy(), d.qvel.copy(), sets


MIN_DIRECTIONS = 20   # per block (pose, velocity, control)


def _fd_states(job):
    """(one process) mujoco_fd's differences for states lo..hi with their directions already drawn."""
    mt, q, v, w, u, S, gq, gv, dirs, kinds, eps, lo, hi = job
    d = mujoco.MjData(mt)
    out = {"state": dict(vn=np.zeros((hi - lo, mt.nv)), nbase=np.zeros(hi - lo, np.int64))}
    for kind in kinds:
        out[kind] = dict(fd=np.zeros(hi - lo), same=np.zeros(hi - lo, bool), fwd_d=np.zeros(hi - lo),
                         bwd_d=np.zeros(hi - lo), fd3=np.full(hi - lo, np.nan), same3=np.zeros(hi - lo, bool))
    for j, i in enumerate(range(lo, hi)):
        qn, vn, base = step_sets(mt, d, q[i], v[i], w[i], u[i], S)
        out["state"]["vn"][j], out["state"]["nbase"][j] = vn, int(sum(base[-1].values()))
        L = lambda a, b, c: (lambda r: (float(gq[i] @ r[0] + gv[i] @ r[1]), r[2] == base))(step_sets(mt, d, a, b, w[i], c, S))
        L0 = float(gq[i] @ qn + gv[i] @ vn)
        for kind in kinds:
            dirn = dirs[kind][i]

            def central(h):
                if kind == "pose":
                    qp, qm = q[i].copy(), q[i].copy()
                    mujoco.mj_integratePos(mt, qp, dirn, h)
                    mujoco.mj_integratePos(mt, qm, dirn, -h)
                    (a_, sa), (b_, sb) = L(qp, v[i], u[i]), L(qm, v[i], u[i])
                elif kind == "velocity":
                    (a_, sa), (b_, sb) = L(q[i], v[i] + h * dirn, u[i]), L(q[i], v[i] - h * dirn, u[i])
                else:
                    (a_, sa), (b_, sb) = L(q[i], v[i], u[i] + h * dirn), L(q[i], v[i], u[i] - h * dirn)
                return (a_ - b_) / (2 * h), sa and sb, (a_ - L0) / h, (L0 - b_) / h

            o = out[kind]
            o["fd"][j], o["same"][j], o["fwd_d"][j], o["bwd_d"][j] = central(eps)
            if o["same"][j]:
                o["fd3"][j], o["same3"][j] = central(eps / 3)[:2]
    return out


def mujoco_fd(mt, q, v, w, u, S, gq, gv, u_free, rng, kinds, eps):
    """MuJoCo C's side of the check, which does not depend on the engine (hoi.refcache keeps it under $HOI_REF_CACHE):
    per state its step (velocity, contacts), per state and block the drawn direction and the central differences at
    eps and, where the contact set holds, at eps / 3. The directions are drawn from rng first, in the order the check
    always drew them (state by state, block by block); $HOI_REF_PROCS splits the states over that many processes."""
    K = len(q)
    dirs = {kind: np.zeros((K, mt.nu if kind == "control" else mt.nv)) for kind in kinds}
    for i in range(K):
        for kind in kinds:
            dirn = rng.standard_normal(mt.nu if kind == "control" else mt.nv)
            dirs[kind][i] = dirn * u_free[i] if kind == "control" else dirn
    n = min(int(os.environ.get("HOI_REF_PROCS") or 1), K)
    cuts = np.linspace(0, K, max(n, 1) + 1).astype(int)
    jobs = [(mt, q, v, w, u, S, gq, gv, dirs, kinds, eps, int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    if n <= 1:
        parts = [_fd_states(j) for j in jobs]
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn")) as ex:
            parts = list(ex.map(_fd_states, jobs))
    out = {g: {k: np.concatenate([p[g][k] for p in parts]) for k in parts[0][g]} for g in parts[0]}
    for kind in kinds:
        out[kind]["dirn"] = dirs[kind]
    return out


def run_scene(name, out, K=256, eps=None, seed=0):
    from . import dbg
    dbg.install()   # (a no-op unless $HOI_DBG_NOINLINE)
    sc = scenes.get(name)
    if eps is None:   # the scene's own nudge (meta grad_eps: stiff-contact steps 39, 41, 42 use 1e-7), else 1e-6
        eps = float(sc.meta.get("grad_eps", 1e-6))
    m = mujoco.MjModel.from_xml_string(sc.xml)
    if os.environ.get("HOI_GRAD_NOSLIP"):   # a diagnostic: noslip run to N iterations at tolerance 0 in both simulators
        m.opt.noslip_iterations, m.opt.noslip_tolerance = int(os.environ["HOI_GRAD_NOSLIP"]), 0.0
    mt = mjc.tight(m)
    tg = os.environ.get("HOI_GRAD_TIGHT", "")
    me = mt if tg else m   # the model the engine gets: HOI_GRAD_TIGHT set = the reference's converged solver as well
    # the convex collision routine converged as well (MuJoCo's default stops at 1e-6, 35 iterations): 2 = both
    # simulators at 1000 iterations (the engine's adjoint kernel does not launch with that), 3 = MuJoCo only,
    # 4 = both at 100 iterations, 5 = both at 50 (a diagnostic: does the adjoint's crash scale with the iterations)
    if tg in ("2", "3", "4", "5"):
        mt.opt.ccd_tolerance, mt.opt.ccd_iterations = 1e-12, {"4": 100, "5": 50}.get(tg, 1000)
    if tg == "3":
        me = mjc.tight(m)
    S = int(os.environ.get("HOI_GRAD_SUBSTEPS") or sc.substeps)   # a diagnostic: the step over fewer substeps
    T, B, _ = sc.ctrl.shape
    rng = np.random.default_rng(seed)
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, S)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) or f"pair{p}" for p in range(m.npair)]
    obj_pairs = [p for p, n in enumerate(names) if not n.startswith("floor")]
    ncon = ref["ncon"].reshape(T * B, -1)
    touched = ncon[:, obj_pairs].sum(-1) > 0
    # half of the states with the object touched by something other than the floor (where there are that many)
    it, io = np.nonzero(touched)[0], np.nonzero(~touched)[0]
    # (a hand's fingers rest on its palm, so in the hand scenes nearly every state counts as touched: take what there is)
    ko = min(len(io), K - min(len(it), K // 2))
    kt = min(len(it), K - ko)
    idx = np.concatenate([rng.choice(it, kt, replace=False), rng.choice(io, ko, replace=False)])
    K = len(idx)
    q = ref["qpos"][:T].reshape(T * B, -1)[idx].astype(np.float32).astype(np.float64)
    v = ref["qvel"][:T].reshape(T * B, -1)[idx].astype(np.float32).astype(np.float64)
    w = ref["warm"][:T].reshape(T * B, -1)[idx].astype(np.float32).astype(np.float64)
    u = sc.ctrl.reshape(T * B, -1)[idx].astype(np.float64)
    # A control at its range limit is clamped by MuJoCo: the step has a kink there and no derivative along it, and a
    # central difference returns half the inside slope. Control directions leave those components out.
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    lim = m.actuator_ctrllimited.astype(bool)
    u_free = ~(lim & ((u <= lo) | (u >= hi)))
    gq = rng.standard_normal((K, m.nq))
    gq[:, quat_idx(m)] = 0.0
    gv = rng.standard_normal((K, m.nv))

    from . import backends
    bk, pre = backends.name(), None
    dep = None   # per state: the noslip adjoint met a dependent free direction (its gradient is not valid), or None
    if bk == "nabla":
        import jax
        import jax.numpy as jnp
        from nablaengine import jax_ffi
        from .engine import engine_model, engine_source, narrow_variants, scene_kw
        narrow_variants([(1, 0)])   # the adjoint used below: clamp_kv 1, normal 0
        rd = jax_ffi.real_dtype()   # float32, or float64 in a DK_FP64=1 process (the double build's adjoint)
        if rd == np.float64:
            jax.config.update("jax_enable_x64", True)
        from .engine import hfield_terrain
        ter = hfield_terrain(sc, me)   # (step 27: a heightfield through the engine's terrain build)
        info = jax_ffi.init(model=engine_model(ter[0] if ter else me), foot_pairs=[], **scene_kw(sc),
                            **({"terrain": ter[1]} if ter else {}))
        if ter:
            jax_ffi.set_terrain(ter[2])
        if os.environ.get("HOI_STACK"):   # a diagnostic: the CUDA stack per thread (bytes), set on the primary context
            import ctypes
            for lib in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
                try:
                    rt = ctypes.CDLL(lib)
                    break
                except OSError:
                    rt = None
            got = ctypes.c_size_t(0)
            if rt is not None:
                rt.cudaSetDevice(0)
                err = rt.cudaDeviceSetLimit(0, ctypes.c_size_t(int(os.environ["HOI_STACK"])))
                rt.cudaDeviceGetLimit(ctypes.byref(got), 0)
                print(f"HOI_STACK: cudaDeviceSetLimit -> {err}, stack now {got.value} bytes", flush=True)
            else:
                print("HOI_STACK: no libcudart found", flush=True)
        cw = int(info.get("com_words", 3))
        f32 = lambda x: jnp.asarray(np.asarray(x, rd))
        fr, com = jnp.ones((K,), rd), jnp.zeros((K, cw), rd)

        def f(qq, vv, uu):
            return jax_ffi.step(qq, vv, f32(w), uu, fr, com, substeps=S, iterations=int(me.opt.iterations), clamp_kv=1,
                                normal=0)[:2]

        (q1, v1), pull = jax.vjp(f, f32(q), f32(v), f32(u))
        bq, bv, bu = [np.asarray(x, np.float64) for x in pull((f32(gq), f32(gv)))]
        finite = bool(np.isfinite(bq).all() and np.isfinite(bv).all() and np.isfinite(bu).all())
        source = engine_source()
        try:   # the engine's noslip gate (forest_engine.noslip.ADJ_NOSLIP_DEPENDENT), where the engine has it
            from nablaengine.forest_engine.features.noslip import ADJ_NOSLIP_DEPENDENT
        except ImportError:
            ADJ_NOSLIP_DEPENDENT = None
        if ADJ_NOSLIP_DEPENDENT is not None and me.opt.noslip_iterations > 0:
            fo = jax_ffi.forward(f32(q), f32(v), f32(w), f32(u), fr, com, iterations=int(me.opt.iterations),
                                 substeps=S, tape=True)
            ib = jax_ffi.backward(fo[4], fr, com, f32(gq), f32(gv), substeps=S, clamp_kv=1, normal=0)
            dep = (np.asarray(ib[3]).astype(np.int64) & ADJ_NOSLIP_DEPENDENT) != 0
    else:
        # another simulator: its derivative along the directions the loop below draws (the same random stream)
        import copy
        r2 = copy.deepcopy(rng)
        dirs = {k: np.zeros((K, m.nu if k == "control" else m.nv)) for k in ("pose", "velocity", "control")}
        dq = np.zeros((K, m.nq))
        for i in range(K):
            for kind in dirs:
                dirs[kind][i] = r2.standard_normal(dirs[kind].shape[1])
            dirs["control"][i] *= u_free[i]
            qp, qm = q[i].copy(), q[i].copy()
            mujoco.mj_integratePos(mt, qp, dirs["pose"][i], eps)
            mujoco.mj_integratePos(mt, qm, dirs["pose"][i], -eps)
            dq[i] = (qp - qm) / (2 * eps)
        eng_b = backends.make(m, S)
        v1, ep, ev, eu = eng_b.directional(q, v, w, u, gq, gv, dq, dirs["velocity"], dirs["control"])
        pre = dict(pose=ep, velocity=ev, control=eu)
        finite = bool(np.isfinite(ep).all() and np.isfinite(ev).all() and np.isfinite(eu).all())
        source = eng_b.label
    # (a scene without actuators, step 27's drops: no control block, which would compare 0 with 0)
    rows = {k: [] for k in ("pose", "velocity", "control") if k != "control" or m.nu}
    skipped = Counter()
    kinds = list(rows)
    k = refcache.key(mujoco_fd, [m, mt], sc, q=q, v=v, w=w, u=u, gq=gq, gv=gv, u_free=u_free, S=S, eps=eps, seed=seed,
                     kinds=kinds, rng=rng.bit_generator.state)
    FD, hit = refcache.cached("gradcheck", k, lambda: mujoco_fd(mt, q, v, w, u, S, gq, gv, u_free, rng, kinds, eps))
    if hit:
        print(f"{name}: MuJoCo central differences from the cache", flush=True)
    fwd = []
    for i in range(K):
        fwd.append(np.abs(np.asarray(v1[i], np.float64) - FD["state"]["vn"][i]).max())
        for kind in rows:
            o = FD[kind]
            dirn = o["dirn"][i]
            if pre is not None:
                eng = float(pre[kind][i])
            elif kind == "pose":
                qp, qm = q[i].copy(), q[i].copy()
                mujoco.mj_integratePos(mt, qp, dirn, eps)
                mujoco.mj_integratePos(mt, qm, dirn, -eps)
                eng = float(bq[i] @ ((qp - qm) / (2 * eps)))
            else:
                eng = float((bv[i] if kind == "velocity" else bu[i]) @ dirn)
            fd, same, fwd_d, bwd_d = float(o["fd"][i]), bool(o["same"][i]), float(o["fwd_d"][i]), float(o["bwd_d"][i])
            if not same:
                skipped[kind + ":contact set changes"] += 1
                continue
            # A finite difference is a derivative only if it does not depend on the step and the two one-sided
            # differences agree: MuJoCo's map can jump or have a kink without a change of the contact set (the
            # support points of a cylinder standing on its cap turn with the direction of its tilt).
            fd3, same3 = float(o["fd3"][i]), bool(o["same3"][i])
            if (not same3 or abs(fd - fd3) > 0.01 * max(abs(fd), 1e-3)
                    or abs(fwd_d - bwd_d) > 0.02 * max(abs(fd), 0.05)):
                skipped[kind + ":finite difference depends on the step"] += 1
                continue
            rows[kind].append((fd, eng, bool(touched[idx[i]]), int(FD["state"]["nbase"][i]), i))
    res = dict(scene=name, backend=bk, engine_source=source, states=K, states_object_touched=int(kt), finite=finite, eps=eps,
               controls_at_limit=float(1 - u_free.mean()),
               forward_qvel_abs=stats(np.array(fwd)), blocks={})
    ok = finite
    detail = {}
    for kind, r in rows.items():
        a = np.array(r, float).reshape(-1, 5)
        detail[kind] = a
        fd, eng, tch = a[:, 0], a[:, 1], a[:, 2] > 0
        e = np.abs(eng - fd) / np.maximum(np.abs(fd), 1e-3 * np.abs(fd).max() if len(fd) else 1.0)
        cos = float(fd @ eng / max(np.linalg.norm(fd) * np.linalg.norm(eng), 1e-30)) if len(fd) else None
        res["blocks"][kind] = dict(directions=int(len(fd)),
                                   skipped_contact_set_changes=int(skipped[kind + ":contact set changes"]),
                                   skipped_fd_not_a_derivative=int(skipped[kind + ":finite difference depends on the step"]),
                                   rel_err=stats(e), rel_err_object_touched=stats(e[tch]),
                                   within_1pct=float((e < 0.01).mean()) if len(e) else None,
                                   within_10pct=float((e < 0.1).mean()) if len(e) else None, cosine=cos,
                                   fd_abs=stats(np.abs(fd)))
        # a block with too few compared directions is no evidence: it fails rather than passing vacuously
        res["blocks"][kind]["enough_directions"] = bool(len(e) >= MIN_DIRECTIONS)
        ok = ok and len(e) >= MIN_DIRECTIONS and float(np.median(e)) < 1e-2 and float((e < 0.1).mean()) > 0.95
    res["passed"] = bool(ok)
    if dep is not None:   # the noslip gate: the flagged states and the blocks scored on the unflagged ones only
        res["noslip_dependent_states"] = int(dep.sum())
        res["blocks_unflagged"] = {}
        oku = finite
        for kind, a in detail.items():
            keep = ~dep[a[:, 4].astype(int)] if len(a) else np.zeros(0, bool)
            fd, eng = a[keep, 0], a[keep, 1]
            e = np.abs(eng - fd) / np.maximum(np.abs(fd), 1e-3 * np.abs(fd).max() if len(fd) else 1.0)
            cos = float(fd @ eng / max(np.linalg.norm(fd) * np.linalg.norm(eng), 1e-30)) if len(fd) else None
            res["blocks_unflagged"][kind] = dict(directions=int(len(fd)), flagged=int((~keep).sum()), rel_err=stats(e),
                                                 within_10pct=float((e < 0.1).mean()) if len(e) else None, cosine=cos)
            oku = oku and len(e) >= MIN_DIRECTIONS and float(np.median(e)) < 1e-2 and float((e < 0.1).mean()) > 0.95
        res["passed_unflagged"] = bool(oku)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / f"{name}.grad.json", json.dumps(res, indent=1))
    np.savez_compressed(out / f"{name}.grad.npz", qpos=q, qvel=v, ctrl=u, **{f"rows_{k}": x for k, x in detail.items()},
                        **({"noslip_dependent": dep} if dep is not None else {}))
    return res


def line(r):
    s = f"{r['scene']:26s} {'PASS' if r['passed'] else 'FAIL'} grad"
    for k, b in r["blocks"].items():
        e = b["rel_err"]
        s += (f" | {k} n {b['directions']:3d} (skip {b['skipped_contact_set_changes']}+{b['skipped_fd_not_a_derivative']}) "
              f"med {e['median']:.1e} "
              f"p90 {e['p90']:.1e} <10% {b['within_10pct']:.3f} cos {b['cosine']:.5f}") if e else f" | {k} none"
    if "noslip_dependent_states" in r:
        s += (f" || noslip flagged {r['noslip_dependent_states']}/{r['states']} states, unflagged "
              f"{'PASS' if r['passed_unflagged'] else 'FAIL'}")
        for k, b in r["blocks_unflagged"].items():
            e = b["rel_err"]
            s += (f" | {k} n {b['directions']} med {e['median']:.1e} <10% {b['within_10pct']:.3f} cos {b['cosine']:.5f}"
                  if e and b["directions"] else f" | {k} none")
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--stage", type=int)
    p.add_argument("--match", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--states", type=int, default=256)
    p.add_argument("--eps", type=float, default=None, help="the finite-difference nudge (one scene only; default the "
                   "scene's meta grad_eps, else 1e-6)")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--jobs", type=int, default=0, help="scenes at once (default $HOI_JOBS or 1)")
    p.add_argument("--stale", action="store_true", help="redo scenes computed with another engine source")
    a = p.parse_args()
    if a.scene:
        print(line(run_scene(a.scene, a.out, a.states, eps=a.eps)), flush=True)
        return
    rows = []
    if a.stale:
        from .engine import engine_source
        src = engine_source()
    from . import pool

    def work(name):
        f = Path(a.out) / f"{name}.grad.json"
        done = lambda: f.exists() and not (a.stale and json.loads(f.read_text()).get("engine_source") != src)
        if done() and not a.redo:
            return json.loads(f.read_text())
        lock = Path(a.out) / f"{name}.grad.lock"
        if not pool.claim(lock):
            return None
        if done() and not a.redo:   # another worker finished it between the check and the claim
            lock.unlink(missing_ok=True)
            return None
        try:
            r = subprocess.run([sys.executable, "-m", "hoi.gradcheck", "--scene", name, "--out", a.out, "--states",
                                str(a.states)], capture_output=True, text=True)
        finally:
            lock.unlink(missing_ok=True)
        if r.returncode or not f.exists():
            return dict(scene=name, passed=False, error=r.stderr[-2000:])
        return json.loads(f.read_text())

    Path(a.out).mkdir(parents=True, exist_ok=True)
    for name, r in pool.run_all([n for n in scenes.names(a.stage) if a.match in n], work, a.jobs or pool.default_jobs()):
        if r is None:
            continue
        rows.append(r)
        print(f"{name:26s} ERROR {r['error'][-400:]}" if "error" in r else line(r), flush=True)
    (Path(a.out) / "grad_summary.json").write_text(json.dumps(rows))
    print(f"{sum(r['passed'] for r in rows)} of {len(rows)} scenes pass")


if __name__ == "__main__":
    main()
