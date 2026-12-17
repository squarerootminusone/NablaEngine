"""NablaEngine (forest engine) rollouts and single control steps for a MuJoCo model. One model per process."""
import copy
import functools
import os

import numpy as np


@functools.lru_cache(None)
def engine_source():
    """The engine checkout this process uses: its commit, plus a hash of its uncommitted changes (the patches). Read
    once, when the first engine is built, so that a patch applied while a run is going cannot relabel its results."""
    import hashlib
    import subprocess
    from pathlib import Path

    import nablaengine
    root = Path(nablaengine.__file__).resolve().parents[2]
    try:
        run = lambda *c: subprocess.run(["git", "-C", str(root), *c], capture_output=True, text=True, check=True).stdout
        head, diff = run("rev-parse", "--short", "HEAD").strip(), run("diff", "--", "src")
    except Exception:
        return "unknown"
    import os
    ccd64 = os.environ.get("DK_CCD_DOUBLE", "0") not in ("", "0")    # patch 0005: convex pairs in double
    ctol = ccd64 and os.environ.get("DK_CCD_DOUBLE_TOL", "1") in ("", "0")   # patch 0006 switched off (A/B)
    mx = os.environ.get("DK_MIXED", "0").strip() or "0"   # patch 0008: refinement steps from a double residual
    return (head + ("+" + hashlib.sha1(diff.encode()).hexdigest()[:8] if diff else "") + ("+ccd64" if ccd64 else "")
            + ("+f32tol" if ctol else "") + (f"+mx{mx}" if mx not in ("0",) else "") + ("+fp64" if fp64() else ""))


def fp64():
    """The engine in double precision (DK_FP64, set to 1 by hoi/__init__.py when unset); DK_FP64=0: float32."""
    return os.environ.get("DK_FP64", "1").strip() not in ("", "0")


def box_route():
    """"sat" (default) or "ccd" (HOI_BOX_ROUTE=ccd): how the engine collides two boxes."""
    return os.environ.get("HOI_BOX_ROUTE", "sat")


def engine_model(m):
    """The model as the engine gets it. MuJoCo C collides two boxes with its separating-axis routine (up to 8 points)
    whatever the model's nativeccd flag says. The engine follows MuJoCo Warp instead, which sends box-box through
    GJK / EPA (up to 4 points), and uses its port of the separating-axis routine only when the flag is off. The flag
    changes nothing else in the forest engine, so the engine's copy of the model gets it switched off."""
    import mujoco
    if box_route() != "sat":
        return m
    me = copy.copy(m)
    me.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    return me


def box_box_pairs(m):
    import mujoco
    box = int(mujoco.mjtGeom.mjGEOM_BOX)
    return int(sum(int(m.geom_type[m.pair_geom1[p]]) == box and int(m.geom_type[m.pair_geom2[p]]) == box
                   for p in range(m.npair)))


def narrow_variants(variants=None):
    """The engine builds twelve copies of its step program by default, one per option of the adjoint (clamp 0..2 x
    contact-normal treatment 0..3), each compiled on its own: about 13 translation units per scene, which is nearly
    all of a scene's wall time. The comparison runs the forward only and the gradient check one adjoint, so the build
    is narrowed to the forward's variant plus those asked for. HOI_ALL_VARIANTS=1 keeps the full build."""
    from nablaengine import jax_ffi
    if os.environ.get("HOI_ALL_VARIANTS"):
        return
    want = {tuple(jax_ffi.FWD_VARIANT)} | {tuple(v) for v in (variants or ())}
    jax_ffi.VARIANTS = tuple(v for v in ((kv, n) for kv in (0, 1, 2) for n in (0, 1, 2, 3)) if v in want)


def post_shared(sc, m=None):
    """(step 12) Build-time capacities a scene sets through DK_NVCC_EXTRA (part of the build's cache key), called before
    every build of the scene:
    meta["post_shared"] = n: k_post's shared-memory capacity at n contacts (SPLIT_NCON, SPLIT_NEFC) while the contact
    buffer stays max_contacts, so a world with more contacts runs k_post on its full-capacity state in global memory
    (Hand::big, the same code) instead of the whole library failing to launch. Without it the engine's default puts
    the full capacity in shared memory whenever the buffer exceeds 64, which in the double build caps scenes of more
    than about 2,000 contact pairs or 50 dofs at 64 to 128 contacts (blocker 6).
    meta["cvq"] = n: the split forward's queue of deferred pairs (box and mesh pairs past their OBB test, one k_ccd
    thread each) at n per world on average (CVQ_PER_WORLD, engine default 64; the queue is one pool of nworld * n, and
    pairs beyond it are dropped with overflow bit 4 on whichever world's entry lands past the end).
    meta["ncand"] = n: the broad phase's candidate capacity per world (NCAND, default 2048, at most the model's pairs).
    meta["f32_flags"]: nvcc options for the float32 build only (the five-object phone: matvec not inlined, see
    scenes12)."""
    from nablaengine.forest_engine import step as fstep
    nc = sc.meta.get("ncand")
    if nc:
        fstep.NCAND = int(nc)
    flags = []
    n = int(os.environ.get("HOI_POST_SHARED", "0") or 0) or sc.meta.get("post_shared")   # (env: launch probes)
    if n:
        import mujoco
        m = m if m is not None else mujoco.MjModel.from_xml_string(sc.xml)
        flags += [f"-DSPLIT_NCON={int(n)}", f"-DSPLIT_NEFC={fstep.rows_needed(int(n), engine_model(m))}"]
    if sc.meta.get("cvq"):
        flags.append(f"-DCVQ_PER_WORLD={int(sc.meta['cvq'])}")
    if sc.meta.get("f32_flags") and not fp64():   # float32-only build options (the double build stays as validated)
        flags += list(sc.meta["f32_flags"])
    flags += os.environ.get("HOI_NVCC_APPEND", "").split()   # (debugging: e.g. -lineinfo for compute-sanitizer)
    if not flags:
        return
    flags = " ".join(flags)
    old = os.environ.get("DK_NVCC_EXTRA", "")
    assert old in ("", flags), f"DK_NVCC_EXTRA already set to {old!r}"
    os.environ["DK_NVCC_EXTRA"] = flags


def hfield_terrain(sc, m):
    """(step 27) A scene with a heightfield (meta["hfield"] = dict(geom, geoms, mode)): MuJoCo C has it as the geom
    meta["hfield"]["geom"] with explicit pairs against the listed shapes, appended after every other pair in the shapes'
    floor-pair order; the engine takes heightfields only through its terrain build, whose contacts are the virtual
    pairs NPAIR .. NPAIR + n - 1 in that order. MuJoCo sorts pairs by their bodies, so the heightfield pairs land
    beside the floor pairs (both the world's): pmap maps the engine's pair numbers (its model's, then the terrain's) to
    m's. Returns (the engine's model: the scene without the heightfield geom and its pairs, with m's options;
    TerrainConfig; Terrain; pmap), or None without one."""
    hf = sc.meta.get("hfield")
    if not hf:
        return None
    import re
    import mujoco
    from nablaengine import terrain as TT
    g = hf["geom"]
    xml = re.sub(rf'<geom name="{g}"[^>]*/>', "", sc.xml, count=1)
    xml = re.sub(rf'<pair [^>]*geom[12]="{g}"[^>]*/>', "", xml)
    xml = re.sub(r'<hfield [^>]*/>', "", xml)   # (the asset too: the engine model has no heightfield)
    me = mujoco.MjModel.from_xml_string(xml)
    assert me.npair + len(hf["geoms"]) == m.npair, (me.npair, len(hf["geoms"]), m.npair)
    nm = lambda mm, gid: mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_GEOM, int(gid))
    # (step 35) the engine numbers its terrain contacts in its model's compiled floor-pair order, which MuJoCo sorts by
    # body: when floor pairs were added after the scene's own (the two-hand table's partners), that order is not the
    # order of the heightfield's pairs in the MJCF; the terrain geoms go in the engine's order
    want, order = set(hf["geoms"]), []
    for p in range(me.npair):
        a, b = nm(me, me.pair_geom1[p]), nm(me, me.pair_geom2[p])
        pl = [x for x, gid in ((a, me.pair_geom1[p]), (b, me.pair_geom2[p]))
              if int(me.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE)]
        if pl:
            other = b if a == pl[0] else a
            if other in want and other not in order:
                order.append(other)
    assert set(order) == want, sorted(want - set(order))[:5]
    look = {frozenset((nm(m, m.pair_geom1[p]), nm(m, m.pair_geom2[p]))): p for p in range(m.npair)}
    pmap = np.array([look[frozenset((nm(me, me.pair_geom1[p]), nm(me, me.pair_geom2[p])))] for p in range(me.npair)]
                    + [look[frozenset((g, x))] for x in order], np.int32)
    assert sorted(pmap.tolist()) == list(range(m.npair))
    for a in dir(m.opt):   # (the options validate / gradcheck set on m)
        if a.startswith("_"):
            continue
        v = getattr(m.opt, a)
        if isinstance(v, np.ndarray):
            getattr(me.opt, a)[:] = v
        elif isinstance(v, (int, float)):
            try:
                setattr(me.opt, a, v)
            except (AttributeError, TypeError):
                pass
    cfg = TT.TerrainConfig(geoms=order, mode=hf.get("mode", "native"), floor=True)
    # (step 35) from_model also takes every static box of the world (the two-hand table) as a terrain element: those
    # collide through the scene's own pairs already, so the engine's terrain gets the heightfield alone
    t = TT.Terrain.from_model(m)
    t.boxes = TT.Terrain().boxes
    return me, cfg, t, pmap


def scene_kw(sc):
    """The engine options a scene sets for itself (now its contact buffer), for every jax_ffi.init of that scene: a
    build without them keeps 64 contacts per world and is also another cache entry than validate's."""
    post_shared(sc)
    mc, mr = sc.meta.get("max_contacts"), sc.meta.get("max_rows")
    return {**({"max_contacts": int(mc)} if mc else {}), **({"max_rows": int(mr)} if mr else {})}


class Engine:
    def __init__(self, m, substeps, max_contacts=None, max_rows=None, terrain=None, **init_kw):
        """terrain (step 27): hfield_terrain's (engine model, TerrainConfig, Terrain) for a scene with a heightfield"""
        import jax
        if fp64():
            jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from nablaengine import jax_ffi
        self.jax, self.jnp, self.ffi, self.m = jax, jnp, jax_ffi, m
        R = self.R = np.float64 if fp64() else np.float32
        engine_source()
        kw = dict(init_kw)
        if max_contacts is not None:
            kw["max_contacts"] = max_contacts
        if max_rows is not None:
            kw["max_rows"] = max_rows
        narrow_variants(kw.pop("variants", None))
        if terrain is not None:
            kw["terrain"] = terrain[1]
        self.info = jax_ffi.init(model=engine_model(terrain[0] if terrain is not None else m), foot_pairs=[], **kw)
        if terrain is not None:
            jax_ffi.set_terrain(terrain[2])
        self.cw = int(self.info.get("com_words", 3))
        self.substeps = substeps
        # (a heightfield: the engine's pair numbers to m's; contacts outside the table keep theirs, invalid anyway)
        pmap = None if terrain is None else jnp.asarray(terrain[3])
        remap = (lambda c: c) if pmap is None else (lambda c: dict(c, pair=jnp.where(
            (c["pair"] >= 0) & (c["pair"] < pmap.shape[0]), pmap[jnp.clip(c["pair"], 0, pmap.shape[0] - 1)], c["pair"])))
        it = int(m.opt.iterations)

        def step(q, v, w, u):
            B = q.shape[0]
            fr = jnp.ones((B,), R)
            com = jnp.zeros((B, self.cw), R)
            q1, v1, w1, con = jax_ffi.step(q, v, w, u, fr, com, substeps=substeps, iterations=it, contacts=True)
            c = remap(jax_ffi.contact_table(con))
            pid = jnp.arange(m.npair)[None, :, None]
            hit = c["valid"][:, None, :] & (c["pair"][:, None, :] == pid)
            n = hit.sum(-1)
            fn = jnp.where(hit, c["force_normal"][:, None, :], 0.0).sum(-1)
            dist = jnp.where(hit, c["dist"][:, None, :], jnp.inf).min(-1)
            dist = jnp.where(n > 0, dist, 0.0)   # (no contact: 0)
            return q1, v1, w1, n, fn, dist

        self._step = jax.jit(step)

        def raw(q, v, w, u):
            B = q.shape[0]
            fr = jnp.ones((B,), R)
            com = jnp.zeros((B, self.cw), R)
            q1, v1, w1, con = jax_ffi.step(q, v, w, u, fr, com, substeps=substeps, iterations=it, contacts=True)
            c = remap(jax_ffi.contact_table(con))
            return q1, v1, {k: c[k] for k in ("valid", "pair", "dist", "pos", "normal", "force_normal")}

        self._raw = jax.jit(raw)

    def describe(self):
        keep = ("engine", "arch", "maxcon", "nefc", "con_words", "com_words", "forward", "adj_stage", "kinematics_error")
        return {k: (self.info[k] if isinstance(self.info.get(k), (int, float, str, type(None))) else str(self.info.get(k)))
                for k in keep if k in self.info}

    def one_step(self, qpos, qvel, warm, ctrl):
        """One control step from each of N states. $HOI_ENGINE_CHUNK=c (default 0: all at once) steps at most c states
        per call: the engine's buffers scale with the batch (a Shadow hand scene's 2,400 states take some 35 GB), and
        worlds are independent, so the result is the same."""
        import os
        c, n = int(os.environ.get("HOI_ENGINE_CHUNK") or 0), len(qpos)
        if 0 < c < n:
            parts = [self._one_step(*(np.asarray(x)[a:a + c] for x in (qpos, qvel, warm, ctrl))) for a in range(0, n, c)]
            return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        return self._one_step(qpos, qvel, warm, ctrl)

    def _one_step(self, qpos, qvel, warm, ctrl):
        f = lambda x: self.jnp.asarray(np.asarray(x, self.R))
        out = self._step(f(qpos), f(qvel), f(warm), f(ctrl))
        q, v, w, n, fn, dist = [np.asarray(x) for x in out]
        return dict(qpos=q.astype(np.float64), qvel=v.astype(np.float64), warm=w.astype(np.float64), ncon=n.astype(np.int32),
                    fn=fn.astype(np.float64), dist=dist.astype(np.float64))

    def contacts(self, qpos, qvel, warm, ctrl):
        """One step, with the full contact table of its last substep (use substeps=1: the contacts of the given state)."""
        f = lambda x: self.jnp.asarray(np.asarray(x, self.R))
        q1, v1, c = self._raw(f(qpos), f(qvel), f(warm), f(ctrl))
        return np.asarray(q1, np.float64), np.asarray(v1, np.float64), {k: np.asarray(x) for k, x in c.items()}

    def taped(self, qpos, qvel, warm, ctrl):
        """One step with the solver's own record of each substep: its acceleration (qacc), the number of Newton
        iterations (niter), whether it stopped at the iteration limit (nonconv) and whether the state went past the
        engine's buffers (unsupported). Arrays (N, substeps, ...)."""
        import os
        if os.environ.get("DK_MIXED", "0").strip() not in ("", "0"):
            raise RuntimeError("Engine.taped: a taped step is not refined by patch 0008 (DK_MIXED), so its qacc is not "
                               "the step the contacts and velocities come from; run with DK_MIXED=0")
        jnp, ffi, R = self.jnp, self.ffi, self.R
        f = lambda x: jnp.asarray(np.asarray(x, self.R))
        B = len(qpos)
        r = ffi.forward(f(qpos), f(qvel), f(warm), f(ctrl), jnp.ones((B,), R),
                        jnp.zeros((B, self.cw), R), iterations=int(self.m.opt.iterations),
                        substeps=self.substeps, tape=True, contacts=True)
        tp = np.asarray(r[5]).reshape(B, self.substeps, -1)
        from nablaengine.forest_engine import tape as T
        me = ffi._STATE["m"]
        mc = next(c for c in (None, int(self.info["maxcon"])) if T.rec_words(me, c) == tp.shape[-1])
        rec = T.decode(tp, me, mc)
        keys = ("qacc", "niter", "nonconv", "unsupported", "ncon", "nefc", "refact", "singular", "lq_tree", "lh_sparse",
                "h_lowrank", "h_dense", "L_Q", "L_H", "zone")
        return np.asarray(r[1], np.float64), {k: np.asarray(rec[k]) for k in keys if k in rec}

    def rollout(self, qpos0, qvel0, ctrl):
        T, B, _ = ctrl.shape
        m, jnp = self.m, self.jnp
        R = self.R
        q, v = jnp.asarray(qpos0, R), jnp.asarray(qvel0, R)
        w = jnp.zeros((B, m.nv), R)
        Q, V, N, F, D = [q], [v], [], [], []
        for t in range(T):
            q, v, w, n, fn, dist = self._step(q, v, w, jnp.asarray(ctrl[t], R))
            Q.append(q), V.append(v), N.append(n), F.append(fn), D.append(dist)
        st = lambda xs, dt: np.stack([np.asarray(x) for x in xs]).astype(dt)
        return dict(qpos=st(Q, np.float64), qvel=st(V, np.float64), ncon=st(N, np.int32), fn=st(F, np.float64),
                    dist=st(D, np.float64))

    def diagnostics(self):
        return {k: int(x) for k, x in self.ffi.read_diagnostics(reset=True).items()}
