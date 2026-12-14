"""Genesis (genesis-world 1.5) through the same comparison as the engine: hoi.validate with Genesis in the engine's place.

  python -m hoi.genesis_b --scene s1_push_cube --out ../out/gen1/stage1
  python -m hoi.genesis_b --stage 1 --jobs 8 --out ../out/gen1/stage1 [--reverse]
  python -m hoi.genesis_b --free s1_push_cube            # one control step without contacts against MuJoCo
  python -m hoi.genesis_b --grad s1_push_cube --out ../out/gen1/grad   # rollout gradient (requires_grad) against slopes

Genesis reads MJCF through MuJoCo's compiler but then runs its own collision and constraint code. What had to be
translated (rewrite()):
  contact pairs   Genesis ignores <contact><pair> and treats geoms with contype = conaffinity = 0 as visual. The pair
                  list is turned into contype / conaffinity bits that allow exactly the listed pairs.
  friction        a pair's friction becomes the two geoms' friction; Genesis takes the larger of the two geoms' values
                  (and at least 0.01), so each geom gets the smallest friction of its pairs.
  solref, solimp  written on the geoms (Genesis replaces an unwritten geom solref by its own default time constant).
Options follow the model: timestep, integrator, cone, impratio, solver iterations and tolerances, with
enable_mujoco_compatibility. Position actuators are read by Genesis itself (gain and bias of MuJoCo's general actuator).

HOI_GEN_NATIVE=1: Genesis's own settings where the differentiable solver demands them (no MuJoCo compatibility,
approximate implicitfast integrator, no box-box routine), forward only. The gradient test always uses those.

HOI_GEN_BACKEND gpu | cpu, HOI_GEN_PRECISION 64 | 32, HOI_GEN_ANG local | world (frame of a free joint's angular
velocity), HOI_GEN_GJK 1 | 0, HOI_GEN_BOXBOX 1 | 0, HOI_CHUNK states per call.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from . import backends, mjc, scenes

_LAST = {}


def rewrite(xml):
    """The scene with its contact pairs expressed through geom attributes. Returns (xml, notes)."""
    spec = mujoco.MjSpec.from_string(xml)
    notes = []
    pairs = [(p.geomname1, p.geomname2, int(p.condim), np.array(p.friction), np.array(p.solref), np.array(p.solimp),
              float(p.margin), float(p.gap)) for p in spec.pairs]
    if not pairs:
        return xml, ["no contact pairs: contype and conaffinity as written"]
    geoms = {g.name: g for g in spec.geoms}
    edges = {tuple(sorted((a, b))) for a, b, *_ in pairs}
    ct, ca, bit = {n: 0 for n in geoms}, {n: 0 for n in geoms}, 0
    while edges:   # a star of pairs per bit (greedy vertex cover): its centre in contype, its leaves in conaffinity
        deg = {}
        for a, b in edges:
            deg[a] = deg.get(a, 0) + 1
            deg[b] = deg.get(b, 0) + 1
        c = max(sorted(deg), key=lambda n: deg[n])
        star = {e for e in edges if c in e}
        if bit > 30:
            raise ValueError(f"the pair list needs more than 31 contype bits ({len(pairs)} pairs)")
        ct[c] |= 1 << bit
        for a, b in star:
            ca[b if a == c else a] |= 1 << bit
        edges -= star
        bit += 1
    mine = {n: [p for p in pairs if n in p[:2]] for n in geoms}
    for n, g in geoms.items():
        g.contype, g.conaffinity = ct[n], ca[n]
        if not mine[n]:
            continue
        ps = mine[n]
        g.friction = [min(p[3][0] for p in ps), max(p[3][2] for p in ps), max(p[3][3] for p in ps)]
        g.condim = max(p[2] for p in ps)
        g.solref, g.solimp = ps[0][4], ps[0][5]
        if any(not np.allclose(p[4], ps[0][4]) or not np.allclose(p[5], ps[0][5]) for p in ps):
            notes.append(f"geom {n}: its pairs have different solref or solimp, the first is used")
    for a, b, cd, fr, _, _, mg, gp in pairs:
        if max(geoms[a].friction[0], geoms[b].friction[0]) != fr[0]:
            notes.append(f"pair {a}-{b}: friction {fr[0]} becomes {max(geoms[a].friction[0], geoms[b].friction[0])}")
        if fr[0] != fr[1]:
            notes.append(f"pair {a}-{b}: anisotropic friction not carried over")
        if fr[0] < 0.01:
            notes.append(f"pair {a}-{b}: friction {fr[0]} is below Genesis's floor of 0.01")
        if cd == 1:
            notes.append(f"pair {a}-{b}: condim 1 (frictionless) has no counterpart, friction floor 0.01 applies")
        if cd != max(geoms[a].condim, geoms[b].condim) and cd != 1:
            notes.append(f"pair {a}-{b}: condim {cd} becomes {max(geoms[a].condim, geoms[b].condim)}")
        if mg or gp:
            notes.append(f"pair {a}-{b}: margin / gap not carried over")
    for p in list(spec.pairs):
        spec.delete(p)
    return spec.to_xml(), notes


def _quat_rot(q, v, inverse=False):
    """Rotate v (N, 3) by the unit quaternions q (N, 4, w first), or by their inverses."""
    w, u = q[:, :1], q[:, 1:] * (-1.0 if inverse else 1.0)
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Genesis(backends._Base):
    def __init__(self, m, substeps, xml=None, n_envs=None, requires_grad=False):
        import genesis as gs
        import torch
        self.gs, self.torch, self.m, self.substeps = gs, torch, m, substeps
        self.ang = os.environ.get("HOI_GEN_ANG", "local")
        prec = os.environ.get("HOI_GEN_PRECISION", "64")
        dev = os.environ.get("HOI_GEN_BACKEND", "gpu")
        gs.init(backend=gs.gpu if dev == "gpu" else gs.cpu, precision=prec, logging_level="warning")
        xml2, self.notes = rewrite(xml or _LAST["xml"])
        m2 = mujoco.MjModel.from_xml_string(xml2)
        self.N = int(n_envs or self.chunk)
        ell = m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        cd = int(m2.geom_condim.max()) if m2.ngeom else 3
        integ = {int(mujoco.mjtIntegrator.mjINT_EULER): gs.integrator.Euler,
                 int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST): gs.integrator.implicitfast}.get(int(m.opt.integrator))
        if integ is None:
            raise ValueError(f"integrator {m.opt.integrator} has no counterpart in Genesis")
        gjk = os.environ.get("HOI_GEN_GJK", "1") == "1"
        boxbox = os.environ.get("HOI_GEN_BOXBOX", "1") == "1"
        opts = dict(enable_mujoco_compatibility=True, integrator=integ,
                    constraint_solver=gs.constraint_solver.Newton, iterations=int(m.opt.iterations),
                    tolerance=float(m.opt.tolerance), ls_iterations=int(m.opt.ls_iterations),
                    ls_tolerance=float(m.opt.ls_tolerance),
                    friction_cone=gs.friction_cone.elliptic if ell else gs.friction_cone.pyramidal,
                    impratio=float(m.opt.impratio), enable_self_collision=True, enable_adjacent_collision=True,
                    enable_neutral_collision=True, enable_torsional_friction=cd >= 4, enable_rolling_friction=cd >= 6,
                    box_box_detection=boxbox, use_gjk_collision=gjk, max_collision_pairs=max(150, 4 * m.npair))
        if requires_grad:   # what Genesis's differentiable rigid solver accepts
            opts.update(enable_mujoco_compatibility=False, integrator=gs.integrator.approximate_implicitfast,
                        box_box_detection=False, use_gjk_collision=True,
                        friction_cone=gs.friction_cone.pyramidal, enable_torsional_friction=False,
                        enable_rolling_friction=False)
        elif os.environ.get("HOI_GEN_NATIVE", "0") == "1":   # forward of the configuration that can be differentiated
            opts.update(enable_mujoco_compatibility=False, integrator=gs.integrator.approximate_implicitfast,
                        box_box_detection=False, use_gjk_collision=True)
        self.options = {k: str(v) for k, v in opts.items()}
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=float(m.opt.timestep), substeps=1, gravity=tuple(float(x) for x in m.opt.gravity),
                                              requires_grad=requires_grad),
            rigid_options=gs.options.RigidOptions(**opts), show_viewer=False)
        f = os.path.join(tempfile.mkdtemp(prefix="hoi_gen_"), "scene.xml")
        Path(f).write_text(xml2)
        # convexify must stay on: Genesis holds spheres, capsules, cylinders and meshes as meshes, and with convexify off
        # it treats them as non-convex (signed distance fields), which never collide with the floor plane here
        cvx = os.environ.get("HOI_GEN_CONVEXIFY", "1") == "1"
        self.ent = self.scene.add_entity(gs.morphs.MJCF(file=f, default_armature=0.0, decimate=False, convexify=cvx))
        self.scene.build(n_envs=self.N)
        self.label = (f"genesis {gs.__version__} float{prec}" + (" grad" if requires_grad else "")
                      + ("" if opts["enable_mujoco_compatibility"] else " native"))
        e = self.ent
        # state layout by joint name
        self.qmap, self.vmap, self.free = np.zeros(m.nq, int), np.zeros(m.nv, int), []
        for j in range(m.njnt):
            gj = e.get_joint(m.joint(j).name)
            qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            nqj, nvj = len(gj.qs_idx_local), len(gj.dofs_idx_local)
            self.qmap[qa:qa + nqj] = list(gj.qs_idx_local)
            self.vmap[da:da + nvj] = list(gj.dofs_idx_local)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.free.append((qa, da))
            elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL:
                raise ValueError("ball joints are not mapped")
        assert e.n_qs == m.nq and e.n_dofs == m.nv, (e.n_qs, m.nq, e.n_dofs, m.nv)
        # actuators: position servos on joints, which Genesis has read as gain and bias
        self.act = []
        for a in range(m.nu):
            assert m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
            self.act.append(int(self.vmap[m.jnt_dofadr[m.actuator_trnid[a, 0]]]))
        # Genesis geoms to MuJoCo geoms: per body, the colliding geoms in order
        g2m = {}
        for l in e.links:
            b = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, l.name)
            b = 0 if b < 0 else b
            mg = [g for g in range(m2.ngeom) if m2.geom_bodyid[g] == b and (m2.geom_contype[g] or m2.geom_conaffinity[g])]
            if len(l.geoms) != len(mg):
                self.notes.append(f"body {l.name}: {len(mg)} colliding geoms became {len(l.geoms)} in Genesis")
            for i, g in enumerate(l.geoms):
                if mg:
                    g2m[int(g.idx)] = mg[min(i, len(mg) - 1)] if len(l.geoms) == len(mg) else mg[0]
        ng = max(g2m, default=0) + 1
        self.g2m = torch.zeros(ng, dtype=torch.long, device=gs.device)
        for k, v in g2m.items():
            self.g2m[k] = v
        self.L = torch.as_tensor(backends.pair_table(m), dtype=torch.long, device=gs.device)
        self.errors = 0

    def describe(self):
        return dict(engine=self.label, options=self.options, notes=self.notes, ang=self.ang, worlds=self.N)

    # ---- state in and out ----
    def _to_gen(self, q, v):
        q, v = np.array(q, np.float64), np.array(v, np.float64)
        if self.ang == "world":
            for qa, da in self.free:
                v[:, da + 3:da + 6] = _quat_rot(q[:, qa + 3:qa + 7], v[:, da + 3:da + 6])
        Q, V = np.zeros_like(q), np.zeros_like(v)
        Q[:, self.qmap], V[:, self.vmap] = q, v
        return Q, V

    def _from_gen(self, Q, V):
        q, v = Q[:, self.qmap].copy(), V[:, self.vmap].copy()
        if self.ang == "world":
            for qa, da in self.free:
                v[:, da + 3:da + 6] = _quat_rot(q[:, qa + 3:qa + 7], v[:, da + 3:da + 6], inverse=True)
        return q, v

    def _pad(self, x):
        x = np.asarray(x)
        return x if len(x) == self.N else np.concatenate([x, np.repeat(x[-1:], self.N - len(x), 0)])

    def _set(self, q, v):
        t = lambda x: self.torch.as_tensor(x, dtype=self.gs.tc_float, device=self.gs.device)
        Q, V = self._to_gen(self._pad(q), self._pad(v))
        self.ent.set_qpos(t(Q))
        self.ent.set_dofs_velocity(t(V))

    def _control(self, u):
        if self.act:
            self.ent.control_dofs_position(self.torch.as_tensor(self._pad(u), dtype=self.gs.tc_float, device=self.gs.device),
                                           self.act)

    def _read(self, n):
        torch, npair = self.torch, self.m.npair
        q, v = self._from_gen(self.ent.get_qpos().cpu().numpy().astype(np.float64),
                              self.ent.get_dofs_velocity().cpu().numpy().astype(np.float64))
        c = self.scene.sim.rigid_solver.collider.get_contacts(as_tensor=True, to_torch=True, is_padded=True)
        K = c["geom_a"].shape[1]
        ok = torch.arange(K, device=c["geom_a"].device)[None] < c["n_contacts"][:, None]
        pid = self.L[self.g2m[c["geom_a"].long().clamp(0, len(self.g2m) - 1)], self.g2m[c["geom_b"].long().clamp(0, len(self.g2m) - 1)]]
        ok = ok & (pid < npair) & (c["penetration"] > 0)
        pid = torch.where(ok, pid, torch.full_like(pid, npair))
        z = lambda dt: torch.zeros((self.N, npair + 1), dtype=dt, device=pid.device)
        cnt = z(torch.float64).scatter_add(1, pid, ok.double())[:, :npair]
        f = (c["force"] * c["normal"]).sum(-1).abs().double()
        fn = z(torch.float64).scatter_add(1, pid, torch.where(ok, f, torch.zeros_like(f)))[:, :npair]
        pen = z(torch.float64).scatter_reduce(1, pid, torch.where(ok, c["penetration"].double(), torch.zeros_like(f)), "amax")[:, :npair]
        return (q[:n], v[:n], np.zeros((n, self.m.nv)), cnt.cpu().numpy().astype(np.int32)[:n], fn.cpu().numpy()[:n],
                -pen.cpu().numpy()[:n])

    def _call(self, q, v, w, u):
        n = len(q)
        assert n <= self.N, (n, self.N)
        self._set(q, v)
        self._control(u)
        for _ in range(self.substeps):
            self.scene.step()
        return self._read(n)

    def rollout(self, qpos0, qvel0, ctrl):
        """Free run: the state is set once and never touched again."""
        T, B, _ = ctrl.shape
        self._set(qpos0, qvel0)
        Q, V, N, F, D = [np.asarray(qpos0, np.float64)], [np.asarray(qvel0, np.float64)], [], [], []
        for t in range(T):
            self._control(ctrl[t])
            for _ in range(self.substeps):
                self.scene.step()
            q, v, _, n, fn, dist = self._read(B)
            Q.append(q), V.append(v), N.append(n), F.append(fn), D.append(dist)
        st = lambda xs, dt: np.stack(xs).astype(dt)
        return dict(qpos=st(Q, np.float64), qvel=st(V, np.float64), ncon=st(N, np.int32), fn=st(F, np.float64),
                    dist=st(D, np.float64))


def patch():
    get0 = scenes.get

    def get(name):
        sc = get0(name)
        _LAST["xml"] = sc.xml
        return sc
    scenes.get = get
    backends.name = lambda: "genesis"
    backends.make = lambda m, substeps, **kw: Genesis(m, substeps)


def free_test(name, worlds=256):
    """One control step with the object 1 m above the floor and nothing touching: Genesis against MuJoCo."""
    from .validate import rel
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    rng = np.random.default_rng(0)
    B = sc.qpos0.shape[0]
    idx = rng.integers(0, B, worlds)
    q = sc.qpos0[idx].astype(np.float64)
    v = 0.5 * rng.standard_normal((worlds, m.nv))
    free = [(int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    for k, (qa, da) in enumerate(free):
        q[:, qa + 2] += 1.0 + 0.5 * k
        qq = rng.standard_normal((worlds, 4))
        q[:, qa + 3:qa + 7] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
        v[:, da + 3:da + 6] *= 4
    u = sc.ctrl[0][idx].astype(np.float64) + 0.02 * rng.standard_normal((worlds, m.nu))
    q, v = q.astype(np.float32).astype(np.float64), v.astype(np.float32).astype(np.float64)
    w = np.zeros((worlds, m.nv))
    r = mjc.one_step(m, q, v, w, u, sc.substeps)
    print(f"{name}: {worlds} states, MuJoCo contacts in them: {int(r['ncon'].sum())}; substeps {sc.substeps}", flush=True)
    eng = Genesis(m, sc.substeps, xml=sc.xml, n_envs=worlds)
    print("notes:", eng.notes, flush=True)
    fd = np.array([d for _, da in free for d in range(da, da + 6)], int)
    od = np.setdiff1d(np.arange(m.nv), fd)
    out = {}
    for ang in ("local", "world"):
        eng.ang = ang
        e = eng.one_step(q, v, w, u)
        s = lambda x: f"med {np.median(x):.1e} p99 {np.percentile(x, 99):.1e} max {x.max():.1e}"
        rv = rel(e["qvel"], r["qvel"])
        dq = np.abs(e["qpos"] - r["qpos"]).max(1)
        line = f"  angular velocity of free joints taken as {ang}: velocity {s(rv)}; qpos abs {s(dq)}"
        if len(fd):
            line += f"; free dofs abs {np.abs(e['qvel'][:, fd] - r['qvel'][:, fd]).max():.1e}"
        if len(od):
            line += f", other dofs abs {np.abs(e['qvel'][:, od] - r['qvel'][:, od]).max():.1e}"
        print(line + f"; Genesis contacts {int(e['ncon'].sum())}", flush=True)
        out[ang] = float(np.median(rv))
    return out


def grad_test(name, out, Hs=(1, 5, 25), seed=0):
    """The rollout test of hoi.rollgrad with Genesis's own backward pass: L = g . object position after H control
    steps, controls shifted by s d; dL/ds at s = 0 against MuJoCo's slopes."""
    import torch
    from .rollgrad import SIG_CHECK, SIG_D, SIGMAS, cmp, mj_final
    from .validate import obj_adr
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(m.npair)]
    obj_pairs = [p for p, n in enumerate(names) if not n.startswith("floor")]
    touched = ref["ncon"][:, :, obj_pairs].sum(-1) > 0
    S = sc.substeps
    mt = mjc.tight(m)
    rng = np.random.default_rng(seed)
    a0, _ = obj_adr(m, sc.obj_bodies[0])
    g = np.zeros((B, m.nq))
    gv = rng.standard_normal((B, 3))
    g[:, a0:a0 + 3] = gv / np.linalg.norm(gv, axis=1, keepdims=True)
    d = rng.standard_normal((B, m.nu))
    d /= np.abs(d).max(1, keepdims=True)
    eng = Genesis(m, S, xml=sc.xml, n_envs=B, requires_grad=True)
    gs, e, scene = eng.gs, eng.ent, eng.scene
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=gs.tc_float, device=gs.device)
    res = dict(scene=name, engine_source=eng.label, engine=eng.describe(), worlds=B, substeps=S, horizons={})
    for H in Hs:
        win = np.array([touched[k:k + H].any(0).sum() for k in range(T - H + 1)])
        t0 = int(np.argmax(win))
        q0 = ref["qpos"][t0].astype(np.float32).astype(np.float64)
        v0 = ref["qvel"][t0].astype(np.float32).astype(np.float64)
        w0 = ref["warm"][t0].astype(np.float32).astype(np.float64)
        U = sc.ctrl[t0:t0 + H].astype(np.float64)
        Lm = lambda s: (g * mj_final(mt, q0, v0, w0, U + s * d[None], S)).sum(-1)
        slope = {sg: (Lm(sg) - Lm(-sg)) / (2 * sg) for sg in (SIG_D, SIG_CHECK) + SIGMAS}
        fd = slope[SIG_D]
        tol = np.maximum(np.abs(fd), 1e-3 * np.abs(fd).max() + 1e-12)
        valid = np.abs(fd - slope[SIG_CHECK]) <= 0.01 * tol

        G = np.zeros_like(g)
        G[:, eng.qmap] = g                                           # g in Genesis's q order

        def run(sval, grad):
            scene.reset()
            Q, V = eng._to_gen(q0, v0)
            with torch.no_grad():
                e.set_qpos(t(Q))
                e.set_dofs_velocity(t(V))
            s = t(sval).requires_grad_(grad)
            with torch.set_grad_enabled(grad):
                for k in range(H):
                    e.control_dofs_position(t(U[k]) + s[:, None] * t(d), eng.act)
                    for _ in range(S):
                        scene.step()
                L = (t(G) * e.get_qpos()).sum(-1)
            if grad:
                scene.backward(L.sum())
                return L.detach().cpu().numpy().astype(np.float64), s.grad.detach().cpu().numpy().astype(np.float64)
            return L.detach().cpu().numpy().astype(np.float64), None

        L0, gr = run(np.zeros(B), True)
        own = {}
        for sg in (1e-6, 1e-3, 1e-2):   # Genesis's own central slopes (float64, so 1e-6 is its derivative)
            own[sg] = (run(np.full(B, sg), False)[0] - run(np.full(B, -sg), False)[0]) / (2 * sg)
        res["horizons"][str(H)] = dict(
            t0=t0, worlds_touching=int(win[t0]), finite=bool(np.isfinite(gr).all()), derivative_exists=float(valid.mean()),
            against_derivative={"genesis": cmp(gr[valid], fd[valid])},
            against_slope={f"{sg:g}": {"genesis": cmp(gr, slope[sg])} for sg in SIGMAS},
            engine_slope_against_slope={f"{sg:g}": cmp(own[sg], slope[sg]) for sg in own},
            gradient_against_own_derivative=cmp(gr, own[1e-6]),
            gradient_against_own_slope={f"{sg:g}": cmp(gr, own[sg]) for sg in own},
            loss_against_mujoco=float(np.abs(L0 - Lm(0.0)).max()))
        hz = res["horizons"][str(H)]
        ad, s2 = hz["against_derivative"]["genesis"], hz["against_slope"]["0.01"]["genesis"]
        print(f"{name} H{H}: exists {hz['derivative_exists']:.2f} | vs derivative err {ad.get('rel_err_median', float('nan')):.1e} "
              f"cos {ad.get('cosine', float('nan')):.3f} | vs slope 1e-2 cos {s2.get('cosine', float('nan')):.3f} "
              f"<10% {s2.get('within_10pct', float('nan')):.2f} | own slope vs MuJoCo's 1e-2 cos "
              f"{hz['engine_slope_against_slope']['0.01'].get('cosine', float('nan')):.3f} | grad vs own derivative err "
              f"{hz['gradient_against_own_derivative'].get('rel_err_median', float('nan')):.1e} cos "
              f"{hz['gradient_against_own_derivative'].get('cosine', float('nan')):.3f}", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.rgb.genesis.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene")
    p.add_argument("--stage", type=int)
    p.add_argument("--free")
    p.add_argument("--grad")
    p.add_argument("--H", default="1,5,25")
    p.add_argument("--match", default="")
    p.add_argument("--only", default="")
    p.add_argument("--out")
    p.add_argument("--redo", action="store_true")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.free:
        free_test(a.free)
        return
    if a.grad:
        grad_test(a.grad, a.out, tuple(int(x) for x in a.H.split(",")))
        return
    from . import pool, validate
    if a.scene:
        patch()
        print(validate.line(validate.run_scene(a.scene, a.out)), flush=True)
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = list(reversed(scenes.names(a.stage)) if a.reverse else scenes.names(a.stage))
    order = [n for n in order if a.match in n and not (a.only and n not in a.only.split(","))]

    def work(n):
        f = out / f"{n}.json"
        if a.redo or not f.exists():
            lock = out / f"{n}.lock"
            if not pool.claim(lock):
                return None
            if not a.redo and f.exists():
                lock.unlink(missing_ok=True)
                return None
            try:
                pr = subprocess.run([sys.executable, "-m", "hoi.genesis_b", "--scene", n, "--out", str(out)],
                                    capture_output=True, text=True)
                (out / f"{n}.log").write_text(pr.stdout + "\n" + pr.stderr)
            finally:
                lock.unlink(missing_ok=True)
            if pr.returncode:
                return dict(scene=n, error=pr.stderr.strip().splitlines()[-3:])
        return json.loads(f.read_text())

    rows = []
    for n, r in pool.run_all(order, work, a.jobs):
        if r is None:
            continue
        rows.append(r)
        if "error" in r:
            print(f"{n:26s} ERROR  {r['error'][-1][:200] if r['error'] else ''}", flush=True)
        else:
            print(validate.line(r), flush=True)
    print(f"{len([r for r in rows if r.get('passed')])} of {len(rows)} scenes pass", flush=True)


if __name__ == "__main__":
    main()
