"""Other simulators behind the interface of hoi.engine.Engine, so that the same validation and gradient check run on
them: HOI_BACKEND=nabla (default) | mjx | mjx64 | mjwarp | dmjx, dmjx_cfd, dmjx_soft, dmjx_cfd_soft, dmjx_adaptive
(DiffMJX, in its own environment: hoi/dmjx.py).

  mjx     MuJoCo MJX (JAX), float32            forward and derivatives (forward mode: its solver loop has no reverse mode)
  mjx64   the same in float64
  mjwarp  MuJoCo Warp, float32                 forward only (its kernels are built without a backward pass)

HOI_PYLIB: a directory with the packages installed beside the main environment (pip install --target).
HOI_CHUNK: states per call (default 1024; 64-world rollouts are one call).
"""
import os
import sys

import mujoco
import numpy as np

from . import mjc


def name():
    return os.environ.get("HOI_BACKEND", "nabla")


def _pylib():
    p = os.environ.get("HOI_PYLIB")
    if p and p not in sys.path:
        sys.path.append(p)
        sub = os.path.join(p, "mujoco")
        if os.path.isdir(sub) and sub not in mujoco.__path__:
            mujoco.__path__.append(sub)   # mujoco.mjx lives in the mujoco package's namespace


def pair_table(m):
    """(ngeom, ngeom) int32: the contact pair of two geoms, npair where there is none."""
    L = np.full((m.ngeom, m.ngeom), m.npair, np.int32)
    for p in range(m.npair):
        a, b = int(m.pair_geom1[p]), int(m.pair_geom2[p])
        L[a, b] = L[b, a] = p
    return L


def make(m, substeps, **kw):
    b = name()
    if b in ("mjx", "mjx64"):
        return Mjx(m, substeps, x64=b == "mjx64")
    if b == "mjwarp":
        return MjWarp(m, substeps)
    if b.startswith("dmjx"):
        from .dmjx import Dmjx
        return Dmjx(m, substeps, b)
    raise ValueError(f"HOI_BACKEND={b}")


class _Base:
    chunk = int(os.environ.get("HOI_CHUNK", "1024"))

    def describe(self):
        return dict(engine=self.label)

    def diagnostics(self):
        return {}

    def one_step(self, qpos, qvel, warm, ctrl):
        N = len(qpos)
        C = min(self.chunk, N)
        outs = []
        for a in range(0, N, C):
            sl = [np.asarray(x[a:a + C]) for x in (qpos, qvel, warm, ctrl)]
            n = len(sl[0])
            if n < C:   # the last chunk, padded to the compiled size
                sl = [np.concatenate([x, np.repeat(x[-1:], C - n, 0)]) for x in sl]
            outs.append([np.asarray(x)[:n] for x in self._call(*sl)])
        q, v, w, n, fn, dist = [np.concatenate(x) for x in zip(*outs)]
        return dict(qpos=q.astype(np.float64), qvel=v.astype(np.float64), warm=w.astype(np.float64), ncon=n.astype(np.int32),
                    fn=fn.astype(np.float64), dist=dist.astype(np.float64))

    def rollout(self, qpos0, qvel0, ctrl):
        T, B, _ = ctrl.shape
        q, v = np.asarray(qpos0), np.asarray(qvel0)
        w = np.zeros((B, self.m.nv))
        Q, V, N, F, D = [q], [v], [], [], []
        for t in range(T):
            q, v, w, n, fn, dist = [np.asarray(x) for x in self._call(q, v, w, ctrl[t])]
            Q.append(q), V.append(v), N.append(n), F.append(fn), D.append(dist)
        st = lambda xs, dt: np.stack(xs).astype(dt)
        return dict(qpos=st(Q, np.float64), qvel=st(V, np.float64), ncon=st(N, np.int32), fn=st(F, np.float64),
                    dist=st(D, np.float64))


class Mjx(_Base):
    def __init__(self, m, substeps, x64=False):
        _pylib()
        import jax
        if x64:
            jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from mujoco import mjx
        self.m, self.substeps, self.jax, self.jnp = m, substeps, jax, jnp
        self.dt = jnp.float64 if x64 else jnp.float32
        self.label = f"mjx {mujoco.__version__} " + ("float64" if x64 else "float32")
        mx = mjx.put_model(m)
        L = jnp.asarray(pair_table(m))
        npair, ell = m.npair, m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC

        def state(q, v, w, u):
            d = mjx.make_data(mx)
            d = d.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=u)
            d, _ = jax.lax.scan(lambda d, _: (mjx.step(mx, d), None), d, None, length=substeps)
            return d

        def step(q, v, w, u):
            d = state(q, v, w, u)
            c = d._impl.contact
            pid = L[c.geom[:, 0], c.geom[:, 1]]
            act = (c.dist < 0) & (pid < npair)
            n = jax.ops.segment_sum(act.astype(jnp.int32), pid, npair + 1)[:npair]
            dist = jax.ops.segment_min(jnp.where(act, c.dist, jnp.inf), pid, npair + 1)[:npair]
            dist = jnp.where(n > 0, dist, 0.0)
            dims = np.asarray(c.dim)
            nrow = np.ones_like(dims) if ell else np.maximum(1, 2 * (dims - 1))   # each contact's own rows
            rows = int(nrow.max(initial=1))
            adr = jnp.asarray(np.asarray(c.efc_address))
            f = sum(jnp.where((adr >= 0) & (k < jnp.asarray(nrow)), d._impl.efc_force[jnp.clip(adr + k, 0, d._impl.efc_force.shape[0] - 1)], 0.0)
                    for k in range(rows))
            fn = jax.ops.segment_sum(jnp.where(act, f, 0.0), pid, npair + 1)[:npair]
            return d.qpos, d.qvel, d.qacc_warmstart, n, fn, dist

        self._step = jax.jit(jax.vmap(step))

        def out(q, v, w, u):
            d = state(q, v, w, u)
            return d.qpos, d.qvel

        def direc(q, v, w, u, gq, gv, dq, dv, du):
            z = lambda x: jnp.zeros_like(x)
            L_ = lambda tq, tv, tu: (lambda r: gq @ r[1][0] + gv @ r[1][1])(
                jax.jvp(lambda a, b, c: out(a, b, w, c), (q, v, u), (tq, tv, tu)))
            return out(q, v, w, u)[1], L_(dq, z(v), z(u)), L_(z(q), dv, z(u)), L_(z(q), z(v), du)

        self._direc = jax.jit(jax.vmap(direc))

        def roll(s, q, v, w, U, dd):
            def body(c, u):
                d = state(c[0], c[1], c[2], u + s * dd)
                return (d.qpos, d.qvel, d.qacc_warmstart), None
            return jax.lax.scan(body, (q, v, w), U)[0][0]

        self._rolljvp = jax.jit(jax.vmap(lambda s, q, v, w, U, dd: jax.jvp(lambda s_: roll(s_, q, v, w, U, dd), (s,),
                                                                           (jnp.ones_like(s),))))

    def _call(self, q, v, w, u):
        f = lambda x: self.jnp.asarray(np.asarray(x), self.dt)
        return self._step(f(q), f(v), f(w), f(u))

    def rollout_jvp(self, q, v, w, U, dd, s):
        """Per world: qpos after the H control steps U (H, B, nu) with every control shifted by s * dd, and its
        derivative with respect to s (forward mode)."""
        f = lambda x: self.jnp.asarray(np.asarray(x), self.dt)
        qT, dq = self._rolljvp(f(s), f(q), f(v), f(w), f(np.swapaxes(np.asarray(U), 0, 1)), f(dd))
        return np.asarray(qT, np.float64), np.asarray(dq, np.float64)

    def directional(self, q, v, w, u, gq, gv, dq, dv, du):
        """Per state: the next velocity and the derivative of gq . qpos1 + gv . qvel1 along dq (qpos coordinates), dv
        and du. Forward mode: MJX's solver is a while loop, which JAX cannot differentiate in reverse mode."""
        f = lambda x: self.jnp.asarray(np.asarray(x), self.dt)
        K, C = len(q), min(int(os.environ.get("HOI_GRAD_CHUNK", "64")), len(q))
        outs = []
        for a in range(0, K, C):
            sl = [np.asarray(x[a:a + C]) for x in (q, v, w, u, gq, gv, dq, dv, du)]
            n = len(sl[0])
            if n < C:
                sl = [np.concatenate([x, np.repeat(x[-1:], C - n, 0)]) for x in sl]
            outs.append([np.asarray(x, np.float64)[:n] for x in self._direc(*[f(x) for x in sl])])
        return [np.concatenate(x) for x in zip(*outs)]


class MjWarp(_Base):
    def __init__(self, m, substeps):
        _pylib()
        import warp as wp
        import mujoco_warp as mjw
        wp.config.quiet = True
        self.m, self.substeps, self.wp, self.mjw = m, substeps, wp, mjw
        self.label = f"mujoco_warp {getattr(mjw, '__version__', mujoco.__version__)} float32"
        self.mw = mjw.put_model(m)
        self.L = pair_table(m)
        self.data = {}
        self.ncon = int(os.environ["HOI_WARP_NCON"]) if os.environ.get("HOI_WARP_NCON") else None
        self.njmax = int(os.environ["HOI_WARP_NJMAX"]) if os.environ.get("HOI_WARP_NJMAX") else None
        self.overflow = 0

    def diagnostics(self):
        o, self.overflow = self.overflow, 0
        return dict(fwd_contact_overflow_worlds=o)

    def _call(self, q, v, w, u):
        wp, mjw, m = self.wp, self.mjw, self.m
        N = len(q)
        if N not in self.data:
            # buffers per world from the scene (the defaults are too small for the hands: NaN in every world); newer
            # mujoco_warp takes nconmax per world and naconmax for all worlds
            import inspect
            par = inspect.signature(mjw.make_data).parameters
            nc = self.ncon or 128
            kw = dict(nworld=N, nconmax=nc, njmax=self.njmax or 4 * nc)
            if "naconmax" in par:
                kw["naconmax"] = nc * N
            self.data[N] = mjw.make_data(m, **kw)
        d = self.data[N]
        mjw.reset_data(self.mw, d)
        for arr, x in ((d.qpos, q), (d.qvel, v), (d.qacc_warmstart, w), (d.ctrl, u)):
            wp.copy(arr, wp.array(np.ascontiguousarray(x, np.float32), dtype=wp.float32))
        for _ in range(self.substeps):
            mjw.step(self.mw, d)
        nac = int(d.nacon.numpy()[0])
        if nac >= d.contact.dist.shape[0]:
            self.overflow += 1
        geom = d.contact.geom.numpy()[:nac]
        wid = d.contact.worldid.numpy()[:nac]
        dist = d.contact.dist.numpy()[:nac]
        adr = d.contact.efc_address.numpy()[:nac]
        dim = d.contact.dim.numpy()[:nac]
        force = d.efc.force.numpy()
        pid = self.L[geom[:, 0], geom[:, 1]]
        ok = (pid < m.npair) & (geom[:, 0] >= 0)
        npair = m.npair
        n = np.zeros((N, npair), np.int32)
        fn = np.zeros((N, npair))
        dm = np.zeros((N, npair))
        np.add.at(n, (wid[ok], pid[ok]), 1)
        np.minimum.at(dm, (wid[ok], pid[ok]), dist[ok])
        rows = 1 if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else adr.shape[1]
        f = np.zeros(nac)
        for k in range(rows):
            use = ok & (adr[:, k] >= 0) & ((rows == 1) | (k < np.maximum(1, 2 * (dim - 1))))
            f[use] += force[wid[use], adr[use, k]]
        np.add.at(fn, (wid[ok], pid[ok]), f[ok])
        return d.qpos.numpy().copy(), d.qvel.numpy().copy(), d.qacc_warmstart.numpy().copy(), n, fn, dm
