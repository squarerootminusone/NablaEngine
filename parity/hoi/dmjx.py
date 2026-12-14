"""DiffMJX (Paulus et al., ICLR 2026: github.com/martius-lab/diffmjx) behind the backend interface of hoi.backends.

It runs in its own environment (clariden/env_dmjx.sh): MuJoCo 3.3.1, the MJX fork martius-lab/mujoco@diffmjx,
mjx_diffrax and softjax. The reference "MuJoCo C" of every check in that environment is therefore MuJoCo 3.3.1.

  HOI_BACKEND=dmjx            the fork with all its options off (stock MJX 3.3.1)
              dmjx_cfd        contacts from distance: the constraint rows of a contact closer than the width get a
                              small impedance in a second forward pass that only the derivative sees (straight-through)
              dmjx_soft       smoothed collision detection (softjax); changes the forward too
              dmjx_cfd_soft   both
              dmjx_cfd1cm     contacts from distance with a width of 1 cm in place of the repository's 10 cm
              dmjx_adaptive   mjx_diffrax: Tsit5 with a PID step controller over each timestep (reverse mode only)
A name ending in _f32 runs in float32 (also HOI_DMJX_X64=0); the default is float64.

Option values are those of the repository's experiments: cfd_solimp from 03_billiard/config.yaml, softjax_mode and
col_softness from 02_tossobjects/method/diffrax_soft.yaml. HOI_CFD_SOLIMP="d0,dwidth,width,midpoint,power" and
HOI_COL_SOFTNESS override them. HOI_DMJX_X64=0: float32 (default float64). HOI_DMJX_SCAN=1: the solver loops as scans
(needed for reverse mode only; the checks here use forward mode, where the stock while loops work).
"""
import os

import mujoco
import numpy as np

from .backends import _Base, pair_table

CFD_SOLIMP = (0.0, 0.01, 0.1, 1.0, 2.0)
SOFT_MODE, SOFTNESS = "smooth", 0.1
VARIANTS = dict(dmjx=(False, False), dmjx_cfd=(True, False), dmjx_soft=(False, True), dmjx_cfd_soft=(True, True),
                dmjx_cfd1cm=(True, False), dmjx_adaptive=(False, False))


def options(variant):
    cfd, soft = VARIANTS[variant]
    solimp = (0.0, 0.01, 0.01, 1.0, 2.0) if variant == "dmjx_cfd1cm" else CFD_SOLIMP
    if os.environ.get("HOI_CFD_SOLIMP"):
        solimp = tuple(float(x) for x in os.environ["HOI_CFD_SOLIMP"].split(","))
    return dict(cfd_enable=cfd, cfd_solimp=solimp, col_soft_enable=soft, softjax_mode=SOFT_MODE if soft else "hard",
                col_softness=float(os.environ.get("HOI_COL_SOFTNESS", SOFTNESS)),
                scan_loop=os.environ.get("HOI_DMJX_SCAN", "0") not in ("", "0") or variant == "dmjx_adaptive")


class Dmjx(_Base):
    def __init__(self, m, substeps, variant="dmjx"):
        import jax
        x64 = os.environ.get("HOI_DMJX_X64", "1") not in ("", "0") and not variant.endswith("_f32")
        name, variant = variant, variant[:-4] if variant.endswith("_f32") else variant
        if x64:
            jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        from mujoco import mjx
        self.m, self.substeps, self.jax, self.jnp, self.variant = m, substeps, jax, jnp, variant
        self.dt = jnp.float64 if x64 else jnp.float32
        self.opts = options(variant)
        self.label = f"diffmjx {name} (mjx fork, mujoco {mujoco.__version__}) " + ("float64" if x64 else "float32")
        mx = mjx.put_model(m)
        o = dict(self.opts)
        o["cfd_solimp"] = jnp.asarray(o["cfd_solimp"], self.dt)
        mx = mx.tree_replace({f"opt.{k}": v for k, v in o.items()})
        adaptive = variant == "dmjx_adaptive"
        if adaptive:
            import mjx_diffrax
            if mx.mesh_convex == ():
                mx = mx.replace(mesh_convex=None)
            tol = float(os.environ.get("HOI_DIFFRAX_TOL", "1e-6"))   # 03_billiard/config.yaml: 1e-6
            self.cfg = dict(solver="Tsit5", stepsize_controller="PID", pid_atol=tol, pid_rtol=tol,
                            max_ode_steps=int(os.environ.get("HOI_DIFFRAX_STEPS", "4096")),
                            exact_quat_integration=True, adjoint="RecursiveCheckpoint", recursive_ncheckpoints=None)
            cfg = mjx_diffrax.DiffraxConfig(**self.cfg)

            def many(d, ctrls):   # one adaptive solve over len(ctrls) timesteps (controls interpolated linearly)
                return mjx_diffrax.multistep(mx, d.replace(ctrl=ctrls[0]), nsteps=ctrls.shape[0], cfg=cfg, ctrls=ctrls)[0]
        else:
            stepf = lambda d: mjx.step(mx, d)
        d0 = mjx.make_data(mx)
        dim, adr = np.asarray(d0.contact.dim), np.asarray(d0.contact.efc_address)
        L = jnp.asarray(pair_table(m))
        npair, ell = m.npair, m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        rows = np.ones_like(dim) if ell else np.maximum(2 * (dim - 1), 1)

        def state(q, v, w, u):
            d = mjx.make_data(mx)
            d = d.replace(qpos=q, qvel=v, qacc_warmstart=w, ctrl=u)
            if adaptive:
                return many(d, jnp.tile(u[None], (substeps, 1)))
            d, _ = jax.lax.scan(lambda d, _: (stepf(d), None), d, None, length=substeps)
            return d

        def step(q, v, w, u):
            d = state(q, v, w, u)
            c = d.contact
            if c.dist.shape[0] == 0:
                z = jnp.zeros((npair,), self.dt)
                return d.qpos, d.qvel, d.qacc_warmstart, jnp.zeros((npair,), jnp.int32), z, z
            pid = L[c.geom[:, 0], c.geom[:, 1]]
            act = (c.dist < 0) & (pid < npair)
            n = jax.ops.segment_sum(act.astype(jnp.int32), pid, npair + 1)[:npair]
            dist = jax.ops.segment_min(jnp.where(act, c.dist, 0.0), pid, npair + 1)[:npair]
            dist = jnp.where(n > 0, dist, 0.0)
            ne = d.efc_force.shape[0]
            f = sum(jnp.where((adr >= 0) & (k < rows), d.efc_force[np.clip(adr + k, 0, max(ne - 1, 0))], 0.0)
                    for k in range(int(rows.max(initial=1)))) if ne else jnp.zeros(c.dist.shape, self.dt)
            fn = jax.ops.segment_sum(jnp.where(act, f, 0.0), pid, npair + 1)[:npair]
            return d.qpos, d.qvel, d.qacc_warmstart, n, fn, dist

        self._step = jax.jit(jax.vmap(step))

        def out(q, v, w, u):
            d = state(q, v, w, u)
            return d.qpos, d.qvel

        def direc(q, v, w, u, gq, gv, dq, dv, du):
            z = lambda x: jnp.zeros_like(x)
            if adaptive:   # reverse mode (diffrax's adjoint has no forward mode)
                (q1, v1), pull = jax.vjp(lambda a, b, c: out(a, b, w, c), q, v, u)
                bq, bv, bu = pull((gq, gv))
                return v1, bq @ dq, bv @ dv, bu @ du
            L_ = lambda tq, tv, tu: (lambda r: gq @ r[1][0] + gv @ r[1][1])(
                jax.jvp(lambda a, b, c: out(a, b, w, c), (q, v, u), (tq, tv, tu)))
            return out(q, v, w, u)[1], L_(dq, z(v), z(u)), L_(z(q), dv, z(u)), L_(z(q), z(v), du)

        self._direc = jax.jit(jax.vmap(direc))

        def roll(s, q, v, w, U, dd):
            def body(c, u):
                d = state(c[0], c[1], c[2], u + s * dd)
                return (d.qpos, d.qvel, d.qacc_warmstart), None
            if adaptive:   # one solve over the whole window: a solve per control step multiplies the compile time
                d = mjx.make_data(mx).replace(qpos=q, qvel=v, qacc_warmstart=w)
                return many(d, jnp.repeat(U + s * dd, substeps, axis=0)).qpos
            return jax.lax.scan(body, (q, v, w), U)[0][0]

        if adaptive:   # one reverse pass per output of interest is too many: the caller gives the output weights
            self._rollgrad = jax.jit(jax.vmap(lambda s, q, v, w, U, dd, g: jax.value_and_grad(
                lambda s_: (lambda qT: (g @ qT, qT))(roll(s_, q, v, w, U, dd)), has_aux=True)(s)))
        self._rolljvp = jax.jit(jax.vmap(lambda s, q, v, w, U, dd: jax.jvp(lambda s_: roll(s_, q, v, w, U, dd), (s,),
                                                                           (jnp.ones_like(s),))))

    def describe(self):
        return dict(engine=self.label, variant=self.variant, mujoco=mujoco.__version__, options=self.opts,
                    diffrax=getattr(self, "cfg", None))

    def _call(self, q, v, w, u):
        f = lambda x: self.jnp.asarray(np.asarray(x), self.dt)
        return self._step(f(q), f(v), f(w), f(u))

    def directional(self, q, v, w, u, gq, gv, dq, dv, du):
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

    def rollout_jvp(self, q, v, w, U, dd, s, g=None):
        """Per world: qpos after the H control steps U (H, B, nu) with every control shifted by s * dd, and its
        derivative with respect to s. dmjx_adaptive has reverse mode only: there g (B, nq) weights the output and the
        second result is g * (d(g . qpos)/ds) / |g|^2, whose product with g is the derivative."""
        f = lambda x: self.jnp.asarray(np.asarray(x), self.dt)
        Ub = f(np.swapaxes(np.asarray(U), 0, 1))
        if self.variant == "dmjx_adaptive":
            (_, qT), gr = self._rollgrad(f(s), f(q), f(v), f(w), Ub, f(dd), f(g))
            gr = np.asarray(gr, np.float64)
            return np.asarray(qT, np.float64), g * (gr / (g * g).sum(-1))[:, None]
        qT, dq = self._rolljvp(f(s), f(q), f(v), f(w), Ub, f(dd))
        return np.asarray(qT, np.float64), np.asarray(dq, np.float64)
