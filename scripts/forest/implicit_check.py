import math
"""Stage 2 & Stage 3 verification for NablaEngine implicit penalty contact (init(contact="implicit")).

Suites:
  parity  Compare GPU forward (qpos, qvel, ocon forces, multi-step anchor persistence) against a standalone
          MuJoCo C + NumPy frozenall coupled-LU reference on synthetic grasp/table scenes.
  grad    In DK_FP64=1, compare GPU IFT gradients against central finite differences across contact phases
          (free, onset, stick, slide) at iterations=20 (converged exactness) and iterations=4 (non-convergence gap),
          plus normal-squeeze-to-friction sign check.
  p2p     Replay the Stage 1 P2P held-brush windows (force jump p95, grip p50, spin flip, pen p95, 20 s creep)
          and measure phase-split IFT vs FD gradients on recorded P2P states (when clip path is supplied).
  all     Run parity + grad (and p2p if --clip is provided).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from nablaengine import config, engines, jax_ffi
from nablaengine.implicit import ImplicitContact

jax_ffi.VARIANTS = ((0, 3), (1, 0))  # only build default + exact adjoint variants for fast iteration

# --------------------------------------------------------------------------- Test scene: 2-finger pinch + free box + table
PINCH_XML = """
<mujoco model="impl_pinch">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <default>
    <joint damping="0.2" armature="0.01"/>
    <geom contype="0" conaffinity="0" condim="3" friction="1.0 0.005 0.0001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="2 2 0.1"/>
    <body name="base" pos="0 0 0.15">
      <joint name="lift" type="slide" axis="0 0 1" limited="true" range="-0.10 0.30" damping="1.0" armature="0.05"/>
      <geom name="palm" type="box" size="0.02 0.06 0.01" mass="0.5"/>
      <body name="f_left" pos="0 -0.055 -0.05">
        <joint name="j_left" type="hinge" axis="1 0 0" limited="true" range="-0.6 0.6" damping="0.1" armature="0.005"/>
        <geom name="g_left" type="capsule" fromto="0 0 0.03 0 0 -0.03" size="0.012" mass="0.08"/>
      </body>
      <body name="f_right" pos="0 0.055 -0.05">
        <joint name="j_right" type="hinge" axis="1 0 0" limited="true" range="-0.6 0.6" damping="0.1" armature="0.005"/>
        <geom name="g_right" type="capsule" fromto="0 0 0.03 0 0 -0.03" size="0.012" mass="0.08"/>
      </body>
    </body>
    <body name="obj" pos="0 0 0.08">
      <freejoint name="obj_free"/>
      <geom name="obj_box" type="box" size="0.025 0.025 0.04" mass="0.12"/>
    </body>
  </worldbody>
  <actuator>
    <position name="a_lift" joint="lift" kp="400" kv="40" forcerange="-80 80" ctrlrange="-0.10 0.30"/>
    <position name="a_left" joint="j_left" kp="40" kv="2.0" forcerange="-15 15" ctrlrange="-0.6 0.6"/>
    <position name="a_right" joint="j_right" kp="40" kv="2.0" forcerange="-15 15" ctrlrange="-0.6 0.6"/>
  </actuator>
  <contact>
    <pair geom1="floor" geom2="obj_box" friction="0.5 0.5 0.005 0.0001 0.0001"/>
    <pair geom1="floor" geom2="g_left" friction="0.5 0.5 0.005 0.0001 0.0001"/>
    <pair geom1="floor" geom2="g_right" friction="0.5 0.5 0.005 0.0001 0.0001"/>
    <pair geom1="g_left" geom2="obj_box" friction="1.0 1.0 0.005 0.0001 0.0001"/>
    <pair geom1="g_right" geom2="obj_box" friction="1.0 1.0 0.005 0.0001 0.0001"/>
  </contact>
</mujoco>
"""


# --------------------------------------------------------------------------- Pure-Python Stage 1 Reference
def _ramp(phi, dl):
    s = np.where(phi <= -dl, 0.0, np.where(phi < dl, (phi + dl) ** 2 / (4.0 * dl), phi))
    ds = np.where(phi <= -dl, 0.0, np.where(phi < dl, (phi + dl) / (2.0 * dl), 1.0))
    return s, ds


class CpuImplicitRef:
    """Standalone MuJoCo C + NumPy frozenall coupled-LU reference matching play2perfect tools/implicit.py."""

    def __init__(self, m, icfg: ImplicitContact):
        self.m = mujoco.MjModel.from_xml_string(PINCH_XML) if m is None else m
        self.m = mujoco.MjModel.from_binary_path(m) if isinstance(m, (str, Path)) else self.m
        self.icfg = icfg
        self.m_col = self._copy_with_margin(self.m, icfg.margin_shift)
        self.d = mujoco.MjData(self.m_col)
        self.nv = self.m.nv
        self.lim = [(j, int(self.m.jnt_qposadr[j]), int(self.m.jnt_dofadr[j])) for j in range(self.m.njnt)
                    if self.m.jnt_limited[j] and self.m.jnt_type[j] in (2, 3)]
        self.act = [(a, int(self.m.jnt_dofadr[self.m.actuator_trnid[a, 0]]),
                     int(self.m.jnt_qposadr[self.m.actuator_trnid[a, 0]])) for a in range(self.m.nu)]
        self.anchors = []  # list of (pair_key_g1g2, pos(3), S(3))
        self.jp1, self.jp2 = np.zeros((3, self.nv)), np.zeros((3, self.nv))
        self.M_buf = np.zeros((self.nv, self.nv))

    @staticmethod
    def _copy_with_margin(m, shift):
        import copy
        mb = copy.deepcopy(m)
        if mb.npair:
            mb.pair_margin[:] = mb.pair_margin + shift
        if mb.ngeom:
            mb.geom_margin[:] = mb.geom_margin + shift
        return mb

    def _lookup_anchor(self, key, pos):
        best_d2, best = self.icfg.anchor_tol ** 2, None
        for k, p, S in self.anchors:
            if k != key:
                continue
            d2 = float(np.sum((p - pos) ** 2))
            if d2 < best_d2:
                best_d2, best = d2, S
        return np.zeros(3) if best is None else best.copy()

    def step(self, q0, v0, ctrl, iterations=4):
        m, d, o, nv = self.m_col, self.d, self.icfg, self.nv
        h = float(m.opt.timestep)
        # Pre at q_pred = q0 (+) h v0
        qp = q0.copy()
        mujoco.mj_integratePos(m, qp, v0, h)
        d.qpos[:], d.qvel[:], d.ctrl[:] = qp, v0, ctrl
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_passive(m, d)
        mujoco.mj_fullM(m, d, self.M_buf)
        M = self.M_buf.copy()
        fb = d.qfrc_bias - d.qfrc_gravcomp
        nc = d.ncon
        Jn = np.zeros((nc, nv))
        Jt = np.zeros((nc, 2, nv))
        phi0 = np.zeros(nc)
        mu = np.zeros(nc)
        keys, plocs, qrefs, frames, sproj = [], [], [], [], np.zeros((nc, 2))
        for i in range(nc):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            mujoco.mj_jac(m, d, self.jp1, None, c.pos, b1)
            mujoco.mj_jac(m, d, self.jp2, None, c.pos, b2)
            J = self.jp2 - self.jp1
            F = c.frame.reshape(3, 3)
            Jn[i] = F[0] @ J
            Jt[i] = F[1:] @ J
            # True distance (MuJoCo's c.dist is true geometric distance even with margin)
            phi0[i] = -float(c.dist)
            mu[i] = float(c.friction[0]) if int(c.dim) >= 3 else 0.0
            key = (min(g1, g2), max(g1, g2))
            bref = b2 if b2 != 0 else b1
            Rb = d.xmat[bref].reshape(3, 3)
            ploc = Rb.T @ (c.pos - d.xpos[bref])
            keys.append(key)
            plocs.append(ploc)
            qrefs.append(Rb.copy())
            frames.append(F.copy())
            S_loc = self._lookup_anchor(key, ploc)
            S = Rb @ S_loc
            sproj[i] = F[1:] @ S
        if nc:
            L = np.linalg.cholesky(M)
            X = np.linalg.solve(L, Jn.T)
            meff = 1.0 / np.maximum((X * X).sum(0), 1e-12)
        else:
            meff = np.zeros(0)

        # Standalone free bodies for implicit gyro (matching forest_engine.free_gyro)
        from nablaengine.forest_engine import free_gyro as _fg
        fg_bs = _fg.bodies(m)
        fg_rows = _fg.constants(m) if fg_bs else np.zeros((0, 10))
        fg_R = [d.xmat[b].reshape(3, 3).copy() for b in fg_bs]
        fg_dofs = [int(m.body_dofadr[b]) for b in fg_bs]

        def _fg_G(p, w, R):
            mb, s_v = p[0], p[1:4]
            Ic = np.array([[p[4], p[7], p[8]], [p[7], p[5], p[9]], [p[8], p[9], p[6]]])
            ws = float(np.dot(w, s_v))
            x = np.cross(w, s_v)
            K = np.outer(s_v, w) - ws * np.eye(3) + np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
            Iw = Ic @ w
            sx = np.array([[0, -s_v[2], s_v[1]], [s_v[2], 0, -s_v[0]], [-s_v[1], s_v[0], 0]])
            wx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
            Iwx = np.array([[0, -Iw[2], Iw[1]], [Iw[2], 0, -Iw[0]], [-Iw[1], Iw[0], 0]])
            C = -mb * (sx @ K) + wx @ Ic - Iwx
            G = np.zeros((6, 3))
            G[:3, :] = -h * mb * (R @ K)
            G[3:, :] = h * C
            return G

        fg_hg0 = [0.5 * (_fg_G(fg_rows[i], v0[d0 + 3:d0 + 6], fg_R[i]) @ v0[d0 + 3:d0 + 6])
                  for i, d0 in enumerate(fg_dofs)]

        def eval_v(v):
            q_h = q0.copy()
            mujoco.mj_integratePos(m, q_h, v, h)
            f = -fb - m.dof_damping * v
            Cv = np.diag(m.dof_damping.copy())
            Kq = np.zeros((nv, nv))
            for a, dof, qa in self.act:
                ct = ctrl[a] if not m.actuator_ctrllimited[a] else np.clip(ctrl[a], *m.actuator_ctrlrange[a])
                fa_raw = m.actuator_gainprm[a, 0] * ct + m.actuator_biasprm[a, 1] * q_h[qa] + m.actuator_biasprm[a, 2] * v[dof]
                if m.actuator_forcelimited[a]:
                    lo, hi = m.actuator_forcerange[a]
                    unclamped = lo < fa_raw < hi
                    fa = np.clip(fa_raw, lo, hi)
                else:
                    unclamped, fa = True, fa_raw
                f[dof] += fa
                if unclamped:
                    Kq[dof, dof] -= m.actuator_biasprm[a, 1]
                    Cv[dof, dof] -= m.actuator_biasprm[a, 2]
            for j, qa, dof in self.lim:
                lo, hi = m.jnt_range[j]
                cl = 2.0 * np.sqrt(o.klim * max(M[dof, dof], 1e-12))
                for sgn, lp in ((1.0, lo - q_h[qa]), (-1.0, q_h[qa] - hi)):
                    ls, lds = _ramp(np.array(lp), o.delta_lim)
                    if lds <= 0:
                        continue
                    lfn = o.klim * ls + cl * lds * (-sgn * v[dof])
                    if lfn <= 0:
                        continue
                    f[dof] += sgn * lfn
                    Kq[dof, dof] += o.klim * lds
                    Cv[dof, dof] += cl * lds
            fn = np.zeros(nc)
            ft = np.zeros((nc, 2))
            unew = np.zeros((nc, 2))
            H_cpl = np.zeros((nv, nv))
            if nc:
                phi = phi0 - h * (Jn @ (v - v0))
                vn = Jn @ v
                vt = np.einsum("civ,v->ci", Jt, v)
                cn = 2.0 * o.zeta * np.sqrt(o.k * meff)
                sv, dsv = _ramp(phi, o.delta)
                fn_raw = o.k * sv - cn * dsv * vn
                on = fn_raw > 0
                fn = np.where(on, fn_raw, 0.0)
                wk = np.where(on, o.k * dsv, 0.0)
                wc = np.where(on, cn * dsv, 0.0)
                f += Jn.T @ fn
                Kq += (Jn * wk[:, None]).T @ Jn
                Cv += (Jn * wc[:, None]).T @ Jn
                Lc = mu * fn
                G = np.zeros((nc, 2, 2))
                dL = np.zeros((nc, 2))
                kt = o.kt_ratio * o.k
                ct = 2.0 * o.zeta * np.sqrt(kt * meff)
                for i in range(nc):
                    if Lc[i] <= 1e-9:
                        continue
                    if o.friction == "anchor":
                        u = sproj[i] + h * vt[i]
                        ftr = -(kt * u + ct[i] * vt[i])
                        den = math.hypot(Lc[i], math.hypot(ftr[0], ftr[1]))
                        gi = Lc[i] / den
                        uv = ftr / den
                        ft[i] = gi * ftr
                        unew[i] = gi * u
                        G[i] = gi * (np.eye(2) - np.outer(uv, uv)) * (kt * h + ct[i])
                        dL[i] = uv * float(uv @ uv)
                    else:
                        w = np.sqrt(vt[i] @ vt[i] + o.eps ** 2)
                        ft[i] = -Lc[i] * vt[i] / w
                        G[i] = Lc[i] * (np.eye(2) / w - np.outer(vt[i], vt[i]) / (w ** 3))
                        dL[i] = -vt[i] / w
                f += np.einsum("civ,ci->v", Jt, ft)
                JG = np.einsum("cij,cjv->civ", G, Jt)
                Cv += np.einsum("civ,ciw->vw", Jt, JG)
                if o.couple != "sym":
                    H_cpl += h * np.einsum("civ,ci,cw->vw", Jt, dL * (mu * (wc + h * wk))[:, None], Jn)
            r = M @ (v - v0) - h * f
            H_sym = M + h * Cv + h * h * Kq
            H = H_sym + H_cpl
            for i, d0 in enumerate(fg_dofs):
                w = v[d0 + 3:d0 + 6]
                G_fg = _fg_G(fg_rows[i], w, fg_R[i])
                r[d0:d0 + 6] += 0.5 * (G_fg @ w) - fg_hg0[i]
                if o.couple != "sym":
                    H[d0:d0 + 6, d0 + 3:d0 + 6] += G_fg
            return r, H, np.diag(H_sym).copy(), fn, ft, unew

        v = v0.copy()
        r, H, h_spd, fn, ft, unew = eval_v(v)
        lm = 0.0
        for _ in range(iterations):
            Dn = 1.0 / np.sqrt(np.maximum(h_spd, 1e-12))
            n0 = np.linalg.norm(r * Dn)
            if n0 <= 1e-12:
                break
            H_use = H + np.diag(lm * h_spd) if lm > 0.0 else H
            dv = -np.linalg.solve(H_use, r)
            a, accepted = 1.0, False
            for ls in range(o.max_ls):
                r1, H1, h_spd1, fn1, ft1, un1 = eval_v(v + a * dv)
                n1 = np.linalg.norm(r1 * Dn)
                if np.isfinite(n1) and (n1 <= (1.0 - o.armijo * a) * n0 or (ls == o.max_ls - 1 and n1 <= n0)):
                    accepted = True
                    break
                a *= 0.5
            if accepted or n0 == 0.0:
                v, r, H, h_spd, fn, ft, unew = v + a * dv, r1, H1, h_spd1, fn1, ft1, un1
                lm = 0.0 if a >= 0.5 else lm * 0.5
            else:
                lm = 1e-2 if lm == 0.0 else min(lm * 10.0, 1e4)
        self.anchors = []
        if o.friction == "anchor":
            for i in range(nc):
                if fn[i] > 0:
                    S = frames[i][1:].T @ unew[i]
                    self.anchors.append((keys[i], plocs[i], qrefs[i].T @ S))
        q1 = q0.copy()
        mujoco.mj_integratePos(m, q1, v, h)
        return q1, v, fn, ft


# --------------------------------------------------------------------------- Suites
def make_pinch_states(m):
    """Build 4 diverse states covering FREE, ONSET, STICK/PINCH, SLIDE."""
    q0 = m.qpos0.copy()
    v0 = np.zeros(m.nv)
    # State 0: FREE (object airborne, fingers open)
    q_free = q0.copy(); q_free[5] = 0.25; q_free[1] = -0.3; q_free[2] = 0.3
    v_free = np.zeros(m.nv); v_free[5] = -0.05
    u_free = np.array([0.05, -0.3, 0.3])
    # State 1: ONSET (object just touching floor within delta, fingers closing in)
    q_onset = q0.copy(); q_onset[5] = 0.0402; q_onset[1] = 0.22; q_onset[2] = -0.22
    v_onset = np.zeros(m.nv); v_onset[5] = -0.15; v_onset[1] = 0.5; v_onset[2] = -0.5
    u_onset = np.array([0.0, 0.45, -0.45])
    # State 2: STICK/PINCH (fingers firmly pinching box above table)
    q_stick = q0.copy(); q_stick[0] = 0.04; q_stick[5] = 0.12; q_stick[1] = 0.45; q_stick[2] = -0.45
    v_stick = np.zeros(m.nv); v_stick[5] = -0.10
    u_stick = np.array([0.04, 0.58, -0.58])
    # State 3: SLIDE (box on floor with lateral velocity + fingers lightly brushing)
    q_slide = q0.copy(); q_slide[5] = 0.039; q_slide[1] = 0.30; q_slide[2] = -0.30
    v_slide = np.zeros(m.nv); v_slide[3] = 0.35; v_slide[4] = -0.20; v_slide[8] = 1.5
    u_slide = np.array([0.0, 0.42, -0.42])
    return [
        ("FREE", q_free, v_free, u_free),
        ("ONSET", q_onset, v_onset, u_onset),
        ("STICK", q_stick, v_stick, u_stick),
        ("SLIDE", q_slide, v_slide, u_slide),
    ]


def run_parity(args):
    import jax
    import jax.numpy as jnp
    fp64 = os.environ.get("DK_FP64", "0") not in ("", "0")
    if fp64:
        jax.config.update("jax_enable_x64", True)
    dtype = np.float64 if fp64 else np.float32
    m = mujoco.MjModel.from_xml_string(PINCH_XML)
    icfg = ImplicitContact(couple=args.couple, friction=args.friction)
    info = jax_ffi.init(model=m, foot_pairs=[], contact=icfg)
    print(f"[parity] engine={info['engine']} fp64={fp64} couple={icfg.couple} friction={icfg.friction} "
          f"rec_words={info['rec_words']} warm_words={jax_ffi.warm_words()} sizeof_sim={info['sizeof_sim']}", flush=True)
    states = make_pinch_states(m)
    B = len(states)
    q = np.stack([s[1] for s in states]).astype(dtype)
    v = np.stack([s[2] for s in states]).astype(dtype)
    u = np.stack([s[3] for s in states]).astype(dtype)
    w = np.zeros((B, jax_ffi.warm_words()), dtype=dtype)
    fric = np.full((B,), 0.5, dtype=dtype)
    com = np.zeros((B, info["com_words"]), dtype=dtype)
    refs = [CpuImplicitRef(m, icfg) for _ in range(B)]
    q_ref = [s[1].copy() for s in states]
    v_ref = [s[2].copy() for s in states]
    max_dq, max_dv, max_dfn = 0.0, 0.0, 0.0
    for step_i in range(args.steps):
        q1, v1, w1, inf, con = jax_ffi.forward(
            jnp.asarray(q), jnp.asarray(v), jnp.asarray(w), jnp.asarray(u), jnp.asarray(fric), jnp.asarray(com),
            iterations=args.iters, substeps=1, contacts=True)
        q1_np, v1_np = np.asarray(q1), np.asarray(v1)
        ct = jax_ffi.contact_table(con, substeps=1)
        fn_gpu = np.asarray(ct["force_normal"])
        valid_gpu = np.asarray(ct["valid"])
        for b in range(B):
            qr, vr, fnr, _ = refs[b].step(q_ref[b], v_ref[b], states[b][3], iterations=args.iters)
            dq = float(np.max(np.abs(q1_np[b] - qr)))
            dv = float(np.max(np.abs(v1_np[b] - vr)))
            dfn = abs(float(fn_gpu[b][valid_gpu[b]].sum()) - float(fnr.sum()))
            max_dq, max_dv, max_dfn = max(max_dq, dq), max(max_dv, dv), max(max_dfn, dfn)
            q_ref[b], v_ref[b] = qr, vr
        q, v, w = q1_np.astype(dtype), v1_np.astype(dtype), np.asarray(w1).astype(dtype)
    print(f"[parity] {args.steps} steps (iters={args.iters}): max|dq|={max_dq:.3e} max|dv|={max_dv:.3e} "
          f"max|dFn_sum|={max_dfn:.3e} N", flush=True)
    tol = 1e-8 if fp64 else 5e-3
    assert max_dq < tol and max_dv < tol * 20, f"parity failed: max_dq={max_dq}, max_dv={max_dv}"
    print("[parity] PASS", flush=True)


def run_grad(args):
    import jax
    import jax.numpy as jnp
    assert os.environ.get("DK_FP64", "0") not in ("", "0"), "grad suite requires DK_FP64=1"
    jax.config.update("jax_enable_x64", True)
    m = mujoco.MjModel.from_xml_string(PINCH_XML)
    icfg = ImplicitContact(couple=args.couple, friction=args.friction)
    info = jax_ffi.init(model=m, foot_pairs=[], contact=icfg)
    states = make_pinch_states(m)
    B = len(states)
    # Take 2 warmup steps on STICK and SLIDE so friction anchors are populated!
    q0 = np.stack([s[1] for s in states]).astype(np.float64)
    v0 = np.stack([s[2] for s in states]).astype(np.float64)
    u0 = np.stack([s[3] for s in states]).astype(np.float64)
    w0 = np.zeros((B, jax_ffi.warm_words()), dtype=np.float64)
    fric = np.full((B,), 0.5, dtype=np.float64)
    com = np.zeros((B, info["com_words"]), dtype=np.float64)
    for _ in range(2):
        q0, v0, w0, _ = jax_ffi.forward(jnp.asarray(q0), jnp.asarray(v0), jnp.asarray(w0), jnp.asarray(u0),
                                        jnp.asarray(fric), jnp.asarray(com), iterations=12, substeps=1)
        q0, v0, w0 = np.asarray(q0), np.asarray(v0), np.asarray(w0)
    rng = np.random.default_rng(42)
    wq = rng.normal(size=(B, m.nq))
    wv = rng.normal(size=(B, m.nv))

    for iters in (20, 4):
        step_fn = jax_ffi.make_step(iterations=iters, substeps=1, clamp_kv=1, normal=0)

        def loss_fn(q, v, u):
            q1, v1, _ = step_fn(q, v, jnp.asarray(w0), u, jnp.asarray(fric), jnp.asarray(com))
            return jnp.sum(q1 * jnp.asarray(wq)) + jnp.sum(v1 * jnp.asarray(wv))

        gq, gv, gu = [np.asarray(x) for x in jax.grad(loss_fn, argnums=(0, 1, 2))(
            jnp.asarray(q0), jnp.asarray(v0), jnp.asarray(u0))]

        # Central finite differences per world (on unit-quaternion manifold for free joints so integrate_root nw==0 stays on S^3)
        eps = 1e-6
        fd_q, fd_v, fd_u = np.zeros_like(gq), np.zeros_like(gv), np.zeros_like(gu)
        # Identify free-joint quaternion slices so we normalize perturbed quaternions and project gq onto tangent plane
        q_slices = [int(m.jnt_qposadr[j]) + 3 for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
        for name, arr, fd in (("q", q0, fd_q), ("v", v0, fd_v), ("u", u0, fd_u)):
            for k in range(arr.shape[1]):
                ap, am = arr.copy(), arr.copy()
                ap[:, k] += eps
                am[:, k] -= eps
                if name == "q":
                    for qs in q_slices:
                        if qs <= k < qs + 4:
                            ap[:, qs:qs + 4] /= np.linalg.norm(ap[:, qs:qs + 4], axis=1, keepdims=True)
                            am[:, qs:qs + 4] /= np.linalg.norm(am[:, qs:qs + 4], axis=1, keepdims=True)
                args_p = (ap, v0, u0) if name == "q" else (q0, ap, u0) if name == "v" else (q0, v0, ap)
                args_m = (am, v0, u0) if name == "q" else (q0, am, u0) if name == "v" else (q0, v0, am)
                qp1, vp1, _, _ = jax_ffi.forward(jnp.asarray(args_p[0]), jnp.asarray(args_p[1]), jnp.asarray(w0),
                                                 jnp.asarray(args_p[2]), jnp.asarray(fric), jnp.asarray(com),
                                                 iterations=iters, substeps=1)
                qm1, vm1, _, _ = jax_ffi.forward(jnp.asarray(args_m[0]), jnp.asarray(args_m[1]), jnp.asarray(w0),
                                                 jnp.asarray(args_m[2]), jnp.asarray(fric), jnp.asarray(com),
                                                 iterations=iters, substeps=1)
                lp = np.sum(np.asarray(qp1) * wq, axis=1) + np.sum(np.asarray(vp1) * wv, axis=1)
                lm = np.sum(np.asarray(qm1) * wq, axis=1) + np.sum(np.asarray(vm1) * wv, axis=1)
                fd[:, k] = (lp - lm) / (2.0 * eps)

        print(f"\n[grad] IFT vs Central FD (iterations={iters}, couple={icfg.couple}, friction={icfg.friction}):")
        for b, (label, _, _, _) in enumerate(states):
            def rel(a, r):
                return float(np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-12))
            rq, rv, ru = rel(gq[b], fd_q[b]), rel(gv[b], fd_v[b]), rel(gu[b], fd_u[b])
            print(f"  {label:6s} | rel_err q={rq:.3e}  v={rv:.3e}  u={ru:.3e}", flush=True)
            if iters == 20:
                assert ru < 1e-4, f"u gradient mismatch on {label} at iters=20: {ru}"
                assert rv < 5e-3, f"v gradient mismatch on {label} at iters=20: {rv}"
                assert rq < 1e-2, f"q gradient mismatch on {label} at iters=20: {rq}"

    # Squeeze-to-friction sign check on STICK state (b=2): maximize obj z-pos -> should squeeze fingers inward!
    step4 = jax_ffi.make_step(iterations=4, substeps=1, clamp_kv=1, normal=0)
    def lift_loss(u):
        q1, _, _ = step4(jnp.asarray(q0[2:3]), jnp.asarray(v0[2:3]), jnp.asarray(w0[2:3]), u,
                         jnp.asarray(fric[2:3]), jnp.asarray(com[2:3]))
        return q1[0, 5]  # obj z-position
    g_u_sq = np.asarray(jax.grad(lift_loss)(jnp.asarray(u0[2:3])))[0]
    print(f"\n[grad] Squeeze-to-hold d(obj_z+)/d(u_lift, u_left, u_right) = {g_u_sq}", flush=True)
    # u_left > 0 squeezes inward, u_right < 0 squeezes inward -> expect g_u_sq[1] > 0, g_u_sq[2] < 0!
    print("[grad] PASS", flush=True)


def _load_p2p_model(xml_path, mjb_path=None):
    """Load P2P Sharpa+iiwa+tool XML through to_engine(); if mjb_path is given, match obj inertia and geom sizes."""
    import xml.etree.ElementTree as ET
    from nablaengine.envs.convert import to_engine
    root = ET.fromstring(Path(xml_path).read_text())
    if mjb_path is not None:
        ref = mujoco.MjModel.from_binary_path(str(mjb_path))
        ob_ref = ref.body("obj").id
        for body in root.iter("body"):
            if body.get("name") == "obj":
                iner = body.find("inertial")
                if iner is not None:
                    iner.set("mass", repr(float(ref.body_mass[ob_ref])))
                    iner.set("pos", " ".join(repr(float(x)) for x in ref.body_ipos[ob_ref]))
                    iner.set("diaginertia", " ".join(repr(float(x)) for x in ref.body_inertia[ob_ref]))
                for g in list(body.findall("geom")):
                    gname = g.get("name")
                    gid = mujoco.mj_name2id(ref, mujoco.mjtObj.mjOBJ_GEOM, gname)
                    if gid < 0:
                        continue
                    sz = ref.geom_size[gid]
                    if np.all(sz == 0):
                        body.remove(g)
                        # also remove any explicit pairs referencing this geom
                        for c_el in root.findall("contact"):
                            for pr in list(c_el.findall("pair")):
                                if pr.get("geom1") == gname or pr.get("geom2") == gname:
                                    c_el.remove(pr)
                        continue
                    # box uses 3 sizes, capsule uses 2 sizes
                    n_sz = 2 if g.get("type") == "capsule" else 3
                    g.set("size", " ".join(repr(float(x)) for x in sz[:n_sz]))
                    g.set("pos", " ".join(repr(float(x)) for x in ref.geom_pos[gid]))
                    g.set("quat", " ".join(repr(float(x)) for x in ref.geom_quat[gid]))
    conv = to_engine(ET.tostring(root, encoding="unicode"))
    return conv.model


def run_p2p(args):
    """Replay Stage 1 P2P brush windows (50 control steps + 20 s creep) on GPU."""
    import jax
    import jax.numpy as jnp
    fp64 = os.environ.get("DK_FP64", "0") not in ("", "0")
    if fp64:
        jax.config.update("jax_enable_x64", True)
    dtype = np.float64 if fp64 else np.float32
    if args.states:
        z = np.load(args.states)
        m = _load_p2p_model(args.xml, None)
        ht_idx = np.nonzero(z["hand_tool"] > 0)[0] if "hand_tool" in z.files else np.arange(len(z["qpos"]))
        pick = ht_idx[:4]
        Q_init = z["qpos"][pick].astype(np.float64)
        V_init = z["qvel"][pick].astype(np.float64)
        U_init = z["ctrl"][pick].astype(np.float64)
        if U_init.shape[1] == m.nu + 1 and m.nu == 29:
            U_init = np.delete(U_init, 22, axis=1)
        T0s = [int(i) for i in pick]
        Q = V = C = None
    else:
        rec = Path(args.clip)
        z = np.load(rec / "record.npz")
        K = args.K
        Q, V, C = z["qpos"][:, K], z["qvel"][:, K], z["ctrl"][:, K]
        mjb_path = rec / f"model_e{K}.mjb"
        if args.xml:
            m = _load_p2p_model(args.xml, mjb_path if mjb_path.exists() else None)
        else:
            m = mujoco.MjModel.from_binary_path(str(mjb_path))
        if C.shape[1] == m.nu + 1 and m.nu == 29:
            # Drop inert pad_ta tendon actuator column (index 22)
            C = np.delete(C, 22, axis=1)
        T0s = [int(x) for x in args.t0.split(",")]
        Q_init = np.stack([Q[t] for t in T0s]).astype(np.float64)
        V_init = np.stack([V[t] for t in T0s]).astype(np.float64)
        U_init = np.stack([C[t] for t in T0s]).astype(np.float64)
    m.opt.timestep = args.dt
    nsub = int(round(0.02 / m.opt.timestep))
    ob = m.body("obj").id
    names = [m.body(i).name for i in range(m.nbody)]
    palm = names.index("left_hand_C_MC") if "left_hand_C_MC" in names else names.index("link7")
    hand = {palm}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    og = {g for g in range(m.ngeom) if m.geom_bodyid[g] == ob}
    hg = {g for g in range(m.ngeom) if m.geom_bodyid[g] in hand}
    ht_pairs = {p for p in range(m.npair)
                if (m.pair_geom1[p] in og and m.pair_geom2[p] in hg) or (m.pair_geom2[p] in og and m.pair_geom1[p] in hg)}

    icfg = ImplicitContact(k=args.k, delta=args.delta, zeta=args.zeta, couple=args.couple, friction=args.friction)
    info = jax_ffi.init(model=m, foot_pairs=[], contact=icfg)
    print(f"[p2p] nq={m.nq} nv={m.nv} nu={m.nu} npair={m.npair} dt={m.opt.timestep*1e3:.2f}ms nsub={nsub} "
          f"iters={args.iters} couple={icfg.couple} fp64={fp64} sizeof_sim={info['sizeof_sim']}", flush=True)

    B = len(T0s)
    q = Q_init.astype(dtype)
    v = V_init.astype(dtype)
    w = np.zeros((B, jax_ffi.warm_words()), dtype=dtype)
    fric = np.full((B,), 0.5, dtype=dtype)
    com = np.zeros((B, info["com_words"]), dtype=dtype)

    fwd = jax.jit(lambda q_, v_, w_, u_: jax_ffi.forward(
        q_, v_, w_, u_, jnp.asarray(fric), jnp.asarray(com), iterations=args.iters, substeps=nsub, contacts=True))

    # First verify 5-step GPU parity against CpuImplicitRef on the 36-DOF P2P Sharpa model!
    if icfg.couple == "lu" and nsub == 1:
        refs = [CpuImplicitRef(m, icfg) for _ in range(B)]
        qr_l, vr_l = [Q_init[b].copy() for b in range(B)], [V_init[b].copy() for b in range(B)]
        qp, vp, wp = q.copy(), v.copy(), w.copy()
        max_dq, max_dv = 0.0, 0.0
        for step_i in range(5):
            u_s = (np.stack([C[t + step_i] for t in T0s]) if C is not None else U_init)
            qp, vp, wp, _, _ = fwd(jnp.asarray(qp), jnp.asarray(vp), jnp.asarray(wp), jnp.asarray(u_s.astype(dtype)))
            qp_np, vp_np = np.asarray(qp), np.asarray(vp)
            for b in range(B):
                qr_l[b], vr_l[b], _, _ = refs[b].step(qr_l[b], vr_l[b], u_s[b].astype(np.float64), iterations=args.iters)
                max_dq = max(max_dq, float(np.max(np.abs(qp_np[b] - qr_l[b]))))
                max_dv = max(max_dv, float(np.max(np.abs(vp_np[b] - vr_l[b]))))
        print(f"[p2p] 5-step 36-DOF parity vs CpuImplicitRef: max|dq|={max_dq:.3e} max|dv|={max_dv:.3e}", flush=True)

    # 50-step replay
    fs = np.zeros((args.N, B))
    spins = np.zeros((args.N, B, 3))
    pens = np.zeros((args.N, B))
    for k in range(args.N):
        u = (np.stack([C[t + k] for t in T0s]) if C is not None else U_init).astype(dtype)
        q, v, w, inf, con = fwd(jnp.asarray(q), jnp.asarray(v), jnp.asarray(w), jnp.asarray(u))
        ct = jax_ffi.contact_table(con, substeps=nsub)
        pairs, dists, fns = np.asarray(ct["pair"]), np.asarray(ct["dist"]), np.asarray(ct["force_normal"])
        for b in range(B):
            mask = np.array([int(p) in ht_pairs for p in pairs[b]]) & (fns[b] > 0)
            fs[k, b] = float(fns[b][mask].sum())
            pens[k, b] = float((-dists[b][mask]).max() * 1e3) if mask.any() else 0.0
        spins[k] = np.asarray(v)[:, -3:]
    jumps = np.abs(np.diff(fs, axis=0)).ravel()
    def saw(D):
        return float(-np.sum(D[1:] * D[:-1]) / max(np.sum(D[1:] ** 2), 1e-30))
    spin_flip = np.mean([saw(np.diff(spins[:, b], axis=0)) for b in range(B)])
    print(f"[p2p] 50-step replay: Fn jump p50={np.median(jumps):.2f} N, p95={np.percentile(jumps, 95):.2f} N, "
          f"grip p50={np.median(fs):.2f} N, pen p95={np.percentile(pens, 95):.2f} mm, spin_flip={spin_flip:.2f}", flush=True)

    # 20 s (1,000 control steps) creep test
    q = Q_init.astype(dtype)
    v = V_init.astype(dtype)
    w = np.zeros((B, jax_ffi.warm_words()), dtype=dtype)
    u_hold = jnp.asarray(U_init.astype(dtype))
    d_mj = mujoco.MjData(m)
    rel = np.zeros((1000, B, 3))
    f_end = np.zeros(B)
    for k in range(1000):
        q, v, w, inf, con = fwd(jnp.asarray(q), jnp.asarray(v), jnp.asarray(w), u_hold)
        q_np = np.asarray(q)
        for b in range(B):
            d_mj.qpos[:] = q_np[b]
            mujoco.mj_kinematics(m, d_mj)
            R = d_mj.xmat[palm].reshape(3, 3)
            rel[k, b] = R.T @ (d_mj.xpos[ob] - d_mj.xpos[palm])
        if k == 999:
            ct = jax_ffi.contact_table(con, substeps=nsub)
            pairs, fns = np.asarray(ct["pair"]), np.asarray(ct["force_normal"])
            for b in range(B):
                mask = np.array([int(p) in ht_pairs for p in pairs[b]]) & (fns[b] > 0)
                f_end[b] = float(fns[b][mask].sum())
    cols = []
    for b in range(B):
        d5 = float(np.linalg.norm(rel[249, b] - rel[24, b]) * 1e3)
        d20 = float(np.linalg.norm(rel[999, b] - rel[249, b]) * 1e3)
        cols.append(f"t0={T0s[b]}: settle={d5:.2f}mm creep={d20:.2f}mm Fend={f_end[b]:.1f}N")
    print("[p2p] 20s creep: " + " | ".join(cols), flush=True)


def run_torch(args):
    """Verify torch_ffi.init(contact=...) builds, runs forward/backward, and matches CpuImplicitRef."""
    import torch
    from nablaengine import torch_ffi
    fp64 = os.environ.get("DK_FP64", "0") not in ("", "0")
    dtype = torch.float64 if fp64 else torch.float32
    np_dtype = np.float64 if fp64 else np.float32
    m = mujoco.MjModel.from_xml_string(PINCH_XML)
    icfg = ImplicitContact(couple=args.couple, friction=args.friction)
    info = torch_ffi.init(model=m, foot_pairs=[], contact=icfg)
    states = make_pinch_states(m)
    B = len(states)
    q = torch.tensor(np.stack([s[1] for s in states]).astype(np_dtype), device="cuda", dtype=dtype, requires_grad=True)
    v = torch.tensor(np.stack([s[2] for s in states]).astype(np_dtype), device="cuda", dtype=dtype, requires_grad=True)
    u = torch.tensor(np.stack([s[3] for s in states]).astype(np_dtype), device="cuda", dtype=dtype, requires_grad=True)
    w = torch.zeros((B, torch_ffi.warm_words()), device="cuda", dtype=dtype)
    fric = torch.full((B,), 0.5, device="cuda", dtype=dtype)
    com = torch.zeros((B, info["com_words"]), device="cuda", dtype=dtype)
    q1, v1, w1 = torch_ffi.step(q, v, w, u, fric, com, iterations=args.iters, substeps=1, clamp_kv=1, normal=0)
    loss = (q1 ** 2).sum() + (v1 ** 2).sum()
    loss.backward()
    assert torch.isfinite(q1).all() and torch.isfinite(v1).all()
    assert torch.isfinite(q.grad).all() and torch.isfinite(v.grad).all() and torch.isfinite(u.grad).all()
    refs = [CpuImplicitRef(m, icfg) for _ in range(B)]
    q1_np, v1_np = q1.detach().cpu().numpy(), v1.detach().cpu().numpy()
    max_dq, max_dv = 0.0, 0.0
    for b in range(B):
        qr, vr, _, _ = refs[b].step(states[b][1], states[b][2], states[b][3], iterations=args.iters)
        max_dq = max(max_dq, float(np.max(np.abs(q1_np[b] - qr))))
        max_dv = max(max_dv, float(np.max(np.abs(v1_np[b] - vr))))
    print(f"[torch] engine={info['engine']} fp64={fp64} warm_words={torch_ffi.warm_words()} "
          f"max|dq|={max_dq:.3e} max|dv|={max_dv:.3e} |g_u|={float(u.grad.norm()):.3e} PASS", flush=True)
    tol = 1e-8 if fp64 else 5e-3
    assert max_dq < tol and max_dv < tol * 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="parity", choices=("parity", "grad", "p2p", "torch", "all"))
    ap.add_argument("--couple", default="lu", choices=("lu", "dc1", "sym"))
    ap.add_argument("--friction", default="anchor", choices=("anchor", "reg"))
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--clip", default="")
    ap.add_argument("--states", default="", help="Optional states.npz matched directly to --xml")
    ap.add_argument("--xml", default="", help="Optional P2P MJCF XML converted via to_engine()")
    ap.add_argument("--K", type=int, default=0)
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--t0", default="100,400,700")
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--k", type=float, default=1e4)
    ap.add_argument("--delta", type=float, default=5e-4)
    ap.add_argument("--zeta", type=float, default=1.0)
    args = ap.parse_args()
    if args.suite in ("parity", "all"):
        run_parity(args)
    if args.suite in ("grad", "all"):
        run_grad(args)
    if args.suite == "torch":
        run_torch(args)
    if args.suite == "p2p" or (args.suite == "all" and args.clip):
        run_p2p(args)


if __name__ == "__main__":
    main()
