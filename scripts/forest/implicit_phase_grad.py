"""Stage 3 contact-phase-split gradient check for NablaEngine implicit penalty contact (DK_FP64=1).

Implements the Stage 3 recommendation from the implicit-contact plan (modeled on play2perfect's contactfid.py):
  - Evaluates recorded P2P Sharpa + iiwa14 + tool states (from states.npz and/or record.npz) in float64.
  - Classifies each state into hand-tool contact phases:
      FREE      no hand-tool contact within +delta + dm
      APPROACH  hand-tool contact within +delta + dm but zero normal force (just outside ramp)
      ONSET     at least one active hand-tool contact inside the C1 ramp band |phi| < delta
      STICK     active hand-tool contacts below ramp, max tangential slip ratio |f_t| / (mu f_n) < 0.85
      SLIDE     active hand-tool contacts with tangential slip ratio >= 0.85 (near/past friction cap)
  - For each phase, computes displacement-scaled tangent gradients along 4 direction classes (full, ctrl, q, v) for
    both object-only and full-state output cotangents:
      1. IFT @ 4 iters   (production backward pass)
      2. FD  @ 4 iters   (central finite differences of the 4-iter forward = exact unrolled-4 derivative)
      3. IFT @ 20 iters  (converged IFT reference)
      4. FD  @ 20 iters  (converged central FD reference)
      5. Smoothness at 0.1 mm (FD at 1e-6 m vs FD at 1e-4 m cosine & rel err)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from nablaengine import jax_ffi
from nablaengine.envs.convert import to_engine
from nablaengine.implicit import ImplicitContact

jax_ffi.VARIANTS = ((0, 3), (1, 0))

L_ANG = 0.05  # m per rad (contactfid.py convention)
TAU = 0.02    # s per control step
DIRS = ("full", "ctrl", "q", "v")
PHASES = ("FREE", "APPROACH", "ONSET", "STICK", "SLIDE")


def qmul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], -1)


def qexp(w):
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    s = np.where(th > 1e-12, np.sin(th / 2) / np.maximum(th, 1e-300), 0.5)
    return np.concatenate([np.cos(th / 2), s * w], -1)


def quat_tangent(g, q):
    """d f / d delta at delta = 0 for quat <- quat (x) exp(delta): g . (0.5 quat (x) (0, e_k))."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    e1 = np.stack([-x, w, z, -y], -1)
    e2 = np.stack([-y, -z, w, x], -1)
    e3 = np.stack([-z, y, -x, w], -1)
    return 0.5 * np.stack([np.sum(g * e1, -1), np.sum(g * e2, -1), np.sum(g * e3, -1)], -1)


class TangentModel:
    def __init__(self, m):
        self.m, self.nq, self.nv, self.nu = m, int(m.nq), int(m.nv), int(m.nu)
        self.dim = 2 * self.nv + self.nu
        jt, qa, da = (np.asarray(x, np.int64) for x in (m.jnt_type, m.jnt_qposadr, m.jnt_dofadr))
        self.free = [(int(q), int(d)) for t, q, d in zip(jt, qa, da) if t == int(mujoco.mjtJoint.mjJNT_FREE)]
        self.scal = [(int(q), int(d), int(t)) for t, q, d in zip(jt, qa, da)
                     if t in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))]
        sq = np.ones(self.nv)
        for _, d, t in self.scal:
            sq[d] = 1.0 / L_ANG if t == int(mujoco.mjtJoint.mjJNT_HINGE) else 1.0
        for _, d in self.free:
            sq[d + 3:d + 6] = 1.0 / L_ANG
        su = np.ones(self.nu)
        for i in range(self.nu):
            if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                j = int(m.actuator_trnid[i][0])
                su[i] = 1.0 / L_ANG if int(jt[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else 1.0
        self.S = np.concatenate([sq, sq / TAU, su])
        cq = np.ones(self.nq)
        for q, _, t in self.scal:
            cq[q] = L_ANG if t == int(mujoco.mjtJoint.mjJNT_HINGE) else 1.0
        for q, _ in self.free:
            cq[q + 3:q + 7] = L_ANG
        self.cq, self.cv = cq, (1.0 / sq) * TAU
        lo, hi = np.asarray(m.actuator_ctrlrange[:, 0], float), np.asarray(m.actuator_ctrlrange[:, 1], float)
        lim = np.asarray(m.actuator_ctrllimited, bool)
        self.ulo, self.uhi = np.where(lim, lo, -np.inf), np.where(lim, hi, np.inf)
        self.ob = m.body("obj").id
        self.oq = int(m.jnt_qposadr[m.body_jntadr[self.ob]])
        self.ov = int(m.jnt_dofadr[m.body_jntadr[self.ob]])

    def weights(self, rng, K):
        W = np.zeros((K, self.nq + self.nv))
        for k in range(K):
            wq = rng.standard_normal(self.nq) * self.cq
            wv = rng.standard_normal(self.nv) * self.cv
            if k == 0:
                mq, mv = np.zeros(self.nq), np.zeros(self.nv)
                mq[self.oq:self.oq + 7] = 1.0
                mv[self.ov:self.ov + 6] = 1.0
                wq, wv = wq * mq, wv * mv
            w = np.concatenate([wq, wv])
            W[k] = w / np.linalg.norm(w)
        return W

    def directions(self, rng, u):
        free_u = (u > self.ulo + 1e-6) & (u < self.uhi - 1e-6)
        out = np.zeros((len(DIRS), self.dim))
        nv = self.nv
        for i, d in enumerate(DIRS):
            mask = np.zeros(self.dim, bool)
            if d in ("full", "q"):
                mask[:nv] = True
            if d in ("full", "v"):
                mask[nv:2 * nv] = True
            if d in ("full", "ctrl"):
                mask[2 * nv:] = free_u
            xi = rng.standard_normal(self.dim) * mask
            n = np.linalg.norm(xi)
            out[i] = self.S * xi / max(n, 1e-30)
        return out

    def perturb(self, q, v, u, dx):
        nv = self.nv
        q = np.array(q, np.float64, copy=True)
        dq, dv, du = dx[:, :nv], dx[:, nv:2 * nv], dx[:, 2 * nv:]
        for qa, d, _ in self.scal:
            q[:, qa] += dq[:, d]
        for qa, d in self.free:
            q[:, qa:qa + 3] += dq[:, d:d + 3]
            q[:, qa + 3:qa + 7] = qmul(q[:, qa + 3:qa + 7], qexp(dq[:, d + 3:d + 6]))
        return q, np.asarray(v, np.float64) + dv, np.asarray(u, np.float64) + du

    def tangent_grad(self, gq, gv, gu, q):
        gt = np.zeros((gq.shape[0], self.nv), np.float64)
        for qa, d, _ in self.scal:
            gt[:, d] = gq[:, qa]
        for qa, d in self.free:
            gt[:, d:d + 3] = gq[:, qa:qa + 3]
            gt[:, d + 3:d + 6] = quat_tangent(gq[:, qa + 3:qa + 7], q[:, qa + 3:qa + 7])
        return np.concatenate([gt, gv, gu], -1)


def classify_phases(m, con_tab, delta):
    """Classify each world into FREE / APPROACH / ONSET / STICK / SLIDE based on hand-tool contacts."""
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
    mu_pair = np.array([float(m.pair_friction[p, 0]) for p in range(m.npair)])

    valid = np.asarray(con_tab["valid"])
    pair = np.asarray(con_tab["pair"])
    dist = np.asarray(con_tab["dist"])
    fn = np.asarray(con_tab["force_normal"])
    force = np.asarray(con_tab["force"])
    normal = np.asarray(con_tab["normal"])
    B = valid.shape[0]
    phases = []
    for b in range(B):
        idx = [c for c in range(valid.shape[1]) if valid[b, c] and int(pair[b, c]) in ht_pairs]
        if not idx:
            phases.append("FREE")
            continue
        act = [c for c in idx if fn[b, c] > 1e-6]
        if not act:
            phases.append("APPROACH")
            continue
        # Check if any active contact is inside the ramp band |phi| < delta (phi = -dist approximately)
        in_ramp = any(abs(-dist[b, c]) < delta for c in act)
        # Check tangential slip ratio |f_t| / (mu * f_n)
        max_ratio = 0.0
        for c in act:
            ft_vec = force[b, c] - fn[b, c] * normal[b, c]
            ft_norm = float(np.linalg.norm(ft_vec))
            mu = mu_pair[int(pair[b, c])]
            ratio = ft_norm / max(mu * float(fn[b, c]), 1e-9)
            max_ratio = max(max_ratio, ratio)
        if in_ramp:
            phases.append("ONSET")
        elif max_ratio >= 0.85:
            phases.append("SLIDE")
        else:
            phases.append("STICK")
    return phases


def main():
    assert os.environ.get("DK_FP64", "0") not in ("", "0"), "Requires DK_FP64=1"
    jax.config.update("jax_enable_x64", True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--states", required=True, help="states.npz or record.npz")
    ap.add_argument("--mjb", default="", help="Optional model_e0.mjb to match obj geometry")
    ap.add_argument("--couple", default="lu", choices=("lu", "dc1", "sym"))
    ap.add_argument("--friction", default="anchor", choices=("anchor", "reg"))
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--K", type=int, default=4, help="Number of random cotangents (k=0 is object-only)")
    ap.add_argument("--iters", type=int, default=4, help="Production iteration count to compare against converged 20")
    ap.add_argument("--max-states", type=int, default=128)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Load model (reuse _load_p2p_model if mjb supplied)
    if args.mjb:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from implicit_check import _load_p2p_model
        m = _load_p2p_model(args.xml, args.mjb)
    else:
        m = to_engine(Path(args.xml).read_text()).model
    m.opt.timestep = args.dt
    icfg = ImplicitContact(couple=args.couple, friction=args.friction)
    info = jax_ffi.init(model=m, foot_pairs=[], contact=icfg)
    tm = TangentModel(m)

    z = np.load(args.states)
    if z["qpos"].ndim == 3:
        Q = z["qpos"][:, 0].astype(np.float64)
        V = z["qvel"][:, 0].astype(np.float64)
        U = z["ctrl"][:, 0].astype(np.float64)
        # Subsample evenly across the trajectory
        idx = np.linspace(0, len(Q) - 1, min(args.max_states, len(Q)), dtype=int)
        Q, V, U = Q[idx], V[idx], U[idx]
    else:
        n = min(args.max_states, len(z["qpos"]))
        Q = z["qpos"][:n].astype(np.float64)
        V = z["qvel"][:n].astype(np.float64)
        U = z["ctrl"][:n].astype(np.float64)
    if U.shape[1] == m.nu + 1 and m.nu == 29:
        U = np.delete(U, 22, axis=1)

    B = len(Q)
    W_anc = np.zeros((B, jax_ffi.warm_words()), np.float64)
    fric = jnp.full((B,), 0.5, jnp.float64)
    com = jnp.zeros((B, info["com_words"]), jnp.float64)

    # Warm up 1 step to populate realistic friction anchors, then classify contact phases
    q1, v1, W_anc_1, _, con = jax_ffi.forward(
        jnp.asarray(Q), jnp.asarray(V), jnp.asarray(W_anc), jnp.asarray(U), fric, com,
        iterations=4, substeps=1, contacts=True)
    Q, V, W_anc = np.asarray(q1), np.asarray(v1), np.asarray(W_anc_1)
    _, _, _, _, con2 = jax_ffi.forward(
        jnp.asarray(Q), jnp.asarray(V), jnp.asarray(W_anc), jnp.asarray(U), fric, com,
        iterations=4, substeps=1, contacts=True)
    phases = classify_phases(m, jax_ffi.contact_table(con2, substeps=1), icfg.delta)
    counts = {p: phases.count(p) for p in PHASES}
    print(f"[phase_grad] B={B} couple={icfg.couple} friction={icfg.friction} phase counts={counts}", flush=True)

    rng = np.random.default_rng(7)
    W_cot = tm.weights(rng, args.K)  # (K, nq + nv)
    D_mat = np.stack([tm.directions(rng, U[b]) for b in range(B)], 0)  # (B, 4, dim)

    def get_ift_dir(iters):
        """Directional derivatives (B, K, 4) via IFT at `iters`."""
        q_j, v_j, w_j, u_j = jnp.asarray(Q), jnp.asarray(V), jnp.asarray(W_anc), jnp.asarray(U)
        _, _, _, _, tape = jax_ffi.forward(q_j, v_j, w_j, u_j, fric, com, iterations=iters, substeps=1, tape=True)
        out = np.zeros((B, args.K, len(DIRS)), np.float64)
        for k in range(args.K):
            gq1 = jnp.broadcast_to(jnp.asarray(W_cot[k, :tm.nq]), (B, tm.nq))
            gv1 = jnp.broadcast_to(jnp.asarray(W_cot[k, tm.nq:]), (B, tm.nv))
            gq, gv, gu, _ = jax_ffi.backward(tape, fric, com, gq1, gv1, substeps=1, clamp_kv=1, normal=0)
            gt = tm.tangent_grad(np.asarray(gq), np.asarray(gv), np.asarray(gu), Q)  # (B, dim)
            out[:, k, :] = np.einsum("bd,bjd->bj", gt, D_mat)
        return out

    def get_fd_dir(iters, eps):
        """Central finite differences (B, K, 4) along D_mat at displacement step eps."""
        out = np.zeros((B, args.K, len(DIRS)), np.float64)
        w_j = jnp.asarray(W_anc)
        for j in range(len(DIRS)):
            dx = eps * D_mat[:, j, :]
            qp, vp, up = tm.perturb(Q, V, U, dx)
            qm, vm, um = tm.perturb(Q, V, U, -dx)
            qp1, vp1, _, _ = jax_ffi.forward(jnp.asarray(qp), jnp.asarray(vp), w_j, jnp.asarray(up), fric, com,
                                             iterations=iters, substeps=1)
            qm1, vm1, _, _ = jax_ffi.forward(jnp.asarray(qm), jnp.asarray(vm), w_j, jnp.asarray(um), fric, com,
                                             iterations=iters, substeps=1)
            fp = np.concatenate([np.asarray(qp1), np.asarray(vp1)], -1) @ W_cot.T  # (B, K)
            fm = np.concatenate([np.asarray(qm1), np.asarray(vm1)], -1) @ W_cot.T
            out[:, :, j] = (fp - fm) / (2.0 * eps)
        return out

    ip = int(args.iters)
    ift4 = get_ift_dir(ip)
    ift20 = get_ift_dir(20)
    fd4_1u = get_fd_dir(ip, 1e-6)
    fd4_100u = get_fd_dir(ip, 1e-4)   # 0.1 mm smoothness probe
    fd20_1u = get_fd_dir(20, 1e-6)

    def summarize(a, r, mask):
        # a, r: (B, K, 4) -> per-state relative error over K cotangents
        errs = []
        for b in np.nonzero(mask)[0]:
            for j in range(len(DIRS)):
                nr = np.linalg.norm(r[b, :, j])
                if nr > 1e-10:
                    errs.append(float(np.linalg.norm(a[b, :, j] - r[b, :, j]) / nr))
        if not errs:
            return dict(n=0, p50=None, p95=None)
        return dict(n=len(errs), p50=float(np.median(errs)), p95=float(np.percentile(errs, 95)))

    summary = {"counts": counts, "phases": {}}
    print(f"\nPhase     |  n  | IFT20 vs FD20 (p50/p95) | IFT{ip} vs FD{ip}/unroll (p50/p95) | IFT{ip} vs FD20 (p50/p95) | Smooth 0.1mm (p50/p95)")
    print("-" * 124)
    for ph in (*PHASES, "ALL"):
        mask = np.ones(B, bool) if ph == "ALL" else np.array([p == ph for p in phases])
        if not mask.any():
            continue
        s_20 = summarize(ift20, fd20_1u, mask)
        s_4u = summarize(ift4, fd4_1u, mask)
        s_4c = summarize(ift4, fd20_1u, mask)
        s_sm = summarize(fd4_100u, fd4_1u, mask)
        summary["phases"][ph] = dict(ift20_vs_fd20=s_20, ift4_vs_fd4=s_4u, ift4_vs_fd20=s_4c, smooth_0p1mm=s_sm)

        def fmt(s):
            return "      - / -      " if s["p50"] is None else f"{s['p50']:.2e} / {s['p95']:.2e}"
        print(f"{ph:9s} | {int(mask.sum()):3d} | {fmt(s_20):23s} | {fmt(s_4u):28s} | {fmt(s_4c):22s} | {fmt(s_sm)}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
