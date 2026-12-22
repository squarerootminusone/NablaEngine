"""Step 43b: annealed sampling MPC (hoi.mpc5's method) for the two-hand G1 pick-ups of step 43, so that the picked-up
object is still held at the end of the clip. Forward simulation only: no contact gradients.

Per batch of worlds of a stage-43 scene, receding horizon: residuals on the arm servo targets (shoulder, elbow, wrist
of both arms) and the Inspire finger servo targets over the next H control steps, a piecewise-linear curve through
knots every `knot` steps; the legs, waist and the pelvis servo base keep the clip's targets. Each replanning takes
`iters` annealing iterations of N samples per world around the current plan (noise halved every iteration; sample 0
is the plan itself), every sample rolled out in NablaEngine from the plant's state; the plan becomes the
cost-weighted mean (weights exp(-(c - c_min) / (temp (c_mean - c_min)))). Cost per sample, summed over the horizon:

  |p_obj - g_obj|^2 + gamma (1 - <q_obj, g_q>^2) + beta |D|^2 + kappa [clip's lift phase] ((1 - left hand touches)
  + (1 - right hand touches))

g_obj is the clip's object path moved to the simulated start (the start was raised to 2 mm and settled); the lift
phase runs from 0.2 s before the clip's object first rises 2 cm to the end. Then the first `commit` steps are applied
in the plant (float64 MuJoCo C with --plant mujoco: the result is MuJoCo's), and the plan is shifted on.

Judge (as the lift probe of step 43): MuJoCo C replays the committed targets open loop; per pick-up world (the clip
lifts the object 10 cm or more) ratio = the object's highest rise / the clip's, end_err = |z_end - clip z_end|,
both = share of control steps with both hands touching the object; held = ratio >= 0.5 and end_err < 5 cm.

  python -m hoi.mpc43 --scene s43_g1_smallbox_pickup --worlds 0-7 --out ../out/mpc43 [--N 128 --H 25 --iters 4]
"""
import argparse
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes

RISE = 0.02          # the clip's object counts as up 2 cm above its start


def sides(m):
    """+1 for bodies of the left hand / wrist, -1 for the right, 0 otherwise (the lift probe's split)."""
    s = np.zeros(m.nbody, int)
    for b in range(m.nbody):
        n = m.body(b).name
        if n.startswith(("L_", "left_wrist")):
            s[b] = 1
        elif n.startswith(("R_", "right_wrist")):
            s[b] = -1
    return s


def hand_pairs(m):
    """Contact pairs between the object and the left hand, and the right hand."""
    ob, sd = m.body("obj").id, sides(m)
    L, R = [], []
    for p in range(m.npair):
        b1, b2 = int(m.geom_bodyid[m.pair_geom1[p]]), int(m.geom_bodyid[m.pair_geom2[p]])
        if ob in (b1, b2):
            o = b2 if b1 == ob else b1
            (L if sd[o] == 1 else R if sd[o] == -1 else []).append(p)
    return L, R


def clip_paths(sc):
    """Per world of a stage-43 scene: the clip's object positions (T + 1, 3) and quaternions, from windows.npz."""
    from .scenes import scenes4, scenes43
    obj = sc.meta["obj"]
    W = np.load(Path(scenes4.DATA) / obj / "windows.npz")
    key = {(str(c), int(s)): i for i, (c, s) in enumerate(zip(W["clip"], W["start"]))}
    T = sc.ctrl.shape[0]
    idx = [key[(c, s)] for c, s in zip(sc.meta["clips"], sc.meta["starts"])]
    assert idx == list(scenes43.WINDOWS[obj])[:len(idx)]
    P = W["obj_pos_w"][idx, :T + 1].astype(np.float64)
    Q = W["obj_quat_w"][idx, :T + 1].astype(np.float64)
    return idx, P, Q / np.linalg.norm(Q, axis=-1, keepdims=True), W["pickup"][idx].astype(bool)


def judge(m, sc, worlds, C):
    """MuJoCo C open-loop replay of controls C (T, B, nu) for these worlds: the lift probe's numbers per world."""
    _, P, _, pick = clip_paths(sc)
    r = mjc.rollout(m, sc.qpos0[worlds].astype(np.float64), sc.qvel0[worlds].astype(np.float64), C, sc.substeps)
    oa = m.jnt_qposadr[m.joint("obj").id]
    L, R = hand_pairs(m)
    out = []
    for i, b in enumerate(worlds):
        ref = P[b, :, 2]
        rlift = float(ref.max() - ref[0])
        z = r["qpos"][:, i, oa + 2]
        z0, zz = float(z[0]), z[1:] - z[0]
        nc = r["ncon"][:, i]
        both = float(((nc[:, L].sum(1) > 0) & (nc[:, R].sum(1) > 0)).mean())
        ratio = float(zz.max() / rlift) if rlift > 0 else float("nan")
        err = float(abs((zz[-1] + z0) - ref[-1]))
        out.append(dict(world=int(b), pickup=bool(pick[b] and rlift >= 0.10), clip_lift=rlift, sim_lift=float(zz.max()),
                        ratio=ratio, end_err=err, both=both, held=bool(ratio >= 0.5 and err < 0.05)))
    return out


def mpc(name, worlds, N=128, H=25, knot=5, commit=5, iters=4, temp=0.1, beta=1e-3, gamma=0.0, kappa=1e-3,
        sig_arm=0.05, sig_fing=0.15, seed=0, plant="mujoco"):
    import jax
    from .engine import engine_model, fp64, narrow_variants, scene_kw
    if fp64():
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    sc = scenes.get(name)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    T, _, nu = sc.ctrl.shape
    B = len(worlds)
    R = np.float64 if fp64() else np.float32
    U = sc.ctrl[:, worlds].astype(np.float64)                                   # (T, B, nu) the clip's targets
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    lim = m.actuator_ctrllimited.astype(bool)
    lo[~lim], hi[~lim] = -np.inf, np.inf
    sig = np.zeros(nu)
    arm = finger = 0
    for a in range(nu):
        n = m.actuator(a).name
        if n.startswith("A_") and any(k in n for k in ("shoulder", "elbow", "wrist")):
            sig[a] = sig_arm
            arm += 1
        elif n.startswith(("A_L_", "A_R_")):
            sig[a] = sig_fing
            finger += 1
    oa = m.jnt_qposadr[m.joint("obj").id]
    _, P, Qc, _ = clip_paths(sc)
    p0 = sc.qpos0[worlds, oa:oa + 3].astype(np.float64)                          # the simulated start
    Go = np.transpose(P[worlds, 1:T + 1] - P[worlds, :1] + p0[:, None], (1, 0, 2))
    Gq = np.transpose(Qc[worlds, 1:T + 1], (1, 0, 2))
    zg = P[worlds, 1:T + 1, 2] - P[worlds, :1, 2]                                 # (B, T)
    Gp = np.zeros((T, B))
    for i in range(B):
        up = np.nonzero(zg[i] > RISE)[0]
        if len(up):
            Gp[max(up[0] - 10, 0):, i] = 1.0
    L, Rp = hand_pairs(m)
    ML = np.zeros(m.npair + 1, bool)
    MR = np.zeros(m.npair + 1, bool)
    ML[L], MR[Rp] = True, True
    nk = H // knot + 1
    tt = np.arange(1, H + 1) / knot
    Mi = np.maximum(0.0, 1.0 - np.abs(tt[:, None] - np.arange(nk)[None, :]))   # (H, nk) knots -> steps

    narrow_variants([(1, 0)])
    info = jax_ffi.init(model=engine_model(m), foot_pairs=[], **scene_kw(sc))
    cw = int(info.get("com_words", 3))
    it = int(m.opt.iterations)
    S = sc.substeps
    BN = B * N
    jlo = jnp.asarray(np.where(np.isfinite(lo), lo, -1e9), R)
    jhi = jnp.asarray(np.where(np.isfinite(hi), hi, 1e9), R)
    jL, jR = jnp.asarray(ML), jnp.asarray(MR)

    def roll_cost(q, v, w, Uc, go, gq, gp, D):
        fr = jnp.ones((q.shape[0],), R)
        com = jnp.zeros((q.shape[0], cw), R)

        def body(c, x):
            q, v, w = c
            u, g_o, g_q, g_p, d = x
            if kappa:
                q, v, w, con = jax_ffi.step(q, v, w, jnp.clip(u + d, jlo, jhi), fr, com, substeps=S, iterations=it,
                                            contacts=True)
                ct = jax_ffi.contact_table(con)
                pid = jnp.clip(jnp.where(ct["valid"], ct["pair"], m.npair), 0, m.npair)
                lt = (jL[pid] & ct["valid"]).any(-1)
                rt = (jR[pid] & ct["valid"]).any(-1)
            else:
                q, v, w = jax_ffi.step(q, v, w, jnp.clip(u + d, jlo, jhi), fr, com, substeps=S, iterations=it)[:3]
            po, pq = q[:, oa:oa + 3], q[:, oa + 3:oa + 7]
            cost = ((po - g_o) ** 2).sum(-1) + beta * (d ** 2).sum(-1)
            if gamma:
                cost = cost + gamma * (1.0 - ((pq * g_q).sum(-1) / jnp.linalg.norm(pq, axis=-1)) ** 2)
            if kappa:
                cost = cost + kappa * g_p * ((1.0 - lt) + (1.0 - rt))
            return (q, v, w), cost
        _, cs = jax.lax.scan(body, (q, v, w), (Uc, go, gq, gp, D))
        return jnp.nan_to_num(cs.sum(0), nan=1e9, posinf=1e9)

    rc = jax.jit(roll_cost)
    rng = np.random.default_rng(seed)
    ds = [mujoco.MjData(m) for _ in worlds]
    for i, b in enumerate(worlds):
        ds[i].qpos[:] = sc.qpos0[b]
        ds[i].qvel[:] = sc.qvel0[b]
        mujoco.mj_forward(m, ds[i])
    K = np.zeros((nk, B, nu))
    C = U.copy()
    t0 = time.time()
    log = []
    t = 0
    pad = lambda x, h: np.concatenate([x, np.repeat(x[-1:], H - h, 0)], 0) if h < H else x
    while t < T:
        h = min(H, T - t)
        Uc, go, gq, gp = pad(U[t:t + h], h), pad(Go[t:t + h], h), pad(Gq[t:t + h], h), pad(Gp[t:t + h], h)
        rep = lambda x: jnp.asarray(np.repeat(x, N, axis=1), R)
        Ucr, gor, gqr, gpr = rep(Uc), rep(go), rep(gq), rep(gp)
        q = np.stack([d.qpos for d in ds])
        v = np.stack([d.qvel for d in ds])
        w = np.stack([d.qacc_warmstart for d in ds])
        qr, vr, wr = (jnp.asarray(np.repeat(x, N, axis=0), R) for x in (q, v, w))
        first = best = None
        for i in range(iters):
            eps = rng.standard_normal((nk, B, N, nu)) * (sig * 0.5 ** i)
            eps[:, :, 0] = 0.0
            Ks = K[:, :, None, :] + eps
            D = np.einsum("hk,kbnu->hbnu", Mi, Ks).reshape(H, BN, nu)
            c = np.asarray(rc(qr, vr, wr, Ucr, gor, gqr, gpr, jnp.asarray(D, R)), np.float64).reshape(B, N)
            cmin = c.min(1, keepdims=True)
            wt = np.exp(-(c - cmin) / (temp * (c.mean(1, keepdims=True) - cmin) + 1e-12))
            wt /= wt.sum(1, keepdims=True)
            K = np.einsum("bn,kbnu->kbu", wt, Ks)
            first = c[:, 0].copy() if first is None else first
            best = c.min(1)
        Dp = (Mi @ K.reshape(nk, -1)).reshape(H, B, nu)
        k = min(commit, h)
        C[t:t + k] = np.clip(U[t:t + k] + Dp[:k], lo, hi)
        for i, d in enumerate(ds):   # the plant: float64 MuJoCo C (the closed loop's result is MuJoCo's)
            for j in range(k):
                d.ctrl[:] = C[t + j, i]
                for _ in range(S):
                    mujoco.mj_step(m, d)
        log.append(dict(t=t, cost_plan_start=float(np.median(first)), cost_best=float(np.median(best))))
        print(f"  t {t * 0.02:4.2f}s  median cost {np.median(first):9.5f} -> best {np.median(best):9.5f}  "
              f"({time.time() - t0:5.0f} s)", flush=True)
        sh = k // knot
        K = np.concatenate([K[sh:], np.repeat(K[-1:], sh, 0)], 0) if sh else K
        t += k
    C = C.astype(np.float32).astype(np.float64)   # (a scene stores its controls in float32: judge what it will replay)
    base = judge(m, sc, worlds, U)
    planned = judge(m, sc, worlds, C)
    return dict(scene=name, plant=plant, worlds=[int(b) for b in worlds], N=N, H=H, knot=knot, commit=commit,
                iters=iters, temp=temp, beta=beta, gamma=gamma, kappa=kappa, sigma=dict(arm=sig_arm, finger=sig_fing),
                perturbed=dict(arm=arm, finger=finger), seconds=time.time() - t0, log=log, base=base, planned=planned,
                residual_rms=float(np.sqrt(((C - U) ** 2).mean()))), C


def _worlds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--worlds", required=True, help="world indices of the scene, e.g. 0-7")
    ap.add_argument("--N", type=int, default=128)
    ap.add_argument("--H", type=int, default=25)
    ap.add_argument("--knot", type=int, default=5)
    ap.add_argument("--commit", type=int, default=5)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--kappa", type=float, default=1e-3)
    ap.add_argument("--sig-arm", type=float, default=0.05)
    ap.add_argument("--sig-finger", type=float, default=0.15)
    ap.add_argument("--judge-only", action="store_true", help="only the open-loop MuJoCo C judge of the clip's targets")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.commit % a.knot == 0 and a.H % a.knot == 0
    worlds = _worlds(a.worlds)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.scene}.w{worlds[0]}-{worlds[-1]}"
    if a.judge_only:
        sc = scenes.get(a.scene)
        m = mujoco.MjModel.from_xml_string(sc.xml)
        r = judge(m, sc, worlds, sc.ctrl[:, worlds].astype(np.float64))
        print(json.dumps(dict(scene=a.scene, base=r)), flush=True)
        print(f"{tag}: held {sum(x['held'] for x in r if x['pickup'])}/{sum(x['pickup'] for x in r)} open loop", flush=True)
        return
    res, C = mpc(a.scene, worlds, a.N, a.H, a.knot, a.commit, a.iters, a.temp, a.beta, a.gamma, a.kappa,
                 a.sig_arm, a.sig_finger)
    tmp = out / f".{tag}.tmp"
    np.save(out / f"{tag}.ctrl.npy", C)
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out / f"{tag}.mpc.json")
    pb = [x for x in res["base"] if x["pickup"]]
    pp = [x for x in res["planned"] if x["pickup"]]
    print(f"{tag}: held {sum(x['held'] for x in pb)}/{len(pb)} open loop -> {sum(x['held'] for x in pp)}/{len(pp)} "
          f"planned (MuJoCo C replay); median end error {np.median([x['end_err'] for x in pb]) * 100:.1f} -> "
          f"{np.median([x['end_err'] for x in pp]) * 100:.1f} cm; both hands {np.median([x['both'] for x in pb]):.2f} -> "
          f"{np.median([x['both'] for x in pp]):.2f}; {res['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
