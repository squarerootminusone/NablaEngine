"""Which part of the constraint problem does the engine build differently from MuJoCo?

At each state the engine's acceleration a_E is (to its own precision) the minimum of the engine's problem. On the
engine's own contacts (injected into MuJoCo), MuJoCo's gradient at a_E,
    g = M a_E - qfrc_smooth - J' f(J a_E - aref),
is therefore the difference between the two problems at that point; it is zero where they agree. This tool asks
which group of constraint rows can account for g: for each group c the least-squares fit g ~ J_c' delta_c, reported
as the share of g it explains in the metric of M^-1 (acceleration units), next to the number of rows used. It also
compares each contact's normal force (engine against MuJoCo's own minimum on the same contacts) by kind of pair, and
checks that H^-1 g predicts the actual gap between a_E and MuJoCo's minimum.

  python -m hoi.rowdiff --scene s5_grab_phone --states 300
"""
import argparse
import json
from collections import defaultdict

import mujoco
import numpy as np

from . import mjc, scenes
from .contacts_check import inject, objective
from .zoom import dense_J, full_M, kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--states", type=int, default=300)
    ap.add_argument("--out")
    a = ap.parse_args()
    from .engine import Engine
    sc = scenes.get(a.scene)
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    m = mjc.tight(m0)
    m.opt.ls_iterations = 100
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m0, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32).astype(np.float64)
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32).astype(np.float64)
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32).astype(np.float64)
    u = sc.ctrl.reshape(T * B, -1).astype(np.float32).astype(np.float64)
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"))
    _, vE, c = eng.contacts(q, v, w, u)
    E = dict(pair=np.where(c["valid"], c["pair"], -1), dist=c["dist"].astype(np.float64), pos=c["pos"].astype(np.float64),
             normal=c["normal"].astype(np.float64), fn=c["force_normal"].astype(np.float64))
    _, rec = eng.taped(q, v, w, u)
    qE = np.asarray(rec["qacc"])[:, 0].astype(np.float64)
    pk = kinds(m, sc)
    look = mjc.pair_lookup(m)
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    scale = 1.0 / (m.stat.meaninertia * max(1, m.nv))
    # states with something touching other than the floor, the worst first by the engine's own velocity gap later
    touch = np.nonzero((E["pair"] >= 0).sum(1) > 0)[0]
    rng = np.random.default_rng(0)
    pick = rng.choice(touch, min(a.states, len(touch)), replace=False)
    ctype = mujoco.mjtConstraint
    stats = defaultdict(list)
    force = defaultdict(list)
    sanity = []
    gaps = []
    for i in pick:
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q[i], v[i], w[i], u[i]
        mujoco.mj_fwdPosition(m, d)
        mp = inject(m, d, E, i, look)
        if mp is None or not d.nefc:
            continue
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        d.qacc_warmstart[:] = qE[i]
        mujoco.mj_fwdConstraint(m, d)
        aM = d.qacc.copy()
        fM = d.efc_force[:d.nefc].copy()
        stM = d.efc_state[:d.nefc].copy()
        cM_, _ = objective(m, d, aM)
        n = d.nefc
        J = dense_J(m, d)
        M = full_M(m, d)
        ty = d.efc_type[:n].astype(int)
        eid = d.efc_id[:n].copy()
        # MuJoCo's forces and gradient at the engine's acceleration
        jar = J @ qE[i] - d.efc_aref[:n]
        cost = np.zeros(1)
        mujoco.mj_constraintUpdate(m, d, jar, cost, 1)
        fE = d.efc_force[:n].copy()
        g = M @ qE[i] - d.qfrc_smooth - J.T @ fE
        st = d.efc_state[:n].copy()
        cE_, _ = objective(m, d, qE[i])
        mujoco.mj_constraintUpdate(m, d, jar, cost, 1)   # objective() changed d's force and state: back to a_E
        # (elliptic cones: rows in the CONE state have a cone Hessian this J'DJ leaves out, so the Newton prediction and
        # the conditioning below are reported for pyramidal models only)
        quad = st == mujoco.mjtConstraintState.mjCNSTRSTATE_QUADRATIC
        H = M + (J[quad].T * d.efc_D[:n][quad]) @ J[quad]
        da = np.linalg.solve(H, g)                      # MuJoCo's Newton step from a_E: predicted a_E - a_M
        sv = np.maximum(np.abs(v[i]), 1.0)
        rel = lambda x: float(np.max(np.abs(dt * x) / sv))
        ev = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(M), np.linalg.solve(np.linalg.cholesky(M), H).T))
        sanity.append((rel(da), rel(qE[i] - aM), int((st != stM).sum()), float(ev.max() / ev.min()),
                       scale * (cE_ - cM_)))
        gaps.append(rel(qE[i] - aM))
        # groups of rows
        grp = np.empty(n, object)
        for r in range(n):
            if ty[r] in (int(ctype.mjCNSTR_CONTACT_PYRAMIDAL), int(ctype.mjCNSTR_CONTACT_ELLIPTIC), int(ctype.mjCNSTR_CONTACT_FRICTIONLESS)):
                cc = d.contact[eid[r]]
                p = look.get((int(cc.geom[0]), int(cc.geom[1])), -1)
                grp[r] = "contact " + (pk[p] if p >= 0 else "?")
            elif ty[r] in (int(ctype.mjCNSTR_FRICTION_DOF), int(ctype.mjCNSTR_FRICTION_TENDON)):
                grp[r] = "joint friction"
            elif ty[r] in (int(ctype.mjCNSTR_LIMIT_JOINT), int(ctype.mjCNSTR_LIMIT_TENDON)):
                grp[r] = "joint limit"
            else:
                grp[r] = "equality"
        Minv = np.linalg.inv(M)
        gn = float(g @ Minv @ g)
        if gn <= 0:
            continue
        for k in sorted(set(grp)):
            sel = grp == k
            Jc = J[sel]
            # least squares in the M^-1 metric: min (g - Jc' x)' Minv (g - Jc' x)
            A = Jc @ Minv @ Jc.T
            b = Jc @ Minv @ g
            x = np.linalg.lstsq(A + 1e-12 * np.trace(A) / max(len(A), 1) * np.eye(len(A)), b, rcond=None)[0]
            r_ = g - Jc.T @ x
            expl = 1.0 - float(r_ @ Minv @ r_) / gn
            fs = np.abs(fE[sel]).sum() + 1e-9
            stats[k].append((expl, int(sel.sum()), float(np.abs(x).sum() / fs), rel(qE[i] - aM)))
        # normal forces per contact: engine against MuJoCo's own minimum on the same contacts
        for k in range(d.ncon):
            cc = d.contact[k]
            if cc.efc_address < 0:
                continue
            p = look.get((int(cc.geom[0]), int(cc.geom[1])), -1)
            fn_mj = float(fM[cc.efc_address]) if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else None
            if fn_mj is None:   # pyramidal: the normal force is the sum of the edge forces
                dim = int(cc.dim)   # (condim 1: one frictionless row)
                fn_mj = float(fM[cc.efc_address]) if dim == 1 else float(fM[cc.efc_address:cc.efc_address + 2 * (dim - 1)].sum())
            force[pk[p] if p >= 0 else "?"].append((float(E["fn"][i, mp[k]]), fn_mj, rel(qE[i] - aM)))
    S = np.array(sanity)
    print(f"{a.scene}: {len(S)} states with touching contacts; cone {m.opt.cone}, nv {m.nv}")
    print(f"  gap a_E - a_M (velocity metric): med {np.median(S[:, 1]):.1e} p90 {np.percentile(S[:, 1], 90):.1e} max {S[:, 1].max():.1e}")
    if m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC:
        S[:, 0] = np.nan; S[:, 3] = np.nan
        print("  (elliptic cones: the Newton prediction and cond(M^-1 H) leave out the cone Hessian; not reported)")
    print(f"  predicted by MuJoCo's Newton step from a_E: med {np.median(S[:, 0]):.1e} p90 {np.percentile(S[:, 0], 90):.1e}"
          f"  (corr of logs {np.corrcoef(np.log(S[:, 0] + 1e-18), np.log(S[:, 1] + 1e-18))[0, 1]:.2f})")
    big = np.percentile(S[:, 1], 75)
    top = S[:, 1] >= big
    for lab, sel in (("all", np.ones(len(S), bool)), ("top-quarter gap", top), ("rest", ~top)):
        print(f"  {lab:16s}: rows changing state between a_E and a_M med {np.median(S[sel, 2]):.0f} mean {S[sel, 2].mean():.2f} | "
              f"cond(M^-1 H) med {np.median(S[sel, 3]):.1e} | cost(a_E)-cost(a_M) scaled med {np.median(S[sel, 4]):.1e} "
              f"(negative in {100 * (S[sel, 4] < 0).mean():.0f}%)")
    print("  which rows can account for MuJoCo's gradient at the engine's answer (share explained, M^-1 metric):")
    print("    group                    states   all: med share   rows med | top-quarter-gap states: med share  |delta|/|force|")
    out = {}
    for k, rows in sorted(stats.items()):
        R = np.array(rows)
        top = R[:, 3] >= big
        out[k] = dict(states=len(R), share_med=float(np.median(R[:, 0])), rows_med=float(np.median(R[:, 1])),
                      share_top=float(np.median(R[top, 0])) if top.any() else None,
                      delta_rel_top=float(np.median(R[top, 2])) if top.any() else None)
        print(f"    {k:24s} {len(R):6d}   {np.median(R[:, 0]):6.2f}          {np.median(R[:, 1]):5.0f}   |   "
              f"{out[k]['share_top'] if out[k]['share_top'] is not None else float('nan'):6.2f}"
              f"            {out[k]['delta_rel_top'] if out[k]['delta_rel_top'] is not None else float('nan'):.2e}")
    print("  normal force per contact, engine against MuJoCo's minimum on the same contacts:")
    for k, rows in sorted(force.items()):
        F = np.array(rows)
        dfn = np.abs(F[:, 0] - F[:, 1])
        relf = dfn / np.maximum(np.abs(F[:, 1]), 1e-3)
        print(f"    {k:24s} contacts {len(F):6d} | |dF| med {np.median(dfn):.2e} p90 {np.percentile(dfn, 90):.2e} N | "
              f"relative med {np.median(relf):.1e} p90 {np.percentile(relf, 90):.1e} | mean F {np.abs(F[:, 1]).mean():.2f} N")
    if a.out:
        json.dump(dict(scene=a.scene, groups=out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
