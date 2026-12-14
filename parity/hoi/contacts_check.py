"""Contact by contact: NablaEngine's collision against MuJoCo C's at identical states, and one substep from them.

For every state on MuJoCo's trajectory of a scene (rounded to float32) this compares, per contact pair, the number of
contacts and each contact's distance, position and normal, then the velocity after one substep. It separates "the two
find different contacts" from "the two solve the same contacts differently". With --tight it also runs MuJoCo with a
converged convex-collision routine (ccd_tolerance 1e-12), which shows how much of a difference is MuJoCo's own
tolerance.

  python -m hoi.contacts_check --scene s1_push_egg [--tight] [--out DIR]
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import rel, stats


# what MuJoCo's constraint solver reads: inertia and its factors, the unconstrained acceleration, the constraint rows
F32_FIELDS = ("qM", "M", "qLD", "qLDiagInv", "qfrc_smooth", "qacc_smooth", "efc_J", "efc_aref", "efc_D", "efc_R",
              "efc_frictionloss", "efc_diagApprox", "efc_margin", "efc_pos", "efc_vel", "efc_KBIP")


def step_manual(m, d, f32):
    """mj_step taken apart (no sensors); with f32 the solver's inputs are rounded to single precision before it runs.
    That is the least a single-precision simulator loses in the constraint solve: its inputs carry 6e-8 of relative
    error, and a badly conditioned problem multiplies that."""
    mujoco.mj_fwdPosition(m, d)
    mujoco.mj_fwdVelocity(m, d)
    mujoco.mj_fwdActuation(m, d)
    mujoco.mj_fwdAcceleration(m, d)
    if f32:
        for k in F32_FIELDS:
            a = getattr(d, k, None)
            if a is not None and a.size:
                a[...] = a.astype(np.float32)
    mujoco.mj_fwdConstraint(m, d)
    if m.opt.integrator in (mujoco.mjtIntegrator.mjINT_IMPLICIT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
        mujoco.mj_implicit(m, d)
    else:
        mujoco.mj_Euler(m, d)


def make_frame(n):
    """MuJoCo's mju_makeFrame from a normal alone: the tangents its collision driver gives a contact."""
    x = n / np.linalg.norm(n)
    y = np.array([0.0, 1.0, 0.0]) if -0.5 < x[1] < 0.5 else np.array([0.0, 0.0, 1.0])
    y = y - x * (x @ y)
    y /= np.linalg.norm(y)
    return np.concatenate([x, y, np.cross(x, y)])


def inject(m, d, E, i, look, only=None):
    """After mj_fwdPosition: MuJoCo's contacts get E's numbers at state i and the constraints are built again. Returns
    E's contact index for each of MuJoCo's contacts, or None (nothing changed) when a pair has another number of
    contacts in E. only: a set of pair ids; the other pairs keep MuJoCo's own numbers."""
    free = {}
    for k in np.nonzero(E["pair"][i] >= 0)[0]:
        free.setdefault(int(E["pair"][i, k]), []).append(int(k))
    own = []
    for k in range(d.ncon):
        c = d.contact[k]
        g = (int(c.geom[0]), int(c.geom[1]))
        own.append(look.get(g, look.get(g[::-1], -1)))
    if sorted(own) != sorted(p for p, ks in free.items() for _ in ks):
        return None
    mp = []
    for k in range(d.ncon):
        c = d.contact[k]
        p = own[k]
        j = min(free[p], key=lambda j: np.linalg.norm(E["pos"][i, j] - c.pos))
        free[p].remove(j)
        mp.append(j)
        if only is not None and p not in only:
            continue
        c.dist, c.pos[:] = E["dist"][i, j], E["pos"][i, j]
        c.frame[:] = make_frame(E["normal"][i, j])
    mujoco.mj_makeConstraint(m, d)
    mujoco.mj_projectConstraint(m, d)
    return mp


def objective(m, d, qacc):
    """MuJoCo's solver objective at an acceleration (the Gauss term plus the constraints' cost), and the norm of its
    gradient, both in double precision on the constraints d holds."""
    Ma = np.zeros(m.nv)
    mujoco.mj_mulM(m, d, Ma, qacc)
    cost, qc = np.zeros(1), 0.0
    if d.nefc:
        jar = np.zeros(d.nefc)
        mujoco.mj_mulJacVec(m, d, jar, qacc)
        jar -= d.efc_aref
        mujoco.mj_constraintUpdate(m, d, jar, cost, 0)
        qc = d.qfrc_constraint.copy()
    return cost[0] + 0.5 * (Ma - d.qfrc_smooth) @ (qacc - d.qacc_smooth), np.linalg.norm(Ma - d.qfrc_smooth - qc)


def optimality(m, q, v, w, u, E, qE):
    """Is the engine's acceleration a minimum of MuJoCo's problem? On the engine's contacts, in double precision:
    MuJoCo's objective at the engine's acceleration (qE), at MuJoCo's own, and at a converged solve's. Columns of
    the result: excess cost of the engine and of MuJoCo over the converged solve, their gradient norms (all in the
    solver's own scaled units, the ones its tolerance is in), MuJoCo's iteration count, and the relative distance
    of the two accelerations from the converged one."""
    N = len(q)
    d = mujoco.MjData(m)
    ms = m.__copy__()
    ms.opt.iterations, ms.opt.ls_iterations, ms.opt.tolerance, ms.opt.ls_tolerance = 300, 100, 1e-15, 1e-6
    mp2 = m.__copy__()   # a second, tighter solve that starts at the engine's acceleration: is there a lower minimum?
    mp2.opt.iterations, mp2.opt.ls_iterations, mp2.opt.tolerance, mp2.opt.ls_tolerance = 1000, 500, 1e-15, 1e-12
    look = mjc.pair_lookup(m)
    scale = 1.0 / (m.stat.meaninertia * max(1, m.nv))
    out = np.full((N, 15), np.nan)
    rows = []   # per contact: state, pair, distance, the engine's normal force, MuJoCo's at the engine's acceleration
    for i in range(N):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q[i], v[i], w[i], u[i]
        mujoco.mj_fwdPosition(m, d)
        mp = inject(m, d, E, i, look)
        if mp is None or not d.nefc:
            continue
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        mujoco.mj_fwdConstraint(m, d)
        qM, nit = d.qacc.copy(), int(d.solver_niter[0])
        d.qacc_warmstart[:] = qM
        mujoco.mj_fwdConstraint(ms, d)
        qS = d.qacc.copy()
        d.qacc_warmstart[:] = qE[i].astype(np.float64)
        mujoco.mj_fwdConstraint(mp2, d)
        qP = d.qacc.copy()
        cS, _ = objective(m, d, qS)
        cP, _ = objective(m, d, qP)
        qB, cB = (qP, cP) if cP < cS else (qS, cS)
        cM, gM = objective(m, d, qM)
        cE, gE = objective(m, d, qE[i].astype(np.float64))   # last: d.efc_force is now the force at the engine's qacc
        for k in range(d.ncon):
            c = d.contact[k]
            if c.efc_address >= 0:
                a_ = c.efc_address
                pyr = m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL and int(c.dim) > 1   # normal force: sum of the edges
                fn_mj = float(d.efc_force[a_:a_ + 2 * (int(c.dim) - 1)].sum()) if pyr else float(d.efc_force[a_])
                rows.append((i, int(E["pair"][i, mp[k]]), c.dist, float(E["fn"][i, mp[k]]), fn_mj))
        nS = np.linalg.norm(qS) + 1e-12
        out[i] = (scale * (cE - cS), scale * (cM - cS), scale * gE, scale * gM, nit, np.linalg.norm(qE[i] - qS) / nS,
                  np.linalg.norm(qM - qS) / nS, d.nefc, d.ne + d.nf, d.nl, d.ncon,
                  scale * (cE - cB), scale * (cM - cB), np.linalg.norm(qE[i] - qB) / (np.linalg.norm(qB) + 1e-12),
                  np.linalg.norm(qM - qB) / (np.linalg.norm(qB) + 1e-12))
    return out, np.array(rows)


def mj_injected(m, q, v, w, u, E, only=None):
    """MuJoCo's step with the contacts' numbers (distance, position, normal) replaced by the ones in E, MuJoCo's own
    list and order kept. States where a pair has another number of contacts in E are left out (velocity nan). With
    E = MuJoCo's own contacts this is mj_step again (checked in main)."""
    N = len(q)
    d = mujoco.MjData(m)
    look = mjc.pair_lookup(m)
    v1 = np.full((N, m.nv), np.nan)
    for i in range(N):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q[i], v[i], w[i], u[i]
        mujoco.mj_fwdPosition(m, d)
        if inject(m, d, E, i, look, only) is None:
            continue
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_fwdActuation(m, d)
        mujoco.mj_fwdAcceleration(m, d)
        mujoco.mj_fwdConstraint(m, d)
        if m.opt.integrator in (mujoco.mjtIntegrator.mjINT_IMPLICIT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST):
            mujoco.mj_implicit(m, d)
        else:
            mujoco.mj_Euler(m, d)
        v1[i] = d.qvel
    return v1


def mj_contacts(m, q, v, w, u, maxc, manual=None):
    """MuJoCo's contacts at each state and its velocity one substep later. manual: None for mj_step, False for the
    step taken apart (a check of step_manual), True for the solver's inputs in single precision."""
    N = len(q)
    d = mujoco.MjData(m)
    look = mjc.pair_lookup(m)
    pair = np.full((N, maxc), -1, np.int32)
    dist = np.zeros((N, maxc))
    pos = np.zeros((N, maxc, 3))
    nrm = np.zeros((N, maxc, 3))
    v1 = np.zeros((N, m.nv))
    acc = np.zeros((N, m.nv))
    for i in range(N):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q[i], v[i], w[i], u[i]
        if manual is None:
            mujoco.mj_step(m, d)   # d.contact after mj_step holds the contacts found at the input state
        else:
            step_manual(m, d, manual)
        v1[i] = d.qvel
        acc[i] = d.qacc
        for k in range(min(d.ncon, maxc)):
            c = d.contact[k]
            g = (int(c.geom[0]), int(c.geom[1]))
            p = look.get(g, look.get(g[::-1], -1))
            pair[i, k], dist[i, k], pos[i, k] = p, c.dist, c.pos
            nrm[i, k] = c.frame[:3]   # from MuJoCo's first geom to its second, which is also the engine's order
    return dict(pair=pair, dist=dist, pos=pos, normal=nrm, qvel=v1, qacc=acc)


def compare(a, b, npair):
    """Per pair: how often the counts agree, and over states where they do, the matched contacts' differences."""
    N = len(a["pair"])
    out = []
    agree = np.ones(N, bool)
    for p in range(npair):
        ma, mb = a["pair"] == p, b["pair"] == p
        na, nb = ma.sum(1), mb.sum(1)
        same = na == nb
        agree &= same
        dd, dp, dn = [], [], []
        for i in np.nonzero(same & (na > 0))[0]:
            ia, ib = list(np.nonzero(ma[i])[0]), list(np.nonzero(mb[i])[0])
            for k in ia:   # nearest contact of b, each used once
                j = min(ib, key=lambda j: np.linalg.norm(a["pos"][i, k] - b["pos"][i, j]))
                ib.remove(j)
                dd.append(abs(a["dist"][i, k] - b["dist"][i, j]))
                dp.append(np.linalg.norm(a["pos"][i, k] - b["pos"][i, j]))
                # angle from the cross product: arccos of a dot product turns the float32 normal's length error
                # (about 3e-8) into a false 0.014 degrees
                na_, nb_ = a["normal"][i, k], b["normal"][i, j]
                dn.append(np.degrees(np.arctan2(np.linalg.norm(np.cross(na_, nb_)), na_ @ nb_)))
        out.append(dict(pair=p, states_with_contact=int(((na > 0) | (nb > 0)).sum()),
                        count_differs=int((~same).sum()),
                        count_pattern={f"{x}->{y}": int(((na == x) & (nb == y)).sum())
                                       for x in range(5) for y in range(5) if x != y and ((na == x) & (nb == y)).any()},
                        dist_m=stats(np.array(dd)) if dd else None, pos_m=stats(np.array(dp)) if dp else None,
                        normal_deg=stats(np.array(dn)) if dn else None))
    rv = rel(b["qvel"], a["qvel"])
    return dict(pairs=out, substep_rel_qvel=stats(rv), substep_rel_qvel_same_counts=stats(rv[agree]),
                substep_rel_qvel_other=stats(rv[~agree]) if (~agree).any() else None), rv


def show(title, r, names):
    print(f"\n{title}")
    pairs = r["pairs"]
    if len(pairs) > 30:   # a hand: only the pairs that touch, those that differ most first
        touched = [p for p in pairs if p["states_with_contact"]]
        key = lambda p: (-p["count_differs"], -(p["pos_m"]["p99"] if p["pos_m"] else 0.0))
        pairs = sorted(touched, key=key)[:16]
        print(f"  {len(touched)} of {len(r['pairs'])} pairs touch, {sum(p['count_differs'] > 0 for p in touched)} with a count "
              "difference; the 16 that differ most:")
    for p in pairs:
        f = lambda s: "-" if s is None else f"med {s['median']:.1e} p99 {s['p99']:.1e} max {s['max']:.1e}"
        print(f"  {names[p['pair']][-40:]:10s} states {p['states_with_contact']:5d} count differs {p['count_differs']:4d} "
              f"{p['count_pattern']} | dist m {f(p['dist_m'])} | pos m {f(p['pos_m'])} | normal deg {f(p['normal_deg'])}")
    g = lambda s: "-" if s is None else f"med {s['median']:.1e} p99 {s['p99']:.1e} max {s['max']:.1e} (n {s['n']})"
    print(f"  one substep, velocity: all {g(r['substep_rel_qvel'])} | same contact counts "
          f"{g(r['substep_rel_qvel_same_counts'])} | different counts {g(r['substep_rel_qvel_other'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--tight", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--top", type=int, default=0)
    ap.add_argument("--ccd-iterations", type=int)
    ap.add_argument("--ccd-tolerance", type=float)
    ap.add_argument("--iterations", type=int, help="solver iterations for both (the scene's own by default)")
    ap.add_argument("--tolerance", type=float, help="solver tolerance for both (the scene's own by default)")
    ap.add_argument("--ls-iterations", type=int, help="line-search steps for both (MuJoCo's default 20)")
    ap.add_argument("--set", default="", help="model arrays set in both simulators, e.g. dof_frictionloss=0,jnt_limited=0")
    ap.add_argument("--solver", action="store_true", help="also MuJoCo against MuJoCo with a converged solver")
    ap.add_argument("--optimality", action="store_true", help="also MuJoCo's objective at the engine's solution: did "
                    "the engine's solver reach the minimum of the same problem?")
    ap.add_argument("--inject", action="store_true", help="also MuJoCo's step from the engine's contacts: splits the "
                    "difference into what the contacts' numbers do and what the solve does")
    ap.add_argument("--attribute", action="store_true", help="with --inject: the engine's contacts for one group of "
                    "pairs at a time (object-world, hand-object, hand-hand) and for the most frequent pairs alone")
    ap.add_argument("--warm-exact", action="store_true", help="also the engine started at MuJoCo's own acceleration: "
                    "does it stay there (a precision floor shows as the same difference as before)?")
    ap.add_argument("--factors", action="store_true", help="also the engine's solver path per state (refactor, "
                    "low-rank or dense Hessian) against its difference from MuJoCo, and its mass-matrix factor against "
                    "MuJoCo's mass matrix")
    ap.add_argument("--f32solver", action="store_true", help="also MuJoCo against MuJoCo with its solver's inputs "
                    "rounded to single precision")
    ap.add_argument("--noise", action="store_true", help="also MuJoCo against MuJoCo from states with noise of 1e-7 "
                    "(what float32 states carry) and of 1e-13 and 1e-15 (the last digits of double precision)")
    a = ap.parse_args()
    from .engine import Engine
    np.set_printoptions(precision=6, suppress=True, linewidth=220)
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(m.npair)]
    if a.ccd_iterations:
        m.opt.ccd_iterations = a.ccd_iterations
    if a.ccd_tolerance:
        m.opt.ccd_tolerance = a.ccd_tolerance
    m_traj = mujoco.MjModel.from_xml_string(sc.xml)   # the states always come from the scene's own settings
    if a.ccd_iterations:
        m_traj.opt.ccd_iterations = a.ccd_iterations
    if a.ccd_tolerance:
        m_traj.opt.ccd_tolerance = a.ccd_tolerance
    if a.iterations:
        m.opt.iterations = a.iterations
    if a.tolerance is not None:
        m.opt.tolerance = a.tolerance
    if a.ls_iterations:
        m.opt.ls_iterations = a.ls_iterations
    for kv in filter(None, a.set.split(",")):   # (the states still come from the scene's own model, m_traj below)
        k, v = kv.split("=")
        getattr(m, k)[:] = float(v)
        print("set", k, "=", v)
    print("ccd_iterations", m.opt.ccd_iterations, "ccd_tolerance", m.opt.ccd_tolerance, "solver iterations",
          m.opt.iterations, "tolerance", m.opt.tolerance)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m_traj, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    v = ref["qvel"][:T].reshape(T * B, -1).astype(np.float32)
    w = ref["warm"][:T].reshape(T * B, -1).astype(np.float32)
    u = sc.ctrl.reshape(T * B, -1)
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"))
    _, v1, c = eng.contacts(q, v, w, u)
    maxc = c["pair"].shape[1]
    E = dict(pair=np.where(c["valid"], c["pair"], -1), dist=c["dist"].astype(np.float64), pos=c["pos"].astype(np.float64),
             normal=c["normal"].astype(np.float64), fn=c["force_normal"].astype(np.float64), qvel=v1)
    C = mj_contacts(m, q, v, w, u, maxc)
    res = {}
    res["engine_vs_mujoco"], rv = compare(C, E, m.npair)
    show(f"{a.scene}: engine against MuJoCo C ({T * B} states)", res["engine_vs_mujoco"], names)
    if m.nv > 12:   # a hand: which joints carry the difference
        dv = np.abs(E["qvel"] - C["qvel"])
        scale = np.abs(C["qvel"] - v.astype(np.float64)).mean(0) + 1e-12     # mean velocity change over one substep
        jn = []
        for j in range(m.njnt):
            nd = 6 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
            jn += [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) + (f"[{k}]" if nd > 1 else "") for k in range(nd)]
        order = np.argsort(-(dv.mean(0) / scale))
        print("  per joint, mean |velocity difference| / mean |velocity change in a substep| (largest 10):")
        for i in order[:10]:
            print(f"    {jn[i]:34s} {dv.mean(0)[i] / scale[i]:.2e}   (difference {dv.mean(0)[i]:.2e}, change {scale[i]:.2e})")
        quiet = (C["pair"] >= 0).sum(1) == 0
        if quiet.any():
            print(f"  states without any contact: {int(quiet.sum())}, velocity difference median {np.median(rv[quiet]):.1e} "
                  f"p99 {np.percentile(rv[quiet], 99):.1e}")
    if a.factors:
        _, rec = eng.taped(q, v, w, u)
        print("\nThe engine's solver path, and the difference from MuJoCo in each group of states:")
        for k in ("refact", "singular", "lq_tree", "lh_sparse", "h_lowrank", "h_dense", "nonconv"):
            if k in rec:
                f = np.asarray(rec[k])[:, 0].astype(bool)
                s = lambda x: f"med {np.median(x):.1e} p99 {np.percentile(x, 99):.1e}" if len(x) else "-"
                print(f"  {k:10s} set in {100 * f.mean():5.1f}% | there {s(rv[f])} | elsewhere {s(rv[~f])}")
        ncon = np.asarray(rec["ncon"])[:, 0]
        for lo, hi in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 999)):
            s = (ncon >= lo) & (ncon < hi)
            if s.any():
                print(f"  contacts {lo:2d}-{hi:3d}: {int(s.sum()):5d} states, difference med {np.median(rv[s]):.1e}")
        # the factor of Q = R'R against MuJoCo's mass matrix (with and without the implicit damping term)
        nv, tri = m.nv, np.tril_indices(m.nv)
        d = mujoco.MjData(m)
        eM, eK = [], []
        for i in range(0, len(q), max(1, len(q) // 400)):
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], u[i]
            mujoco.mj_forward(m, d)
            Mf = np.zeros((nv, nv))
            for j in range(nv):   # columns of M (mj_mulM: independent of the qM / M storage of this MuJoCo version)
                e = np.zeros(nv)
                e[j] = 1.0
                col = np.zeros(nv)   # a contiguous output (a column view of Mf is not)
                mujoco.mj_mulM(m, d, col, e)
                Mf[:, j] = col
            Rm = np.zeros((nv, nv))
            Lq = np.asarray(rec["L_Q"])[i, 0].astype(np.float64)
            Rm[tri] = Lq[:len(tri[0])]
            for R in (Rm, Rm.T):
                Qe = R.T @ R
                if np.abs(Qe - Mf).max() < 0.5 * np.abs(Mf).max():
                    break
            nrm = np.linalg.norm(Mf)
            eM.append(np.linalg.norm(Qe - Mf) / nrm)
            ev = np.linalg.eigvalsh(Mf)
            eK.append(ev[-1] / max(ev[0], 1e-30))
        eM, eK = np.array(eM), np.array(eK)
        print(f"  mass matrix: |R'R - M| / |M| med {np.median(eM):.1e} p99 {np.percentile(eM, 99):.1e} max {eM.max():.1e}; "
              f"condition number of M med {np.median(eK):.1e} max {eK.max():.1e}")
    if a.warm_exact:
        _, v1x, _ = eng.contacts(q, v, C["qacc"].astype(np.float32), u)
        rx = rel(v1x, C["qvel"])
        fmt = lambda x: f"med {np.median(x):.1e} p90 {np.percentile(x, 90):.1e} p99 {np.percentile(x, 99):.1e} max {x.max():.1e}"
        print("\nThe engine started at MuJoCo's own acceleration (instead of the previous step's), against MuJoCo:")
        print(f"  usual warm start:  {fmt(rv)}")
        print(f"  MuJoCo's answer:   {fmt(rx)}")
        res["warm_exact"] = dict(usual=float(np.median(rv)), exact=float(np.median(rx)))
    if a.tight:
        mt = m.__copy__()
        mt.opt.ccd_tolerance, mt.opt.ccd_iterations = 1e-12, 1000
        Ct = mj_contacts(mt, q, v, w, u, maxc)
        res["mujoco_vs_tight"], _ = compare(Ct, C, m.npair)
        show("MuJoCo C against MuJoCo C with a converged convex collision", res["mujoco_vs_tight"], names)
        res["engine_vs_tight"], _ = compare(Ct, E, m.npair)
        show("engine against MuJoCo C with a converged convex collision", res["engine_vs_tight"], names)
    if a.noise:
        rng = np.random.default_rng(0)
        for eps in (mjc.NOISE, 1e-13, 1e-15):
            Cn = mj_contacts(m, mjc.jitter(rng, q.astype(np.float64), eps), mjc.jitter(rng, v.astype(np.float64), eps), w, u, maxc)
            res[f"mujoco_vs_noise_{eps:g}"], rn = compare(C, Cn, m.npair)
            show(f"MuJoCo C from states with noise of {eps:g} against MuJoCo C", res[f"mujoco_vs_noise_{eps:g}"], names)
            print(f"  of the 50 states where the engine differs most from MuJoCo: this noise moves MuJoCo by, median "
                  f"{np.median(rn[np.argsort(-rv)[:50]]):.1e}")
    if a.optimality:
        _, rec = eng.taped(q, v, w, u)
        nit, nonc, uns = rec["niter"][:, 0], rec["nonconv"][:, 0], rec["unsupported"][:, 0] != 0
        O, R = optimality(m, q, v, w, u, E, rec["qacc"][:, 0])
        ok = np.isfinite(O).all(1)
        top = np.argsort(-np.where(ok, rv, -1))[:50]
        pc = lambda x: f"med {np.median(x):.1e} p90 {np.percentile(x, 90):.1e} p99 {np.percentile(x, 99):.1e} max {x.max():.1e}"
        print(f"\nThe engine's solution in MuJoCo's objective, on the engine's contacts ({int(ok.sum())} states; solver "
              f"tolerance {m.opt.tolerance:g}, limit {m.opt.iterations} iterations)")
        print(f"  engine: iterations med {np.median(nit[ok]):.0f} p99 {np.percentile(nit[ok], 99):.0f} max {nit[ok].max()}, "
              f"stopped at the limit in {100 * nonc[ok].mean():.2f}% of states, past its buffers in {100 * uns.mean():.2f}%")
        print(f"  MuJoCo: iterations med {np.median(O[ok, 4]):.0f} p99 {np.percentile(O[ok, 4], 99):.0f} max {O[ok, 4].max():.0f}")
        print(f"  cost above the converged minimum, engine: {pc(O[ok, 0])}")
        print(f"  cost above the converged minimum, MuJoCo: {pc(O[ok, 1])}")
        print(f"  gradient norm, engine: {pc(O[ok, 2])}")
        print(f"  gradient norm, MuJoCo: {pc(O[ok, 3])}")
        print(f"  acceleration against the converged one, engine: {pc(O[ok, 5])}")
        print(f"  acceleration against the converged one, MuJoCo: {pc(O[ok, 6])}")
        low = O[ok, 0] < 0
        print(f"  the engine's cost is below the converged solve's in {100 * low.mean():.1f}% of states; the best of that solve "
              f"and a tighter one started at the engine's acceleration is the minimum used next")
        print(f"  cost above the best minimum, engine: {pc(O[ok, 11])}")
        print(f"  cost above the best minimum, MuJoCo: {pc(O[ok, 12])}")
        print(f"  acceleration against the best minimum, engine: {pc(O[ok, 13])}")
        print(f"  acceleration against the best minimum, MuJoCo: {pc(O[ok, 14])}")
        print(f"    in the 50 states where they differ most: engine med {np.median(O[top, 13]):.1e}, MuJoCo med {np.median(O[top, 14]):.1e}")
        print(f"  the 50 states where the engine's velocity differs most from MuJoCo's (median {np.median(rv[top]):.1e}):")
        print(f"    engine: iterations med {np.median(nit[top]):.0f} max {nit[top].max()}, at the limit {int(nonc[top].sum())} "
              f"of 50, past its buffers {int(uns[top].sum())}; MuJoCo iterations med {np.median(O[top, 4]):.0f} max {O[top, 4].max():.0f}")
        print(f"    cost above the minimum: engine med {np.median(O[top, 0]):.1e}, MuJoCo med {np.median(O[top, 1]):.1e}")
        print(f"    gradient norm: engine med {np.median(O[top, 2]):.1e}, MuJoCo med {np.median(O[top, 3]):.1e}")
        print(f"    acceleration against the converged one: engine med {np.median(O[top, 5]):.1e}, MuJoCo med {np.median(O[top, 6]):.1e}")
        print("    ten of them (engine iterations, at limit, MuJoCo iterations, engine cost excess, MuJoCo cost excess, "
              "engine gradient, MuJoCo gradient, engine contacts, rows; MuJoCo contacts, rows, of them equality and friction loss, limits):")
        for i in top[:10]:
            print(f"      {nit[i]:3d} {int(nonc[i])} {O[i, 4]:3.0f}  {O[i, 0]: .2e} {O[i, 1]: .2e}  {O[i, 2]:.2e} {O[i, 3]:.2e}  "
                  f"{rec['ncon'][i, 0]:3d} {rec['nefc'][i, 0]:3d}; {O[i, 10]:3.0f} {O[i, 7]:3.0f} {O[i, 8]:3.0f} {O[i, 9]:3.0f}")
        nr = rec["nefc"][:, 0]
        print(f"  constraint rows: the engine has another number than MuJoCo in {100 * (nr[ok] != O[ok, 7]).mean():.2f}% of states"
              f" (engine minus MuJoCo: min {int((nr[ok] - O[ok, 7]).min())}, max {int((nr[ok] - O[ok, 7]).max())})")
        # the normal force of each contact: the engine's own, and MuJoCo's formula at the engine's acceleration
        fe, fm = R[:, 3], R[:, 4]
        err = np.abs(fe - fm) / (np.abs(fm) + 1e-3 * np.abs(fm).mean() + 1e-9)
        print(f"  normal force per contact, engine's against MuJoCo's at the same acceleration ({len(R)} contacts): "
              f"relative difference {pc(err)}")
        bad = err > 1e-2
        print(f"    contacts off by more than 1%: {int(bad.sum())} ({100 * bad.mean():.2f}%), in {len(set(R[bad, 0].astype(int)))} states")
        if bad.any():
            pr = R[:, 1].astype(int)
            worst = sorted(set(pr[bad]), key=lambda p: -bad[pr == p].sum())[:12]
            for p in worst:
                k = pr == p
                kb = k & bad
                print(f"      {names[p][-44:]:44s} off in {int(kb.sum()):5d} of {int(k.sum()):5d}; there: distance med "
                      f"{np.median(R[kb, 2]): .2e}, engine force med {np.median(fe[kb]):.3g}, MuJoCo med {np.median(fm[kb]):.3g}")
            inb = np.isin(np.arange(len(q)), R[bad, 0].astype(int))
            print(f"    velocity difference, engine against MuJoCo: states with such a contact med {np.median(rv[inb]):.1e}, "
                  f"p99 {np.percentile(rv[inb], 99):.1e}; the other states med {np.median(rv[ok & ~inb]):.1e}, p99 {np.percentile(rv[ok & ~inb], 99):.1e}")
            ib = np.argsort(-err)[:12]
            print("    the twelve worst (state, pair, distance, engine force, MuJoCo force):")
            for j in ib:
                print(f"      {int(R[j, 0]):5d} {names[int(R[j, 1])][-40:]:40s} {R[j, 2]: .3e} {fe[j]: .4g} {fm[j]: .4g}")
    if a.inject:
        vs = mj_injected(m, q, v, w, u, C)
        ok = np.isfinite(vs).all(1)
        print(f"\n(MuJoCo's step from its own contacts, written back, against mj_step: largest velocity difference "
              f"{rel(vs[ok], C['qvel'][ok]).max():.1e} over {int(ok.sum())} states)")
        vi = mj_injected(m, q, v, w, u, E)
        ok = np.isfinite(vi).all(1)
        a_c = rel(vi[ok], C["qvel"][ok])        # the engine's contact numbers in MuJoCo's solver, against MuJoCo
        a_s = rel(E["qvel"][ok], vi[ok])        # the engine against MuJoCo's solver on the same contact numbers
        fmt = lambda x: f"med {np.median(x):.1e} p99 {np.percentile(x, 99):.1e} max {x.max():.1e}"
        print(f"MuJoCo's step from the engine's contacts ({int(ok.sum())} states with the same contact counts)")
        print(f"  engine against MuJoCo:                              {fmt(rv[ok])}")
        print(f"  the contacts' numbers (MuJoCo, engine's contacts, against MuJoCo): {fmt(a_c)}")
        print(f"  the rest (engine against MuJoCo on the engine's contacts):         {fmt(a_s)}")
        top = np.argsort(-rv[ok])[:50]
        print(f"  of the 50 states where the engine differs most: engine {np.median(rv[ok][top]):.1e}, the contacts' "
              f"numbers {np.median(a_c[top]):.1e}, the rest {np.median(a_s[top]):.1e} (medians)")
        if a.attribute:
            ob = {b for b in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) in sc.obj_bodies}
            side = lambda g: "object" if int(m.geom_bodyid[g]) in ob else ("world" if int(m.geom_bodyid[g]) == 0 else "robot")
            kind = {}
            for pid in range(m.npair):
                s = sorted((side(m.pair_geom1[pid]), side(m.pair_geom2[pid])))
                kind[pid] = "-".join(s)
            used = np.unique(C["pair"][C["pair"] >= 0])
            groups = {k: {int(pid) for pid in used if kind[int(pid)] == k} for k in sorted({kind[int(pid)] for pid in used})}
            freq = sorted(used, key=lambda pid: -int((C["pair"] == pid).any(1).sum()))[:8]
            print("  the engine's contacts for one group of pairs at a time, MuJoCo's own for the rest, against MuJoCo:")
            for k, S in list(groups.items()) + [(names[int(pid)], {int(pid)}) for pid in freq]:
                vg = mj_injected(m, q, v, w, u, E, only=S)
                okg = np.isfinite(vg).all(1)
                rg = rel(vg[okg], C["qvel"][okg])
                hit = np.isin(C["pair"][okg], list(S)).any(1)
                print(f"    {k[-44:]:44s} pairs {len(S):4d}  all states {fmt(rg)}  | states with it ({int(hit.sum())}) "
                      f"med {np.median(rg[hit]) if hit.any() else float('nan'):.1e}")
    if a.f32solver:
        Cm = mj_contacts(m, q, v, w, u, maxc, manual=False)
        _, rm = compare(C, Cm, m.npair)
        print(f"\n(the step taken apart against mj_step: largest velocity difference {rm.max():.1e})")
        Cf = mj_contacts(m, q, v, w, u, maxc, manual=True)
        res["mujoco_vs_f32_solver_inputs"], rf = compare(C, Cf, m.npair)
        show("MuJoCo C with its solver's inputs rounded to single precision against MuJoCo C",
             res["mujoco_vs_f32_solver_inputs"], names)
        top = np.argsort(-rv)[:50]
        print(f"  of the 50 states where the engine differs most from MuJoCo: single-precision solver inputs move "
              f"MuJoCo by, median {np.median(rf[top]):.1e}; the engine differs by, median {np.median(rv[top]):.1e}")
        print(f"  rank correlation between the engine's difference and this one, over all states: "
              f"{np.corrcoef(np.argsort(np.argsort(rv)), np.argsort(np.argsort(rf)))[0, 1]:.2f}")
    if a.solver:
        ms = m.__copy__()
        ms.opt.iterations, ms.opt.ls_iterations, ms.opt.tolerance, ms.opt.ls_tolerance = 200, 100, 1e-14, 1e-6
        Cs = mj_contacts(ms, q, v, w, u, maxc)
        res["mujoco_vs_converged_solver"], rs = compare(Cs, C, m.npair)
        show("MuJoCo C against MuJoCo C with a converged solver (200 iterations, tolerance 1e-14)",
             res["mujoco_vs_converged_solver"], names)
        res["engine_vs_converged_solver"], re_ = compare(Cs, E, m.npair)
        show("engine against MuJoCo C with a converged solver", res["engine_vs_converged_solver"], names)
        print("  of the 50 states where the engine differs most from MuJoCo: MuJoCo against its converged self, median "
              f"{np.median(rs[np.argsort(-rv)[:50]]):.1e}; engine against converged MuJoCo, median "
              f"{np.median(re_[np.argsort(-rv)[:50]]):.1e}")
    for i in np.argsort(-rv)[:a.top]:
        t, b = divmod(int(i), B)
        print(f"\n--- t={t} world={b} substep rel {rv[i]:.2e}\n qpos {q[i]}\n qvel {v[i]}")
        for nm, X in (("mujoco", C), ("engine", E)):
            for k in np.nonzero(X["pair"][i] >= 0)[0]:
                print(f"   {nm} {names[X['pair'][i, k]]:10s} dist {X['dist'][i, k]: .3e} pos {X['pos'][i, k]} n {X['normal'][i, k]}")
            print(f"   {nm} qvel1 {X['qvel'][i]}")
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / f"{a.scene}.contacts.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
