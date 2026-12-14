"""Is the float32 solve itself the problem? MuJoCo's primal Newton (pyramidal cones) reimplemented in numpy, run on
MuJoCo's own double constraint rows in float64 and in float32. float64 must reproduce MuJoCo's qacc (check of the
reimplementation); float32 shows what a single-precision solve costs on exact rows. Same metric as validate."""
import sys, numpy as np, mujoco
from hoi import scenes, mjc
EQ, FRIC_DOF, FRIC_TEN, LIM_J, LIM_T, PYR = (mujoco.mjtConstraint.mjCNSTR_EQUALITY, mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF,
    mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON, mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT, mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON,
    mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL)

def dense_J(m, d):
    n = d.nefc
    if not mujoco.mj_isSparse(m):
        return d.efc_J[:n * m.nv].reshape(n, m.nv).copy()
    J = np.zeros((n, m.nv))
    for i in range(n):
        a, k = d.efc_J_rowadr[i], d.efc_J_rownnz[i]
        J[i, d.efc_J_colind[a:a + k]] = d.efc_J[a:a + k]
    return J

def newton(M, a0, J, D, aref, kind, floss, dt, iters=100, ls=60):
    """kind per row: 0 equality (always quadratic), 1 one-sided (contact, limit: active when jar < 0), 2 friction loss
    (quadratic while |D jar| < floss, then a constant force floss)"""
    f = lambda x: x.astype(dt)
    M, a0, J, D, aref, floss = f(M), f(a0), f(J), f(D), f(aref), f(floss)
    def force(jar):
        fq = -D * jar
        quad = (kind == 0) | ((kind == 1) & (jar < 0)) | ((kind == 2) & (np.abs(fq) < floss))
        frc = np.where(quad, fq, np.where(kind == 2, np.clip(fq, -floss, floss), dt(0)))
        return frc.astype(dt), quad
    a = a0.copy()
    for it in range(iters):
        jar = J @ a - aref
        frc, quad = force(jar)
        g = M @ (a - a0) - J.T @ frc
        H = M + (J[quad].T * D[quad]) @ J[quad]
        L = np.linalg.cholesky(H)
        p = -np.linalg.solve(L.T, np.linalg.solve(L, g))
        Jp, Mp, Mr = J @ p, M @ p, M @ (a - a0)
        pMp, pMr = dt(p @ Mp), dt(p @ Mr)
        def dphi(t):
            fr, qd = force(jar + t * Jp)
            return dt(pMr + t * pMp - fr @ Jp), dt(pMp + np.sum(D * qd * Jp * Jp))
        lo, hi, t = dt(0), None, dt(1)
        d0 = dphi(dt(0))[0]
        for _ in range(ls):
            g1, h1 = dphi(t)
            if abs(g1) <= 1e-10 * abs(d0): break
            if g1 < 0: lo = t
            else: hi = t
            tn = t - g1 / h1
            if not (lo < tn and (hi is None or tn < hi)):
                tn = (lo + hi) / 2 if hi is not None else 2 * t
            t = dt(tn)
        a_new = a + t * p
        done = np.all(a_new == a) or (dt == np.float64 and np.max(np.abs(a_new - a)) <= 1e-14 * (1 + np.max(np.abs(a))))
        a = a_new
        if done: break
    return a.astype(np.float64), it

def main():
    for name in sys.argv[1:]:
        sc = scenes.get(name); m0 = mujoco.MjModel.from_xml_string(sc.xml); m = mjc.tight(m0); m.opt.ls_iterations = 100
        print(name, "cone", m.opt.cone, "jacobian sparse", mujoco.mj_isSparse(m))
        T, B, _ = sc.ctrl.shape; ref = mjc.rollout(m0, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
        rng = np.random.default_rng(0); idx = rng.choice(T * B, 400, replace=False)
        d = mujoco.MjData(m); dts = m.opt.timestep; e64, e32, skipped = [], [], 0
        for s in idx:
            t, w_ = divmod(int(s), B)
            mujoco.mj_resetData(m, d)
            d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = ref["qpos"][t, w_], ref["qvel"][t, w_], ref["warm"][t, w_], sc.ctrl[t, w_]
            mujoco.mj_forward(m, d)
            if d.ncon == 0: continue
            ty = d.efc_type[:d.nefc]
            if not np.all(np.isin(ty, [EQ, LIM_J, LIM_T, PYR, FRIC_DOF, FRIC_TEN])):
                skipped += 1; continue
            kind = np.where(ty == EQ, 0, np.where((ty == FRIC_DOF) | (ty == FRIC_TEN), 2, 1))
            floss = d.efc_frictionloss[:d.nefc].copy()
            M = np.zeros((m.nv, m.nv)); e = np.zeros(m.nv); col = np.zeros(m.nv)
            for k in range(m.nv):
                e[:] = 0; e[k] = 1; mujoco.mj_mulM(m, d, col, e); M[:, k] = col
            J = dense_J(m, d); D = d.efc_D[:d.nefc].copy(); aref = d.efc_aref[:d.nefc].copy()
            a64, _ = newton(M, d.qacc_smooth.copy(), J, D, aref, kind, floss, np.float64)
            a32, it = newton(M, d.qacc_smooth.copy(), J, D, aref, kind, floss, np.float32)
            sc_ = np.maximum(np.abs(d.qvel), 1.0)
            e64.append(np.max(np.abs(dts * (a64 - d.qacc)) / sc_)); e32.append(np.max(np.abs(dts * (a32 - d.qacc)) / sc_))
        q = lambda x: "med %.1e p90 %.1e p99 %.1e max %.1e" % (np.median(x), np.percentile(x, 90), np.percentile(x, 99), np.max(x))
        print("  states %d (skipped %d)\n  float64 Newton vs MuJoCo: %s\n  float32 Newton vs MuJoCo: %s" % (len(e64), skipped, q(e64), q(e32)))


if __name__ == "__main__":
    main()
