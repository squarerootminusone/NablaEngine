"""Where does single precision hurt? One MuJoCo C step from MuJoCo's own GRAB states, three ways, all solved to the minimum:
floor: the state rounded to float32; rows32: double kinematics, but the solver's inputs (constraint Jacobian, D, R, aref,
mass matrix, smooth force) rounded to float32, then an exact double solve (the best a double correction step could do);
kin32: positions rounded before kinematics AND rows rounded (closest emulation of a float engine with an exact solve).
Metric as in validate: max over dofs of |dt * dqacc| / max(|v|, 1)."""
import sys, numpy as np, mujoco
from hoi import scenes, mjc
f32 = lambda x: np.asarray(x, np.float32).astype(np.float64)
def qacc(m, d, q, v, w, u, rows32=False):
    mujoco.mj_resetData(m, d); d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q, v, w, u
    mujoco.mj_fwdPosition(m, d)
    if rows32:
        MM = d.qM if hasattr(d, "qM") else d.M
        MM[:] = f32(MM); mujoco.mj_factorM(m, d)
        n = d.nefc
        for a in (d.efc_J, d.efc_D, d.efc_R):
            a[:] = f32(a)
    mujoco.mj_fwdVelocity(m, d)
    if rows32:
        d.efc_aref[:] = f32(d.efc_aref)
    mujoco.mj_fwdActuation(m, d); mujoco.mj_fwdAcceleration(m, d)
    if rows32:
        d.qfrc_smooth[:] = f32(d.qfrc_smooth); x = d.qfrc_smooth.copy().reshape(1, -1); y = np.zeros_like(x); mujoco.mj_solveM(m, d, y, x); d.qacc_smooth[:] = y.ravel()
    mujoco.mj_fwdConstraint(m, d)
    return d.qacc.copy(), d.ncon
print("mass-matrix fields:", [k for k in dir(mujoco.MjData) if k in ("qM", "M", "qLD", "qLDiagInv")])
for name in sys.argv[1:]:
    sc = scenes.get(name); m0 = mujoco.MjModel.from_xml_string(sc.xml); m = mjc.tight(m0); m.opt.ls_iterations = 100
    T, B, _ = sc.ctrl.shape; ref = mjc.rollout(m0, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    rng = np.random.default_rng(0); idx = rng.choice(T * B, 600, replace=False)
    d = mujoco.MjData(m); dt = m.opt.timestep; out = {"floor": [], "rows32": [], "kin32": []}
    for s in idx:
        t, w_ = divmod(int(s), B)
        q, v, wa, u = ref["qpos"][t, w_], ref["qvel"][t, w_], ref["warm"][t, w_], sc.ctrl[t, w_]
        a0, nc = qacc(m, d, q, v, wa, u)
        if nc == 0: continue
        sc_ = np.maximum(np.abs(v), 1.0)
        rel = lambda a: float(np.max(np.abs(dt * (a - a0)) / sc_))
        out["floor"].append(rel(qacc(m, d, f32(q), f32(v), wa, u)[0]))
        out["rows32"].append(rel(qacc(m, d, q, v, wa, u, rows32=True)[0]))
        out["kin32"].append(rel(qacc(m, d, f32(q), f32(v), wa, u, rows32=True)[0]))
    print(name, "states", len(out["floor"]), " ".join("%s med %.1e p99 %.1e" % (k, np.median(x), np.percentile(x, 99)) for k, x in out.items()))
