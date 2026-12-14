"""Does MuJoCo's 'tight' solve reach its own minimum where fingers press on each other? Pyramidal phone states:
the numpy Newton minimum (float64, exact line search) against MuJoCo started from it with a small offset, under three
settings. Costs in MuJoCo's scaled units (its tolerance's)."""
import numpy as np, mujoco
from hoi import scenes, mjc
from hoi.contacts_check import objective
import importlib.util, sys
from hoi import precision_solve as ns   # the numpy MuJoCo Newton (its script part runs only under __main__)
sc = scenes.get("s5_grab_phone_pyramidal"); m0 = mujoco.MjModel.from_xml_string(sc.xml)
T, B, _ = sc.ctrl.shape; ref = mjc.rollout(m0, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
def variant(**kw):
    mm = m0.__copy__()
    for k, v in kw.items(): setattr(mm.opt, k, v)
    return mm
V = {"default": variant(), "tight (ls_tol 1e-12)": mjc.tight(m0), "tight, ls_tol 0.01": variant(iterations=200, tolerance=1e-12, ls_iterations=100)}
V["tight (ls_tol 1e-12)"].opt.ls_iterations = 100
scale = 1.0 / (m0.stat.meaninertia * m0.nv); rng = np.random.default_rng(1)
res = {k: [] for k in V}; resA = {k: [] for k in V}
d = mujoco.MjData(m0); n = 0
for s in rng.choice(T * B, 1500, replace=False):
    t, w = divmod(int(s), B)
    mujoco.mj_resetData(m0, d); d.qpos[:], d.qvel[:], d.ctrl[:] = ref["qpos"][t, w], ref["qvel"][t, w], sc.ctrl[t, w]
    mujoco.mj_forward(m0, d)
    ty = d.efc_type[:d.nefc]
    # finger-on-finger states only
    hand = lambda g: mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_GEOM, g).startswith("rh_")
    if not any(hand(c.geom[0]) and hand(c.geom[1]) for c in d.contact[:d.ncon]): continue
    kind = np.where(ty == ns.EQ, 0, np.where((ty == ns.FRIC_DOF) | (ty == ns.FRIC_TEN), 2, 1))
    M = np.zeros((m0.nv, m0.nv)); e = np.zeros(m0.nv); col = np.zeros(m0.nv)
    for k in range(m0.nv): e[:] = 0; e[k] = 1; mujoco.mj_mulM(m0, d, col, e); M[:, k] = col
    aN, _ = ns.newton(M, d.qacc_smooth.copy(), ns.dense_J(m0, d), d.efc_D[:d.nefc].copy(), d.efc_aref[:d.nefc].copy(), kind, d.efc_frictionloss[:d.nefc].copy(), np.float64, iters=300)
    cN, _ = objective(m0, d, aN)
    for k, mm in V.items():
        for start, R in (("offset", res), ("smooth", resA)):
            dd = mujoco.MjData(mm); dd.qpos[:], dd.qvel[:], dd.ctrl[:] = d.qpos, d.qvel, d.ctrl
            dd.qacc_warmstart[:] = aN + 1e-3 * rng.standard_normal(m0.nv) if start == "offset" else 0
            mujoco.mj_forward(mm, dd)
            c, _ = objective(m0, d, dd.qacc)
            R[k].append((scale * (c - cN), np.max(np.abs(m0.opt.timestep * (dd.qacc - aN)) / np.maximum(np.abs(d.qvel), 1))))
    n += 1
    if n >= 150: break
print("states with finger-on-finger contact:", n)
for lab, R in (("started near the minimum", res), ("started from qacc_smooth", resA)):
    print(lab)
    for k, x in R.items():
        x = np.array(x)
        print("  %-22s cost above numpy minimum: med %.1e p90 %.1e max %.1e (below it in %.0f%%) | distance (velocity metric) med %.1e p90 %.1e" % (
            k, np.median(x[:, 0]), np.percentile(x[:, 0], 90), x[:, 0].max(), 100 * (x[:, 0] < -1e-12).mean(), np.median(x[:, 1]), np.percentile(x[:, 1], 90)))
