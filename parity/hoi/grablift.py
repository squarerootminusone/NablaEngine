"""Why the GRAB clips' objects stay on the table in simulation (MuJoCo C, float64, CPU; the engine matches it).

For the windows of a stage 5 GRAB scene in which GRAB's object rises more than LIFT, the clip is replayed in MuJoCo and,
over the frames where GRAB's object is up, the script reports:
  lift      highest rise of the simulated object (GRAB's own rise in brackets)
  ncon      hand-object contacts
  fn/mg     their summed normal force over the object's weight (a two-sided pinch needs about 1 / mu)
  gap       finger servos: mean |target - angle| (rad) and the fraction of finger actuators at their force limit
  ref       the retargeted pose itself (hand at the clip's joint angles and wrist, object at GRAB's pose): hand-object
            contacts and the deepest penetration (mm): how much squeeze a position servo can make from it
and for variants of the scene the fraction of windows where the object is held (within 5 cm of GRAB's object, median
over the frames where GRAB has it up):
  base      the scene as validated
  mu2       hand and object friction 2 instead of 1
  sq<d>     each finger's flexion targets bent further by d rad while the simulated hand touches the object (causal:
            from the simulator's contacts at that control step, not from GRAB's labels)
  light     object mass halved
  grip<s>   (fix 1) the finger targets moved by a computed grip of safety factor s (grip_offsets)
  dep       (fix 1) the retargeted pose with no hand geom inside the object (depenetrate)
  stiff     finger and wrist servos 10 times stiffer and stronger
  ff        (fix 3) velocity feedforward on every servo target (feedforward)
  variants combine with +, e.g. dep+grip4+stiff

  python -m hoi.grablift --scene s5_grab_mug [--windows 24] [--variants base,mu2,sq0.15,sq0.3,light]
"""
import argparse
import json

import mujoco
import numpy as np

from . import scenes
from .scenes import CONTROL_DT

LIFT = 0.03
FLEX = ("FFJ0", "FFJ3", "MFJ0", "MFJ3", "RFJ0", "RFJ3", "LFJ0", "LFJ3", "THJ1", "THJ2")


def grab_windows(sc):
    """GRAB's windows for scene sc, cut to the scene's worlds and its T + 1 frames, with GRAB's object moved by the
    scene's own placement of it (meta obj_shift: `away` and the lift onto tilted or plank terrain, recorded before the
    scene settles, so a hand that knocks the object while settling does not count as placement), so GRAB's object path
    and the scene's object share a frame."""
    from .scenes.scenes5 import DATA
    W = np.load(DATA / sc.meta["obj"] / "windows.npz")
    B, T = sc.qpos0.shape[0], sc.ctrl.shape[0]
    out = {}
    for k in W.files:
        x = np.asarray(W[k])
        out[k] = x[:B, :T + 1] if x.ndim >= 2 and x.shape[0] >= B else x
    assert out["obj_pos"].shape[1] == T + 1, (out["obj_pos"].shape, T)
    shift = np.asarray(sc.meta["obj_shift"], np.float64)
    out["obj_pos"] = out["obj_pos"].astype(np.float64) + shift[:, None]
    return out


def ctrl_bounds(m):
    """The control range per actuator, +-inf for an actuator without one (MuJoCo stores an unlimited range as [0, 0],
    so clipping to actuator_ctrlrange pins such a servo, the six wrist servos here, to zero)."""
    lim = m.actuator_ctrllimited.astype(bool)
    lo = np.where(lim, m.actuator_ctrlrange[:, 0], -np.inf)
    hi = np.where(lim, m.actuator_ctrlrange[:, 1], np.inf)
    return lo, hi


def model(sc, variant):
    tok = set(variant.split("+"))
    m = mujoco.MjModel.from_xml_string(sc.xml)
    ob = m.body("obj").id
    hand = np.array([m.body(int(m.geom_bodyid[g])).name.startswith(("rh_", "base")) for g in range(m.ngeom)])
    objg = m.geom_bodyid == ob
    if "mu2" in tok:   # the converted model's contacts are explicit pairs with their own friction
        m.geom_friction[hand | objg, 0] = 2.0
        for i in range(m.npair):
            g1, g2 = m.pair_geom1[i], m.pair_geom2[i]
            if (hand[g1] and objg[g2]) or (hand[g2] and objg[g1]):
                m.pair_friction[i, :2] = 2.0
    if "stiff" in tok:   # finger and wrist servos 10 times stiffer and stronger, damping by sqrt(10)
        m.actuator_gainprm[:, 0] *= 10.0
        m.actuator_biasprm[:, 1] *= 10.0
        m.actuator_biasprm[:, 2] *= np.sqrt(10.0)
        m.actuator_forcerange *= 10.0
    if "light" in tok:
        m.body_mass[ob] *= 0.5
        m.body_inertia[ob] *= 0.5
    return m, ob, hand, objg


def grip_offsets(sc, W, b, safety, mu=None, near=0.003, ramp=5, qref=None, ctrl=None, variant="base"):
    """(fix 1) Servo-target offsets (T, nu) for window b that squeeze the object with a computed grip. At each GRAB frame
    the hand is put at the retargeted pose and the object at GRAB's pose; every hand-object contact within `near` gets
    the normal force safety * m |a + g| / (mu * n) (a: the object's acceleration in GRAB, n: the contacts), mapped to
    finger joint torques through the contact Jacobian (tau = J^T f), and the finger servo targets are moved by the
    least-squares du with moment^T diag(kp) du = tau (tendon-coupled joints included). Ramped in over `ramp` steps.
    qref (T + 1, finger joints) and ctrl (T, nu): the window's pose and controls (default: the clip's). Sized for the
    variant's model (its servo gains, the object's mass, and mu: by default the smallest hand-object pair friction)."""
    qref = W["q"][b] if qref is None else qref
    ctrl = sc.ctrl[:, b] if ctrl is None else ctrl
    m, ob, hand, objg = model(sc, variant)
    ho = []
    for i in range(m.npair):   # report hand-object pairs up to `near` apart (MuJoCo reports dist < margin)
        g1, g2 = m.pair_geom1[i], m.pair_geom2[i]
        if (hand[g1] and objg[g2]) or (hand[g2] and objg[g1]):
            m.pair_margin[i] = near
            ho.append(i)
    if mu is None:
        mu = float(m.pair_friction[ho, 0].min()) if ho else 1.0
    r = mujoco.MjData(m)
    hj = [j for j in range(m.njnt) if m.joint(j).name.startswith("rh_") and "WRJ" not in m.joint(j).name
          and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    dofs = np.array([m.jnt_dofadr[j] for j in hj])
    base = {n: m.joint(f"base_{n}").id for n in ("x", "y", "z", "rx", "ry", "rz")}
    bact = {n: m.actuator(f"base_a{n}").id for n in base}
    fing = np.array([i for i in range(m.nu) if m.actuator(i).name.startswith("rh_A_")])
    kp = m.actuator_gainprm[fing, 0]
    oa = m.jnt_qposadr[m.joint("obj").id]
    T = sc.ctrl.shape[0]
    mass = m.body_mass[ob]
    p = W["obj_pos"][b].astype(np.float64)
    acc = np.gradient(np.gradient(p, 0.02, axis=0), 0.02, axis=0)
    load = mass * np.linalg.norm(acc + np.array([0, 0, 9.81]), axis=1)
    jac = np.zeros((3, m.nv))
    mom = np.zeros((m.nu, m.nv))
    out = np.zeros((T, m.nu))
    for t in range(T):
        k = t + 1
        r.qpos[:] = sc.qpos0[b]
        for i, j in enumerate(hj):
            r.qpos[m.jnt_qposadr[j]] = qref[k, i]
        for n, j in base.items():
            r.qpos[m.jnt_qposadr[j]] = ctrl[t, bact[n]]
        r.qpos[oa:oa + 3] = W["obj_pos"][b, k]
        r.qpos[oa + 3:oa + 7] = W["obj_quat"][b, k] / np.linalg.norm(W["obj_quat"][b, k])
        mujoco.mj_forward(m, r)
        cons = []
        for i in range(r.ncon):
            c = r.contact[i]
            g1, g2 = c.geom
            if c.dist < near and ((hand[g1] and objg[g2]) or (hand[g2] and objg[g1])):
                hg, sgn = (g1, 1.0) if hand[g1] else (g2, -1.0)   # the normal points from geom1 to geom2
                cons.append((hg, sgn * c.frame[:3], c.pos.copy()))
        # one squeezing contact per finger (its deepest), the palm left out: the load shared by the touching fingers
        per = {}
        for hg, nrm, pos in cons:
            bn = m.body(int(m.geom_bodyid[hg])).name
            fg = next((f for f in ("th", "ff", "mf", "rf", "lf") if bn.startswith("rh_" + f)), None)
            if fg is not None:
                per.setdefault(fg, []).append((hg, nrm, pos))
        if not per:
            continue
        fn = safety * load[k] / (mu * len(per))
        tau = np.zeros(m.nv)
        for fg, cs in per.items():
            hg, nrm, pos = cs[0]
            mujoco.mj_jac(m, r, jac, None, pos, int(m.geom_bodyid[hg]))
            tau += jac.T @ (nrm * fn)   # the finger pushes into the object
        if r.actuator_moment.shape == (m.nu, m.nv):
            mom[:] = r.actuator_moment
        else:
            mujoco.mju_sparse2dense(mom, r.actuator_moment, r.moment_rownnz, r.moment_rowadr, r.moment_colind)
        A = mom[np.ix_(fing, dofs)].T * kp[None, :]
        du, *_ = np.linalg.lstsq(A, tau[dofs], rcond=None)
        out[t, fing] = du
    on = np.abs(out).sum(1) > 0
    run_len = np.zeros(T)
    for t in range(T):
        run_len[t] = (run_len[t - 1] + 1) if on[t] and t else float(on[t])
    return out * np.minimum(run_len, ramp)[:, None] / ramp


def depenetrate(sc, W, b, iters=12, lam=1e-4, allow=0.0005, wrist_cost=4.0):
    """(fix 1, part 1) The retargeted pose of window b with no hand geom inside the object: per GRAB frame the hand at
    the retargeted pose and the object at GRAB's pose, then damped least-squares steps on the finger joints and the
    six wrist joints along the contact normals until every hand-object contact is at most `allow` deep (the
    retargeter's own contact band). Wrist motion costs wrist_cost times a finger joint's. Returns the pose (T + 1,
    finger joints) and the controls (T, nu): finger targets moved by each actuator's change of length (tendon-coupled
    joints included), wrist targets at the corrected wrist."""
    m, ob, hand, objg = model(sc, "base")
    r = mujoco.MjData(m)
    hj = [j for j in range(m.njnt) if m.joint(j).name.startswith("rh_") and "WRJ" not in m.joint(j).name
          and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = ("x", "y", "z", "rx", "ry", "rz")
    bj = [m.joint(f"base_{n}").id for n in names]
    bact = [m.actuator(f"base_a{n}").id for n in names]
    var = hj + bj
    qa = np.array([m.jnt_qposadr[j] for j in var])
    da = np.array([m.jnt_dofadr[j] for j in var])
    cost = np.r_[np.ones(len(hj)), np.full(len(bj), wrist_cost)]
    lo = np.array([m.jnt_range[j, 0] if m.jnt_limited[j] else -np.inf for j in var])
    hi = np.array([m.jnt_range[j, 1] if m.jnt_limited[j] else np.inf for j in var])
    fing = np.array([i for i in range(m.nu) if m.actuator(i).name.startswith("rh_A_")])
    oa = m.jnt_qposadr[m.joint("obj").id]
    T = sc.ctrl.shape[0]
    jac = np.zeros((3, m.nv))
    qnew = W["q"][b].astype(np.float64).copy()
    cnew = sc.ctrl[:, b].astype(np.float64).copy()
    resid, shift = [], []
    for k in range(T + 1):
        t = max(k - 1, 0)
        r.qpos[:] = sc.qpos0[b]
        for i, j in enumerate(hj):
            r.qpos[m.jnt_qposadr[j]] = W["q"][b, k, i]
        for i, j in enumerate(bj):
            r.qpos[m.jnt_qposadr[j]] = sc.ctrl[t, b, bact[i]]
        r.qpos[oa:oa + 3] = W["obj_pos"][b, k]
        r.qpos[oa + 3:oa + 7] = W["obj_quat"][b, k] / np.linalg.norm(W["obj_quat"][b, k])
        mujoco.mj_forward(m, r)
        len0 = r.actuator_length.copy()
        for _ in range(iters):
            rows, rhs = [], []
            for i in range(r.ncon):
                c = r.contact[i]
                g1, g2 = c.geom
                if c.dist < -allow and ((hand[g1] and objg[g2]) or (hand[g2] and objg[g1])):
                    hg, sgn = (g1, -1.0) if hand[g1] else (g2, 1.0)   # d(dist) = sgn * n . d(p_hand)
                    mujoco.mj_jac(m, r, jac, None, c.pos, int(m.geom_bodyid[hg]))
                    rows.append(sgn * (c.frame[:3] @ jac[:, da]))
                    rhs.append(-c.dist - allow)
            if not rows:
                break
            A, y = np.array(rows), np.array(rhs)
            Aw = A / cost[None, :]
            dq = (Aw.T @ np.linalg.solve(Aw @ Aw.T + lam * np.eye(len(y)), y)) / cost
            r.qpos[qa] = np.clip(r.qpos[qa] + dq, lo, hi)
            mujoco.mj_forward(m, r)
        ds = [-r.contact[i].dist for i in range(r.ncon) if (hand[r.contact[i].geom[0]] and objg[r.contact[i].geom[1]])
              or (hand[r.contact[i].geom[1]] and objg[r.contact[i].geom[0]])]
        resid.append(max(ds + [0.0]) * 1000)
        shift.append(np.linalg.norm([r.qpos[m.jnt_qposadr[j]] - sc.ctrl[t, b, bact[i]] for i, j in enumerate(bj[:3])]) * 1000)
        for i, j in enumerate(hj):
            qnew[k, i] = r.qpos[m.jnt_qposadr[j]]
        if k:
            cnew[t, fing] = sc.ctrl[t, b, fing] + (r.actuator_length[fing] - len0[fing])
            cnew[t, bact] = r.qpos[[m.jnt_qposadr[j] for j in bj]]
    lo_c, hi_c = ctrl_bounds(m)
    depenetrate.last = (float(np.median(resid)), float(np.percentile(resid, 95)), float(np.median(shift)), float(np.percentile(shift, 95)))
    return qnew, np.clip(cnew, lo_c, hi_c)


def feedforward(m, C, dt):
    """(fix 3) Velocity feedforward for position servos: each target moved ahead by tau * its velocity, tau =
    (actuator damping kv + the joint's damping) / kp, which is the lag of a position servo whose damping acts on the
    joint's own velocity (steady lag = tau * speed). Tendon actuators take the mean damping of their joints."""
    kp = m.actuator_gainprm[:, 0]
    kv = -m.actuator_biasprm[:, 2]
    jd = np.zeros(m.nu)
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            jd[a] = m.dof_damping[m.jnt_dofadr[m.actuator_trnid[a, 0]]]
        elif m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_TENDON:
            t = m.actuator_trnid[a, 0]
            js = [m.wrap_objid[w] for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t])
                  if m.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT]
            jd[a] = np.mean([m.dof_damping[m.jnt_dofadr[j]] for j in js]) if js else 0.0
    tau = np.where(kp > 0, (kv + jd) / np.maximum(kp, 1e-9), 0.0)
    v = np.gradient(C, dt, axis=0)
    return C + tau[None, :] * v


def run(sc, W, wins, variant):
    m, ob, hand, objg = model(sc, variant)
    d = mujoco.MjData(m)
    aname = [m.actuator(i).name for i in range(m.nu)]
    fing = [i for i, n in enumerate(aname) if n.startswith("rh_A_")]
    flex = [i for i, n in enumerate(aname) if n.startswith("rh_A_") and n.endswith(FLEX)]
    lo, hi = ctrl_bounds(m)
    sq = next((float(x[2:]) for x in variant.split("+") if x.startswith("sq")), 0.0)
    oa = m.jnt_qposadr[m.joint("obj").id]
    T = sc.ctrl.shape[0]
    f = np.zeros(6)
    rows = []
    for b in wins:
        z0g = W["obj_pos"][b, 0, 2]
        up = W["obj_pos"][b, 1:T + 1, 2] - z0g > LIFT      # GRAB frames t + 1 with the object up
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = sc.qpos0[b], sc.qvel0[b]
        mujoco.mj_forward(m, d)
        z0 = d.qpos[oa + 2]
        lift, nc, fn, gap, sat, berr, touching, trk = 0.0, [], [], [], [], [], False, []
        C = sc.ctrl[:, b].astype(np.float64)
        G = None
        tok = variant.split("+")
        gs = next((float(x[4:]) for x in tok if x.startswith("grip")), None)
        qd = None
        if "dep" in tok:
            qd, C = depenetrate(sc, W, b)
            if False: print(f"    w{b}: overlap left median {depenetrate.last[0]:.2f} / p95 {depenetrate.last[1]:.2f} mm, wrist moved "
                  f"median {depenetrate.last[2]:.1f} / p95 {depenetrate.last[3]:.1f} mm", flush=True)
        if gs is not None:
            G = grip_offsets(sc, W, b, gs, qref=qd, ctrl=C if qd is not None else None, variant=variant)
        if "ff" in tok:
            C = feedforward(m, C, CONTROL_DT)
        for t in range(T):
            u = C[t].copy()
            if G is not None:
                u = np.clip(u + G[t], lo, hi)
            if sq and touching:
                u[flex] = np.clip(u[flex] + sq, lo[flex], hi[flex])
            d.ctrl[:] = u
            for _ in range(sc.substeps):
                mujoco.mj_step(m, d)
            lift = max(lift, d.qpos[oa + 2] - z0)
            n, s = 0, 0.0
            for i in range(d.ncon):
                g1, g2 = d.contact[i].geom
                if (hand[g1] and objg[g2]) or (hand[g2] and objg[g1]):
                    mujoco.mj_contactForce(m, d, i, f)
                    n += 1
                    s += f[0]
            touching = n > 0
            if up[t]:
                trk.append(np.linalg.norm(d.qpos[oa:oa + 3] - W["obj_pos"][b, t + 1]))
                nc.append(n)
                fn.append(s / (m.body_mass[ob] * 9.81))
                qa = [d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] if m.actuator_trntype[i] == 0 else np.nan for i in fing]
                gap.append(np.nanmean(np.abs(np.array(qa) - u[fing])))
                fr = m.actuator_forcerange[fing]
                sat.append(np.mean(np.abs(d.actuator_force[fing]) >= 0.98 * np.abs(fr).max(1)))
        rows.append(dict(win=int(b), track=float(np.median(trk)) if trk else float("nan"), gmax=float(np.abs(G).max()) if G is not None else 0.0, lift=lift, glift=float(W["obj_pos"][b, :, 2].max() - z0g),
                         ncon=float(np.mean(nc)) if nc else 0.0, fn_mg=float(np.mean(fn)) if fn else 0.0,
                         gap=float(np.nanmean(gap)) if gap else 0.0, sat=float(np.mean(sat)) if sat else 0.0))
    return rows


def reference(sc, W, wins):
    """The retargeted pose put exactly where GRAB has it: hand-object contacts and deepest penetration (mm)."""
    m, ob, hand, objg = model(sc, "base")
    d = mujoco.MjData(m)
    hj = [j for j in range(m.njnt) if m.joint(j).name.startswith("rh_") and "WRJ" not in m.joint(j).name
          and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    base = {n: m.joint(f"base_{n}").id for n in ("x", "y", "z", "rx", "ry", "rz")}
    bact = {n: m.actuator(f"base_a{n}").id for n in base}
    oa = m.jnt_qposadr[m.joint("obj").id]
    T = sc.ctrl.shape[0]
    out = []
    per = {}
    for b in wins:
        up = np.nonzero(W["obj_pos"][b, 1:T + 1, 2] - W["obj_pos"][b, 0, 2] > LIFT)[0]
        nc, dep = [], []
        for t in up:
            d.qpos[:] = sc.qpos0[b]
            for k, j in enumerate(hj):
                d.qpos[m.jnt_qposadr[j]] = W["q"][b, t + 1, k]
            for n, j in base.items():
                d.qpos[m.jnt_qposadr[j]] = sc.ctrl[t, b, bact[n]]
            d.qpos[oa:oa + 3] = W["obj_pos"][b, t + 1]
            d.qpos[oa + 3:oa + 7] = W["obj_quat"][b, t + 1] / np.linalg.norm(W["obj_quat"][b, t + 1])
            mujoco.mj_forward(m, d)
            ds = [d.contact[i].dist for i in range(d.ncon)
                  if (hand[d.contact[i].geom[0]] and objg[d.contact[i].geom[1]])
                  or (hand[d.contact[i].geom[1]] and objg[d.contact[i].geom[0]])]
            nc.append(len(ds))
            dep.append(-min(ds) * 1000 if ds else np.nan)
            for i in range(d.ncon):   # deepest overlap per hand body
                g1, g2 = d.contact[i].geom
                hg = g1 if hand[g1] and objg[g2] else g2 if hand[g2] and objg[g1] else None
                if hg is not None:
                    bn = m.body(int(m.geom_bodyid[hg])).name
                    per.setdefault(bn, []).append(-d.contact[i].dist * 1000)
        out.append(dict(win=int(b), ref_ncon=float(np.mean(nc)) if nc else 0.0,
                        ref_pen_mm=float(np.nanmedian(dep)) if np.isfinite(dep).any() else float("nan"),
                        ref_touch=float(np.mean(np.array(nc) > 0)) if nc else 0.0))
    print("  ref overlap by hand body (contacts, median / 90th percentile mm): " + ", ".join(
        f"{k} {len(v)} {np.median(v):.1f}/{np.percentile(v, 90):.1f}" for k, v in sorted(per.items(), key=lambda kv: -np.median(kv[1]))))
    return out


def timeline(sc, W, wins):
    """Per window, at the start, at GRAB's first hand-object contact, at the lift onset (GRAB's object 1 cm up) and
    0.3 s and 1 s after it: the object's position in the palm frame against GRAB's (mm), the palm against the retargeted
    palm (mm), the hand-object contacts and their normal force over the weight. MuJoCo C, the scene as validated."""
    m, ob, hand, objg = model(sc, "base")
    d, r = mujoco.MjData(m), mujoco.MjData(m)
    palm = m.body("base_rz").id   # the converter fuses forearm, wrist and palm into the base's last body
    hj = [j for j in range(m.njnt) if m.joint(j).name.startswith("rh_") and "WRJ" not in m.joint(j).name
          and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    base = {n: m.joint(f"base_{n}").id for n in ("x", "y", "z", "rx", "ry", "rz")}
    bact = {n: m.actuator(f"base_a{n}").id for n in base}
    oa = m.jnt_qposadr[m.joint("obj").id]
    T = sc.ctrl.shape[0]
    f = np.zeros(6)

    def hand_obj(dd):
        n, s = 0, 0.0
        for i in range(dd.ncon):
            g1, g2 = dd.contact[i].geom
            if (hand[g1] and objg[g2]) or (hand[g2] and objg[g1]):
                mujoco.mj_contactForce(m, dd, i, f)
                n, s = n + 1, s + f[0]
        return n, s / (m.body_mass[ob] * 9.81)

    def ref(b, k):   # GRAB frame k (0..T): the retargeted hand and GRAB's object
        r.qpos[:] = sc.qpos0[b]
        for i, j in enumerate(hj):
            r.qpos[m.jnt_qposadr[j]] = W["q"][b, k, i]
        for n, j in base.items():
            r.qpos[m.jnt_qposadr[j]] = sc.ctrl[max(k - 1, 0), b, bact[n]]
        r.qpos[oa:oa + 3] = W["obj_pos"][b, k]
        r.qpos[oa + 3:oa + 7] = W["obj_quat"][b, k] / np.linalg.norm(W["obj_quat"][b, k])
        mujoco.mj_forward(m, r)

    rel = lambda dd: dd.xmat[palm].reshape(3, 3).T @ (dd.xpos[ob] - dd.xpos[palm])
    print("  timeline (object in palm vs GRAB mm | palm vs retargeted mm | sim contacts, fn/mg | GRAB-pose contacts):")
    for b in wins:
        z = W["obj_pos"][b, :, 2] - W["obj_pos"][b, 0, 2]
        con = [hand_obj((ref(b, k), r)[1])[0] > 0 for k in range(T + 1)]
        k_c = next((k for k in range(T + 1) if con[k]), None)
        k_l = next((k for k in range(T + 1) if z[k] > 0.01), None)
        marks = {0: "start"}
        if k_c is not None:
            marks.setdefault(k_c, "contact")
        if k_l is not None:
            for dk, lab in ((0, "lift"), (15, "lift+0.3s"), (50, "lift+1s")):
                if k_l + dk <= T:
                    marks.setdefault(k_l + dk, lab)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = sc.qpos0[b], sc.qvel0[b]
        mujoco.mj_forward(m, d)
        out = []
        for k in range(T + 1):
            if k:
                d.ctrl[:] = sc.ctrl[k - 1, b]
                for _ in range(sc.substeps):
                    mujoco.mj_step(m, d)
            if k in marks:
                ref(b, k)
                n, fm = hand_obj(d)
                nr = hand_obj(r)[0]
                out.append(f"{marks[k]}@{k * 0.02:.2f}s {np.linalg.norm(rel(d) - rel(r)) * 1000:4.0f} | "
                           f"{np.linalg.norm(d.xpos[palm] - r.xpos[palm]) * 1000:3.0f} | {n:2d} {fm:5.2f} | {nr:2d}")
        print(f"   w{b:2d} GRAB rise {z.max() * 100:4.1f} cm: " + ";  ".join(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--windows", type=int, default=24)
    ap.add_argument("--variants", default="base,mu2,sq0.15,sq0.3,light")
    ap.add_argument("--out")
    ap.add_argument("--timeline", action="store_true")
    a = ap.parse_args()
    sc = scenes.get(a.scene)
    from .scenes.scenes5 import DATA
    W = grab_windows(sc)
    B = sc.qpos0.shape[0]
    rise = W["obj_pos"][:B, :, 2].max(1) - W["obj_pos"][:B, 0, 2]
    wins = [int(b) for b in np.argsort(-rise) if rise[b] > LIFT][:a.windows]
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    fa = [i for i in range(m0.nu) if m0.actuator(i).name.startswith("rh_A_")]
    print(f"{a.scene}: object {sc.meta['obj']} mass {m0.body_mass[m0.body('obj').id]:.3f} kg; {len(wins)} of {B} windows "
          f"rise > {LIFT * 100:.0f} cm in GRAB; finger kp {np.round(m0.actuator_gainprm[fa, 0], 1).tolist()[:4]}..., "
          f"force limits {np.round(np.abs(m0.actuator_forcerange[fa]).max(1), 1).tolist()[:4]}...")
    ref = reference(sc, W, wins)
    print(f"  ref (retargeted pose at GRAB's object pose, frames with the object up): touching in "
          f"{np.mean([r['ref_touch'] for r in ref]):.0%} of frames, {np.mean([r['ref_ncon'] for r in ref]):.1f} contacts, "
          f"median deepest penetration {np.nanmedian([r['ref_pen_mm'] for r in ref]):.2f} mm")
    res = {"ref": ref}
    if a.timeline:
        timeline(sc, W, wins)
    for v in [x for x in a.variants.split(",") if x]:
        rows = run(sc, W, wins, v)
        res[v] = rows
        ok = np.mean([r["track"] < 0.05 for r in rows])   # held: the object within 5 cm of GRAB's while GRAB has it up
        print(f"  {v:7s} held {ok:5.0%}  track {np.median([r['track'] for r in rows]) * 100:5.1f} cm  lift {np.median([r['lift'] for r in rows]) * 100:5.1f} cm "
              f"(GRAB {np.median([r['glift'] for r in rows]) * 100:.1f})  ncon {np.mean([r['ncon'] for r in rows]):4.1f}  "
              f"fn/mg {np.median([r['fn_mg'] for r in rows]):5.2f}  gap {np.mean([r['gap'] for r in rows]):.3f} rad  "
              f"sat {np.mean([r['sat'] for r in rows]):.0%}  grip offset max {np.median([r['gmax'] for r in rows]):.3f} rad", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
