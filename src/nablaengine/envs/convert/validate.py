"""Sensor retargeting and post-conversion MuJoCo parity checks for nablaengine.envs.convert."""
import copy

import mujoco
import numpy as np

from .rewrite import J, _is_general

D = mujoco.mjtDisableBit
_FRAME_SENSORS = {int(getattr(mujoco.mjtSensor, f"mjSENS_FRAME{k}")) for k in (
    "POS", "QUAT", "XAXIS", "YAXIS", "ZAXIS", "LINVEL", "ANGVEL", "LINACC", "ANGACC")}


def _retarget_sensors(spec, m0, static, notes):
    O = mujoco.mjtObj
    bodyish = (int(O.mjOBJ_BODY), int(O.mjOBJ_XBODY))
    cut = (int(mujoco.mjtSensor.mjSENS_FORCE), int(mujoco.mjtSensor.mjSENS_TORQUE))
    kept, moved, dropped, sites = [], [], [], {}
    for i, se in enumerate(list(spec.sensors)):
        slots = [k for k, (ot, on) in enumerate(((se.objtype, se.objname), (se.reftype, se.refname)))
                 if int(ot) in bodyish and on in static]
        if int(se.type) in cut and m0.body(int(m0.site_bodyid[mujoco.mj_name2id(m0, O.mjOBJ_SITE, se.objname)])
                                           ).name in static:
            slots = [None]
        if not slots:
            kept.append(i)
            continue
        if int(se.type) not in _FRAME_SENSORS or None in slots:
            dropped.append(se.name or str(i))
            spec.delete(se)
            continue
        for k in slots:
            ot, on = (se.objtype, se.objname) if k == 0 else (se.reftype, se.refname)
            inertial = int(ot) == int(O.mjOBJ_BODY)
            key = (on, inertial)
            if key not in sites:
                b = mujoco.mj_name2id(m0, O.mjOBJ_BODY, on)
                nm = f"{on}__{'inertial' if inertial else 'frame'}"
                sites[key] = nm
                spec.body(on).add_site(name=nm, pos=list(map(float, m0.body_ipos[b])) if inertial else [0.0] * 3,
                                       quat=list(map(float, m0.body_iquat[b])) if inertial else [1.0, 0, 0, 0],
                                       group=5)
            if k == 0:
                se.objtype, se.objname = O.mjOBJ_SITE, sites[key]
            else:
                se.reftype, se.refname = O.mjOBJ_SITE, sites[key]
        kept.append(i)
        moved.append(i)
    if moved:
        notes.append(f"sensors on jointless bodies: {len(moved)} frame sensors now on sites at the same frames ("
                     f"{', '.join(sorted(sites.values()))}), so the bodies fuse")
    if dropped:
        notes.append(f"sensors on jointless bodies dropped (subtree, distance or force / torque sensors: the bodies "
                     f"fuse): {dropped}")
    return kept, moved


def _check_sensors(m0, m, kept, moved, nstate=8, seed=3):
    assert m.nsensor == len(kept), "sensors: the converted model's count differs"
    rng = np.random.default_rng(seed)
    d0, d1 = mujoco.MjData(m0), mujoco.MjData(m)
    for _ in range(nstate):
        q = m0.qpos0.copy()
        for j in range(m0.njnt):
            if int(m0.jnt_type[j]) in (J.mjJNT_HINGE, J.mjJNT_SLIDE):
                lo, hi = m0.jnt_range[j] if m0.jnt_limited[j] else (-1.0, 1.0)
                q[m0.jnt_qposadr[j]] = rng.uniform(lo, hi)
        v = rng.normal(size=m0.nv)
        for dd in (d0, d1):
            dd.qpos[:], dd.qvel[:] = q, v
            dd.ctrl[:] = 0.0
        mujoco.mj_forward(m0, d0)
        mujoco.mj_forward(m, d1)
        for i in moved:
            k = kept.index(i)
            a0, a1, n = int(m0.sensor_adr[i]), int(m.sensor_adr[k]), int(m0.sensor_dim[i])
            x0, x1 = d0.sensordata[a0:a0 + n], d1.sensordata[a1:a1 + n]
            if int(m0.sensor_type[i]) == int(mujoco.mjtSensor.mjSENS_FRAMEQUAT) and np.dot(x0, x1) < 0:
                x1 = -x1
            assert np.allclose(x0, x1, rtol=1e-7, atol=1e-9), \
                f"sensor {m0.sensor(i).name or i}: the retargeted sensor's values differ"


def _check_general_actuators(m0, m, nstate=16, seed=2):
    gen = [a for a in range(m0.nu) if _is_general(m0, a)]
    for f in ("actuator_lengthrange", "actuator_dynprm", "actuator_gear", "actuator_actadr", "actuator_actnum"):
        x0, x1 = np.asarray(getattr(m0, f))[gen], np.asarray(getattr(m, f))[gen]
        assert np.array_equal(x0, x1), f"to_engine: {f} of the general actuators differs"
    rng = np.random.default_rng(seed)
    d0, d1 = mujoco.MjData(m0), mujoco.MjData(m)
    for _ in range(nstate):
        mujoco.mj_resetData(m0, d0)
        for j in range(m0.njnt):
            if int(m0.jnt_type[j]) in (int(J.mjJNT_HINGE), int(J.mjJNT_SLIDE)):
                d0.qpos[m0.jnt_qposadr[j]] += 0.2 * rng.standard_normal()
        d0.qvel[:] = 0.5 * rng.standard_normal(m0.nv)
        d0.ctrl[:] = rng.uniform(-0.2, 1.2, m0.nu)
        d0.act[:] = rng.uniform(-0.1, 1.1, m0.na)
        mujoco.mj_resetData(m, d1)
        d1.qpos[:], d1.qvel[:], d1.ctrl[:], d1.act[:] = d0.qpos, d0.qvel, d0.ctrl, d0.act
        mujoco.mj_forward(m0, d0)
        mujoco.mj_forward(m, d1)
        for nm, x0, x1 in (("actuator_length", d0.actuator_length[gen], d1.actuator_length[gen]),
                           ("actuator_velocity", d0.actuator_velocity[gen], d1.actuator_velocity[gen]),
                           ("actuator_force", d0.actuator_force[gen], d1.actuator_force[gen]),
                           ("act_dot", d0.act_dot, d1.act_dot)):
            sc = max(1.0, float(np.abs(x0).max(initial=0.0)))
            assert np.abs(x0 - x1).max(initial=0.0) <= 1e-7 * sc, f"to_engine: {nm} of the general actuators differs"


def _check_equalities(m0, m, notes, nstate=16, seed=0):
    if m0.neq != m.neq or int(m0.opt.disableflags) & int(D.mjDSBL_EQUALITY | D.mjDSBL_CONSTRAINT):
        return
    rng = np.random.default_rng(seed)
    d0, d = mujoco.MjData(m0), mujoco.MjData(m)
    for _ in range(nstate):
        q = m0.qpos0.copy()
        for j in range(m0.njnt):
            if int(m0.jnt_type[j]) in (J.mjJNT_HINGE, J.mjJNT_SLIDE):
                lo, hi = m0.jnt_range[j] if m0.jnt_limited[j] else (-1.0, 1.0)
                q[m0.jnt_qposadr[j]] = rng.uniform(lo, hi)
        d0.qpos[:] = q
        d.qpos[:] = q
        mujoco.mj_forward(m0, d0)
        mujoco.mj_forward(m, d)
        e0 = d0.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        e1 = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        assert e0.sum() == e1.sum(), "equality rows: the converted model's count differs"
        assert np.allclose(d0.efc_pos[e0], d.efc_pos[e1], rtol=1e-9, atol=1e-9), \
            f"equality rows: efc_pos {d0.efc_pos[e0]} -> {d.efc_pos[e1]}"
    from nablaengine.components.equality import equality
    for e in range(m.neq):
        if int(m.eq_type[e]) in equality._TRIPLES:
            for rot in range(equality._TRIPLES[int(m.eq_type[e])]):
                a, b = equality.connect_invweight(m0, e, rot), equality.connect_invweight(m, e, rot)
                if not np.isclose(a, b, rtol=1e-6, atol=0.0):
                    notes.append(f"equality {e}: {('connect', 'weld rotation')[rot]} invweight (body_invweight0 sum) "
                                 f"{a:.6g} -> {b:.6g}")
            continue
        if int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT):
            continue
        dofs = [int(m.jnt_dofadr[j]) for j in (m.eq_obj1id[e], m.eq_obj2id[e]) if j >= 0]
        a, b = m0.dof_invweight0[dofs].sum(), m.dof_invweight0[dofs].sum()
        if not np.isclose(a, b, rtol=1e-6, atol=0.0):
            notes.append(f"equality {e}: invweight (dof_invweight0 sum) {a:.6g} -> {b:.6g}")


def _efc_J_dense(m, d):
    if mujoco.mj_isSparse(m):
        out = np.zeros((d.nefc, m.nv))
        if d.nefc:
            mujoco.mju_sparse2dense(out, d.efc_J, d.efc_J_rownnz[:d.nefc], d.efc_J_rowadr[:d.nefc], d.efc_J_colind)
        return out
    return np.asarray(d.efc_J[:d.nefc * m.nv]).reshape(d.nefc, m.nv)


def _ten_J_dense(m, d):
    J = np.zeros((m.ntendon, m.nv))
    for t in range(m.ntendon):
        for k in range(int(m.ten_J_rownnz[t])):
            J[t, int(m.ten_J_colind[m.ten_J_rowadr[t] + k])] = d.ten_J[m.ten_J_rowadr[t] + k]
    return J


def _check_tendons(m0, m, notes, nstate=16, seed=1):
    if m0.ntendon != m.ntendon:
        return
    fixed = list(range(m.ntendon))
    if not fixed:
        return
    rng = np.random.default_rng(seed)
    pairs = []
    for mm in (m0, m):
        mc = copy.copy(mm)
        mc.jnt_stiffness[:] = 0.0
        mc.dof_damping[:] = 0.0
        mc.body_gravcomp[:] = 0.0
        mc.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        pairs.append((mc, mujoco.MjData(mc)))
    (a0, d0), (a1, d1) = pairs
    lim = mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON
    for _ in range(nstate):
        q = m0.qpos0.copy()
        for j in range(m0.njnt):
            if int(m0.jnt_type[j]) in (J.mjJNT_HINGE, J.mjJNT_SLIDE):
                lo, hi = m0.jnt_range[j] if m0.jnt_limited[j] else (-1.0, 1.0)
                q[m0.jnt_qposadr[j]] = rng.uniform(lo, hi)
        v = rng.normal(size=m0.nv)
        for dd in (d0, d1):
            dd.qpos[:] = q
            dd.qvel[:] = v
        mujoco.mj_forward(a0, d0)
        mujoco.mj_forward(a1, d1)
        assert np.allclose(d0.ten_length[fixed], d1.ten_length[fixed], rtol=1e-9, atol=1e-9), "tendon lengths differ"
        assert np.allclose(_ten_J_dense(a0, d0), _ten_J_dense(a1, d1), rtol=1e-9, atol=1e-10), "tendon Jacobians differ"
        e0, e1 = d0.efc_type == lim, d1.efc_type == lim
        assert e0.sum() == e1.sum(), "tendon limit rows: the converted model's count differs"
        assert np.allclose(d0.efc_pos[e0], d1.efc_pos[e1], rtol=1e-9, atol=1e-9), "tendon limit rows: efc_pos differs"
        if e0.any():
            J0, J1 = _efc_J_dense(a0, d0)[e0], _efc_J_dense(a1, d1)[e1]
            assert np.allclose(J0, J1, rtol=1e-9, atol=1e-12), "tendon limit rows: efc_J differs"
        assert np.allclose(d0.qfrc_passive, d1.qfrc_passive, rtol=1e-7, atol=1e-9), "tendon passive forces differ"
    for t in fixed:
        a, b = float(m0.tendon_invweight0[t]), float(m.tendon_invweight0[t])
        if not np.isclose(a, b, rtol=1e-6, atol=0.0):
            notes.append(f"tendon {t}: tendon_invweight0 {a:.6g} -> {b:.6g}")
