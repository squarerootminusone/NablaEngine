"""XML and MjSpec rewriting passes for nablaengine.envs.convert."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

J = mujoco.mjtJoint
TINY = 1e-12
_FRAME = ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis")


def _fmt(v):
    return " ".join(repr(float(x)) for x in v)


def _name_all(root):
    nb = 0
    for body in root.iter("body"):
        if not body.get("name"):
            body.set("name", f"b{nb}")
        nb += 1
    for body in [root.find("worldbody")] + list(root.iter("body")):
        bname = body.get("name", "world")
        for kind in ("joint", "freejoint", "geom"):
            for i, el in enumerate(body.findall(kind)):
                if not el.get("name"):
                    el.set("name", f"{bname}_{'joint' if kind != 'geom' else 'geom'}{i}")
    used = {el.get("name") for el in root.iter() if el.get("name")}
    parents = {c: p for p in root.iter() for c in p}
    count = {}
    for wb in root.findall("worldbody"):
        for el in wb.iter():
            if el.tag not in ("joint", "freejoint", "geom") or el.get("name"):
                continue
            p = parents[el]
            while p.tag not in ("body", "worldbody"):
                p = parents[p]
            stem = f"{p.get('name', 'world')}_frame_{'joint' if el.tag != 'geom' else 'geom'}"
            while f"{stem}{count.get(stem, 0)}" in used:
                count[stem] = count.get(stem, 0) + 1
            el.set("name", f"{stem}{count.get(stem, 0)}")
            used.add(el.get("name"))
    return root


def _inline_includes(root, assets):
    norm = {k[2:] if k.startswith("./") else k: v for k, v in assets.items()}
    while True:
        parents = {c: p for p in root.iter() for c in p}
        inc = next(root.iter("include"), None)
        if inc is None:
            return root
        f = inc.get("file")
        f = f[2:] if f.startswith("./") else f
        sub = ET.fromstring(norm[f])
        parent = parents[inc]
        i = list(parent).index(inc)
        parent.remove(inc)
        for k, child in enumerate(sub):
            parent.insert(i + k, child)


def _shift_contents(body, c):
    for el in body:
        if el.tag not in ("geom", "site", "inertial", "camera", "light", "frame", "body"):
            continue
        if el.get("fromto"):
            v = np.array(el.get("fromto").split(), float)
            el.set("fromto", _fmt(v - np.concatenate([c, c])))
            continue
        p = np.array(el.get("pos", "0 0 0").split(), float)
        el.set("pos", _fmt(p - c))


def _split_bodies(root, m0):
    parents = {c: p for p in root.iter() for c in p}
    shifted = {}
    for body in list(root.iter("body")):
        joints = [el for el in body if el.tag in ("joint", "freejoint")]
        if not joints or any(el.tag == "freejoint" for el in joints):
            continue
        ids = [mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, el.get("name")) for el in joints]
        types = [int(m0.jnt_type[j]) for j in ids]
        if J.mjJNT_FREE in types:
            continue
        assert all(t in (J.mjJNT_HINGE, J.mjJNT_SLIDE) for t in types), f"body {body.get('name')}: ball joint"
        anchors, c = [], np.zeros(3)
        for j, t in zip(ids, types):
            if t == J.mjJNT_HINGE:
                c = np.array(m0.jnt_pos[j], float)
            anchors.append(c.copy())
        for el in joints:
            el.set("pos", "0 0 0")
        if len(joints) == 1 and not anchors[0].any():
            continue
        b = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, body.get("name"))
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m0.body_quat[b])
        parent = parents[body]
        idx = list(parent).index(body)
        prev = None
        for k, (el, a) in enumerate(zip(joints, anchors)):
            last = k == len(joints) - 1
            w = body if last else ET.Element("body", name=f"{body.get('name')}__{el.get('name')}")
            if not last:
                ET.SubElement(w, "inertial", pos="0 0 0", mass=repr(TINY), diaginertia=_fmt([TINY] * 3))
                body.remove(el)
                w.append(el)
                if body.get("childclass"):
                    w.set("childclass", body.get("childclass"))
            if k == 0:
                for at in _FRAME:
                    w.attrib.pop(at, None)
                w.set("pos", _fmt(m0.body_pos[b] - shifted.get(parent, 0.0) + R.reshape(3, 3) @ a))
                w.set("quat", _fmt(m0.body_quat[b]))
            else:
                for at in _FRAME:
                    w.attrib.pop(at, None)
                if (a - anchors[k - 1]).any():
                    w.set("pos", _fmt(a - anchors[k - 1]))
            if last:
                if a.any():
                    _shift_contents(body, a)
                    shifted[body] = a
                if prev is not None:
                    prev.append(body)
            elif prev is None:
                parent.remove(body)
                parent.insert(idx, w)
            else:
                prev.append(w)
            prev = w
    return root


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _zero_refs(root, m0):
    parents = {c: p for p in root.iter() for c in p}
    for el in list(root.iter("joint")):
        if parents[el].tag != "body" or not el.get("name"):
            continue
        j = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_JOINT, el.get("name"))
        t, q0 = int(m0.jnt_type[j]), float(m0.qpos0[m0.jnt_qposadr[j]])
        if t not in (J.mjJNT_HINGE, J.mjJNT_SLIDE) or q0 == 0.0:
            continue
        body = parents[el]
        if body.get("quat"):
            quat = np.array(body.get("quat").split(), float)
        elif any(body.get(a) for a in _FRAME[2:]):
            quat = np.array(m0.body_quat[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, body.get("name"))], float)
        else:
            quat = np.array([1.0, 0, 0, 0])
        axis = np.array(m0.jnt_axis[j], float)
        if t == J.mjJNT_HINGE:
            r = np.zeros(4)
            mujoco.mju_axisAngle2Quat(r, axis, -q0)
            quat = _quat_mul(quat, r)
        else:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            pos = np.array(body.get("pos", "0 0 0").split(), float)
            body.set("pos", _fmt(pos - q0 * (R.reshape(3, 3) @ axis)))
        for a in _FRAME[1:]:
            body.attrib.pop(a, None)
        body.set("quat", _fmt(quat))
        el.set("ref", "0")
    _shift_joint_equalities(root, m0)
    return root


def _shift_joint_equalities(root, m0):
    els = [el for eq in root.iter("equality") for el in eq]
    if len(els) != m0.neq:
        return
    for e, el in enumerate(els):
        o1, o2 = int(m0.eq_obj1id[e]), int(m0.eq_obj2id[e])
        if el.tag == "joint" and int(m0.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
            j1, j2 = o1, o2
            r1 = float(m0.qpos0[m0.jnt_qposadr[j1]])
            r2 = float(m0.qpos0[m0.jnt_qposadr[j2]]) if j2 >= 0 else 0.0
        elif el.tag == "tendon" and int(m0.eq_type[e]) == int(mujoco.mjtEq.mjEQ_TENDON):
            j2 = o2
            r1 = float(m0.tendon_length0[o1])
            r2 = float(m0.tendon_length0[o2]) if o2 >= 0 else 0.0
        else:
            continue
        if r1 == 0.0 and r2 == 0.0:
            continue
        c = np.array(m0.eq_data[e, :5], float)
        if j2 < 0:
            c[0] += r1
        else:
            P = np.polynomial.Polynomial(c)
            c = np.zeros(5)
            sh = P(np.polynomial.Polynomial([-r2, 1.0])).coef
            c[:len(sh)] = sh
            c[0] += r1
        el.set("polycoef", _fmt(c))


def mixed(m, g1, g2):
    """MuJoCo's contact parameters of the dynamic geom pair (g1, g2): condim, friction (5), solref, solimp, margin,
    gap (scripts/robots/export_robot.py's rule; margin and gap: the sums of the geoms', as MuJoCo 3.17's
    mj_collideGeoms and MuJoCo Warp's contact_margin_gap)."""
    p1, p2 = m.geom_priority[g1], m.geom_priority[g2]
    if p1 != p2:
        g = g1 if p1 > p2 else g2
        condim, fr, solref, solimp = m.geom_condim[g], m.geom_friction[g], m.geom_solref[g], m.geom_solimp[g]
    else:
        condim, fr = max(m.geom_condim[g1], m.geom_condim[g2]), np.maximum(m.geom_friction[g1], m.geom_friction[g2])
        s1, s2 = m.geom_solmix[g1], m.geom_solmix[g2]
        mix = 0.5 if s1 + s2 < mujoco.mjMINVAL else s1 / (s1 + s2)
        r1, r2 = m.geom_solref[g1], m.geom_solref[g2]
        solref = mix * r1 + (1 - mix) * r2 if (r1[0] > 0 and r2[0] > 0) else np.minimum(r1, r2)
        solimp = mix * m.geom_solimp[g1] + (1 - mix) * m.geom_solimp[g2]
    return (int(condim), [fr[0], fr[0], fr[1], fr[2], fr[2]], list(solref), list(solimp),
            float(m.geom_margin[g1] + m.geom_margin[g2]), float(m.geom_gap[g1] + m.geom_gap[g2]))


def _keep_bounded_inertia(spec, m0):
    spec.compiler.boundmass = 0.0
    spec.compiler.boundinertia = 0.0
    mt = spec.compile()
    d0, d1 = mujoco.MjData(m0), mujoco.MjData(mt)
    d0.qpos[:] = m0.qpos0
    d1.qpos[:] = m0.qpos0
    mujoco.mj_kinematics(m0, d0)
    mujoco.mj_kinematics(mt, d1)
    for b0 in range(1, m0.nbody):
        b1 = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_BODY, m0.body(b0).name)
        if b1 < 0 or (m0.body_mass[b0] == mt.body_mass[b1] and np.array_equal(m0.body_inertia[b0], mt.body_inertia[b1])):
            continue
        R1 = d1.xmat[b1].reshape(3, 3)
        q1inv, qi, iq = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_negQuat(q1inv, d1.xquat[b1])
        mujoco.mju_mat2Quat(qi, d0.ximat[b0])
        mujoco.mju_mulQuat(iq, q1inv, qi)
        sb = spec.body(m0.body(b0).name)
        sb.explicitinertial = True
        sb.mass = float(m0.body_mass[b0])
        sb.inertia = [float(x) for x in m0.body_inertia[b0]]
        sb.ipos = [float(x) for x in R1.T @ (d0.xipos[b0] - d1.xpos[b1])]
        sb.iquat = [float(x) for x in iq]
        sb.fullinertia = [float("nan")] * 6


def _margin_ok(m, g1, g2, margin, gap):
    from nablaengine.contact.margin import margin as mg
    return margin >= 0 and gap >= 0 and mg.supported_types(m.geom_type[g1], m.geom_type[g2])


def _is_general(m, a):
    return (int(m.actuator_dyntype[a]) != int(mujoco.mjtDyn.mjDYN_NONE)
            or int(m.actuator_gaintype[a]) == int(mujoco.mjtGain.mjGAIN_MUSCLE)
            or int(m.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_MUSCLE))


def _connect_sites(root, m0, notes):
    els = [el for eq in root.iter("equality") for el in eq]
    from nablaengine.components.equality import equality
    if len(els) != m0.neq or not any(int(t) in equality._TRIPLES for t in m0.eq_type):
        return root
    bodies = {el.get("name"): el for el in root.iter("body")}
    world = root.find("worldbody")
    refs = any(int(m0.jnt_type[j]) in (J.mjJNT_HINGE, J.mjJNT_SLIDE) and m0.qpos0[m0.jnt_qposadr[j]] != 0
               for j in range(m0.njnt))

    def moved(b):
        if b == 0:
            return False
        n, j0 = int(m0.body_jntnum[b]), int(m0.body_jntadr[b])
        return n != 1 or (int(m0.jnt_type[j0]) == J.mjJNT_HINGE and bool(np.any(m0.jnt_pos[j0])))

    for e, el in enumerate(els):
        if el.tag not in ("connect", "weld") or int(m0.eq_objtype[e]) != int(mujoco.mjtObj.mjOBJ_BODY):
            continue
        b1, b2 = int(m0.eq_obj1id[e]), max(int(m0.eq_obj2id[e]), 0)
        if not (refs or moved(b1) or moved(b2)):
            continue
        name = el.get("name") or f"{el.tag}{e}"
        sites = []
        _, _, a1, a2 = equality._connect_bodies(m0, e)
        quats = equality._weld_quats(m0, e).reshape(2, 4) if el.tag == "weld" else (None, None)
        for k, (b, a, r) in enumerate(((b1, a1, quats[0]), (b2, a2, quats[1]))):
            host = world if b == 0 else bodies[m0.body(b).name]
            sname = f"{name}__site{k + 1}"
            ET.SubElement(host, "site", name=sname, pos=_fmt(a), **({} if r is None else dict(quat=_fmt(r))))
            sites.append(sname)
        for at in ("body1", "body2", "anchor", "relpose"):
            el.attrib.pop(at, None)
        el.set("site1", sites[0])
        el.set("site2", sites[1])
        notes.append(f"{el.tag} {name}: as a site {el.tag} ({sites[0]}, {sites[1]}: the anchors; the same constraint)")
    return root


def _connect_invweights(m0, m, spec):
    from nablaengine.components.equality import equality
    if m0.neq != m.neq:
        return False
    vals, need = np.full((2, m.neq), -1.0), False
    for e in range(m.neq):
        for rot in range(equality._TRIPLES.get(int(m.eq_type[e]), 0)):
            vals[rot, e] = src = equality.connect_invweight(m0, e, rot)
            need |= not np.isclose(src, equality.connect_invweight(m, e, rot), rtol=1e-9, atol=0.0)
    if need:
        spec.add_numeric(name=equality.INVW_NUMERIC, size=m.neq, data=list(map(float, vals[0])))
        if (vals[1] >= 0).any():
            spec.add_numeric(name=equality.INVW_ROT_NUMERIC, size=m.neq, data=list(map(float, vals[1])))
    return need
