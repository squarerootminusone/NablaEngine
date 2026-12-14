import mujoco, numpy as np
from hoi import scenes
sc = scenes.get("s2_train_puck_cube"); m0 = mujoco.MjModel.from_xml_string(sc.xml); W = 12
ga, gb = m0.geom("a").id, m0.geom("b").id
R_, H_ = m0.geom_size[ga][:2]; Hb = m0.geom_size[gb][0]
def truth(d):
    """exact overlap of an upright cylinder (radius R_) and an upright box (half Hb) when both stand upright: circle vs square
    in the floor plane. Returns penetration depth (mm, >0 overlap) and the true normal from box to cylinder, plus both tilts."""
    pa, pb = d.geom_xpos[ga], d.geom_xpos[gb]; Ra, Rb = d.geom_xmat[ga].reshape(3, 3), d.geom_xmat[gb].reshape(3, 3)
    tilt = lambda R: np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
    rel = Rb.T @ (pa - pb)           # cylinder centre in the box frame
    c = np.clip(rel[:2], -Hb, Hb)    # closest point of the square
    if np.all(np.abs(rel[:2]) < Hb):  # centre inside the square
        k = np.argmax(np.abs(rel[:2])); n = np.zeros(2); n[k] = np.sign(rel[k]); depth = R_ + Hb - abs(rel[k])
    else:
        dv = rel[:2] - c; dist = np.linalg.norm(dv); n = dv / dist; depth = R_ - dist
    nw = Rb @ np.array([n[0], n[1], 0.0])
    return 1000 * depth, nw, tilt(Ra), tilt(Rb), rel[:2] * 1000
def run(label, m):
    d = mujoco.MjData(m); d.qpos[:] = sc.qpos0[W]; d.qvel[:] = sc.qvel0[W]; mujoco.mj_forward(m, d)
    print("==", label); worst = (-np.inf, np.nan)
    for t in range(sc.ctrl.shape[0]):
        d.ctrl[:] = sc.ctrl[t, W]
        for s in range(sc.substeps):
            mujoco.mj_step(m, d)
            dep, nw, ta, tb, rel = truth(d)
            ab = [c for c in d.contact[:d.ncon] if {c.geom1, c.geom2} == {ga, gb}]
            if dep > worst[0]: worst = (dep, d.time)
            if 0.70 <= d.time <= 1.0 and round(d.time * 1000) % 25 == 0:
                mj = "; ".join("depth %.1f n %s" % (-1000 * c.dist, np.round(c.frame[:3] * (1 if c.geom1 == gb else -1), 2)) for c in ab) or "-"
                print("t %.3f TRUE depth %5.1f n %s (cyl centre in box frame %s mm, tilts %.1f %.1f) | MuJoCo: %s" % (d.time, dep, np.round(nw, 2), np.round(rel).astype(int), ta, tb, mj))
    print("   deepest true overlap %.1f mm at t %.3f" % worst)
run("MuJoCo 3.17 default (native ccd, multiccd)", m0)
m1 = m0.__copy__(); m1.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD); run("libccd (native ccd off)", m1)
m2 = m0.__copy__(); m2.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MULTICCD); run("one contact (multiccd off)", m2)
