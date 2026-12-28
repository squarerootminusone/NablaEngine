"""Forward kinematics of an MJCF model's original structure (nablaengine.envs): the body, site and geom frames, the
COMs and the velocities MuJoCo's mj_kinematics / mj_comPos / subtree sensors give, as differentiable array code (envs.ops)
for the task observations and rewards. The physics runs on the converted model (envs.convert);
the qpos / qvel layouts are the same, so these quantities refer to the original bodies, sites and geoms by name."""
from dataclasses import dataclass
from functools import cached_property


import mujoco
import numpy as np

J = mujoco.mjtJoint


def _quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


class Kinematics:
    def __init__(self, m):
        self.m = m
        self.nbody = m.nbody
        self.parent = [int(x) for x in m.body_parentid]
        self.pos = np.array(m.body_pos)
        self.rot = np.stack([_quat2mat(q) for q in m.body_quat])
        self.ipos = np.array(m.body_ipos)
        self.irot = np.stack([_quat2mat(q) for q in m.body_iquat])
        self.mass = np.array(m.body_mass)
        self.joints = [[(int(m.jnt_type[j]), np.array(m.jnt_axis[j]), np.array(m.jnt_pos[j]), int(m.jnt_qposadr[j]),
                         int(m.jnt_dofadr[j]), float(m.qpos0[m.jnt_qposadr[j]]))
                        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
                       for b in range(m.nbody)]
        self.site_body, self.site_pos = np.array(m.site_bodyid), np.array(m.site_pos)
        self.site_rot = np.stack([_quat2mat(q) for q in m.site_quat]) if m.nsite else np.zeros((0, 3, 3))
        self.geom_body, self.geom_pos = np.array(m.geom_bodyid), np.array(m.geom_pos)
        self.geom_rot = np.stack([_quat2mat(q) for q in m.geom_quat]) if m.ngeom else np.zeros((0, 3, 3))
        self.sub = [[c for c in range(m.nbody) if self._descends(c, b)] for b in range(m.nbody)]

    def _descends(self, c, b):
        while c != b and c != 0:
            c = self.parent[c]
        return c == b

    def body(self, name):
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)

    def site(self, name):
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, name)

    def geom(self, name):
        return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, name)

    def _fk_bodies(self, o, qpos, qvel=None):
        # multiply-sums, not einsums: under JAX each small einsum is a dot kernel of its own (~215 per control step)
        mv = lambda R, x: o.sum(R * x[:, None, :], -1)
        mm = lambda A, Bm: o.sum(A[:, :, :, None] * Bm[:, None, :, :], -2)
        one = o.ones_like(qpos[:, :1])
        eye = o.const(np.eye(3))[None] * one[:, :, None]
        zero = o.zeros_like(qpos[:, :1]) * o.const(np.zeros(3))[None]
        xpos, xmat, w, v0 = [zero], [eye], [zero], [zero]
        # one split into columns: its gradient is one concatenation, a slice per joint gives a padded (B, nq) array each
        qs = _split(o, qpos, [1] * qpos.shape[1], 1)
        vs = _split(o, qvel, [1] * qvel.shape[1], 1) if qvel is not None else None
        for b in range(1, self.nbody):
            p = self.parent[b]
            x = xpos[p] + mv(xmat[p], o.const(self.pos[b])[None] * one)
            R = mm(xmat[p], o.const(self.rot[b])[None] * one[:, :, None])
            wb, vb = w[p], v0[p]
            for jt, axis, jpos, qa, da, q0 in self.joints[b]:
                if jt == J.mjJNT_FREE:
                    x = o.concat(qs[qa:qa + 3], 1)
                    q = o.concat(qs[qa + 3:qa + 7], 1)
                    q = q / o.norm(q)[:, None]
                    R = _quat_mat(o, q)
                    if qvel is not None:
                        wb = mv(R, o.concat(vs[da + 3:da + 6], 1))
                        vb = o.concat(vs[da:da + 3], 1) - o.cross(wb, x)
                    continue
                u = mv(R, o.const(axis)[None] * one)
                if jt == J.mjJNT_SLIDE:
                    x = x + u * (qs[qa] - q0)
                    if qvel is not None:
                        vb = vb + u * vs[da]
                    continue
                assert jt == J.mjJNT_HINGE, "ball joints: not supported"
                anchor = x + mv(R, o.const(jpos)[None] * one)
                R = mm(R, _axis_angle(o, axis, qs[qa][:, 0] - q0))
                x = anchor - mv(R, o.const(jpos)[None] * one)
                if qvel is not None:
                    wj = u * vs[da]
                    wb = wb + wj
                    vb = vb - o.cross(wj, anchor)
            xpos.append(x)
            xmat.append(R)
            w.append(wb)
            v0.append(vb)
        return Frames(self, o, o.stack(xpos, 1), o.stack(xmat, 1), o.stack(w, 1) if qvel is not None else None,
                      o.stack(v0, 1) if qvel is not None else None)

    def fk(self, o, qpos, qvel=None):
        """Frames of the batch qpos (B, nq), qvel (B, nv) (None: no velocities)."""
        return self._fk_bodies(o, qpos, qvel)


def _sq(x):
    return x.reshape(x.shape[:-1])


def _split(o, x, sizes, axis=-1):
    return o.np.split(x, np.cumsum(sizes)[:-1], axis=axis)


from nablaengine.model.shared import quat_matrix as _quat_mat  # noqa: E402


def _axis_angle(o, axis, ang):
    a = np.asarray(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], float)
    c, s = o.cos(ang)[:, None, None], o.sin(ang)[:, None, None]
    return o.const(np.eye(3))[None] + s * o.const(K)[None] + (1 - c) * o.const(K @ K)[None]


@dataclass
class Frames:
    kin: Kinematics
    o: object
    xpos: object
    xmat: object
    w: object
    v0: object
    _vel_src: object = None

    def _resolve_vel(self):
        if self.w is None and self._vel_src is not None:
            cvel_e, scom_e, idx, root_id = self._vel_src
            w = cvel_e[:, idx, :3]
            v0 = cvel_e[:, idx, 3:] - self.o.cross(w, scom_e[:, root_id])
            self.w, self.v0 = w, v0

    @cached_property
    def xipos(self):
        return self.xpos + self.o.sum(self.xmat * self.o.const(self.kin.ipos)[None, :, None, :], -1)

    def site_xpos(self, i):
        k = self.kin
        b = int(k.site_body[i])
        return self.xpos[:, b] + (self.xmat[:, b] * self.o.const(k.site_pos[i])).sum(-1)

    def site_xmat(self, i):
        k = self.kin
        b = int(k.site_body[i])
        return self.xmat[:, b] @ self.o.const(k.site_rot[i])

    def geom_xpos(self, i, local_pos=None):
        """geom i's world position (local_pos: its position in its body frame instead of the model's, e.g. a target
        moved per world: (B, 3))."""
        k = self.kin
        b = int(k.geom_body[i])
        lp = self.o.const(k.geom_pos[i]) if local_pos is None else local_pos[:, None]
        return self.xpos[:, b] + (self.xmat[:, b] * lp).sum(-1)

    def point_vel(self, b, p):
        """Velocity (B, 3) of the point p (B, 3) moving with body b."""
        self._resolve_vel()
        return self.v0[:, b] + self.o.cross(self.w[:, b], p)

    @cached_property
    def _comvel(self):
        self._resolve_vel()
        return self.v0 + self.o.cross(self.w, self.xipos)

    def _subtree_mean(self, x, b):
        k = self.kin
        wt = np.zeros(k.nbody)
        wt[k.sub[b]] = k.mass[k.sub[b]] / k.mass[k.sub[b]].sum()
        return (x * self.o.const(wt)[None, :, None]).sum(1)

    def subtree_com(self, b):
        return self._subtree_mean(self.xipos, b)

    def subtree_linvel(self, b):
        """MuJoCo's subtreelinvel sensor of body b: the subtree's linear momentum / mass."""
        return self._subtree_mean(self._comvel, b)
