"""Per-contact forces and frames, NablaEngine against MuJoCo C, at the states of a scene where one substep differs
most. For telling apart "same contacts, different solve" cases: which contact's force differs, and in which direction.

  python -m hoi.force_probe --scene s2_grip_tip_pill [--top 4]
"""
import argparse

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--top", type=int, default=4)
    a = ap.parse_args()
    from .engine import Engine
    np.set_printoptions(precision=5, suppress=True, linewidth=220)
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_PAIR, p) for p in range(m.npair)]
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    f32 = lambda x: x[:T].reshape(T * B, -1).astype(np.float32)
    q, v, w, u = f32(ref["qpos"]), f32(ref["qvel"]), f32(ref["warm"]), sc.ctrl.reshape(T * B, -1)
    eng = Engine(m, 1, contact_frame=True, max_contacts=sc.meta.get("max_contacts"))
    jnp, ffi = eng.jnp, eng.ffi

    def raw(q, v, w, u):
        n = q.shape[0]
        q1, v1, w1, con = ffi.step(q, v, w, u, jnp.ones((n,), jnp.float32), jnp.zeros((n, eng.cw), jnp.float32),
                                   substeps=1, iterations=int(m.opt.iterations), contacts=True)
        return v1, ffi.contact_table(con)

    j = lambda x: jnp.asarray(np.asarray(x, np.float32))
    v1, c = raw(j(q), j(v), j(w), j(u))
    v1 = np.asarray(v1, np.float64)
    c = {k: np.asarray(x) for k, x in c.items()}
    d = mujoco.MjData(m)
    vm = np.zeros_like(v1)
    for i in range(len(q)):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q[i], v[i], w[i], u[i]
        mujoco.mj_step(m, d)
        vm[i] = d.qvel
    rv = rel(v1, vm)
    wr = np.zeros(6)
    for i in np.argsort(-rv)[:a.top]:
        t, b = divmod(int(i), B)
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.ctrl[:] = q[i], v[i], w[i], u[i]
        mujoco.mj_step(m, d)
        print(f"\n--- t={t} world={b} substep rel {rv[i]:.2e}; MuJoCo solver iterations {int(d.solver_niter[0])}")
        look = mjc.pair_lookup(m)
        for k in range(d.ncon):
            cn = d.contact[k]
            mujoco.mj_contactForce(m, d, k, wr)
            p = look.get((int(cn.geom[0]), int(cn.geom[1])), -1)
            print(f"   mujoco {names[p]:10s} mu {cn.friction[0]:.3f} dim {cn.dim} force n/t1/t2 {wr[:3]} | n {cn.frame[:3]} t1 "
                  f"{cn.frame[3:6]} t2 {cn.frame[6:9]}")
        for k in np.nonzero(c["valid"][i])[0]:
            print(f"   engine {names[int(c['pair'][i, k])]:10s} force n/t1/t2 "
                  f"{np.array([c['force_normal'][i, k], c['force_t1'][i, k], c['force_t2'][i, k]])} | n {c['normal'][i, k]} "
                  f"t1 {c['tangent1'][i, k]} t2 {c['tangent2'][i, k]} | world force {c['force'][i, k]}")
        print("   mujoco qvel1", vm[i], "\n   engine qvel1", v1[i])


if __name__ == "__main__":
    main()
