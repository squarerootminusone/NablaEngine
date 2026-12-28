"""forest_engine.dent: the roll (tube, side and end-face laws) resting on a plane under gravity, standing on an end face
(world 0) and lying on its side (world 1), free. After settling: its height against the law's (the contacts share the
weight equally), then one step's VJP (and an 8-step rollout's) against central differences. --modes 1: the roll also has
its two ring modes (tube_check's KMODE, BORE), free with it: the VJP then covers the modes' terms through the roll's pose
and the contact normal (DK_SOFT_JOINT=1).

  PYTHONPATH=src python scripts/components/bodies/tube_table_check.py --out runs/tube_table.json [--laws 0] [--modes 1]
"""
import argparse
import json
import os
import sys

import numpy as np

NW = 3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tube_check import BORE, END, H, KMODE, MARGIN, R, RIN, SIDE  # noqa: E402

MASS = 0.13


def xml(h, laws, condim, mu, solref, box, modes=False, damping=1000.0, armature=0.65):
    side = " ".join(f"{r} {a} {p}" for r, a, p in SIDE)
    end = " ".join(f"{r} {a} {p}" for r, a, p in END)
    num = (f'<custom><numeric name="dent_tube:roll" data="{RIN}"/>'
           + (f'<numeric name="dent_law:roll" data="{side}"/><numeric name="dent_law_end:roll" data="{end}"/>' if laws
              else "") + (f'<numeric name="dent_modes:roll" data="2 {BORE}"/>' if modes else "") + "</custom>")
    mg = f' margin="{MARGIN}"' if modes else ""
    geom = (f'<geom name="roll" type="cylinder" size="{R} {H}" mass="0" condim="{condim}" friction="{mu} 0.005 0.0001"'
            f'\n solref="{solref} 1" solimp="0.95 0.99 0.001"{mg}/>')
    if modes:      # obj -> rm0 -> rm1 (the geom): the ring modes' slides, implicit springs (DK_SOFT_JOINT)
        tiny = '<inertial pos="0 0 0" mass="1e-6" diaginertia="1e-12 1e-12 1e-12"/>'
        jnt = lambda n: (f'<joint name="{n}" type="slide" axis="0 0 1" stiffness="{KMODE}" damping="{damping}" '
                         f'armature="{armature}" user="1e-6 0"/>')
        geom = f'<body name="rm0">{tiny}{jnt("m0")}<body name="rm1">{tiny}{jnt("m1")}{geom}</body></body>'
    izz, ixx = 0.5 * MASS * (R * R + RIN * RIN), MASS * (3 * (R * R + RIN * RIN) + 4 * H * H) / 12
    return f"""<mujoco>{'<size nuser_jnt="2"/>' if modes else ""}
<option timestep="{h}" integrator="implicitfast" gravity="0 0 -9.81" cone="pyramidal" impratio="10"/>
{num}
<worldbody><geom name="floor" type="{'box' if box else 'plane'}" size="{'0.4 0.4 0.05' if box else '1 1 0.1'}"
 pos="0 0 {-0.05 if box else 0}" condim="{condim}" friction="{mu} 0.005 0.0001"/>
<body name="obj" pos="0 0 {H + 0.0003}"><freejoint/><inertial pos="0 0 0" mass="{MASS}" diaginertia="{ixx} {ixx} {izz}"/>
{geom}</body></worldbody></mujoco>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--h", type=float, default=0.0066667)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--laws", type=int, default=1)
    ap.add_argument("--box", type=int, default=0, help="the table a static box (P2P's) instead of a plane")
    ap.add_argument("--condim", type=int, default=3)
    ap.add_argument("--mu", type=float, default=0.6)
    ap.add_argument("--solref", type=float, default=0.0134)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--grad", type=int, default=16)
    ap.add_argument("--grad_eps", type=float, default=1e-4)
    ap.add_argument("--modes", type=int, default=0, help="1: the roll's two ring modes (DK_SOFT_JOINT=1)")
    a = ap.parse_args()
    if a.modes and os.environ.get("DK_SOFT_JOINT") != "1":
        sys.exit("tube_table_check --modes: set DK_SOFT_JOINT=1 (the modes' implicit springs)")
    import jax
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    from nablaengine.model import topology
    from nablaengine.envs import convert
    from nablaengine.components.bodies import deformable as dent
    m = convert.to_engine(xml(a.h, a.laws, a.condim, a.mu, a.solref, a.box, a.modes), {}).model
    dent.prepare(m)
    topology.no_com_body(m)
    jax_ffi.init(model=m, foot_pairs=[])
    RD = jax_ffi.real_dtype()
    q0 = np.tile(m.qpos0, (NW, 1))
    s = np.sqrt(0.5)
    q0[1, 2] = R + 0.0003                                 # world 1: lying on its side (axis along x)
    q0[1, 3:7] = [s, 0, s, 0]
    th = np.radians(2.0)                                  # world 2: standing, tilted 2 deg about y (on its rim)
    q0[2, 2] = H * np.cos(th) + R * np.sin(th) + 0.0003
    q0[2, 3:7] = [np.cos(th / 2), 0, np.sin(th / 2), 0]
    q = jnp.asarray(q0, RD)
    v = jnp.zeros((NW, m.nv), RD)
    w = jnp.zeros((NW, jax_ffi.warm_words()), RD)
    fr = jnp.ones((NW,), RD)
    com = jnp.zeros((NW, jax_ffi._com_words()), RD)
    ctrl = jnp.zeros((NW, max(m.nu, 0)), RD)
    step = jax.jit(lambda q, v, w: jax_ffi.step(q, v, w, ctrl, fr, com, iterations=a.iterations, substeps=1))
    for i in range(a.steps):
        q, v, w = step(q, v, w)
        if (i + 1) % 100 == 0:
            qq = np.asarray(q, np.float64)
            print(f"step {i + 1}: z mm {np.round(qq[:, 2] * 1e3, 5).tolist()}  max |v| "
                  f"{float(np.abs(np.asarray(v)).max()):.1e}", flush=True)
    qn = np.asarray(q, np.float64)
    if a.modes:
        mq = [m.jnt_qposadr[m.joint(f"m{i}").id] for i in range(2)]
        print("modes mm", np.round(qn[:, mq] * 1e3, 5).tolist(), flush=True)
    res = dict(laws=a.laws, box=a.box, h=a.h, modes=a.modes, z_mm=(qn[:, 2] * 1e3).tolist(),
               sink_um=[(H - qn[0, 2]) * 1e6, (R - qn[1, 2]) * 1e6], quat_tilted=qn[2, 3:7].tolist())
    print("sink um (standing, lying)", np.round(res["sink_um"], 3).tolist(), "tilted quat",
          np.round(qn[2, 3:7], 5).tolist(), flush=True)
    rng = np.random.default_rng(0)
    ok = True
    for T in (1, 8):
        rq = jnp.asarray(rng.standard_normal((NW, m.nq)), RD)
        rv = jnp.asarray(rng.standard_normal((NW, m.nv)) * a.h, RD)

        def loss(qq, vv, T=T):
            ww = w
            for _ in range(T):
                qq, vv, ww = jax_ffi.step(qq, vv, ww, ctrl, fr, com, iterations=a.iterations, substeps=1)
            return jnp.sum(rq * qq, axis=1) + jnp.sum(rv * vv, axis=1)

        gq, gv = jax.grad(lambda x, y: jnp.sum(loss(x, y)), argnums=(0, 1))(q, v)
        lf = jax.jit(loss)
        G = [np.asarray(x) for x in (gq, gv)]
        errs = [[] for _ in range(NW)]
        for _ in range(a.grad):
            dq = rng.standard_normal((NW, m.nq)) * 1e-3
            dq[:, 3:7] = 0.0
            dv = rng.standard_normal((NW, m.nv)) * 1e-2
            an = sum(np.sum(g * d, 1) for g, d in zip(G, (dq, dv)))
            J = lambda x: jnp.asarray(x, RD)
            fd = (np.asarray(lf(q + a.grad_eps * J(dq), v + a.grad_eps * J(dv)))
                  - np.asarray(lf(q - a.grad_eps * J(dq), v - a.grad_eps * J(dv)))) / (2 * a.grad_eps)
            for b in range(NW):
                errs[b].append(float(abs(an[b] - fd[b]) / max(abs(fd[b]), abs(an[b]), 1e-12)))
        res[f"grad_T{T}"] = [dict(median=round(float(np.median(e)), 6), max=round(float(np.max(e)), 6),
                                  norm=float(np.linalg.norm(np.concatenate([G[0][b], G[1][b]])))) for b, e in
                             enumerate(errs)]
        print(f"grad T={T}", res[f"grad_T{T}"], flush=True)
        ok &= all(g["median"] <= 0.02 for g in res[f"grad_T{T}"])
    res["ok"] = bool(ok)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("ok", ok)


if __name__ == "__main__":
    main()
