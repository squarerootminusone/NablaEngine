"""A silicone cable in a tight slot: soft contact laws (dent_law), the elliptic cone and friction anchors together.

The cable (5 mm, E = 2 MPa) is a chain of capsules with bending springs EI / l, its first link held by a gripper that
slides along x. The slot is two fixed boxes, closer than the cable is thick, that end at x = 0; there is no gravity. The
squeeze follows Lindley's law of a rubber O-ring's cross-section between plates, per length
  n(C) = E d (1.25 C^1.5 + 50 C^6), C the squeeze over the diameter d
(P. B. Lindley, J. IRI 1, 1967; the C^6 term is left out of the engine's power law: under 1% at C = 0.15), each contact
of a capsule with a wall carrying half the capsule's length. A link that is only partly in the slot has its full force:
the pull grows in steps of a link, about half a link and a cap's radius above the line 2 mu n(C) x length.

One build per run (--part):
  slip    worlds with 9 to 47 mm of cable in the slot. A slow steady pull: its force against mu x the links' law forces
          (GATE_STEP) and the slope of a line through the worlds against 2 mu n(C) (GATE_SLOPE). Then 80% of it, held: the
          creep (GATE_CREEP, mm/s; needs DK_ANCHOR). Then faster pulls (reported: MuJoCo's soft cone presses a sliding
          contact harder, by 1 + mu b v / (k imp depth)). dip_max: in float32 a link flat across the slot's end can lose
          one of its two contacts for a step (its wall's face and edge are equally near, MuJoCo's capsule-box rule), and
          with it that contact's anchor, which winds up again in some 30 steps.
  buckle  6 to 9 links free between the gripper and the slot, pushed together by 1 mm: the force against Euler's load of
          a clamped beam, 4 pi^2 EI / L^2 (GATE_EULER), and the chain's own, 4 EI / l^2 sin^2(pi l / L) (GATE_CHAIN).
  grad    the gripper's travel over 1 and 20 steps, holding and sliding: its gradient (servo targets, first state)
          against central differences (reported: the anchors' memory carries no gradient).

  DK_ANCHOR=3 PYTHONPATH=src python scripts/components/bodies/cable_check.py --part slip --out runs/cable_slip.json
Exit 0 when the part's gates pass."""
import argparse
import json
import os
import sys

import numpy as np

D, E_MOD, RHO = 0.005, 2.0e6, 1150.0            # diameter (m), Young's modulus (Pa), density (kg / m^3)
NL, LL = 15, 0.008                              # links, link length (m); --links changes both, the cable 0.12 m
EI = E_MOD * np.pi * D ** 4 / 64
SLOT = 0.056                                    # the slot's length (m)
KP, KV = 2e5, 900.0                             # the gripper's servo (its body 1 kg: about critically damped)
GATE_STEP, GATE_SLOPE, GATE_CREEP, GATE_EULER, GATE_CHAIN = 0.02, 0.10, 0.01, 0.15, 0.03


def lindley(C):
    """The squeeze force per length (N / m) at compression C."""
    return E_MOD * D * (1.25 * C ** 1.5 + 50 * C ** 6)


def contact_law():
    """(a, p) of one contact, F = a depth^p: half a link, each wall in by C d / 2."""
    return E_MOD * D * 1.25 * (2 / D) ** 1.5 * LL / 2, 1.5


def armature(T, h):
    """The hinges' armature that keeps a chain under tension T stable at step h: the tension's own bending stiffness
    (up to 4 T l on a link) is explicit, and a link's inertia (1e-9 kg m^2) is far too small for it."""
    return 4 * T * LL * h * h


def cable_xml(C, mu, h, tc, T, axes=2, impratio=5.0, cone="elliptic"):
    """The scene at compression C, for tensions up to T: link i at x = -(i + 1/2) LL from the gripper's slide, link 0
    fixed to it. axes 1: it bends only towards the walls."""
    r = D / 2
    a, p = contact_law()
    m = RHO * np.pi * r * r * LL
    gap = r * (1 - C)
    ib, ia = m * (3 * r * r + LL * LL) / 12, m * r * r / 2
    inert = f'<inertial pos="{-LL / 2} 0 0" mass="{m}" diaginertia="{ia} {ib} {ib}"/>'
    geom = lambda i: (f'<geom name="c{i}" type="capsule" size="{r}" fromto="0 0 0 {-LL} 0 0" contype="1" conaffinity="2" '
                      f'condim="3" friction="{mu} 0.005 0.0001" solref="{tc} 1"/>')
    k = EI / LL
    arm = armature(T, h)
    damping = float(np.sqrt(k * arm))           # half the critical one
    hinge = lambda i, n, ax: (f'<joint name="{n}{i}" type="hinge" axis="{ax}" stiffness="{k}" damping="{damping}" '
                              f'armature="{arm}" user="1e-9 0"/>')
    inner = ""
    for i in reversed(range(1, NL)):
        inner = (f'<body name="l{i}" pos="{-LL} 0 0">{inert}{hinge(i, "y", "0 0 1")}'
                 f'{hinge(i, "z", "0 1 0") if axes == 2 else ""}{geom(i)}{inner}</body>')
    laws = "".join(f'<numeric name="dent_law:c{i}" data="0 {a} {p}"/>' for i in range(NL))
    walls = "".join(f'<geom name="w{s}" type="box" size="{SLOT / 2} 0.01 0.02" pos="{-SLOT / 2} {y * (gap + 0.01)} 0" '
                    f'contype="2" conaffinity="1" condim="3" friction="{mu} 0.005 0.0001" solref="{tc} 1"/>'
                    for s, y in (("0", 1), ("1", -1)))
    return f"""<mujoco model="cable"><size nuser_jnt="2"/>
<option timestep="{h}" integrator="implicitfast" gravity="0 0 0" cone="{cone}" impratio="{impratio}"/>
<custom>{laws}</custom>
<worldbody>{walls}
<body name="grip"><inertial pos="0 0 0" mass="1" diaginertia="1e-5 1e-5 1e-5"/>
<joint name="x" type="slide" axis="1 0 0"/>{geom(0)}{inner}</body></worldbody>
<actuator><position name="servo" joint="x" kp="{KP}" kv="{KV}"/></actuator></mujoco>"""


class Sim:
    """The engine on the scene, B worlds: q, v, warm; run(state, servo targets, pulls) steps it."""

    def __init__(self, xml, x0, iterations):
        import jax
        import jax.numpy as jnp
        from nablaengine import jax_ffi as jf
        from nablaengine.envs import convert
        from nablaengine.model import topology
        self.m = m = convert.to_engine(xml, {}).model
        topology.no_com_body(m)
        jf.init(model=m, foot_pairs=[], max_contacts=4 * NL if NL > 15 else 64)
        self.jnp, self.B = jnp, len(x0)
        self.R = R = jf.real_dtype()
        fr, com = jnp.ones((self.B,), R), jnp.zeros((self.B, jf._com_words()), R)
        q = np.tile(m.qpos0, (self.B, 1))
        q[:, 0] = x0
        self.state = (jnp.asarray(q, R), jnp.zeros((self.B, m.nv), R), jnp.zeros((self.B, jf.warm_words()), R))

        def body(c, x):
            """One step with the servo at target u (nan: at the target that pulls with force f). Returns its force, x."""
            (q, v, w), (u, f) = c, x
            u = jnp.where(jnp.isnan(u), q[:, 0] + (KV * v[:, 0] + f) / KP, u)
            F = KP * (u - q[:, 0]) - KV * v[:, 0]
            c = jf.step(q, v, w, u[:, None], fr, com, iterations=iterations, substeps=1)[:3]
            return c, (F, c[0][:, 0])
        self.scan = lambda c, u, f: jax.lax.scan(body, c, (u, f))
        self._run = jax.jit(self.scan)

    def run(self, state, u, f=None):
        """Steps from state with servo targets u (n, B) and pulls f (n, B): the end state, forces and gripper x (n, B)."""
        u = np.asarray(u, np.float64)
        f = np.zeros_like(u) if f is None else f
        c, (F, x) = self._run(state, self.jnp.asarray(u, self.R), self.jnp.asarray(f, self.R))
        return c, np.asarray(F, np.float64), np.asarray(x, np.float64)


def pull_targets(u0, legs, h):
    """Servo targets (n, B) from u0 at (speed m/s, steps) legs."""
    v = np.concatenate([np.full(n, s) for s, n in legs])
    return u0 + np.cumsum(v)[:, None] * h


INSIDE = np.arange(9, 48, 2) * 1e-3              # cable in the slot, one length a world (m)


def part_slip(a, C, mu, h, tc):
    inside = INSIDE
    x0 = NL * LL - inside
    line = 2 * mu * lindley(C)
    sim = Sim(cable_xml(C, mu, h, tc, 1.3 * line * INSIDE.max(), a.axes, a.impratio), x0, a.iterations)
    law_a, law_p = contact_law()
    steps = mu * 4 * (np.floor(inside / LL + 1e-9) + 1) * law_a * (C * D / 2) ** law_p
    st, _, _ = sim.run(sim.state, np.tile(x0, (150, 1)))
    settle = np.abs(np.asarray(st[1])).max()
    _, F, _ = sim.run(st, pull_targets(x0, ((2e-3, 125), (2e-4, 150)), h))
    pull, dip = np.median(F[-100:], 0), float((1 - F[-100:].min(0) / np.median(F[-100:], 0)).max())
    s, b = np.polyfit(inside, pull, 1)
    n = 600
    ramp = np.minimum(1.0, (np.arange(n) + 1) / 200)[:, None]
    _, _, x = sim.run(st, np.full((n, sim.B), np.nan), 0.8 * pull * ramp)
    creep = (x[-1] - x[-251]) / (250 * h) * 1e3
    fast = {}
    for v in (1e-2, 3e-2):
        _, F, _ = sim.run(st, pull_targets(x0, ((v, 75 if v < 2e-2 else 50),), h))
        fast[f"{v * 1e3:g} mm/s"] = float(np.median(F[-10:].mean(0) / pull))
    err = np.abs(pull / steps - 1)
    res = dict(squeeze=C, inside_mm=(inside * 1e3).tolist(), pull_N=pull.round(4).tolist(),
               links_law_N=steps.round(4).tolist(), line_N=(line * inside).round(4).tolist(), step_err_max=float(err.max()), slope_ratio=float(s / line),
               offset_mm=float(b / s * 1e3), ripple_N=float(np.abs(pull - s * inside - b).max()),
               creep_mm_s_max=float(np.abs(creep).max()), hold_moved_mm_max=float(np.abs(x[-1] - x0).max() * 1e3),
               dip_max=dip, force_over_slow=fast, settle_v=float(settle))
    ok = dict(step=err.max() <= GATE_STEP, slope=abs(s / line - 1) <= GATE_SLOPE)
    if os.environ.get("DK_ANCHOR"):
        ok["creep"] = np.abs(creep).max() <= GATE_CREEP
    return res, ok


def part_buckle(a, C, mu, h, tc):
    free = np.arange(6, 10)
    Lf = free * LL
    x0 = Lf + LL
    sim = Sim(cable_xml(C, mu, h, tc, 5.0, 1, a.impratio), x0, a.iterations)
    st, _, _ = sim.run(sim.state, np.tile(x0, (100, 1)))
    v = np.array(st[1])                                            # (a small sideways push, or it stays straight)
    v[:, 1:] += 1e-2 * np.random.default_rng(0).standard_normal((sim.B, sim.m.nv - 1))
    st = (st[0], sim.jnp.asarray(v, sim.R), st[2])
    n = 1500
    u = x0 - 1e-3 * np.minimum(1.0, (np.arange(n) + 1) / 500)[:, None]
    st, F, _ = sim.run(st, u)
    P = -F[-50:].mean(0)
    euler, chain = 4 * np.pi ** 2 * EI / Lf ** 2, 4 * EI / LL ** 2 * np.sin(np.pi * LL / Lf) ** 2
    res = dict(free_mm=(Lf * 1e3).tolist(), push_N=P.round(5).tolist(), euler_N=euler.round(5).tolist(),
               chain_N=chain.round(5).tolist(), end_v=float(np.abs(np.asarray(st[1])).max()))
    return res, dict(euler=np.abs(P / euler - 1).max() <= GATE_EULER, chain=np.abs(P / chain - 1).max() <= GATE_CHAIN)


def part_grad(a, C, mu, h, tc):
    import jax
    inside = INSIDE[::3]
    x0 = NL * LL - inside
    line = 2 * mu * lindley(C)
    sim = Sim(cable_xml(C, mu, h, tc, 1.3 * line * INSIDE.max(), a.axes, a.impratio), x0, a.iterations)
    jnp, R, rng = sim.jnp, sim.R, np.random.default_rng(0)
    st, _, _ = sim.run(sim.state, np.tile(x0, (150, 1)))
    slow, F, _ = sim.run(st, pull_targets(x0, ((2e-3, 125), (1e-3, 100)), h))
    u_slide = pull_targets(x0, ((2e-3, 125), (1e-3, 100)), h)[-1]
    u_hold = x0 + 0.6 * F[-20:].mean(0) / KP
    held, _, _ = sim.run(st, x0 + (u_hold - x0) * np.minimum(1.0, (np.arange(300) + 1) / 100)[:, None])
    res = {}
    for name, s0, u0, v in (("hold", held, u_hold, 0.0), ("slide", slow, u_slide, 1e-3)):
        for n in (1, 20):
            U = jnp.asarray(pull_targets(u0, ((v, n),), h), R)
            Z = jnp.zeros((n, sim.B), R)

            def loss(q, vv, U):  # the travel, as the servo's force (N)
                return KP * jnp.mean(sim.scan((q, vv, s0[2]), U, Z)[1][1], 0)
            g = jax.jit(jax.grad(lambda *x: jnp.sum(loss(*x)), argnums=(0, 1, 2)))(s0[0], s0[1], U)
            lf, errs, an_, fd_ = jax.jit(loss), [], [], []
            for _ in range(12):
                d = [rng.standard_normal(x.shape) * e for x, e in ((s0[0], 1e-6), (s0[1], 1e-4), (U, 2e-6))]
                d[0][:, 1:] *= 10
                an = sum((np.asarray(gi, np.float64) * di).sum(1 - ax) for gi, di, ax in zip(g, d, (0, 0, 1)))
                lo, hi = [[x + sg * jnp.asarray(di, R) for x, di in zip((*s0[:2], U), d)] for sg in (-1, 1)]
                fd = (np.asarray(lf(*hi), np.float64) - np.asarray(lf(*lo), np.float64)) / 2
                an_.append(an)
                fd_.append(fd)
                errs.append(np.abs(an - fd) / np.maximum(np.maximum(np.abs(an), np.abs(fd)), 1e-12))
            an_, fd_ = np.array(an_).ravel(), np.array(fd_).ravel()
            res[f"{name}_{n}"] = dict(median_err=float(np.median(errs)), p90_err=float(np.quantile(errs, 0.9)),
                                      cosine=float(an_ @ fd_ / np.linalg.norm(an_) / np.linalg.norm(fd_)),
                                      size_ratio=float(np.linalg.norm(an_) / np.linalg.norm(fd_)),
                                      fd_rms_N=float(np.sqrt(np.mean(fd_ ** 2))))
            print(name, n, res[f"{name}_{n}"], flush=True)
    return res, dict(finite=all(np.isfinite(r["median_err"]) for r in res.values()))


def main():
    global NL, LL
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=("slip", "buckle", "grad"), required=True)
    ap.add_argument("--squeeze", type=float, default=0.05)
    ap.add_argument("--mu", type=float, default=0.5)
    ap.add_argument("--h", type=float, default=0.002)
    ap.add_argument("--links", type=int, default=15)
    ap.add_argument("--axes", type=int, default=2, help="1: bends only towards the walls (more than 15 links: at most 32 "
                    "dofs on a contact's chain)")
    ap.add_argument("--impratio", type=float, default=5.0)
    ap.add_argument("--iterations", type=int, default=50)
    a = ap.parse_args()
    NL, LL = a.links, 0.12 / a.links
    import jax
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    part = dict(slip=part_slip, buckle=part_buckle, grad=part_grad)[a.part]
    res, ok = part(a, a.squeeze, a.mu, a.h, 2 * a.h)
    ok = {k: bool(v) for k, v in ok.items()}
    res.update(part=a.part, args=vars(a), anchor=os.environ.get("DK_ANCHOR"), gates=ok, ok=all(ok.values()))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
