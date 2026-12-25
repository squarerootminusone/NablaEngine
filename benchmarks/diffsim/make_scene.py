"""The shared scene and start states of the simulator comparison, made once from Play2Perfect's training code.

  python make_scene.py P2P_BPTT_DIR OUT_DIR

Needs Play2Perfect's port (its bptt/ folder: handplay, nablapo) and MuJoCo. Writes OUT_DIR/p2p_sharpa_iiwa.xml (the
default training scene of configs/p2p_tools.toml: the Sharpa hand on a KUKA iiwa 14 over a table, one tool of the
1,200, all collision shapes boxes, capsules and spheres, no mesh files) with iterations="10" (the training's solver
cap), and OUT_DIR/states.npz: 128 grasp states rolled out with MuJoCo C. Each starts from the training's start pose
(arm at Play2Perfect's configuration, palm down), lowers the palm over the tool and closes the fingers on it at random
strengths; states are taken 0.65 to 0.8 s in, when the fingers press on the tool (rollouts that go unstable
are dropped: MuJoCo's instability warning, a joint past its range, the tool thrown or moving fast). Every simulator starts its worlds
from these states (world i from state i mod 128).
"""
import re
import sys
from pathlib import Path

import numpy as np


def main():
    bptt, out = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(bptt))
    import mujoco
    from nablapo.config import resolve
    from handplay import scene
    from handplay.env import HandPlay
    cfg = resolve(bptt / "configs" / "p2p_tools.toml").config.task
    spec = HandPlay(cfg)
    xml, k = re.subn(r'iterations="\d+"', 'iterations="10"', spec.xml, count=1)
    assert k == 1
    out.mkdir(parents=True, exist_ok=True)
    (out / "p2p_sharpa_iiwa.xml").write_text(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    L = scene.layout(m)
    d = mujoco.MjData(m)
    oq, ov = L["obj_q"], L["obj_v"]
    fing = [i for i, n in enumerate(L["names"]) if n.startswith("a_left")]
    arm_act, arm_q = L["base_act"], L["base_q"]
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    pose0 = scene.pose0(m, L)

    # the tool at rest on the table (hand high)
    q, _, _ = scene.arm_home(m, L, pose0, np.array([0.0, 0.0, 0.13]), scene.palm_down(), spec._arm_pose())
    d.qpos[:] = pose0
    d.qpos[arm_q] = q
    d.qpos[oq:oq + 7] = [0.0, 0.0, 0.08, 1, 0, 0, 0]
    d.ctrl[:] = np.clip(L["read"] @ d.qpos, lo, hi)
    for _ in range(300):
        mujoco.mj_step(m, d)
    rest = d.qpos[oq:oq + 7].copy()
    top = float(rest[2])
    print("tool at rest", np.round(rest, 4))

    obj_bodies = {b for b in range(m.nbody) if int(m.body_rootid[b]) == L["obj_body"]}
    bad = int(mujoco.mjtWarning.mjWARN_BADQACC)
    lim = [(int(m.jnt_qposadr[j]), *m.jnt_range[j]) for j in range(m.njnt) if m.jnt_limited[j]]

    def sane(dd):
        """Joints within their ranges (5 cm or 0.05 rad slack), the tool on or above the table near its start, no
        fast motion: a rollout that left these went unstable without MuJoCo flagging it."""
        ok = all(lo - 0.05 <= dd.qpos[a] <= hi + 0.05 for a, lo, hi in lim)
        t = dd.qpos[oq:oq + 3]
        return ok and 0.0 < t[2] < 0.15 and abs(t[0]) < 0.25 and abs(t[1]) < 0.25 and np.abs(dd.qvel).max() < 10.0

    def roll(z, close, dxy, yaw, seed, keep):
        """The palm from 0.13 m down to z over the tool (0 to 0.4 s), then the fingers closing (0.35 to 0.6 s)."""
        rng = np.random.default_rng(seed)
        d2 = mujoco.MjData(m)
        at = lambda h: scene.arm_home(m, L, pose0, np.array([dxy[0], dxy[1], h]), scene.palm_down(), spec._arm_pose())
        qa0, _, _ = at(0.13)
        qa1, ep, _ = at(z)
        d2.qpos[:] = pose0
        d2.qpos[arm_q] = qa0
        r = rest.copy()
        r[0:2] += dxy
        r[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d2.qpos[oq:oq + 7] = r
        c0 = np.clip(L["read"] @ d2.qpos, lo, hi)
        c1 = c0.copy()
        c1[arm_act] = qa1
        c1[fing] = lo[fing] + close * rng.uniform(0.6, 1.0, len(fing)) * (hi[fing] - lo[fing])
        snaps = []
        for t in range(max(keep)):
            s = (t + 1) * m.opt.timestep
            d2.ctrl[:] = c0
            d2.ctrl[arm_act] = c0[arm_act] + min(1.0, s / 0.4) * (qa1 - c0[arm_act])
            d2.ctrl[fing] = c0[fing] + np.clip((s - 0.35) / 0.25, 0.0, 1.0) * (c1[fing] - c0[fing])
            mujoco.mj_step(m, d2)
            if d2.warning[bad].number or ((t + 1) % 10 == 0 and not sane(d2)):
                return [], ep
            if (t + 1) in keep:
                if not sane(d2):
                    return [], ep
                ho = sum(1 for c in d2.contact[:d2.ncon]
                         if (int(m.geom_bodyid[c.geom1]) in obj_bodies) != (int(m.geom_bodyid[c.geom2]) in obj_bodies)
                         and min(c.geom1, c.geom2) >= 0 and "table" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or "", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""))
                snaps.append((d2.qpos.copy(), d2.qvel.copy(), d2.qacc_warmstart.copy(), d2.ctrl.copy(), d2.ncon, ho))
        return snaps, ep

    dt = m.opt.timestep
    keep = {int(round(s / dt)) for s in (0.65, 0.7, 0.75, 0.8)}
    best = None
    for z in np.arange(0.05, 0.121, 0.01):              # the palm height whose grasp touches the tool most
        snaps, ep = roll(z, 0.9, (0.0, 0.0), 0.0, 0, keep)
        if not snaps:
            print(f"palm z {z:.2f}: unstable")
            continue
        hit, ho = np.mean([s[4] for s in snaps]), np.mean([s[5] for s in snaps])
        print(f"palm z {z:.2f}: contacts {hit:.1f}, hand on tool {ho:.1f}, arm error {ep * 1e3:.1f} mm")
        if ep < 5e-3 and (best is None or ho > best[1]):
            best = (z, ho)
    z = best[0]
    rng = np.random.default_rng(1)
    S = []
    i = 0
    while len(S) < 128:
        assert i < 2000, "too few stable rollouts"
        snaps, _ = roll(z + rng.uniform(-0.005, 0.005), rng.uniform(0.6, 1.0), rng.uniform(-0.01, 0.01, 2),
                        rng.uniform(-0.3, 0.3), 100 + i, keep)
        S += snaps
        i += 1
    S = S[:128]
    print(f"{i} rollouts for {len(S) // 4} kept")
    st = {k: np.array([s[j] for s in S], np.float64) for j, k in enumerate(("qpos", "qvel", "warm", "ctrl"))}
    st["ncon"] = np.array([s[4] for s in S], np.int32)
    st["hand_tool"] = np.array([s[5] for s in S], np.int32)
    np.savez(out / "states.npz", **st)
    print(f"palm z {z:.3f}; {len(S)} states, MuJoCo C contacts mean {st['ncon'].mean():.1f}, "
          f"min {st['ncon'].min()}, max {st['ncon'].max()}, hand on tool mean {st['hand_tool'].mean():.1f}")


if __name__ == "__main__":
    main()
