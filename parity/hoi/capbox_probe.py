"""The engine's capsule-box routine (forest_engine/step.py capsule_box, a port of MuJoCo Warp's, itself of MuJoCo's
mjc_CapsuleBox) in numpy, in float32 and float64, with the branch it takes. Used to find why the engine returns one
contact where MuJoCo returns two.

  python -m hoi.capbox_probe --scene s2_grip_pad_pill --states 3
"""
import argparse

import mujoco
import numpy as np

from . import mjc, scenes


def sdiv(x, y, F):
    return x / (y if y != 0 else F(1e-15))


def sphere_box(c, r, bs, F):
    cl = np.maximum(-bs, np.minimum(bs, c))
    d = cl - c
    dd = np.sqrt(F(d @ d))
    if dd <= F(1e-15):
        fd = [abs((1 if i % 2 else -1) * bs[i // 2] - c[i // 2]) for i in range(6)]
        return F(-min(fd) - r)
    return F(dd - r)


def capsule_box(pos, axis, r, hl, bs, F, eps=1e-15, trace=None, tie=0.0):
    """pos, axis: capsule centre and axis in the box frame. Returns the list of (segment coordinate, distance)."""
    pos, axis, bs = pos.astype(F), axis.astype(F), bs.astype(F)
    r, hl, one = F(r), F(hl), F(1)
    ha = axis * hl
    axisdir = int(ha[0] > 0) + 2 * int(ha[1] > 0) + 4 * int(ha[2] > 0)
    bestdist, bestseg, bestbox = F(1e32), F(-12), F(0)
    cltype, clface, clcorner, cledge = -4, -12, -123, -123
    cand = []
    for i in (-1, 1):
        tip = pos + F(i) * ha
        bp = tip.copy()
        nout, axout = 0, -1
        for j in range(3):
            if bp[j] < -bs[j]:
                nout, axout, bp[j] = nout + 1, j, -bs[j]
            elif bp[j] > bs[j]:
                nout, axout, bp[j] = nout + 1, j, bs[j]
        if nout > 1:
            continue
        dist = F((bp - tip) @ (bp - tip))
        cand.append(("end", i, float(dist)))
        if dist < bestdist:
            bestdist, bestseg, cltype, clface = dist, F(i), -2 + i, axout
    for i in range(8):
        for j in range(3):
            if i & (1 << j):
                continue
            bpt = np.array([(1 if i & 1 else -1) * bs[0], (1 if i & 2 else -1) * bs[1], (1 if i & 4 else -1) * bs[2]], F)
            bpt[j] = 0
            dif = bpt - pos
            u, v = F(-bs[j] * dif[j]), F(ha @ dif)
            ma, mb, mc = F(bs[j] * bs[j]), F(-bs[j] * ha[j]), F(hl * hl)
            det = F(ma * mc - mb * mb)
            if abs(det) < F(1e-15):
                continue
            idet = one / det
            x1, x2 = F((mc * u - mb * v) * idet), F((ma * v - mb * u) * idet)
            s1 = s2 = 1
            if x1 > 1:
                x1, s1, x2 = one, 2, sdiv(v - mb, mc, F)
            elif x1 < -1:
                x1, s1, x2 = -one, 0, sdiv(v + mb, mc, F)
            over = x2 > 1
            if over or x2 < -1:
                if over:
                    x2, s2, x1 = one, 2, sdiv(u - mb, ma, F)
                else:
                    x2, s2, x1 = -one, 0, sdiv(u + mb, ma, F)
                if x1 > 1:
                    x1, s1 = one, 2
                elif x1 < -1:
                    x1, s1 = -one, 0
            dif = dif - ha * x2
            dif[j] += bs[j] * x1
            ct = s1 * 3 + s2
            dsq = F(dif @ dif)
            cand.append((f"edge i{i} j{j} ct{ct}", float(x2), float(dsq)))
            take = dsq < bestdist - F(eps)
            if tie and cltype >= 0 and cltype // 3 == 1 and ct // 3 == 1 and abs(dsq - bestdist) <= F(tie) * bestdist:
                # two box edges at the same distance within rounding: the one the capsule leans towards is the one
                # from which the second contact exists (exact arithmetic picks it)
                has = lambda corner, edge: ((axisdir ^ corner) & (7 - (1 << edge))) in (1, 2, 4)
                old, new = has(clcorner, cledge), has(i + (1 << j) * (ct // 6), j)
                if old != new:
                    take = new
            if take:
                bestdist, bestseg, bestbox = dsq, x2, x1
                clcorner, cledge, cltype = i + (1 << j) * (ct // 6), j, ct
    if cltype == -4:
        return []
    second, branch = F(-4), "none"
    if cltype >= 0 and cltype // 3 != 1:
        branch = "corner"
        c1 = axisdir ^ clcorner
        if c1 not in (0, 7):
            if c1 in (1, 2, 4):
                mul = 1
            else:
                mul, c1 = -1, 7 - c1
            ax, ax1, ax2 = {1: (0, 1, 2), 2: (1, 2, 0), 4: (2, 0, 1)}[c1]
            if axis[ax] * axis[ax] > 0.5:
                second = min(one - F(mul) * bestseg, F(2) * sdiv(bs[ax], abs(ha[ax]), F))
                branch += " along"
            else:
                m = F(2) * min(sdiv(bs[ax1], abs(ha[ax1]), F), sdiv(bs[ax2], abs(ha[ax2]), F))
                second = -min(one + F(mul) * bestseg, m)
                branch += " across"
            second *= F(mul)
        else:
            branch += f" c1={c1}: no second"
    elif cltype >= 0 and cltype // 3 == 1:
        branch = "edge"
        c1 = (axisdir ^ clcorner) & (7 - (1 << cledge))
        if c1 in (1, 2, 4):
            ax = cledge
            ax1, ax2 = {0: (1, 2), 1: (2, 0), 2: (0, 1)}[cledge]
            if abs(axis[ax1]) > abs(axis[ax2]):
                ax1 = ax2
            ax2 = 3 - ax - ax1
            if c1 & (1 << ax2):
                mul, second = 1, one - bestseg
            else:
                mul, second = -1, one + bestseg
            second = min(F(2) * sdiv(bs[ax2], abs(ha[ax2]), F), second)
            e2 = one - bestbox if ((axisdir & (1 << ax)) != 0) == ((c1 & (1 << ax2)) != 0) else one + bestbox
            second = min(bs[ax] * sdiv(e2, abs(ha[ax]), F), second)
            second *= F(mul)
        else:
            branch += f" c1={c1}: no second"
    elif clface != -1:
        branch = "end on face"
        mul = 1 if cltype == -3 else -1
        second = F(2)
        t1 = pos - ha * F(mul)
        for i in range(3):
            if i == clface:
                continue
            har = sdiv(F(mul), ha[i], F)
            for e1 in ((bs[i] - t1[i]) * har, (-bs[i] - t1[i]) * har):
                if 0 < e1 < second:
                    second = e1
        second *= F(mul)
    else:
        branch = "end inside: no second"
    out = []
    for e in range(2):
        if e == 1 and not second > -3:
            break
        seg = bestseg if e == 0 else bestseg + second
        out.append((float(seg), float(sphere_box(pos + ha * seg, r, bs, F))))
    if trace is not None:
        trace.update(cltype=cltype, clface=clface, clcorner=clcorner, cledge=cledge, bestseg=float(bestseg),
                     bestbox=float(bestbox), bestdist=float(bestdist), second=float(second), branch=branch,
                     near=sorted(cand, key=lambda c: c[2])[:4])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", required=True)
    p.add_argument("--states", type=int, default=3)
    p.add_argument("--eps", type=float, default=1e-15)
    p.add_argument("--tie", type=float, default=0.0, help="relative tie width of the float32 fix (0: the engine as it is)")
    a = p.parse_args()
    np.set_printoptions(precision=7, suppress=True, linewidth=200)
    sc = scenes.get(a.scene)
    m = mujoco.MjModel.from_xml_string(sc.xml)
    d = mujoco.MjData(m)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    q = ref["qpos"][:T].reshape(T * B, -1).astype(np.float32)
    G = mujoco.mjtGeom
    pairs = [(int(m.pair_geom1[k]), int(m.pair_geom2[k])) for k in range(m.npair)]
    cb = [(g1, g2) if m.geom_type[g1] == G.mjGEOM_CAPSULE else (g2, g1) for g1, g2 in pairs
          if {int(m.geom_type[g1]), int(m.geom_type[g2])} == {int(G.mjGEOM_CAPSULE), int(G.mjGEOM_BOX)}]
    count, segdiff = {}, []
    shown = 0
    for i in range(len(q)):
        d.qpos[:] = q[i]
        mujoco.mj_kinematics(m, d)
        for gc, gb in cb:
            R = d.geom_xmat[gb].reshape(3, 3)
            pos = R.T @ (d.geom_xpos[gc] - d.geom_xpos[gb])
            axis = R.T @ d.geom_xmat[gc].reshape(3, 3)[:, 2]
            res = {}
            for F in (np.float32, np.float64):
                tr = {}
                out = capsule_box(pos, axis, m.geom_size[gc, 0], m.geom_size[gc, 1], m.geom_size[gb], F, a.eps, tr,
                                  a.tie if F is np.float32 else 0.0)
                res[F.__name__] = (sum(dd < 0 for _, dd in out), out, tr)
            k = (res["float32"][0], res["float64"][0])
            count[k] = count.get(k, 0) + 1
            if k[0] == k[1] and k[0] > 0:
                s32 = sorted(x for x, dd in res["float32"][1] if dd < 0)
                s64 = sorted(x for x, dd in res["float64"][1] if dd < 0)
                segdiff.append(max(abs(x - y) for x, y in zip(s32, s64)))
            if k[0] != k[1] and shown < a.states:
                shown += 1
                print(f"\nstate {i} pair capsule {m.geom(gc).name} box {m.geom(gb).name}: pos {pos} axis {axis}")
                for n, (c, out, tr) in res.items():
                    print(f"  {n}: {c} contacts {[(round(s, 6), f'{dd:.3e}') for s, dd in out]}")
                    print(f"     {tr}")
    print("\n(float32 contacts, float64 contacts): states", count)
    if segdiff:
        sd = np.array(segdiff)
        print(f"same counts: segment coordinate difference median {np.median(sd):.2e} p99 {np.percentile(sd, 99):.2e} "
              f"max {sd.max():.2e}, above 1e-3: {int((sd > 1e-3).sum())} of {len(sd)}")


if __name__ == "__main__":
    main()
