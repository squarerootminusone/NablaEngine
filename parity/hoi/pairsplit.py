"""Where does the finger-on-finger force gap come from? Contact by contact, the engine against MuJoCo C at the same
states (one substep each, MuJoCo with a converged solver), split three ways:

1. by kind of pair (robot-robot, object-robot, ...) and geom types (capsule-capsule, cylinder-cylinder, ...);
2. by penetration depth in units of the pair's impedance width (solimp[2]): the impedance only has a slope for
   0 < depth < width, so a gap that comes from the slope sits there;
3. for capsule-capsule pairs, by the angle between the two axes and whether the closest points lie inside both
   segments: the engine (MuJoCo Warp's normal equations, det = ma mc - mb^2 in float32) loses digits there for
   near-parallel axes, MuJoCo C (cross-product identities, double) does not. The script also replays both closest-point
   formulas on MuJoCo's geometry (the engine's in float32, MuJoCo's in double) and reports how far that alone moves the
   contact point, next to the measured move.

Each table has two floors: MuJoCo against itself with every collision shape moved by 0.5 and 4 float32 units of its
distance from the origin (mjc.one_step's displacement, positions only).

  python -m hoi.pairsplit --scene s5_grab_phone --states 2000 --out out/pairsplit/s5_grab_phone
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

from . import mjc, scenes
from .validate import rel
from .zoom import kinds

GT = {0: "plane", 1: "hfield", 2: "sphere", 3: "capsule", 4: "ellipsoid", 5: "cylinder", 6: "box", 7: "mesh"}
F32 = np.float32


def fma32(a, b, c):
    """float32 fused multiply-add a * b + c (one rounding), as the engine's RFMA."""
    return F32(np.float64(a) * np.float64(b) + np.float64(c))


def seg_mj(p1, a1, p2, a2):
    """MuJoCo C 3.17 mjc_segWeights on the capsule segments p - a .. p + a (double). Returns (points on segment 1 and
    2 of the first closest pair, interior: both weights strictly inside (0, 1) before clamping, parallel)."""
    A, Bp, C, Dp = p1 - a1, p1 + a1, p2 - a2, p2 + a2
    ab, cd, ca = Bp - A, Dp - C, A - C
    d1, d2, d3, d4, d5 = ab @ ab, cd @ cd, cd @ ca, ab @ ca, ab @ cd
    s0, s1 = -d4 / d1, (d5 - d4) / d1
    cr = np.cross(ab, cd)
    det = cr @ cr
    if det > 1e-8 * d1 * d2:
        s_raw = (cr @ np.cross(cd, ca)) / det
        s = min(max(s_raw, 0.0), 1.0)
        t = (d5 * s + d3) / d2
        interior = 0 < s_raw < 1 and 0 < t < 1
        if t < 0:
            s, t = min(max(s0, 0), 1), 0.0
        elif t > 1:
            s, t = min(max(s1, 0), 1), 1.0
        return A + s * ab, C + t * cd, interior, False
    t = d3 / d2
    s = 0.0
    if t < 0:
        s, t = min(max(s0, 0), 1), 0.0
    elif t > 1:
        s, t = min(max(s1, 0), 1), 1.0
    return A + s * ab, C + t * cd, False, True


def seg_engine32(p1, a1, p2, a2):
    """The engine's capcap_setup + capcap_params (non-parallel branch) in float32 with its FMAs. Returns the points
    on both segments, and whether its parallel test (|det| < 1e-15) fired (then None points)."""
    p1, a1, p2, a2 = (np.asarray(x, F32) for x in (p1, a1, p2, a2))
    dif = (p1 - p2).astype(F32)
    dot = lambda x, y: fma32(x[2], y[2], fma32(x[0], y[0], F32(x[1] * y[1])))   # the engine's dot3_rn
    ma, mb, mc = dot(a1, a1), F32(-dot(a1, a2)), dot(a2, a2)
    u, v = F32(-dot(a1, dif)), dot(a2, dif)
    det = fma32(ma, mc, -F32(mb * mb))
    if abs(det) < 1e-15:
        return None, None, True
    x1 = F32(fma32(mc, u, -F32(mb * v)) / det)
    x2 = F32(fma32(ma, v, -F32(mb * u)) / det)
    if x1 > 1:
        x1, x2 = F32(1), F32(F32(v - mb) / mc)
    elif x1 < -1:
        x1, x2 = F32(-1), F32(F32(v + mb) / mc)
    if x2 > 1 or x2 < -1:
        hi = x2 > 1
        x2 = F32(1 if hi else -1)
        raw = F32(F32(u - mb) / ma) if hi else F32(F32(u + mb) / ma)
        x1 = F32(min(max(raw, F32(-1)), F32(1)))
    v1 = np.array([fma32(a1[k], x1, p1[k]) for k in range(3)], F32)
    v2 = np.array([fma32(a2[k], x2, p2[k]) for k in range(3)], F32)
    return v1.astype(np.float64), v2.astype(np.float64), False


def surf_mid(v1, r1, v2, r2):
    """mjraw_SphereSphere's contact point: midway between the two surfaces on the line of centres."""
    n = v2 - v1
    n /= max(np.linalg.norm(n), 1e-300)
    dist = np.linalg.norm(v2 - v1) - r1 - r2
    return v1 + n * (r1 + 0.5 * dist)


def mj_contacts(m, d, look):
    """MuJoCo's contacts after a forward pass: per pair a list of (dist, pos, normal, normal force, geom1, geom2)."""
    out = defaultdict(list)
    pyr = m.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL
    for k in range(d.ncon):
        c = d.contact[k]
        p = look.get((int(c.geom[0]), int(c.geom[1])), -1)
        if p < 0:
            continue
        a, dim = int(c.efc_address), int(c.dim)
        if a < 0:
            fn = 0.0
        elif pyr and dim > 1:
            fn = float(d.efc_force[a:a + 2 * (dim - 1)].sum())
        else:
            fn = float(d.efc_force[a])
        out[p].append((float(c.dist), c.pos.copy(), c.frame[:3].copy(), fn, int(c.geom[0]), int(c.geom[1])))
    return out


def match(A, B):
    """Greedy nearest-position matching of two equally long contact lists of one pair: index pairs (i in A, j in B)."""
    free = list(range(len(B)))
    out = []
    for i, a in enumerate(A):
        j = min(free, key=lambda j: np.linalg.norm(B[j][1] - a[1]))
        free.remove(j)
        out.append((i, j))
    return out


def angle_deg(n1, n2):
    """Angle between two normals in degrees, the sign of n2 chosen to make it the smaller (pair order can flip it)."""
    c = abs(float(n1 @ n2))
    s = float(np.linalg.norm(np.cross(n1, n2)))
    return float(np.degrees(np.arctan2(s, c)))


def q(x, f="%.1e"):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return "%9s %9s" % ("-", "-")
    return ("%9s %9s" % (f % np.median(x), f % np.percentile(x, 90)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--states", type=int, default=2000)
    ap.add_argument("--floors", default="0.5,4", help="displacements (float32 units) of the MuJoCo floors")
    ap.add_argument("--out")
    a = ap.parse_args()
    from .engine import Engine
    sc = scenes.get(a.scene)
    m0 = mujoco.MjModel.from_xml_string(sc.xml)
    m = mjc.tight(m0)
    T, B, _ = sc.ctrl.shape
    ref = mjc.rollout(m0, sc.qpos0, sc.qvel0, sc.ctrl, sc.substeps)
    r32 = lambda x: x[:T].reshape(T * B, -1).astype(np.float32).astype(np.float64)
    Q, V, W, U = r32(ref["qpos"]), r32(ref["qvel"]), r32(ref["warm"]), sc.ctrl.reshape(T * B, -1).astype(np.float32).astype(np.float64)
    touch = np.nonzero(ref["ncon"][:T].reshape(T * B, -1).sum(1) > 0)[0]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(touch, min(a.states, len(touch)), replace=False))
    q_, v_, w_, u_ = Q[pick], V[pick], W[pick], U[pick]
    eng = Engine(m, 1, max_contacts=sc.meta.get("max_contacts"))
    _, vE, c = eng.contacts(q_, v_, w_, u_)
    pk = kinds(m, sc)
    look = mjc.pair_lookup(m)
    width = m.pair_solimp[:, 2]
    floors = [float(x) for x in a.floors.split(",") if x]
    gp0 = m.geom_pos.copy()
    md = [m.__copy__() for _ in floors]
    d = mujoco.MjData(m)
    rngf = np.random.default_rng(1)
    rows = []       # per matched contact
    srows = []      # per state
    nmis = defaultdict(lambda: [0, 0])   # per kind: [states-pairs with another count, all states-pairs]
    for i in range(len(pick)):
        mjc._set(m, d, q_[i], v_[i], w_[i])
        d.ctrl[:] = u_[i]
        mujoco.mj_forward(m, d)
        M = mj_contacts(m, d, look)
        xpos, xmat = d.geom_xpos.copy(), d.geom_xmat.copy().reshape(-1, 3, 3)
        dd = mujoco.MjData(m)
        mjc._set(m, dd, q_[i], v_[i], w_[i]); dd.ctrl[:] = u_[i]
        mujoco.mj_step(m, dd)
        vM = dd.qvel.copy()
        # floors: the same state with displaced collision shapes
        Fl, vF = [], []
        rr = np.linalg.norm(xpos, axis=1, keepdims=True)
        for mf, disp in zip(md, floors):
            mf.geom_pos[:] = gp0 + rngf.standard_normal(gp0.shape) * (disp * mjc.ULP32 * rr)
            df = mujoco.MjData(mf)
            mjc._set(mf, df, q_[i], v_[i], w_[i]); df.ctrl[:] = u_[i]
            mujoco.mj_forward(mf, df)
            Fl.append(mj_contacts(mf, df, look))
            mujoco.mj_step(mf, df)
            vF.append(df.qvel.copy())
        # the engine's contacts of this state
        Ec = defaultdict(list)
        for k in np.nonzero(c["valid"][i])[0]:
            Ec[int(c["pair"][i, k])].append((float(c["dist"][i, k]), c["pos"][i, k].astype(np.float64),
                                             c["normal"][i, k].astype(np.float64), float(c["force_normal"][i, k])))
        flag = dict(nearpar=False, rr=False)
        for p in set(M) | set(Ec):
            kd = pk[p]
            nmis[kd][1] += 1
            if len(M.get(p, [])) != len(Ec.get(p, [])):
                nmis[kd][0] += 1
                continue
            mlist, elist = M[p], Ec[p]
            for jm, je in match(mlist, elist):
                dm, pm, nm, fm, g1, g2 = mlist[jm]
                de, pe, ne, fe = elist[je]
                t1, t2 = int(m.geom_type[g1]), int(m.geom_type[g2])
                gt = "-".join(sorted((GT[t1], GT[t2])))
                rec = dict(state=i, pair=p, kind=kd, gtype=gt, dist=dm, x=max(-dm, 0.0) / max(width[p], 1e-12),
                           ddist=de - dm, dpos=float(np.linalg.norm(pe - pm)), dnorm=angle_deg(ne, nm), fM=fm, fE=fe,
                           relF=abs(fe - fm) / max(abs(fm), 1e-3), sgnF=(fe - fm) / max(abs(fm), 1e-3))
                for fi, Fp in enumerate(Fl):   # floor contacts of the same pair, nearest by position
                    cand = Fp.get(p, [])
                    if len(cand) == len(mlist):
                        jf = min(range(len(cand)), key=lambda j: np.linalg.norm(cand[j][1] - pm))
                        rec[f"relF_f{fi}"] = abs(cand[jf][3] - fm) / max(abs(fm), 1e-3)
                        rec[f"dpos_f{fi}"] = float(np.linalg.norm(cand[jf][1] - pm))
                        rec[f"ddist_f{fi}"] = cand[jf][0] - dm
                if t1 == 3 and t2 == 3:
                    z1, z2 = xmat[g1][:, 2], xmat[g2][:, 2]
                    hl1, hl2, r1, r2 = m.geom_size[g1, 1], m.geom_size[g2, 1], m.geom_size[g1, 0], m.geom_size[g2, 0]
                    th = float(np.degrees(np.arctan2(np.linalg.norm(np.cross(z1, z2)), abs(z1 @ z2))))
                    w1, w2, inner, par = seg_mj(xpos[g1], hl1 * z1, xpos[g2], hl2 * z2)
                    e1, e2, epar = seg_engine32(xpos[g1], hl1 * z1, xpos[g2], hl2 * z2)
                    pred = np.nan if epar or par else float(np.linalg.norm(surf_mid(e1, r1, e2, r2) - surf_mid(w1, r1, w2, r2)))
                    axis = z1
                    dv = pe - pm
                    rec.update(theta=th, interior=bool(inner), mj_par=bool(par), eng_par=bool(epar), pred=pred,
                               dpos_ax=float(abs(dv @ axis)), dpos_lat=float(np.linalg.norm(dv - (dv @ axis) * axis)))
                    if kd == "robot-robot" and inner and th < 2.0:
                        flag["nearpar"] = True
                if kd == "robot-robot":
                    flag["rr"] = True
                rows.append(rec)
        srows.append(dict(state=i, gapE=float(rel(vE[i], vM)), **{f"gapF{fi}": float(rel(vF[fi], vM)) for fi in range(len(floors))},
                          nearpar=flag["nearpar"], rr=flag["rr"]))
    R = rows
    print(f"{a.scene}: {len(pick)} states, {len(R)} matched contacts; cone {m.opt.cone}, timestep {m.opt.timestep}; "
          f"floors {floors} float32 units")
    fl = range(len(floors))
    hdr = "  ".join([f"relF E med/p90     "] + [f"relF fl{floors[k]} med/p90 " for k in fl])
    print("\n1. per kind and geom types (relF: |F_E - F_M| / max(F_M, 1e-3 N); ddist m; dpos m; normal deg)")
    print(f"   {'kind':14s} {'geoms':20s} {'n':>6s} {'count≠':>7s}  {hdr}  |ddist| med/p90      dpos med/p90         normal med/p90")
    groups = defaultdict(list)
    for r in R:
        groups[(r["kind"], r["gtype"])].append(r)
    out = dict(scene=a.scene, floors=floors, by_type={}, by_depth={}, capcap={}, states={})
    for (kd, gt), G in sorted(groups.items(), key=lambda x: (x[0][0], -len(x[1]))):
        mis = nmis[kd][0] / max(nmis[kd][1], 1)
        cols = [q([r["relF"] for r in G])] + [q([r.get(f"relF_f{k}", np.nan) for r in G]) for k in fl]
        print(f"   {kd:14s} {gt:20s} {len(G):6d} {mis:7.4f}  " + "  ".join(cols) +
              f"  {q([abs(r['ddist']) for r in G])}  {q([r['dpos'] for r in G])}  {q([r['dnorm'] for r in G])}")
        out["by_type"][f"{kd}|{gt}"] = dict(n=len(G), relF_med=float(np.median([r["relF"] for r in G])),
                                           **{f"relF_f{k}_med": float(np.nanmedian([r.get(f"relF_f{k}", np.nan) for r in G])) for k in fl},
                                           ddist_med=float(np.median([abs(r["ddist"]) for r in G])),
                                           dpos_med=float(np.median([r["dpos"] for r in G])))
    print("\n2. per kind and depth in impedance widths x = depth / solimp width (slope only for 0 < x < 1)")
    bins = [(-np.inf, 0.0, "x = 0 (dist >= 0)"), (0.0, 0.5, "0 < x < 0.5"), (0.5, 1.0, "0.5 <= x < 1"),
            (1.0, 3.0, "1 <= x < 3"), (3.0, np.inf, "x >= 3")]
    print(f"   {'kind':14s} {'depth':18s} {'n':>6s}  {hdr}  |ddist| med/p90")
    for kd in sorted({r["kind"] for r in R}):
        for lo, hi, lab in bins:
            G = [r for r in R if r["kind"] == kd and ((r["x"] == 0) if lo < 0 else (r["x"] > 0 and lo <= r["x"] < hi))]
            if not G:
                continue
            cols = [q([r["relF"] for r in G])] + [q([r.get(f"relF_f{k}", np.nan) for r in G]) for k in fl]
            print(f"   {kd:14s} {lab:18s} {len(G):6d}  " + "  ".join(cols) + f"  {q([abs(r['ddist']) for r in G])}")
            out["by_depth"][f"{kd}|{lab}"] = dict(n=len(G), relF_med=float(np.median([r["relF"] for r in G])))
    print("\n3. capsule-capsule pairs by axis angle and closest points (interior: inside both segments)")
    print(f"   {'kind':14s} {'angle':12s} {'inside':6s} {'n':>5s}  {'relF E med/p90':19s}  {'relF fl0 med/p90':19s}  "
          f"{'dpos along axis':19s}  {'dpos across':19s}  {'replay f32 move':19s} mj_par eng_par")
    abins = [(0, 0.1), (0.1, 0.5), (0.5, 2), (2, 10), (10, 90.1)]
    for kd in sorted({r["kind"] for r in R if "theta" in r}):
        for lo, hi in abins:
            for inner in (True, False):
                G = [r for r in R if r["kind"] == kd and "theta" in r and lo <= r["theta"] < hi and r["interior"] == inner]
                if not G:
                    continue
                print(f"   {kd:14s} {f'{lo}-{hi} deg':12s} {str(inner):6s} {len(G):5d}  {q([r['relF'] for r in G])}  "
                      f"{q([r.get('relF_f0', np.nan) for r in G])}  {q([r['dpos_ax'] for r in G])}  {q([r['dpos_lat'] for r in G])}  "
                      f"{q([r['pred'] for r in G])} {sum(r['mj_par'] for r in G):5d} {sum(r['eng_par'] for r in G):5d}")
                out["capcap"][f"{kd}|{lo}-{hi}|{inner}"] = dict(n=len(G), relF_med=float(np.median([r["relF"] for r in G])),
                                                               dpos_ax_med=float(np.median([r["dpos_ax"] for r in G])),
                                                               pred_med=float(np.nanmedian([r["pred"] for r in G])) if any(np.isfinite(r["pred"]) for r in G) else None)
    C = [r for r in R if "theta" in r and np.isfinite(r["pred"]) and r["dpos_ax"] > 0 and r["pred"] > 0]
    if len(C) > 10:
        x, y = np.log10([r["pred"] for r in C]), np.log10([r["dpos_ax"] for r in C])
        rk = lambda z: np.argsort(np.argsort(z))
        print(f"   rank correlation of the replayed float32 move with the measured move along the axis: "
              f"{np.corrcoef(rk(x), rk(y))[0, 1]:.2f} over {len(C)} contacts")
    print("\n4. one-substep velocity gap (validate's metric) per state: engine and floors against MuJoCo")
    S = srows
    for lab, sel in (("all states", lambda s: True), ("robot-robot contact", lambda s: s["rr"]),
                     ("no robot-robot contact", lambda s: not s["rr"]),
                     ("inside near-parallel (<2 deg) robot capsule pair", lambda s: s["nearpar"]),
                     ("robot-robot but no such pair", lambda s: s["rr"] and not s["nearpar"])):
        G = [s for s in S if sel(s)]
        if not G:
            continue
        cols = "  ".join([f"engine {q([s['gapE'] for s in G])}"] + [f"floor {floors[k]} {q([s[f'gapF{k}'] for s in G])}" for k in fl])
        print(f"   {lab:50s} {len(G):5d}  {cols}")
        out["states"][lab] = dict(n=len(G), gapE_med=float(np.median([s["gapE"] for s in G])),
                                  **{f"gapF{k}_med": float(np.median([s[f'gapF{k}'] for s in G])) for k in fl})
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(str(p) + ".json", "w"), indent=1)
        keys = sorted({k for r in R for k in r})
        np.savez_compressed(str(p) + "_contacts.npz", **{k: np.array([r.get(k, np.nan) for r in R], dtype=object if k in ("kind", "gtype") else float) for k in keys})


if __name__ == "__main__":
    main()
