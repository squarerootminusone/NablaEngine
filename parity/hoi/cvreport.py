"""Summarize the contact-stiffness study (clariden/cv.sbatch, clariden/physx.sbatch): one table row per variant and
scene, then per variant over scenes.  python3 -m hoi.cvreport OUT/cv [PHYSX_OUT] > table.md   (plain Python, no sim)

Columns
- match: the engine against MuJoCo C at that variant (hoi.validate verdict), median one-step velocity difference.
- sinking (mm): objects at rest on static geoms, p99; deepest on impact (max over all static contacts).
- bounce: median coefficient of restitution of free impacts; creep: frozen-grasp slip in 1 s (mm, median);
  drift: frozen rest drift in 1 s (mm, median).
- gradients at H = 1, 10, 32 control steps (hoi.rollgrad, exact backward pass, one number per world):
  exists = share of worlds where the derivative exists (MuJoCo's slope at 1e-6 agrees with 3e-7); ok = share of those
  where the engine gradient is within 10% of it; ill = share of the worlds with a non-zero gradient whose gradient exceeds 1000x
  their median magnitude; big/med = largest over median magnitude; cos = cosine with MuJoCo's slope over a 1e-2 step (the slope an
  optimizer taking such steps sees).
- pooled sign agreement: over all worlds of the contact scenes (not s1, s6, s29), the share whose gradient has the sign of
  MuJoCo's 1e-2 slope (both non-zero); one row per gradient mode.
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def fmt(x, f="{:.2g}"):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def ill_share(npz, H, mode="exact"):
    try:
        z = np.load(npz)
        g = np.abs(z[f"H{H}_grad_{mode}"])
    except (OSError, KeyError):
        return None
    nz = g[g > 1e-12 * max(g.max(), 1e-300)]   # worlds whose loss the controls reach at all
    if len(nz) < 4:
        return None
    return float((nz > 1000 * np.median(nz)).mean())


def rows(root):
    root = Path(root)
    out = []
    for vd in sorted(p for p in root.iterdir() if p.is_dir()):
        v = vd.name
        scenes = sorted({p.name.split(".")[0] for sub in ("val", "rg", "soft") for p in (vd / sub).glob("s*")})
        for n in scenes:
            r = dict(variant=v, scene=n)
            val = load(vd / "val" / f"{n}.json")
            if val:
                o = val["one_step"]
                r.update(verdict=val.get("verdict") or ("matches" if val["passed"] else "differs"),
                         med=o["rel_qvel"]["median"], p99=o["rel_qvel"]["p99"])
            so = load(vd / "soft" / f"{n}.{v}.soft.json")
            if so:
                g = lambda k, s: (so.get(k) or {}).get(s)
                r.update(sink_rest=g("sink_rest_mm", "p99"), sink_max=g("sink_static_mm", "max"),
                         sink_moving=g("sink_moving_mm", "p99"), bounce=g("bounce_e", "median"),
                         creep=g("creep_mm", "median"), creep_deg=g("creep_deg", "median"), drift=g("rest_drift_mm", "median"))
            rg = load(vd / "rg" / f"{n}.rg.json")
            modes = ["exact"]
            if rg:
                first = next(iter(rg["horizons"].values()))
                modes = [k for k in first["against_derivative"] if k != "clipped 3x median"]
            for mode in modes:
                rm = dict(r) if mode == "exact" else dict(variant=f"{v} [{mode}]", scene=n)
                for H, hz in (rg or {}).get("horizons", {}).items():
                    ad = hz["against_derivative"].get(mode, {})
                    s2 = hz["against_slope"].get("0.01", {}).get(mode, {})
                    rm[f"H{H}"] = dict(exists=hz["derivative_exists"], ok=ad.get("within_10pct"), cos=s2.get("cosine"),
                                       big=hz["largest_over_median"].get(mode),
                                       ill=ill_share(vd / "rg" / f"{n}.rg.npz", H, mode), finite=hz["finite"])
                out.append(rm)
    return out


def physx_rows(px):
    out = {}
    for f in sorted(Path(px).glob("*.json")):
        r = load(f)
        if r:
            out.setdefault(r["scene"], []).append(r)
    return out


def pooled(root, skip=("s1_", "s6_", "s29")):
    print("\nPooled sign agreement with MuJoCo's 1e-2 slope, contact scenes:\n")
    print("| gradient | scenes | H1 | H10 | H32 | derivative exists H10 |")
    print("|---|---|---|---|---|---|")
    for v in sorted(p.name for p in Path(root).iterdir()):
        fs = sorted(f for f in Path(root, v, "rg").glob("*.npz") if not f.name.startswith(skip))
        if not fs:
            continue
        zs = [np.load(f) for f in fs]
        modes = sorted({k.split("_grad_")[1] for k in zs[0].files if "_grad_" in k and "clipped" not in k})
        for m in modes:
            out, ex = [], [z["H10_valid"].mean() for z in zs if "H10_valid" in z.files]
            for H in (1, 10, 32):
                a = n = 0
                for z in zs:
                    if f"H{H}_grad_{m}" in z.files:
                        g, s = z[f"H{H}_grad_{m}"].ravel(), z[f"H{H}_slope_0.01"].ravel()
                        k = (g != 0) & (s != 0)
                        a += int((np.sign(g[k]) == np.sign(s[k])).sum()); n += int(k.sum())
                out.append(fmt(a / n) if n else "–")
            print(f"| {v if m == 'exact' else f'{v} [{m}]'} | {len(zs)} | " + " | ".join(out) + f" | {fmt(np.mean(ex)) if ex else '–'} |")


def main():
    R = rows(sys.argv[1])
    PX = physx_rows(sys.argv[2]) if len(sys.argv) > 2 else {}
    Hs = ("1", "10", "32")
    print("| variant | scene | match | 1-step med | rest sink p99 | impact max | bounce | creep mm/1s | drift mm/1s | "
          + " | ".join(f"H{H} exists/ok/ill/cos" for H in Hs) + " |")
    print("|" + "---|" * (9 + len(Hs)))
    for r in sorted(R, key=lambda r: (r["scene"], r["variant"])):
        gs = []
        for H in Hs:
            h = r.get(f"H{H}")
            gs.append("–" if not h else f"{fmt(h['exists'])}/{fmt(h['ok'])}/{fmt(h['ill'])}/{fmt(h['cos'])}"
                      + ("" if h["finite"] else " NaN"))
        print(f"| {r['variant']} | {r['scene']} | {r.get('verdict', '–')} | {fmt(r.get('med'))} | {fmt(r.get('sink_rest'))} | "
              f"{fmt(r.get('sink_max'))} | {fmt(r.get('bounce'))} | {fmt(r.get('creep'))} | {fmt(r.get('drift'))} | " + " | ".join(gs) + " |")
    pooled(sys.argv[1])
    if PX:
        print("\nPhysX (Isaac Lab 2.3.2, TGS), same start states:\n")
        print("| scene | restitution | iters pos/vel | substeps | rest sink p99 | impact max | bounce | drift mm/1s |")
        print("|---|---|---|---|---|---|---|---|")
        for n, rs in sorted(PX.items()):
            for r in rs:
                g = lambda k, s: (r.get(k) or {}).get(s)
                print(f"| {n} | {r['restitution']} | {r['pos_iters']}/{r['vel_iters']} | {r['substeps']} | {fmt(g('sink_rest_mm', 'p99'))} | "
                      f"{fmt(g('sink_static_mm', 'max'))} | {fmt(g('bounce_e', 'median'))} | {fmt(g('rest_drift_mm', 'median'))} |")


if __name__ == "__main__":
    main()
