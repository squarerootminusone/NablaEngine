"""The README chart (docs/assets/readme/speed_vs_diffsim.svg) from results/clariden_gh200.json: steps per second of each
simulator at 1,024 worlds, forward and forward + backward, in the style of the other README charts (dark card, real
SVG text). NablaEngine's gradient bars are its exact servo adjoint (clamp_kv=1, job 4253635; README.md). Simulators
that ran but could not hold the scene (Newton, JaxSim, Rewarped) or gave no finite gradient (MuJoCo Warp #1423) are
left to the text.

  python chart.py results/clariden_gh200.json ../../docs/assets/readme/speed_vs_diffsim.svg
"""
import json
import sys

R = json.load(open(sys.argv[1]))
runs = R["runs"]


def get(sim, mode, n, **kw):
    for r in runs:
        if r["sim"] == sim and r["mode"] == mode and r["worlds"] == n and all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def get_last(sim, mode, n, **kw):
    hit = None
    for r in runs:
        if r["sim"] == sim and r["mode"] == mode and r["worlds"] == n and all(r.get(k) == v for k, v in kw.items()):
            hit = r
    return hit


M = lambda r: r["steps_per_s"] / 1e6
fmt = lambda x: f"{x:.2f} M" if x >= 0.5 else f"{x * 1e3:.0f}k"
ROWS = [  # (name, detail, forward run, gradient run or the reason there is none)
    ("NablaEngine m30", "", get_last("NablaEngine", "fwd", 1024), get_last("NablaEngine", "grad", 1024, clamp_kv=1)),
    ("NablaEngine 1.0.5", "upstream (sailab-ai)", get("NablaEngine 1.0.5 (upstream)", "fwd", 1024),
     get("NablaEngine 1.0.5 (upstream)", "grad", 1024, clamp_kv=1)),
    ("MuJoCo Warp #1535", "open PR · analytic backward", get("MuJoCo Warp #1535", "fwd", 1024, cone="pyramidal", scene=None),
     get("MuJoCo Warp #1535", "grad", 1024, cone="pyramidal", scene=None)),
    ("MuJoCo C", "4.2 · 288 Grace cores, float64", get("MuJoCo C (CPU, FD)", "fwd", 1024),
     get("MuJoCo C (CPU, FD)", "grad", 1024)),
    ("Genesis", "1.7 · rigid solver", get("Genesis", "fwd", 1024, integrator="implicitfast"),
     get("Genesis", "grad", 1024)),
    ("MJX", "MuJoCo 4.2 · JAX", get("MJX", "fwd", 1024, matmul_precision="highest"),
     get("MJX", "grad", 1024, matmul_precision="highest")),
    ("DiffMJX", "MJX fork · contacts from distance", get("DiffMJX", "fwd", 1024, variant="cfd"),
     get("DiffMJX", "grad", 1024, variant="cfd")),
]
assert all(f and g for _, _, f, g in ROWS), [r[0] for r in ROWS if not (r[2] and r[3])]
SUFFIX = {("MuJoCo C", 1): "· finite differences"}       # after a bar's value
COLS = ("#407bd9", "#52b596")
W, PAD, X0, BW, BH, RH = 880, 28, 270, 470, 16, 64
top = max(max(M(f) for _, _, f, _ in ROWS if f), max(M(g) for *_, g in ROWS if isinstance(g, dict)))
ax = 0.5 * int(top / 0.5 + 1)                      # axis end: the next half million
scale = BW / ax
F = 'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif"'
o = []
y = 30
o.append(f'<text x="{PAD}" y="{y + 12}" font-size="15" font-weight="600" fill="#e6edf3">Million steps per second</text>')
o.append(f'<text x="{W - PAD}" y="{y + 12}" font-size="12" fill="#8b949e" text-anchor="end">longer is faster · '
         f'1,024 worlds · float32 on one GH200 each · MuJoCo C on the CPUs</text>')
y += 40
t0 = y
nt = int(round(ax / 0.5))
for s in range(nt + 1):
    gx = X0 + s * 0.5 * scale
    o.append(f'<line x1="{gx:.1f}" y1="{t0 - 6}" x2="{gx:.1f}" y2="{t0 + len(ROWS) * RH - 14}" stroke="#30363d" '
             f'stroke-width="1"{" stroke-dasharray=\"2 3\"" if s else ""}/>')
    if s % 2 == 0:
        o.append(f'<text x="{gx:.1f}" y="{t0 + len(ROWS) * RH}" font-size="11" fill="#6e7681" text-anchor="middle">'
                 f'{s * 0.5:g}</text>')
for i, (name, detail, f, g) in enumerate(ROWS):
    cy = t0 + i * RH
    o.append(f'<text x="{PAD}" y="{cy + 13}" font-size="14" font-weight="600" fill="#e6edf3">{name}</text>')
    if detail:
        o.append(f'<text x="{PAD}" y="{cy + 31}" font-size="12" fill="#8b949e">{detail}</text>')
    for j, (r, col) in enumerate(((f, COLS[0]), (g, COLS[1]))):
        by = cy + j * (BH + 6)
        if isinstance(r, dict):
            v = M(r)
            bw = max(v * scale, 2.0)
            o.append(f'<rect x="{X0}" y="{by}" width="{bw:.1f}" height="{BH}" rx="4" fill="{col}">'
                     f'<title>{name}, {"forward" if j == 0 else "forward + backward"}: {v:.3f} M steps/s</title></rect>')
            o.append(f'<text x="{X0 + bw + 8:.1f}" y="{by + 12.5}" font-size="12.5" font-weight="600" '
                     f'fill="#e6edf3">{fmt(v)}'
                     + (f'<tspan dx="5" font-weight="400" fill="#8b949e">{SUFFIX[name, j]}</tspan>' if (name, j) in SUFFIX
                        else "") + '</text>')
        else:
            o.append(f'<text x="{X0 + 2}" y="{by + 12.5}" font-size="12" fill="#6e7681">{r}</text>')
y = t0 + len(ROWS) * RH + 26
for j, (c, n) in enumerate(zip(COLS, ("forward: a 16-step rollout",
                                      "forward + backward: the gradient of a loss through all 16 steps"))):
    lx = PAD + j * 250
    o.append(f'<rect x="{lx}" y="{y}" width="11" height="11" rx="2.5" fill="{c}"/>')
    o.append(f'<text x="{lx + 17}" y="{y + 10}" font-size="12" fill="#c9d1d9">{n}</text>')
H = y + 32
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {F}>'
       f'<rect width="{W}" height="{H}" rx="12" fill="#0d1117"/>' + "".join(o) + '</svg>\n')
open(sys.argv[2], "w").write(svg)
print(W, H)
