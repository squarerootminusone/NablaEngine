"""The README chart (docs/assets/readme/speed_vs_diffsim.svg) from results/clariden_gh200.json: differentiable
simulation speed (forward + backward, million steps/s) at 1,024 vs 4,096 worlds in two side-by-side columns on a
shared axis, plus a compact bottom section comparing 4x1,024 (4 GPUs) vs 1x1,024 (1 GPU) full Play2Perfect training
throughput (env-steps/s, jax.pmap over GH200 NVLink). NablaEngine's bars are its exact servo adjoint (clamp_kv=1).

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

# (name, detail, 1024-world grad run or note, 4096-world grad run or note)
ROWS = [
    ("NablaEngine m30", "exact mode (clamp_kv=1)",
     get_last("NablaEngine", "grad", 1024, clamp_kv=1),
     get_last("NablaEngine", "grad", 4096, clamp_kv=1)),
    ("NablaEngine 1.0.5", "upstream (sailab-ai)",
     get("NablaEngine 1.0.5 (upstream)", "grad", 1024, clamp_kv=1),
     "—"),
    ("MuJoCo Warp #1535", "open PR · analytic backward",
     get("MuJoCo Warp #1535", "grad", 1024, cone="pyramidal", scene=None),
     get("MuJoCo Warp #1535", "grad", 4096, cone="pyramidal", scene=None)),
    ("MuJoCo C", "4.2 · 288 Grace cores · FD",
     get("MuJoCo C (CPU, FD)", "grad", 1024),
     get("MuJoCo C (CPU, FD)", "grad", 4096)),
    ("Genesis", "1.7 · rigid solver",
     get("Genesis", "grad", 1024),
     get("Genesis", "grad", 4096)),
    ("MJX", "MuJoCo 4.2 · JAX",
     get("MJX", "grad", 1024, matmul_precision="highest"),
     get("MJX", "grad", 4096, matmul_precision="highest")),
    ("DiffMJX", "MJX fork · contacts from dist.",
     get("DiffMJX", "grad", 1024, variant="cfd"),
     "over 7 min"),
]
assert all(isinstance(r1, dict) for _, _, r1, _ in ROWS), [r[0] for r in ROWS if not isinstance(r[2], dict)]

# Multi-GPU Play2Perfect training throughput (dpbench 4258641 / 4258766 on Clariden GH200, NablaEngine m30):
# 32-step horizon full training update (rollout + adjoint + critic + target regression).
MGPU_ROWS = [
    ("4×1,024 (4 GPUs)", "0.151 s / update · NVLink", 868.6e3, "869k", "3.33× · 83% scaling efficiency", "#52b596"),
    ("1×1,024 (1 GPU)", "0.126 s / update", 260.9e3, "261k", "1.00× baseline", "#407bd9"),
]

COLS = ("#407bd9", "#52b596")
W, PAD = 880, 28
X1, X2, BW = 232, 558, 224
BH, RH = 18, 46
top = max(max(M(r) for _, _, r, _ in ROWS if isinstance(r, dict)),
          max(M(r) for _, _, _, r in ROWS if isinstance(r, dict)))
ax = 0.5 * int(top / 0.5 + 1)  # 3.0 M shared across both columns
scale = BW / ax
F = 'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif"'
o = []

# ---- Main section: 1,024 vs 4,096 worlds (forward + backward, 1 GH200) ----
y = 28
o.append(f'<text x="{PAD}" y="{y + 12}" font-size="15" font-weight="600" fill="#e6edf3">'
         f'Differentiable simulation speed (steps/s with gradients)</text>')
o.append(f'<text x="{W - PAD}" y="{y + 12}" font-size="11.5" fill="#8b949e" text-anchor="end">'
         f'longer is faster · 16-step rollout + backward · float32 on one GH200</text>')

y += 38
for cx, title, col in ((X1, "1,024 worlds", COLS[0]), (X2, "4,096 worlds", COLS[1])):
    o.append(f'<rect x="{cx}" y="{y - 10}" width="10" height="10" rx="2.5" fill="{col}"/>')
    o.append(f'<text x="{cx + 15}" y="{y - 1}" font-size="13" font-weight="600" fill="#e6edf3">{title}</text>')

y += 14
t0 = y
nt = int(round(ax / 0.5))
grid_bot = t0 + len(ROWS) * RH - 12
for cx in (X1, X2):
    for s in range(nt + 1):
        gx = cx + s * 0.5 * scale
        o.append(f'<line x1="{gx:.1f}" y1="{t0 - 4}" x2="{gx:.1f}" y2="{grid_bot}" stroke="#30363d" '
                 f'stroke-width="1"{" stroke-dasharray=\"2 3\"" if s else ""}/>')
        if s % 2 == 0:
            lbl = "0" if s == 0 else f"{s * 0.5:g} M"
            o.append(f'<text x="{gx:.1f}" y="{grid_bot + 16}" font-size="11" fill="#6e7681" '
                     f'text-anchor="middle">{lbl}</text>')

for i, (name, detail, r1, r4) in enumerate(ROWS):
    cy = t0 + i * RH
    o.append(f'<text x="{PAD}" y="{cy + 15}" font-size="13.5" font-weight="600" fill="#e6edf3">{name}</text>')
    if detail:
        o.append(f'<text x="{PAD}" y="{cy + 31}" font-size="11.5" fill="#8b949e">{detail}</text>')
    by = cy + 9
    for cx, r, col, wlbl in ((X1, r1, COLS[0], "1,024"), (X2, r4, COLS[1], "4,096")):
        if isinstance(r, dict):
            v = M(r)
            bw = max(v * scale, 2.5)
            o.append(f'<rect x="{cx}" y="{by}" width="{bw:.1f}" height="{BH}" rx="4" fill="{col}">'
                     f'<title>{name}, {wlbl} worlds (forward + backward): {v:.3f} M steps/s</title></rect>')
            o.append(f'<text x="{cx + bw + 7:.1f}" y="{by + 13.5}" font-size="12.5" font-weight="600" '
                     f'fill="#e6edf3">{fmt(v)}</text>')
        else:
            o.append(f'<text x="{cx + 4}" y="{by + 13.5}" font-size="12" fill="#6e7681">{r}</text>')

# ---- Bottom compact section: 4x1,024 (4 GPUs) vs 1x1,024 (1 GPU) Play2Perfect training ----
y = grid_bot + 34
o.append(f'<line x1="{PAD}" y1="{y}" x2="{W - PAD}" y2="{y}" stroke="#30363d" stroke-width="1"/>')
y += 24
o.append(f'<text x="{PAD}" y="{y}" font-size="14" font-weight="600" fill="#e6edf3">'
         f'Multi-GPU Play2Perfect training (env-steps/s)</text>')
o.append(f'<text x="{W - PAD}" y="{y}" font-size="11.5" fill="#8b949e" text-anchor="end">'
         f'NablaEngine m30 · jax.pmap over GH200 NVLink · full 32-step update</text>')

y += 18
mt0 = y
mbw = 370
max_m = 1.0e6
mscale = mbw / max_m
m_rh = 44
m_bot = mt0 + len(MGPU_ROWS) * m_rh - 10
for s in range(5):
    gx = X1 + s * 0.25e6 * mscale
    o.append(f'<line x1="{gx:.1f}" y1="{mt0 - 4}" x2="{gx:.1f}" y2="{m_bot}" stroke="#30363d" '
             f'stroke-width="1"{" stroke-dasharray=\"2 3\"" if s else ""}/>')
    lbl = ("0", "250k", "500k", "750k", "1 M")[s]
    o.append(f'<text x="{gx:.1f}" y="{m_bot + 16}" font-size="11" fill="#6e7681" text-anchor="middle">{lbl}</text>')

for i, (name, detail, val, vtxt, note, col) in enumerate(MGPU_ROWS):
    cy = mt0 + i * m_rh
    o.append(f'<text x="{PAD}" y="{cy + 14}" font-size="13.5" font-weight="600" fill="#e6edf3">{name}</text>')
    o.append(f'<text x="{PAD}" y="{cy + 30}" font-size="11.5" fill="#8b949e">{detail}</text>')
    by = cy + 8
    bw = max(val * mscale, 2.5)
    o.append(f'<rect x="{X1}" y="{by}" width="{bw:.1f}" height="{BH}" rx="4" fill="{col}">'
             f'<title>{name}: {vtxt} env-steps/s ({note})</title></rect>')
    o.append(f'<text x="{X1 + bw + 8:.1f}" y="{by + 13.5}" font-size="12.5" font-weight="600" fill="#e6edf3">'
             f'{vtxt}<tspan dx="6" font-weight="400" fill="#8b949e">· {note}</tspan></text>')

H = m_bot + 34
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" {F}>'
       f'<rect width="{W}" height="{H}" rx="12" fill="#0d1117"/>' + "".join(o) + '</svg>\n')
open(sys.argv[2], "w").write(svg)
print(W, H)
