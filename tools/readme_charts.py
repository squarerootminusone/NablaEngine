"""The README's two charts, each as NAME-light.svg and NAME-dark.svg in docs/assets/readme (the README picks one with
<picture>): play2perfect (training curves, and under them the training throughput) and speed (gradient speed against
other simulators). No card: they sit on the page's own background. Green is our engine, clay is what it is compared with;
the stronger shade is more GPUs or more worlds.

  python tools/readme_charts.py

Data: docs/assets/readme/training_curves.json, parity/bench_diffsim/results/clariden_gh200.json. The font, Hanken Grotesk
(SIL Open Font License), is fetched once from Google Fonts and a subset of it goes into each SVG. Needs fonttools.
"""
import base64
import io
import json
import re
import urllib.request
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs/assets/readme"
CURVES = json.load(open(OUT / "training_curves.json"))
BENCH = json.load(open(ROOT / "parity/bench_diffsim/results/clariden_gh200.json"))["runs"]
W = 880
FONT_URL = ("https://raw.githubusercontent.com/google/fonts/f7994199ffbeca6b96a96d252c381ff08938dc1b/ofl/hankengrotesk/"
            "HankenGrotesk%5Bwght%5D.ttf")
FONT_FILE = Path.home() / ".cache/nablaengine/HankenGrotesk.ttf"
THEMES = {
    "light": dict(ink="#2b2a26", soft="#6b675f", grid="#e6e2d9", bg="#ffffff",
                  green="#00825c", green2="#6fb89e", clay="#cf6a1f", clay2="#e6ab7d"),
    "dark": dict(ink="#e9e6df", soft="#a19c92", grid="#2a2d31", bg="#0d1117",
                 green="#45c49b", green2="#2b7f66", clay="#d9743a", clay2="#8f5230"),
}


def font_css(chars):
    """An @font-face with only the characters a chart uses, as a data URI (an SVG in <img> cannot load files)."""
    if not FONT_FILE.exists():
        FONT_FILE.parent.mkdir(parents=True, exist_ok=True)
        FONT_FILE.write_bytes(urllib.request.urlopen(FONT_URL, timeout=30).read())
    f, buf = TTFont(FONT_FILE), io.BytesIO()
    f["head"].modified = f["head"].created             # the same bytes on every run
    f.recalcTimestamp = False
    opt = subset.Options(layout_features=["kern", "mark", "ccmp"], name_IDs=[], hinting=False)
    sub = subset.Subsetter(opt)
    sub.populate(text="".join(sorted(chars)))
    sub.subset(f)
    f.flavor = "woff"
    f.save(buf)
    return ("<style>@font-face{font-family:H;font-weight:100 900;src:url(data:font/woff;base64,"
            + base64.b64encode(buf.getvalue()).decode() + ")}</style>")


class Svg:
    def __init__(self, theme):
        self.c, self.o = THEMES[theme], []

    def text(self, x, y, s, size=13, col="ink", anchor="start", weight=400, style=""):
        self.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.c[col]}" text-anchor="{anchor}"'
                      f'{f" font-weight=\"{weight}\"" if weight != 400 else ""}{style}>{s}</text>')

    def line(self, x1, y1, x2, y2, col="grid", w=1.0, dash=""):
        self.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.c[col]}" '
                      f'stroke-width="{w}"{f" stroke-dasharray=\"{dash}\"" if dash else ""}/>')

    def curve(self, pts, col, w=2.2):
        self.o.append(f'<polyline fill="none" stroke="{self.c[col]}" stroke-width="{w}" stroke-linejoin="round" '
                      f'stroke-linecap="round" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')

    def dot(self, x, y, col, r=4.5):
        self.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.c[col]}" stroke="{self.c["bg"]}" '
                      f'stroke-width="2"/>')

    def bar(self, x, y, w, h, col, title):
        w = max(w, 2.0)
        r = min(4.0, w / 2)                            # rounded at the data end, square on the baseline
        self.o.append(f'<path d="M{x:.1f} {y:.1f}h{w - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}v{h - 2 * r:.1f}'
                      f'a{r:.1f} {r:.1f} 0 0 1 {-r:.1f} {r:.1f}h{r - w:.1f}z" fill="{self.c[col]}">'
                      f'<title>{title}</title></path>')

    def head(self, title, sub, y=24):
        self.text(0, y, title, 20, weight=700)
        self.text(0, y + 22, sub, 13.5, "soft")

    def save(self, name, theme, h):
        body = "\n".join(self.o)
        chars = set("".join(re.findall(r">([^<]+)<", body)))
        (OUT / f"{name}-{theme}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" '
            f'font-family="H,-apple-system,Segoe UI,Helvetica,Arial,sans-serif">{font_css(chars)}{body}</svg>\n')


def crossing(pts, level):
    """The first time a curve reaches a level, linear between evaluations."""
    x0, y0 = 0.0, 0.0
    for x1, y1 in pts:
        if y1 >= level:
            return x0 + (level - y0) / (y1 - y0) * (x1 - x0)
        x0, y0 = x1, y1
    return None


def time_axis(s, sx, ticks, y0, y1):
    for t in ticks:
        s.line(sx(t), y1, sx(t), y1 + 5, "soft")
        s.text(sx(t), y1 + 20, f"{t} min" if t == ticks[-1] else str(t), 12.5, "soft", "middle")


def play2perfect(theme):
    s, d = Svg(theme), CURVES
    ref = d["play2perfect_7_days"]["goals_per_episode"]
    s.head("Learning Play2Perfect's tool play",
           "Goals reached per episode (up to 50, each within 2 cm) against training time. One seed, GH200 GPUs.")
    x0, x1, y0, y1 = 30, 640, 72, 322
    sx, sy = lambda t: x0 + t / 120 * (x1 - x0), lambda g: y1 - g / 33 * (y1 - y0)
    for g in (0, 10, 20, 30):
        s.line(x0, sy(g), x1, sy(g), "soft" if g == 0 else "grid")
        s.text(x0 - 8, sy(g) + 4, str(g), 12.5, "soft", "end")
    time_axis(s, sx, (0, 20, 40, 60, 80, 100, 120), y0, y1)
    s.line(x0, sy(ref), x1, sy(ref), "clay", 1.6, "7 5")
    for key, col, gpus in (("m30_1gpu", "green2", "1 GPU"), ("m30_4gpu", "green", "4 GPUs")):
        pts = [[0, 0]] + d[key]
        s.curve([(sx(t), sy(g)) for t, g in pts], col, 2.6 if gpus == "4 GPUs" else 2.2)
    for key, col in (("m30_1gpu", "green2"), ("m30_4gpu", "green")):
        t = crossing(d[key], ref)
        if t:
            s.dot(sx(t), sy(ref), col)
            s.text(sx(t) + 6, sy(ref) + (19 if key == "m30_4gpu" else 32), f"{t:.0f} min", 13.5, weight=700)
    lx = x1 + 14
    (t4, g4), (t1, g1) = d["m30_4gpu"][-1], d["m30_1gpu"][-1]
    s.text(lx, sy(g4) - 4, "Our NablaEngine, 4 GPUs", 14, weight=700)
    s.text(lx, sy(g4) + 13, f"{g4:.1f} goals after {t4 / 60:.1f} h", 13, "soft")
    s.dot(sx(t4), sy(g4), "green")
    s.dot(sx(t1), sy(g1), "green2")
    s.text(sx(t1) + 10, sy(g1) - 25, "Our NablaEngine, 1 GPU", 14, weight=700)
    s.text(sx(t1) + 10, sy(g1) - 9, f"{g1:.1f} goals after {t1 / 60:.1f} h", 13, "soft")
    s.text(lx, sy(ref) - 4, f"Play2Perfect after 7 days: {ref:.1f}", 14, weight=700)
    s.text(lx, sy(ref) + 13, "released policy, trained on one", 13, "soft")
    s.text(lx, sy(ref) + 29, "A6000 (about 4 days on a GH200)", 13, "soft")
    s.line(x0, sy(0), x1, sy(0), "clay", 2.2)
    s.text(lx, sy(0) - 14, "Play2Perfect in the same 2 h: 0", 14, weight=700)
    s.text(lx, sy(0) + 2, "PPO from scratch, 1 GPU", 13, "soft")

    y = y1 + 66
    s.text(0, y, f'Training throughput<tspan dx="10" font-size="13.5" font-weight="400" fill="{s.c["soft"]}">samples per '
                 f'second, full 32-step updates with 1,024 worlds per GPU</tspan>', 16, weight=700)
    v4, v1 = d["samples_per_s"]["4gpu"], d["samples_per_s"]["1gpu"]
    bx, k = 60, 520 / 1e6
    s.line(bx, y + 14, bx, y + 74, "soft")
    for i, (name, v, col, note) in enumerate((
            ("4 GPUs", v4, "green", f"{v4 / v1:.2f} times one GPU"), ("1 GPU", v1, "green2", ""))):
        by = y + 20 + i * 28
        s.text(bx - 10, by + 14, name, 13.5, anchor="end")
        s.bar(bx, by, v * k, 18, col, f"{name}: {v:,.0f} samples per second")
        s.text(bx + v * k + 9, by + 14, f"{v / 1e3:.0f}k" + (f'<tspan dx="8" font-weight="400" fill="{s.c["soft"]}">'
               f'{note}</tspan>' if note else ""), 14, weight=700)
    s.save("play2perfect", theme, int(y + 86))


def speed(theme):
    def run(sim, n, **kw):
        hit = [r["steps_per_s"] for r in BENCH if r["sim"] == sim and r["mode"] == "grad" and r["worlds"] == n
               and "steps_per_s" in r and all(r.get(k) == v for k, v in kw.items())]
        return hit[-1 if sim == "NablaEngine" else 0] if hit else None     # NablaEngine: the newest run, m30
    mjw = dict(cone="pyramidal", scene=None)
    rows = [("Our NablaEngine", "m30, exact gradients", "NablaEngine", dict(clamp_kv=1), None),
            ("NablaEngine 1.0.5", "the original", "NablaEngine 1.0.5 (upstream)", dict(clamp_kv=1), "not measured"),
            ("MuJoCo Warp", "pull request 1535", "MuJoCo Warp #1535", mjw, None),
            ("MuJoCo C", "finite differences, 288 CPU cores", "MuJoCo C (CPU, FD)", {}, None),
            ("Genesis", "1.7", "Genesis", {}, None),
            ("MJX", "MuJoCo 4.2", "MJX", dict(matmul_precision="highest"), None),
            ("DiffMJX", "fork of MJX", "DiffMJX", dict(variant="cfd"), "over 7 minutes per call")]
    s = Svg(theme)
    s.head("Simulation with gradients",
           "Physics steps per second, forward and backward through 16 steps of a hand holding a tool, on one GH200.")
    x0, k, y, rh = 196, 540 / 3e6, 70, 46
    s.line(x0, y, x0, y + rh * len(rows) - 8, "soft")
    fmt = lambda v: f"{v / 1e6:.2f} M" if v >= 1e5 * 9.5 else f"{v / 1e3:.0f}k"
    for i, (name, detail, sim, kw, note) in enumerate(rows):
        t, ours = y + 4 + i * rh, i == 0
        s.text(x0 - 14, t + 13, name, 14.5, anchor="end", weight=700)
        s.text(x0 - 14, t + 29, detail, 12.5, "soft", "end")
        for j, (n, col) in enumerate(((1024, "green2" if ours else "clay2"), (4096, "green" if ours else "clay"))):
            v, by = run(sim, n, **kw), t + j * 17
            if v is None:
                s.text(x0 + 8, by + 12, f"{note} at 4,096 worlds", 12.5, "soft")
                continue
            s.bar(x0, by, v * k, 15, col, f"{name}, {n:,} worlds: {v:,.0f} steps per second")
            s.text(x0 + max(v * k, 2) + 8, by + 12, fmt(v) + (
                f'<tspan dx="7" font-weight="400" fill="{s.c["soft"]}">{n:,} worlds</tspan>' if ours else ""),
                13, weight=700)
    s.save("speed", theme, y + rh * len(rows) + 2)


for th in THEMES:
    play2perfect(th)
    speed(th)
d = CURVES
for lv in (d["play2perfect_7_days"]["goals_per_episode"], 20.0):
    print(f"{lv} goals reached at", {k: round(crossing(d[k], lv) or -1, 1) for k in ("m30_1gpu", "m30_4gpu")})
