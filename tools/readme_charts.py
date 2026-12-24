"""The README speed chart, as speed-light.svg and speed-dark.svg in docs/assets/readme (the README picks one with
<picture>): gradient speed against other simulators. No card: it sits on the page's own background. Green is our
engine, clay is what it is compared with; the stronger shade is more worlds.

  python tools/readme_charts.py

Data: parity/bench_diffsim/results/clariden_gh200.json. The font, Hanken Grotesk (SIL Open Font License), is fetched
once from Google Fonts and a subset of it goes into each SVG. Needs fonttools.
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
    speed(th)
