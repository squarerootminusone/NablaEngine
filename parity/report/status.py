"""Build the NablaEngine status page (site/index.html): MuJoCo C parity per step and scene, speed, engine changes.

  python3 parity/report/status.py        # from the repo root; then publish parity/report/site

Inputs: parity/results/<sha12>-fp<0|1>-w<worlds>[-q<k>]-<mode>.json (summarize.py output), parity/results/bench-<sha12>.json,
parity/report/steps.json (step titles), and git (the src/ tree each commit builds). Results attach to commits by the
tree of src/, so a commit that only changes tools or parity/ still shows its engine's results. For each step the page
takes the newest run on main's first-parent history and says which merge tag that engine is.
"""
import html
import json
import re
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
RES = ROOT / "parity" / "results"
esc = html.escape
STEPS = json.loads((HERE / "steps.json").read_text())

# What main adds to sailab-ai's NablaEngine, in merge order: (name, what it changes, when it applies, merge tag, upstream)
CHANGES = [
    ("Primitive pairs follow MuJoCo C", "Plane against cylinder (lowest rim point and tilt), capsule against box (the "
     "edge tie), sphere against capsule (exact projection), plane against capsule (MuJoCo C's friction frame).",
     "always", "m0", "PR #7"),
    ("Convex pairs follow MuJoCo C", "MuJoCo C's face and edge alignment tolerances, a single clipped point keeps the "
     "clip's depth, the mesh hill climb starts where MuJoCo C's does, MuJoCo C's gjkIntersect and EPA.",
     "meshes, cylinders, ellipsoids", "m0", "PR #8"),
    ("Double precision", "DK_FP64=1: the whole engine in double. DK_CCD_DOUBLE=1: only the convex routine, with MuJoCo "
     "C's thresholds. Every result on this page is DK_FP64=1.", "off unless set", "m0", "PR #9 (draft)"),
    ("Per-world step length", "A step size per world (DK_HSCALE).", "off unless set", "m1", ""),
    ("Friction anchor", "Anchored tangential contact (DK_ANCHOR).", "off unless set", "m1", ""),
    ("Plane against box as MuJoCo C", "mjc_PlaneBox: corners past the box's centre skipped, at most 4.",
     "plane-box pairs", "m2", ""),
    ("Objects per world", "Object geoms, inertias and inverse weights per world, so one batch holds different objects.",
     "per model", "m3", ""),
    ("Heightfields as MuJoCo C", "Terrain uploaded in double; MuJoCo's cell diagonal; one contact per penetrating "
     "prism; deep contacts, boxes, meshes, cylinders and ellipsoids by MuJoCo C's GJK and EPA; their gradients "
     "(sliding edge and axis points, the EPA face, replays with a one-sided guard). Patches 0005-0019.",
     "heightfields", "m4-m6", ""),
    ("Smooth pairs by the implicit function theorem", "An ellipsoid against a sphere, capsule or ellipsoid "
     "differentiated from the support condition (0022); shared memory for 55-64 dofs in double (0023).",
     "ellipsoid pairs (gradient)", "m7", ""),
    ("Lanes reconverge before a contact replay", "One warp sync in the contact gradient kernel; removes the crash "
     "with converged collision (0024).", "every build (gradient)", "m8", ""),
    ("Heightfields with many pairs", "Terrain on models with more than 2,048 contact pairs (0025); step 35 needs it.",
     "heightfield scenes over 2,048 pairs", "m9", ""),
]

GAPS = [
    "<code>s3_inspire_wrap_prism</code> differs from MuJoCo C in float64 (one-step p99 6.1e-2 against MuJoCo's own "
    "floor 4.7e-3).",
    "Steps 32 to 34 fail the standard gradient check in most scenes, as in the nabla session's own runs. MuJoCo C at "
    "its default collision tolerance stops EPA at a polytope around cylinders and ellipsoids, so its finite "
    "differences follow the polytope; with both simulators converged they pass, except where a cylinder rests exactly "
    "flat (MuJoCo's own kink). Step 34: every usable direction is right, but boxes on bumps change their contacts "
    "within the finite-difference step, so too few directions are usable.",
    "<code>s36_twohands_binoculars_bowl_clutter2_hf</code> runs out of GPU memory in the gradient kernel with "
    "converged collision: its per-thread stack is 442 KB (369 KB at the default 35 iterations). A fix is engine work: "
    "one shared polytope buffer, or per-world scratch in global memory.",
    "Gradient fractions depend on how many worlds are sampled: this chain uses 16 per scene from step 3 on, the nabla "
    "session's tracker 64. The step-3 can scenes score 0.01-0.14 lower at 16. Compare runs at the same world count.",
    "Gradients through hand contact are right but grow without bound past about 10 control steps (two-hand teapot: "
    "median 0.1 at 10 steps, 4e8 at 150).",
    "A scene holds at most 256 geoms (8-bit geom index in a contact pair), a world at most 255 contacts.",
]


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def tree(ref):
    try:
        return git("rev-parse", f"{ref}:src")
    except subprocess.CalledProcessError:
        return None


def load():
    """{src tree: {(fp64, worlds, subset, mode): summary}}; runs of one source join step by step, newer parity wins."""
    runs, bench, chain = defaultdict(dict), {}, []
    for f in sorted(RES.glob("*.json")):
        j = json.loads(f.read_text())
        if f.name.startswith("bench-"):
            bench[tree(f.stem.split("-", 1)[1]) or f.stem] = j
        elif re.fullmatch(r"[0-9a-f]{12}-fp\d-w\d+(-q\d+)?-(validate|gradcheck)\.json", f.name):
            chain.append(j)

    def when(j):
        try:
            return int(git("log", "-1", "--format=%ct", j.get("parity") or j["engine"]))
        except subprocess.CalledProcessError:
            return 0
    for j in sorted(chain, key=when):
        t = tree(j["engine"]) or j["engine"]
        k = (j["fp64"], j["worlds"], j.get("subset", 1), j["mode"])
        if k in runs[t]:
            j = dict(j, steps={**runs[t][k]["steps"], **j["steps"]})
        runs[t][k] = j
    return runs, bench


def kind(v):
    v = (v or "").lower()
    return "ok" if v in ("matches", "pass") else "tol" if "toler" in v else "bad" if v in ("differs", "fail") else "na"


def bar(counts, total):
    """Stacked bar (match, within tolerance, differ, no result) and its counts."""
    parts = [("ok", "var(--ok)"), ("tol", "var(--tol)"), ("bad", "var(--bad)"), ("na", "#cfd4da")]
    t = max(total, 1)
    lab = ", ".join(f"{counts.get(k, 0)} {n}" for k, n in
                    (("ok", "pass"), ("tol", "within tolerance"), ("bad", "fail"), ("na", "no result")))
    b = "".join(f'<i style="width:{100 * counts.get(k, 0) / t:.2f}%;background:{c}"></i>' for k, c in parts)
    ks = "".join(f'<span class="k {k}">{counts[k]}</span>' for k, _ in parts if counts.get(k))
    return f'<span class="bar" role="img" aria-label="{lab}">{b}</span><span class="ks">{ks}</span>'


def main():
    runs, bench = load()
    key = {"validate": (True, 16, 1, "validate"), "gradcheck": (True, 16, 1, "gradcheck")}
    labels = {}
    for tg in git("tag", "--list", "m[0-9]*").split():
        labels.setdefault(tree(tg), tg)
    hist = git("rev-list", "--first-parent", "-n", "200", "main").split()
    msha = git("rev-parse", "--short", "main")

    def label(t):
        return labels.get(t) or "main"

    # per step: the newest run on main's history, per mode
    per = {}   # step -> mode -> (step summary, engine label)
    for c in hist:
        t = tree(c)
        for mode, k in key.items():
            r = runs.get(t, {}).get(k)
            if not r:
                continue
            for s, v in r["steps"].items():
                per.setdefault(int(s), {}).setdefault(mode, (v, label(t)))
    steps = sorted(per)
    tot = defaultdict(int)
    srows = []
    for s in steps:
        v, vt = per[s].get("validate", (None, ""))
        g, gt = per[s].get("gradcheck", (None, ""))
        vc = defaultdict(int)
        if v:
            for r in v["rows"]:
                vc[kind(r.get("verdict")) if r["done"] else "na"] += 1
        gc = defaultdict(int)
        if g:
            for r in g["rows"]:
                gc[("ok" if r["passed"] else "bad") if r["done"] and not r.get("error") else "na"] += 1
        n = max(v["scenes"] if v else 0, g["scenes"] if g else 0)
        for k2 in ("ok", "tol", "bad", "na"):
            tot["v" + k2] += vc[k2]
            tot["g" + k2] += gc[k2]
        tot["n"] += n
        srows.append((s, n, vc, gc, v, g, vt, gt))
    gn = tot["gok"] + tot["gbad"] + tot["gna"]

    # speed
    sp = []
    for t, j in bench.items():
        for r in j["scenes"]:
            w4, mj = r.get("worlds", {}).get("4096"), r.get("mujoco_c_ms_per_step")
            if w4 and mj:
                sp.append(dict(r, x=4096 * mj / w4["ms_per_step"], gpu=j.get("gpu", ""), eng=label(t)))
    x64 = [r["x"] for r in sp if r.get("fp64")]

    # changed verdicts since m0 (25% runs, the only ones that cover every merge)
    q = {m: (True, 16, 4, m) for m in ("validate", "gradcheck")}
    m0, last = runs.get(tree("m0"), {}), None
    for tg in sorted(set(labels.values()), key=lambda x: int(x[1:])):
        if runs.get(tree(tg), {}).get(q["gradcheck"]):
            last = tg
    better, worse = set(), set()
    if last:
        for m, k in q.items():
            a, b = m0.get(k), runs.get(tree(last), {}).get(k)
            if a and b:
                pa = {x["scene"]: x["passed"] for st in a["steps"].values() for x in st["rows"] if x["done"]}
                for st in b["steps"].values():
                    for x in st["rows"]:
                        if x["done"] and x["scene"] in pa and pa[x["scene"]] != x["passed"]:
                            (better if x["passed"] else worse).add(x["scene"])

    out = []
    w = out.append
    now = datetime.now(timezone.utc).strftime("%-d %b %Y, %H:%M UTC")
    T = json.loads((HERE / "tracker.json").read_text())
    R = T["rows"]
    f64 = defaultdict(int)
    for r in R:
        f64[kind(r.get("dverdict"))] += 1
    f32rows = [r for r in R if not r.get("f64only") and r.get("verdict") != "not run"]
    f32 = defaultdict(int)
    for r in f32rows:
        f32[kind(r.get("verdict"))] += 1
    dg = [r for r in R if r.get("dgrad") is not None]
    nst = len(T["steps"])
    newest = max(int(s) for s in T["steps"])
    nr = [r for r in R if r["step"] == newest]
    w('<header class="stack"><h1>NablaEngine, checked against MuJoCo C</h1>')
    w('<p class="lede">The <a href="https://github.com/squarerootminusone/NablaEngine">squarerootminusone/NablaEngine</a> '
      "fork of sailab-ai's differentiable simulator, scene by scene against MuJoCo 3.17 in double precision on the CPU, "
      "from the same states with the same controls. A scene matches when one control step, the contact counts and a "
      "free 3 s rollout agree with MuJoCo C as closely as MuJoCo C agrees with itself; its gradient check passes when "
      "the engine's gradients agree with MuJoCo C's finite differences.</p>")
    w('<ul class="pbox" style="list-style:disc;padding-left:34px">')
    w(f"<li>Engine in float64, both simulators converged: <b>{f64['ok']} of {len(R)}</b> scenes match MuJoCo C, "
      f"{f64['tol']} more are within its own tolerances, {f64['bad']} differ. Gradient check: "
      f"<b>{sum(1 for r in dg if r['dgrad'])} of {len(dg)}</b> pass.</li>")
    w(f"<li>Same engine in float32, as used for training: {f32['ok']} of {len(f32rows)} match, {f32['tol']} within "
      f"tolerance; most of the rest differ only where finger links press on each other through stiff contacts.</li>")
    w(f"<li>This repo's own check of <code>main</code> ({esc(msha)}, MuJoCo C at its default settings, 16 worlds per "
      f"scene): {tot['vok']} of {tot['n']} match, {tot['vtol']} within tolerance; gradient check {tot['gok']} of {gn}.</li>")
    if last:
        w(f"<li>{int(last[1:])} merges of engine changes, one at a time (m1 to {esc(last)}), each checked against main before "
          f"them: {'no scene got worse' if not worse else f'{len(worse)} scenes worse'}"
          + (f", {len(better)} better ({esc(', '.join(sorted(better)))})" if better else "") + ".</li>")
    if nr:
        st = T["steps"][str(newest)]
        w(f"<li>Newest, step {newest}: {esc(st['title'])}: {sum(kind(r.get('dverdict')) == 'ok' for r in nr)} of {len(nr)} "
          f"match in float64, {sum(1 for r in nr if r.get('dgrad'))} pass the gradient check.</li>")
    if x64:
        w(f"<li>Speed, float64, 4,096 worlds on one GH200: {min(x64):.0f} to {max(x64):.0f} times one MuJoCo C core "
          f"(median {statistics.median(x64):.0f}x).</li>")
    w('<li>Upstream: the MuJoCo C contact fixes and the float64 option are open at sailab-ai/NablaEngine as '
      '<a href="https://github.com/sailab-ai/NablaEngine/pull/7">#7</a>, '
      '<a href="https://github.com/sailab-ai/NablaEngine/pull/8">#8</a> and '
      '<a href="https://github.com/sailab-ai/NablaEngine/pull/9">#9</a>.</li></ul>')
    w(f'<p class="meta">Updated {esc(now)}; validation data {esc(T.get("updated", ""))}.</p></header>')
    tiles = [(f"{f64['ok'] + f64['tol']}/{len(R)}", "scenes match MuJoCo C in float64 (or within its tolerance)"),
             (f"{sum(1 for r in dg if r['dgrad'])}/{len(dg)}", "pass the gradient check, float64"),
             (str(nst), "steps of scenes"),
             (str(len(CHANGES)), "engine changes on top of upstream"),
             (f"{statistics.median(x64):.0f}x" if x64 else "–", "median speed vs one MuJoCo C core, 4,096 worlds"),
             ("0" if not worse else str(len(worse)), "scenes made worse by a merge")]
    w('<div class="tiles">' + "".join(f'<div class="tile"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in tiles) + "</div>")

    tracker_section(w, T, per)
    progress(w, runs, bench, labels)

    # speed
    if sp:
        mx = max(r["x"] for r in sp)
        w('<section class="stack" aria-labelledby="h-speed"><h2 id="h-speed">Speed</h2>')
        w('<p class="meta" style="max-width:80ch">Worlds stepped per second at 4,096 worlds on one GPU, against MuJoCo C '
          "stepping one world on one CPU core (both a full control step with its substeps). Kernels compiled beforehand.</p>")
        w('<div class="tkey"><span><i style="background:var(--accent)"></i>float64</span>'
          '<span><i style="background:var(--eng)"></i>float32</span></div><div class="tchart">')
        by = defaultdict(dict)
        for r in sp:
            by[r["scene"]][bool(r.get("fp64"))] = r
        for sc, d in sorted(by.items(), key=lambda kv: -max(r["x"] for r in kv[1].values())):
            any_r = next(iter(d.values()))
            w(f'<div class="tr"><div class="tl"><code>{esc(sc)}</code><span>{any_r.get("nv", "")} dofs, '
              f'{any_r.get("pairs", "")} pairs, MuJoCo C {any_r.get("mujoco_c_ms_per_step", "")} ms per step</span></div><div>')
            for fp, col in ((True, "var(--accent)"), (False, "var(--eng)")):
                if fp in d:
                    r = d[fp]
                    w(f'<div class="tb" title="{"float64" if fp else "float32"}: {r["x"]:.0f}x, '
                      f'{r["worlds"]["4096"]["ms_per_step"]:.1f} ms per step for 4,096 worlds">'
                      f'<i style="width:{100 * r["x"] / mx:.1f}%;background:{col}"><b>{r["x"]:.0f}x</b></i></div>')
            w("</div></div>")
        w("</div>")
        w('<details class="older"><summary>Milliseconds per control step, every world count</summary><div class="scroll">'
          "<table><thead><tr><th>Scene</th><th>Precision</th><th>256 worlds</th><th>1,024</th><th>4,096</th>"
          "<th>MuJoCo C, 1 world</th><th>Engine</th></tr></thead><tbody>")
        for r in sorted(sp, key=lambda r: (r["scene"], not r.get("fp64"))):
            wv = r["worlds"]
            ms = lambda n: f'{wv[n]["ms_per_step"]:.2f}' if n in wv else "–"
            w(f"<tr><td><code>{esc(r['scene'])}</code></td><td>{'float64' if r.get('fp64') else 'float32'}</td>"
              f"<td>{ms('256')}</td><td>{ms('1024')}</td><td>{ms('4096')}</td><td>{r.get('mujoco_c_ms_per_step', '–')}</td>"
              f"<td>{esc(r['eng'])}, {esc(r['gpu'])}</td></tr>")
        w("</tbody></table></div></details></section>")

    # changes
    w('<section class="stack" aria-labelledby="h-chg"><h2 id="h-chg">What main changes in the engine</h2>')
    w('<p class="meta" style="max-width:80ch">On top of sailab-ai/NablaEngine. Each went in on its own and was checked '
      "against main before it (merge tags m1 to m9); m0 is the starting point, 1.0.5 with the first three.</p>")
    w('<div class="scroll"><table class="tw"><thead><tr><th>Change</th><th>When it applies</th><th>Merged</th>'
      "<th>Upstream</th></tr></thead><tbody>")
    for name, what, when, tg, up in CHANGES:
        w(f"<tr><td><b>{esc(name)}</b><br><span class=cap>{esc(what)}</span></td><td>{esc(when)}</td>"
          f"<td>{esc(tg)}</td><td>{esc(up) or '–'}</td></tr>")
    w("</tbody></table></div></section>")

    # known gaps
    w('<section class="stack" aria-labelledby="h-gaps"><h2 id="h-gaps">Known gaps</h2><ul class="pbox">'
      + "".join(f"<li>{g}</li>" for g in GAPS) + "</ul></section>")

    js = """
function openTo(id){var el=document.getElementById(id);if(!el)return;var d=el.closest('details');if(d)d.open=true;
  el.scrollIntoView({behavior:'smooth',block:'start'});}
document.querySelectorAll('tr.step').forEach(function(tr){
  function t(){var o=tr.getAttribute('aria-expanded')!=='true';tr.setAttribute('aria-expanded',o);
    document.querySelectorAll('tr.cat[data-of="'+tr.dataset.step+'"]').forEach(function(r){r.hidden=!o;});}
  tr.addEventListener('click',t);
  tr.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();t();}});
});
document.querySelectorAll('tr.cat').forEach(function(tr){
  function go(){openTo('cat-'+tr.dataset.cat);}
  tr.addEventListener('click',go);
  tr.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();go();}});
});
if(location.hash)openTo(location.hash.slice(1));
window.addEventListener('hashchange',function(){openTo(location.hash.slice(1));});
var io=new IntersectionObserver(function(es){es.forEach(function(e){if(e.isIntersecting){var v=e.target;
  if(!v.src){v.src=v.dataset.src;v.preload='metadata';}io.unobserve(v);}});},{rootMargin:'300px'});
document.querySelectorAll('video[data-src]').forEach(function(v){io.observe(v);});
document.querySelectorAll('.card .tab').forEach(function(b){b.addEventListener('click',function(){
  var c=b.closest('.card'),v=c.querySelector('video');v.src=b.dataset.src;v.play();
  c.querySelectorAll('.tab').forEach(function(x){x.setAttribute('aria-pressed',x===b);});});});
var mode='all',q=document.getElementById('q'),cnt=document.getElementById('count');
function filt(){var t=(q.value||'').toLowerCase(),n=0;
  document.querySelectorAll('.card').forEach(function(c){var ok=(mode==='all'||c.dataset.f.split(' ').indexOf(mode)>=0)
    &&(!t||c.dataset.name.indexOf(t)>=0);c.hidden=!ok;if(ok)n++;});
  document.querySelectorAll('.catsec').forEach(function(s){s.hidden=!s.querySelector('.card:not([hidden])');});
  document.querySelectorAll('.stepsec').forEach(function(s){s.hidden=!s.querySelector('.card:not([hidden])');});
  if(mode!=='all'||t)document.querySelectorAll('details.sgrp').forEach(function(d){d.open=!!d.querySelector('.card:not([hidden])');});
  cnt.textContent=n+' scenes';}
document.querySelectorAll('button.chip').forEach(function(b){b.addEventListener('click',function(){mode=b.dataset.f;
  document.querySelectorAll('button.chip').forEach(function(x){x.setAttribute('aria-pressed',x===b);});filt();});});
q.addEventListener('input',filt);filt();
"""
    site = HERE / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
        "initial-scale=1'><title>NablaEngine status</title><meta name='claude:search' content='NablaEngine fork "
        "checked against MuJoCo C: a summary, results per step with stacked bars that open into scenes, speed against "
        "MuJoCo C per scene, the engine changes on main and known gaps. Light dashboard with tables and bar charts.'>"
        '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">'
        f"<style>{CSS}</style></head><body><main>{''.join(out)}</main><script>{js}</script></body></html>")
    print(f"wrote {site / 'index.html'}")


# Before this repo: the nabla session's 212-scene validation set (12-13 Dec), as published in sailab-ai/NablaMimic #2, #3
EARLY = [("Engine 1.0.5 with MuJoCo Warp's contact search, float32", 145, 148),
         ("MuJoCo C's primitive and convex contacts (#7, #8), float32", 166, 156),
         ("The same in float64 (#9)", 208, 192)]
# Effects outside the quarter sample (steps 32-37, converged collision), from the runs and the nabla session's checks
NOTE = {"m4": "steps 27 to 29 (heightfields with spheres, capsules, boxes) run for the first time",
        "m5": "step 31's cylinders and ellipsoids on heightfields run",
        "m7": "with both simulators converged, step 31's ellipsoids go from 98.8% to 100% of pose directions right",
        "m8": "s31_hf_drop_all with converged collision ran into a CUDA crash; it now passes",
        "m9": "step 35 (two hands at a bumpy table, 3,900 and 4,400 pairs) builds and passes both checks"}
# What each merge was for: tag -> (change, aim)
AIM = {"m1": ("per-world step and friction anchor", "cases"), "m2": ("plane against box as MuJoCo C", "accuracy"),
       "m3": ("objects per world", "cases"), "m4": ("heightfields 0005-0015", "accuracy, cases"),
       "m5": ("heightfields 0016-0018: cylinders, ellipsoids", "cases"), "m6": ("heightfield replay guard 0019", "accuracy"),
       "m7": ("smooth-pair gradient 0022, shared memory 0023", "accuracy, speed"),
       "m8": ("warp sync 0024: converged-collision crash", "cases"), "m9": ("heightfields over 2,048 pairs 0025", "cases")}


def svg_lines(xs, series, ymin, ymax, h=210):
    """A small line chart: xs labels, series [(name, colour, values or None)]."""
    W, L, R, T, B = 760, 44, 16, 14, 40
    pw, ph = W - L - R, h - T - B
    X = lambda i: L + pw * i / max(len(xs) - 1, 1)
    Y = lambda v: T + ph * (1 - (v - ymin) / (ymax - ymin))
    o = [f'<svg viewBox="0 0 {W} {h}" role="img" style="width:100%;max-width:{W}px;height:auto">']
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e4e7eb"/>'
                 f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="11" fill="#5d6876">{v:.0f}</text>')
    for i, x in enumerate(xs):
        o.append(f'<text x="{X(i):.1f}" y="{h - B + 16}" text-anchor="middle" font-size="11" fill="#5d6876">{esc(x[0])}</text>'
                 f'<text x="{X(i):.1f}" y="{h - B + 29}" text-anchor="middle" font-size="10" fill="#8a939e">{esc(x[1])}</text>')
    for name, col, vals in series:
        pts = [(X(i), Y(v), v) for i, v in enumerate(vals) if v is not None]
        o.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="'
                 + " ".join(f"{a:.1f},{b:.1f}" for a, b, _ in pts) + '"/>')
        for a, b, v in pts:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.2" fill="{col}"><title>{esc(name)}: {v:g}</title></circle>')
        if pts:
            a, b, v = pts[-1]
            o.append(f'<text x="{a - 4:.1f}" y="{b - 8:.1f}" text-anchor="end" font-size="11.5" fill="{col}" font-weight="600">{v:g}</text>')
    o.append("</svg>")
    return "".join(o)


def num(x, mm=False):
    if x is None:
        return "–"
    if mm:
        return f"{x:.3g}"
    return "0" if x == 0 else f"{x:.1e}" if abs(x) < 1e-2 or abs(x) >= 1e4 else f"{x:.3g}"


VCLS = {"ok": "v-matches", "tol": "v-tol", "bad": "v-differs", "na": "v-na"}


def tracker_section(w, T, per):
    """The validation tracker (nabla session's runs): results by group, step and category, then a card per scene."""
    R, steps, cats = T["rows"], T["steps"], T["cats"]
    by_step, by_cat = defaultdict(list), defaultdict(list)
    for r in R:
        by_step[r["step"]].append(r)
        by_cat[r["cat"]].append(r)

    def cols(rows):
        n = len(rows)
        a, b = defaultdict(int), defaultdict(int)
        for r in rows:
            a[kind(r.get("dverdict"))] += 1
            b[kind(r.get("verdict")) if not r.get("f64only") else "na"] += 1
        g64 = [r for r in rows if r.get("dgrad") is not None]
        g32 = [r for r in rows if r.get("grad") is not None]
        gtxt = lambda g, k: f"{sum(1 for r in g if r[k])} of {len(g)}" if g else "–"
        f32 = f'<td class="mix">{bar(b, n)}</td>' if any(not r.get("f64only") for r in rows) else '<td class="mix z">float64 only</td>'
        return (f"<td>{n}</td><td class=\"mix\">{bar(a, n)}</td>{f32}<td>{gtxt(g64, 'dgrad')}</td>"
                f"<td{'' if g32 else ' class=z'}>{gtxt(g32, 'grad')}</td>")

    w('<section class="stack" aria-labelledby="h-res"><h2 id="h-res">Results</h2>')
    w('<p class="meta" style="max-width:86ch"><b style="color:var(--ok)">match</b> · <b style="color:var(--tol)">within '
      'MuJoCo C\'s own tolerances</b> · <b style="color:var(--bad)">differ</b> · grey: not run. <i>Engine in float64</i>: '
      "the engine in double, both simulators converged. <i>Float32</i>: single precision, as used for training (not run "
      "from step 17 on). <i>Check on main</i>: this repo's parity chain on the current engine, MuJoCo C at its default "
      "settings (scenes matching, then passing the gradient check). Click a step for its categories, a category for "
      "its scenes and clips.</p>")
    w('<div class="scroll"><table class="res"><thead><tr><th>Group, step, category</th><th>Scenes</th>'
      '<th class="mix">Engine in float64</th><th class="mix">Float32</th><th>Gradient, float64</th>'
      "<th>Gradient, float32</th><th>Check on main</th></tr></thead><tbody>")
    for g in T["groups"]:
        w(f'<tr class="grp"><td colspan="7">{esc(g["title"])} <span class="cap">{esc(g["span"])}</span></td></tr>')
        for s in g["steps"]:
            st = steps.get(str(s), {})
            main = per.get(s, {})
            mv = main.get("validate", (None, ""))[0]
            mg = main.get("gradcheck", (None, ""))[0]
            mtxt = " · ".join(f'{x["passed"]}/{x["scenes"]}' for x in (mv, mg) if x) or "–"
            w(f'<tr class="step" data-step="{s}" tabindex="0" role="button" aria-expanded="false"><td><span class="chev" '
              f'aria-hidden="true"></span>Step {s}: {esc(st.get("title", ""))}</td>{cols(by_step[s])}<td>{esc(mtxt)}</td></tr>')
            for c in cats:
                if c["step"] == s and by_cat[c["key"]]:
                    w(f'<tr class="cat" data-of="{s}" data-cat="{esc(c["key"])}" hidden tabindex="0" role="button">'
                      f'<td>{esc(c["title"])}</td>{cols(by_cat[c["key"]])}<td></td></tr>')
    w(f'<tr class="tot"><td><b>All {len(steps)} steps</b></td>{cols(R)}<td></td></tr></tbody></table></div></section>')

    # scene cards
    w('<section class="stack" aria-labelledby="h-scenes"><h2 id="h-scenes">Scenes and clips</h2>')
    w('<p class="meta" style="max-width:86ch">Each clip overlays both simulators: MuJoCo C and the engine (contact '
      "markers red for MuJoCo, yellow for the engine in the close-ups), first the typical world, then the worst. "
      "Numbers: one control step's velocity difference against MuJoCo C's own floor, contact-count mismatches, the "
      "object's end position after a free 3 s run, and the gradient check per block (share of directions within 10%, "
      "usable directions).</p>")
    w('<div class="controls"><div class="group"><span>Show</span>'
      '<button class="chip" data-f="all" aria-pressed="true">all</button>'
      '<button class="chip" data-f="bad" aria-pressed="false">differ in float64</button>'
      '<button class="chip" data-f="gfail" aria-pressed="false">fail the gradient check</button>'
      '<button class="chip" data-f="note" aria-pressed="false">with a note</button></div>'
      '<input type="search" id="q" placeholder="scene name" aria-label="Filter scenes by name">'
      '<span class="count" id="count"></span></div>')
    for g in T["groups"]:
        w(f'<details class="sgrp" data-steps="{" ".join(map(str, g["steps"]))}"><summary><h3>{esc(g["title"])}</h3> '
          f'<span class="cap">{esc(g["span"])}, {sum(len(by_step[s]) for s in g["steps"])} scenes</span></summary>')
        for s in g["steps"]:
            st = steps.get(str(s), {})
            w(f'<section class="stepsec" id="step-{s}"><header><span class="eyebrow">Step {s}</span>'
              f'<h3>{esc(st.get("title", ""))}</h3><p class="cap">{esc(st.get("line", ""))}</p></header>')
            for c in cats:
                rows = by_cat[c["key"]] if c["step"] == s else []
                if not rows:
                    continue
                w(f'<div class="catsec" id="cat-{esc(c["key"])}"><p><b>{esc(c["title"])}</b> '
                  f'<span class="cap">{esc(c.get("line", ""))}</span></p><div class="grid">')
                for r in rows:
                    w(card(r))
                w("</div></div>")
            w("</section>")
        w("</details>")
    w("</section>")
    notes = T.get("notes") or []
    if notes:
        w('<details class="older"><summary>About these results (the nabla session\'s notes)</summary><div class="stack">'
          + "".join(f"<p>{esc(n)}</p>" for n in notes) + "</div></details>")


def card(r):
    sc = r["scene"]
    dv, fv = r.get("dverdict") or "not run", r.get("verdict") or "not run"
    gf = r.get("dgrad")
    flags = (["bad"] if kind(dv) == "bad" else []) + (["gfail"] if gf is False else []) + (["note"] if r.get("note") else [])
    vids = []
    if r.get("clips64"):
        vids.append(("float64", f"vid/{sc}.f64.mp4", r["clips64"]))
    if r.get("clips"):
        vids.append(("float32", f"vid/{sc}.f32.mp4", r["clips"]))
    if vids:
        tabs = "".join(f'<button class="tab" data-src="{u}" aria-pressed="{str(i == 0).lower()}">{n}</button>'
                       for i, (n, u, _) in enumerate(vids)) if len(vids) > 1 else ""
        c = vids[0][2]
        cap = (f"typical world {c['typ'][0]}: {num(c['typ'][1], True)} mm apart at the end; worst world {c['worst'][0]}: "
               f"{num(c['worst'][1], True)} mm" if c.get("typ") and c.get("worst") else "")
        miss = " · float32 clip not kept" if (r.get("f32same") or r.get("f32drop")) and not r.get("clips") else ""
        media = (f'<div class="vid"><video data-src="{vids[0][1]}" controls muted loop playsinline preload="none"></video>'
                 f'</div><div class="row cap">{tabs}<span>{esc(cap)}{miss}</span></div>')
    else:
        media = '<div class="vid"><div class="none">no clip</div></div>'
    pills = [f'<span class="pill {VCLS[kind(dv)]}">float64: {esc(dv)}</span>']
    if not r.get("f64only"):
        pills.append(f'<span class="pill {VCLS[kind(fv)]}">float32: {esc(fv)}</span>')
    if gf is not None:
        pills.append(f'<span class="pill {"v-matches" if gf else "v-differs"}">gradient {"passes" if gf else "fails"}</span>')
    if r.get("warp_ok") is not None:
        pills.append(f'<span class="pill v-na">{"as close as" if r["warp_ok"] else "less close than"} MuJoCo Warp</span>')
    dl = [("one step, float64 (median, p99)", f'{num(r.get("dmed"))}, {num(r.get("dp99"))}')]
    if not r.get("f64only"):
        dl.append(("one step, float32", f'{num(r.get("med"))}, {num(r.get("p99"))}'))
    dl += [("MuJoCo C's own floor", f'{num(r.get("fmed"))}, {num(r.get("fp99"))}'),
           ("contact count differs", f'{num(r.get("mism"))} of states (floor {num(r.get("cmism"))})'),
           ("free run, end apart (mm)", f'{num(r.get("end"), True)} median, {num(r.get("end90"), True)} p90 '
                                        f'(MuJoCo vs itself {num(r.get("fend"), True)}, {num(r.get("fend90"), True)})')]
    gb = r.get("dgradb") or {}
    if gb:
        dl.append(("gradient, float64", "; ".join(f"{k} {v[1] * 100:.0f}% of {v[2]}" for k, v in gb.items() if v)))
    note = f'<p class="note">{esc(r["note"])}</p>' if r.get("note") else ""
    return (f'<article class="card" data-name="{esc(sc)}" data-f="{" ".join(flags)}">{media}<div class="body">'
            f'<div class="name">{esc(sc)}</div><div class="what">{esc(r.get("what", ""))}</div>'
            f'<div class="row">{"".join(pills)}</div><dl class="num">'
            + "".join(f"<dt>{esc(a)}</dt><dd>{esc(b)}</dd>" for a, b in dl) + f"</dl>{note}</div></article>")


def progress(w, runs, bench, labels):
    """Engineering progress: accuracy, cases the engine runs, and speed, merge by merge."""
    tags = sorted(set(labels.values()), key=lambda x: int(x[1:]))
    q = lambda tg, m: runs.get(tree(tg), {}).get((True, 16, 4, m))
    rows, prev = [], {}
    for tg in tags:
        r = {}
        for m in ("validate", "gradcheck"):
            s = q(tg, m)
            if s:
                st = s["steps"].values()
                r[m] = dict(n=sum(x["scenes"] for x in st), done=sum(x["done"] for x in st),
                            ok=sum(x["passed"] for x in st), rows={x["scene"]: x for y in st for x in y["rows"]})
            elif m in prev:
                r[m] = dict(prev[m], carried=True)
        rows.append((tg, r))
        prev = r
    date = lambda tg: git("log", "-1", "--format=%cd", "--date=format:%-d %b %H:%M", tg)
    xs = [(tg, date(tg)) for tg, _ in rows]
    w('<section class="stack" aria-labelledby="h-prog"><h2 id="h-prog">Engineering progress</h2>')
    w('<p class="meta" style="max-width:84ch">Merge by merge since main became this repo (m0, 14 Dec): on the same '
      "quarter of the scenes (every 4th scene of steps 1 to 31, 119 scenes), how many the engine runs at all, how many "
      "match MuJoCo C, and how many pass the gradient check. A merge that changes only the gradient (m6, m8) carries "
      "the forward numbers over. Before m4 the engine could not run heightfield scenes.</p>")
    vals = lambda m, f: [r[m][f] if m in r else None for _, r in rows]
    w('<div class="tkey"><span><i style="background:#8a939e"></i>scenes the engine runs</span>'
      '<span><i style="background:var(--ok)"></i>match MuJoCo C</span>'
      '<span><i style="background:var(--accent)"></i>pass the gradient check</span></div>')
    w('<div class="tchart">' + svg_lines(xs, [("runs", "#8a939e", vals("validate", "done")),
                                              ("match MuJoCo C", "#1b7f5c", vals("validate", "ok")),
                                              ("gradient check", "#23467a", vals("gradcheck", "ok"))], 100, 120) + "</div>")
    # timeline: what each merge did
    w('<ol class="ptl">')
    for i, (tg, r) in enumerate(rows):
        if tg == "m0":
            w(f'<li class="ok"><time>{esc(date(tg))} · m0</time>Starting point: 1.0.5 with the MuJoCo C contact fixes and '
              f'the float64 option.</li>')
            continue
        pr = rows[i - 1][1]
        eff = []
        for m, lab in (("validate", "match MuJoCo C"), ("gradcheck", "pass the gradient check")):
            a, b = pr.get(m), r.get(m)
            if not a or not b or b.get("carried"):
                continue
            newrun = [s for s, x in b["rows"].items() if x["done"] and not (a["rows"].get(s) or {}).get("done")]
            fixed = [s for s, x in b["rows"].items() if x.get("passed") and (a["rows"].get(s) or {}).get("done")
                     and not a["rows"][s].get("passed")]
            broke = [s for s, x in b["rows"].items() if x["done"] and not x.get("passed") and (a["rows"].get(s) or {}).get("passed")]
            if newrun and m == "validate":
                eff.append(f"{len(newrun)} more scenes run ({', '.join(newrun[:3])})")
            if fixed:
                eff.append(f"{len(fixed)} more {lab} ({', '.join(fixed[:3])})")
            if broke:
                eff.append(f"{len(broke)} worse ({', '.join(broke[:3])})")
        what, aim = AIM.get(tg, ("", ""))
        w(f'<li class="{"bad" if any("worse" in e for e in eff) else "ok"}"><time>{esc(date(tg))} · {esc(tg)} · aim: '
          f'{esc(aim)}</time>{esc(what[:1].upper() + what[1:])}. '
          + (esc("; ".join(eff)) + "." if eff else "No verdict changed on the quarter sample; nothing got worse.")
          + (f" Beyond it: {esc(NOTE[tg])}." if tg in NOTE else "") + "</li>")
    w("</ol>")
    # before the repo
    w('<details class="older"><summary>Before this repo: the contact fixes on the 212-scene validation set (12-13 Dec)</summary>'
      '<div class="scroll"><table><thead><tr><th>Engine</th><th>Match MuJoCo C</th><th>Gradient check</th></tr></thead><tbody>'
      + "".join(f"<tr><td>{esc(a)}</td><td>{b} of 212</td><td>{c} of 212</td></tr>" for a, b, c in EARLY)
      + "</tbody></table></div></details>")
    # speed by engine
    sp = []
    for t, j in bench.items():
        for r in j["scenes"]:
            w4, mj = r.get("worlds", {}).get("4096"), r.get("mujoco_c_ms_per_step")
            if w4 and mj:
                sp.append((labels.get(t, "main"), bool(r.get("fp64")), r["scene"], w4["ms_per_step"], 4096 * mj / w4["ms_per_step"]))
    if sp:
        eng = sorted({e for e, *_ in sp}, key=lambda x: int(x[1:]) if x[1:].isdigit() else 99)
        w('<h3>Speed by engine</h3><p class="meta" style="max-width:84ch">Median over the benchmark scenes, 4,096 worlds on '
          "one GH200, as worlds stepped per second against one MuJoCo C core. The merges so far aimed at accuracy and "
          "cases; 0023 is the one change for speed (more shared memory for 55 to 64 dofs in double).</p>")
        w('<div class="scroll"><table><thead><tr><th>Engine</th><th>float64</th><th>float32</th><th>float64 cost</th>'
          "<th>Scenes</th></tr></thead><tbody>")
        for e in eng:
            a = [x for en, fp, sc, ms, x in sp if en == e and fp]
            b = [x for en, fp, sc, ms, x in sp if en == e and not fp]
            cost = statistics.median([ms64 / ms32 for (en, fp, sc, ms64, _) in sp if en == e and fp
                                      for (en2, fp2, sc2, ms32, _) in sp if en2 == e and not fp2 and sc2 == sc] or [0])
            w(f"<tr><td>{esc(e)} ({esc(date(e)) if e[1:].isdigit() else 'now'})</td>"
              f"<td>{statistics.median(a):.0f}x</td><td>{statistics.median(b):.0f}x</td>"
              f"<td>{cost:.2f}x the float32 time</td><td>{len(set(sc for en, _, sc, *_ in sp if en == e))}</td></tr>"
              if a and b else "")
        w("</tbody></table></div>")
    w("</section>")


CSS = """
:root{--paper:#fbfbf9;--card:#fff;--ink:#1c2430;--muted:#5d6876;--line:#dfe3e8;--wash:#f1f3f5;--accent:#23467a;
--eng:#1f9e54;--ok:#1b7f5c;--ok-bg:#e3f3ec;--tol:#2f66a8;--tol-bg:#e4edf8;--bad:#b8352b;--bad-bg:#f9e5e2;--na:#6b7480;
--na-bg:#eceef1;--sans:"IBM Plex Sans",Inter,system-ui,-apple-system,"Segoe UI",sans-serif;
--mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;color-scheme:light}
*{box-sizing:border-box}html{scrollbar-gutter:stable}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 var(--sans)}
main{max-width:1240px;margin:0 auto;padding:36px 22px 80px;display:flex;flex-direction:column;gap:30px}
h1{font-size:30px;line-height:1.2;margin:0;font-weight:600;letter-spacing:-.01em;text-wrap:balance}
h2{font-size:20px;margin:0;font-weight:600}p{margin:0;max-width:74ch}a{color:var(--accent)}a.clips{font-weight:400;font-size:13px;margin-left:6px}
code{font:500 13px var(--mono)}
.stack{display:flex;flex-direction:column;gap:12px}.lede{font-size:17px}.meta{color:var(--muted);font-size:14px}
.cap{font-size:12.5px;color:var(--muted)}
.pbox{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 18px 14px 34px;max-width:86ch;margin:0}
.pbox li{margin:0 0 6px;font-size:14.5px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile b{display:block;font-size:26px;font-weight:600;font-variant-numeric:tabular-nums;line-height:1.15}
.tile span{color:var(--muted);font-size:13.5px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14.5px;font-variant-numeric:tabular-nums;background:var(--card);border:1px solid var(--line);border-radius:10px}
th,td{padding:7px 12px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal;min-width:240px}
thead th{font-weight:500;color:var(--muted);font-size:13px;background:var(--wash)}
td.mix,th.mix{width:26%;text-align:left}
tr.step td{background:var(--wash);font-weight:600;cursor:pointer}
tr.step:hover td,tr.step:focus-visible td{background:#e9eef5}
tr.step:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
tr.scene td:first-child{padding-left:30px}tr.tot td{border-top:2px solid var(--line);border-bottom:0}
.chev{display:inline-block;width:0;height:0;margin:0 9px 1px 1px;border-style:solid;border-width:5px 0 5px 7px;border-color:transparent transparent transparent currentColor;transition:transform .15s}
tr.step[aria-expanded="true"] .chev{transform:rotate(90deg)}
.bar{display:flex;width:100%;max-width:220px;height:9px;border-radius:5px;overflow:hidden;background:var(--na-bg)}
.bar i{display:block;height:100%}
.ks{display:flex;gap:10px;margin-top:4px;font-size:13px}.k.ok{color:var(--ok)}.k.tol{color:var(--tol)}.k.bad{color:var(--bad)}.k.na{color:var(--na)}
.pill{font-size:12.5px;font-weight:500;padding:2px 9px;border-radius:999px;white-space:nowrap}
.v-matches{color:var(--ok);background:var(--ok-bg)}.v-tol{color:var(--tol);background:var(--tol-bg)}
.v-differs{color:var(--bad);background:var(--bad-bg)}.v-na{color:var(--na);background:var(--na-bg)}
.tkey{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13.5px}.tkey span{display:inline-flex;align-items:center;gap:6px}
.tkey i{width:12px;height:12px;border-radius:3px;display:inline-block}
.tchart{display:flex;flex-direction:column;gap:10px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.tr{display:grid;grid-template-columns:minmax(14em,24em) minmax(0,1fr);gap:4px 16px;align-items:center}
.tl{font-size:14px}.tl span{display:block;font-size:12.5px;color:var(--muted)}
.tb{display:flex;height:20px;margin:2px 0}
.tb i{display:flex;align-items:center;justify-content:flex-end;padding-right:6px;min-width:34px;height:100%;border-radius:4px}
.tb i b{font:500 12px var(--sans);color:#fff}
table.tw th,table.tw td{text-align:left;white-space:normal}
h3{font-size:16px;margin:6px 0 0;font-weight:600}
.ptl{list-style:none;margin:0;padding:0;border-left:2px solid var(--line);max-width:90ch}
.ptl li{position:relative;padding:0 0 12px 18px;font-size:14.5px}
.ptl li::before{content:'';position:absolute;left:-6px;top:7px;width:10px;height:10px;border-radius:50%;background:var(--na)}
.ptl li.ok::before{background:var(--ok)}.ptl li.bad::before{background:var(--bad)}
.ptl time{display:block;font-size:12.5px;font-weight:600;color:var(--muted)}
details.older>summary{cursor:pointer;color:var(--muted);font-size:14px;margin:4px 0 10px}

tr.grp td{background:#fff;font-weight:600;color:var(--accent);border-top:2px solid var(--line);font-size:14px}
tr.cat{cursor:pointer}tr.cat td:first-child{padding-left:30px}tr.cat:hover td,tr.cat:focus-visible td{background:#f6f8fb}
td.z{color:#b3bac3}
.controls{position:sticky;top:0;z-index:5;background:var(--paper);padding:10px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
.group{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.group>span{font-size:13px;color:var(--muted);margin-right:2px}
button.chip,button.tab{font:inherit;font-size:13.5px;padding:4px 11px;border-radius:999px;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
button.tab{font-size:12px;padding:1px 8px}
button.chip[aria-pressed=true],button.tab[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}
input[type=search]{font:inherit;font-size:14px;padding:5px 10px;border:1px solid var(--line);border-radius:8px;background:var(--card);width:190px}
.count{font-size:13.5px;color:var(--muted);margin-left:auto}
details.sgrp{border-top:1px solid var(--line);padding-top:8px}
details.sgrp>summary{cursor:pointer;list-style:none;display:flex;gap:12px;align-items:baseline}
details.sgrp>summary::-webkit-details-marker{display:none}
details.sgrp>summary::before{content:'\\25B8';color:var(--muted)}details.sgrp[open]>summary::before{content:'\\25BE'}
.stepsec{display:flex;flex-direction:column;gap:10px;margin:18px 0;scroll-margin-top:70px}
.catsec{display:flex;flex-direction:column;gap:8px;scroll-margin-top:70px}
.eyebrow{font-size:12.5px;color:var(--muted);font-weight:500;letter-spacing:.04em;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(400px,1fr));gap:14px}
@media (max-width:520px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;display:flex;flex-direction:column;min-width:0}
.card .vid{position:relative;aspect-ratio:4/3;background:var(--wash)}
.card video{width:100%;height:100%;display:block;object-fit:contain;background:#000}
.card .none{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:14px}
.card .body{padding:10px 12px 12px;display:flex;flex-direction:column;gap:7px}
.card .name{font:500 13px var(--mono);overflow-wrap:anywhere}.card .what{font-size:14px;line-height:1.4}
.card .row.cap{padding:6px 12px 0}
.row{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.note{font-size:13.5px;background:var(--wash);border-radius:6px;padding:6px 9px;margin:0}
dl.num{display:grid;grid-template-columns:minmax(10em,max-content) minmax(0,1fr);gap:3px 12px;margin:0;font-size:13px;font-variant-numeric:tabular-nums}
dl.num dt{color:var(--muted)}dl.num dd{margin:0;font-family:var(--mono);font-size:12.5px;overflow-wrap:anywhere}
@media (max-width:700px){.tr{grid-template-columns:1fr}}
"""

if __name__ == "__main__":
    main()
