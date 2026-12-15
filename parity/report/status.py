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
CLIPS = [("the validation tracker, every scene with clips of both simulators", "validation/")]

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
    w('<header class="stack"><h1>NablaEngine, checked against MuJoCo C</h1>')
    w('<p class="lede">The <a href="https://github.com/squarerootminusone/NablaEngine">squarerootminusone/NablaEngine</a> '
      "fork of sailab-ai's engine, step by step against MuJoCo 3.17 in double precision. A scene matches when one "
      "control step, the contact counts and a free rollout agree with MuJoCo C as closely as MuJoCo C agrees with "
      "itself; its gradient check passes when the engine's gradients agree with MuJoCo C's finite differences.</p>")
    w('<ul class="pbox" style="list-style:disc;padding-left:34px">')
    w(f"<li><code>main</code> ({esc(msha)}), float64, Clariden GH200: <b>{tot['vok']} of {tot['n']}</b> scenes match "
      f"MuJoCo C, {tot['vtol']} more are within its own tolerances, {tot['vbad']} differ"
      + (f", {tot['vna']} have no result" if tot["vna"] else "") + f". Gradient check: <b>{tot['gok']} of {gn}</b> pass.</li>")
    if last:
        w(f"<li>{int(last[1:])} merges, one at a time (m1 to {esc(last)}), each checked against main before them on a "
          f"quarter of the scenes: {'none' if not worse else len(worse)} worse"
          + (f"; {len(better)} better ({esc(', '.join(sorted(better)))})" if better else "") + ".</li>")
    new = [s for s in steps if s >= 35]
    if new:
        w("<li>Newest: " + "; ".join(
            f"step {s}, {esc(STEPS.get(str(s), {}).get('title', ''))}: "
            f"{per[s]['validate'][0]['passed'] if 'validate' in per[s] else '–'} of {per[s]['validate'][0]['scenes'] if 'validate' in per[s] else '–'} match, "
            f"{per[s]['gradcheck'][0]['passed'] if 'gradcheck' in per[s] else '–'} pass the gradient check" for s in new) + ".</li>")
    if x64:
        w(f"<li>Speed, float64, 4,096 worlds on one GH200: {min(x64):.0f} to {max(x64):.0f} times one MuJoCo C core "
          f"(median {statistics.median(x64):.0f}x) on {len(x64)} heavy scenes.</li>")
    w("<li>Upstream: synced with sailab-ai/NablaEngine main; the MuJoCo C contact fixes and the float64 option are "
      'open there as <a href="https://github.com/sailab-ai/NablaEngine/pull/7">#7</a>, '
      '<a href="https://github.com/sailab-ai/NablaEngine/pull/8">#8</a> and '
      '<a href="https://github.com/sailab-ai/NablaEngine/pull/9">#9</a>.</li></ul>')
    w(f'<p class="meta">Updated {esc(now)}. Clips of every scene, both simulators overlaid: '
      + ", ".join(f'<a href="{u}">{esc(n)}</a>' for n, u in CLIPS) + ".</p></header>")

    # tiles
    tiles = [(f"{tot['vok'] + tot['vtol']}/{tot['n']}", "match MuJoCo C or within its tolerance"),
             (f"{tot['gok']}/{gn}", "pass the gradient check"),
             (str(len(steps)), "steps of scenes"),
             (str(len(CHANGES)), "changes on top of upstream"),
             (f"{statistics.median(x64):.0f}x" if x64 else "–", "median speed vs one MuJoCo C core, 4,096 worlds"),
             ("0" if not worse else str(len(worse)), "scenes made worse by a merge")]
    w('<div class="tiles">' + "".join(f'<div class="tile"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in tiles) + "</div>")

    progress(w, runs, bench, labels)

    # results by step
    w('<section class="stack" aria-labelledby="h-steps"><h2 id="h-steps">Results by step</h2>')
    w('<p class="meta" style="max-width:80ch"><b style="color:var(--ok)">match / pass</b> · <b style="color:var(--tol)">'
      'within MuJoCo C\'s own tolerances</b> · <b style="color:var(--bad)">differ / fail</b> · grey: no result. Float64, '
      "16 worlds per scene from step 3 on. Click a step for its scenes. <i>Engine</i> is the merge tag the run was on "
      "(main's latest full run is m7; steps 27 to 37 reran on m9).</p>")
    w('<div class="scroll"><table class="steps"><thead><tr><th>Step</th><th>Scenes</th><th class="mix">Matches MuJoCo C</th>'
      '<th class="mix">Gradient check</th><th>Engine</th></tr></thead><tbody>')
    for s, n, vc, gc, v, g, vt, gt in srows:
        title = STEPS.get(str(s), {}).get("title", "")
        eng = vt if vt == gt or not gt else f"{vt} / {gt}"
        w(f'<tr class="step" data-step="{s}" tabindex="0" role="button" aria-expanded="false"><td><span class="chev" '
          f'aria-hidden="true"></span>Step {s}: {esc(title)} <a class="clips" href="validation/#step-{s}" '
          f'onclick="event.stopPropagation()">clips</a></td><td>{n}</td><td class="mix">{bar(vc, n)}</td>'
          f'<td class="mix">{bar(gc, n)}</td><td>{esc(eng)}</td></tr>')
        grows = {r["scene"]: r for r in (g["rows"] if g else [])}
        vrows = {r["scene"]: r for r in (v["rows"] if v else [])}
        for sc in sorted(set(vrows) | set(grows)):
            vr, gr = vrows.get(sc), grows.get(sc)
            vv = (vr.get("verdict") or ("error" if vr.get("error") else "")) if vr and vr["done"] else "no result"
            pill = f'<span class="pill v-{ {"ok": "matches", "tol": "tol", "bad": "differs"}.get(kind(vv), "na")}">{esc(vv)}</span>'
            if gr and gr["done"] and not gr.get("error"):
                cos = gr.get("cosine") or {}
                gtxt = ("pass" if gr["passed"] else "fail") + (f" · pose cos {cos['pose']:.4f}" if "pose" in cos else "")
                gp = f'<span class="pill {"v-matches" if gr["passed"] else "v-differs"}">{esc(gtxt)}</span>'
            else:
                gp = '<span class="pill v-na">no result</span>'
            secs = (vr or {}).get("seconds", {})
            tt = f'{secs["engine"]:.0f} s engine, {secs["mujoco"]:.0f} s MuJoCo C' if "engine" in secs and "mujoco" in secs else ""
            w(f'<tr class="scene" data-of="{s}" hidden><td><code>{esc(sc)}</code></td><td></td><td class="mix">{pill}</td>'
              f'<td class="mix">{gp}</td><td class="cap">{esc(tt)}</td></tr>')
    w(f'<tr class="tot"><td><b>All {len(steps)} steps</b></td><td><b>{tot["n"]}</b></td>'
      f'<td class="mix">{bar({k: tot["v" + k] for k in ("ok", "tol", "bad", "na")}, tot["n"])}</td>'
      f'<td class="mix">{bar({k: tot["g" + k] for k in ("ok", "tol", "bad", "na")}, gn)}</td><td></td></tr>')
    w("</tbody></table></div></section>")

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
document.querySelectorAll('tr.step').forEach(function(tr){
  function t(){var o=tr.getAttribute('aria-expanded')!=='true';tr.setAttribute('aria-expanded',o);
    document.querySelectorAll('tr.scene[data-of="'+tr.dataset.step+'"]').forEach(function(r){r.hidden=!o;});}
  tr.addEventListener('click',t);
  tr.addEventListener('keydown',function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();t();}});
});"""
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
@media (max-width:700px){.tr{grid-template-columns:1fr}}
"""

if __name__ == "__main__":
    main()
