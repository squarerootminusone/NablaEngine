"""Build the NablaEngine status page (site/index.html) from parity results, bench results and the repo's branches.

  python3 parity/report/status.py        # from the repo root; then publish parity/report/site

Inputs: parity/results/<sha12>-fp<0|1>-w<worlds>-<mode>.json (summarize.py output), parity/results/bench-<sha12>.json,
parity/report/consumers.json, and git (branches, the src/ tree each commit builds). Results attach to branches by
the tree of src/, so a commit that only changes tools still shows its engine's results.
"""
import html
import json
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
RES = ROOT / "parity" / "results"
esc = html.escape
exec((HERE / "_css.py").read_text())   # CSS, the tracker's plain research-notes style

WHAT = {
    "main": "1.0.5, NablaMimic 0001-0003 (PRs #1-#3), and the merged feat/ branches: per-world step, friction anchor, plane-box, P2P objects, heightfield 0005-0019, smooth-pair adjoint 0022-0024, terrain with pair groups 0025",
    "feat/heightfield": "candidates 0005-0019: heightfield contacts and adjoint (nabla session)",
    "feat/smooth-pair-ift": "0022: smooth-pair implicit adjoint; 0023: split-forward shared memory, opt-in; 0024: contact adjoint warp sync",
    "feat/terrain-groups": "first 0025, on main before 0024; superseded by feat/terrain-groups-2",
    "feat/terrain-groups-2": "0025: terrain builds with the grouped broad phase (over 2048 pairs; step 35)",
    "feat/ellipsoid-pair-adjoint": "0020-0021: ellipsoid-pair central-difference adjoint; parked, not merged",
    "feat/per-world-step": "0101: per-world step length (DK_HSCALE)",
    "feat/friction-anchor": "0101 + 0102: friction anchor (DK_ANCHOR)",
    "feat/p2p-objects": "0101 + 0102-0110: Play2Perfect objects per world",
    "feat/plane-box": "candidate 0004: plane-box contacts as MuJoCo C",
    "legacy/p2p-repro": "e1ec350 + 0001-0007: Play2Perfect repro, wmsim",
    "legacy/p2p": "e1ec350 + 0001-0018 + 0101: timing, GRAB, contact-adapt",
    "legacy/p2p-anchor": "legacy/p2p + friction anchor",
    "legacy/p2p-objects": "legacy/p2p + 0102-0110",
    "legacy/hoi-old": "e1ec350 + the old nabla 0001-0020 (pre-NablaMimic)",
}


def git(*a):
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def tree(ref):
    try:
        return git("rev-parse", f"{ref}:src")
    except subprocess.CalledProcessError:
        return None


def load():
    runs = defaultdict(dict)        # src tree -> {(fp, worlds, mode): summary}
    bench, p2p, chain = {}, {}, []
    for f in sorted(RES.glob("*.json")):
        j = json.loads(f.read_text())
        if f.name.endswith("-p2p.json"):
            p2p[tree(f.name.split("-")[0]) or f.name.split("-")[0]] = j
            continue
        if f.name.startswith("bench-"):
            sha = f.stem.split("-", 1)[1]
            bench[tree(sha) or sha] = j
            continue
        if not re.fullmatch(r"[0-9a-f]{12}-fp\d-w\d+(-q\d+)?-(validate|gradcheck)\.json", f.name):
            continue                # TAG runs (MATCH scene filters, side questions) are not chain results
        chain.append(j)
    # runs of one engine source (step ranges on commits that differ only outside src/) join step by step; for a step
    # run twice, the run with the newer parity commit (scene set) wins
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
    return runs, bench, p2p


def cell(s, at=""):
    """Pass count; green only when every scene passes. Red is kept for scenes a change made worse (Merging)."""
    if not s:
        return '<td class="n small">–</td>'
    num = f'{s["passed"]}/{s["scenes"]}'
    num = f'<span class="chip ok">{num}</span>' if s["passed"] == s["scenes"] else f"<b>{num}</b>"
    miss = f' <span class="small">({s["scenes"] - s["done"]} without a result)</span>' if s["done"] < s["scenes"] else ""
    at = f' <span class="small">at {esc(at)}</span>' if at else ""
    return f'<td class="n">{num}{miss}{at}</td>'


def latest(runs, ref, k, labels):
    """The newest run of kind k on ref or, failing that, on its nearest first-parent ancestor (label says which)."""
    for i, c in enumerate(git("rev-list", "--first-parent", "-n", "40", ref).split()):
        r = runs.get(tree(c), {}).get(k)
        if r and (k[2] > 1 or "1" in r["steps"]):   # a full-chain column needs the chain from step 1, not a step range
            if i == 0:
                return r, ""
            same = [tg for x, tg in sorted(labels.items(), key=lambda kv: kv[1]) if tree(x) == tree(c)]
            return r, same[0] if same else labels.get(c, c[:7])
    return None, ""


def speedup(r):
    w, mj = r.get("worlds", {}).get("4096"), r.get("mujoco_c_ms_per_step")
    return f"{4096 * mj / w['ms_per_step']:.0f}x" if w and mj else "–"


def p2pcell(j):
    if not j:
        return '<td class="n small">–</td>'
    ok = [v.get("pass") for v in j.values() if isinstance(v, dict)]
    n, k = len(ok), sum(bool(x) for x in ok)
    return f'<td class="n"><span class="chip {"ok" if k == n else "bad"}">{k}/{n}</span></td>'


def totals(summ):
    if not summ:
        return None
    st = summ["steps"].values()
    return dict(scenes=sum(s["scenes"] for s in st), done=sum(s["done"] for s in st), passed=sum(s["passed"] for s in st))


def main():
    runs, bench, p2p = load()
    heads = [b for b in git("for-each-ref", "--format=%(refname:short)", "refs/heads").split("\n") if b]
    # feat/ branches other sessions push to GitHub without a local copy here
    REF = {r[len("origin/"):]: r for r in git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/feat").split()}
    REF = {b: r for b, r in REF.items() if b not in heads}
    heads += list(REF)
    rf = lambda b: REF.get(b, b)
    shown = ["main"] + sorted(b for b in heads if b.startswith("feat/")) + sorted(t for t in git("tag", "--list", "legacy/*").split() if t)   # (tags since 15 Dec)
    snaps = sorted(t for t in git("tag", "--list", "snap/*").split() if t)   # (tags since 15 Dec; branches before)
    main_tree = tree("main")
    key = (True, 16, 1, "validate"), (True, 16, 1, "gradcheck")
    qkey = (True, 16, 4, "validate"), (True, 16, 4, "gradcheck")
    out = []
    w = out.append
    now = datetime.now(timezone.utc).strftime("%-d %b %Y, %H:%M UTC")
    w(f"<h1>NablaEngine status</h1><p class=sub>Branches of squarerootminusone/NablaEngine (a fork of sailab-ai/NablaEngine), checked against "
      f"float64 MuJoCo C by the parity chain. Updated {esc(now)}; main at {esc(git('rev-parse', '--short', 'main'))}.</p>")
    # branches
    w("<h2>Branches</h2><p>A <code>feat/</code> branch merges into main once neither check has a scene that passes on "
      "main and fails on it. <code>legacy/</code> tags are frozen copies of the engines that past results used. "
      "Checks: Clariden GH200, float64, 16 worlds per scene from step 3 on.</p>")
    w('<div class="wide"><div class="scroll"><table><tr><th>branch</th><th>what</th><th class=n>commits since 1.0.5</th>'
      '<th class=n>matches MuJoCo C</th><th class=n>gradient check</th><th class=n>matches, 25%</th><th class=n>gradient, 25%</th>'
      '<th class=n>P2P objects</th><th class=n>speed</th></tr>')
    labels = {}
    for tg in git("tag", "--list", "m[0-9]*").split():
        labels[git("rev-parse", tg + "^{commit}")] = tg
    for c in git("rev-list", "--first-parent", "-n", "40", "main").split():
        for tg in git("tag", "--points-at", c).split():
            labels.setdefault(c, tg)
    for c, tg in list(labels.items()):
        labels.setdefault(c, tg)
    def name(t):
        """Branches, else merge tags, with this engine source; main counts for the newest tag it equals."""
        bs = [b for b in shown if tree(rf(b)) == t and not (b.startswith("feat/") and b in merged)]
        tg = sorted({x for c, x in labels.items() if tree(c) == t})
        mt = latest_tree = next((tree(c) for c in git("rev-list", "--first-parent", "-n", "40", "main").split()
                                 if tree(c) in {tree(x) for x in labels}), None)
        if t == mt and "main" not in bs:
            bs = ["main"] + bs
        return ", ".join(bs + tg) or t[:10]

    merged = {b for b in shown if b != "main" and subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", rf(b), "main"]).returncode == 0}
    for b in shown:
        t = tree(rf(b))
        r = runs.get(t, {})
        n = git("rev-list", "--count", f"8050a65..{rf(b)}")
        same = " (same engine as main)" if t == main_tree and b != "main" else ""
        if b == "feat/ellipsoid-pair-adjoint" and b in merged:
            w(f"<tr><td style='white-space:nowrap'><code>{esc(b)}</code></td><td style='min-width:18em'>{esc(WHAT.get(b, ''))}</td><td class=n>{n}</td>"
              f"<td class=small colspan=6>parked: in main's history but reverted there (feat/smooth-pair-ift)</td></tr>")
            continue
        if b.startswith("feat/") and b in merged:
            w(f"<tr><td style='white-space:nowrap'><code>{esc(b)}</code></td><td style='min-width:18em'>{esc(WHAT.get(b, ''))}</td><td class=n>{n}</td>"
              f"<td class=small colspan=6>merged into main (see Merging)</td></tr>")
            continue
        cs = []
        for k in key + qkey:
            if b == "main":
                rr, at = latest(runs, "main", k, labels)
                cs.append(cell(totals(rr), at))
            else:
                cs.append(cell(totals(r.get(k))))
        pt, bt = p2p.get(t), t in bench
        if b == "main" and not pt:
            pt = next((p2p[tree(c)] for c in git("rev-list", "--first-parent", "-n", "40", "main").split() if tree(c) in p2p), None)
        if b == "main" and not bt:
            bt = any(tree(c) in bench for c in git("rev-list", "--first-parent", "-n", "40", "main").split())
        w(f"<tr><td style='white-space:nowrap'><code>{esc(b)}</code></td><td style='min-width:18em'>{esc(WHAT.get(b, ''))}{esc(same)}</td><td class=n>{n}</td>"
          f"{''.join(cs)}{p2pcell(pt)}<td class=n>{'yes' if bt else '–'}</td></tr>")
    w("</table></div></div>")
    # merge steps
    tags = [x for x in git("tag", "--list", "m[0-9]*").split() if x]
    if tags:
        base = runs.get(tree("m0") if "m0" in tags else main_tree, {})
        w("<h2>Merging</h2><p>The <code>feat/</code> branches go into <code>integrate</code> one at a time. After each "
          "merge, every 4th scene of each step (about a quarter of the chain) is checked and compared scene by scene "
          "with m0, main before the first merge. A merge that makes a scene worse is walked back and debugged. The full chain runs every couple "
          "of merges. main moves to <code>integrate</code> once the check passes.</p>")
        w('<div class=scroll><table><tr><th>step</th><th>merged</th><th class=n>matches, 25%</th><th class=n>gradient, 25%</th>'
          '<th>against m0</th></tr>')
        for tg in tags:
            t = tree(tg)
            r = runs.get(t, {})
            msg = "baseline: main before the merges (1.0.5 + NablaMimic 0001-0003)" if tg == "m0" else \
                git("log", "-1", "--format=%s", tg).replace("Merge ", "")
            notes = []
            for k in qkey:
                mine, ref = r.get(k), base.get(k)
                if not mine or not ref:
                    continue
                pm = {x["scene"]: x for st in ref["steps"].values() for x in st["rows"] if x["done"]}
                worse = [x["scene"] for st in mine["steps"].values() for x in st["rows"]
                         if x["done"] and x["scene"] in pm and pm[x["scene"]]["passed"] and not x["passed"]]
                better = [x["scene"] for st in mine["steps"].values() for x in st["rows"]
                          if x["done"] and x["scene"] in pm and not pm[x["scene"]]["passed"] and x["passed"]]
                notes.append(f"{k[3]}: " + (f"{len(worse)} worse ({', '.join(worse[:4])})" if worse else "none worse")
                             + (f", {len(better)} better" if better else ""))
            w(f"<tr><td><code>{esc(tg)}</code></td><td>{esc(msg)}</td>{cell(totals(r.get(qkey[0])))}"
              f"{cell(totals(r.get(qkey[1])))}<td class=small>{esc('; '.join(notes) or 'not run yet')}</td></tr>")
        w("</table></div>")
    # step matrix: full runs, by merge step (m0 = main before the merges) and main
    cols = []
    for tg in ["m0"] + [x for x in tags if x != "m0"]:
        rr = {k: runs.get(tree(tg), {}).get(k) for k in key}
        if any(rr.values()):
            cols.append((tg, rr))
    mr = {k: latest(runs, "main", k, labels) for k in key}
    if any(v[0] for v in mr.values()):
        ats = {v[1] for v in mr.values() if v[0] and v[1]}
        cols = [(lab, rr) for lab, rr in cols if lab not in ats]
        cols.append(("main" + (f" (at {', '.join(sorted(ats))})" if ats else ""), {k: v[0] for k, v in mr.items()}))
    if cols:
        w("<h2>Step by step, full chain</h2><p>Scenes matching MuJoCo C per step, then scenes passing the gradient check. "
          "Full runs only: m0 is main before the merges. Steps 32-37 joined the chain at m9 and have only run on that engine source so far (steps 27-37, column m9).</p>")
        w('<div class="wide"><div class="scroll"><table><tr><th>step</th>' +
          "".join(f"<th class=n><code>{esc(lab)}</code></th>" for lab, _ in cols) + "</tr>")
        steps = sorted({int(x) for _, rr in cols for v in rr.values() if v for x in v["steps"]})
        for st in steps:
            w(f"<tr><td>{st}</td>")
            for _, rr in cols:
                v = [(rr.get(k) or {}).get("steps", {}).get(str(st)) for k in key]
                txt = " / ".join("–" if x is None else f'{x["passed"]}/{x["scenes"]}' + ("" if x["done"] == x["scenes"] else "*") for x in v)
                w(f"<td class=n>{esc(txt)}</td>")
            w("</tr>")
        w("<tr><td><b>all</b></td>" + "".join(
            "<td class=n><b>" + esc(" / ".join("–" if not rr.get(k) else "{passed}/{scenes}".format(**totals(rr[k])) for k in key)) + "</b></td>"
            for _, rr in cols) + "</tr>")
        w("</table></div></div><p class=small>* not every scene of the step has a result (the m0 run stopped part way; "
          "before m4, heightfield scenes could not run).</p>")
        # differences between the first and last full run
        (l0, r0), (l1, r1) = cols[0], cols[-1]
        rows = []
        for k in key:
            if not r0.get(k) or not r1.get(k):
                continue
            pm = {x["scene"]: x for st in r0[k]["steps"].values() for x in st["rows"] if x["done"]}
            for st in r1[k]["steps"].values():
                for x in st["rows"]:
                    o = pm.get(x["scene"])
                    if x["done"] and o and o["passed"] != x["passed"]:
                        rows.append((k[3], x["scene"], "now fails" if o["passed"] else "now passes"))
        if len(cols) > 1:
            w(f"<h3>Changed verdicts, {esc(l0)} to {esc(l1)}</h3>")
            if rows:
                w("<div class=scroll><table><tr><th>check</th><th>scene</th><th></th></tr>")
                for mo, sc, what in rows:
                    w(f'<tr class="{"bad" if what == "now fails" else ""}"><td>{esc(mo)}</td>'
                      f"<td><code>{esc(sc)}</code></td><td>{esc(what)}</td></tr>")
                w("</table></div>")
            else:
                w("<p>None, on the scenes both runs reached.</p>")
    # speed
    if p2p:
        w("<h2>Play2Perfect objects</h2><p>play2perfect-objects <code>tools/p2pcheck.py</code> in float64: one control "
          "step of the hand (floating, and on the KUKA arm) with every pool distribution of Play2Perfect's objects, "
          "against MuJoCo C, and the gradient against MuJoCo's central differences. A check passes when every one-step "
          "difference stays within 3x MuJoCo's own floor and no gradient direction fails.</p>")
        w('<div class=scroll><table><tr><th>engine</th><th>check</th><th>verdict</th><th>gradient directions</th></tr>')
        for t, j in p2p.items():
            label = name(t)
            for n, v in j.items():
                if isinstance(v, dict):
                    w(f"<tr><td><code>{esc(label)}</code></td><td>{esc(n)}</td><td>{'pass' if v.get('pass') else 'fail'}</td>"
                      f"<td class=small>{esc(json.dumps(v.get('grad', {})))}</td></tr>")
        w("</table></div>")
    if bench:
        w("<h2>Speed</h2><p>Milliseconds per control step of the whole batch on one GPU, kernels compiled beforehand. "
          "The last column is worlds stepped per second against MuJoCo C stepping one world on one CPU core.</p>")
        for t, j in bench.items():
            label = name(t)
            w(f"<h3><code>{esc(label)}</code> on {esc(j.get('gpu', ''))}</h3>")
            w('<div class="wide"><div class="scroll"><table><tr><th>scene</th><th class=n>nv</th><th class=n>pairs</th>'
              "<th class=n>precision</th><th class=n>256 worlds</th><th class=n>1,024</th><th class=n>4,096</th>"
              "<th class=n>MuJoCo C, 1 world</th><th class=n>4,096 worlds vs one MuJoCo core</th></tr>")
            for r in j["scenes"]:
                wv = r.get("worlds", {})
                ms = lambda n: f'{wv[n]["ms_per_step"]:.2f}' if n in wv else "–"
                w(f"<tr><td><code>{esc(r['scene'])}</code></td><td class=n>{r.get('nv', '')}</td><td class=n>{r.get('pairs', '')}</td>"
                  f"<td class=n>{'float64' if r.get('fp64') else 'float32'}</td><td class=n>{ms('256')}</td><td class=n>{ms('1024')}</td>"
                  f"<td class=n>{ms('4096')}</td><td class=n>{r.get('mujoco_c_ms_per_step', '–')}</td>"
                  f"<td class=n>{speedup(r)}</td></tr>")
            w("</table></div></div>")
    # consumers
    w("<h2>Who uses which engine</h2><p>Consumer repos pin a commit of this repo and build it with "
      "<code>tools/build_ref.sh</code> from the cluster mirror. They keep no engine patch files. An engine change "
      "goes back here as a <code>feat/</code> branch.</p>")
    w('<div class="wide"><div class="scroll"><table><tr><th>repo</th><th>for</th><th>engine</th><th>engine dirs</th><th>state</th></tr>')
    for c in json.loads((HERE / "consumers.json").read_text()):
        w(f"<tr><td>{esc(c['repo'])}</td><td>{esc(c['use'])}</td><td><code>{esc(c['engine'])}</code></td>"
          f"<td class=small>{esc(c['dirs'])}</td><td>{esc(c['status'])}</td></tr>")
    w("</table></div></div>")
    w(f"<h2>Snapshots</h2><p>Every engine dir found on Clariden and Lyra on 14 Dec 2026, copied exactly (tracked "
      f"changes and untracked files) as one commit on its upstream base: {len(snaps)} tags under "
      f"<code>snap/</code>, including probes and candidates that never had a patch file.</p><details><summary>list"
      "</summary><ul>" + "".join(f"<li><code>{esc(s)}</code></li>" for s in snaps) + "</ul></details>")
    w("<h2>Known gaps</h2><ul><li><code>s3_inspire_wrap_prism</code> differs from MuJoCo C on main in float64 (one-step "
      "p99 6.1e-2 against MuJoCo's own floor 4.7e-3), as in the nabla session's own float64 runs on 16 and 64 worlds. "
      "The tracker's 'matches' is its float32 column, whose floor is much larger.</li><li>Cylinder contacts follow MuJoCo Warp's native CCD, not MuJoCo C's libccd path "
      "(1 contact against C's 3 coincident ones); exact when MuJoCo C also runs native CCD.</li><li>Rollout gradients "
      "grow without bound past about 10 steps on two-hand scenes (median 0.1 at 10 steps, 4e8 at 150).</li>"
      "<li>Gradient fractions depend on the worlds sampled: the chain uses 16 per scene from step 3 on, the old tracker 64. "
      "The step-3 can scenes' pose fractions are 0.01-0.14 lower at 16 (inspire_wrap_can 0.806 against 0.941 at 64, same "
      "engine), from which states land on a flat cylinder, MuJoCo's own kink. Compare runs only at the same world count.</li>"
      "<li>Fixed by 0024 (M8): <code>s31_hf_drop_all</code> crashed the backward pass (CUDA illegal address) when both "
      "sides ran converged collision (<code>HOI_GRAD_TIGHT=4</code>). One warp sync before the contact adjoint's second "
      "pair call stops it; it now passes converged. The root cause (likely nvcc code for divergent lanes) is not confirmed.</li>"
      "<li>Ellipsoid-pair adjoint by finite differences (heightfield 0020/0021) fixes a converged-collision outlier but "
      "crashes some step-31/32 scenes at the default ccd tolerance; parked on <code>feat/ellipsoid-pair-adjoint</code>, "
      "not merged.</li>"
      "<li>Steps 32-35 pass the standard gradient check in 3 of 20 scenes (both of step 35 and "
      "<code>s33_shadow_wrap_pill_crowd_hf</code>), the same 3 as the nabla session's tracker at the same settings. "
      "Steps 32-33: MuJoCo C at its default ccd tolerance stops EPA at a polytope around cylinders and ellipsoids, so "
      "its finite differences follow the polytope; with both sides converged (<code>HOI_GRAD_TIGHT=4</code>) they pass, "
      "except the G1 scenes where a cylinder rests exactly flat (MuJoCo's own kink, as with step 1's pucks) and step "
      "33's G1 small box (15 pose directions). Step 34: every usable direction is within 10%, but boxes on bumps flip "
      "their contact set within eps, so only 2-18 directions survive against the minimum of 20. All 20 match MuJoCo C "
      "in the forward check.</li>"
      "<li><code>s36_twohands_binoculars_bowl_clutter2_hf</code> (8,030 pairs) passes the standard gradient check but "
      "runs out of GPU memory in <code>k_adjoint</code> with converged collision (<code>HOI_GRAD_TIGHT=4</code> or 5), "
      "at any <code>HOI_CHUNK</code>. Cause: <code>k_adjoint</code>'s per-thread stack frame (ptxas, float64, sm_90): "
      "441,936 B converged against 369,072 B at the standard 35 iterations; hammer converged, 352,176 B, still launches. "
      "The local-memory reservation for that frame exceeds the GH200's memory. The big locals (polytope, GJK result, "
      "heightfield candidate arrays) sit in inlined callers and grow with the CCD iteration count. A fix is engine "
      "work: one shared polytope buffer, or per-world global scratch.</li></ul>")
    site = HERE / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(
        "<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,"
        "initial-scale=1'><title>NablaEngine status</title><meta name='claude:search' content='Status of the "
        "consolidated NablaEngine fork: branches, MuJoCo C parity per step, gradient checks, speed per scene, which "
        f"projects use which engine build.'><style>{CSS}</style></head><body><main>{''.join(out)}</main></body></html>")
    print(f"wrote {site / 'index.html'}")


if __name__ == "__main__":
    main()
