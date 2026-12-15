# The status page: how it is built

Live at https://paulm.ist/NablaEngine/ (GitHub Pages, branch `gh-pages`): one page that holds both this repo's own
checks of the engine and the nabla session's validation tracker (every scene with its numbers and clips of both
simulators). The URL sits on paulm.ist because the account's user site has that custom domain, and GitHub serves
project pages under it.

## What it shows

1. **Summary box and tiles.** The engine in float64 with both simulators converged (the tracker), the same engine in
   float32, this repo's own check of `main`, merges, the newest step, speed, upstream PRs.
2. **Results.** Groups, then steps, then categories (the tracker's), each with stacked bars for float64 and float32,
   gradient checks in both precisions, and *Check on main*: this repo's chain on the current engine for that step.
   A step row opens its categories; a category jumps to its scene cards.
3. **Scenes and clips.** One card per scene, folded by group: the clip (typical world, then the worst), verdicts,
   one-step error against MuJoCo C's own floor, contact-count mismatches, the free-run end distance, the gradient
   check per block, and the tracker's note. Filters: differ in float64, fail the gradient check, with a note, by name.
   Clips load as they scroll into view. Links `#step-N` and `#cat-<key>` open the right group.
4. **Engineering progress.** Merge by merge (`m0` to `m9`) on the same quarter of the scenes: scenes the engine runs,
   scenes matching MuJoCo C, gradient passes; a timeline of what each merge did (`AIM`, `NOTE`); speed per engine;
   the 212-scene numbers from before this repo (`EARLY`).
5. **Speed** per benchmark scene, **what main changes in the engine** (`CHANGES`), **known gaps** (`GAPS`), and the
   tracker's own notes ("About these results").

## Where the numbers come from

| input | made by | holds |
|---|---|---|
| `parity/results/<sha12>-fp1-w16[-q4]-<mode>.json` | `parity/clariden/chain.sbatch`, then `parity/summarize.py` on Clariden, then `parity/collect.py` | per step and scene: verdict, pass, gradient cosines, run times |
| `parity/results/bench-<sha12>.json` | `parity/clariden/bench.sbatch` (`parity/bench.py`), then `collect.py` | ms per control step at 256, 1,024, 4,096 worlds, float64 and float32, and MuJoCo C's time |
| `parity/report/tracker.json` | the nabla session's tracker (`nabla/report/tracker.json` on supermimic branch nablamimic-contacts), copied by `tools/sync_tracker.sh <commit>` | every scene: verdicts in float64 and float32, error against floors, contacts, free run, gradient blocks, clip info; groups, steps, categories, notes |
| clips (`vid/<scene>.f64.mp4`, `.f32.mp4`) | the nabla session's renders (`nabla/report/preview_site/vid`) | copied to `gh-pages` only, never to `main` |
| `parity/report/steps.json` | copied from the nabla session's `nabla/report/preview.py` (`STEPS`) | step titles for the progress section |
| git | the repo | merge tags, dates, and the `src/` tree of each commit |

Results attach to an engine by the git tree of `src/`, not by commit: a commit that changes only `parity/` or
`tools/` keeps its engine's results. Runs of one engine source over different step ranges join step by step; where
a step ran twice, the run with the newer scene set (parity commit) wins. Files with an extra tag in their name
(`-cans-`, `-tight4-`: scene filters and side questions) are kept in `results/` but left off the page.

## How to update it

```bash
python3 parity/collect.py --cscs <ssh wrapper for Clariden>   # this repo's new summaries and benches into parity/results/
git add parity/results && git commit -m "results: ..."
tools/sync_tracker.sh <supermimic commit>                     # the nabla session's new tracker.json
bash tools/publish_status.sh                                  # rebuild index.html, keep the clips on gh-pages
bash tools/publish_status.sh --clips <dir of clips>           # also replace vid/ (only clips tracker.json names)
```

`gh-pages` is always one commit, so clips do not pile up in history. The script starts from what `gh-pages` holds,
replaces what it is given, and force-pushes with a lease on the commit it started from: two publishes at once cannot
drop each other's part, the later one fails and is rerun. Pages rebuilds within a minute.

Text that is not computed lives in `status.py`: `CHANGES` (add a row per merged change), `AIM` and `NOTE` (one
entry per new merge tag), `GAPS`, `EARLY`. A new step's title and scenes come with the tracker; its title also
goes into `steps.json` for the progress section.

## Not on the page

Branch and consumer bookkeeping (`consumers.json`) is kept in the repo but left off the page on purpose: the page
tracks the engine, not who uses which build.
