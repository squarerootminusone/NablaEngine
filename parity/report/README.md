# The status page: how it is built

Live at https://paulm.ist/NablaEngine/ (GitHub Pages, branch `gh-pages`; `badges/*.json` beside it feed the README badges): one page that holds both this repo's own
checks of the engine and the nabla session's validation tracker (every scene with its numbers and clips of both
simulators). The URL sits on paulm.ist because the account's user site has that custom domain, and GitHub serves
project pages under it.

## What it shows (top to bottom)

1. **Title** ("Extended NablaEngine", the build time at the right) and one row of **tiles**: the merge tag on `main`,
   the last tag with a parity run (and what it covered), this repo's own check of `main`, steps, median speed.
2. Three tabs in one box. **Validation** (open by default):
   - **Results**: groups → steps → categories, float64/float32 bars, gradient checks, *Check on main*. Opening a
     category shows its scene cards (clip, verdicts, numbers, note) inline under the row.
   - **How the engine got here** (`EARLY`, `NEEDS`).

   **Performance**: **Speed** (bench results).

   **Updates**: **Engine updates on main** (`CHANGES`, newest first, one card each: Before / Now / Gradients / Note),
   **Open directions** (`OPEN`: measured value now, status, next step), **What makes training harder** (`HAZARDS`).

   **P2P settings**: our Play2Perfect port against the original and the real robot, point by point, a copy of
   `parity/report/p2p_audit.html` (ids prefixed `p2p-`, CSS scoped to the tab). Link: `#p2p`. The notes, checks and
   training results behind it are `parity/report/p2p_results.md`, linked from the tab.
3. **Find scenes**, below the tabs: every scene in one table, filters (group, float64/float32 verdict, gradient,
   difficulty, note, text), sortable; difficulty = float64 one-step error as a share of its match limit. A row opens
   its card in Validation.

Links: `#step-N`, `#cat-<key>`, `#sc-<scene>` open the rows above them; `#performance` and `#updates` open those tabs. Scrolling is always instant.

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

## What to update when

| you did | update | how |
|---|---|---|
| ran the parity chain or a bench on Clariden | tiles, Check on main, Speed | `parity/collect.py`, commit `parity/results/` |
| new tracker data (nabla session) | Results, Scenes and clips, How the engine got here | `tools/sync_tracker.sh <commit>`; new clips: `--clips DIR` |
| merged an engine change into main | `CHANGES` row (+ `NEEDS` if it opens new cases) | edit `status.py` |
| found, fixed or parked an engine problem | `OPEN` row (direction, measured value, status, next) | edit `status.py`; take the number from a run, never guess |
| opened or closed an upstream PR | `CHANGES` upstream column | edit `status.py` |
| learned what makes training through the engine harder | `HAZARDS` row (what, why, seen, what helps) | edit `status.py`; cite the run or paper |
| changed the Play2Perfect settings | P2P settings tab, p2p_results.md | in play2perfect-timing run `python3 timing/oscillation/report/build.py`, copy its `index.html` to `parity/report/p2p_audit.html` and `results.md` to `parity/report/p2p_results.md` |

Then `bash tools/publish_status.sh`. Any session may publish: the lease makes a clash fail instead of overwriting,
so just rerun. Check the page renders (headless Chrome) before publishing a layout change.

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

Text that is not computed lives in `status.py`: `CHANGES` (an entry per merged change: tag, name, applies, before, now, and grad / note where they apply), `AIM` and `NOTE` (one
entry per new merge tag), `OPEN`, `NEEDS`, `EARLY`. A new step's title and scenes come with the tracker; its title also
goes into `steps.json` for the progress section.

## Not on the page

Branch and consumer bookkeeping (`consumers.json`) is kept in the repo but left off the page on purpose: the page
tracks the engine, not who uses which build.
