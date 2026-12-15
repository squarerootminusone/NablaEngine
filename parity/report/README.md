# The status page: how it is built

Live at https://paulm.ist/NablaEngine/ (GitHub Pages, branch `gh-pages`): one page that holds both this repo's own
checks of the engine and the nabla session's validation tracker (every scene with its numbers and clips of both
simulators). The URL sits on paulm.ist because the account's user site has that custom domain, and GitHub serves
project pages under it.

## What it shows (top to bottom)

1. **Title and tiles**: this repo's own check of `main` (scenes matching, gradient passes, steps), engine changes on
   top of upstream, median speed, scenes made worse by a merge.
2. **Open directions** (`OPEN`): a table, one row per open engine problem: measured value now, status, next step.
   Counts in it come from `tracker.json`.
3. **Results**: groups, then steps, then categories, with float64 and float32 bars, gradient checks and *Check on
   main*. A group opens its steps, a step its categories, a category jumps to its scene cards.
4. **Scenes and clips**: one card per scene (clip, verdicts, numbers, note), with filters. `#step-N` and
   `#cat-<key>` links open the right group.
5. **How the engine got here** (`EARLY`, `NEEDS`), **Speed**, **What main changes in the engine** (`CHANGES`), and
   the tracker's notes.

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

Text that is not computed lives in `status.py`: `CHANGES` (add a row per merged change), `AIM` and `NOTE` (one
entry per new merge tag), `OPEN`, `NEEDS`, `EARLY`. A new step's title and scenes come with the tracker; its title also
goes into `steps.json` for the progress section.

## Not on the page

Branch and consumer bookkeeping (`consumers.json`) is kept in the repo but left off the page on purpose: the page
tracks the engine, not who uses which build.
