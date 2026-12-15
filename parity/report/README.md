# The status page: how it is built

Live at https://paulm.ist/NablaEngine/ (GitHub Pages, branch `gh-pages`). Under `validation/` the same branch holds
the nabla session's validation tracker (its `nabla/report/preview.py` site: every scene with clips of both
simulators, per-step notes); each step row here links to `validation/#step-N`. The URL sits on paulm.ist because the
account's user site has that custom domain, and GitHub serves project pages under it.

## What it shows

1. **Summary box and tiles.** How many scenes on `main` match MuJoCo C, are within its own tolerances or differ; gradient
   check passes; number of steps; engine changes on top of upstream; median speed; scenes made worse by a merge.
2. **Engineering progress.** One chart and one timeline over the merge tags `m0` to `m9`:
   - *Cases*: scenes the engine runs at all; *accuracy*: scenes matching MuJoCo C and passing the gradient check.
     All three are counted on the same quarter of the scenes (every 4th scene of steps 1 to 31, 119 scenes), the
     only set that ran on every merge.
   - The timeline says what each merge was for (`AIM`), which scenes it made run, pass or fail, and what it did
     outside that sample (`NOTE`).
   - *Speed*: median worlds per second against one MuJoCo C core, per benchmarked engine (`m0`, `m5`, `m9` so far).
   - *Before this repo*: the 212-scene numbers from the NablaMimic PRs (`EARLY`).
3. **Results by step.** One row per step, with stacked bars for both checks; a click opens its scenes, each with
   its verdict pill, gradient result and run time. For each step the page takes the newest run on main's
   first-parent history and names the merge tag that engine is (column *Engine*).
4. **Speed.** Bars per benchmark scene, float64 and float32, plus every world count in a fold-out table.
5. **What main changes in the engine** (`CHANGES`) and **known gaps** (`GAPS`).

## Where the numbers come from

| input | made by | holds |
|---|---|---|
| `parity/results/<sha12>-fp1-w16[-q4]-<mode>.json` | `parity/clariden/chain.sbatch`, then `parity/summarize.py` on Clariden, then `parity/collect.py` | per step and scene: verdict, pass, gradient cosines, run times |
| `parity/results/bench-<sha12>.json` | `parity/clariden/bench.sbatch` (`parity/bench.py`), then `collect.py` | ms per control step at 256, 1,024, 4,096 worlds, float64 and float32, and MuJoCo C's time |
| `parity/report/steps.json` | copied from the nabla session's `nabla/report/preview.py` (`STEPS`) | step titles and descriptions |
| git | the repo | merge tags, dates, and the `src/` tree of each commit |

Results attach to an engine by the git tree of `src/`, not by commit: a commit that changes only `parity/` or
`tools/` keeps its engine's results. Runs of one engine source over different step ranges join step by step; where
a step ran twice, the run with the newer scene set (parity commit) wins. Files with an extra tag in their name
(`-cans-`, `-tight4-`: scene filters and side questions) are kept in `results/` but left off the page.

## How to update it

```bash
python3 parity/collect.py --cscs <ssh wrapper for Clariden>   # copy new summaries and benches into parity/results/
git add parity/results && git commit -m "results: ..."
bash tools/publish_status.sh                                  # rebuild index.html, keep validation/
bash tools/publish_status.sh --validation <built tracker dir>  # also replace validation/
bash tools/publish_status.sh --validation <dir> --no-status    # only validation/ (what the nabla session runs)
```

`gh-pages` is always one commit, so clips do not pile up in history. The script starts from what `gh-pages` holds,
replaces only the parts it is given, and force-pushes with a lease on the commit it started from: two publishes at
once cannot drop each other's part, the later one fails and is rerun. Pages rebuilds within a minute.

Text that is not computed lives in `status.py`: `CHANGES` (add a row per merged change), `AIM` and `NOTE` (one
entry per new merge tag), `GAPS`, `EARLY`, `CLIPS` (the link to `validation/`). A new step needs its
title in `steps.json`.

## Not on the page

Branch and consumer bookkeeping (`consumers.json`) is kept in the repo but left off the page on purpose: the page
tracks the engine, not who uses which build.
