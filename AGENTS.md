# NablaEngine Agent Guide

## Fast Local Verification (Don't Wait on GitHub CI)

**Run `tools/check.py` before every commit**; it takes about 10 s, removes unused and repeated imports itself, and must end with `all ok`. Commit what it changed. CI runs the same script with `--check` and fails on anything left. Use `.venv/bin/python` (create it once if missing: `python3 -m venv .venv && .venv/bin/pip install mujoco==3.17.0 numpy pyflakes`):

```bash
# 1. Before every commit: imports (fixed in place), undefined names, knobs, every module imports, engine unit checks
.venv/bin/python tools/check.py

# 2. When generated code may have changed: source_matrix diff across all CPU cores (~1-2 min full, ~25 s --quick)
PYTHONHASHSEED=0 .venv/bin/python scripts/codegen/source_matrix.py run --src src --jobs 0 --out /tmp/sm_head.json
# Compare against a cached base snapshot of main (regenerate only when main moves):
#   git worktree add /tmp/ne_base main
#   PYTHONHASHSEED=0 .venv/bin/python scripts/codegen/source_matrix.py run --src /tmp/ne_base/src --jobs 0 --out /tmp/sm_base.json
#   .venv/bin/python scripts/codegen/source_matrix.py compare /tmp/sm_base.json /tmp/sm_head.json --diff-out /tmp/sm_diff.json --pp-clears
# If #if FEAT_* changes only raw text, prove identical preprocessed CUDA with:
#   .venv/bin/python scripts/codegen/source_matrix.py pp --src /tmp/ne_base/src --cases /tmp/sm_diff.json --out /tmp/pp_base.json
#   .venv/bin/python scripts/codegen/source_matrix.py pp --src src --cases /tmp/sm_diff.json --out /tmp/pp_head.json
#   .venv/bin/python scripts/codegen/source_matrix.py compare-pp /tmp/pp_base.json /tmp/pp_head.json
```

Once local verification passes (plus GPU parity whenever generated CUDA semantics change — include `scripts/api/jax_ffi_check.py` on any FFI or codegen PR), update `CHANGELOG.md` (under `## Unreleased`) for any notable feature, bug fix, perf change, or tooling refactor, then merge directly to `main` and let GitHub CI confirm asynchronously rather than blocking between iterations.

Before work on speed, read `PERFORMANCE.md` (engine CUDA/FFI), plus sibling `NablaPO/PERFORMANCE.md` (JAX/XLA/learner) and `SuperPlay/PERFORMANCE.md` (E2E/physics presets). Add what you measured, also when an idea failed, and keep durable perf knowledge in git (`PERFORMANCE.md`) rather than harness-private memory (e.g. `~/.claude/.../memory/`).

## Worktrees & Branch Lifecycle

- Keep the primary checkout (`NablaEngine`) clean on `main` (synced with `origin/main`). Run parallel agent threads in isolated worktrees under `../_wt/NablaEngine/<task>` rather than flat beside primary repos, and never create long-lived out-of-tree forks.
- Close the loop at the end of a thread:
  - Merged to `main` → `git worktree remove` + delete the local branch immediately.
  - Paused / abandoned → `git push origin <branch>` (so nothing is lost), then `git worktree remove` so disk holds only live threads.

## Code Layout Conventions

- **Imports**: import a name from the file that defines it, or from a folder whose `__init__.py` lists it (the folder's import file). Not through another file that only imports it: `tools/check.py` reports that as a `detour`. Keep a deliberate re-export or a side-effect import with `# noqa: F401 (why)`.
- **CUDA `.cuh` headers are co-located beside their owning `.py` modules** (no central `cuda_src/` folder). Load them via `from nablaengine.codegen.text import cuh as _cuh; _cu = _cuh.here(__file__)`.
- **Prefer `#if FEAT_*` blocks in `.cuh` files** over anchor-based `_patch.sub` / `.replace()` string patching.
- **Externalized binary assets** (`assets.sha256`, ~51 MB) live in the private HuggingFace dataset `squarerootminusone/NablaEngine-assets` and resolve lazily via `nablaengine.data.assets` (`$DK_ASSETS_DIR` → `$SCRATCH/nablaengine-assets` → `~/.cache/nablaengine/assets` → HF). Keep tiny XMLs/MJBs/STLs needed by `source_matrix.py` in Git so offline CI stays green.
- **Single engine (forest) & JAX-only**: the legacy `g1_engine/` (`DK_ENGINE=tree`) and PyTorch mirror (`torch_ffi`) have been removed. Keep cluster-specific Slurm/uenv scripts and one-off sweep manifests out of this repo.
- **Do NOT commit clutter or generated artifacts**:
  - No one-off diagnostic, probe, or throwaway experiment scripts in `tools/`, `scripts/`, or `parity/` (run ad-hoc investigations from `/tmp` or local scratch, and fold durable checks into `scripts/` or `parity/hoi/{validate,gradcheck,contacts_check}.py`).
  - No raw benchmark/eval dumps, job logs (`*.out`, `*.jsonl`), or unreferenced binary `.npz` dumps.
  - No duplicated `tools/build_codebase_timeline.py`: configure milestones in `docs/timeline.json`; GitHub Actions pulls the shared builder from `squarerootminusone/squarerootminusone.github.io` and updates `codebase_timeline.html` at the repo root.
