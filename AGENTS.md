# NablaEngine Agent Guide

## Fast Local Verification (Don't Wait on GitHub CI)

GitHub Actions `Source matrix` runs 12,856 cases across cloud runners. **Verify locally first** using `.venv/bin/python` (create it once if missing: `python3 -m venv .venv && .venv/bin/pip install mujoco==3.17.0 numpy pyflakes`):

```bash
# 1. Knobs + pyflakes + engine unit checks (~4 s)
.venv/bin/python scripts/codegen/check_knobs.py
.venv/bin/python -m pyflakes src | grep "undefined name" && exit 1 || true
DK_ARCH=sm_86 PYTHONPATH=src .venv/bin/python scripts/engine/engines_check.py --sections routing,switch,forest,text

# 2. Fast local source_matrix diff across all CPU cores (~1-2 min full, ~25 s --quick)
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

Once local verification passes (plus GPU parity on Clariden/Lyra whenever generated CUDA semantics change), update `CHANGELOG.md` (under `## Unreleased`) for any notable feature, bug fix, perf change, or tooling refactor, then merge directly to `main` and let GitHub CI confirm asynchronously rather than blocking between iterations.

## Code Layout Conventions

- **CUDA `.cuh` headers are co-located beside their owning `.py` modules** (no central `cuda_src/` folder). Load them via `from nablaengine.codegen.text import cuh as _cuh; _cu = _cuh.here(__file__)`.
- **Prefer `#if FEAT_*` blocks in `.cuh` files** over anchor-based `_patch.sub` / `.replace()` string patching.
- **Externalized binary assets** (`assets.sha256`, ~51 MB) live in the private HuggingFace dataset `squarerootminusone/NablaEngine-assets` and resolve lazily via `nablaengine.data.assets` (`$DK_ASSETS_DIR` → `$SCRATCH/nablaengine-assets` → `~/.cache/nablaengine/assets` → HF). Keep tiny XMLs/MJBs/STLs needed by `source_matrix.py` in Git so offline CI stays green.
- **Single engine (forest) & JAX-only**: the legacy `g1_engine/` (`DK_ENGINE=tree`) and PyTorch mirror (`torch_ffi`) have been removed. Keep cluster-specific Slurm/uenv scripts and one-off sweep manifests out of this repo.
- **Do NOT commit clutter or generated artifacts**:
  - No one-off diagnostic, probe, or throwaway experiment scripts in `tools/`, `scripts/`, or `parity/` (run ad-hoc investigations from `/tmp` or local scratch, and fold durable checks into `scripts/` or `parity/hoi/{validate,gradcheck,contacts_check}.py`).
  - No raw benchmark/eval dumps, job logs (`*.out`, `*.jsonl`), or unreferenced binary `.npz` dumps.
  - No duplicated `tools/build_codebase_timeline.py`: configure milestones in `docs/timeline.json`; GitHub Actions pulls the shared builder from `squarerootminusone/squarerootminusone.github.io` and updates `codebase_timeline.html` at the repo root.
