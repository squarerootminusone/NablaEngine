# Working on this engine

This is the single home of our NablaEngine: upstream `sailab-ai/NablaEngine` plus our changes as commits. Consumer
repos (supermimic `nabla/`, play2perfect `bptt/`, wmsim, ...) do not keep engine patch files; they pin a commit
of this repo.

## Branches

- `main`: Extended NablaEngine (`m0`, `m1`, ... merge tags; see `CHANGELOG.md`).
- `feat/<name>`: one change per branch, off `main`. Merged into `main` once the parity chain (`parity/`) shows no
  scene getting worse in float64.
- `legacy/*` (tags): frozen historical snapshots for reproducing earlier experiments (`legacy/p2p-repro`,
  `legacy/p2p`, `legacy/p2p-anchor`, `legacy/p2p-objects`).

e1ec350 is 1.0.5 plus six upstream commits, not an older engine.

## Rules

1. Never edit a deployed engine checkout by hand. Make a branch here, commit, push, and build by SHA.
2. Pin a full commit SHA in env scripts, not a branch name. Build with `tools/build_ref.sh SHA DEST`.
3. The kernel cache key covers the final generated source (`compiler._build`), so engine commits can share a
   `DK_CACHE_DIR`. A separate one per commit still keeps old libraries easy to delete.
4. Log `nablaengine.engine_commit()` and the build's knobs into each run's directory: `jax_ffi.init()` returns them
   as `info["config"]` (`torch_ffi.build()` writes them into the artifact's JSON).
5. Always set `DK_FP64` explicitly. On `main` an unset `DK_FP64` means float32. On `legacy/p2p`, `legacy/p2p-anchor`
   and `legacy/p2p-objects` (nabla-objects patch 0009) unset means float64. `legacy/p2p-repro` has no float64 build at
   all.
6. Changed something in the engine for your project? Push it as `feat/<name>`, run parity, and ask for the merge.
   Don't leave it as a patch file in your repo.
7. New optional kernel code goes into the kernel text under `#if FEAT_<NAME>`, switched on with
   `_patch.feature(src, NAME)`. Code generated for the model goes into a `// @slot <name>` line with
   `_patch.slot`. Don't add search-and-replace edits (`_patch.sub`). The older features still use them and are
   being moved over; `surrogate` and `chol_blk` show the pattern.
8. A refactor that should not change any build: run `python scripts/source_check.py origin/main HEAD` on a machine
   with a few cores. It preprocesses every build case whose text changed, and the code the compiler sees must be
   byte-identical.

## Physics flags that change results

Every `DK_*` variable the engine reads is listed in `docs/configuration.md` and `nablaengine.config.KNOBS`
(CI: `scripts/check_knobs.py`). A new knob goes into both.


`DK_FP64`, `DK_CCD_DOUBLE`, `DK_FOREST_FREE_GYRO` (needed on sm_90, GH200), `DK_FOREST_CCD_COOP`, `DK_FOREST_CHOL_WIDE`,
`DK_HSCALE` (`legacy/p2p*`), `DK_ANCHOR` (`legacy/p2p-anchor`). Record them with the commit.

## Terrain traps

- `Terrain.from_model` (`src/nablaengine/terrain.py`) takes every static world box as a terrain element as well. A
  world-box table that is also an ordinary geom then collides twice; empty `t.boxes` if the boxes are geoms already.
- Terrain contacts come in the engine model's compiled floor-pair order. MuJoCo sorts pairs by body, so this is not
  the MJCF order; match contacts by geom ids, not by position in the list.

## Mirrors

If running on an offline cluster without GitHub access, point `NABLAENGINE_MIRROR` at a local bare clone when running
`tools/build_ref.sh`.
