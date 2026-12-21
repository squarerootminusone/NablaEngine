# ∇Mimic on upstream NablaEngine and on this fork

∇Mimic ([sailab-ai/NablaMimic](https://github.com/sailab-ai/NablaMimic), arXiv 2610.41654) trains one G1 policy that
tracks a motion library from exact simulator gradients. Since 0.3.1 it runs on ∇PO
([sailab-ai/NablaPO](https://github.com/sailab-ai/NablaPO)); this benchmark runs ∇PO 0.1.1 (e5ff5c1) unchanged with two
engines:

- **upstream**: NablaEngine 1.0.5, the release ∇PO pins (sailab-ai/NablaEngine at 906577d: 1.0.5 plus Metal / MLX and
  README commits);
- **fork**: this repository's `main` (the engine tree of the commit named in the results).

Motion sets: the two SuperMimic evaluates on, retargeted to the G1 by their publishers.

- **LAFAN1**: the 40 G1 CSVs of `lvhaidong/LAFAN1_Retargeting_Dataset` at ∇PO's pinned revision
  (`scripts/download_lafan1.sh`, checked by sha256); training config `configs/lafan1_tracking.toml` (∇Mimic's
  published recipe).
- **BONES-SEED**: SuperMimic's filtered training set (129,418 motions, raw root height) from the gated
  `bones-studio/seed` release, converted by ∇PO (`scripts/download_bones_seed.sh`, checked against the counts and
  hashes of the reported library); training config `configs/bones_seed_tracking.toml`.

Both engines read the same files; the summary checks the library hash each run records.

## What is measured

One Clariden node, one GH200 per arm: upstream × LAFAN1, fork × LAFAN1, upstream × BONES-SEED, fork × BONES-SEED, the
same seed (0) and configs, float32, each engine at its defaults (no engine switches).

- **Training**: a fixed training-time budget (LAFAN1 9 minutes, BONES-SEED 15 minutes; ∇PO's trainer stops the clock
  during evaluation). Seconds per update and environment steps per second come from the run's own log (median after
  update 20).
- **Tracking quality**: ∇PO's evaluation inside training, in MuJoCo Warp with each clip played once from its first
  frame by the deterministic actor (the evaluator is the same for both engines): `lafan1_nominal_origin` (all 40 clips,
  the protocol of ∇Mimic's reported returns) every 500 updates; `bones_seed_subset4096` (a fixed random sample of 4096
  motions of the BONES-SEED benchmark protocol, `bones_seed_subset4096.toml`) every 1000 updates. Reported: the
  normalised return and failed clips at the end, and the training time to fixed returns (LAFAN1: 0.721, 0.866 and
  0.890, the levels of ∇Mimic's README; BONES-SEED subset: 0.80, 0.85, 0.90).
- **Engine only** (`bench_g1.py`): ∇PO's tracking G1 built as its training builds it, a 32-step window (one 20 ms
  control step per call) from LAFAN1 reference states, forward and with its gradient, at 2048 and 8192 worlds.

Files: `clariden/mimic.sbatch` (the job), `clariden/arm.sh` (one arm), `clariden/env.sh` (the environment and its
inputs), `bench_g1.py`, `bones_seed_subset4096.toml` (copied into ∇PO's `configs/eval/`), `summarize.py`,
`results/` (one JSON per job).

## Results

Job 4253521, 21 Dec 2026, Clariden (CSCS), one GH200 120GB per run, all four runs on one node at once. Engines:
upstream 906577d (reports 1.0.5), this fork e9aafa1 (reports 1.0.5+m28). Raw numbers: `results/clariden_gh200.json`.

Training, seed 0 (Clariden GH200):

| Motions, budget | Engine | Seconds per update | Env steps/s | Updates | Return at end | Failed clips at end | Target return reached at |
|---|---|---|---|---|---|---|---|
| LAFAN1, 9 min | upstream | 0.247 | 0.53 M | 2,088 | 0.889 | 0 of 40 | 0.866: update 1,000 (4.3 min) |
| LAFAN1, 9 min | fork | 0.255 | 0.51 M | 1,974 | 0.887 | 0 of 40 | 0.866: update 1,500 (6.9 min) |
| BONES-SEED, 15 min | upstream | 0.211 | 0.31 M | 3,591 | 0.954 | 0 of 4,096 | 0.95: update 3,000 (12.7 min) |
| BONES-SEED, 15 min | fork | 0.215 | 0.31 M | 4,119 | 0.957 | 0 of 4,096 | 0.95: update 3,000 (10.8 min) |

Return at the same update (Clariden GH200):

| Motions | Engine | 500 | 1,000 | 1,500 | 2,000 | 3,000 |
|---|---|---|---|---|---|---|
| LAFAN1 | upstream | 0.807 | 0.869 | 0.878 | 0.887 | |
| LAFAN1 | fork | 0.827 | 0.862 | 0.877 | | |
| BONES-SEED (4,096 motions) | upstream | | 0.931 | 0.945 | | 0.952 |
| BONES-SEED (4,096 motions) | fork | | 0.930 | 0.946 | | 0.952 |

Engine alone, million steps per second (Clariden GH200):

| Worlds | Forward, upstream | Forward, fork | With gradient, upstream | With gradient, fork |
|---|---|---|---|---|
| 2,048 | 1.98 | 1.98 | 1.31 | 1.19 |
| 8,192 | 2.54 | 2.55 | 1.47 | 1.35 |

- Both engines ran every part; nothing failed on either. Upstream 1.0.5 builds with the uenv's nvcc 12.9 and GCC 14.
  Each pair of runs recorded the same motion library (40 LAFAN1 clips; 129,418 BONES-SEED motions).
- Forward speed is the same. The fork's gradient on this G1 is 8 to 9% slower, which shows in training as updates 2 to
  3% longer.
- Tracking quality is the same within what one seed can tell. At equal updates the returns differ by at most 0.02,
  and both runs of each set end with no failed clips. Both LAFAN1 runs cross 0.866 between updates 1,000 and 1,500:
  upstream's evaluation at 1,000 landed just above it and the fork's just below, so 4.3 against 6.9 minutes reflects the
  500-update evaluation grid, not the engine. ∇Mimic's README gives 0.866 at 4.4 minutes on an RTX PRO 6000.
- The BONES-SEED update counts are not an engine difference. Between updates 2,000 and 3,000 the upstream run lost about
  two minutes between updates (0.30 to 0.41 s of wall clock per update while the timed update stayed at 0.211 s), on
  the host side.
- BONES-SEED target levels: 0.80 and 0.90 were set before the run, and both engines passed them at the first
  evaluation; 0.95 was added afterwards. Evaluation took about 55 s per LAFAN1 pass and 130 s per BONES-SEED pass,
  outside the training clock.
