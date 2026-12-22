# Speed against other differentiable simulators

NablaEngine against MJX, MuJoCo Warp, Genesis and Newton on one scene, measured on Clariden (CSCS): one GH200 per
simulator, the four of them side by side on one node, each process on the 72 cores of its GPU's Grace CPU. A second
job added DiffMJX and JaxSim on the GPUs and MuJoCo C with finite-difference gradients on all 288 cores of the node's
four Grace CPUs; Rewarped was tried on a login node and left out (below). A third job ran MuJoCo Warp with the
backward passes of two pull requests, with a gradient check against MuJoCo C; a later job ran MuJoCo Warp as ∇PO
trains through it (last two sections).
The README chart (`docs/assets/readme/speed-*.svg`) comes from `tools/readme_charts.py`; the numbers are in
`results/clariden_gh200.json` (made by `summarize.py` from the raw lines in `results/*.jsonl`).

## Scene and work

`p2p_sharpa_iiwa.xml` is Play2Perfect's default training scene (`configs/p2p_tools.toml` of the port, written by
`make_scene.py`): the Sharpa hand on a KUKA iiwa 14 over a table, one tool, every collision shape a box, capsule or
sphere, no mesh files. 37 qpos, 36 dofs, 30 position servos, a 6.67 ms step, implicitfast, Newton solver with 10
iterations and 20 line-search iterations, pyramidal friction cone. The same file goes to every simulator.

`states.npz` holds 128 grasp states, rolled out with MuJoCo C: the palm comes down over the tool and the fingers close
on it at random strengths (10.5 contacts on average, 4 to 16). World i starts from state i mod 128. Each step every
finger servo gets its grasp target plus noise of 1% of its range; the arm holds its targets.

A step is one physics step of one world. Forward: a 16-step rollout. Forward + backward: the same rollout and the
gradient of a scalar loss (the tool's height plus 1e-3 times the squared velocities at the end) with respect to all
16 × 30 controls of every world. Both are timed after compilation: the median of at least 10 calls and 5 s (MuJoCo
C: 3 calls and 5 s). All in float32 but MuJoCo C, which runs float64 only.

## How each simulator runs

- NablaEngine (main, m30, job 4259048): `jax_ffi.step` once per step in a `lax.scan`, the gradient through its own
  adjoint. The MJCF goes through `nablaengine.envs.convert.to_engine` (the arm's base and the hand on link 7 fused, the
  contype / conaffinity contacts written as pairs). Play2Perfect's opt-in speed switches are on (`DK_FFI_CMDBUF
  DK_IW_HOIST DK_CY_POOL DK_CCD_NT=2 DK_DEFER_CYL DK_FOREST_CHOL_WIDE DK_DEFER_BOX DK_CONTACT_ROLL=3 DK_RF_DIV_OOL
  DK_ADJ_GEOM_POOL`). With only `DK_ADJ_GEOM_POOL=1` added to m28's switches (bitwise equal `0.000e+00` on 16-world
  gradcheck): forward 2.29 / 2.99 M steps/s and exact gradient (`clamp_kv=1`) 1.55 / 2.07 M steps/s at 1,024 / 4,096
  worlds (`results/m30_agp_4259048.jsonl`).
- MJX (MuJoCo 4.2, JAX 0.12.1): vmapped `mjx.step` in a `lax.scan`, `jax.value_and_grad`. MJX's solver loop is a
  `lax.while_loop`, which reverse mode cannot go through, so the gradient runs it as MJX's own scan-based loop (the one
  its line search uses) with the same 10-iteration cap, and rematerializes each step. Matmuls in full float32
  (`jax_default_matmul_precision="highest"`); the GPU default (TF32) is 14% faster at 1,024 worlds.
- MuJoCo Warp 4.2 (Warp 1.20.1): the 16 steps captured in one CUDA graph. No gradient: its kernels are built without
  adjoints, and its differentiability API refuses `step` on a `wp.Tape` ("Differentiation of 'step' is not supported").
- Genesis 1.7 (PyTorch 2.11, CUDA 12.8): `scene.step` per step with `control_dofs_position`, the gradient through
  `scene.backward`. Genesis reads the MJCF's servos but not its explicit contact pairs (it collides by contype /
  conaffinity) nor the fixed tendon of the inert pad joint. It differentiates only its approximate_implicitfast
  integrator, so the gradient runs use it; the forward runs implicitfast (approximate: 6% faster at 4,096 worlds).
- Newton 1.9: SolverFeatherstone with its differentiable collision pipeline, the gradient by `wp.Tape`. Its penalty
  contacts did not hold the scene: at 8 and at 32 substeps per step the tool falls through the table and the state goes
  non-finite in every world, so its times are in the JSON but not in the chart.
- Brax 0.14.2 installs, but its generalized pipeline accepts only Euler integration and impratio 1 (its MJCF loader
  raises otherwise), so it cannot load the scene as it is; its MJX pipeline is MJX.
- MuJoCo C 4.2 on the node's CPUs (`bench_mjc_fd.py`): 288 worker processes, one `MjData` each, the worlds split
  evenly over them (rollout-style pooling), run after the GPU runs so that it had the whole node. The gradient: at every
  step `mjd_transitionFD` (forward differences, eps 1e-6: the one-step Jacobians of the state and the controls), then
  the chain rule backwards. In float64, as MuJoCo C has no float32 build. Two of the 4,096 worlds (states 16 and 40
  with their control noise) hit MuJoCo's bad-acceleration reset at steps 13 and 15 in MuJoCo C itself; their
  finite-difference gradients are huge, as the reset is inside the derivative.
- DiffMJX (Paulus et al., ICLR 2026, [martius-lab/diffmjx](https://github.com/martius-lab/diffmjx); `bench_diffmjx.py`):
  its MJX fork (martius-lab/mujoco@diffmjx, MuJoCo 3.3.1, JAX 0.9.0.1) in its own environment, with Contacts From
  Distance on: `cfd_solimp` (0, 0.01, 0.1, 1, 2) as in its billiard configuration, so pairs within 10 cm get
  constraint rows that only the derivative sees. Vmapped `mjx.step` in a `lax.scan`; for the gradient, its solver loops
  as scans (its `scan_loop` option) and each step rematerialized; full float32 matmuls. Its adaptive integration
  (`DIFFMJX_ADAPTIVE=1`: mjx_diffrax, Tsit5 with a PID step controller, rtol = atol = 1e-4 in float32, one solve over
  the 16 steps) returned nothing within the job's 7 minutes per run, forward or gradient, at 1,024 or 4,096 worlds; nor
  did the fixed-step gradient at 4,096 worlds (at 1,024 its first call took 324 s, mostly compilation).
- JaxSim 0.10.0 (JAX 0.12.1; `bench_jaxsim.py`) reads URDF or SDF only, so `make_sdf.py` writes the arm and the hand
  as SDF (its URDF path needs Gazebo's converter). It differs from MuJoCo in ways that make it a rough match at best:
  no joint armature (added to the link inertias instead); contacts only between collision points and its flat terrain
  (the hand's box corners and points sampled on its spheres against a plane at the table top, capsules as two spheres;
  no tool, so no hand–tool contact); relaxed-rigid contacts (a regularized rigid model solved by L-BFGS) with MuJoCo's
  time constant and impedance; no servos (MuJoCo's servo law applied as torques each step, plus the gravity torques
  MuJoCo compensates); explicit integrators only (semi-implicit Euler here). At 1,024 worlds the forward ran at
  610 steps/s and went non-finite in every world. The wrist servo alone explains that: its kv·dt/M is about 20, ten
  times the stability limit of an explicit step, and MuJoCo integrates it implicitly. The gradient asked for 95 GB at
  1,024 worlds with 8 points per sphere, and with JaxSim's default of 50 the forward alone asked for 90 GB; the
  4,096-world runs with 8 points did not start before the job ended. Not in the chart.
- Rewarped 1.3.3 (Xing et al., ICLR 2025; `bench_rewarped.py`) is built on warp.sim, which later Warp removed: it
  runs on warp-lang 1.3.3 and installs on aarch64 only with `--no-deps` (its pinned usd-core 24.5 has no wheel for
  aarch64 and Python 3.12; USD only renders). Its patched MJCF importer loads the scene (33 bodies, 50 shapes;
  `floating=None` keeps the tool's free joint) but no actuators, so the servos become joint-target drives with
  MuJoCo's gains. With the settings of Rewarped's own Allegro hand task (Featherstone, 32 substeps per step, penalty
  contacts with ke 500), the state goes non-finite within the 16 steps, also without contacts, at 128 substeps, and
  from MuJoCo's reference pose at rest: the articulation as imported is not stable. Checked on 2 worlds on a login
  node and left out of the job.

## Results (Clariden, GH200 node, million steps per second)

Float32 on one GH200 per simulator; MuJoCo C in float64 on the node's 288 Grace cores.

| | forward, 1,024 | forward, 4,096 | gradient, 1,024 | gradient, 4,096 | GPU memory, gradient 4,096 |
|---|---|---|---|---|---|
| NablaEngine m30 (`clamp_kv=1`; `m30_4259048.jsonl`) | 2.68 | 4.22 | 1.70 | 2.59 | 1.8 GB |
| NablaEngine m28 (`clamp_kv=0`; `clamp_kv=1` below) | 2.30 | 3.01 | 1.39 | 1.41 | 1.8 GB |
| MuJoCo Warp | 1.18 | 2.28 | none | none | (forward: 1.3 GB) |
| MuJoCo Warp #1535 (pull request) | 0.90 | 1.92 | 0.34 | 0.75 | 3.0 GB |
| MuJoCo Warp, ∇PO 0.1.1's patched tree | 0.43 | 0.90 | refuses the scene's tendon (below) | | |
| MuJoCo C, finite differences | 0.51 | 1.58 | 0.061 | 0.073 | none (CPU) |
| Genesis | 0.37 | 0.96 | 0.0088 | 0.031 | 26.7 GB |
| MJX | 0.078 | 0.104 | 0.014 | 0.018 | 69.0 GB |
| DiffMJX, fixed step | 0.022 | 0.028 | 0.0084 | over 7 minutes | (1,024 worlds: 26.7 GB) |

Time to the first result in a new process, warm caches, 4,096 worlds: NablaEngine 2.0 s, MuJoCo Warp 1.1 s, Genesis
3.8 s (gradient 9.1 s), MJX 19.8 s (gradient 69.6 s). With empty caches: NablaEngine 16 s (the kernel build, once per
scene), MuJoCo Warp 24 s, MJX 18 s (gradient 56 s), Genesis 69 s (gradient 109 s). DiffMJX, empty caches: 72 s
forward at 1,024 worlds, 76 s at 4,096, 324 s for the gradient at 1,024. MuJoCo C compiles nothing: 0.4 s forward and
1.2 s gradient at 4,096 worlds, starting the 288 processes included.

Plausibility, the share of worlds whose tool moved more than 1 cm in the 16 steps, at 4,096 worlds: MuJoCo C 0.6%
(0.7% at 1,024), NablaEngine 0%, MuJoCo Warp 0% (with #1535 too), Genesis 0.02%, MJX 3.4%, DiffMJX 3.9%.

## Running it

`clariden/diffsim.sbatch` (debug partition, one node, about 5 minutes) with `PLAN=smoke` or `PLAN=full`, then
`clariden/diffsim_extra.sbatch` for DiffMJX, JaxSim and MuJoCo C (about 17 minutes, most of it DiffMJX compiling and
its adaptive runs reaching the 7-minute limit; it needs DiffMJX's environment from its `uv.lock`, `$DMJX`, and
`venv-jaxsim` with `jaxsim`). Rewarped's check: `bench_rewarped.py` with `--worlds 2` in `venv-rw` (warp-lang 1.3.3,
`rewarped` with `--no-deps`, trimesh, pycollada, mujoco), plain and with `REWARPED_NO_CONTACT=1` or
`REWARPED_SUBSTEPS=128`. The first job expects
`$SCRATCH/diffsim-bench-20261221` with this folder in `code/`, the venvs `venv-dsim` (`jax[cuda12] mujoco mujoco-mjx
mujoco-warp warp-lang newton brax`) and `venv-gs` (`torch` from the cu128 index, `genesis-world`), and the engine
checkout from `tools/build_ref.sh`. Results are from jobs 4248630 (full), 4248588 and 4248610 (smoke; their first
processes met empty caches, for the cold start times; the first smoke ran on an earlier set of start states), and
4249010 (DiffMJX, JaxSim, MuJoCo C; JaxSim's 8-point rerun ran as an extra step in that job, and the runs that hit the
time limit are added from its log).

## Upstream NablaEngine 1.0.5

`clariden/upstream.sbatch` (job 4253108) runs upstream's 1.0.5 (sailab-ai main 906577d) and this fork (m28, with the
Play2Perfect speed switches) side by side at 1,024 worlds, both built from cold caches with the uenv's nvcc (CUDA
12.9). Upstream needs no engine change, only a shim in the script: its warm start is one word per dof
(`warm_words()` is the fork's). Clariden GH200, million steps/s, forward / with gradient: upstream 2.06 / 1.00,
this fork 2.31 / 1.40 (1.12x / 1.40x). Final qpos after 16 steps agree to a median of 7e-9 and a p99 of 8e-6
(max 0.025, where the fork's capsule-box and convex contacts follow MuJoCo C); no tool moved more than 1 cm in either.
Results: `results/upstream_4253108.jsonl`.

## MuJoCo Warp with a backward pass: pull requests #1535 and #1423

`bench_mjwarp_pr.py` runs MuJoCo Warp from the head of a pull request on google-deepmind/mujoco_warp, each in its own
venv with the Warp and MuJoCo of its `uv.lock` (the nearest releases):

- #1535, "hybrid analytic differentiability" (open; etaoxing/mujoco_warp `adjoint` at 87e99b4, Warp 1.20.0,
  MuJoCo 4.2.0): an analytic backward per step (implicit differentiation of the Newton solve, autodiff and hand-written
  adjoints), recorded on a `wp.Tape` with `mjw.step(m, d, d_out, bc=bc)`. The gradient is checkpointed as in the
  PR's own rollouts: the forward keeps each step's state, then each step is run again on a tape and taken back, last
  first; the forward and the one-step backward are CUDA graphs. It accepts the scene as it is, pyramidal cone included.
- #1423, "differentiable stepping" (closed unmerged; johnnynunez/mujoco_warp `feature/differentiability` at eeac6f2,
  Warp 1.14.0, MuJoCo 3.10.0): Warp's autodiff with backward kernels compiled in (`mjw.make_diff_data`), the 16 steps
  on one tape, as in its multi-step tests. Under the tape the first step's accelerations are already non-finite in
  every world once contacts are on (finite without the tape, and finite under it with contacts disabled); its
  differentiable contact geometry covers plane, sphere and capsule pairs, and this scene's contacts are mostly boxes.
  Its forward runs (0.60 M steps/s at 1,024 worlds, 1.47 M at 4,096); its gradient is NaN, takes 42 GB at 1,024
  worlds and runs out of memory at 4,096. Not in the chart.

Clariden GH200, job 4253328 (`clariden/diffsim_mjwpr.sbatch`, one node, 80 s), million steps/s:

| | forward, 1,024 | forward, 4,096 | gradient, 1,024 | gradient, 4,096 |
|---|---|---|---|---|
| #1535, pyramidal cone (the scene) | 0.90 | 1.92 | 0.34 | 0.75 |
| #1535, elliptic cone (side note) | 0.61 | | 0.25 | |
| #1423 | 0.60 | 1.47 | NaN gradient (0.041) | out of memory |

The forward of #1535 runs at 0.77x and 0.84x of MuJoCo Warp 4.2's release; its gradient costs about 2.6 forward steps.

The gradient check (`gradcheck.py`, results in `results/gradcheck_4253328.json`) takes 16 worlds (start states 0 to 15,
the controls drawn for 16 worlds) and compares each gradient of the bench loss with respect to the 16 x 30 controls
with central differences of the whole rollout in MuJoCo C (float64, eps 1e-6). Central differences at eps 1e-6 and
1e-4 agree (cosine over 0.9) in 12 of the 16 worlds; in the other 4 a contact switches within reach and no gradient is
well defined, so the figures below are over the 12. Per world, the cosine with the reference and the relative error
|g - g_ref| / |g_ref|:

| | cosine, median | cosine, lowest | relative error, median | finite worlds |
|---|---|---|---|---|
| #1535, pyramidal | 1.000 | 0.88 | 0.3% | 16 |
| #1535, elliptic (against an elliptic-cone reference) | 1.000 | 0.96 | 0.8% | 16 |
| NablaEngine m28, clamp_kv=1 (exact servo adjoint; job 4253635) | 1.000 | 0.89 | 0.09% | 16 |
| NablaEngine m28, clamp_kv=0 (the default: MuJoCo Warp's surrogate) | 0.991 | 0.64 | 9.5% | 16 |
| NablaEngine 1.0.5 upstream, clamp_kv=1 / clamp_kv=0 | 1.000 / 0.991 | 0.89 / 0.64 | 0.04% / 9.5% | 16 |
| MuJoCo C, `mjd_transitionFD` chained (as `bench_mjc_fd.py`) | 1.000 | 0.02 | 0.1% | 16 |
| #1423 | | | | 0 |

The pyramidal-cone bug a reviewer reports in #1535's backward does not block it here: with the scene's pyramidal cone
its gradient matches MuJoCo C's derivative to a median cosine of 1.000 and 0.3%. Of its two lowest worlds, one (0.89)
is as low for NablaEngine's exact adjoint (fork and upstream), so that world is rough for every adjoint; the other
(0.88, where NablaEngine's exact adjoint gives 1.000) may be that bug.

NablaEngine's default adjoint, `clamp_kv=0`, is MuJoCo Warp's surrogate (docs/api.md, docs/configuration.md): on a
position servo whose force sits at its force range it keeps the -kv damping term, which the clamped force does not
have. The Sharpa's servos have kv and saturate often, so the default departs from the derivative by about 10% here
(median cosine 0.991, one world at 0.64). `clamp_kv=1` drops the term and is exact: median cosine 1.000 and 0.09%,
closer than #1535. It costs nothing in speed: on one node, 1.390 M steps/s with `clamp_kv=1` and 1.383 M with
`clamp_kv=0` at 1,024 worlds; 1.391 M with `clamp_kv=1` at 4,096. Upstream 1.0.5 gives the same picture (0.994 M steps/s
with `clamp_kv=1` at 1,024). The README chart's gradient bars for both NablaEngine rows are `clamp_kv=1`;
`bench_nabla.py` takes it as `NABLA_CLAMP_KV=1`, building that adjoint variant beside the forward's
(`clariden/diffsim_kv.sbatch`, job 4253635, 52 s; results/kv_4253635.jsonl, results/gradcheck_4253635.json).

## MuJoCo Warp as ∇PO trains through it

∇PO 0.1.1 (sailab-ai/NablaPO, `task.physics = "warp"`) trains through MuJoCo Warp with a backward pass built by its
`scripts/setup_mujoco_warp.sh` (`patches/mujoco_warp/README.md`): etaoxing/mujoco_warp at 4af093f, which is #1535 as of
357a75d (MuJoCo Warp 3.12, 432 commits before the head run above) plus etaoxing/mujoco_warp#1 (c8c8890: a
pyramidal-contact fix in the constraint adjoint; 4af093f: the adjoint's multiplier zeroed on dofs whose actuator force
is clamped), then ∇PO's patches 0001 to 0004, which add backward-pass switches read from `MJW_*` variables and leave the
forward unchanged. Upstream NablaEngine's `scripts/paper_bench` benchmarks the same 4af093f tree as `mjw_pr1535_fix`.
`clariden/install_cap.sh` builds two venvs with ∇PO's pins (Warp 1.18.0, MuJoCo 3.17.0): the 4af093f tree as it is
(`MJW_PR=1535fix` in `bench_mjwarp_pr.py`) and with ∇PO's patches, its tree hash checked against `tree.sha256`
(`MJW_PR=nablapo`, with the switches of ∇PO's MuJoCo Warp training configurations: `MJW_ADJ_NORMAL=3`,
`MJW_ADJ_PARALLEL=1`, `MJW_IFT_SOLVE=1`, `MJW_CLAMP_KV_FIX=0`). Both step through the older API: `mjw.enable_grad()`,
then `mjw.step(m, d, d_out)` on a tape inside `mjw.backward_context(bc)`, checkpointed and graph-captured as for #1535.

Their backward refuses the scene: "smooth_adjoint analytic reverse does not support: tendons". The scene has one
tendon, a fixed tendon on the arm's mounting-pad joint with a servo of kp 1 and a ±1 mm range. `make_notendon.py` writes
the scene without it (`BENCH_XML=p2p_sharpa_iiwa_notendon.xml`; `common.controls` draws the full scene's controls and
keeps the other 29 columns). MuJoCo C's derivative of the rollout is the same on both scenes to five digits, so the
gradients below are on the scene without the tendon. Clariden GH200, job 4254686 (`clariden/diffsim_mjwpo.sbatch`,
preemptable, 3 min; everything on capstor, since iopsstor stalled reads of these venvs' files for minutes that day),
million steps/s:

| | forward, 1,024 | forward, 4,096 | gradient, 1,024 | gradient, 4,096 |
|---|---|---|---|---|
| ∇PO's patched tree, the scene | 0.43 | 0.90 | refuses the tendon | |
| ∇PO's patched tree, without the tendon | 0.44 | 0.91 | 0.15 | 0.32 |
| 4af093f unpatched, without the tendon | 0.44 | 0.90 | 0.15 | 0.32 |
| #1535 head (87e99b4), without the tendon | 0.93 | | 0.36 | |

The gradient check of the previous section on the scene without the tendon (12 smooth worlds of 16;
`results/gradcheck_4254686.json`):

| | cosine, median | cosine, lowest | relative error, median |
|---|---|---|---|
| #1535 head (87e99b4) | 1.000 | 0.88 | 0.2% |
| 4af093f unpatched | 0.994 | 0.15 | 11% |
| ∇PO's patched tree, its training switches | 0.994 | 0.15 | 11% |
| ∇PO's patched tree, `MJW_CLAMP_KV_FIX=1` | 0.994 | 0.15 | 11% |

The older tree's gradient departs from MuJoCo C's derivative by about 11%, with two worlds at cosines 0.49 and 0.15;
78% of the error is in the gradient with respect to the wrist servo (`actuator7`), where #1535's head is right. ∇PO's
patches do not change it here, with either setting of its servo switch (4af093f already drops the clamped servos'
terms). It runs the scene forward at about half the speed of #1535's head and gives no gradient on the scene as it
is, so it is not in the chart. Results: `results/mjwpo_4254686.jsonl` (the scene's runs, then `scene:
p2p_sharpa_iiwa_notendon`). An earlier job, 4254617, drew the tendon-free scene's controls from a 29-column draw that
differs from the full scene's; it was rerun as 4254686 and is not used.
