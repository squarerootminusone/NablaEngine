# Speed against other differentiable simulators

NablaEngine against MJX, MuJoCo Warp, Genesis and Newton on one scene, measured on Clariden (CSCS): one GH200 per
simulator, the four of them side by side on one node, each process on the 72 cores of its GPU's Grace CPU. A second
job added DiffMJX and JaxSim on the GPUs and MuJoCo C with finite-difference gradients on all 288 cores of the node's
four Grace CPUs; Rewarped was tried on a login node and left out (below).
The README chart (`docs/assets/readme/speed_vs_diffsim.svg`) comes from `chart.py`; the numbers are in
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

- NablaEngine (main, engine commit 4df7d60, m28): `jax_ffi.step` once per step in a `lax.scan`, the gradient through
  its own adjoint. The MJCF goes through `nablaengine.envs.convert.to_engine` (the arm's base and the hand on link 7
  fused, the contype / conaffinity contacts written as pairs). Play2Perfect's opt-in speed switches are on
  (`DK_FFI_CMDBUF DK_IW_HOIST DK_CY_POOL DK_CCD_NT=2 DK_DEFER_CYL DK_FOREST_CHOL_WIDE`, bitwise the same as without).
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
| NablaEngine | 2.30 | 3.01 | 1.39 | 1.41 | 1.8 GB |
| MuJoCo Warp | 1.18 | 2.28 | none | none | (forward: 1.3 GB) |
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
(0.7% at 1,024), NablaEngine 0%, MuJoCo Warp 0%, Genesis 0.02%, MJX 3.4%, DiffMJX 3.9%.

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

