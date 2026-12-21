# Speed against other differentiable simulators

NablaEngine against MJX, MuJoCo Warp, Genesis and Newton on one scene, measured on Clariden (CSCS): one GH200 per
simulator, the four of them side by side on one node, each process on the 72 cores of its GPU's Grace CPU.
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
16 × 30 controls of every world. Both are timed after compilation: the median of at least 10 calls and 5 s. All in
float32.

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

## Results (Clariden, GH200, float32, million steps per second)

| | forward, 1,024 | forward, 4,096 | gradient, 1,024 | gradient, 4,096 | GPU memory, gradient 4,096 |
|---|---|---|---|---|---|
| NablaEngine | 2.30 | 3.01 | 1.39 | 1.41 | 1.8 GB |
| MuJoCo Warp | 1.18 | 2.28 | none | none | (forward: 1.3 GB) |
| Genesis | 0.37 | 0.96 | 0.0088 | 0.031 | 26.7 GB |
| MJX | 0.078 | 0.104 | 0.014 | 0.018 | 69.0 GB |

Time to the first result in a new process, warm caches, 4,096 worlds: NablaEngine 2.0 s, MuJoCo Warp 1.1 s, Genesis
3.8 s (gradient 9.1 s), MJX 19.8 s (gradient 69.6 s). With empty caches: NablaEngine 16 s (the kernel build, once per
scene), MuJoCo Warp 24 s, MJX 18 s (gradient 56 s), Genesis 69 s (gradient 109 s).

Plausibility, the share of worlds whose tool moved more than 1 cm in the 16 steps (MuJoCo C on the same states and
controls: 1 to 3%): NablaEngine 0%, MuJoCo Warp 0%, Genesis 0.02%, MJX 3.4%.

## Running it

`clariden/diffsim.sbatch` (debug partition, one node, about 5 minutes) with `PLAN=smoke` or `PLAN=full`. It expects
`$SCRATCH/diffsim-bench-20261221` with this folder in `code/`, the venvs `venv-dsim` (`jax[cuda12] mujoco mujoco-mjx
mujoco-warp warp-lang newton brax`) and `venv-gs` (`torch` from the cu128 index, `genesis-world`), and the engine
checkout from `tools/build_ref.sh`. Results are from jobs 4248630 (full), 4248588 and 4248610 (smoke; their first
processes met empty caches, for the cold start times; the first smoke ran on an earlier set of start states).
