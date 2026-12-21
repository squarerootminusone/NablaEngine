# Extended NablaEngine

[![validation](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fvalidation.json)](https://paulm.ist/NablaEngine/)
[![engine](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fengine.json)](https://paulm.ist/NablaEngine/#updates)
[![status page](https://img.shields.io/badge/status%20page-paulm.ist%2FNablaEngine-6a4ce2)](https://paulm.ist/NablaEngine/)

[sailab-ai/NablaEngine](https://github.com/sailab-ai/NablaEngine) (a differentiable GPU physics engine with MuJoCo's
physics and exact gradients), extended to hands, arms, tools, assembly, and humanoids among objects and terrain. Every
change on `main` is checked against MuJoCo C first. Results per scene, speed and open problems are on the
[status board](https://paulm.ist/NablaEngine/).

<p align="center"><img src="docs/assets/readme/scenes.webp" alt="Nine scenes: a baseball and a tennis ball dented under the fingertips in recorded grasps; a Sharpa hand on a KUKA arm picking up a hammer; a toilet roll squeezed between plates, its stress and shape in section; a peg going into a socket; a hand dragging a cabinet; the G1 carrying a box over bumps; a hand lifting a mug off pebbles; the G1 holding a ball in both hands" width="880"></p>

- **Trained through the engine's gradients**: [Play2Perfect](https://arxiv.org/abs/2606.26428)'s Sharpa hand on a KUKA arm
  picking up a hammer and putting a peg into a socket with 0.5 mm clearance; the G1 with two Sharpa hands playing with a
  24 cm ball.
- **Deformable objects**: a toilet roll squeezed between plates in the engine, which flattens it along the squeeze and
  widens it across (the stress and shape through its section come from a finite-element model of the roll under the
  engine's contact forces, the change of shape drawn three times larger); a baseball and a tennis ball in recorded
  grasps, with each fingertip's measured force painted where its sensor touches and the dent it makes drawn ten times
  deeper.
- **Checked against MuJoCo C** (NablaEngine in green, inside MuJoCo C's orange and blue): dragging a cabinet by its
  drawer over bumps, the G1 carrying a box over bumps among loose objects, a mug lifted off 380 pebbles.

## Speed against other differentiable simulators

<p align="center"><img src="docs/assets/readme/speed_vs_diffsim.svg" alt="Million steps per second at 4,096 worlds, float32 on one GH200 each: NablaEngine 3.01 forward and 1.41 with gradients; MuJoCo Warp 2.28 forward, no gradient; MuJoCo C on the node's 288 CPU cores in float64, 1.58 forward and 0.073 with finite-difference gradients; Genesis 0.96 forward and 0.031 with gradients; MJX 0.104 forward and 0.018 with gradients; DiffMJX 0.028 forward, its gradient 0.0084 at 1,024 worlds" width="880"></p>

[Play2Perfect](https://arxiv.org/abs/2606.26428)'s training scene, the Sharpa hand on a KUKA arm closing on a tool, as
one MJCF file that every simulator loads, measured on Clariden with one GH200 per simulator (MuJoCo C on the node's
CPUs). A step is one 6.67 ms physics step of one world (10 solver iterations, pyramidal cone). The worlds start from
128 grasp states and move their fingers for 16 steps; the gradient is that of a loss on the final state with respect
to all 16 steps of controls. Numbers at 1,024 worlds, memory, compile times and how each simulator was run:
[parity/bench_diffsim](parity/bench_diffsim/README.md).

- **NablaEngine** (m28): `jax_ffi.step` in a `lax.scan`, the gradient through its own adjoint; 1.8 GB at 4,096 worlds.
- **MuJoCo Warp** 4.2: the 16 steps in one CUDA graph. Its `step` has no adjoint, so there is no gradient.
- **MuJoCo C** 4.2, the reference, on all 288 Grace cores of the node in float64: the gradient by finite differences
  (`mjd_transitionFD` at every step, then the chain rule), one process per core.
- **Genesis** 1.7: the gradient needs its approximate implicit integrator; 27 GB at 4,096 worlds.
- **MJX** (MuJoCo 4.2): reverse mode cannot go through its solver's `while_loop`, so the gradient runs the same 10
  iterations as a scan, rematerialized per step; 69 GB at 4,096 worlds.
- **DiffMJX** (MJX fork on MuJoCo 3.3.1) with its Contacts From Distance gradients at the fixed step. Its gradient at
  4,096 worlds and its adaptive integrator gave no result within 7 minutes a run.
- Not in the chart, because they could not hold the scene: **Newton** 1.9 (its penalty contacts let the tool fall
  through the table even at 32 substeps per step), **JaxSim** 0.10 (the arm and hand as SDF against a ground plane;
  its explicit integrator cannot take the wrist servo's damping at this step, and the states go non-finite) and
  **Rewarped** 1.3.3 (on warp.sim; its import of the scene goes non-finite even at rest without contacts). Brax's
  generalized pipeline refuses the scene's integrator.

## What this fork adds to NablaEngine 1.0.5

Closer to MuJoCo C:
- Primitive pairs (plane–cylinder, capsule–box, sphere–capsule, plane–capsule) give MuJoCo C's contacts, and a box on
  a plane gets at most 4, as in MuJoCo C.
- Meshes, cylinders and ellipsoids use MuJoCo C's convex collision, with its tolerances.
- Heightfields match MuJoCo C and touch every shape type, gradients included, also on models with more than 2,048
  contact pairs.

New:
- Double precision for the whole engine (`DK_FP64=1`; unset means float32).
- A different object in each world: shape, mass, inertia and inverse weights, also with the elliptic cone.
- A time step per world (`DK_HSCALE`).
- Friction anchors, twisting (condim 4) contacts included, and fingertip twist that grows with the load
  (`DK_ANCHOR`, `DK_ANCHOR_SPIN`).
- No-slip with the elliptic cone, on models up to 128 joints.
- Capsule-shaped objects.

Bigger models:
- More than 256 collision shapes (terrain scenes up to 254).
- Up to 511 contacts and 4,095 constraint rows per world.
- Up to 16 child bodies per body.

Fixes:
- Gradients of ellipsoid contacts are right in every direction (were 98.8%).
- No gradient crash with converged collision; gradient checks of large mesh scenes no longer run out of memory.

Faster, with bitwise the same results:
- Cylinder and box contact gradients use the whole warp: the backward pass is 2.2× faster with cylinders, 1.5× with a
  cube.
- Speed switches for Play2Perfect training (`DK_FFI_CMDBUF`, `DK_IW_HOIST`, `DK_CY_POOL`, `DK_CCD_NT`,
  `DK_DEFER_CYL`, `DK_CONTACT_ROLL=1`): 458 → 308 ms per update at 1,024 worlds, then a faster forward solve with many
  contacts and a smaller backward kernel.

Tooling:
- `parity/`: a ladder of scenes from one object on a table to two hands and the G1 among furniture, run against MuJoCo
  C in float64 (one step, free run, gradients against finite differences).
- `nablaengine.config` and a documented list of every switch (`docs/configuration.md`); CI generates the engine's code
  for every model, option and switch and diffs it against the base branch.

Each merge on `main` has a tag (`m0`, `m1`, …); the status board's Updates tab says what each one changed.

## Installation

Linux x86_64, an NVIDIA GPU of compute capability 7.0 or newer, Python 3.12, and a CUDA 12.x toolkit (`nvcc`) for the
one-time build of the CUDA library. `pip install nablaengine` gives upstream's 1.0.5, not this fork.

```bash
git clone https://github.com/squarerootminusone/NablaEngine.git && cd NablaEngine
scripts/setup_env.sh               # a Python 3.12 environment in .dk_env/ with the tested versions
source .dk_env/activate.sh
scripts/verify.sh --quick          # checks the installation in a few minutes
```

Or into an existing environment:

```bash
pip install "nablaengine[jax,cuda] @ git+https://github.com/squarerootminusone/NablaEngine.git"
pip install "nablaengine[torch] @ git+https://github.com/squarerootminusone/NablaEngine.git"   # the PyTorch interface
```

To pin a commit for experiments, build it into its own directory (`ENGINE_COMMIT` records the commit):

```bash
bash tools/build_ref.sh <full sha> <engine dir>
```

Options, PyTorch only, Apple GPUs and a manual installation: [`docs/install.md`](docs/install.md).

## Quick start

```python
import jax
import jax.numpy as jnp

from nablaengine import fixtures, jax_ffi

jax_ffi.init()                         # builds the CUDA library on first use, then loads it from the cache
z = fixtures.load_corpus("mf_s0")      # 4096 states of the G1
qpos, qvel, warm, ctrl, friction, com = (jnp.asarray(z[k][:256]) for k in
                                         ("qpos", "qvel", "qacc_warmstart", "ctrl", "friction", "com"))

qpos1, qvel1, warm1 = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com)   # one control step


def loss(ctrl):
    q, v, _ = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com)
    return jnp.sum(v ** 2)


g = jax.jit(jax.grad(loss))(ctrl)      # through the analytic adjoint
```

PyTorch: [`docs/api_torch.md`](docs/api_torch.md). Upstream's full README: [`docs/upstream-README.md`](docs/upstream-README.md).

## Repository layout

```text
NablaEngine/
├── src/nablaengine/          the package
│   ├── forest_engine/        code generator for general MuJoCo models (the default engine)
│   ├── g1_engine/            code generator for one free tree: the G1 and other legged robots
│   ├── jax_ffi.py            JAX interface (XLA FFI)
│   ├── torch_ffi.py          PyTorch interface
│   ├── mlx_ffi.py, metal/    Apple GPUs (experimental)
│   ├── sources.py            CUDA source generation
│   ├── compiler.py           build and cache of the CUDA library
│   ├── config.py             every DK_* switch in one place
│   ├── model/                what a MuJoCo model needs and which engine takes it
│   ├── envs/                 DeepMind Control Suite and Brax tasks
│   ├── sensors/              cameras, rays and height scan, with gradients
│   └── actuators/            the BAM servo model
├── parity/                   checks against MuJoCo C in float64
│   ├── hoi/                  the ladder of scenes
│   ├── clariden/             Slurm scripts: parity chain and speed bench
│   ├── results/              one summary per engine commit
│   └── report/               the status board (status.py)
├── scripts/                  setup_env.sh, verify.sh and the checks it runs
├── benchmarks/               accuracy and speed benchmarks
├── examples/                 train_bptt.py
├── fixtures/                 the G1 model and the other robots
├── docs/                     documentation
└── tools/                    build a pinned engine, publish the board, sync upstream and cluster mirrors
```

## Documentation

- [`docs/api.md`](docs/api.md), [`docs/api_torch.md`](docs/api_torch.md): the JAX and PyTorch interfaces.
- [`docs/engines.md`](docs/engines.md): the forest and G1 engines, what each supports.
- [`docs/configuration.md`](docs/configuration.md): every environment variable and build switch.
- [`docs/sensors.md`](docs/sensors.md): per-world objects and sensors.
- [`docs/terrain.md`](docs/terrain.md), [`docs/equality.md`](docs/equality.md), [`docs/robots.md`](docs/robots.md),
  [`docs/envs.md`](docs/envs.md), [`docs/actuators.md`](docs/actuators.md).
- [`parity/report/README.md`](parity/report/README.md): how the status board is built.

## License

Apache License 2.0 ([`LICENSE`](LICENSE), authors in [`AUTHORS`](AUTHORS)). Third-party code, models and datasets:
[`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{lu2026nablaengine,
  title   = {NablaEngine: Efficient Differentiable Simulation with Exact Gradients of Convex Soft-Contact Dynamics for Robotics},
  author  = {Lu, Weyl and Yao, Shaoxiong and Zhu, Gao and Lai, Weijie and Chen, Yubei},
  journal = {arXiv preprint arXiv:2612.14423},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.14423}
}
```
