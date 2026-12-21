# Extended NablaEngine

[![validation](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fvalidation.json)](https://paulm.ist/NablaEngine/)
[![engine](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fengine.json)](https://paulm.ist/NablaEngine/#updates)
[![status page](https://img.shields.io/badge/status%20page-paulm.ist%2FNablaEngine-6a4ce2)](https://paulm.ist/NablaEngine/)

[sailab-ai/NablaEngine](https://github.com/sailab-ai/NablaEngine) (a differentiable GPU physics engine with MuJoCo's
physics and exact gradients), extended to hands, arms, tools, assembly, and humanoids among objects and terrain. Every
change on `main` is checked against MuJoCo C first. Results per scene, speed and open problems are on the
[status board](https://paulm.ist/NablaEngine/).

<p align="center"><img src="docs/assets/readme/scenes.webp" alt="Nine scenes: a baseball and a tennis ball dented under the fingertips in recorded grasps; a Sharpa hand on a KUKA arm picking up a hammer; a toilet roll squeezed between plates, its stress and shape in section; a peg going into a socket; a hand dragging a cabinet; the G1 carrying a box over bumps; a hand lifting a mug off pebbles; the G1 holding a ball in both hands" width="880"></p>

- **Exact gradients through contact, fast**: 1.4 M steps/s with gradients on one GH200, 100× MJX on the same scene.
- **MuJoCo's physics, checked against MuJoCo C on every merge** in float64, from one object on a table to two hands and
  the G1 among furniture.
- **Policies trained through its gradients**: tool use and assembly with a hand on an arm (a hammer, a peg with 0.5 mm
  clearance) and the G1 with two hands.
- **Deformable objects**: a squash ball and a toilet roll that dent and change shape under contact, at nearly the speed
  of rigid ones.

<p align="center"><img src="docs/assets/readme/speed_vs_diffsim.svg" alt="Million steps per second at 1,024 worlds: NablaEngine m28 2.30 forward and 1.39 with gradients; upstream NablaEngine 1.0.5 2.06 and 0.99; MuJoCo Warp with pull request 1535 0.90 and 0.34; MuJoCo C on 288 CPU cores 0.51 forward and 0.061 with gradients by finite differences; Genesis 0.37 and 0.0088; MJX 0.078 and 0.014; DiffMJX 0.022 and 0.0084" width="880"></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with 1,024 worlds and a 6.67 ms physics step. [∇Mimic](https://github.com/sailab-ai/NablaMimic)'s BONES-SEED and LAFAN1 performance
matches upstream NablaEngine 1.0.5.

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
