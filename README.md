# Extended NablaEngine

[![validation](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fvalidation.json)](https://paulm.ist/NablaEngine/)
[![engine](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fengine.json)](https://paulm.ist/NablaEngine/#updates)
[![status page](https://img.shields.io/badge/status%20page-paulm.ist%2FNablaEngine-6a4ce2)](https://paulm.ist/NablaEngine/)

Dexterous manipulation version of [sailab-ai/NablaEngine](https://github.com/sailab-ai/NablaEngine), a differentiable GPU physics engine with MuJoCo's
physics and exact gradients. We extend the engine to hands, arms, tools, assembly, and humanoids among objects and terrain. Every
change on `main` is checked against MuJoCo C first. Results per scene, speed and open problems are on the
[status board](https://paulm.ist/NablaEngine/).

<p align="center"><img src="docs/assets/readme/policies.webp" alt="Two trained policies at real speed: a Sharpa hand on a KUKA arm turns a screwdriver in its fingers to follow a green target; the same hand drives a screw into a box" width="880"></p>
<p align="center"><sub>Policies trained by backpropagation through the engine on tasks from <a href="https://arxiv.org/abs/2606.26428">Play2Perfect</a>: turning a screwdriver in the hand to each new target pose, in green, and driving a screw into a box.</sub></p>

<p align="center"><img src="docs/assets/readme/scenes.webp" alt="Nine scenes: a baseball dented under the fingertips in a recorded grasp; a Sharpa hand on a KUKA arm holding a screwdriver, with the contact points and forces drawn; a toilet roll squeezed flat under a plate; a KUKA arm with the hand putting a peg into a socket; two hands with a hammer and a stapler; a hand dragging a cabinet; the G1 carrying a box over bumps; a hand lifting a mug off pebbles; the G1 holding a ball in both hands" width="880"></p>

- **Exact gradients through contact, fast**: 1.7 M steps/s with gradients at 1,024 worlds (2.6 M at 4,096) on one GH200, 120×–140× MJX on the same scene.
- **MuJoCo's physics, checked against MuJoCo C on every merge** in float64, from one object on a table to two hands and
  the G1 among furniture.
- **Policies trained through its gradients**: tool use and assembly with a hand on an arm (a hammer, a peg with 0.5 mm
  clearance) and the G1 with two hands.
- **Deformable objects**: a squash ball and a toilet roll that dent and change shape under contact, at nearly the speed
  of rigid ones.

<p align="center"><img src="docs/assets/readme/speed_vs_diffsim.svg" alt="Million samples per second (with gradients) at 1,024 vs 4,096 worlds on one GH200: NablaEngine m30 1.70 M and 2.59 M; upstream NablaEngine 1.0.5 0.99 M at 1,024; MuJoCo Warp #1535 342k and 752k; MuJoCo C on 288 CPU cores 61k and 73k; Genesis 9k and 31k; MJX 14k and 18k; DiffMJX 8k and over 7 min. Multi-GPU Play2Perfect training: 4x1,024 (4 GPUs) 869k samples/s (3.33x, 83% scaling efficiency) vs 1x1,024 (1 GPU) 261k samples/s." width="880"></p>

<p align="center"><img src="docs/assets/readme/play2perfect_training.svg" alt="Play2Perfect training goals per episode vs wall-clock time on Clariden GH200: NablaEngine m30 4x1,024 (4 GPUs) reaches 20 goals/ep in 9.7 min and 29.6 (peak 31.5) in 108 min (17.5 on 3.33 ms play eval vs Play2Perfect 7-day 10.3); NablaEngine m30 1x1,024 reaches 20 goals/ep in 51.4 min and 21.7 (peak 22.5) at 84 min; NablaEngine m28 1x1,024 reaches 20 goals/ep in 70.3 min and 21.4 (peak 22.8) at 120 min; original Play2Perfect PPO stays at 0.0 over 2 h." width="880"></p>

<p align="center"><img src="docs/assets/readme/lafan1_multigpu.svg" alt="NablaMimic on LAFAN1 (40 clips, lafan1_nominal_origin, NablaEngine m30): 4 GPUs (4x2,048 worlds, 1.56 M samples/s, 82% scaling efficiency) reaches 0.721 in 1.09 min, 0.866 in 3.55 min, 0.890 in 5.24 min, 0.906 in 8.06 min (2.21x faster than 1 GPU's 17.77 min), and 0.927 in 26.45 min with 0/40 failed clips." width="880"></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with a 6.67 ms physics step (float32 on one GH200 each; MuJoCo C in float64 on 288 CPU cores). On [∇Mimic](https://github.com/sailab-ai/NablaMimic) LAFAN1, 1-GPU tracking matches upstream NablaEngine 1.0.5 and 4-GPU data-parallel training (`4×2,048` worlds) reaches `0.906` in `8.1 min` (`2.2×` faster than 1 GPU) and `0.927` in `26.5 min` (`0/40` failed clips).

Gradient error on the same scene, against central differences of MuJoCo C in float64:

| | cosine, median | relative error, median |
|---|---|---|
| This fork (m30), exact mode (`clamp_kv=1`) | 1.000 | 0.09% |
| Upstream 1.0.5, exact mode (`clamp_kv=1`) | 1.000 | 0.04% |
| MuJoCo Warp [#1535](https://github.com/google-deepmind/mujoco_warp/pull/1535) | 1.000 | 0.3% |
| This fork and upstream, default (`clamp_kv=0`) | 0.991 | 9.5% |

Over 16 steps in float32, on the 12 of 16 worlds where finite differences are well defined. The default keeps the damping
of servos at their force limit, as MuJoCo Warp's adjoint does; the chart's gradient bars use the exact mode, which is as
fast. Methods: [`parity/bench_diffsim`](parity/bench_diffsim/README.md).

## What this fork adds to NablaEngine 1.0.5

Closer to MuJoCo C:
- Primitive pairs (plane–cylinder, capsule–box, sphere–capsule, plane–capsule) give MuJoCo C's contacts, and a box on
  a plane gets at most 4, as in MuJoCo C.
- Meshes, cylinders and ellipsoids use MuJoCo C's convex collision, with its tolerances.
- Heightfields match MuJoCo C and touch every shape type, gradients included, also on models with more than 2,048
  contact pairs.

New:
- fp64 support.
- Different objects per world (shape, mass, inertia and inverse weights).
- Timestep per world.
- Friction anchors, twisting (condim 4) contacts included, and fingertip twist that grows with the load.
- Elliptic cone no-slip, on models up to 128 joints.
- Capsule-shaped objects.

Bigger models:
- More than 256 collision shapes.
- Up to 511 contacts and 4,095 constraint rows per world.
- Up to 16 child bodies per body.

Faster, with bitwise the same results:
- Cylinder and box contact gradients use the whole warp: the backward pass is 2.2× faster with cylinders, 1.5× with a
  cube.
- Speed switches for Play2Perfect training: 458 → 308 ms per update at 1,024 worlds, then a faster forward solve with many
  contacts, a smaller backward kernel, and pooled box-box / capsule-box contact-geometry adjoints (`DK_ADJ_GEOM_POOL=1`:
  23% faster updates at 1,024 worlds, 32% at 2,048).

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

Options, PyTorch only and a manual installation: [`docs/install.md`](docs/install.md).

## Quick start

A hand on an arm closed on a tool: 256 grasps in parallel, and the gradient of the tool's spin through every contact.

```python
import jax, jax.numpy as jnp, numpy as np
from nablaengine import jax_ffi
from nablaengine.envs.convert import to_engine

m = to_engine(open("parity/bench_diffsim/p2p_sharpa_iiwa.xml").read()).model   # any MJCF
jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT, (1, 0))         # also build the exact gradient
info = jax_ffi.init(model=m, foot_pairs=[])              # compiles the scene's kernels on first use

z, B = np.load("parity/bench_diffsim/states.npz"), 256   # 128 grasps
qpos, qvel, ctrl = (jnp.asarray(z[k][np.arange(B) % 128], jnp.float32) for k in ("qpos", "qvel", "ctrl"))
warm, friction, com = jnp.zeros((B, jax_ffi.warm_words())), jnp.ones(B), jnp.zeros((B, info["com_words"]))


def spin(targets):                                       # servo targets: (steps, worlds, servos)
    def step(state, u):
        return jax_ffi.step(*state, u, friction, com, substeps=1, clamp_kv=1, normal=0)[:3], None
    (q, v, _), _ = jax.lax.scan(step, (qpos, qvel, warm), targets)
    return v[:, m.joint("obj").dofadr[0] + 5]            # the tool's angular velocity about its own z axis


targets = jnp.tile(ctrl, (16, 1, 1))
g = jax.jit(jax.grad(lambda t: spin(t).sum()))(targets)  # (16, 256, 30)
```

[`examples/hand_grasp.py`](examples/hand_grasp.py) is the same script with a check against finite differences: 0.2% median
error over the 256 grasps, in float32.

The G1, with the states that ship in the package:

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

## Limitations

- 507 of 524 validation scenes match MuJoCo C or stay within its tolerance, and 466 pass the gradient check (last
  validated at `m26`, on a quarter of the steps). Open cases include piles of objects with nearly tied contacts and
  curved shapes on bumpy terrain.
- The default gradient mode is approximate for servos at their force limit, which is common with hands. Use
  `clamp_kv=1, normal=0` for the exact derivative.
- Gradients grow over long rollouts through contact: the median error is 0.1 over 10 steps, but unusable over 150.
- Some hand scenes with stiff contacts differ from MuJoCo C in float32 and match in float64.
- On the G1, the gradient is 8% slower than upstream 1.0.5.

The [status board](https://paulm.ist/NablaEngine/) lists every open problem. Found another?
[Open an issue](https://github.com/squarerootminusone/NablaEngine/issues).

## Repository layout

```text
NablaEngine/
├── src/nablaengine/          the package
│   ├── forest_engine/        code generator for general MuJoCo models (the default engine)
│   ├── g1_engine/            code generator for one free tree: the G1 and other legged robots
│   ├── jax_ffi.py            JAX interface (XLA FFI)
│   ├── torch_ffi.py          PyTorch interface
│   ├── sources.py            CUDA source generation
│   ├── compiler.py           build and cache of the CUDA library
│   ├── config.py             every DK_* switch in one place
│   ├── model/                what a MuJoCo model needs and which engine takes it
│   ├── envs/                 DeepMind Control Suite and Brax tasks
│   ├── sensors/              cameras, rays and height scan, with gradients
│   └── actuators/            the BAM servo model
├── parity/                   checks against MuJoCo C in float64
│   ├── hoi/                  the ladder of scenes
│   ├── results/              one summary per engine commit
│   └── report/               the status board (status.py)
├── scripts/                  setup_env.sh, verify.sh and the checks it runs
├── benchmarks/               accuracy and speed benchmarks
├── examples/                 hand_grasp.py, train_bptt.py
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
