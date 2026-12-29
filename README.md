# Extended NablaEngine

[![validation](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fvalidation.json)](https://paulm.ist/NablaEngine/)
[![engine](https://img.shields.io/endpoint?url=https%3A%2F%2Fpaulm.ist%2FNablaEngine%2Fbadges%2Fengine.json)](https://paulm.ist/NablaEngine/#updates)
[![codebase timeline](https://img.shields.io/badge/codebase%20timeline-interactive-3b82f6)](https://htmlpreview.github.io/?https://github.com/squarerootminusone/NablaEngine/blob/main/docs/codebase_timeline.html)

Dexterous manipulation version of [sailab-ai/NablaEngine](https://github.com/sailab-ai/NablaEngine), a differentiable GPU physics engine with MuJoCo's
physics and exact gradients. We extend the engine to hands, arms, tools, assembly, and humanoids among objects and terrain. Every
change on `main` is checked against MuJoCo C first. Results per scene, speed and open problems are on the
[status board](https://paulm.ist/NablaEngine/).

<p align="center"><img src="docs/assets/readme/policies.webp" alt="Two trained policies at real speed: a Sharpa hand on a KUKA arm turns a screwdriver in its fingers to follow a green target; the same hand drives a screw into a box" width="880"></p>
<p align="center"><sub>Policies trained by backpropagation through the engine on tasks from <a href="https://arxiv.org/abs/2606.26428">Play2Perfect</a>: turning a screwdriver in the hand to each new target pose, in green, and driving a screw into a box.</sub></p>

<p align="center"><img src="docs/assets/readme/scenes.webp" alt="Nine scenes: a baseball dented under the fingertips in a recorded grasp; a Sharpa hand on a KUKA arm holding a screwdriver, with the contact points and forces drawn; a toilet roll squeezed flat under a plate; a KUKA arm with the hand putting a peg into a socket; two hands with a hammer and a stapler; a hand dragging a cabinet; the G1 carrying a box over bumps; a hand lifting a mug off pebbles; the G1 holding a ball in both hands" width="880"></p>

- **Exact gradients through contact, fast**: 2.15 M steps/s with gradients at 1,024 worlds (3.16 M at 4,096) on one GH200, 160×–170× MJX on the same scene.
- **MuJoCo's physics, checked against MuJoCo C on every merge** in float64, from one object on a table to two hands and
  the G1 among furniture.
- **Sliding, twisting and rolling friction** (condim 1, 3, 4 and 6), with pyramidal and elliptic cones and exact
  gradients.
- **Exact, efficient meshes for hands and tools**: a whole finger, palm or tool is one smooth contact surface that follows
  its mesh, gradients included, instead of a pile of boxes and capsules.
- **Policies trained through its gradients**: tool use and assembly with a hand on an arm (a hammer, a peg with 0.5 mm
  clearance) and the G1 with two hands.
- **Deformable objects**: a squash ball and a toilet roll that dent and change shape under contact, at nearly the speed
  of rigid ones.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/speed-dark.svg"><img src="docs/assets/readme/speed-light.svg" alt="Physics steps per second with gradients on one GH200, at 1,024 and 4,096 worlds: NablaEngine (this fork, m38) 2.20 M and 3.23 M; MuJoCo Warp with pull request 1535 342k and 753k; MuJoCo C with finite differences on 288 CPU cores 61k and 73k; Genesis 9k and 31k; MJX 14k and 18k; DiffMJX 8k, and over 7 minutes per call at 4,096" width="880"></picture></p>

Benchmarked on [Play2Perfect](https://arxiv.org/abs/2606.26428) with a 6.67 ms physics step (float32 on one GH200 each; MuJoCo C in float64 on 288 CPU cores). On [∇Mimic](https://github.com/sailab-ai/NablaMimic) it matches the performance of the original NablaEngine 1.0.5 ([`benchmarks/mimic`](benchmarks/mimic/README.md)).

Gradient error on the same scene, against central differences of MuJoCo C in float64:

| | cosine, median | relative error, median |
|---|---|---|
| This fork | 1.000 | 0.09% |
| Upstream 1.0.5, exact servo gradients switched on | 1.000 | 0.04% |
| MuJoCo Warp [#1535](https://github.com/google-deepmind/mujoco_warp/pull/1535) | 1.000 | 0.3% |
| Upstream 1.0.5, as shipped | 0.991 | 9.5% |

Over 16 steps in float32, on the 12 of 16 worlds where finite differences are well defined. Both NablaEngine bars in the
chart use exact servo gradients. Methods: [`benchmarks/diffsim`](benchmarks/diffsim/README.md).

## What this fork adds to NablaEngine 1.0.5

Closer to MuJoCo C:
- Primitive pairs (plane–cylinder, capsule–box, sphere–capsule, plane–capsule) give MuJoCo C's contacts, and a box on
  a plane gets at most 4, as in MuJoCo C.
- Meshes, cylinders and ellipsoids use MuJoCo C's convex collision, with its tolerances.
- Heightfields match MuJoCo C and touch every shape type, gradients included.

New:
- Exact, efficient meshes for large shapes such as hands and tools: a whole link is one smooth surface, which touches
  boxes, capsules and other such surfaces. Each world can have a different one ([`docs/engines.md`](docs/engines.md)).
- Deformable objects: balls and rolls that dent, a soft force law per contact, and soft joints.
- Rolling friction (condim 6), pyramidal and elliptic cones.
- Friction anchors, which keep held objects from creeping, twisting (condim 4) and soft contacts included, and fingertip
  twist that grows with the load.
- Elliptic cone no-slip.
- Exact gradients for servos at their force limit.
- Weld constraints, gradients included.
- Different objects per world (shape, mass, inertia and inverse weights).
- Timestep per world.
- Capsule-shaped objects.
- fp64 support.

Bigger models:
- More than 256 collision shapes.
- Up to 511 contacts and 4,095 constraint rows per world.
- Up to 16 child bodies per body.
- No-slip and the batched contact gradients on models up to 128 joints.

Faster, with the same results up to rounding:
- Contact gradients of boxes, capsules, cylinders and meshes run in kernels of their own, batched over all worlds.
- Collisions are batched over all worlds, with a queue per collision routine.
- The solver factors its matrix in blocks on models with many joints, such as two arms with hands.
- Steps and dynamics queries run inside XLA's CUDA graphs.
- Rewards can read the contacts without a second forward pass in rematerialized rollouts.

Tooling:
- A guide to making a new scene fast ([`docs/speed.md`](docs/speed.md)) and a script that finds its settings
  (`scripts/profile/tune.py`).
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
```

To pin a commit for experiments, build it into its own directory (`ENGINE_COMMIT` records the commit):

```bash
bash tools/build_ref.sh <full sha> <engine dir>
```

Options and a manual installation: [`docs/install.md`](docs/install.md).

## Quick start

A hand on an arm closed on a tool: 256 grasps in parallel, and the gradient of the tool's spin through every contact.

```python
import jax, jax.numpy as jnp, numpy as np
from nablaengine import jax_ffi
from nablaengine.envs.convert import to_engine

m = to_engine(open("benchmarks/diffsim/p2p_sharpa_iiwa.xml").read()).model   # any MJCF
info = jax_ffi.init(model=m, foot_pairs=[])              # compiles the scene's kernels on first use

z, B = np.load("benchmarks/diffsim/states.npz"), 256   # 128 grasps
qpos, qvel, ctrl = (jnp.asarray(z[k][np.arange(B) % 128], jnp.float32) for k in ("qpos", "qvel", "ctrl"))
warm, friction, com = jnp.zeros((B, jax_ffi.warm_words())), jnp.ones(B), jnp.zeros((B, info["com_words"]))


def spin(targets):                                       # servo targets: (steps, worlds, servos)
    def step(state, u):
        return jax_ffi.step(*state, u, friction, com, substeps=1)[:3], None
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

from nablaengine import jax_ffi
from nablaengine.data import fixtures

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

Upstream's full README: [`docs/upstream-README.md`](docs/upstream-README.md).

## Limitations

- 507 of 524 validation scenes match MuJoCo C or stay within its tolerance, and 466 pass the gradient check (last
  validated at `m26`, on a quarter of the steps). Open cases include piles of objects with nearly tied contacts and
  curved shapes on bumpy terrain.
- Gradients can become unusable over long rollouts through contact. With one hand holding a tool, the median error is
  0.03% over 10 steps and 7% over 150; on two-hand scenes, an older check found it growing without bound past 10 steps.
- Some hand scenes with stiff contacts differ from MuJoCo C in float32 and match in float64.
- Exact meshes don't touch planes, spheres or terrain yet; a box can serve as the floor.
- On the G1, the gradient is 8% slower than upstream 1.0.5.

The [status board](https://paulm.ist/NablaEngine/) lists every open problem. Found another?
[Open an issue](https://github.com/squarerootminusone/NablaEngine/issues).

## Repository layout

```text
NablaEngine/
├── src/nablaengine/          the package (JAX XLA FFI, domain-organized .py + co-located .cuh)
│   ├── jax_ffi/              JAX interface (XLA FFI): init, step, forward / backward, EnginePhysics
│   ├── config.py             every DK_* switch in one place
│   ├── engine/               forward step, backward adjoint, solver (Newton line search, packed/blocked Cholesky), assembly,
│   │                         capacity (nb64/nb128/nv128), per_world (PhysicsParams)
│   ├── contact/              shapes, convex/box CCD, friction (elliptic/anchor/noslip), margin, terrain (Terrain, TerrainConfig),
│   │                         gradients, passes
│   ├── components/           bodies (kinematics, inertials, deformable, free_gyro, world_forces), joints, tendons, actuators, equality
│   ├── queries/              contact_forces, dynamics, distance, object_geometry, capacity_diag
│   ├── sensors/              cameras, rays (CUDA/OptiX) and height scan, with gradients
│   ├── envs/                 DeepMind Control Suite and Brax tasks, MJCF conversion
│   ├── model/                capability checks, model topology queries, invweight, gravcomp
│   ├── codegen/              CUDA source assembly, nvcc compiler/cache, FFI shims and command buffers
│   ├── data/                 fixtures, asset manifest, and path lookup
│   └── testing/              check harness, provenance, float64 JAX reference
├── parity/                   checks against MuJoCo C in float64
│   ├── hoi/                  the ladder of scenes
│   ├── run_parity.sh         portable CUDA parity runner
│   ├── results/              one summary per engine commit
│   └── report/               the status board (status.py)
├── scripts/                  setup_env.sh, verify.sh and domain-mirrored check scripts
├── benchmarks/               accuracy, diffsim, mimic, and paper benchmarks
├── examples/                 hand_grasp.py
├── fixtures/                 the G1 model and the other robots
├── docs/                     documentation
├── assets.sha256             pinned manifest for externalized binary corpora/fixtures
└── tools/                    build a pinned engine, fetch assets, sync upstream, timeline & charts
```

## Documentation

- [`docs/api.md`](docs/api.md): the JAX interface (`nablaengine.jax_ffi`), parameters, queries and diagnostics.
- [`docs/engines.md`](docs/engines.md): the engine's supported model scope, features and limits.
- [`docs/speed.md`](docs/speed.md): making a new scene fast: which setting helps where, and the script that finds them.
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
