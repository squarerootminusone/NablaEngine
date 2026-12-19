# Extended NablaEngine

[sailab-ai/NablaEngine](https://github.com/sailab-ai/NablaEngine) (a differentiable GPU physics engine with MuJoCo's
physics and exact gradients), extended to hands, arms, tools, assembly, and humanoids among objects and terrain. Every
change on `main` is checked against MuJoCo C first. Results per scene, speed and open problems are on the
[status board](https://paulm.ist/NablaEngine/).

## Scenes

<table>
<tr>
<td width="33%"><img src="docs/assets/readme/tools_marker.jpg" alt="Sharpa hand on a KUKA arm holding a marker"><br><sub>A marker through chained goals</sub></td>
<td width="33%"><img src="docs/assets/readme/tools_hammer.jpg" alt="Sharpa hand picking up a hammer"><br><sub>Picking up a hammer</sub></td>
<td width="33%"><img src="docs/assets/readme/screwing.jpg" alt="Hand screwing a leg into a box"><br><sub>Screwing a leg into a box</sub></td>
</tr>
<tr>
<td><img src="docs/assets/readme/insertion.jpg" alt="Hand inserting a peg into a socket"><br><sub>A peg into a socket with 0.5 mm clearance</sub></td>
<td><img src="docs/assets/readme/two_hands_cabinet.jpg" alt="Two hands with a teapot and a cabinet of drawers on a bumpy table"><br><sub>Two hands at a cabinet of drawers on a bumpy table</sub></td>
<td><img src="docs/assets/readme/drawer_drag.jpg" alt="Shadow hand dragging a cabinet by its drawer"><br><sub>Dragging a cabinet by its drawer over bumps</sub></td>
</tr>
<tr>
<td><img src="docs/assets/readme/g1_carry_bumps.jpg" alt="Unitree G1 carrying a box over bumpy ground among loose objects"><br><sub>The G1 carrying a box over bumps among loose objects</sub></td>
<td><img src="docs/assets/readme/mug_pebbles.jpg" alt="Hand lifting a mug off a field of pebbles"><br><sub>Lifting a mug off 380 pebbles</sub></td>
<td><img src="docs/assets/readme/g1_rubble.jpg" alt="Unitree G1 holding a box above rubble"><br><sub>The G1 with a box over 400 rubble slabs</sub></td>
</tr>
</table>

The first four are policies trained through the engine's gradients (Play2Perfect's Sharpa hand on a KUKA arm). The
other five are MuJoCo C checks: NablaEngine in green, drawn inside MuJoCo C's orange and blue.

## Speed against Isaac Lab

<p align="center"><img src="docs/assets/readme/vs_isaac.png" alt="Seconds per million steps of training: NablaEngine at 1,024 envs 5.0 s with gradients, Isaac Lab + SAPG 3.9 s (play, 24,576 envs) and 7.5 s (finetune, 12,288 envs)" width="880"></p>

NablaEngine runs 1,024 envs with a gradient through every step; Isaac Lab runs 12,288 to 24,576 envs, forward only.
Split by Nsight Systems; engine m17.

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
