# NablaEngine (squarerootminusone fork)

A fork of [sailab-ai/NablaEngine](https://github.com/sailab-ai/NablaEngine) that collects every engine change our
projects need in one place, each checked against MuJoCo C before it lands on `main`. For the engine itself (install,
API, robots, benchmarks, paper) read upstream's README, copied at [`docs/upstream-README.md`](docs/upstream-README.md).

Status page (results per step, engineering progress, speed): https://paulm.ist/NablaEngine/, rebuilt and
published by `tools/publish_status.sh`.

## What `main` adds to upstream

| change | what it does | switch |
|---|---|---|
| primitive pairs follow MuJoCo C | upright cylinder on a floor, capsule-box ties, sphere-capsule, tilted capsule friction | always on |
| convex pairs follow MuJoCo C | face tilt threshold, single-point depth, ties on flat faces, EPA face order | always on |
| double precision | whole engine in float64, or float64 convex routine only | `DK_FP64`, `DK_CCD_DOUBLE` (off by default) |
| per-world step length | a step size per world | `DK_HSCALE` |
| friction anchor | anchored tangential and torsional (condim 4) contact | `DK_ANCHOR` (off by default) |
| objects per world | different object geoms, inertias and inverse weights in one batch | per model |
| plane-box as MuJoCo C | up to four bottom corners, `mjc_PlaneBox` | always on |
| heightfields | contacts and adjoints against sphere, capsule, box, mesh, cylinder and ellipsoid; float64 terrain | per model |
| smooth-pair adjoint | implicit-function gradient for smooth convex pairs; contact adjoint warp sync | always on |
| terrain with pair groups | terrain on models with more than 2048 pairs | always on |

The first three are open upstream as sailab-ai/NablaEngine
[#7](https://github.com/sailab-ai/NablaEngine/pull/7), [#8](https://github.com/sailab-ai/NablaEngine/pull/8) and
[#9](https://github.com/sailab-ai/NablaEngine/pull/9). On `main` an unset `DK_FP64` means float32; set it explicitly.

## Branches

- `main`: upstream plus the changes above. Merges carry tags `m0` to `m9`.
- `feat/<name>`: one change, off `main`. It is merged once the parity chain shows no scene worse.
- `legacy/*` tags: frozen engines that past results were run on (branches until 15 Dec). Never merged; pin them by full SHA.
- `snap/*` tags: exact copies of engine directories found on the clusters on 14 Dec 2026.

## Using it

Pin a full commit and build it with `tools/build_ref.sh`, which checks it out and writes `ENGINE_COMMIT`:

```bash
bash tools/build_ref.sh <full sha> <engine dir>
```

On the clusters, set `NABLAENGINE_MIRROR` to the local bare mirror first (see `CONTRIBUTING.md`).

## Parity with MuJoCo C

`parity/` runs a ladder of 37 steps of scenes (single objects, hands, the G1, heightfields) against MuJoCo C in float64:
one-step and free-run agreement (`validate`) and gradients against finite differences (`gradcheck`).
`parity/clariden/chain.sbatch` runs it on Clariden; `parity/results/` holds the summaries; `tools/publish_status.sh`
builds the status page from them and publishes it to the `gh-pages` branch.

## Keeping up with upstream

```bash
tools/sync_upstream.sh
```

It merges sailab-ai's `main` into ours, keeps this README (`.gitattributes` marks it `merge=ours`), refreshes
`docs/upstream-README.md`, and says when the merge touched engine code that needs a parity run. Use it instead of
GitHub's "Sync fork" button, which can't keep our README.

Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License and third-party software

NablaEngine is licensed under the Apache License 2.0 ([`LICENSE`](LICENSE)); authors in [`AUTHORS`](AUTHORS). If you
redistribute it, keep `LICENSE`, [`NOTICE`](NOTICE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) with it,
and mark the files you change.

- **MuJoCo and MuJoCo Warp** (Apache-2.0, Copyright 2021 DeepMind Technologies Limited; Copyright 2025 The Newton
  Developers). Parts of the engine are translated from MuJoCo Warp, and some of those parts follow MuJoCo's C code.
  Each such file says so in its header. The rest reimplements MuJoCo's documented model semantics. The checks run
  MuJoCo C through its Python bindings as the reference. No other MuJoCo source code is included.
- **NVIDIA PhysX** (BSD-3-Clause), through NVIDIA Isaac Sim and Isaac Lab, which have their own licenses. It is used
  only as a comparison reference (`parity/hoi/physx_ref.py`, `docs/results/physx_*`). No PhysX code or binary is
  included.
- **Genesis and the other simulators on the speed pages** appear only as benchmark and comparison references. None of their code
  is included.
- **Models and datasets.** Robot and object models carry their own licenses (see the `LICENSE` files under
  `fixtures/`). The parity checks also load GRAB, OMOMO, ParaHome and MuJoCo Menagerie assets from local copies. Those
  are not included and remain under their own terms, some of them for non-commercial research only. The clips on the
  status page show renderings of them.

NablaEngine is not affiliated with or endorsed by Google DeepMind, NVIDIA, or the authors of the datasets above.
MuJoCo, PhysX and Isaac are trademarks of their owners. Like the software it builds on, NablaEngine is provided "as
is", without warranties or conditions of any kind (see `LICENSE`, sections 7 and 8).
