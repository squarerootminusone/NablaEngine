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
| friction anchor | anchored tangential contact | `DK_ANCHOR` (off by default) |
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

Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md). License and authors: upstream's ([`LICENSE`](LICENSE), [`AUTHORS`](AUTHORS)).
