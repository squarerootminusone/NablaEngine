# MuJoCo C parity chain

The checker every engine change goes through before it is merged into `main`. It is a ladder of scenes (steps 1 to 46,
53 and 54: primitives, meshes, hands, G1 with Inspire hands on OMOMO / ParaHome / GRAB clips, rubble, articulated objects,
heightfields, two hands with furniture, stiffer contact, more than 256 geoms, stacked and nested objects, noslip,
bouncing drops by material, two-hand G1 pick-ups, open loop, planned and over bumps, rolling friction, hands made of
smooth surfaces). Steps 1–2 and self-contained scenes run with no external datasets; dataset-backed steps read
`HOI_ASSETS`, `HOI_DATA4`, `HOI_DATA5`, and `HOI_MPC43` when set. Step 54 reads one file per scene from
`HOI_SURF_SCENES`; MuJoCo C has no smooth surfaces, so there it calls the engine's own contact routine, compiled for the
CPU in double precision (`hoi/surfaces.py`; it needs a C++ compiler).

Per scene, `hoi.validate` compares one control step from MuJoCo's own states and a free run against float64 MuJoCo C
(gates: finite, no overflow, one-step median and p99 against MuJoCo's own rounding floor, contact counts, free run
within the drift MuJoCo shows against itself). `hoi.gradcheck` compares the engine's adjoint with central differences
of MuJoCo C along random directions. `hoi.contacts_check` and `hoi.bench` are the per-contact and speed tools.

## Run it (any CUDA GPU, float64 by default)

```bash
# Quick check on self-contained primitive + mesh steps (1–2):
bash parity/run_parity.sh

# Selected steps, validate or gradcheck:
MODE=validate STEPS="1 2 3" GPUS=1 JOBS=4 bash parity/run_parity.sh
MODE=gradcheck STEPS="1 2" GPUS=1 JOBS=4 bash parity/run_parity.sh

# Full chain on a multi-GPU node:
MODE=validate STEPS="$(seq 1 46) 53 54" GPUS=4 JOBS=8 WIN=16 bash parity/run_parity.sh
MODE=gradcheck STEPS="$(seq 1 46) 53 54" GPUS=4 JOBS=8 WIN=16 bash parity/run_parity.sh
```

Finished scenes are skipped on re-run, so interrupted runs resume cleanly. Outputs go to
`parity/out/<sha12>-fp<0|1>-w<win>/<mode>/` (override with `OUT_DIR`), ending with `summary.json`.
Copy finished summaries into `parity/results/` as `<sha12>-fp1-w16-<mode>.json` and rebuild the status page
(`python3 parity/report/status.py`).

## Merge rule

A `feat/*` branch is merged into `main` when its validate and gradcheck summaries show no scene that passes on
`main` and fails on the branch. Scenes that newly pass are listed on the status page.
