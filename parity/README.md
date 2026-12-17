# MuJoCo C parity chain

The checker every engine change goes through before it is merged into `main`. It is the scene ladder of the
supermimic `nabla/` work (steps 1 to 46: primitives, meshes, hands, G1 with Inspire hands on OMOMO / ParaHome / GRAB
clips, rubble, articulated objects, heightfields, two hands with furniture, stiffer contact, more than 256 geoms, stacked and nested objects, noslip, bouncing drops by material, two-hand G1 pick-ups, open loop, planned and over bumps; the planner targets of steps 45 and 46 stay on Clariden, `$HOI_MPC43`), copied here from one-june/supermimic branch nablamimic-contacts at
the commit in `hoi/SOURCE_COMMIT`; its history is in that repo.

Per scene, `hoi.validate` compares one control step from MuJoCo's own states and a free run against float64 MuJoCo C
(gates: finite, no overflow, one-step median and p99 against MuJoCo's own rounding floor, contact counts, free run
within the drift MuJoCo shows against itself). `hoi.gradcheck` compares the engine's adjoint with central differences
of MuJoCo C along random directions. `hoi.contacts_check` and `hoi.bench` are the per-contact and speed tools.

## Run it (Clariden, float64)

```bash
# from a machine with GitHub access: push the commit to the cluster mirror first
git push clariden <branch>
# on Clariden
sbatch --export=ALL,REF=<sha>,MODE=validate parity/clariden/chain.sbatch
sbatch --export=ALL,REF=<sha>,MODE=gradcheck parity/clariden/chain.sbatch
```

One debug job covers what fits in 28 minutes. Resubmit the same command until `summary.json` lists no missing
scene; finished scenes are skipped. Outputs: `/iopsstor/scratch/cscs/paulmist/nablaengine-parity/out/<sha12>-fp1-w16/<mode>/`.
Copy each `summary.json` into `results/` as `<sha12>-fp1-w16-<mode>.json` and rebuild the status page
(`report/status.py`).

## Merge rule

A `feat/*` branch is merged into `main` when its validate and gradcheck summaries show no scene that passes on
`main` and fails on the branch. Scenes that newly pass are listed on the status page.
