# Making a new scene fast

What to set when a task gets a new robot, new objects or another contact type, and in which order. `PERFORMANCE.md` has the
measurements behind this page and explains how to profile when it is not enough; `docs/configuration.md` lists every option.

## The short way

```bash
# whole training updates (any Python program that writes "update" and "wall_s" to DIR/log.jsonl for its {out} = DIR)
python scripts/profile/tune.py -- -m nablapo.cli.train configs/new_task.yaml --out {out} --set run.updates=400
# the engine alone, on an MJCF scene
python scripts/profile/tune.py scene.xml --substeps 4 --states my_states.npz
```

`tune.py` generates the engine's code with every speed setting and drops the settings that change nothing for this scene
(on most scenes all but two or three; 25 s, no GPU). It compiles the rest side by side, times one per GPU, times the
winners together and prints the line to keep. On a cluster run it on the login node first: there it stops after compiling
(elsewhere with `--build`), and the same command in a job starts timing at once.

1. Get the scene right first: shapes, cone, time step, contact capacity (next table). They cost more than any setting.
2. Check the three learner settings below.
3. Run `tune.py` and put its line where the task is defined:
   - SuperPlay: `task.engine_knobs: DK_DEFER_BOX=1` in the task's YAML file;
   - a `nablaengine.envs` task: `knobs = {"DK_DEFER_BOX": 1}` in its class;
   - for one run: the environment variable. It wins over both.
4. Run it again when the shapes, the number of joints or the GPU type change. The best setting depends on all three.
5. Still slow? Trace one update (`PERFORMANCE.md`, "Order of work") and add what you find to the tables here.

## Which engine setting helps where

"Digits" tells whether results change in the last places; none of these changes the physics.

| the scene has | setting | measured | digits |
|---|---|---|---|
| box against box or capsule against box | `DK_DEFER_BOX=1` | one hand (54 such pairs): 113.7 to 106.2 ms per update. G1 with two hands (180): 286.5 to 265.0. One hand with simple shapes, the engine alone with gradient: 1.59 to 1.34 ms per call. Slower by 5 to 12% on an RTX PRO 6000 | rounding (float64: at most 2e-13) |
| exact hand shapes, or boxes that need gradients | `DK_ADJ_GEOM_POOL=1`, the default | one exact hand: 268.9 to 150.2 ms per update. `0` only saves GPU memory (worlds x substeps x contacts x 0.4 kB) | exact shapes: rounding |
| 49 to 64 dofs | `DK_FOREST_CHOL_BLK=auto`, the default | G1 with two hands (64 dofs): 265 ms per update, 377 with `0` | no |
| 44 to 48 dofs | try `DK_FOREST_CHOL_BLK=1` | forward 0.85 times the time at 48 dofs on a V100; not measured on newer GPUs | rounding |
| more than 64 dofs | try `DK_NV128_DCHOL_W=8`, `12`, `16` and `DK_NV128_HCHOL=dense` | two arms with hands (71 dofs): the dense factor makes steps 1.3 to 1.5 times faster, and `auto` picks it there. The widths were not compared one by one | width: no; `HCHOL`: rounding |
| meshes, cylinders or other convex pairs | try `DK_CCD_NT=2` and `6` (default 4) | not compared one by one on a GH200. Without such pairs it changes nothing | rounding |
| any contacts | `DK_RF_DIV_OOL=1` | nothing: one hand 113.7 and 113.8 ms per update, G1 with two hands 0.4% while both runs were alike | no |

## What the scene itself costs

| choice | cost | rule |
|---|---|---|
| substeps per control step | the engine's time grows with them | the largest time step at which nothing tunnels (`SuperPlay/PERFORMANCE.md`, sizing formulas) |
| exact hand surfaces instead of 32 simple shapes | G1 with two hands: 11 to 22% more per control step | exact where the fingers' shape matters, simple shapes elsewhere |
| elliptic instead of pyramidal cone | 1.3 to 1.4 times the time | elliptic for grasps that must not creep |
| contact capacity (`init(max_contacts=)`, `$DK_MAXCON`) | a mesh scene: 6.4 ms with room for 32, 11.4 for 128 | count first: `init(capacity_diag=True)` and `jax_ffi.capacity_counts` |
| contact margins of 10 to 20 mm on meshes | 20 to 50% more | margin 0 and a smaller time step |
| pairs that never touch | each one is tested in every world and substep | exclude them in the MJCF file |
| worlds | one exact hand on a GH200: 322,000 samples/s with 1,024 worlds, 450,000 with 2,048 | up to 1,056 worlds a GH200 keeps 8 worlds per SM and the rest of the memory as cache; more worlds give more samples and longer updates |

## Learner settings (JAX, NablaPO)

| the task has | setting | measured |
|---|---|---|
| any contact task | `learner.window.remat: true` with `task.remat_names: true` | one hand 140.0 to 107.0 ms per update; G1 with two hands 1,009 to 391 |
| rewards that read contacts or other outputs of the step | every output they read needs a checkpoint name (`jax_ffi.remat_policy`; the engine's own have one since m39) | without it the forward runs twice: G1 562 instead of 401 ms |
| two arms or another long chain of bodies in the reward | `fk_closed = True` in the task | G1 345.6 to 338.6 and 297.5 to 288.9 ms; one hand with `remat: true`: nothing |
| an engine call of its own in a JAX loop | it must allow recording (`kCmdBufferCompatible`) | one call without it: 19 ms per update |
| always | the `XLA_FLAGS` of `NablaPO/PERFORMANCE.md` | |

## How sure is a number

- Two runs of the same training drift apart after some updates (XLA picks its matrix kernels by timing them), meet other
  contacts and then differ by up to 4% in time. `tune.py` therefore counts a gain in training only above 4%, and on a scene,
  where every setting steps the same states, above 1%. It times the defaults twice and says so when the two disagree.
  For smaller gains compare the kernel times of a trace, or the first updates, while both runs are still alike.
- Time the states you train on. A hand that touches nothing makes every contact setting look useless.
- A result holds for its GPU: `DK_DEFER_BOX=1` helps on a GH200 and was 5 to 12% slower on box scenes on an RTX PRO 6000.
- Don't try again what is under "Tried without success" in `PERFORMANCE.md`.
