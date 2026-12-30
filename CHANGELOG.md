# Changelog

## Unreleased: this fork (squarerootminusone/NablaEngine), m0 to m45

Changes on top of 1.0.5. Each merge on `main` has a tag (`m0`, `m1`, ...) and was checked against MuJoCo C in float64
(`parity/`) before it was merged; the [status board](https://paulm.ist/NablaEngine/) lists each one's results.

Closer to MuJoCo C:
- m0: primitive pairs (plane-cylinder, capsule-box, sphere-capsule, plane-capsule) give MuJoCo C's contacts; meshes,
  cylinders and ellipsoids use MuJoCo C's convex collision, with its tolerances.
- m2: a box on a plane gets at most 4 contacts, as in MuJoCo C.
- m4 to m6, m9: heightfields match MuJoCo C and touch every shape type, gradients included, also on models with more
  than 2,048 contact pairs.

New:
- m0: double precision for the whole engine (`DK_FP64=1`; unset means float32). m29: queries and backward options in
  double precision too.
- m1: a time step per world (`DK_HSCALE`); friction anchors (`DK_ANCHOR`). m21: anchors on twisting (condim 4)
  contacts. m23: fingertip twist that grows with the load (`DK_ANCHOR_SPIN`).
- m3: a different object in each world (shape, mass, inertia, inverse weights). m20: per-world parameters with the
  elliptic cone.
- m10: capsule-shaped objects.
- m35: weld equalities, with gradients; mocap bodies as part of the state (`envs.convert.mocap_to_free`).
- m35: Gymnasium-Robotics' FetchSlide (`fetch-slide`, `fetch-slide-dense`).
- m35: opt-in gradients for cylinders lying flat on boxes (`nablaengine_convex_grad64`, `nablaengine_flat_cylinder`).
- Checks: `tools/check.py` now enforces `kCmdBufferCompatible` coverage across FFI handlers (`scripts/codegen/check_cmdbuf.py`)
  and runs a unit test on `scripts/profile/trace_sum.py` (`scripts/profile/trace_sum_check.py`).
- m14: no-slip with the elliptic cone, on models up to 128 joints.
- m24: soft joints (`DK_SOFT_JOINT`; joint user words `k3`, `eta`): a cubic spring and friction loss that grows with
  the spring force, the spring implicit.
- m25: deformable objects (geom numerics `dent_modes`, `dent_law`, `dent_law_end`, `dent_bend`, `dent_tube`): a
  smooth sphere or hollow cylinder with whole-body shape modes in the contact rows and a force law per contact.
  m27: the hollow cylinder's ring modes (`dent_modes` `[2, b]`), so a squeeze flattens it and widens it across.
- m26: a fixed contact order (contacts sorted by pair), so collision code can change without changing a bit.
- m36: rolling friction (condim 6), pyramidal and elliptic cones, gradients included (states, controls, per-world
  friction and masses). `envs.convert.to_engine(condim6_to=4)` drops only the rolling friction. Refused with noslip,
  friction anchors, `contact_surrogate`, `foot_wrench`, deformable objects and terrain object slots.
- m37: smooth surfaces (`contact/shapes/surface.py`): one contact shape for a whole link as a signed-distance grid, against
  capsules and boxes, gradients included. A G1 with two robot hands takes 12 to 14%
  longer per step (forward + backward) than with capsules and boxes. Contacts are searched by 4 lanes a pair; the split kernels get more cache on models with surfaces. Models without surfaces keep their results bit for bit.
- m42: two smooth surfaces collide (finger on finger, a hand and a scanned tool), with up to 4 contacts. A box fixed to the
  world gives a surface its distance itself, so that thin tools lie flat on a table. With `object_size` an object's geom can
  be one of several surfaces per world. The gradients of surface contacts are exact: in the middle of a thin part the other
  shape's skin gives the direction, and a contact on flat skin moves with its shape. Parity step 54 (`parity/hoi/surfaces.py`)
  gives MuJoCo C the same contact routine: hands and tools now go through the same checks as every other scene. Three faults
  of the search are gone, for all smooth surfaces: a first small step of no length ended it above the lowest point, a step cut
  off at a box's edge could point uphill, and with the adjoint pool off the backward pass could end at another point than the
  forward pass. The grids are stored in blocks of 2 x 2 x 2 values (`surf_cells`, in place of m41's `surf_read`).
- 29 Dec 2026, no new version: hundreds of smooth surfaces in one model, such as 1,200 scanned tools, one per world. Above 64 MB
  of grids the tables go to a file beside the compiled library instead of its source text (`DK_SURF_FILE=1`: always). Same
  numbers; models below that size keep their code.
- `Task.fk_closed = True` or `DK_ENVS_FK_CLOSED=1` (off by default; SuperPlay turns it on for the G1): the gradient of the
  tasks' JAX kinematics in closed form from the saved frames, for models with at most one joint per body; 2 to 3% per
  update for a G1 with two hands, changes the last digits.
- `DK_ENVS_CUDA_FK=1` (opt-in, default `0`): runs `jax_ffi.kinematics` CUDA forward kinematics inside `Task.frames`
  instead of pure-JAX body-tree walks (faster compile and step on B200; default off since GH200 backward scatter is
  slightly slower).
- `PhysicsParams(invweight0="per_world_mass")` now supports models with 65 to 128 bodies (`nb128` / `nv128`): its
  lightweight free-body mass path does not use the 64-bit subtree masks of full `invweight0="per_world"`.
- `nv128` (`NV > 64`): reuse the cached dense Cholesky factor (`chol_resolve_dense`) across Newton iterations when
  constraint zones do not change (`zsame`), and emit `tree_solve_packed` as compact per-slot loops instead of unrolled
  straight-line code (eliminating register spills and I-cache misses in `k_adjoint`).

Bigger models:
- m12: more than 256 collision shapes (terrain scenes up to 254).
- m16, m17: up to 511 contacts and 4,095 constraint rows per world.
- m19: up to 16 child bodies per body.

Code layout (the compiled code is unchanged):
- The six largest `.cuh` files are split by topic: `step_core` (`engine/forward/{step_defs,collide,rows,hessian,substep_pre,substep_post}`),
  `adjoint_core` (`engine/backward/adj_{tree,solves,contacts,substep}`), `ccd_core` (`contact/ccd/{ccd_geom,gjk,epa,box_box_ccd}`),
  `convex_ccd` (`convex_ccd{,_defs,_adj}`), `terrain_device` (`terrain_{device,native,rays}`), `noslip` (`noslip_{fwd,adj,ell}`).
- Removed: the slower side of A / B switches nothing set (`DK_UNIFORM`, `DK_JTF_GATHER`, `DK_JV_VEC`, `DK_HESS_DOFPAR`,
  `DK_GRAD_COST`, `HF_DEEP_CCD`, ...) and the tree engine's terrain contact sort, which every build replaced.
- The equality rows are in the engine's text under `#if FEAT_EQUALITY` / `FEAT_CONNECT` instead of string edits in `equality.py`.

Fixes:
- m38: two faults of m37. With `DK_ADJ_GEOM_POOL` off (the default), contacts with a smooth surface gave NaN gradients (about 98%
  of worlds in trained play of a hand): nvcc took two numbers of the contact's point for undefined. With `DK_ADJ_GEOM_POOL=1`,
  models with tendon limits did not compile.
- 28 Dec 2026, no new version: a terrain build in the default heightfield mode (`TerrainConfig(mode="analytic")`) did not
  compile (`MESH_GTYPE` undefined in the adjoint, since 22 Dec). `mode="native"` builds are unchanged.
- 26 Dec 2026, no new version: gradients are exact by default for servos at their force limit (`clamp_kv=1`; the default was 0, MuJoCo Warp's
  rule, which keeps the servo's damping term there and was off by up to 197% on hands). `clamp_kv=0` gives the old
  gradients. `jax_ffi.FWD_VARIANT` is now `(1, 3)`. The forward step is unchanged.
- Rays against a robot's visual meshes (depth camera, LiDAR) could miss a hit on unevenly spaced meshes: the mesh's
  tree got deeper than the 32 entries of the traversal's stack. `robot_mesh.bvh` now keeps the depth at 31 (upstream
  PR #11 by @cmjang). mjlab's G1 was not affected (deepest tree 27, all 35 unchanged). Cached meshes are rebuilt. Check:
  `scripts/sensors/robot_bvh_check.py`.
- `jax_ffi.VARIANTS` overrides (`codegen/sources/__init__.py`, `codegen/sources/units.py`): forward attribute
  assignments on `codegen.sources` into `shims` and read `_shims.VARIANTS` dynamically in `units.py`, fixing a heap
  overflow / `AssertionError` in `dk_sizes` when callers (such as `benchmarks/diffsim/bench_nabla.py`) shrink
  `jax_ffi.VARIANTS` after the `codegen/sources` split.
- m35: models with joint, connect or tendon equalities or tendon rows together with convex cylinder pairs did not build
  after m34 (`found 2 times, expected 1`: the pre pass has a contact row line of its own); 64 of the 147 parity scenes,
  most of the hand scenes. Test model: `scripts/components/equality/models/t6_tendon_convex.xml`.
- m35: gradients with the elliptic cone and no-slip did not compile (`contact_psi_ell_core` used before its definition;
  m32 to m34).
- m34: gradients of models with convex cylinder pairs crashed the GPU in m32 and m33 (invalid reads in `k_adjoint`): the
  cylinder job pool's pre pass returned early only in builds with per-world inverse weights, the others ran on into the
  adjoint and read outside the tape (`contact/passes/contact_coop.py`).
- m33: split hinge/slide integration and `__noinline__ integrate_root` across `__syncwarp()` at the end of
  `substep_post` (`engine/forward/step_core.cuh`), working around a `ptxas 12.9` `sm_90` uniform-register miscompile
  triggered on plain G1 (`g1_train.mjb`) in `m32` where `integrate_root` clobbered `UR4` (`&s`) before sibling lanes
  read `s.qvel` (0 `compute-sanitizer` errors; bitwise identical to `m31`).
- m7: gradients of ellipsoid contacts are right in every direction (were 98.8%); models of 55 to 64 joints fit in
  fast memory in double precision.
- m8: no gradient crash with converged collision. m11: gradient checks of large mesh scenes start and run.
- m27: with deferred contact pairs, the split forward's last kernel computes the geom poses itself (it read stale
  ones for the shape modes' Jacobian columns).
- m28: the elliptic cone with the cylinder job pool (`DK_CY_POOL=1`).
- m31: heightfield gradients with sorted contacts (the contacts' terrain elements were not sorted along); the cylinder
  job pool on models beyond 64 dofs (GPU crash) and with no-slip, per-world gains or sole thickness (did not build);
  per-joint limit `solref` / `solimp` (did not build since m30).
- Sensor build cache (`sensors/raycore.py`): cache key now hashes `nvcc --version` plus XLA FFI and OptiX header
  contents under `-I` (preventing stale `.so`/`.ptx` reuse across CUDA, JAX, or OptiX upgrades) and cleans up
  temporary build outputs on failure.
- `parity/hoi/ph_assets.py`: `quat_of(R)` now uses Shepperd's method instead of `copysign` on skew entries, fixing
  wrong quaternion signs for 180° rotations about oblique axes.
- Post-reorganization crash fixes: updated stale `_assets` imports in `setup.py` and `tools/fetch_assets.py`; fixed
  `queries/dynamics/device.py` per-world gravity builds (deleted `world_forces.ROOT_GRAV` -> `FEAT_WORLD_FORCES`);
  restored `sensors/rays/optix/optix_rays.py:mesh_ranges` for OptiX robot scenes; fixed `testing/checks.py`
  `with_adj_bounds` import; fixed `codegen/ffi_common.py` stale `sources._tree_chol_info` call (`tree_chol=None`);
  and removed dangling `del equality, tendon` in `components/bodies/inertials.py`.

- Making a new scene fast: `docs/speed.md` tells which speed setting helps in which situation, and
  `scripts/profile/tune.py` finds it for a scene or a training command: it drops the settings that leave the generated code
  as it is, times the others one per GPU and prints the line to keep. A task can carry its settings itself
  (`envs.Task.knobs`, names in `config.SPEED`; the environment wins).

Faster, with bitwise the same results:
- m41: smooth surfaces read the 27 values around a point of their distance grid with one wait for memory instead of nine
  (`surf_read`). Same bits, in float32 and float64. G1 with two exact hands, 1,024 worlds: 2 to 2.5% less time per forward
  control step on four hand models, 0.7 to 1.1% per training update; Play2Perfect with one hand: 0.1 to 0.8%.
- m45: soft contact laws (`dent_law`) also on the elliptic cone, so that they work with friction anchors (`DK_ANCHOR`):
  a soft object can be held without creep. Both stay opt-in. In a rubber cable pulled through a tight slot
  (`scripts/components/bodies/cable_check.py`) the pull is within 1% of friction times the walls' force. With a law on a
  capsule-box pair, a capsule across a box's edge keeps both contacts in float32, where it could lose one for a step.
  Fixed: since m44, models with a law and sphere-box or capsule-box contacts did not build. Models without laws run the
  same code as before.
- m44: the contact gradients of boxes, capsules and exact hand shapes run in kernels of their own by default
  (`DK_ADJ_GEOM_POOL=1`; `0` compiles them into `k_adjoint` as before), and on models up to 128 dofs instead of 64.
  Play2Perfect with one hand and exact shapes at the default settings: 268.9 -> 150.2 ms per update. Same bits, except with
  smooth surfaces, whose gradients round differently (at most 2e-14 in the 336 parity scenes the pool reaches, float64). Takes `worlds x substeps x contacts x 0.4 kB` of GPU memory.
- m43: the backward's triangular solves go 8 columns at a time on models with 49 to 64 dofs too (`DK_ADJ_TRI_BLOCKED_64`, on
  by default; 33 to 48 dofs had it). Same bits, in float32 and float64. G1 with two exact hands, 1,024 worlds: `k_adjoint`
  21% faster on Dex5-S and Sharpa W01 (4 to 5 ms, a bit over 1%, per training update), 1% on Sharpa W02 and Dex5-1 (nothing
  measurable in training).
- m40: the dynamics queries (`queries.dynamics`: mass matrix, Jacobians, kinematics) can be recorded into XLA's CUDA
  graphs. A training loop that called them left the graph at every step. Same results (706 of 706 logged values of 60
  updates). With `DK_ENVS_CUDA_FK=1` (the tasks' kinematics from the engine) a G1 with two hands trains at 366 instead of
  385 ms per update; with the JAX kinematics, still the default because the digits differ, at 373.
- Checks: `scripts/api/jax_ffi_check.py` ended with an illegal instruction because the test program's contact buffer had 8
  instead of 12 words per contact. Its `api` section passes again. `bitwise` and `timing` still compare with the
  removed tree engine and need a port.
- m39: rewards that read the contacts (`step(..., contacts=True)`) no longer make a rematerialized rollout run every
  forward twice: the contact table has a checkpoint name now, so `remat_policy()` saves it. The JAX kinematics
  (`envs/kin.py`) splits qpos and qvel into columns once; a slice per joint gave a padded array per joint in the
  gradient. Training a G1 with two hands on a GH200, 1,024 worlds, ms per update: Dex5-S `562 -> 389`, Sharpa W01
  `547 -> 376`, W02 `460 -> 326`, Dex5-1 `460 -> 329` (the first change alone: 401, 392, 338, 334; measured with the
  engine of `feat/surface-pairs`, before and after these two changes). All 706 logged values of 60 updates are equal. Play2Perfect with one hand never ran its forward twice and gains 1 to 2%. The generated CUDA
  code is unchanged. `PERFORMANCE.md` tells how to profile the engine and training.
- 26 Dec 2026, no new version: models of 49 to 64 dofs factor the solver's matrix in blocks by default
  (`DK_FOREST_CHOL_BLK=auto`; it was opt-in and equal to rounding). A training update of a G1 with two hands (64 dofs)
  takes 474 instead of 718 ms on a GH200.
- 26 Dec 2026, no new version: models above 64 dofs whose solver matrix is more than 75% full use the same kind of blocks
  instead of the sparse factor (`DK_NV128_HCHOL=auto`). Two arms with hands (71 dofs) on a GH200, 1,024 worlds: steps 1.5x
  faster with Play2Perfect's training settings (1.3x with the defaults), steps with gradients 1.4x. Results change in the
  last digits; ten two-arm scenes match MuJoCo C as before.
- m35: the backward pass of mesh contacts goes through the job pool of the cylinder contacts (`k_cyp_job`: the dual passes
  of all worlds and substeps side by side) instead of one contact after the other inside `k_adjoint`, where the GPU
  waited for the world with the most mesh contacts. GH200, 1,024 worlds, forward + backward against `main` before it:
  `cyl_mesh.xml` `20.7 -> 4.6 ms`, `margin_mesh.xml` `63.1 -> 11.4 ms` (room for 128 contacts; `28.1 -> 6.4 ms` at the
  default 32). States bitwise the same; gradients of mesh-mesh contacts within rounding (at most 4e-6 relative in
  float32). Models without mesh contacts keep their code or gain an unused branch (`margin_convex.xml` `34.7 -> 34.8 ms`).
- m34: gradients of box-box contacts from native collision, of convex cylinder and of mesh contacts. The lanes of a warp
  took their workspace slots (`CyWsSlot`) one after the other and ran on alone from there (1.0 to 1.7 of 32 lanes
  active); now each starts at a slot of its own. GH200, 1,024 worlds, forward + backward against m33: boxstack
  `7.00 -> 2.58 ms`, S1 `41.7 -> 16.5 ms`, S3 `9.29 -> 6.80 ms`, `margin_mesh.xml` `150 -> 71 ms`; against m31 (m32 and
  m33 crash, see above) `cyl_ccd.xml` `9.4 -> 3.5 ms`, `cyl_mesh.xml` `46 -> 24 ms`, `margin_convex.xml` `61 -> 40 ms`.
- m34: `k_ccd` gets a queue per collision routine (`step.defer_queues`), so that a warp doesn't run the box-box and the
  capsule-box code one after the other, and fewer than 32 pairs per warp while that makes at most 4 warps per SM
  (`CCD_WARPS`), since a warp takes as long as its slowest pair. The split of an SM's memory into shared memory and L1
  goes with each launch (`DK_LAUNCH`) instead of being set on the kernel. GH200, forward + backward against m33: P2P
  `-1.0%` (1,024 worlds), `-1.7%` (2,048), `-1.4%` (4,096), training `106.4 -> 105.8 ms/upd`; forward of boxstack
  `-4.7%`, of S3 `-1.9%`.
- m33: GH200 (`sm_90`) Tier 2 bitwise CUDA optimizations (100% `uint32` bitwise identical to `m31` on P2P and plain
  G1, 0 `compute-sanitizer` errors, zero new user knobs):
  - Fast `k_pre_a` Phase 1 (`engine/assembly/source.cuh`, `engine/forward/{step_core,engine_host}.cuh`,
    `engine/capacity/nb64.py`, `contact/passes/defer_cyl.py`): pose-only `fwd_body_pos` (all `NB <= 128`), skip dead
    global `s.M` / `s.zero` clears and `s.qvel` load, and `#if !CV_DEFER` guard on `cv_defer`/`cv_defer_cyl` so dead
    narrow-phase code compiles out (`k_pre_a` `106r -> 64r`, 0 local spills).
  - Collision & pooled-adjoint spill elimination (`contact/shapes/{prim_collide,box_box}.cuh`,
    `engine/assembly/contact_hooks.py`, `contact/passes/adj_geom_pool.{cuh,py}`, `step_core.cuh`): inline `box_pair`,
    `cb_segs_t`, `agp_cb_run`, `agp_bb_run`; branchless `dk_sel3` + unrolled face/inner loops in `sphere_box` /
    `capsule_box` (`k_agp_cb` `142r -> 125r`, `-97.6%` local spills); unrolled `3x3` edge-cross loop and `bb_clip` /
    `bb_slot_t` inlining in dedicated collision kernels (`k_ccd` `RF`, `k_agp_bb` `D1` when `DK_ADJ_GEOM_POOL=1`)
    while preserving out-of-line `bb_slot_t` / `bb_clip_ool` inside `k_adjoint` when `DK_ADJ_GEOM_POOL=0`.
  - Warp-uniform loop conditions (`UNIFORM()` in Newton and adjoint substep loops), direct 6×6 `L_Q` solve for
    arbitrary standalone free bodies (`components/bodies/free_gyro.{cuh,py}`), Programmatic Dependent Launch overlap
    (`DK_PDL=1` on `sm_90`/`sm_90a`, `nvcc >= 12.4`) for `k_pre`+`k_ccd` (with aligned shared-memory carveout at
    small batch sizes) and `k_agp_bb`+`k_agp_cb`+`k_adjoint`, counter zeroing without tiny `cudaMemsetAsync` calls,
    and warp-parallel finite checks in `k_diag_bwd`.
  - Combined on GH200 (vs `m32`): P2P fwd+bwd **`-13.9%` @ 1k (`1.454 -> 1.253 ms`)**, **`-9.4%` @ 2k (`2.195 ->
    1.988 ms`)**, **`-10.5%` @ 4k (`4.207 -> 3.765 ms`)**; SuperPlay E2E training **`113.0 -> 105.9 ms/upd` (`-6.3%`,
    `~+11.7%` total over `m31`)**; plain G1 **`-3.0%` (`0.791 -> 0.767 ms`)**; G1+box **`-10.6%` (`1.351 -> 1.208 ms`)**;
    `boxstack` / `S3` (65 DOF) / `S1` (113 DOF): forward `1.6%–4.5%` faster, 0 regressions.
- m32: GH200 (`sm_90`) Tier 1 bitwise CUDA optimizations (verified 100% `uint32` bitwise identical forward + backward on
  `p2p_tools` `NV=36, MAXCON=64, NEFC=320`):
  - Compile out `Hand::big` fallback in `post_world` (`engine/forward/engine_host.cuh`) when `SimN` covers full
    capacity (`SPLIT_NCON >= MAXCON && SPLIT_NEFC >= NEFC`) and raise `SPLIT_NEFC` cap for `MAXCON == 64` from 256 to
    384 (`step_core.cuh`), cutting `k_post` I-cache stalls (`17.7% -> 13.7%`) and local spills (`424 -> 264 B` stack;
    `-8.3%` @ 1k, `-12.3%` @ 2k, `-12.0%` @ 4k fwd).
  - Drop `-DDK_FOREST_HESS_UNROLL=0` holdback on `sm_90`/`sm_90a` (`codegen/cuda.py`; `-2.7%` to `-3.6%` fwd).
  - Enable `DK_ADJ_TRI_BLOCKED_WIDE` by default for `36 <= NV <= 48` (`solver/linalg/linalg.py`; `-4.8%` @ 1k,
    `-6.9%` @ 2k, `-8.7%` @ 4k bwd).
  - Combined on GH200: **`-8.1%` (1k), `-10.7%` (2k), `-11.8%` (4k)** engine fwd+bwd, and **`+4.75%` (`+13.1k/s`,
    `-5.38 ms/upd`, `276.4k -> 289.6k/s`)** end-to-end SuperPlay `p2p_tools_readme.toml` training throughput at 1,024w.
- m10: cylinder and box contact gradients use the whole warp (backward 2.2x faster with cylinders, 1.5x with a cube).
- m13, m15, m18, m22: speed switches for Play2Perfect training (`DK_FFI_CMDBUF`, `DK_IW_HOIST`, `DK_CY_POOL`,
  `DK_CCD_NT`, `DK_DEFER_CYL`, `DK_CONTACT_ROLL=1`): 458 -> 308 ms per update at 1,024 worlds, then a faster forward
  solve with many contacts, a smaller backward kernel and cheaper friction anchors. m26: 12% faster updates with box
  contacts batched across worlds.
- m30: pooled box-box and sphere/capsule-box contact-geometry adjoint (`DK_ADJ_GEOM_POOL=1`, opt-in, `nv <= 64`): lifts
  those dual passes out of `k_adjoint` (255 -> 181 regs, 1,632 -> 368 B stack, 358 -> 244 KB SASS; ~86 MB pool VRAM
  per 1,024 worlds at 3 substeps). P2P training updates 23% faster at 1,024 worlds and 32% at 2,048; `bench_diffsim`
  gradient 1.39 -> 1.55 M steps/s (1,024) and 1.39 -> 2.07 M/s (4,096) bitwise on m28 switches, 2.68 / 1.70 M/s
  (1,024) and 4.22 / 2.59 M/s (4,096) with P2P's full switch set.
- m31: Play2Perfect's switches are the default and their older paths are removed (`docs/configuration.md`, "Removed"):
  `DK_FFI_CMDBUF` (still off with `DK_ANCHOR` or BAM), `DK_IW_HOIST`, `DK_CY_POOL`, `DK_DEFER_CYL`, `DK_SORT_CONTACTS`,
  `DK_CONTACT_ROLL=3`, `DK_CCD_DOUBLE` and the sm_90 hold-backs. Changes rounding against m30's defaults. Runs that set
  `DK_CONTACT_ROLL=1` must unset it.

Tooling:
- `tools/check.py`: the checks to run before every commit, also run by CI. Its import check (`scripts/codegen/tidy_imports.py`)
  removes unused and repeated imports and reports missing names and names imported through a file that only passes them on.
- `jax_ffi.OVERFLOW_CONTACTS`, `OVERFLOW_ROWS` and `NONFINITE_*` are back in `jax_ffi` (an earlier cleanup dropped them); `jax64.model` and
  six scripts read names that no longer existed (`scripts/{api,components/actuators,engine,orin,queries}`).
- The code timeline draws imports to folders and outlines subfolders; files directly in `src/nablaengine/` are their own area.
- `nablaengine.solver` is now `nablaengine.engine.solver` (only the engine uses it); a built wheel holds every `.cuh`
  (`sensors/rays/optix/optix_rays.cuh` was missing).
- `source_check.py` runs again (it looked for `source_matrix.py` in its old folder) and says IDENTICAL when no text changed.
- `source_matrix.py` finds `docs/configuration.md` again (since the scripts moved it tried every switch at `1` only).
- `examples/hand_grasp.py`: a hand on an arm closed on a tool, with the gradient checked against finite differences.
- `parity/`: a ladder of scenes from one object on a table to two hands and the G1 among furniture, run against
  MuJoCo C in float64 (one step, free run, gradients against finite differences), and the status board
  (`parity/report/status.py`).
- `parity/bench_diffsim/`: speed against MJX, MuJoCo Warp (also with the backward pass of pull request #1535 and as
  ∇PO patches it), Genesis, DiffMJX and MuJoCo C (finite differences) on Play2Perfect's scene, with a gradient check
  against MuJoCo C.
- `nablaengine.config` and a documented list of every switch (`docs/configuration.md`); CI generates the engine's
  code for every model, option and switch and diffs it against the base branch.
- Structural refactor (bitwise identical generated CUDA): split large modules into packages — `envs/convert/`,
  `sources/` (with `ffi_shims.cuh`), `dist_query/` & `dyn_query/` (with co-located `shims.cuh` and separate build,
  JAX, and PyTorch APIs), and `model/capability/` (declarative rule tables for tree and forest checks).
- Major architecture cleanup & domain reorganization (0 diffs across 3,056 `source_matrix.py --quick` forest cases):
  - Removed legacy `g1_engine` (tree engine) and collapsed all 262 `// @if FOREST` switches across core `.cuh` files
    (`engines.py` kept as a forest-only compat shim), plus removed the PyTorch mirror (`torch_ffi`, `_torch_build`,
    `*_torch_api`, `torch_rays`), BAM servo model (`actuators/bam*`, `bam_hooks*`), `contact_grad` (`contact_vjp`),
    `identity.py`, and `_optional.py`; moved `warp_physics.py` and `adjoint_groups.py` under `benchmarks/` (keeping
    `testing/reference/jax64.py`).
  - Reorganized `src/nablaengine/` by physics domain (`components/`, `contact/`, `solver/`, `engine/`, `queries/`,
    `sensors/`, `envs/`, `model/`, `codegen/`, `data/`, `testing/`) with `README.md` markers for extended/standalone
    modules (`spatial`, `muscle`, `equality`, `foot_offset`, `queries/distance`, extended `sensors/`).
  - Mirrored `scripts/` 1-to-1 with `src/`, grouped `parity/hoi/scenes/` into `{primitives,hands,terrain,clutter,datasets}/`,
    and moved `parity/bench_{diffsim,mimic}` → `benchmarks/{diffsim,mimic}`.
- Cleanup, no change to the generated GPU code: removed what the PyTorch and tree-engine removals left behind
  (`examples/train_bptt.py`, the PyTorch half of `nablaengine.envs`, `scripts/envs/kin_bench.py`,
  `forest_terrain_check.py`, `contact_forces_check.py`, the identity manifest), the Jetson Orin files, unused functions
  and unreferenced result files. 17 check scripts that no longer started after the folders were renamed run again, and
  the paths in the docs, `scripts/verify.sh` and `THIRD_PARTY_NOTICES.md` are right again.
- The repo's top level is smaller: `CONTRIBUTING.md` is in `.github/`, `requirements-lock.txt` in `scripts/`,
  `codebase_timeline.html` in `docs/`. `requirements.txt` is gone (`pyproject.toml` and the lock hold the same versions), and so
  is the `torch` extra, whose interface was removed before.
- Only `config.py` is left at the top of the package (generated code unchanged). Imports move without a shim:
  - `nablaengine.terrain` → `nablaengine.contact.terrain`, `nablaengine.params` → `nablaengine.engine.per_world.params`,
    `nablaengine.object_geometry` → `nablaengine.queries.object_geometry`.
  - `nablaengine.jax_ffi` is a folder (`library`, `calls`, `vjp`, `terrain`, `counters`, `physics`) with the same names.
  - `nablaengine.engines` is gone: `engines.prefer_forest(m)` → `model.topology.no_com_body(m)`. `DK_ENGINE` is a removed
    knob: `auto` and `forest` are accepted, `tree` raises.
- Domain DAG decoupling (0 diffs across 2,653 `source_matrix.py --quick` cases):
  - Extracted pure `MjModel` query helpers out of `engine/forward/step.py` and `engine/assembly/model_hooks.py` into
    `model/topology.py`, moved `contact_row_line()` to `codegen/text/patch.py` and `capbox_segs_source()` to
    `contact/terrain/capbox_dual.py`, cutting `contact -> engine` back-edges from 23 to 5 and `components -> engine`
    from 10 to 1.
  - Moved misplaced modules to match their callers: `codegen/shared.py` → `model/shared.py` (eliminating
    `codegen <-> engine` and `codegen <-> components` cycles), `engine/assembly/dual.{py,cuh}` →
    `contact/ccd/dual.{py,cuh}`, and `components/bodies/rigid_body.{py,cuh}` → `engine/assembly/rigid_body.{py,cuh}`.
  - Extracted `resolve_model()` into `codegen/ffi_common.py` (re-exported as `jax_ffi._model`) so `codegen` and
    `queries/dynamics` no longer import `jax_ffi` at runtime.
- Post-reorg cleanup, deduplication & `units.py` rewrite (0 diffs across 2,653 `source_matrix.py --quick` cases):
  - Removed 11 dead/dual-engine files (`contact/friction/torsional.py`, 7 `*_common.py` tree-engine remnants, and
    collapsed `queries/contact_forces/{common,forest}.py` into `queries/contact_forces.py`) plus dead PyTorch/tree
    helpers across `capacity_diag.py`, `raygrad.py`, `defer_cyl.py`, `model/shared.py`, `source.py`, `layout.py`,
    `convex_ccd.py`, and `ffi_common.py`.
  - Deduplicated 15 `MjModel` query copies into `model/topology.py` and unified repeated helpers in `codegen/cuda.py`
    (`_parse_reg_cap`, `defined_macros`), `jax_ffi.py` (`_pool_reserve`), `sensors/rays/jax_rays.py`, and
    `model/shared.py` (`loader(..., async_stream=True)`).
  - Rewrote `codegen/sources/units.py` with a structured `_BuildCtx` dataclass and clean build stages; renamed the
    inverted CCD pair (`contact/ccd/{ccd,cylccd}` -> `box_box_ccd` / `convex_ccd`); updated `AGENTS.md`.
  - Dropped dead `forest=False` branches across `engine/assembly/`, `solver/linalg/`, and `codegen/cuda.py`; split
    contact/CCD hooks out of `engine/assembly/model_hooks.py` into `engine/assembly/contact_hooks.py` (deleting 4 dead
    tree-engine patch tables); removed misleading `topology as step/model_hooks` aliases; extracted shared ray
    primitives (`tr_div`/`tr_quad`/`tr_box`/`tr_tri`) into `contact/terrain/ray_prims.cuh`; fixed stale `g1_engine` /
    `_optional` imports across `scripts/` and `benchmarks/bench/adapters/dk.py`; replaced star-import compat shims to
    keep CI `pyflakes` clean.
  - Updated documentation (`README.md`, `docs/engines.md`, `docs/api.md`, `docs/actuators.md`, `docs/install.md`,
    `docs/robots.md`, `docs/sensors.md`, `docs/terrain.md`, `docs/verification.md`; removed `docs/api_torch.md`) for the
    single unified JAX engine, and removed remaining dead `torch_ffi` / `torch_rays` paths across 18 check scripts under
    `scripts/`.
- Cluster scripts take paths from `$SCRATCH` and `$USER`; recorded results write them as `$SCRATCH` and `$HOME`.
- Python check & benchmark cleanup: shared CLI / stats / CUDA probe harness (`scripts/_check_util.py`), unified NumPy
  `quat_mul` (`nablaengine._shared` and `benchmarks.bench.adapters.base`), generalized heightfield `drop_shapes()`
  (`scenes27`/`29`/`31`), shared `nvidia-smi` `Sampler` (`benchmarks/bench/protocol.py`), and stdlib/NumPy swaps
  (`int.bit_count()`, `jnp.cross`, `np.percentile`).

## 1.0.5

- Experimental: the PyTorch interface on Apple GPUs (Metal). On macOS 14 or later on arm64,
  `nablaengine.torch_ffi` runs the engine on the Mac's GPU with CPU tensors, selected automatically
  (`DK_BACKEND=cuda|metal` overrides); the engine's source is translated to Metal and compiled on first use, no CUDA
  toolkit or Xcode needed (the Command Line Tools are). `python -m nablaengine.metal.check` checks an installation
  against MuJoCo C. On an M4 Pro, the G1 at 4096 worlds: 138k env-steps/s forward, 103k forward + backward. The JAX
  interface stays CUDA only. `docs/api_torch.md`, "Apple GPUs (Metal)".
- Experimental: `nablaengine.mlx_ffi`, the engine's step on MLX arrays on Apple GPUs (`pip install "nablaengine[mlx]"`,
  no PyTorch): `init`, `step` (differentiable with `mx.grad` / `mx.vjp` in `qpos`, `qvel`, `ctrl`) and `forward`,
  bitwise `torch_ffi`'s results on Metal.
- `examples/train_bptt.py`: a DMC policy learned by backpropagation through time, on either backend.
- Fix: on forest models the library's kinematics kernels do not cover (several trees, free bodies other than body 1,
  slides: `info["kinematics_error"]`), `torch_ffi.kinematics` and `torch_ffi.step` / `forward` / `backward` with
  kinematics ran those kernels anyway (wrong outputs, non-finite gradients). They now use
  `nablaengine.dyn_query`'s kinematics, as `jax_ffi` does; an entry that cannot raises `ValueError`.
  `nablaengine.dyn_query` now takes `PhysicsParams` `body_inertial`. With per-world masses, a subtree lighter than
  mjMINVAL takes its body's COM as `subtree_com` (as MuJoCo) instead of NaN.
- Fix: the `PhysicsParams` fields `foot_offset` and `sole_thickness` together failed to build (`RuntimeError`).
- Fix: `torch_ffi.init()` without a model loaded the cached library of the default model even when `$DK_ENGINE`
  selected the other engine; it now uses (or builds) the library of the engine `$DK_ENGINE` selects.
- Per-world actuator gains on the forest engine: the `PhysicsParams` fields `actuator_kp` and `actuator_kv` (one
  value per actuator, `PhysicsParams(..., nu=model.nu)`) set each position servo's kp and kv, as MuJoCo with
  `gainprm` / `biasprm` changed, with gradients. Against float64 MuJoCo C (a hand scene with saturated servos, the
  G1), median relative error: forward 4.2e-7 / 5.4e-7, kp gradients 5.8e-7 / 1.8e-6, kv gradients 7.2e-7 / 2.7e-6.
- Experimental: `DK_FOREST_FUSED=1` builds the forest engine's FFI forward as one kernel per control step
  (`k_substep`) instead of two kernels per substep, for small batches. RTX 3090, ms per control step: G1 0.45 ->
  0.41 at 1 world, Allegro hand + cube 1.41 -> 1.25 at 64 worlds and 1.94 -> 1.62 at 256; slower from a few hundred
  worlds on (G1 at 4096: 2.65 -> 8.60). Not bitwise with the default forward on every model (float32 rounding).
  Refused with the tree engine, `DK_FOREST_LATENCY=1`, noslip and more than 64 dofs. Off by default.
- `DK_FOREST_LATENCY=1` also builds for models with mesh pairs (it raised `ValueError`): `k_pre` collides them itself.
  Revo3 hand + cube on a V100: forward -6% at 1 world, -31% at 16, -27% at 64; the same bits.
- The FFI library build runs at most one nvcc job per 3 GB of available host memory by default (it used every
  CPU, which could exhaust host memory); `DK_BUILD_JOBS` still sets the count. A build killed by the system names
  `DK_BUILD_JOBS` in its error.
- Experimental: `DK_FOREST_BAM_C2=1` runs the forest engine's BAM adjoint pass through M(q) as channel-2-only sweeps
  (a faster backward). Off by default.
- Experimental: `DK_FOREST_REUSE_SMALL=1` re-uses the forest engine's Newton factor for models with at most 32
  dofs (`chol_solve_small`), with results bitwise those without the re-use. Off by default.
- Experimental: `DK_ADJ_STAGE=auto` uses `2` on the forest engine for models without contacts between two moving
  bodies (the same gradients bitwise, a smaller adjoint), else `3`. The default stays `3`.
- Experimental: `DK_FOREST_TREE_CHOL=mass|1`, the tree-sparse Cholesky in the forest engine (one-tree models,
  at most 64 dofs); `DK_TREE_CHOL_EMIT=recip` emits it with reciprocal pivots. Off by default.
- Fix: `scripts/orin/smoke.py` runs from the public tree (it imported a script that is not included).
- Docs: any nonzero `normal` also freezes near-parallel capsule-capsule contacts' segment parameters (`docs/api.md`).
- The PyPI workflow also runs when a GitHub release is published.
- Cleanup of docstrings, comments and example output paths.
- Fix: `set_terrain` and the ray sensors default to this process's GPUs, so one process per GPU with
  `jax.distributed` works.
- Fix: warp synchronisation at the entry of the tree-sparse Cholesky factor and solve (`DK_FOREST_TREE_CHOL`; a
  latent race, results unchanged).

## 1.0.2

- Available on PyPI: `pip install nablaengine`; the wheel includes the default fixtures (the G1 model and the corpus
  `mf_s0`), so the quick start runs without a checkout.

## 1.0.1

- Pollen Robotics' Microduck (20 dofs, XL330 servos) as an engine model, with BAM servo checks
  (`scripts/bam_check.py --model microduck`). Contributed by @ryougi1201 in #3.
- README: an overview of the supported scenes.

## 1.0.0

- **Forest engine**, now the default for every model: several kinematic trees, hinge and slide roots, motors and
  affine actuators, Euler, joint springs, gravity compensation, up to 64 bodies. `DK_ENGINE=tree` or
  `engines.prefer_tree(m)` keeps the G1 engine for G1-class models (`docs/engines.md`).
- Contact geoms: cylinders, ellipsoids and convex meshes; contact margins; noslip (pyramidal cone).
- Per-joint limit and per-dof frictionloss solref / solimp; MuJoCo's direct solref form.
- Joint and connect equality constraints, fixed tendons (`docs/equality.md`).
- Contact forces, contact materials, gradients of the contact output (`contact_grad=True`).
- Per-world parameters: masses, inertias, COM offsets, gravity, external wrenches, foot and physics parameters,
  inverse weights (`docs/api.md`).
- Dynamics queries: mass matrix, bias force, point Jacobians with their VJP (`nablaengine.dyn_query`).
- Actuator models: torque-speed limits (`init(actuator="unitree_g1")` or a `motor.MotorLimits`) and the BAM servo
  model for Dynamixel XL330 servos (`init(actuator="bam")`, parameters from Rhoban's BAM; `docs/actuators.md`).
- Sensors with gradients: depth camera, LiDAR, height scan and IMU, per-world objects and their geometry
  (`nablaengine.sensors`, `nablaengine.object_geometry`, `docs/sensors.md`).
- Capacity: `init(max_contacts=, max_rows=)` raise the per-world contact and constraint-row limits.
- DeepMind Control Suite and Brax tasks and a MuJoCo model converter (`nablaengine.envs`, `docs/envs.md`).
- Capability codes that name what a refused model needs (T0-T14, H codes).
- Fix: implicit integration of standalone free bodies includes MuJoCo's gyroscopic term (off by default on sm_90
  until verified there).
- Experimental: models with 65-128 dofs or more than 64 bodies; contact supports beyond 32 dofs; margins on convex
  pairs; spatial tendons; muscles and activation dynamics; distance queries (`nablaengine.dist_query`);
  contact-gradient surrogates (`cone_mu`, `impulse_clip`); per-world frictionloss; foot offsets and sand on terrain;
  `DK_FOREST_CHOL_BLK`, `DK_FOREST_LATENCY`, `DK_MIDPHASE`, `capacity_diag`; Jetson Orin build notes
  (`docs/orin.md`); JAX 0.4.38.

## 0.2.0

- **Other robots.** Models of the engine's class beyond the G1:
  - 7 to 64 dofs (the G1 has 35) and up to 8 children per body (quadrupeds);
  - joint damping and frictionloss;
  - box-box contacts following MuJoCo Warp's general convex collision (GJK, EPA, multi-contact clipping), with an
    exact adjoint;
  - `init(com_body=...)` names the body of the per-world COM offset.

  Validated against MuJoCo Warp and float64 MuJoCo on the Unitree Go1, Go2, A1 and H1, ANYbotics ANYmal C, Boston
  Dynamics Spot, Booster T1, ROBOTIS OP3 and Berkeley Humanoid (`docs/robots.md`, `docs/api.md` Other robots).
  `scripts/robots/` exports and checks a model. The G1's builds are unchanged (bitwise).
  The Unitree H1 was first brought to the engine by @ShaoxiongYao in #1; 0.2.0's implementation supersedes it.
- **Terrain.** Static boxes and heightfields shared by every world, uploaded at run time without recompiling:
  - MuJoCo's closed-form box contacts;
  - two heightfield contact modes (analytic sample points, or MuJoCo's prisms measured exactly);
  - the adjoint;
  - a height scan (`raycast`, as mjlab's `RayCastSensor`).

  Available in PyTorch and JAX (`init(terrain=TerrainConfig(...))`, `set_terrain`; `docs/terrain.md`). Checked against
  MuJoCo Warp with `scripts/terrain_check.py` on the committed scenes `fixtures/mjlab/g1_terrain_*.mjb`.

## 0.1.0

First release.

- The fused CUDA engine for the Unitree G1 (mjlab model): one control step for thousands of worlds per call, with
  MuJoCo's physics and an analytic adjoint of the step.
- JAX interface (`nablaengine.jax_ffi`, `docs/api.md`, extra `nablaengine[jax]`) and PyTorch interface
  (`nablaengine.torch_ffi`, `docs/api_torch.md`, extra `nablaengine[torch]`), with bitwise the same results; the
  PyTorch one needs no JAX and runs a library built once per GPU architecture.
- Diagnostics on the device, including worlds beyond the contact (64) or constraint-row (192) capacity, whose extra
  contacts / rows are dropped: counted and flagged, with optional warnings (`set_overflow_warnings`).
- Verification against MuJoCo Warp, float64 MuJoCo and MJX (`scripts/verify.sh`, `docs/verification.md`) and the
  benchmark harness (`benchmarks/`).
