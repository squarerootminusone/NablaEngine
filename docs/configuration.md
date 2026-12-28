# Configuration

Physics comes from the model, the `init()` options and the per-world parameters (`docs/api.md`), not from these
knobs. Which of them make a new scene faster: `docs/speed.md`. There are two kinds of `DK_*` knobs:

- **Environment variables**, read by Python at build or run time.
- **Compile-time switches**, C preprocessor macros (`-DNAME=VALUE`) of the CUDA source. They act only in a build that
  passes them; exporting one as an environment variable does nothing. The FFI libraries use the defaults.

"Changes results?" compares with the default build: **no** means bitwise identical outputs, tape and gradients;
**rounding** means float32 rounding differences only; **yes** means different results.

## Environment variables

### Build and toolchain

| variable | default | effect | changes results? |
|---|---|---|---|
| `NVCC` | `$NVCC`, `nvcc` on `PATH`, `$CUDA_HOME/bin/nvcc`, pip `nvidia.cuda_nvcc`, `/usr/local/cuda/bin/nvcc` | nvcc for every build; use CUDA 12.x (sm_120 needs 12.8+) | yes (another nvcc gives other binaries) |
| `CUDA_HOME` | unset | `$CUDA_HOME/bin/nvcc` is an nvcc candidate | as `NVCC` |
| `DK_ARCH` | first visible GPU's | build target (`sm_70`, `sm_86`, `sm_90`, `sm_120`, ...); set it to build without a GPU | yes if not the GPU's own architecture |
| `DK_BUILD_JOBS` | CPU count, at most one per 3 GB of available host memory | parallel nvcc / ptxas units of a library build; lower it if a build is killed for lack of host memory | no |
| `DK_CACHE_DIR` | `$XDG_CACHE_HOME/nablaengine`, else `~/.cache/nablaengine` | where built libraries are kept (never pruned) | no |
| `XDG_CACHE_HOME` | `~/.cache` | see `DK_CACHE_DIR` | no |
| `CUDA_VISIBLE_DEVICES` | all GPUs | GPUs a process uses; `DK_ARCH` follows the first | no (one GPU type) |
| `DK_FIXTURES` | `<checkout>/fixtures/mjlab`, else the packaged copy (model only) | fixtures directory (default model and references) | selects data |
| `DK_BENCH_DATA` | `<checkout>/benchmarks/data`, else the packaged copy (`mf_s0` only) | where benchmark state sets are read from | selects data |
| `DK_ASSETS_DIR` | unset (`$SCRATCH/nablaengine-assets`, else `~/.cache/nablaengine/assets`) | local/offline directory of externalized binary assets (`assets.sha256`, `tools/fetch_assets.py`) | selects data |
| `DK_ASSETS_OFFLINE` | `0` | `1`: disable lazy HuggingFace asset downloads (fail fast if not cached locally) | no |
| `DK_ASSETS_REPO` | `squarerootminusone/NablaEngine-assets` | HuggingFace dataset repo for externalized binary assets (overrides `assets.sha256`) | selects data |
| `DK_ASSETS_REVISION` | pinned commit SHA in `assets.sha256` | HuggingFace dataset revision for externalized binary assets | selects data |
| `HF_TOKEN` | `$HF_TOKEN`, `$HUGGING_FACE_HUB_TOKEN`, or `~/.cache/huggingface/token` | HuggingFace token for private asset downloads (`squarerootminusone/NablaEngine-assets`) | no |
| `DK_KEEP_WORK` | unset | `1` keeps the scripts' temporary work directories (and the JAX FFI library's build directory) | no |
| `TMPDIR` | `/tmp` | where work directories are made | no |
| `JAX_PLATFORMS` | JAX's | some scripts set `cpu` | no |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `true` | set `false` when JAX shares a GPU | no |

### Engine and physics

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_MAXCON` | 64 (32 for models with at most 64 pairs) | contact capacity per world; experiment switch, warns when set (prefer `init(max_contacts=)`) | yes |
| `DK_OVERFLOW_WARN` | `0` | `1`: diagnostics readers warn on contact / row capacity overflow | no |
| `DK_ALLOW_UNSUPPORTED` | unset | comma-separated capability codes (or `all`) turned into warnings; the result is no longer MuJoCo's physics | yes, for the models it lets through |
| `DK_DEFER_BOX` | the task's `knobs` (`0`) | forest: `1` computes box-box and capsule-box pairs in the deferred collision kernel (a speed setting: `docs/speed.md`) | yes (contact order) |
| `DK_ENVS_CUDA_FK` | `0` | `nablaengine.envs` (JAX): `1` runs forward & backward kinematics via `jax_ffi.kinematics` (`dq_kinematics` / `dk_kin`) instead of the pure-JAX body loop | rounding |
| `DK_ENVS_FK_CLOSED` | the task's `fk_closed` (`0`) | `nablaengine.envs` (JAX): `1` computes the gradient of the tasks' kinematics in closed form from the frames of the forward, which `jax_ffi.remat_policy` keeps, instead of through the chain of bodies; models with at most one joint per body, reverse mode | rounding |
| `DK_CCD_NT` | `4` | tangents per pass in the native-CCD contact VJP: 1, 2, 3, 4, 6 or 12; larger is faster and uses more local memory | n > 1: rounding |
| `DK_FOREST_CHOL_BLK` | `auto` | register-blocked Cholesky for forest models: `auto` with 49-64 dofs, `1` with 44-64, `0` off (faster from 44 dofs on V100, at 64 on GH200) | 49-64 dofs: no; 44-48: rounding |
| `DK_FP64` | `0` | `1`: the whole engine in float64 (`forest_engine.fp64`; the JAX side needs `jax_enable_x64`). Set it explicitly: older engines (`legacy/p2p*`) default to float64 | yes |
| `DK_ANCHOR` | unset | stiffness k > 0: friction anchors (a position term on tangential and torsional rows, `forest_engine.anchor`); needs an elliptic-cone float32 build | yes |
| `DK_ANCHOR_SPIN` | unset | `kappa[,f0]` with `DK_ANCHOR`: a soft fingertip's load-dependent twist; kappa (m/rad): the spin spring is kappa x the normal force; f0 (N): torsional friction x cbrt(f_n / f0), clamped to [1/4, 4] x | yes |
| `DK_SOFT_JOINT` | unset | `1`: hinge / slide joints read `user` = (k3, eta): a hardening spring k q + k3 q^3, and a frictionloss bound frictionloss + eta |k q + k3 q^3| from the substep's position (foam, paper) | yes |
| `DK_SURF_FILE` | unset | `1`: the tables of smooth surfaces in a file beside the library, however small (without it only above 64 MB of grids, `contact/shapes/surface.py`) | no (same bits) |
| `DK_HSCALE` | unset | `1`: a step length per world (`forest_engine.hscale`; the friction input's last word scales the step) | yes (per world) |
| `DK_FOREST_CONTACT_COOP` | `1` | cooperative VJP passes for box-box and cylinder contacts in the forest adjoint; `0`: the text unchanged | no |
| `DK_ADJ_GEOM_POOL` | `1` | the contact gradients of box-box and sphere/capsule-box pairs (exact hand shapes included) in kernels of their own (`k_agp_prep`, `k_agp_bb`, `k_agp_cb`) before `k_adjoint`; `0`: compiled into `k_adjoint`, about ten times slower with exact hand shapes (`PERFORMANCE.md`). Takes `worlds x substeps x contacts x 0.4 kB` of GPU memory, about one or two steps' tape. Without effect on terrain, with noslip and with surrogate gradients | smooth surfaces: rounding; else no |
| `DK_FFI_CMDBUF` | `1` (`0` with `DK_ANCHOR` or BAM actuators) | `1`: FFI handlers XLA may record into command buffers (CUDA graphs); constants upload eagerly per device | no |
| `DK_ENVS_REUSE_FRAMES` | `1` | `nablaengine.envs`: reuse frame buffers between steps; `0` allocates each step | no |

### Per-architecture code generation

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_SM120_FRONTEND` | `n7` | sm_120 front end: `n7` (all units from compute_90 PTX), `split`, `native` | yes on sm_120 |
| `DK_SM120_FORWARD_FRONTEND` | unset | deprecated alias of `DK_SM120_FRONTEND` | as `DK_SM120_FRONTEND` |
| `DK_SM120_PRE_CAP` | `1` | sm_120 NVVM 7 forward: register cap on `k_pre` | no |
| `DK_SM103_FRONTEND` | `adjoint` | sm_103: `adjoint` (adjoint units from compute_90 PTX), `n7`, `native` | yes on sm_103 (gradients) |
| `DK_SM103_REG_CAPS` | `1` | sm_103: register caps on the forward and the light adjoints | no |
| `DK_SM103_FOREST_ADJ_CAP` | `1` | sm_103 forest adjoint cap: `1` automatic, `0` none, `N` (64-255) | no |
| `DK_SM90_REG_CAPS` | `1` | sm_90: register caps on the forward kernels (needs nvcc 12.4+) | no |
| `DK_SM90_CAPBOX_COOP` | `0` | sm_90: cooperative capsule-box contact VJP pass | no |
| `DK_SM90_ADJ_CAP` | `1` | sm_90: G1-engine adjoint cap for terrain builds: `1`, `0`, `N` (64-255) | no |
| `DK_SM90_FOREST_ADJ_CAP` | `0` | sm_90: apply the terrain adjoint cap to forest terrain builds | no |
| `DK_FOREST_POST_CAP` | target default | forest forward `k_post` register cap: unset, `0`, `1` | no |
| `DK_RF_DIV_OOL` | `0` | `1`: `RF` division (the forward's explicitly rounded contact code) through one out-of-line function per unit instead of inline `__fdiv_rn` (smaller code) | no |
| `DK_NV128_HCHOL` | `auto` | Newton Hessian factor beyond 64 dofs: `auto` (the sparse factor where the model allows it and it fills at most 75% of the triangle, else the blocked dense one), `dense` | rounding |
| `DK_NV128_DCHOL_W` | `8` (<= 72 dofs), else `12` | block width (1-32) of the dense factor | no |
| `DK_NV128_PRE_WPSM`, `DK_NV128_POST_WPSM` | `0` | cap on resident worlds per SM of `k_pre` / `k_post` beyond 64 dofs | no |

### Testing and tooling

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_TEST_VIRTUAL_ARCH` | unset | testing: every unit from this virtual architecture's PTX | as a front-end change |
| `DK_TEST_FORWARD_VIRTUAL_ARCH` | unset | testing: the forward unit from this virtual architecture's PTX | as a front-end change |
| `DK_DIGESTS` | unset | extra manifest of forward digests to compare with | no |
| `DK_SPLIT_ONLY` | unset | timing binary: run only `k_pre` (`1`) or `k_post` (`2`) | timing only |
| `DK_TAPE_IN` | unset | internal: the adjoint binary runs on another binary's tape | n/a |
| `CUOBJDUMP` | next to nvcc, then `PATH`, then conda | tool for SASS digests | no |
| `PTXAS` | pip `nvidia.cuda_nvcc`, then next to nvcc | ptxas for targets the local nvcc cannot compile for (SASS digests only) | no |
| `ROBOT_DROP_BOX` | unset | robot comparison script: drop box-geom pairs | yes |
| `DK_FP32_DEFINES` | `CV_EPA_C=1` | `#define`s ahead of every float32 unit (`" "`: none, MuJoCo Warp's GJK end and EPA) | yes |
| `DK_FP64_DEFINES` | empty | debug `#define`s ahead of every float64 unit | depends |
| `DK_NVCC_EXTRA` | empty | extra nvcc flags of every library unit | depends |
| `DK_RAYS_FLAGS` | empty | extra nvcc flags of the ray-cast library | no |

Benchmark and timing kits document their own `*_BENCH_*` variables; none changes results.

### Removed

These were removed on 21 Dec 2026: no workload set them, and they gave no measured win or a later path replaced them.
Setting one to anything but the value of the code that was kept makes `init()` raise (`config.REMOVED`).

| Variable | What it was |
|---|---|
| `DK_FOREST_LATENCY` | two warps per world for small batches (tried and rejected 17 Dec) |
| `DK_FOREST_FUSED` | the forward as one kernel per control step (slower from a few hundred worlds) |
| `DK_CLAMP_IMPLICIT`, `DK_CLAMP_IMPLICIT_DELTA` | implicit damping dropped (1) or faded (2) at the joint's force limit |
| `DK_FOREST_REUSE_SMALL` | Newton factor re-use for at most 32 dofs (every workload has more) |
| `DK_FOREST_TREE_CHOL` | tree-sparse Cholesky for one-tree models (objects make several trees) |
| `DK_FOREST_BAM_C2` | channel-2-only sweeps in BAM's backward (no forest BAM workload) |
| `DK_NV128_HCHOL=sparse`, `DK_NV128_HFORCE`, `DK_NV128_HWCOLS` | low-rank Newton correction above 64 dofs (slower than dense) |
| `DK_NV128_MCHOL`, `DK_NV128_DCHOL` | the straight and dense M factors, the crout dense factor (the defaults stay) |
| `DK_GJK_MJ4`, `DK_CCD_FLOAT`, `DK_CCD_DOUBLE_TOL` | GJK termination of MuJoCo Warp 4.0, float convex forward, the double routine's float32 tolerances |
| `DK_FOREST_HESS_UNROLL`, `DK_FOREST_CHOL_REG` | per-run overrides of the sm_90 defaults (the defaults stay) |
| `DK_MIDPHASE` | the collision mid-phase (bounding spheres per body and group in front of the broad phase; experimental, nothing enabled it) |
| `DK_NV128_REUSE` | Newton factor re-use beyond 64 dofs (never measured faster) |
| `DK_CONTACT_ROLL=2` | the rounding-changing roll of every copy |
| `DK_FOREST_CHOL_WIDE=0`, `DK_FOREST_CCD_COOP=0`, `DK_FOREST_FREE_GYRO=0` | sm_90 hold-backs of the wide Cholesky, the cooperative box-box CCD VJP and the free-body gyroscopic block (on everywhere since P2P's defaults) |
| `DK_CCD_DOUBLE=0` | the convex collision routine (GJK / EPA) in float32 in a float32 build (now always float64, as MuJoCo C) |
| `DK_SORT_CONTACTS=0` | the fused forward's contacts in the order its lanes found them (now always sorted by pair and slot) |
| `DK_CONTACT_ROLL=0`, `=1` | the contact routines' loops unrolled everywhere, or rolled in the adjoint's copies only (now rolled in both, bitwise the same) |
| `DK_CY_POOL=0` | cylinder pairs' dual passes inside `k_adjoint` (now pooled before it whenever `DK_CCD_NT` >= 2, bitwise the same) |
| `DK_DEFER_CYL=0` | cylinder pairs on their world's lanes in `k_pre` (now in the split forward's `k_ccd` queue, except in BAM builds, which have no queue) |
| `DK_IW_HOIST=0` | per-world inverse weights recomputed on every step's path (now once per call, cached) |
| `DK_ENGINE=tree`, `=g1` | the single-tree G1 engine (the forest engine is the only one; `auto` and `forest` are accepted) |
| `-DDK_UNIFORM=0`, `-DDK_JTF_GATHER=0`, `-DDK_JV_VEC=0`, `-DDK_HESS_DOFPAR=0`, `-DDK_GRAD_COST=0` | the slower side of five forward A / B switches (now always on; same results) |

## Build options

`init()` options are arguments, documented in `docs/api.md`. Only `actuator=` (alias `motor_limits=`) selects
physics: `None` leaves the generated source unchanged; torque-speed limits change results where a force reaches a
curve; `"bam"` changes the step signature (state `act`) and every result. For velocity servos with a force range,
the default `clamp_kv=1` is the exact derivative and 0 is MuJoCo Warp's surrogate.

## Compile-time switches

| macro | default | effect | changes results? |
|---|---|---|---|
| `DK_ADJ_STAGE` | `3` | adjoint coverage: 1 smooth dynamics; 2 + limits and world-geom contacts; 3 + body-body contacts (`jax_ffi` passes `$DK_ADJ_STAGE`). `auto` (experimental): 2 on the forest engine where no contact pair joins two moving bodies (then bitwise 3's gradients), else 3 | 1, 2: yes (gradients); `auto`: no |
| `DK_ADJ_CLAMP_KV` | `1` | clamped actuators in the adjoint (the FFI's `clamp_kv`) | yes (gradients) |
| `DK_ADJ_NORMAL`, `DK_ADJ_NORMAL_EPS` | `3`, `1e-3f` | self-contact normal derivative (the FFI's `normal`) and its eps | yes (gradients) |
| `DK_ADJ_PARALLEL`, `DK_ADJ_PARALLEL_EPS` | `DK_ADJ_NORMAL != 0`, `1.2e-3f` | hold near-parallel capsule-capsule parameters constant | yes (near-parallel states) |
| `DK_ADJ_WORLDS_PER_SM` | `-1` | adjoint worlds per SM: -1 GPU's choice, 0 max, N cap | no |
| `DK_ADJ_DEBUG` | undefined | write the adjoint's per-substep intermediates | no |
| `DK_CAPBOX_COOP` | `1` (G1 engine on sm_90: `0`) | cooperative capsule-box / sphere-box contact VJP pass | no |
| `CY_REC` | `1` | CCD contact VJP replays only the recorded final features | no |
| `DK_SPLIT` | `1` | forward: split `k_pre` / `k_post` (1) or fused `k_substep` (0) | no |
| `DK_SPLIT_ORDER`, `SPLIT_NBUCKET`, `SPLIT_ROW_SHIFT` | `1`, `64`, `1` | `k_post` dispatch by row count | no |
| `SPLIT_PRE_MINB`, `SPLIT_POST_MINB`, `SPLIT_POST_MAXNREG` | `12`, `12`, undefined | forward register caps | no at the defaults and 16 / 128 |
| `SPLIT_NCON`, `SPLIT_NEFC`, `DK_SPLIT_ALL_BIG` | `min(MAXCON, 32)`, `min(NEFC, 128)` (64 and `min(NEFC, 384)` at `MAXCON` 64), undefined | `k_post` shared-memory capacity; debug: all worlds in global memory | no |
| `DK_PDL` | `1` on `sm_90`/`sm_90a` (`nvcc >= 12.4`), else `0` | programmatic dependent launches overlapping `k_pre` with `k_ccd` and `k_agp_bb`/`k_agp_cb` with `k_adjoint`. While `2 * worlds <= SPLIT_PRE_MINB * SMs` (up to 1,056 worlds on a GH200) `k_pre_a`, `k_ccd` and `k_pre` ask for one split of an SM's memory: shared memory for `SPLIT_PRE_MINB` worlds, or with smooth surfaces only for the worlds the SM gets, the rest as L1 cache; with more worlds the driver chooses | no |
| `NEWTON_REUSE` | on for 33-35 dofs | reuse the Cholesky factor when no row changed zone | rounding |
| `CHOL_BCAST`, `CHOL_COMPACT`, `CHOL_INLINE` | model / architecture dependent | Cholesky variant and inlining | rounding |
| `CHOL_SMALL`, `CHOL_TREES`, `CHOL_COMPS`, `CB` | model dependent | forest Cholesky variants (small, per tree, per component) | rounding |
| `DK_INL_GRAD`, `DK_INL_MATVEC`, `DK_INL_COLLIDE`, `DK_INL_ROWSJV`, `DK_INL_COST` | see source | helper inlining | can (FMA contraction) |
| `DKC` | `__device__` | memory space of the model arrays | performance experiment |
| `BOX_BOX_CCD` | `1` | box-box contacts: native CCD (1) or separating-axis primitive (0) | yes |
| `CV_DEFER`, `CVQ_PER_WORLD`, `CCD_WARPS`, `DEFER_BOX` | model dependent, `64`, `4`, `$DK_DEFER_BOX` | forest deferred-pair collision kernel, the capacity of its queues (one per collision routine), its warps per SM while they aren't full | no (`DEFER_BOX`: yes) |
| `CV_EXHAUSTIVE`, `CV_NO_CCD` | `1`, undefined | mesh support by exhaustive search; timing: skip CCD | can; `CV_NO_CCD`: yes |
| `TERRAIN_SORT` | `1` (terrain builds) | sort terrain contacts by (pair, element, slot) | yes (contact order) |
| `DK_PROFILE`, `DK_TAPE_VERIFY`, `KIN_WPB` | undefined, undefined, `4` | phase timers; debug Hessian check; kinematics worlds per block | timing / debug / no |

Generated from the model, not meant to be overridden: `MAXCON` (`init(max_contacts=)`), `NEFC` (192,
`init(max_rows=)`), `KDOF` (largest contact support: up to 32), model
sizes (`NQ`, `NV`, `NU`, `NB`, `NPAIR`, ...), the tape layout, and feature macros written only into builds that use
the feature (equality rows, foot offsets, sand).
