# Finding out where the time goes

How to profile this engine and the JAX training around it, what to look for, what was found so far, and what was tried
without success. Every number names its scene, world count, GPU, and provenance (`NablaEngine` / `NablaPO` / `SuperPlay`
commits, `XLA_FLAGS`, `DK_*`, `remat`). Add yours at the end, also when an idea fails. Keep durable perf findings here
in git rather than in harness-private memory.

Related layer docs:
- Engine CUDA / FFI / `DK_*` (this file): `NablaEngine/PERFORMANCE.md`
- JAX / XLA / Optax / multi-GPU learner: `NablaPO/PERFORMANCE.md`
- Task E2E baselines & physics presets: `SuperPlay/PERFORMANCE.md`

The target is a training update on one GH200 (sm_90, nvcc 12.9): 1,024 worlds, windows of 64 control steps, the G1 upper
body with two robot hands (64 dofs, 425 contact pairs).

## Order of work

1. Time a whole training update, not the engine alone. Half of an update can be outside the engine, and the largest gain
   so far (1.4 times) was an engine call that nobody had asked for.
2. Trace a few updates with Nsight Systems and read the time per stage (`scripts/profile/trace_sum.py`). Compare the
   number of launches with the number you expect from the algorithm.
3. For the largest XLA kernels, look up in the HLO which Python line they come from.
4. For the largest engine kernel, take an Nsight Compute report and read the stall samples per function
   (`scripts/profile/stalls.py`).
5. Change one thing. Compare the bits first, then the time, on more than one scene.
6. Before closing a profiling pass, record every captured artifact alongside its takeaway (so no capture goes unread):
   - `nsys` (`node` + `graph`): `<top stage / exposed ms / graph-mode idle ms>`
   - `ncu_*` (list every `.ncu-rep` captured): `<top function + stall reason, or "not inspected">`
   - `hlo` (if dumped): `<top fusion + Python line, or "not dumped">`

## Tools

| question | tool | what it costs |
|---|---|---|
| Which stage, which kernel, is the GPU idle? | Nsight Systems (`nsys`) | little with whole graphs, a lot with graph nodes |
| Why is this kernel slow? | Nsight Compute (`ncu`) | the kernel runs many times; minutes |
| Which Python line made this XLA kernel? | HLO dump (`--xla_dump_to`) | one compile |
| Does JAX recompile, or copy to the host? | `JAX_LOG_COMPILES=1`, `jax.transfer_guard("log")` | none |
| Where does the GPU memory go? | `compiled.memory_analysis()`, `jax.profiler.save_device_memory_profile` | none |
| How large is the machine code, how many registers? | `cuobjdump -res-usage`, `nvdisasm`, `scripts/codegen/sass_check.py` | none |
| Invalid reads, races? | `compute-sanitizer --tool memcheck` or `racecheck` | much slower |

### Nsight Systems

```bash
nsys profile -o trace --trace=cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node \
  --capture-range=nvtx --nvtx-capture=PROFILE --capture-range-end=stop \
  --env-var=NSYS_NVTX_PROFILER_REGISTER_ONLY=0 python train.py ...
nsys export --type=sqlite -o trace.sqlite trace.nsys-rep
python scripts/profile/trace_sum.py trace.sqlite --top 12
```

- Capture updates after the first ones, or the trace shows compilation. The capture range is an NVTX range that the
  program opens itself (NablaPO: `NABLAPO_PROF_START` and `NABLAPO_PROF_N`). Without the Python package `nvtx` the
  range never opens and the trace is empty.
- With command buffers XLA's kernels run inside CUDA graphs. `--cuda-graph-trace=node` shows each kernel;
  `--cuda-graph-trace=graph` shows a graph as one block.
- Take kernel times from the node trace and idle time from the graph trace. Tracing nodes makes graph launches slow: the
  same update was idle for 37 ms in the node trace and for 10 ms in the graph trace.
- Kernels overlap (`k_pre` starts while `k_ccd` runs). `trace_sum.py` therefore lists run time and exposed time, which
  counts every moment once. Only exposed time can be saved.

### Nsight Compute

```bash
DK_KEEP_WORK=1 DK_NVCC_EXTRA=-lineinfo DK_CACHE_DIR=/tmp/dk-lines \
ncu --kernel-name-base function -k 'regex:^k_post$' --launch-skip 200 --launch-count 1 --kill yes \
  --set full --cache-control none -o post -f python bench.py ...
python scripts/profile/stalls.py post.ncu-rep /tmp/dk-lines/build_*/
```

- `--launch-skip` past the first steps: the states must look like those of training (contacts, Newton iterations).
- `-lineinfo` needs a cache folder of its own, so that the normal builds stay as they are.
- ncu fixes the clocks. Its times are longer than those in training; use them only to compare two ncu runs.
- ncu serializes kernels, so gains from overlap don't show.

What the reasons mean for our kernels:

| reason | meaning | what to try |
|---|---|---|
| `no_instructions` | the warp waits for its next instructions: the code is larger than the instruction cache | rare paths as function calls, less unrolling |
| `wait` | fixed latency between dependent instructions | shorter chains of dependent steps |
| `short_scoreboard` | shared memory, shuffles, square roots, divisions | fewer divisions, fewer shuffles |
| `long_scoreboard` | global memory | several loads in flight, copies in shared memory |
| `selected` | the warp issues: this is work | less work |

Look at the active lanes per instruction as well. A function with 1 to 4 lanes runs almost alone. This happens when lanes
claim something one after the other.

At 1,024 worlds a GH200 has about 8 worlds per SM. The kernels then wait for single warps, not for throughput: a kernel
ends with its slowest world. An edit that saves work in most worlds, but not in the slowest, saves nothing.

CUDA traps learned on sm_90 (m31–m34):

- **Warp-uniform atomics:** `nvcc` turns `atomicAdd(p, 1)` into one atomic per warp only when `p` is uniform across the
  warp. `atomicAdd(base + q, 1)` with a per-lane `q` costs one atomic per lane (`+26 us` in `k_pre_a` at 4,096 worlds).
  Use constant offsets in separate branches to preserve warp merging.
- **Sequential slot/lock claims masquerade as code-size stalls:** when 32 lanes claim slots or free-list bits one by one
  (as in `CyWsSlot` before m34), they diverge and run 1–2 lanes wide afterward, appearing as `no_instructions`. Check
  active lanes per instruction before splitting kernels.
- **`ptxas` 12.9 uniform-register call bug:** calling a helper inside one side of a branch can clobber a warp-uniform
  register holding a struct pointer needed by the other branch (hit `k_post` on G1 in m32). Check `cuobjdump -sass` /
  `scripts/codegen/sass_check.py` after changing register caps or branch/call structure.
- **Shared-memory carveout (`cudaLaunchAttributePreferredSharedMemoryCarveout`):** `k_pre` only overlaps `k_ccd` when
  `k_pre_a`, `k_ccd`, and `k_pre` request the *same* carveout (and only while worlds use at most half of SM block slots;
  setting it on `k_ccd` alone does nothing). Backward carveouts do not help (8 worlds/SM is 43% slower).
- **`g_agp` is a single device global:** two independent backward calls must never run concurrently inside one CUDA
  graph under `--xla_gpu_command_buffer_scheduling_mode=CONCURRENT`.

### JAX and XLA

```bash
XLA_FLAGS="--xla_dump_to=/tmp/hlo --xla_dump_hlo_as_text" JAX_COMPILATION_CACHE_DIR=/tmp/none python train.py ...
grep -n 'custom_call_target="dk' /tmp/hlo/*gpu_after_optimizations.txt     # the engine's calls
```

- The kernel `loop_pad_fusion_5` in a trace is `%loop_pad_fusion.5` in `*gpu_after_optimizations.txt`. Its computation's
  `op_name` and `stack_frame_id` lead to the Python line (tables `FileNames`, `FileLocations`, `StackFrames` at the top).
- `op_name` also tells the autodiff stage. `rematted_computation` marks work done again in the backward.
- A compilation cache hit writes no dump. Use an empty cache folder.
- `jax.make_jaxpr` or `jax.ad_checkpoint.print_saved_residuals` shows what a `jax.checkpoint` policy saves, without a GPU.
- jaxopt is no longer developed (parts of it moved to optax). We don't use such solvers for physics: under `vmap` a
  solver loop runs every world until the slowest is done.

## What to look for

| in the profile | likely cause | example |
|---|---|---|
| twice as many engine launches as control steps | a value that the backward needs is not saved by the remat policy | the contact table, m39 |
| `pad` fusions that write one array per joint | slices `x[:, i]` in a Python loop; each one's gradient is a padded array | `envs/kin.py`, m39: split once |
| a small `input_reduce` kernel that takes long | XLA computes the rows inside the sum over them, on one block | NablaPO: `optimization_barrier` before the sum |
| idle GPU while the host waits in `cuMemcpyDtoHAsync` | values copied one by one, or a traced condition read by the host | NablaPO `to_host`, static arguments |
| few active lanes and `no_instructions` | lanes claim slots one by one | m34, workspace slots |
| two kernels that could overlap | a stream or dependency too strict | m33, `k_pre` beside `k_ccd` |

## Comparing bits

A speed change must not change results; one that does is a change of the method and needs its own evidence.

- Engine: hash the outputs and gradients on recorded states, before and after, at 1,024 and 4,096 worlds.
- Training: XLA picks matrix product kernels by timing them, so two compiles of the same program can differ in the last
  bits. Compare with `--xla_gpu_autotune_level=0`: then every logged value must be equal. (Slower, so not for timing.
  JAX 0.12.2 can also save and reload the choices, `--xla_dump_autotune_cache_to` and `--xla_load_autotune_cache_from`;
  not tried here.)
- Moving code can change which multiply and add nvcc fuses. Compare even when only the order of functions changed.

Time a training run by the wall time between its log rows, divided by the updates between them. The time of a single
update is wrong in both directions: JAX returns before the GPU is done, and the update that logs waits for all earlier ones
(Play2Perfect: 311 ms by the logged update, 155 ms by the wall).

Five runs with practically the same results (390 of 391 logged values equal) took between 389 and 393 ms per update. A
gain of 2% or less needs several runs, several scenes, or a trace that shows the kernel getting faster.

## Where the time goes now

One GH200, 1,024 worlds, G1 with two Dex5-S hands, exact hand surfaces, scanned tools, with the changes of m39. Exposed
ms per update from a node trace (28 December 2026). The idle column is mostly the tracing.

> **Provenance note:** the 28 Dec G1 runs below compared an early `feat/surface-pairs` snapshot (`9e1eba7`,
> column header originally labeled `m37`) against m39, using an older NablaPO fork (needed for `learner.actor.experts`,
> predating `NablaPO main`'s `cc5bc9b` batched D2H and TF32 Muon fixes) with `remat=true`. The `fits` matmul (`44.9 ms`)
> and idle (`30.1 ms`) numbers therefore reflect that older fork, not `NablaPO main`.

| stage | wall | engine | matrix products | other XLA | copies | idle |
|---|---|---|---|---|---|---|
| collector (4,096 worlds) | 22.4 | 21.5 | 0.1 | 0.6 | 0.0 | 0.2 |
| draw of the window's starts | 1.9 | 0.0 | 0.1 | 1.7 | 0.0 | 0.1 |
| window, forward | 172.3 | 145.1 | 7.9 | 14.4 | 0.8 | 4.0 |
| window, backward | 90.2 | 29.7 | 13.0 | 39.1 | 2.4 | 6.0 |
| fits of policy and critic | 110.4 | 0.0 | 44.9 | 35.2 | 0.2 | 30.1 |
| sum | 397.3 | 196.4 | 66.0 | 91.0 | 3.5 | 40.4 |

Engine kernels in the window's forward: `k_post` 67.4 ms, `k_ccd` 42.4, `k_pre` 20.8, `k_pre_a` 13.6. In the backward:
`k_adjoint` 25.3, `k_agp_*` 3.6.

`k_post` by function (share of stall samples): Cholesky factor and solve 47%, Hessian 10%, `rows_jtf` 9%, line search and
the rest of `substep_post` 7%, `matvec` 5% (62% of it waiting for instructions), `con_jv` 4%.

ms per training update by the wall time, without a profiler:

| hands | m37 | contact table saved | and one split in the kinematics | samples per second |
|---|---|---|---|---|
| Dex5-S | 562 | 401 | 389 | 1.44 times |
| Sharpa (W01) | 547 | 392 | 376 | 1.46 times |
| Sharpa (W02) | 460 | 338 | 326 | 1.41 times |
| Dex5-1 | 460 | 334 | 329 | 1.40 times |

Play2Perfect with one hand (36 dofs, 1,024 worlds) goes from 88.6 to 86.5 ms with `configs/p2p_tools.toml` and from 88.2
to 87.7 ms with `p2p_tools_readme.toml`. Its rewards' gradients don't read the contact table, so its forward never ran twice;
the G1's do.

## Tried without success

G1 with two hands, 1,024 worlds, GH200, 28 December 2026:

| idea | result |
|---|---|
| block Cholesky starts at the first nonzero column, found by a vote every 4 columns | same bits, 10% slower per control step |
| the same with one vote per block, from the kinematic trees | same bits, 3% slower (Dex5-S), 0.4% slower (W02) |
| the same with two loops of fixed length | same bits, 0% (Dex5-S), 1.5% faster (W02); branch `feat/chol-first-column` |
| `DK_ENVS_CUDA_FK=1`, the engine's kinematics instead of the JAX one | 406 against 401 ms per update |
| the JAX kinematics by tree level (`_fk_batched`) instead of body by body | 408 against 389 ms per update |
| XLA flags `xla_gpu_exhaustive_tiling_search`, `xla_gpu_triton_gemm_any`, `xla_gpu_enable_cublaslt`, `xla_gpu_experimental_enable_fusion_autotuner` | same choices, same time |

Older lists, on Play2Perfect with one hand (36 dofs, 1,024–4,096 worlds, GH200, m31–m34; see also changelog m31–m34):

| idea | result |
|---|---|
| loading contacts 2 at a time in `rows_jtf` (both dof words in one pass) | 0% at 1,024 worlds, 0.6% slower at 4,096 |
| 64-bit loads in `con_jv` | 1.8% slower |
| `vec4` 16-byte tape loads for `L_Q` and `L_H` in `adj_solves` | 0.2 to 0.7% slower |
| `M`'s Cholesky as two independent blocks (dofs 0–29 and tool 6) | 0.7% slower alone, 2.0% slower in the stack |
| Newton Cholesky back-substitution in blocks of 8 | 3.6% slower |
| queue of finished worlds (`k_post` → next `k_pre_a` world by world) | 8% slower than plain PDL |
| 2 / 4 / 8 independent world slices on their own streams | 0.6 / 3.0 / 7.6% slower |
| pooled pairs spread over more warps / smaller `Adj` for `k_agp_prep` | 0.6 to 1.4% slower / no gain |
| global 71% / 100% shared-memory carveout; backward 8 worlds/SM | 3.4% / 16% slower; backward 43% slower |
| `rf_div` shared reciprocals; gradients for winning contact feature only | -0.2% (breaks bits); -0.1% (same bits) |

## Leads

Not tried yet, with the most each could save in the update above (389 ms on G1) or larger scenes:

| lead | at most | same bits? |
|---|---|---|
| long walks along the skin in `k_ccd`: steps 5 to 24 cost 0.33 ms per control step | 21 ms | depends |
| Muon's orthogonalization in the policy fit (older NablaPO fork ran FP32; `NablaPO main` already defaults to TF32 and supports `bf16` — merge `learner.actor.experts` onto `NablaPO main`, see `NablaPO/PERFORMANCE.md`) | 20 ms (vs FP32) | no |
| Newton matrix ordered from the fingertips to the arm, so that fingers are eliminated side by side (18 instead of 64 steps in a row) | part of 47% of `k_post` | no |
| >64-DOF scenes (S3 65 dofs, S1 113 dofs): `adj_geom_pool.active()` refuses `NV > 64`, leaving native box-box duals inlined in `k_adjoint` (~2 MB SASS; S3 `k_adjoint` = 4.2 ms, 12/32 active lanes, 67% `no_instructions`) | scene-dependent (large on S1/S3) | yes |
| `DqKin` / `DqKinVjp` FFI command-buffer compatibility (`ffi::Traits::kCmdBufferCompatible`) so CUDA-FK paths don't split XLA graphs | removes graph splits on CUDA-FK | yes |
| `DK_ADJ_TRI_BLOCKED_WIDE` is gated to `36 <= NV <= 48`, leaving 64-DOF G1 on scalar `tri_solve_packed` | small (`k_adjoint`) | check |
| the backward reads each step's tape (66 MB) through a copy; XLA writes it in place in the forward | 2.4 ms | yes |
| the last kernel of the kinematics' gradient, 63 us per step on 96 blocks | 3.9 ms | yes |
| `matvec` over each dof's own tree instead of all 64 dofs | 1 to 2 ms | yes |
