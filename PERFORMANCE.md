# Finding out where the time goes

How to profile this engine and the JAX training around it, what to look for, what was found so far, and what was tried
without success. Every number names its scene, world count, GPU, and provenance (`NablaEngine` / `NablaPO` / `SuperPlay`
commits, `XLA_FLAGS`, `DK_*`, `remat`). Add yours at the end, also when an idea fails. Keep durable perf findings here
in git rather than in harness-private memory.

A new scene, and you only want it fast: start with `docs/speed.md` (which setting helps where, and `scripts/profile/tune.py`,
which tries them).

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
  In a loop inside a graph, `node` leaves a hole after each `set_while_condition` (0.5 ms per step of the policy fit,
  0.23 ms per step of the critic's) that isn't there without the profiler: 3.72 ms per policy step with `node`, 3.16 with
  `graph`. That is 18 ms of a G1 update's trace. Time a loop with `graph` before calling a hole a loss.
- Take kernel times from the node trace and idle time from the graph trace. Tracing nodes makes graph launches slow: the
  same update was idle for 37 ms in the node trace and for 10 ms in the graph trace.
- Kernels overlap (`k_pre` starts while `k_ccd` runs). `trace_sum.py` therefore lists run time and exposed time, which
  counts every moment once and splits it evenly between kernels of one kind that run together. Exposed time is a share, not
  a promise: `k_pre` made 10 ms shorter saves nothing where `k_ccd` still runs.
- On a node with four GH200, bind each process to its own CPU and memory (`numactl --cpunodebind=$g --membind=$g`).

### Nsight Compute

```bash
rm -rf /tmp/dk-lines   # one build in it: a cached library keeps no sources, a second scene adds a second folder
DK_KEEP_WORK=1 DK_NVCC_EXTRA=-lineinfo DK_CACHE_DIR=/tmp/dk-lines \
ncu --target-processes all --kernel-name-base function -k 'regex:^k_post$' --launch-skip 200 --launch-count 1 \
  --kill yes --set full --cache-control none -o post -f python bench.py ...
python scripts/profile/stalls.py post.ncu-rep /tmp/dk-lines/build_*/
```

- `--launch-skip` past the first steps: the states must look like those of training (contacts, Newton iterations).
- `-lineinfo` needs a cache folder of its own, so that the normal builds stay as they are.
- ncu runs the kernel once per group of counters. By default it empties the caches before each of these runs; with
  `--cache-control none` the kernel finds its own data from the run before. Training lies between the two. For kernels
  that read much global memory (`k_ccd`'s grids, `k_adjoint`'s tape) take both before you trust `long_scoreboard`.
- ncu fixes the clocks. Its times are longer than those in training; use them only to compare two ncu runs.
- Without ncu: a build with `-DDK_PROFILE` counts cycles per phase inside the kernels (`docs/configuration.md`).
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
- A compilation cache hit writes no dump. Use an empty cache folder. `JAX_EXPLAIN_CACHE_MISSES=1` tells why a program
  was compiled again.
- `*buffer-assignment.txt` in the dump shows which arrays share memory and where XLA had to copy.
- XLA records a loop into a CUDA graph only if every call in it allows that. One custom call without
  `kCmdBufferCompatible` splits the graph at every step. In the trace: many short graphs instead of a long one.
- `jax.make_jaxpr` or `jax.ad_checkpoint.print_saved_residuals` shows what a `jax.checkpoint` policy saves, without a GPU.
- jaxopt is no longer developed (parts of it moved to optax). We don't use such solvers for physics: under `vmap` a
  solver loop runs every world until the slowest is done.

## What to look for

| in the profile | likely cause | example |
|---|---|---|
| `k_adjoint` takes milliseconds per step | contact gradients compiled into it | `DK_ADJ_GEOM_POOL=1` (the default since m44) |
| thousands of small `dynamic_update_slice` kernels per update | `remat=false`: one write per intermediate value and step | Play2Perfect with one hand: `remat=true` |
| twice as many engine launches as control steps | a value that the backward needs is not saved by the remat policy | the contact table, m39 |
| many short graphs where one loop should be one graph | a custom call without `kCmdBufferCompatible` | `DqKin`, 19 ms per update |
| `pad` fusions that write one array per joint | slices `x[:, i]` in a Python loop; each one's gradient is a padded array | `envs/kin.py`, m39: split once |
| a `dynamic_update_slice` fusion that takes 0.1 ms or more to save a small array | XLA computes the array inside the write, once per element, with everything it depends on | `envs/kin.py`: `optimization_barrier` on the bodies' frames before the stack (all such writes: 50 to 4 ms per update) |
| a small `input_reduce` kernel that takes long | XLA computes the rows inside the sum over them, on one block | NablaPO: `optimization_barrier` before the sum |
| idle GPU while the host waits in `cuMemcpyDtoHAsync` | values copied one by one, or a traced condition read by the host | NablaPO `to_host`, static arguments |
| `long_scoreboard` on one line that loads and at once uses, in a short loop | the loop is not unrolled: one wait per iteration | m41: 27 grid values with one wait instead of nine; since m42 the same with 8 loads of 16 bytes, from a grid stored in blocks of 2 x 2 x 2 (`surf_cells`): equally fast on the training tools, up to 1.2% faster with scanned tools |
| few active lanes and `no_instructions` | lanes claim slots one by one | m34, workspace slots |
| two kernels that could overlap | a stream or dependency too strict | m33, `k_pre` beside `k_ccd` |

## Comparing bits

A speed change must not change results; one that does is a change of the method and needs its own evidence.

- Engine: hash the outputs and gradients on recorded states, before and after, at 1,024 and 4,096 worlds.
- Training: XLA picks matrix product kernels by timing them, so two compiles of the same program can differ in the last
  bits. Compare with `--xla_gpu_autotune_level=0`: then every logged value must be equal. (Slower, but both
  runs then follow the same trajectory: the fairest timing of a small engine change. With autotuning, two runs of the
  same program drifted up to 4% apart in time.
  JAX 0.12.2 can also save and reload the choices, `--xla_dump_autotune_cache_to` and `--xla_load_autotune_cache_from`;
  not tried here.)
- Moving code can change which multiply and add nvcc fuses. Compare even when only the order of functions changed.

Time a training run by the wall time between its log rows, divided by the updates between them. The time of a single
update is wrong in both directions: JAX returns before the GPU is done, and the update that logs waits for all earlier ones
(Play2Perfect: 311 ms by the logged update, 155 ms by the wall). NablaPO prepares the next update while the GPU works
(`NABLAPO_HOST_AHEAD=1`, the default), so its `update_s` covers about two updates. `NABLAPO_STAGE_TIMERS=1` waits after
each stage and times the stages.

Runs from scratch get slower as the contacts build up. Compare the same updates, not the medians of two runs.

Five runs with practically the same results (390 of 391 logged values equal) took between 389 and 393 ms per update. A
gain of 2% or less needs several runs, several scenes, or a trace that shows the kernel getting faster.

## Where the time goes now

One GH200, 1,024 worlds, G1 with two Dex5-S hands, exact hand surfaces, scanned tools. Exposed ms per update from a node
trace of one update (28 December 2026). The idle column is mostly the tracing. The table was measured on:

- engine: branch `feat/surface-pairs` at 9e1eba7 (on m37, for exact finger-on-finger contacts) with the changes of m39
  and m41 added;
- learner: NablaPO `main` with `learner.critic.multi_head=true`, `learner.window.remat=true`, Muon in TF32;
- switches: `DK_FFI_CMDBUF=1 DK_ADJ_GEOM_POOL=1 DK_DEFER_BOX=1 DK_CCD_NT=2 DK_RF_DIV_OOL=1 DK_MAXCON=64 DK_BALL_HL=2e-4`;
- `XLA_FLAGS`: `--xla_gpu_enable_command_buffer=+WHILE,+CONDITIONAL,+DYNAMIC_SLICE_FUSION,+CUSTOM_CALL,+CUBLAS,+CUBLASLT
  --xla_gpu_graph_min_graph_size=1 --xla_gpu_command_buffer_scheduling_mode=CONCURRENT`.

| stage | wall | engine | matrix products | other XLA | copies | idle |
|---|---|---|---|---|---|---|
| collector (4,096 worlds) | 26.5 | 25.6 | 0.1 | 0.6 | 0.0 | 0.2 |
| draw of the window's starts | 2.1 | 0.0 | 0.1 | 1.9 | 0.0 | 0.2 |
| window, forward | 168.3 | 143.1 | 5.5 | 13.8 | 0.9 | 5.0 |
| window, backward | 76.1 | 29.8 | 8.3 | 30.8 | 2.4 | 4.9 |
| fits of policy and critic | 92.2 | 0.0 | 31.4 | 34.8 | 0.1 | 25.9 |
| sum | 365.2 | 198.5 | 45.4 | 81.9 | 3.4 | 36.0 |

Sharpa (W01) gives the same picture (365.0 ms, no stage more than 1.5 ms apart). Engine kernels in the window's forward:
`k_post` 68.6 ms, `k_ccd` 39.8, `k_pre` 20.3 (35.8 with the part that runs beside `k_ccd`), `k_pre_a` 13.5. In the
backward: `k_adjoint` 25.5, `k_agp_bb` 2.9. The fusions of the fits are the networks' own layers (norms, activations,
residual sums) over 16,384 to 32,768 rows, and Muon.

The shares below are from the engine without m41 and the older learner, on the same scene.

`k_post` by function (share of stall samples): Cholesky factor and solve 47%, Hessian 10%, `rows_jtf` 9%, line search and
the rest of `substep_post` 7%, `matvec` 5% (62% of it waiting for instructions), `con_jv` 4%.

The other kernels, by the same measure (6 to 8 warps per SM in all of them, so none is short of throughput):

- `k_ccd` (before m41): reading the surface grids 49% (`surf_at`, `surf_val`), with 6 to 9 of 32 lanes active: 4 lanes search a pair
  together, and lanes whose walk has ended wait for the longest one.
- `k_pre`: Cholesky factor of the mass matrix 34%, waiting for global memory 33%.
- `k_pre_a`: which pairs are near (`collide_pair`, `surf_reach`, `surf_apart`, `obb_separated`) 44%, on 5 to 13 lanes;
  waiting for global memory 39%.
- `k_adjoint`: the sweeps over the body tree and their small functions 40%, on 3 to 4 lanes: each lane has one body, and a
  tree of two arms has few bodies per level. Triangular solves 11%, in blocks of 8 columns since m43: `k_adjoint` takes 21%
  less time on Dex5-S and Sharpa W01, 1% less on Sharpa W02 and Dex5-1 (why so uneven was not profiled).

ms per training update by the wall time, without a profiler (older learner, before m41):

| hands | before | contact table saved | and one split in the kinematics | samples per second |
|---|---|---|---|---|
| Dex5-S | 562 | 401 | 389 | 1.44 times |
| Sharpa (W01) | 547 | 392 | 376 | 1.46 times |
| Sharpa (W02) | 460 | 338 | 326 | 1.41 times |
| Dex5-1 | 460 | 334 | 329 | 1.40 times |

The learner alone, on the same engine: NablaPO `main` with `learner.critic.multi_head` added, and with the
engine's kinematics in the CUDA graph. The same trained policies go on; mean ms per update over the same 110 updates:

| hands | older copy | NablaPO `main` + critic heads | and `DK_ENVS_CUDA_FK=1` |
|---|---|---|---|
| Dex5-S | 388 | 356 | 353 |
| Sharpa (W01) | 387 | 348 | 345 |
| Sharpa (W02) | 333 | 303 | 302 |
| Dex5-1 | 330 | 300 | 300 |

m41 on top of the second column: 343.4 instead of 345.7 ms (Dex5-S) and 338.0 instead of 341.6 (W01), over 50 other updates.

About 20 of the 30 ms are Muon in TF32 instead of FP32 (Dex5-S from scratch: 389, 379 with FP32, 359). That changes
digits, as does the engine's kinematics.

The gradient of the tasks' JAX kinematics in closed form (`Task.fk_closed`, `DK_ENVS_FK_CLOSED=1`; SuperPlay sets it for the
G1). The rematerialized backward ran the chain of bodies again and then backwards; now the forward saves the frames (5 MB
per step for 66 bodies) and the gradient is two sums over subtrees. Mean ms per update over the same 80 updates, NablaPO
`main`, engine m43's solver:

| hands | through the chain | closed form | window's backward in a trace |
|---|---|---|---|
| Dex5-S | 345.6 | 338.6 | 73.0 to 62.5 |
| Sharpa (W02) | 297.5 | 288.9 | 71.0 to 58.8 |

With one pass of the mirror loss (NablaPO) on top: 334.3 and 287.3 ms. Play2Perfect with one hand and `remat=true` gains nothing
(108.4 against 107.0 ms); with `remat=false` it takes 116.5 instead of 140.0.

`DK_ENVS_CUDA_FK=1` was slower than the JAX kinematics until its calls could be recorded into XLA's graphs: on the old
learner 373 ms with the JAX kinematics, 385 with the engine's outside the graph, 366 inside it.

Play2Perfect with one hand (36 dofs, 1,024 worlds) goes from 88.6 to 86.5 ms with `configs/p2p_tools.toml` and from 88.2
to 87.7 ms with `p2p_tools_readme.toml`. Its rewards' gradients don't read the contact table, so its forward never ran twice;
the G1's do.

Play2Perfect with one hand and its exact shapes (`configs/p2p_tools_readme.yaml`, 36 dofs, 1,024 worlds, one GH200, `main` of the
three repositories on 28 December, JAX 0.12.2), mean ms per update over updates 170 to 410 (170 to 250 in the first row):

| switches | `learner.window.remat=false` | `true`, with `task.remat_names=true` |
|---|---|---|
| defaults before m44 | 268.9 | |
| `DK_ADJ_GEOM_POOL=1` (the default since m44) | 150.2 | |
| the same with `DK_DEFER_BOX=1 DK_CCD_NT=2 DK_RF_DIV_OOL=1` | 140.0 | 107.0 |

With JAX 0.12.0.1 and the last row's switches: 111.9 without remat, 105.7 with it.

Which of the three switches does it, with the pool and remat on (engine m45, the same config; one run each, mean ms per update; the
kernel times are from a trace of 5 updates):

| switches | updates 170 to 410 | 170 to 890 | `k_pre_a` | engine kernels, sum |
|---|---|---|---|---|
| none (the defaults) | 117.5 | 113.7 | 15.1 | 73.7 |
| `DK_DEFER_BOX=1` | 107.5 | 106.2 | 4.9 | 61.2 |
| `DK_RF_DIV_OOL=1` | 116.9 | 113.8 | 14.4 | 71.0 |
| `DK_DEFER_BOX=1 DK_RF_DIV_OOL=1` | 106.3 | 105.1 | 5.0 | 61.5 |

Only `DK_DEFER_BOX=1` helps: the box pairs leave `k_pre_a`, and `k_ccd`, which takes them, gets no slower. It changes the order of
contacts, so the last digits, and it was 5 to 12% slower on box scenes on an RTX PRO 6000, so it is not the engine's default.
`DK_CCD_NT=2` compiles to the same library as the default on this model.

The same question for the G1 with two hands (`configs/g1_play.yaml`, 64 dofs, exact shapes, 474 pairs, training from scratch), answered
by `scripts/profile/tune.py`; mean ms per update over updates 160 to 390:

| settings | ms | updates 100 to 160 |
|---|---|---|
| `DK_DEFER_BOX=1` (two runs) | 264.8, 265.2 | 285, 285 |
| the engine's defaults (`DK_DEFER_BOX=0`) | 286.5 | 307 |
| `DK_DEFER_BOX=1 DK_RF_DIV_OOL=1` | 256.4 | 283 |
| `DK_DEFER_BOX=1 DK_FOREST_CHOL_BLK=0` | 377.2 | 425 |

The third row is no gain: that run went another way (reward 0.215 instead of 0.190 at the end) and met other contacts; while the runs
were alike it took 0.4% less. In float64 `DK_DEFER_BOX=1` passes the forward and gradient checks of 16 hand scenes with box
contacts as before, 13 of them with the same bits, the others within 2e-13.

Without the pool the gradients of the smooth surfaces are part of `k_adjoint`: about 100 ms per update instead of 9. Without remat XLA
stores every intermediate value for the backward with a kernel of its own: 9,476 kernels and 29 ms per update against 957
and 2.3 ms.

The pool on models of other sizes (m44: up to 128 dofs), one control step of parity scenes on their own states, float32, 1,024 worlds,
one GH200, median of 30:

| scene | dofs | substeps | forward, ms | forward + backward, pool off | pool on |
|---|---|---|---|---|---|
| `s1_push_cube` | 9 | 4 | 0.47 | 0.63 | 0.62 |
| `s12_clutter4_mug` | 58 | 10 | 61.3 | 137.3 | 137.3 |
| `s10_g1_smallbox_free_boards` | 65 | 10 | 38.7 | 58.0 | 55.5 |
| `s22_twohands_binoculars_bowl_clutter2_artic` | 101 | 10 | 130.3 | 272.5 | 268.6 |

The gradients have the same bits. The backward alone is 13% faster at 65 dofs and 3% at 101: on these scenes most of its time is not in
the contacts' geometry, unlike with exact hand shapes.

Soft contact laws with friction anchors (m45), ms for 16 steps at 1,024 worlds, float32, one GH200, median of 500 calls:

| scene | | pyramidal | pyramidal, law | elliptic | elliptic, law | elliptic, law, anchors |
|---|---|---|---|---|---|---|
| hand on an arm, pressing a tool onto the table (57 pairs with a law) | forward | 6.12 | 5.26 | 8.56 | 8.30 | 8.64 |
| | forward + backward | 8.76 | 7.91 | 11.13 | 11.21 | 11.51 |
| soft ball between six fingers | forward | | 1.61 | | 1.73 | 1.93 |
| | forward + backward | | 2.65 | | 2.79 | 3.03 |

The anchors take 3 to 4% on the hand and 8 to 12% on the ball. The rest of the difference is the elliptic cone, which costs 1.3 to
1.4 times the pyramidal one on the hand without laws too.

Exact gradients of the smooth surfaces (m42), G1 with two hands and the training tools, ms per control step, forward and
backward, without the learner:

| hands | exact surfaces, m41 | exact surfaces, m42 | 32 simple shapes, m41 | 32 simple shapes, m42 |
|---|---|---|---|---|
| Dex5-S | 2.29 | 2.47 | 2.03 | 2.03 |
| Sharpa (W01) | 2.39 | 2.60 | 2.14 | 2.14 |
| Sharpa (W02) | 1.87 | 2.02 | 1.70 | 1.70 |
| Dex5-1 | 1.58 | 1.64 | 1.48 | 1.48 |

The extra time is the step of the walk that keeps a point on flat skin at a fixed place of its shape. As a pass of its own after
the walk it cost 6 to 9% of a step, inside the walk 4 to 5% (scanned tools, exact finger on finger).

## Tried without success

G1 with two hands, 1,024 worlds, GH200, 28 December 2026:

| idea | result |
|---|---|
| block Cholesky starts at the first nonzero column, found by a vote every 4 columns | same bits, 10% slower per control step |
| the same with one vote per block, from the kinematic trees | same bits, 3% slower (Dex5-S), 0.4% slower (W02) |
| the same with two loops of fixed length | same bits, 0% (Dex5-S), 1.5% faster (W02) |
| two arms factored side by side where no contact ties them, else as before | same bits, 2% faster (Dex5-1, W02), 7 to 8% slower (Dex5-S, W01), probably because worlds of both kinds run at once and share the instruction cache |
| the same with one loop instead of a text per block column, a third of the code | same bits, still 5% slower (Dex5-S, W01) |
| arms side by side for the mass matrix of `k_pre` only | same bits, 0.2 to 0.4% faster: `k_pre` runs beside `k_ccd` |
| the block Cholesky alone with such a loop | same bits, between 0.5% faster and 1.2% slower |
| fingers eliminated side by side, fingertips first | not built: a contact ties two fingers together in 36 to 90% of the worlds and in 74 to 97% of the slowest 1%, and those need the full factor |
| fewer pairs of two hand surfaces per warp in `k_ccd` (4 lanes search a pair; 4, 2 or 1 instead of 8 pairs a warp), so that a warp waits for fewer slow ones | same bits, slower on all four hands: 13 to 18% per forward control step with 4 pairs, 40 to 58% with 2. The number of warps counts, not the slowest pair |
| the walks along two surfaces' skin (`k_ccd`) shared by a block of 8 warps: every lane finds its starts, then 2, 4 or 8 of the warps do all walks, a lane that is done taking the next | same bits, slower per forward control step on all four hands: 33 to 38% with 2 warps, 14 to 22% with 4, 10 to 19% with 8. A warp has 9 to 10 lanes busy during the walks (6 steps on average, the longest of 32 takes 13 to 23; measured on `feat/surface-pairs` before a fix that shortens the longest walks), so a third of the warp-steps would do. Yet the fewer warps walked, the longer it took; why was not profiled |
| surface grids in bricks of 4 x 4 x 4 values, one cache line each | same bits, 5 to 12% slower per forward control step, though a point then touches 3 lines instead of 9: the 27 values no longer lie in rows |
| three neighbouring grid values from two aligned words instead of three shorts | same bits, 0 to 1% faster, against 2 to 2.5% for the plain loads of m41 (m42: blocks of 2 x 2 x 2) |
| a surface's seed points read 2 or 4 at a time, one wait for all | same bits, 3 to 5% and 8 to 11% slower than one at a time |
| the triangles `L = M` and the tape's `L` copied with 8 loads to a wait | same bits, between 1% faster and 0.6% slower |
| longer steps of the surface walks where the skin is flat | as many contacts missed: the deepest one within 0.02 mm in 97 to 98% of the pairs with and without; not timed |
| `learner.window.remat=false` for the G1 | 1,009 against 391 ms per update (Dex5-S), 894 against 332 (W02), at 26 GB: XLA put the tasks' whole kinematics into every write of a saved value. With `DK_ENVS_FK_CLOSED=1` 363 against 339 (Dex5-S) and 314 against 289 (W02): the backward gets 10 to 11 ms shorter, the forward 36 to 47 ms longer, most of it idle |
| the policy's matrix products saved for the backward instead of done again (NablaPO `_linear`, `checkpoint_name`) | 336.0 against 338.6 ms per update (Dex5-S), 290.6 against 288.9 (W02): noise |
| the frames of the closed-form kinematics saved without a barrier, or with one after the stack | 376 and 386 against 346 ms per update without the closed form (Dex5-S) |
| two einsums of the reward (`contacts.py`) as sums of products, which XLA can fuse | 385.7 against 387.7 ms per update: noise |
| Muon in bf16 instead of TF32 | 343.0 against 343.4 ms per update: noise |
| the JAX kinematics by tree level (`_fk_batched`) instead of body by body | 408 against 389 ms per update |
| `--xla_gpu_enable_address_computation_fusion` for the copy of the tape | unknown flag in our jaxlib |
| a walk along a surface's skin starts where the same pair's walk from the same seed ended one substep before | 65 to 67% of the walks start warm and all walks take 4.1 steps on average instead of 6.1, yet the forward control step is 0.1 to 1% slower on four hands. The steps a warp takes fall by about a quarter as well; why that saves no time was not profiled. Other contacts in 14 to 25% of the worlds |
| damping of these walks that eases while they go down | 0.6% faster to 0.2% slower; the contacts end up further from those of walks with 100 steps than without it |
| at most 20, 16 or 12 steps a walk instead of 24 | 1.1 to 1.6%, 2.2 to 3.9%, 4.1 to 5.8% faster forward control steps, but other contacts in 8 to 14% (16 steps) and 16 to 29% (12 steps) of the worlds. 24 steps against 100: 5 to 7% |
| `matvec` or `rows_jv` as one copy in `k_post` (`-DDK_INL_MATVEC=__noinline__`, `-DDK_INL_ROWSJV=__noinline__`), because `matvec` waits for instructions 62% of its time | same bits, 0.1 to 1.3% slower per forward control step on four hands |
| `--xla_gpu_command_buffer_update_mode=SKIP_TEMP` or `SKIP_PROFILED` | 338.0 against 338.3 ms per update; 346.1 against 339.0 |
| `--xla_gpu_command_buffer_unroll_loops=true` | fails with our engine calls: CUDA can't add their graphs as child nodes |
| `jax.lax.scan(..., _split_transpose=True)` for the window | 338.1 against 339.4 ms per update: noise |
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

Not tried yet, with the most each could save in the update above (343 ms without a profiler) or in larger scenes:

| lead | at most | same bits? |
|---|---|---|
| `k_adjoint`'s sweeps over the body tree on more lanes: a body's three channels at once in `adj_tree_down` and `adj_tree_up`, the palm's five fingers at once in `adj_tree_up` | about 28% of `k_adjoint`'s samples are in these two, on 3 to 4 lanes; an estimated 2 to 3 ms, for a rewrite of the gradient code | only if every sum keeps its order and its fused operations |
| the backward reads each step's tape (66 MB) through a copy; XLA writes it in place in the forward | 2.4 ms | yes |
| `matvec` over each dof's own tree instead of all 64 dofs | 1 to 2 ms | yes |

## Sources

What the tools and the ideas above come from (read in December 2026).

| source | used for |
|---|---|
| [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) | traces, `--cuda-graph-trace`, capture ranges, the sqlite export |
| [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | stall reasons, replay, sampling |
| [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html), [binary utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html) | invalid reads; registers and code size |
| [awesome-cuda-books](https://github.com/alternbits/awesome-cuda-books), [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [Hopper tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html), [CUDA graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) | workspace slots and early launch (m33, m34); the failed work queues |
| [How to think in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html) | `block_until_ready` around every timing, static shapes and arguments |
| [Profiling JAX](https://docs.jax.dev/en/latest/profiling.html), [GPU performance tips](https://docs.jax.dev/en/latest/gpu_performance_tips.html), [JAX-Toolbox](https://github.com/NVIDIA/JAX-Toolbox/blob/main/docs/GPU_performance.md), [XLA's flags](https://github.com/openxla/xla/blob/main/xla/debug_options_flags.cc) | the flags tried; the tips page is behind XLA's source, which gives the real defaults |
| [`jax.checkpoint` policies](https://docs.jax.dev/en/latest/gradient-checkpointing.html), [FFI](https://docs.jax.dev/en/latest/ffi.html) | names for what the backward needs (m39); the docs don't mention the command buffer trait (m40) |
| [XLA HLO dumps](https://openxla.org/xla/hlo_dumps), [determinism](https://openxla.org/xla/determinism), [persisted autotuning](https://openxla.org/xla/persisted_autotuning) | from a kernel to its Python line; comparing bits |
| [jaxopt](https://github.com/google/jaxopt) (no longer maintained), [lineax](https://github.com/patrick-kidger/lineax), [optimistix](https://github.com/patrick-kidger/optimistix), [equinox](https://github.com/patrick-kidger/equinox) | read for implicit gradients and loops with a bounded backward. Nothing taken over: the engine solves its adjoint directly, and iterative solvers need more work than a Cholesky factor of 64 dofs |
| [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [MJX](https://github.com/google-deepmind/mujoco/tree/main/mjx) | the same solver on other engines; their line search with three points at once changes digits, not tried |
| [Macklin et al. 2020](https://doi.org/10.1145/3384538), [PhysX distance fields](https://nvidia-omniverse.github.io/PhysX/physx/5.3.1/docs/RigidBodyCollision.html) | contacts by a search on a distance grid |
