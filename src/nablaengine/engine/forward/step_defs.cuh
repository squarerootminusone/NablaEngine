// @section head

// NEWTON_REUSE: a Newton iteration whose rows all kept their zones (a third of them on a 4096-state corpus) re-uses
// the last factor (chol_resolve). Split forward, ms per control step (that corpus, 10 iterations): RTX 3090 3.07
// against 3.34 without (1.66 / 1.77 at 1787 worlds, the waves of 4096 worlds on the target GPUs); V100 2% slower
// (6.34 / 6.20)
#ifndef NEWTON_REUSE
#define NEWTON_REUSE (NV > 32 && NV <= 35)
#endif
// NEWTON_REUSE_WIDE: the same for 36 <= NV <= 48 with chol_solve_bcast_wide's factor (on with CHOL_BCAST_WIDE)
#ifndef NEWTON_REUSE_WIDE
#define NEWTON_REUSE_WIDE CHOL_BCAST_WIDE
#endif
// @section switches


// a condition that is the same on every lane (from warp_sum or the like), as a vote: the compiler then knows the branch
// is uniform. Without it the Newton loop counts as divergent control flow and every shuffle and __syncwarp() in it, and
// in the functions it calls (CHOL_SOLVE), gets a divergence check (BRA.DIV / BRA.CONV, and no scheduling across it):
// chol_solve_bcast 8.2k cycles from a uniform caller, 12.9k from a divergent one (V100). The other source of such
// checks is add_contact's shared atomicAdd, whose result is used in the divergent collision code: in k_substep it costs
// the whole kernel its convergence, in the split forward only k_pre. Split forward, ms per control step (a 4096-state
// corpus, 10 iterations, alternating runs): V100 6.34 against 7.27 without, RTX 3090 3.07 against 3.14
#define UNIFORM(c) __all_sync(0xffffffffu, (c))
// the same for an integer that is the same on every lane (a count in shared memory): its bits through votes, for loop
// bounds around shuffles and ballots
__device__ __forceinline__ int uniform_int(int x, int bits) {
  int u = 0;
#pragma unroll
  for (int b = 0; b < bits; b++) u |= (int)__any_sync(0xffffffffu, (x >> b) & 1) << b;
  return u;
}

// Dependent launches (sm_90 and later; cuda.SM90_TUNED sets DK_PDL where they were measured).
// DK_LAUNCH(early, split, kern, grid, block, smem, st, args ...): with `early`, kern may start once every block of the
// stream's previous kernel has called DK_RELEASE_NEXT() or ended, and must call DK_WAIT_PREV() before it reads that
// kernel's results. split >= 0: the percentage of an SM's memory to use as shared memory in this launch (a graph node
// keeps its own). DK_PDL 0: normal launches, the two calls empty
#if !defined(DK_PDL) || __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ < 1205  // (the split's attribute; used: 12.9)
#undef DK_PDL
#define DK_PDL 0
#endif
#if DK_PDL
#define DK_RELEASE_NEXT() cudaTriggerProgrammaticLaunchCompletion()
#define DK_WAIT_PREV() cudaGridDependencySynchronize()
template <class... P, class... Args>
static inline cudaError_t dk_launch(bool early, int split, void (*kern)(P...), int grid, int block, size_t smem,
                                    cudaStream_t st, Args... args) {
  cudaLaunchAttribute at[2] = {};
  int n = 0;
  if (early) {
    at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (split >= 0) {
    at[n].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    at[n++].val.sharedMemCarveout = split;
  }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(grid); c.blockDim = dim3(block); c.dynamicSmemBytes = smem; c.stream = st;
  c.attrs = at; c.numAttrs = n;
  return cudaLaunchKernelEx(&c, kern, static_cast<P>(args)...);
}
#define DK_LAUNCH(early, split, kern, grid, block, smem, st, ...) \
  dk_launch(early, split, kern, grid, block, smem, st, __VA_ARGS__)
#else
#define DK_RELEASE_NEXT()
#define DK_WAIT_PREV()
#define DK_LAUNCH(early, split, kern, grid, block, smem, st, ...) kern<<<grid, block, smem, st>>>(__VA_ARGS__)
#endif

// phase boundary: a __syncwarp() in every build (the code relies on it), plus per-phase cycle counters of one world
// (lane 0) with -DDK_PROFILE; phases: PROF_PHASES in step.py
#ifdef DK_PROFILE
#define PROF_START() do { __syncwarp(); if (lane == 0) s.prof_t = s.prof_u = clock64(); } while (0)
#define PROF(k) do { __syncwarp(); if (lane == 0) { long long t_ = clock64(); s.prof[k] += t_ - s.prof_t; s.prof_t = s.prof_u = t_; } __syncwarp(); } while (0)
#define SUBPROF(k) do { __syncwarp(); if (lane == 0) { long long t_ = clock64(); s.prof[k] += t_ - s.prof_u; s.prof_u = t_; } __syncwarp(); } while (0)
#else
#define SUBPROF(k)
#define PROF_START() __syncwarp()
#define PROF(k) __syncwarp()
#endif

// inlining of the larger helpers: code size (instruction fetch) against call overhead (an A / B switch, e.g.
// -DDK_INL_MATVEC=__noinline__). newton_grad not inlined (one copy instead of two): RTX 3090 1.3% faster, V100 0.2%;
// matvec, total_cost or refresh not inlined: no gain beyond the noise on the RTX 3090
#ifndef DK_INL_COLLIDE
#define DK_INL_COLLIDE
#endif
#ifndef DK_INL_ROWSJV
#define DK_INL_ROWSJV
#endif
#ifndef DK_INL_GRAD
#define DK_INL_GRAD __noinline__
#endif
#ifndef DK_INL_MATVEC
#define DK_INL_MATVEC __forceinline__
#endif
#ifndef DK_INL_COST
#define DK_INL_COST
#endif

