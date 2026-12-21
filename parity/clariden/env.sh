# Clariden (GH200, aarch64) environment of the parity chain, sourced inside the uenv by run.sh.
# Inputs: ENGINE_DIR (a checkout made by tools/build_ref.sh: the engine under test) and PARITY_DIR (a checkout of this
# repo whose parity/ runs; default ENGINE_DIR). Keep PARITY_DIR fixed to compare engine commits like for like. Data, assets and the Python env are the nabla-hoi root's,
# read only. Every engine commit gets its own kernel cache.
SCRATCH_BASE="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
H="${HOI_ROOT:-$SCRATCH_BASE/nabla-hoi-20261209}"             # venv, assets, data4/data5 (read only)
P="${PARITY_ROOT:-$SCRATCH_BASE/nablaengine-parity}"          # this chain's builds, caches, outputs
SHA=$(awk '$1=="sha"{print substr($2,1,12)}' "$ENGINE_DIR/ENGINE_COMMIT")
export PATH=$H/venv/bin:$PATH NVCC=$(command -v nvcc)
export PYTHONPATH=$ENGINE_DIR/src:${PARITY_DIR:-$ENGINE_DIR}/parity
export DK_FP64=${DK_FP64:-1} DK_CCD_DOUBLE=1 DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1
export DK_CACHE_DIR=${PARITY_CACHE:-$P/cache}/$SHA-fp$DK_FP64 JAX_COMPILATION_CACHE_DIR=$P/cache/jax   # PARITY_CACHE: a cold cache for timing
export XLA_PYTHON_CLIENT_PREALLOCATE=false MUJOCO_GL=egl PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOI_ASSETS=$H/assets HOI_DATA4=$H/data4 HOI_DATA5=$H/data5 HOI_PYLIB=$H/pylib_b
export HOI_MPC43=${HOI_MPC43:-$H/out/mpc43b}   # steps 45 and 46: the merged planner plans (OMOMO-derived, kept on Clariden only)
