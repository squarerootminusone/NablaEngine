# The environment of one arm (sourced inside the pytorch uenv; ENGINE = up | fork). Inputs, all read only:
#   $NABLAPO_DIR   NablaPO 0.1.1 (sailab-ai/NablaPO e5ff5c1), with bones_seed_subset4096.toml in configs/eval
#   $DATA_ROOT     lafan1_g1 (the 40 CSVs of scripts/download_lafan1.sh), bones_seed (bones_seed_raw_compact.npz of
#                  scripts/download_bones_seed.sh), mujoco_menagerie
#   $WARP_ROOT     NablaPO's patched MuJoCo Warp (scripts/setup_mujoco_warp.sh) and warp-lang 1.18.0, for evaluation
#   $ENGINE_UP / $ENGINE_FORK   engine trees (git archive) with an ENGINE_COMMIT file
D=${BENCH_DIR:-${SCRATCH:-/iopsstor/scratch/cscs/$USER}/mimicbench-20261221}
export NABLAPO_DIR=${NABLAPO_DIR:-$D/NablaPO}
export PATH=${VENV:?}/bin:$PATH
export NVCC=$(command -v nvcc)
case "${ENGINE:?}" in
  up) E=${ENGINE_UP:?} ;;
  fork) E=${ENGINE_FORK:?} ;;
esac
SHA=$(awk '$1=="sha"{print substr($2,1,12)}' "$E/ENGINE_COMMIT")
export NABLAENGINE_DIR=$E ENGINE_SHA=$SHA
export PYTHONPATH=$NABLAPO_DIR/src:$E/src:${WARP_ROOT:?}/mujoco_warp:$WARP_ROOT/pydeps-warp
export DK_FP64=0 DK_CACHE_DIR=$D/cache/dk-$SHA JAX_COMPILATION_CACHE_DIR=$D/cache/jax-$SHA
export NABLAPO_JAX_CACHE=$D/cache/jax-$SHA NABLAPO_DATA=$D/data WARP_CACHE_PATH=$D/cache/warp
export LAFAN1_G1_DIR=${DATA_ROOT:?}/lafan1_g1 BONES_SEED_DIR=$DATA_ROOT/bones_seed MENAGERIE_DIR=$DATA_ROOT/mujoco_menagerie
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
