#!/bin/bash
#SBATCH --job-name=diffsim
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/diffsim-bench-20261221/logs/%x-%j.out
# The simulator comparison on one GH200 node, one simulator per GPU:
#   GPU 0 NablaEngine (jax_ffi, parity environment), GPU 1 MJX, GPU 2 MuJoCo Warp then Newton, GPU 3 Genesis
#   (and its forward with the approximate integrator its gradient needs).
# Each process runs on the 72 cores of its GPU's Grace CPU. PLAN=smoke: small batches and short timings (checks and caches); PLAN=full: 1,024 and 4,096 worlds, forward and
# forward + backward, each setting in its own process.
#   cbatch --cluster CSCS ... --export=ALL,PLAN=full diffsim.sbatch
# Inputs: $D/code (this folder's parent, parity/bench_diffsim), $D/venv-dsim (JAX, MJX, MuJoCo Warp, Newton),
# $D/venv-gs (PyTorch, Genesis), the engine checkout $ENGINE_DIR (tools/build_ref.sh).
set -u
D=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/diffsim-bench-20261221
P=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nablaengine-parity
ENGINE_DIR=${ENGINE_DIR:-$P/engines/4df7d60c0af9}
PLAN=${PLAN:-smoke}
O=$D/out/${PLAN}-${SLURM_JOB_ID}; mkdir -p $O
cat > $O/steps.sh <<EOS
set -u
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export JAX_COMPILATION_CACHE_DIR=$D/cache/jax WARP_CACHE_PATH=$D/cache/warp
cd $D/code
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > $O/gpus.txt
if [ $PLAN = smoke ]; then SIZES="64 1024"; MIN=1; else SIZES="1024 4096"; MIN=5; fi
gpu() { local g=\$1; shift; for c in "\$@"; do echo "\$(date +%H:%M:%S) GPU \$g: \$c"; CUDA_VISIBLE_DEVICES=\$g timeout 900 taskset -c \$((72 * g))-\$((72 * g + 71)) bash -c "\$c" < /dev/null; done; }
NE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c 'export ENGINE_DIR=$ENGINE_DIR DK_FP64=0; source $ENGINE_DIR/parity/clariden/env.sh; export DK_FOREST_CHOL_WIDE=1 DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CACHE_DIR=$D/cache/dk-4df7d60c0af9-fp0 ENGINE_SHA=4df7d60c0af9 XLA_PYTHON_CLIENT_PREALLOCATE=false; cd $D/code; python bench_nabla.py"
J=$D/venv-dsim/bin/python; G=$D/venv-gs/bin/python
runs() { local pre=\$1 post=\$2; for n in \$SIZES; do for md in fwd grad; do echo "\$pre $O/res.jsonl --worlds \$n --mode \$md --min-s \$MIN\$post"; done; done; }
mapfile -t A0 < <(runs "\$NE" "'")
mapfile -t A1 < <(runs "\$J bench_mjx.py" "")
mapfile -t A2a < <(runs "\$J bench_mjwarp.py" "")
A1+=("MJX_PRECISION=default \$J bench_mjx.py $O/res.jsonl --worlds 1024 --mode fwd --min-s \$MIN")
A2b=()   # Newton: 1,024 worlds only (its states go non-finite; the 4,096-world gradient would not fit)
for md in fwd grad; do A2b+=("NEWTON_SUBSTEPS=8 \$J bench_newton.py $O/res.jsonl --worlds \${SIZES%% *} --mode \$md --min-s \$MIN"); done
[ $PLAN = smoke ] && A2b+=("NEWTON_SUBSTEPS=32 \$J bench_newton.py $O/res.jsonl --worlds 64 --mode fwd --min-s 1")
mapfile -t A3 < <(runs "\$G bench_genesis.py" "")
for n in \$SIZES; do A3+=("GS_APPROX=1 \$G bench_genesis.py $O/res.jsonl --worlds \$n --mode fwd --min-s \$MIN"); done
gpu 0 "\${A0[@]}" > $O/gpu0.log 2>&1 &
gpu 1 "\${A1[@]}" > $O/gpu1.log 2>&1 &
gpu 2 "\${A2a[@]}" "\${A2b[@]}" > $O/gpu2.log 2>&1 &
gpu 3 "\${A3[@]}" > $O/gpu3.log 2>&1 &
wait
EOS
echo "start $(date +%H:%M:%S) plan $PLAN out $O"
srun --nodes=1 --ntasks=1 --cpus-per-task=288 --cpu-bind=none bash $O/steps.sh < /dev/null
echo "end $(date +%H:%M:%S)"
grep -h RESULT $O/gpu*.log | cut -c1-400
