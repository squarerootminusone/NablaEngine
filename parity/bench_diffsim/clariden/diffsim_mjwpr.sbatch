#!/bin/bash
#SBATCH --job-name=diffsim-mjw
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/diffsim-bench-20261221/logs/%x-%j.out
# MuJoCo Warp with a backward pass from pull requests #1535 and #1423 (bench_mjwarp_pr.py), and the gradient check
# (gradcheck.py) on one GH200 node:
#   GPU 0  #1535, forward and gradient at 1,024 and 4,096 worlds;   GPU 1  #1423, the same
#   GPU 2  the 16-world gradients of the check: NablaEngine, #1535, #1423, #1535 with an elliptic cone
#   GPU 3  #1535 with an elliptic cone at 1,024 worlds (a side note), after MuJoCo C's references for the check on its
#          cores: central differences of the rollout (both cones) and mjd_transitionFD chained.
# With debug full, --partition=preemptable on the command line.
#   cbatch --cluster CSCS ... diffsim_mjwpr.sbatch
# Inputs: $D/code (parity/bench_diffsim), the venvs venv-mjw1535 and venv-mjw1423 (each PR head with the Warp and
# MuJoCo its uv.lock names), venv-dsim (MuJoCo C), the engine checkout $ENGINE_DIR (tools/build_ref.sh).
set -u
D=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/diffsim-bench-20261221
P=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nablaengine-parity
ENGINE_DIR=${ENGINE_DIR:-$P/engines/4df7d60c0af9}
O=$D/out/mjwpr-${SLURM_JOB_ID}; mkdir -p $O/check
cat > $O/steps.sh <<EOS
set -u
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export JAX_COMPILATION_CACHE_DIR=$D/cache/jax
cd $D/code
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > $O/gpus.txt
gpu() { local g=\$1; shift; for c in "\$@"; do echo "\$(date +%H:%M:%S) GPU \$g: \$c"; CUDA_VISIBLE_DEVICES=\$g timeout 420 taskset -c \$((72 * g))-\$((72 * g + 71)) bash -c "\$c" < /dev/null; done; }
NE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c 'export ENGINE_DIR=$ENGINE_DIR DK_FP64=0; source $ENGINE_DIR/parity/clariden/env.sh; export DK_FOREST_CHOL_WIDE=1 DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1 DK_CACHE_DIR=$D/cache/dk-4df7d60c0af9-fp0 ENGINE_SHA=4df7d60c0af9 XLA_PYTHON_CLIENT_PREALLOCATE=false; cd $D/code; python bench_nabla.py"
pr() { echo "MJW_PR=\$1 \${3:-} WARP_CACHE_PATH=$D/cache/warp_\$1 $D/venv-mjw\$1/bin/python bench_mjwarp_pr.py \$2"; }
M=$D/venv-dsim/bin/python
A0=(); A1=()
for n in 1024 4096; do for md in fwd grad; do
  A0+=("\$(pr 1535 "$O/res.jsonl --worlds \$n --mode \$md --min-s 5")"); A1+=("\$(pr 1423 "$O/res.jsonl --worlds \$n --mode \$md --min-s 5")")
done; done
C="$O/check.jsonl --worlds 16 --mode grad --min-s 1 --dump $O/check"
A2=("\$NE \$C/nablaengine.npy'" "\$(pr 1535 "\$C/mjw1535.npy")" "\$(pr 1423 "\$C/mjw1423.npy")" "\$(pr 1535 "\$C/mjw1535_elliptic.npy" MJW_CONE=elliptic)")
A3=("\$M gradcheck.py ref $O/check" "\$M gradcheck.py ref $O/check --cone elliptic"
    "FD_PROCS=16 \$M bench_mjc_fd.py \$C/mujoco_c_transitionfd.npy"
    "\$(pr 1535 "$O/res.jsonl --worlds 1024 --mode fwd --min-s 5" MJW_CONE=elliptic)"
    "\$(pr 1535 "$O/res.jsonl --worlds 1024 --mode grad --min-s 5" MJW_CONE=elliptic)")
gpu 0 "\${A0[@]}" > $O/gpu0.log 2>&1 &
gpu 1 "\${A1[@]}" > $O/gpu1.log 2>&1 &
gpu 2 "\${A2[@]}" > $O/gpu2.log 2>&1 &
gpu 3 "\${A3[@]}" > $O/gpu3.log 2>&1 &
wait
\$M gradcheck.py compare $O/check $O/gradcheck.json > $O/gradcheck.log 2>&1
EOS
echo "start $(date +%H:%M:%S) out $O"
srun --nodes=1 --ntasks=1 --cpus-per-task=288 --cpu-bind=none bash $O/steps.sh < /dev/null
echo "end $(date +%H:%M:%S)"
grep -h RESULT $O/gpu*.log | cut -c1-400
cat $O/gradcheck.log
