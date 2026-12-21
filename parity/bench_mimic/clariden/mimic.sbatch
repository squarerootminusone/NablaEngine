#!/bin/bash
#SBATCH --job-name=mimicbench
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/mimicbench-20261221/logs/%x-%j.out
# ∇Mimic (NablaPO 0.1.1) on upstream NablaEngine 1.0.5 and on this fork, one GH200 each:
#   GPU 0 upstream x LAFAN1, GPU 1 fork x LAFAN1, GPU 2 upstream x BONES-SEED, GPU 3 fork x BONES-SEED.
# PLAN=smoke (10 updates, a short engine benchmark) or full. Needs ENGINE_UP, ENGINE_FORK, VENV, DATA_ROOT, WARP_ROOT
# (clariden/env.sh); UENV_REPO and UENV_IMAGE optional. Outputs $BENCH_DIR/out/<plan>-<job>/<engine>_<data>/.
set -u
D=${BENCH_DIR:-$SCRATCH/mimicbench-20261221}
export BENCH_CODE=$D/code
O=$D/out/${PLAN:-smoke}-$SLURM_JOB_ID; mkdir -p $O
UENV_ARGS=(); [ -n "${UENV_REPO:-}" ] && UENV_ARGS=(--repo "$UENV_REPO")   # as parity/clariden/run.sh
UE="uenv ${UENV_ARGS[*]} run ${UENV_IMAGE:-pytorch/v2.9.1:v2} --view=default --"
echo "start $(date -u +%T) $(hostname) plan ${PLAN:-smoke}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv > $O/gpus.txt
i=0
for a in up:lafan1 fork:lafan1 up:bones fork:bones; do
  e=${a%%:*}; d=${a##*:}
  CUDA_VISIBLE_DEVICES=$i taskset -c $((72 * i))-$((72 * i + 71)) $UE bash $BENCH_CODE/clariden/arm.sh $e $d $O/${e}_$d \
    > $O/${e}_$d.log 2>&1 < /dev/null &
  i=$((i + 1))
done
wait
grep -h "TRAIN_RC\|BENCH_RC" $O/*.log
grep -h "^RESULT" $O/*.log | cut -c1-300
echo "end $(date -u +%T)"
