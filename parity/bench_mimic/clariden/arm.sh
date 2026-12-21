#!/bin/bash
# arm.sh ENGINE DATA OUT: one ∇Mimic training run (NablaPO's own config, seed 0) on one engine, then (LAFAN1 arms) the
# engine-only benchmark. PLAN=smoke: 10 updates, no evaluation, a short benchmark.
#   LAFAN1:     configs/lafan1_tracking.toml, LAFAN1_HOURS of training, evaluation lafan1_nominal_origin every 500 updates
#   BONES-SEED: configs/bones_seed_tracking.toml, BONES_HOURS of training, evaluation bones_seed_subset4096 every 1000
# (evaluation time is not counted as training time: NablaPO's trainer subtracts it from the budget clock).
set -u
ENGINE=$1 DATA=$2 OUT=$3
source $(dirname "$0")/env.sh
cd $NABLAPO_DIR
mkdir -p $(dirname $OUT)
echo "arm $ENGINE $DATA engine $ENGINE_SHA nvcc $NVCC $(date -u +%T)"
if [ "${PLAN:-full}" = smoke ]; then
  RUN="run.updates=10 run.ckpt_every=1000 run.full_ckpt_every=1000 eval.final_window=[]"
else
  RUN="run.ckpt_every=500 run.full_ckpt_every=100000"
fi
if [ $DATA = lafan1 ]; then
  [ "${PLAN:-full}" = smoke ] || RUN="$RUN run.hours=${LAFAN1_HOURS:-0.15} eval.protocol=lafan1_nominal_origin eval.extra_protocols=[] eval.every=500"
  nablapo-train configs/lafan1_tracking.toml --out $OUT --set run.seed=0 $RUN
else
  export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
  [ "${PLAN:-full}" = smoke ] || RUN="$RUN run.hours=${BONES_HOURS:-0.25} eval.protocol=bones_seed_subset4096 eval.every=1000 eval.final_window=[]"
  nablapo-train configs/bones_seed_tracking.toml --out $OUT --set run.seed=0 $RUN
fi
rc=$?
echo "TRAIN_RC=$rc $ENGINE $DATA $(date -u +%T)"
{ cat $NABLAENGINE_DIR/ENGINE_COMMIT; env | grep "^DK_" | grep -v DK_CACHE_DIR | sort; } > $OUT/engine.txt 2>/dev/null
if [ $DATA = lafan1 ]; then
  if [ "${PLAN:-full}" = smoke ]; then W="--worlds 2048 --min-s 1"; else W="--worlds 2048 8192 --min-s 3"; fi
  python $BENCH_CODE/bench_g1.py $(dirname $OUT)/bench_g1.jsonl --label $ENGINE $W
  echo "BENCH_RC=$? $ENGINE $(date -u +%T)"
fi
