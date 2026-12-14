#!/bin/bash
#SBATCH --job-name=ne-p2p
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/paulmist/nablaengine-parity/logs/p2p_%j.out
# Play2Perfect's objects (handplay task.objects=p2p) against MuJoCo C, float64: the strict verdict of
# play2perfect-objects tools/p2pcheck.py at training defaults, floating hand (s_float) and on the KUKA arm (s_arm2).
# Needs an engine with per-world objects (feat/p2p-objects, legacy/p2p-objects) and a handplay snapshot:
#   sbatch --export=ALL,REF=<sha>,HANDPLAY=<dir with handplay/ and tools/> p2p.sbatch
set -u
P=/iopsstor/scratch/cscs/paulmist/nablaengine-parity
export NABLAENGINE_MIRROR=/iopsstor/scratch/cscs/paulmist/NablaEngine.git
B=$P/engines/${REF:0:12}
[ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show "$REF:tools/build_ref.sh" 2>/dev/null || git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $REF $B
SHA=$(awk '$1=="sha"{print substr($2,1,12)}' $B/ENGINE_COMMIT)
O=$P/out/$SHA-fp1-p2p; mkdir -p $O
V=/iopsstor/scratch/cscs/paulmist/p2p-time-20261213/venv
run() {  # run GPU NAME args...
  local g=$1 n=$2; shift 2
  uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default -- bash -c "
    export PATH=$V/bin:\$PATH NVCC=\$(command -v nvcc) PYTHONPATH=$B/src:$HANDPLAY DK_CACHE_DIR=$P/cache/$SHA-fp1-p2p
    export JAX_COMPILATION_CACHE_DIR=$P/cache/jax XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1 DK_FOREST_FREE_GYRO=1 DK_FOREST_CCD_COOP=1 DK_FOREST_CHOL_WIDE=1 DK_CCD_DOUBLE=1 DK_FP64=1
    export CUDA_VISIBLE_DEVICES=$g; cd $HANDPLAY && timeout ${TLIM:-1650} python tools/p2pcheck.py $O/$n.json $*" > $O/$n.log 2>&1
  echo "$n rc=$? $(tail -1 $O/$n.log | cut -c1-300)"
}
echo "start $(date +%T) engine $SHA handplay $HANDPLAY"
run 0 s_float --cyl 1 --per 8 --steps 45 --grad 32 --grad_free --mjnative --tolfloor &
run 1 s_arm2 --cyl 1 --per 10 --steps 60 --arm --invweight per_world_mass --grad 40 --grad_free --mjnative --tolfloor &
wait
for n in s_float s_arm2; do python3 -c "import json; v=json.load(open('$O/$n.json'))['verdict']; print('$n verdict pass', v['pass'], 'grad', v.get('grad'))" 2>/dev/null || echo "$n: no result"; done
echo "end $(date +%T)"
