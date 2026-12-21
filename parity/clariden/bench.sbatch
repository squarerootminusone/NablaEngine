#!/bin/bash
#SBATCH --job-name=ne-bench
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/bench_%j.out
# Pass --account=<acct> (or set SBATCH_ACCOUNT) when submitting.
# Speed of one engine commit on GH200: float64 on GPUs 0-1, float32 on GPUs 2-3 (scenes split in two halves).
#   sbatch --export=ALL,REF=<sha> bench.sbatch
set -u
SCRATCH_BASE="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
P="${PARITY_ROOT:-$SCRATCH_BASE/nablaengine-parity}"
export NABLAENGINE_MIRROR="${NABLAENGINE_MIRROR:-$SCRATCH_BASE/NablaEngine.git}"
B=$P/engines/${REF:0:12}
[ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show "$REF:tools/build_ref.sh" 2>/dev/null || git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $REF $B
export ENGINE_DIR=$B
SHA=$(awk '$1=="sha"{print substr($2,1,12)}' $B/ENGINE_COMMIT)
O=$P/bench/$SHA; mkdir -p $O
A=s1_push_cube,s2_rod_cube,s3_shadow_poke_cube,s17_g1_largebox_rubble
Z=s4_g1_smallbox,s5_grab_phone,s21_g1_largebox_artic
echo "start $(date +%H:%M:%S) engine $SHA"
i=0; for fp in 1 0; do for sc in $A $Z; do
  DK_FP64=$fp bash $B/parity/clariden/run.sh "CUDA_VISIBLE_DEVICES=$i timeout 1600 python bench.py $O/fp${fp}_$i.json --scenes $sc" > $O/fp${fp}_$i.log 2>&1 &
  i=$((i + 1)); done; done; wait
echo "end $(date +%H:%M:%S)"; ls $O
