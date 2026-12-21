#!/bin/bash
#SBATCH --job-name=ne-bench
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/nablaengine-parity/logs/bench_%j.out
# Speed of one engine commit on GH200: float64 on GPUs 0-1, float32 on GPUs 2-3 (scenes split in two halves).
#   sbatch --export=ALL,REF=<sha> bench.sbatch
set -u
P=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nablaengine-parity
export NABLAENGINE_MIRROR=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/NablaEngine.git
B=$P/engines/${REF:0:12}
[ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show "$REF:tools/build_ref.sh") $REF $B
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
