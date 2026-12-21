#!/bin/bash
#SBATCH --job-name=ne-refsmoke
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:05:00
#SBATCH --output=logs/refsmoke_%j.out
# Pass --account=<acct> (or set SBATCH_ACCOUNT) when submitting.
# A refactor's runtime smoke (scripts/refactor_smoke.py): the G1 control step and its gradient on BASE and HEAD,
# compared bitwise. Both use one kernel cache, so identical generated source loads the same library.
#   cbatch --cluster clariden --desc ... --eta 5m --export=ALL,BASE=<sha>,HEAD=<sha> refactor_smoke.sbatch
set -u
SCRATCH_BASE="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
P="${PARITY_ROOT:-$SCRATCH_BASE/nablaengine-parity}"
export NABLAENGINE_MIRROR="${NABLAENGINE_MIRROR:-$SCRATCH_BASE/NablaEngine.git}"
for R in $BASE $HEAD; do
  B=$P/engines/${R:0:12}
  [ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $R $B
done
H=$P/engines/${HEAD:0:12}
O=$P/refsmoke/${BASE:0:12}_${HEAD:0:12}; mkdir -p $O
for R in $BASE $HEAD; do
  # HEAD's smoke script on each tree's engine; one shared cache (identical source: the same library)
  ENGINE_DIR=$P/engines/${R:0:12} PARITY_DIR=$H bash $H/parity/clariden/run.sh \
    "export DK_CACHE_DIR=$P/cache/refsmoke-fp\$DK_FP64 PYTHONPATH=$P/engines/${R:0:12}/src; python $H/scripts/refactor_smoke.py --out $O/${R:0:12}.json" \
    > $O/${R:0:12}.log 2>&1 || { echo "smoke failed on ${R:0:12}"; tail -20 $O/${R:0:12}.log; }
done
ENGINE_DIR=$H bash $H/parity/clariden/run.sh "python $H/scripts/refactor_smoke.py --compare $O/${BASE:0:12}.json $O/${HEAD:0:12}.json"
