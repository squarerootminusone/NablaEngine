#!/bin/bash
#SBATCH --job-name=ne-parity
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/chain_%j.out
# Pass --account=<acct> (or set SBATCH_ACCOUNT) when submitting.
# The MuJoCo C parity chain for one engine commit, float64, on one GH200 node (4 GPUs).
#   sbatch --export=ALL,REF=<sha>,MODE=validate,STEPS="1 2 3",WIN=16 chain.sbatch
# REF: commit of squarerootminusone/NablaEngine (built from the Clariden mirror into $P/engines/<sha12>).
# PREF: commit whose parity/ code runs (default REF); fix it across a comparison so only the engine differs.
# MODE: validate (one step and free run against MuJoCo C) or gradcheck (adjoint against MuJoCo central differences).
# WIN: worlds per scene for steps 3 and later (16 fits a debug job; 64 is the full set). Steps 1 and 2 always run in
# full. The four GPUs walk the steps and share scenes through the lock files; finished scenes are skipped, so
# resubmit until summarize.py reports every scene done. Longer jobs: sbatch --partition=normal --time=04:00:00 with
# TLIM=<seconds the workers may run> (default 1680, for the 30-minute debug limit).
# MATCH: only scenes whose name contains it (with TAG=<name>, written to a separate out dir).
# RUNNER: all (default: runall.py, one queue over every step, longest scene first) or steps (the older per-GPU walk
# through the steps). JOBS: scenes per GPU at once (default 8 with runall, 2 with steps). Heavy scenes can run out of memory in k_adjoint when paired; resubmit
# with JOBS=1 to redo just the scenes that errored. Step 8 (clutter2 pairs) always runs one at a time. Converged solver
# settings for both simulators.
# BENCH (validate, default 1): the job that first claims this engine's bench (bench/<sha12>.claim) also runs the speed
# bench (bench.sbatch's layout, about 7 min on the 4 GPUs) after its workers stop; the workers get 480 s less of TLIM.
set -u
SCRATCH_BASE="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
P="${PARITY_ROOT:-$SCRATCH_BASE/nablaengine-parity}"
export NABLAENGINE_MIRROR="${NABLAENGINE_MIRROR:-$SCRATCH_BASE/NablaEngine.git}"
MODE=${MODE:-validate}; STEPS=${STEPS:-$(seq 1 46)}; WIN=${WIN:-16}
B=$P/engines/${REF:0:12}
[ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $REF $B   # main's: legacy/ and snap/ have none
export ENGINE_DIR=$B
PREF=${PREF:-$REF}; PB=$P/engines/${PREF:0:12}
[ -f $PB/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $PREF $PB
export PARITY_DIR=$PB
SHA=$(awk '$1=="sha"{print substr($2,1,12)}' $B/ENGINE_COMMIT)
Q=${PARITY_SUBSET:-1}; QS=; [ $Q -gt 1 ] && QS=-q$Q   # PARITY_SUBSET=K: every Kth scene of each step (subset.py)
export PARITY_SUBSET=$Q
O=$P/out/$SHA-fp${DK_FP64:-1}-w$WIN$QS${TAG:+-$TAG}/$MODE; mkdir -p $O $P/logs/$SHA
F='--iterations 200 --tolerance 0 --ls-iterations 50 --ccd-iterations 200 --ccd-tolerance 1e-10'
[ $MODE = gradcheck ] && F=''
echo "start $(date +%H:%M:%S) engine $SHA parity ${PREF:0:12} mode $MODE steps $(echo $STEPS | tr '\n' ' ') worlds $WIN"
for s in $STEPS; do mkdir -p $O/stage$s; done   # (a lock whose job is gone is taken over: hoi.pool.claim)
# hoi's speed switches (no effect on a hoi without them): engine one-step in chunks of 512 states, MuJoCo C passes in
# 6 processes, the MuJoCo C side cached across engine commits
export HOI_ENGINE_CHUNK=${HOI_ENGINE_CHUNK:-512} HOI_REF_PROCS=${HOI_REF_PROCS:-6} HOI_REF_CACHE=${HOI_REF_CACHE:-$P/refcache}
BN=0; TL=${TLIM:-1680}
if [ $MODE = validate ] && [ "${BENCH:-1}" = 1 ] && [ -z "${TAG:-}" ] && [ ${Q} = 1 ] && mkdir $P/bench/$SHA.claim 2>/dev/null; then
  BN=1; TL=$((TL - 480)); echo "this job benches $SHA"; fi
if [ "${RUNNER:-all}" = all ]; then   # one queue over all steps, longest first (runall.py)
  bash $PB/parity/clariden/run.sh "HOI_CHUNK=512 python runall.py $MODE --steps '$(echo $STEPS | tr '\n' ' ')' --out $O --jobs ${JOBS:-8} --tlim $(($TL - SECONDS)) --worlds $WIN ${MATCH:+--match $MATCH} -- $F" > $P/logs/$SHA/${MODE}_w${WIN}${QS}${TAG:+-$TAG}_all_$SLURM_JOB_ID.log 2>&1
else for g in 0 1 2 3; do rev=""; [ $MODE = validate ] && [ $((g % 2)) = 1 ] && rev=--reverse
  bash $PB/parity/clariden/run.sh "for s in $(echo $STEPS | tr '\n' ' '); do W=; [ \$s -ge 3 ] && W=$WIN; J=${JOBS:-2}; [ \$s = 8 ] && J=1; t=\$((${TL} - $SECONDS - SECONDS)); [ \$t -gt 30 ] || break; HOI_WORLDS=\$W HOI_CHUNK=512 CUDA_VISIBLE_DEVICES=$g timeout \$t python subset.py $MODE --stage \$s $rev ${MATCH:+--match $MATCH} --jobs \$J --out $O/stage\$s $F || break; done" > $P/logs/$SHA/${MODE}_w${WIN}${QS}${TAG:+-$TAG}_g$g.log 2>&1 &
done; wait; fi
if [ $BN = 1 ]; then   # the speed bench, alone on the node (bench.sbatch's split: float64 on GPUs 0-1, float32 on 2-3)
  BO=$P/bench/$SHA; mkdir -p $BO; i=0; echo "bench start $(date +%H:%M:%S)"
  for fp in 1 0; do for sc in s1_push_cube,s2_rod_cube,s3_shadow_poke_cube,s17_g1_largebox_rubble s4_g1_smallbox,s5_grab_phone,s21_g1_largebox_artic; do
    DK_FP64=$fp bash $PB/parity/clariden/run.sh "CUDA_VISIBLE_DEVICES=$i timeout 450 python bench.py $BO/fp${fp}_$i.json --scenes $sc" > $BO/fp${fp}_$i.log 2>&1 &
    i=$((i + 1)); done; done; wait; echo "bench end $(date +%H:%M:%S)"; ls $BO
fi
bash $PB/parity/clariden/run.sh "python summarize.py $O ${PREF:0:12}" | tail -3
echo "end $(date +%H:%M:%S)"
