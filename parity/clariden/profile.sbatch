#!/bin/bash
#SBATCH --job-name=ne-prof
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/nablaengine-parity/logs/prof_%j.out
# Where a parity chain job spends its time: the chain's own layout (4 GPUs, JOBS scenes each, steps walked through
# lock files) on a sample of steps, with GPU 0's worker under Nsight Systems (CUDA, OS runtime, CPU and Python
# sampling, child processes such as nvcc) and the whole node's GPU and CPU use logged every 5 s.
#   sbatch --export=ALL,REF=<sha>,STEPS="2 5 21 39",MODE=validate profile.sbatch
# PROF=0: no nsys (a plain timing). PREF: commit whose parity/ runs (default REF). COLD=1: an empty kernel cache
# (prof/<job>/cache). JOBS: scenes per GPU (default 2). ENVX: extra env for the workers, e.g. XLA_PYTHON_CLIENT_ALLOCATOR=platform
# Output: $P/prof/<sha12>-<jobid>/ (g0_s<step>.nsys-rep, gpu.log, cpu.log, ps.log, g<k>.log, timeline of scenes).
set -u
P=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nablaengine-parity
export NABLAENGINE_MIRROR=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/NablaEngine.git
NSYS=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nsight/ext/opt/nvidia/nsight-systems/2026.3.2/target-linux-sbsa-armv8/nsys
MODE=${MODE:-validate}; STEPS=${STEPS:-2 5 21 39}; WIN=${WIN:-16}; Q=${PARITY_SUBSET:-4}; TLIM=${TLIM:-1380}
B=$P/engines/${REF:0:12}
[ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $REF $B
PREF=${PREF:-$REF}; PB=$P/engines/${PREF:0:12}
[ -f $PB/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $PREF $PB
export ENGINE_DIR=$B PARITY_DIR=$PB PARITY_SUBSET=$Q
SHA=$(awk '$1=="sha"{print substr($2,1,12)}' $B/ENGINE_COMMIT)
R=$P/prof/$SHA-${SLURM_JOB_ID}; O=$R/out/$MODE; mkdir -p $O
[ "${COLD:-0}" = 1 ] && export PARITY_CACHE=$R/cache
F='--iterations 200 --tolerance 0 --ls-iterations 50 --ccd-iterations 200 --ccd-tolerance 1e-10'
[ $MODE = gradcheck ] && F=''
echo "start $(date +%T) engine $SHA mode $MODE steps $STEPS worlds $WIN subset $Q jobs ${JOBS:-2}; cpus $(nproc)"
# node monitors: GPU use per GPU, CPU use, and the busiest processes (what holds the cores)
nvidia-smi dmon -s um -d 5 -o T > $R/gpu.log 2>&1 & MON="$!"
vmstat -t 5 > $R/cpu.log 2>&1 & MON="$MON $!"
( while sleep 30; do echo "== $(date +%T)"; ps -eo pid,ppid,pcpu,rss,etimes,comm,args --sort=-pcpu | head -25 | cut -c1-220; nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader; done ) > $R/ps.log 2>&1 & MON="$MON $!"
WK=""
for s in $STEPS; do mkdir -p $O/stage$s; done
for g in 0 1 2 3; do rev=""; [ $MODE = validate ] && [ $((g % 2)) = 1 ] && rev=--reverse
  pre=""; [ $g = 0 ] && [ "${PROF:-1}" = 1 ] && pre="$NSYS profile --trace=cuda,nvtx,osrt --sample=cpu --cpuctxsw=process-tree --python-sampling=true --python-sampling-frequency=200 --trace-fork-before-exec=true --force-overwrite=true -o $R/g0_s\$s"
  bash $PB/parity/clariden/run.sh "for s in $STEPS; do W=; [ \$s -ge 3 ] && W=$WIN; J=${JOBS:-2}; [ \$s = 8 ] && J=1; t=\$((${TLIM} - SECONDS)); [ \$t -gt 30 ] || break; HOI_WORLDS=\$W HOI_CHUNK=512 CUDA_VISIBLE_DEVICES=$g ${ENVX:-} $pre timeout \$t python subset.py $MODE --stage \$s $rev --jobs \$J --out $O/stage\$s $F; echo \"step \$s done \$(date +%T)\"; done" > $R/g$g.log 2>&1 & WK="$WK $!"
done
wait $WK; kill $MON 2>/dev/null
echo "workers done $(date +%T)"
# per scene: phase seconds (MuJoCo reference, engine build/compile, engine run)
python3 - $O <<'EOF'
import json, glob, sys, collections
S = collections.defaultdict(float); n = 0
for f in glob.glob(sys.argv[1] + "/stage*/*.json"):
    if "summary" in f: continue
    try: s = json.load(open(f)).get("seconds")
    except Exception: continue
    if isinstance(s, dict):
        n += 1
        for k, v in s.items():
            if isinstance(v, (int, float)): S[k] += v
t = sum(S.values()) or 1
print(f"{n} scenes, {t / 60:.0f} scene-minutes")
for k, v in sorted(S.items(), key=lambda x: -x[1]): print(f"  {k:18s} {v / 60:7.1f} min {100 * v / t:5.1f}%")
EOF
for r in $R/g0_s*.nsys-rep; do [ -f "$r" ] || continue
  $NSYS stats --force-export=true --report osrt_sum,cuda_api_sum,cuda_gpu_kern_sum --format csv -o ${r%.nsys-rep} $r > /dev/null 2>&1 && echo "stats ${r##*/}"
done
echo "end $(date +%T) -> $R"
