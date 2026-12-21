#!/bin/bash
#SBATCH --job-name=ne-refcache
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/refcache_%j.out
# Pass --account=<acct> (or set SBATCH_ACCOUNT) when submitting.
# Proof for hoi's speed changes: per scene (one per GPU), validate and gradcheck with the hoi before the change (orig),
# with the change and an empty cache (miss: computes and writes), and again (hit: loads). The result JSONs must be
# identical apart from timings. NEW: the subdir of T holding the changed hoi (default new); NEWENV: env for its runs
# (e.g. "HOI_REF_PROCS=6 HOI_ENGINE_CHUNK=512"); HOI_REF_CACHE is set for it.
#   sbatch --export=ALL,REF=<engine sha>,T=<dir holding orig/hoi and new/hoi>,SCENES="a b c d" refcache_check.sbatch
set -u
SCRATCH_BASE="${SCRATCH:-/iopsstor/scratch/cscs/${USER}}"
P="${PARITY_ROOT:-$SCRATCH_BASE/nablaengine-parity}"
export NABLAENGINE_MIRROR="${NABLAENGINE_MIRROR:-$SCRATCH_BASE/NablaEngine.git}"
B=$P/engines/${REF:0:12}
[ -f $B/ENGINE_COMMIT ] || bash <(git --git-dir=$NABLAENGINE_MIRROR show main:tools/build_ref.sh) $REF $B
export ENGINE_DIR=$B PARITY_DIR=$B
C=$T/cache-$SLURM_JOB_ID; O=$T/out-$SLURM_JOB_ID; mkdir -p $O
F='--iterations 200 --tolerance 0 --ls-iterations 50 --ccd-iterations 200 --ccd-tolerance 1e-10'
echo "start $(date +%T) engine ${REF:0:12} scenes $SCENES"
g=0
for sc in $SCENES; do
  bash $B/parity/clariden/run.sh "export CUDA_VISIBLE_DEVICES=$g HOI_WORLDS=16 HOI_CHUNK=512; for mode in validate gradcheck; do
      FF=; [ \$mode = validate ] && FF='$F'
      for v in orig new-miss new-hit; do d=\${v%%-*}; [ \$d = new ] && d=${NEW:-new}; t0=\$(date +%s)
        ( cd $T/\$d && if [ \$d != orig ]; then export HOI_REF_CACHE=$C ${NEWENV:-}; fi; PYTHONPATH=$B/src:$T/\$d timeout 1500 python -m hoi.\$mode --scene $sc --out $O/\$v/\$mode \$FF )
        echo \"$sc \$mode \$v \$(( \$(date +%s) - t0 )) s\"; done; done" > $O/$sc.log 2>&1 &
  g=$((g + 1))
done; wait
python3 - $O $SCENES <<'EOF'
import json, sys
from pathlib import Path
O, scenes = Path(sys.argv[1]), sys.argv[2:]
def strip(x):   # timings and the time-dependent fields out
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in ("seconds",)}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x
for sc in scenes:
    for mode, ext in (("validate", ".json"), ("gradcheck", ".grad.json")):
        f = {v: O / v / mode / f"{sc}{ext}" for v in ("orig", "new-miss", "new-hit")}
        if not all(p.exists() for p in f.values()):
            print(f"{sc} {mode}: missing {[v for v, p in f.items() if not p.exists()]}"); continue
        j = {v: json.dumps(strip(json.load(open(p))), sort_keys=True) for v, p in f.items()}
        print(f"{sc} {mode}: miss {'==' if j['new-miss'] == j['orig'] else '!='} orig, "
              f"hit {'==' if j['new-hit'] == j['orig'] else '!='} orig")
EOF
grep -h " s$" $O/*.log
ls $C/*/ | head; echo "end $(date +%T)"
