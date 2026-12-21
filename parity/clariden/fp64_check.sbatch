#!/bin/bash
#SBATCH --job-name=ne-fp64q
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/nablaengine-parity/logs/fp64q_%j.out
# The float64 build's dynamics queries and backward float attributes: scripts/forest/dyn_query_check.py and
# scripts/forest/fp64_attrs_check.py with DK_FP64=0 and 1, one GPU per lane. REF: the engine commit under test;
# MAINREF: the commit whose float32 kin_tree outputs REF's must match bitwise (dyn_query_check --ref-src). Both are
# built with tools/build_ref.sh into $P/engines/<sha12> beforehand.
#   sbatch --export=ALL,REF=<sha>,MAINREF=<sha> parity/clariden/fp64_check.sbatch
set -u
P=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nablaengine-parity
B=$P/engines/${REF:0:12}; MB=$P/engines/${MAINREF:0:12}; export ENGINE_DIR=$B PARITY_DIR=$B
O=$P/out/fp64q-${REF:0:12}-$SLURM_JOB_ID; mkdir -p $O
A="python $B/scripts/forest/fp64_attrs_check.py"; D="python $B/scripts/forest/dyn_query_check.py"
C1=g1,torch,g1_params,g1_hands,multitree,slide_tendon,g1_gravity,multitree_gravity,slide_tendon_gravity,multitree_inertial
C2=kin_tree,kin_g1_forest,kin_g1_box,kin_multitree,kin_slide_tendon,terrain_g1,terrain_g1_box,torch_kin_g1_box
echo "start $(date +%T) engine ${REF:0:12} main ${MAINREF:0:12} out $O"
lane() {   # lane GPU FP64 "commands" (DK_FP64 set before env.sh, which names the kernel cache after it)
  ( export DK_FP64=$2; bash $B/parity/clariden/run.sh "export CUDA_VISIBLE_DEVICES=$1 JAX_ENABLE_X64=$2; $3" ) \
    > $O/lane$1.log 2>&1
  echo "lane $1 fp64=$2 rc=$? $(date +%T)"
}
lane 0 0 "$D --cases $C1 --out $O/dq_fp32_a.json" &
lane 1 1 "$D --cases $C1 --out $O/dq_fp64_a.json" &
lane 2 0 "$A --part sur --out $O/fp32_sur.npz; $A --part con --out $O/fp32_con.npz; \
          $D --cases $C2 --ref-src $MB/src --out $O/dq_fp32_b.json" &
lane 3 1 "$A --part sur --out $O/fp64_sur.npz; $A --part con --out $O/fp64_con.npz; $D --cases $C2 --out $O/dq_fp64_b.json" &
wait
bash $B/parity/clariden/run.sh "$A --compare $O" > $O/attrs.json 2>&1
echo "attrs compare rc=$?"; cat $O/attrs.json
python3 - $O <<'EOF'
import json, sys
from pathlib import Path
O = Path(sys.argv[1])
for p in ("fp32", "fp64"):
    for part in ("a", "b"):
        f = O / f"dq_{p}_{part}.json"
        if not f.exists():
            print(f"dyn_query_check {p} {part}: no result"); continue
        d = json.load(open(f))
        bad = [(c.get("case"), c.get("error", "")[:200]) for c in d["cases"] if not c.get("pass") and "skipped" not in c]
        print(f"dyn_query_check {p} {part}: {len(d['cases']) - len(bad)}/{len(d['cases'])} pass, failing: {bad}")
        for c in d["cases"]:
            if "bitwise_vs_ref_src" in c:
                print(f"  {c['case']}: bitwise vs main {c['bitwise_vs_ref_src']}")
EOF
echo "end $(date +%T)"
