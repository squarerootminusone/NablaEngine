#!/bin/bash
#SBATCH --job-name=diffsim-x
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:30:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/diffsim-bench-20261221/logs/%x-%j.out
# The second round of the comparison on one GH200 node: DiffMJX with Contacts From Distance on GPUs 0 and 3 (fixed
# step; 1,024 and 4,096 worlds) and with its adaptive integration on GPUs 1 and 0/3, JaxSim on GPU 2, then MuJoCo C with
# finite-difference gradients on all 288 Grace cores once the GPUs are done.
# About 17 minutes: DiffMJX's compiles take minutes, and its adaptive runs reach the 7-minute limit per run (timeout
# 420). With debug full, --partition=preemptable on the command line.
#   cbatch --cluster CSCS ... diffsim_extra.sbatch
# Inputs: $D/code (parity/bench_diffsim), $D/venv-dsim (MuJoCo 4.2), $D/venv-jaxsim (JaxSim 0.10), and DiffMJX's
# environment $DMJX (MuJoCo 3.3.1 with the fork martius-lab/mujoco@diffmjx, mjx_diffrax; its setup follows diffmjx's
# uv.lock).
set -u
D=${SCRATCH:-/iopsstor/scratch/cscs/$USER}/diffsim-bench-20261221
DMJX=${DMJX:-${SCRATCH:-/iopsstor/scratch/cscs/$USER}/nabla-hoi-20261209/venv_dmjx}
O=$D/out/extra-${SLURM_JOB_ID}; mkdir -p $O
cat > $O/steps.sh <<EOS
set -u
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export JAX_COMPILATION_CACHE_DIR=$D/cache/jax_x
cd $D/code
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv > $O/gpus.txt
gpu() { local g=\$1; shift; for c in "\$@"; do echo "\$(date +%H:%M:%S) GPU \$g: \$c"; CUDA_VISIBLE_DEVICES=\$g timeout 420 taskset -c \$((72 * g))-\$((72 * g + 71)) bash -c "\$c" < /dev/null; done; }
X=$DMJX/bin/python; J=$D/venv-jaxsim/bin/python; M=$D/venv-dsim/bin/python
r() { echo "\$1 $O/res.jsonl --worlds \$2 --mode \$3 --min-s 5"; }
\$M make_sdf.py p2p_sharpa_iiwa_arm_hand.sdf          # JaxSim's model of the arm and hand
gpu 0 "\$(r "\$X bench_diffmjx.py" 1024 fwd)" "\$(r "\$X bench_diffmjx.py" 1024 grad)" "\$(r "DIFFMJX_ADAPTIVE=1 \$X bench_diffmjx.py" 4096 fwd)" > $O/gpu0.log 2>&1 &
gpu 1 "\$(r "DIFFMJX_ADAPTIVE=1 \$X bench_diffmjx.py" 1024 fwd)" "\$(r "DIFFMJX_ADAPTIVE=1 \$X bench_diffmjx.py" 1024 grad)" > $O/gpu1.log 2>&1 &
gpu 2 "\$(r "\$J bench_jaxsim.py" 1024 fwd)" "\$(r "\$J bench_jaxsim.py" 1024 grad)" "\$(r "\$J bench_jaxsim.py" 4096 fwd)" "\$(r "\$J bench_jaxsim.py" 4096 grad)" > $O/gpu2.log 2>&1 &
gpu 3 "\$(r "\$X bench_diffmjx.py" 4096 fwd)" "\$(r "\$X bench_diffmjx.py" 4096 grad)" "\$(r "DIFFMJX_ADAPTIVE=1 \$X bench_diffmjx.py" 4096 grad)" > $O/gpu3.log 2>&1 &
wait
echo "\$(date +%H:%M:%S) CPU: MuJoCo C with finite differences, 288 processes"
for n in 1024 4096; do for md in fwd grad; do timeout 300 \$M bench_mjc_fd.py $O/res.jsonl --worlds \$n --mode \$md --min-s 5 < /dev/null; done; done > $O/cpu.log 2>&1
EOS
echo "start $(date +%H:%M:%S) out $O"
srun --nodes=1 --ntasks=1 --cpus-per-task=288 --cpu-bind=none bash $O/steps.sh < /dev/null
echo "end $(date +%H:%M:%S)"
grep -h RESULT $O/*.log | cut -c1-400
