#!/bin/bash
#SBATCH --job-name=upcheck
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:05:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/diffsim-bench-20261221/logs/%x-%j.out
# Does upstream NablaEngine (sailab-ai 1.0.5) run the benchmark scene? GPU 0/1: upstream forward / gradient at 1,024
# worlds; GPU 2/3: this fork (4df7d60c0af9, P2P switches) the same, both from cold engine caches. The environments are
# files sourced inside the uenv (so nvcc is the uenv's). Forward runs save final states for a comparison.
set -u
D=$SCRATCH/diffsim-bench-20261221; P=$SCRATCH/nablaengine-parity; H=$SCRATCH/nabla-hoi-20261209
UPD=$P/engines/${UP:?}-upstream; FK=$P/engines/4df7d60c0af9
O=$D/out/upcheck-$SLURM_JOB_ID; mkdir -p $O $O/cache
cd $D/code
sed -e 's/jax_ffi.warm_words()/(jax_ffi.warm_words() if hasattr(jax_ffi, "warm_words") else m.nv)/' \
    -e 's/common.record(a.out, "NablaEngine"/common.record(a.out, os.environ.get("SIM_LABEL", "NablaEngine")/' \
    -e 's/        extra.update(common.plausible(np.asarray(out\[0\])\[:, z\], st\["qpos"\]\[:, z\]))/        extra.update(common.plausible(np.asarray(out[0])[:, z], st["qpos"][:, z])); np.save(os.environ["QOUT"], np.asarray(out[0])) if os.environ.get("QOUT") else None/' \
    bench_nabla.py > bench_nabla_up.py
cat > $O/env_base.sh <<EOS
export PATH=$H/venv/bin:\$PATH; export NVCC=\$(command -v nvcc)
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 DK_FP64=0 JAX_COMPILATION_CACHE_DIR=$O/cache/jax
echo "nvcc: \$NVCC \$(\$NVCC --version | tail -1)"
EOS
cat > $O/env_up.sh <<EOS
source $O/env_base.sh
export PYTHONPATH=$UPD/src DK_CACHE_DIR=$O/cache/dk-up ENGINE_SHA=$UP SIM_LABEL="NablaEngine 1.0.5 (upstream)"
EOS
cat > $O/env_fork.sh <<EOS
source $O/env_base.sh
export ENGINE_DIR=$FK; source $FK/parity/clariden/env.sh
export DK_FP64=0 DK_FOREST_CHOL_WIDE=1 DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1
export DK_CACHE_DIR=$O/cache/dk-fork JAX_COMPILATION_CACHE_DIR=$O/cache/jax ENGINE_SHA=4df7d60c0af9 SIM_LABEL="NablaEngine (fork m28)"
EOS
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
cat > $O/run.sh <<EOS
# run.sh GPU ENVFILE MODE TAG [QOUT]
g=\$1; ef=\$2; md=\$3; tag=\$4; q=\${5:-}
CUDA_VISIBLE_DEVICES=\$g QOUT=\$q timeout 240 taskset -c \$((72*g))-\$((72*g+71)) $UE bash -c "source \$ef; cd $D/code; python bench_nabla_up.py $O/res.jsonl --worlds 1024 --mode \$md --min-s 3" > $O/\$tag.log 2>&1 < /dev/null
echo "\$tag rc=\$?"
EOS
echo "start $(date +%T) upstream $UP"
srun --nodes=1 --ntasks=1 --cpus-per-task=288 --cpu-bind=none bash -c "
bash $O/run.sh 0 $O/env_up.sh fwd up_fwd $O/q_up.npy &
bash $O/run.sh 1 $O/env_up.sh grad up_grad &
bash $O/run.sh 2 $O/env_fork.sh fwd fork_fwd $O/q_fork.npy &
bash $O/run.sh 3 $O/env_fork.sh grad fork_grad &
wait" < /dev/null
echo "end $(date +%T)"
for t in up_fwd up_grad fork_fwd fork_grad; do echo "== $t"; grep -h "^nvcc:" $O/$t.log | head -1; grep -E "^RESULT" $O/$t.log | cut -c1-700; grep -E "Error|error:" $O/$t.log | head -3 | cut -c1-300; done
$H/venv/bin/python -c "
import numpy as np, os
if os.path.exists('$O/q_up.npy') and os.path.exists('$O/q_fork.npy'):
    a, b = np.load('$O/q_up.npy'), np.load('$O/q_fork.npy')
    d = np.abs(a - b); print('final qpos, upstream vs fork: max', d.max(), 'p99', np.quantile(d, 0.99), 'median', np.median(d), 'finite', np.isfinite(a).all())
"
