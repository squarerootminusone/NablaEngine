#!/bin/bash
#SBATCH --job-name=diffsim-kv
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:10:00
#SBATCH --output=/iopsstor/scratch/cscs/%u/diffsim-bench-20261221/logs/%x-%j.out
# NablaEngine with the exact servo adjoint (clamp_kv=1) against the default (clamp_kv=0, MuJoCo Warp's surrogate):
# the gradient check of diffsim_mjwpr.sbatch (its MuJoCo C references and dumps, from job CHECK_FROM) and the speed.
#   GPU 0  fork, clamp_kv=1: the 16-world check, then the gradient at 1,024 worlds;  GPU 1  fork, clamp_kv=1, 4,096
#   GPU 2  upstream 1.0.5, clamp_kv=1: the check, then 1,024;  GPU 3  fork, clamp_kv=0, 1,024 (the same node), then
#          upstream's clamp_kv=0 check. Each process builds its adjoint variants into a cache of its own.
# The environments are files sourced inside the uenv (nvcc is the uenv's), as in upstream.sbatch.
#   cbatch --cluster CSCS ... --export=ALL,UP=906577d9da71,CHECK_FROM=<mjwpr job> diffsim_kv.sbatch
set -u
D=$SCRATCH/diffsim-bench-20261221; P=$SCRATCH/nablaengine-parity; H=$SCRATCH/nabla-hoi-20261209
UPD=$P/engines/${UP:?}-upstream; FK=$P/engines/4df7d60c0af9
O=$D/out/kv-$SLURM_JOB_ID; mkdir -p $O/check $O/cache
F=$D/out/mjwpr-${CHECK_FROM:?}/check
cp $F/fd_*.npy $F/nablaengine.npy $F/mjw1535.npy $O/check/
cd $D/code
sed -e 's/jax_ffi.warm_words()/(jax_ffi.warm_words() if hasattr(jax_ffi, "warm_words") else m.nv)/' \
    -e 's/common.record(a.out, "NablaEngine"/common.record(a.out, os.environ.get("SIM_LABEL", "NablaEngine")/' \
    bench_nabla.py > bench_nabla_up.py
cat > $O/env_base.sh <<EOS
export PATH=$H/venv/bin:\$PATH; export NVCC=\$(command -v nvcc)
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 DK_FP64=0
EOS
cat > $O/env_up.sh <<EOS
source $O/env_base.sh
export PYTHONPATH=$UPD/src ENGINE_SHA=$UP SIM_LABEL="NablaEngine 1.0.5 (upstream)"
EOS
cat > $O/env_fork.sh <<EOS
source $O/env_base.sh
export ENGINE_DIR=$FK; source $FK/parity/clariden/env.sh
export DK_FP64=0 DK_FOREST_CHOL_WIDE=1 DK_FFI_CMDBUF=1 DK_IW_HOIST=1 DK_CY_POOL=1 DK_CCD_NT=2 DK_DEFER_CYL=1
export ENGINE_SHA=4df7d60c0af9
EOS
UE="uenv --repo /iopsstor/scratch/cscs/wkim/.uenv-images run pytorch/v2.9.1:v2 --view=default --"
cat > $O/run.sh <<EOS
# run.sh GPU ENVFILE KV TAG ARGS...: bench_nabla_up.py ARGS, NABLA_CLAMP_KV=KV, caches of its own under TAG
g=\$1; ef=\$2; kv=\$3; tag=\$4; shift 4
echo "\$(date +%T) GPU \$g: \$tag kv=\$kv \$*"
CUDA_VISIBLE_DEVICES=\$g timeout 240 taskset -c \$((72*g))-\$((72*g+71)) $UE bash -c "source \$ef; export NABLA_CLAMP_KV=\$kv DK_CACHE_DIR=$O/cache/dk-\$tag JAX_COMPILATION_CACHE_DIR=$O/cache/jax-\$tag; cd $D/code; python bench_nabla_up.py \$*" < /dev/null
echo "rc=\$?"
EOS
C="$O/check.jsonl --worlds 16 --mode grad --min-s 1 --dump $O/check"
R="$O/res.jsonl --mode grad --min-s 5"
echo "start $(date +%T) upstream $UP check from $CHECK_FROM"
srun --nodes=1 --ntasks=1 --cpus-per-task=288 --cpu-bind=none bash -c "
(bash $O/run.sh 0 $O/env_fork.sh 1 fork1a $C/nablaengine_kv1.npy; bash $O/run.sh 0 $O/env_fork.sh 1 fork1a $R --worlds 1024) > $O/gpu0.log 2>&1 &
bash $O/run.sh 1 $O/env_fork.sh 1 fork1b $R --worlds 4096 > $O/gpu1.log 2>&1 &
(bash $O/run.sh 2 $O/env_up.sh 1 up1 $C/upstream_kv1.npy; bash $O/run.sh 2 $O/env_up.sh 1 up1 $R --worlds 1024) > $O/gpu2.log 2>&1 &
(bash $O/run.sh 3 $O/env_fork.sh 0 fork0 $R --worlds 1024; bash $O/run.sh 3 $O/env_up.sh 0 up0 $C/upstream_kv0.npy) > $O/gpu3.log 2>&1 &
wait" < /dev/null
$D/venv-dsim/bin/python gradcheck.py compare $O/check $O/gradcheck.json > $O/gradcheck.log 2>&1
echo "end $(date +%T)"
grep -h "^RESULT" $O/gpu*.log | cut -c1-500
cat $O/gradcheck.log
