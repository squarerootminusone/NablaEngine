#!/bin/bash
#SBATCH --job-name=diffsim-mjwpo
#SBATCH --account=ab037
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:10:00
#SBATCH --output=/capstor/scratch/cscs/%u/diffsim-bench-20261221/logs/%x-%j.out
# MuJoCo Warp as NablaPO 0.1.1 trains through it (bench_mjwarp_pr.py MJW_PR=nablapo: etaoxing/mujoco_warp 4af093f with
# NablaPO's patches 0001-0004 and its training switches) and the same tree without the patches (MJW_PR=1535fix). Their
# backward refuses tendons, and the scene has one (the inert pad's), so: the scene itself, forward at 1,024 and 4,096
# worlds and the gradient's refusal; then the scene without the tendon (make_notendon.py, a side note) forward and
# gradient at both sizes and the 16-world gradient check against MuJoCo C on that scene.
#   GPU 0  #1535 + fixes;  GPU 1  NablaPO patch;  GPU 2  the check's gradients (both trees, and the NablaPO patch with
#   MJW_CLAMP_KV_FIX=1);  GPU 3  MuJoCo C's references for the check (CPU), the NablaPO patch with MJW_CLAMP_KV_FIX=1
#   at 1,024 worlds, and the head of #1535 (87e99b4, as in diffsim_mjwpr.sbatch) on the tendon-free scene: its check
#   gradient and its forward and gradient at 1,024 worlds.
# Everything lives on capstor (D below: the code, the venvs, the kernel caches, the output): on 21 Dec iopsstor stalled
# reads of some of the venvs' files for minutes (cl_sync_io_wait), and the venvs and Warp caches are copied to /dev/shm
# besides. Inputs (install_cap.sh): venv-mjwfix and venv-mjwpo (the trees with NablaPO's pins, warp-lang 1.18.0 and
# mujoco 3.17.0), venv-mjw1535 (the head of #1535, 87e99b4, Warp 1.20.0, MuJoCo 4.2.0) and venv-ref (mujoco 4.2.0, the
# MuJoCo C of the earlier rounds' references); code/ = parity/bench_diffsim.
#   cbatch --cluster CSCS ... diffsim_mjwpo.sbatch
set -u
D=/capstor/scratch/cscs/$USER/diffsim-bench-20261221
O=$D/out/mjwpo-$SLURM_JOB_ID; mkdir -p $O/check
cat > $O/steps.sh <<EOS
set -u
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
L=/dev/shm/\$USER-mjwpo-$SLURM_JOB_ID; mkdir -p \$L
for t in mjwfix mjwpo mjw1535; do cp -a $D/venv-\$t \$L/ & mkdir -p \$L/warp_\$t; cp -a $D/cache/warp_\$t/. \$L/warp_\$t/ 2>/dev/null & done; wait
echo "\$(date +%H:%M:%S) staged \$(du -sh \$L | cut -f1) in \$L"
cd $D/code
X=$D/code/p2p_sharpa_iiwa_notendon.xml; $D/venv-ref/bin/python make_notendon.py
gpu() { local g=\$1; shift; for c in "\$@"; do echo "\$(date +%H:%M:%S) GPU \$g: \$c"; CUDA_VISIBLE_DEVICES=\$g timeout 200 taskset -c \$((72 * g))-\$((72 * g + 71)) bash -c "\$c" < /dev/null; done; }
pr() { echo "MJW_PR=\$1 \${3:-} WARP_CACHE_PATH=\$L/warp_\$4 \$L/venv-\$4/bin/python bench_mjwarp_pr.py \$2"; }
A0=(); A1=()
for n in 1024 4096; do
  A0+=("\$(pr 1535fix "$O/res.jsonl --worlds \$n --mode fwd --min-s 3" "" mjwfix)"); A1+=("\$(pr nablapo "$O/res.jsonl --worlds \$n --mode fwd --min-s 3" "" mjwpo)")
done
A0+=("\$(pr 1535fix "$O/res.jsonl --worlds 1024 --mode grad --min-s 3" "" mjwfix)"); A1+=("\$(pr nablapo "$O/res.jsonl --worlds 1024 --mode grad --min-s 3" "" mjwpo)")
for n in 1024 4096; do for md in fwd grad; do
  A0+=("\$(pr 1535fix "$O/res_nt.jsonl --worlds \$n --mode \$md --min-s 3" BENCH_XML=\$X mjwfix)"); A1+=("\$(pr nablapo "$O/res_nt.jsonl --worlds \$n --mode \$md --min-s 3" BENCH_XML=\$X mjwpo)")
done; done
C="$O/check.jsonl --worlds 16 --mode grad --min-s 1 --dump $O/check"
A2=("\$(pr 1535fix "\$C/mjw1535fix.npy" BENCH_XML=\$X mjwfix)" "\$(pr nablapo "\$C/mjwnablapo.npy" BENCH_XML=\$X mjwpo)" "\$(pr nablapo "\$C/mjwnablapo_kv1.npy" "BENCH_XML=\$X MJW_CLAMP_KV_FIX=1" mjwpo)")
A3=("BENCH_XML=\$X $D/venv-ref/bin/python gradcheck.py ref $O/check" "\$(pr nablapo "$O/res_nt.jsonl --worlds 1024 --mode grad --min-s 3" "BENCH_XML=\$X MJW_CLAMP_KV_FIX=1" mjwpo)"
    "\$(pr 1535 "\$C/mjw1535head.npy" BENCH_XML=\$X mjw1535)" "\$(pr 1535 "$O/res_nt.jsonl --worlds 1024 --mode fwd --min-s 3" BENCH_XML=\$X mjw1535)"
    "\$(pr 1535 "$O/res_nt.jsonl --worlds 1024 --mode grad --min-s 3" BENCH_XML=\$X mjw1535)")
gpu 0 "\${A0[@]}" > $O/gpu0.log 2>&1 &
gpu 1 "\${A1[@]}" > $O/gpu1.log 2>&1 &
gpu 2 "\${A2[@]}" > $O/gpu2.log 2>&1 &
gpu 3 "\${A3[@]}" > $O/gpu3.log 2>&1 &
wait
$D/venv-ref/bin/python gradcheck.py compare $O/check $O/gradcheck.json > $O/gradcheck.log 2>&1
for t in mjwfix mjwpo mjw1535; do cp -an \$L/warp_\$t/. $D/cache/warp_\$t/ 2>/dev/null; done
rm -rf \$L
EOS
echo "start $(date +%H:%M:%S) out $O"
srun --nodes=1 --ntasks=1 --cpus-per-task=288 --cpu-bind=none bash $O/steps.sh < /dev/null
echo "end $(date +%H:%M:%S)"
grep -h RESULT $O/gpu*.log | cut -c1-300
cat $O/gradcheck.log
