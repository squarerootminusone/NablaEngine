#!/bin/bash
# The venvs of diffsim_mjwpo.sbatch, all on capstor (iopsstor stalled reads of some venv files for minutes on 21 Dec):
#   venv-mjwfix   etaoxing/mujoco_warp 4af093f (google-deepmind/mujoco_warp#1535 at 357a75d + etaoxing/mujoco_warp#1)
#   venv-mjwpo    the same tree with NablaPO 0.1.1's patches/mujoco_warp 0001-0004 (as its scripts/setup_mujoco_warp.sh),
#                 the tree hash checked against its tree.sha256; both with NablaPO's pins, warp-lang 1.18.0, mujoco 3.17.0
#   venv-mjw1535  the head of #1535 (etaoxing/mujoco_warp 87e99b4) with warp-lang 1.20.0 and mujoco 4.2.0
#   venv-ref      mujoco 4.2.0 and numpy: make_notendon.py and gradcheck.py
# Run on a login node: bash install_cap.sh; then copy parity/bench_diffsim to $C/code.
set -eu
C=/capstor/scratch/cscs/$USER/diffsim-bench-20261221; mkdir -p $C/src $C/bin $C/logs $C/out
export UV_CACHE_DIR=$C/uvcache UV_PYTHON_INSTALL_DIR=$C/uvpy
UV=$C/bin/uv
if [ ! -x $UV ]; then
  curl -sSfL https://github.com/astral-sh/uv/releases/download/0.9.18/uv-aarch64-unknown-linux-gnu.tar.gz | tar xz -C $C/bin --strip-components 1
fi
$UV python install -q 3.12
cd $C/src
[ -d etx.git ] || git clone -q --bare --filter=blob:none https://github.com/etaoxing/mujoco_warp.git etx.git
git -C etx.git fetch -q origin pull/1/head
[ -d nablapo ] || git clone -q https://github.com/sailab-ai/NablaPO.git nablapo
git -C nablapo -c advice.detachedHead=false checkout -q e5ff5c1
H=4af093f02a3f48f0009ca7c916674b928136f310
for t in mjwfix mjwpo; do rm -rf $t; mkdir $t; git -C etx.git archive $H | tar -x -C $t; done
(cd mjwpo && for p in ../nablapo/patches/mujoco_warp/000*.diff; do git apply "$p"; done)
want=$(grep -v '^#' nablapo/patches/mujoco_warp/tree.sha256 | head -1)
got=$(cd mjwpo && find mujoco_warp -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -d' ' -f1)
echo "patched tree: $got (NablaPO: $want)"; [ "$got" = "$want" ]
for t in mjwfix mjwpo; do
  v=$C/venv-$t
  [ -x $v/bin/python ] || $UV venv -q $v --python 3.12
  $UV pip install -q --python $v/bin/python "warp-lang==1.18.0" "mujoco==3.17.0" absl-py "etils[epath]" numpy
  $UV pip install -q --python $v/bin/python --no-deps $C/src/$t
  $v/bin/python -c "import mujoco, warp, mujoco_warp; print('$t', mujoco.__version__, warp.__version__, mujoco_warp.__file__)"
done
v=$C/venv-ref
[ -x $v/bin/python ] || $UV venv -q $v --python 3.12
$UV pip install -q --python $v/bin/python "mujoco==4.2.0" numpy
$v/bin/python -c "import mujoco, numpy; print('ref', mujoco.__version__, numpy.__version__)"
v=$C/venv-mjw1535
[ -x $v/bin/python ] || $UV venv -q $v --python 3.12
$UV pip install -q --python $v/bin/python "warp-lang==1.20.0" "mujoco==4.2.0" absl-py "etils[epath]" numpy
$UV pip install -q --python $v/bin/python --no-deps \
  "mujoco-warp @ git+https://github.com/etaoxing/mujoco_warp.git@87e99b42ed4708cd7728d00b6d48e64f1a138367"
$v/bin/python -c "import mujoco, warp, mujoco_warp; print('mjw1535', mujoco.__version__, warp.__version__)"
echo INSTALL-DONE
