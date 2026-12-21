#!/usr/bin/env bash
# Portable MuJoCo C parity runner for any Linux + NVIDIA CUDA GPU machine.
#
# Examples:
#   bash parity/run_parity.sh                                  # steps 1-2 validate on 1 GPU
#   MODE=validate STEPS="1 2 3" GPUS=1 JOBS=4 bash parity/run_parity.sh
#   MODE=gradcheck STEPS="$(seq 1 46)" GPUS=4 JOBS=8 WIN=16 bash parity/run_parity.sh
#
# Environment variables:
#   MODE          validate (default) or gradcheck
#   STEPS         space-separated step numbers (default: "1 2"; use "$(seq 1 46)" for full chain)
#   WIN           worlds per scene for steps >= 3 (default: 16)
#   GPUS          number of GPUs to use (default: auto-detected via nvidia-smi, fallback 1)
#   JOBS          concurrent scenes per GPU (default: 4)
#   TLIM          wall-clock budget in seconds (default: 3600)
#   DK_FP64       1 for float64 (default), 0 for float32
#   OUT_DIR       output root (default: $REPO/parity/out/<sha12>-fp<fp64>-w<win>)
#   MATCH         optional substring filter on scene names
#   PYTHON        python interpreter (default: python3)
#   HOI_ASSETS / HOI_DATA4 / HOI_DATA5 / HOI_MPC43  optional external dataset directories
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
MODE="${MODE:-validate}"
STEPS="${STEPS:-1 2}"
WIN="${WIN:-16}"
if [ -z "${GPUS:-}" ]; then
  GPUS="$(nvidia-smi --list-gpus 2>/dev/null | wc -l | tr -d ' ')"
  [ "${GPUS:-0}" -gt 0 ] || GPUS=1
fi
JOBS="${JOBS:-4}"
TLIM="${TLIM:-3600}"
SHA="$(git -C "$REPO" rev-parse --short=12 HEAD 2>/dev/null || echo local)"

export PYTHONPATH="$REPO/src:$REPO/parity${PYTHONPATH:+:$PYTHONPATH}"
export DK_FP64="${DK_FP64:-1}"
export DK_CCD_DOUBLE="${DK_CCD_DOUBLE:-1}"
export DK_FOREST_FREE_GYRO="${DK_FOREST_FREE_GYRO:-1}"
export DK_FOREST_CCD_COOP="${DK_FOREST_CCD_COOP:-1}"
export DK_CACHE_DIR="${DK_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/nablaengine/dk-$SHA-fp$DK_FP64}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOI_ENGINE_CHUNK="${HOI_ENGINE_CHUNK:-512}"
export HOI_CHUNK="${HOI_CHUNK:-512}"

OUT_ROOT="${OUT_DIR:-$REPO/parity/out/$SHA-fp$DK_FP64-w$WIN${TAG:+-$TAG}}"
OUT="$OUT_ROOT/$MODE"
mkdir -p "$OUT"
export PARITY_TIMES="${PARITY_TIMES:-$OUT_ROOT/times}"

FLAGS=()
if [ "$MODE" = validate ]; then
  FLAGS=(--iterations 200 --tolerance 0 --ls-iterations 50 --ccd-iterations 200 --ccd-tolerance 1e-10)
fi
MATCH_ARGS=()
[ -n "${MATCH:-}" ] && MATCH_ARGS=(--match "$MATCH")

cd "$REPO/parity"
echo "parity: sha=$SHA mode=$MODE fp64=$DK_FP64 gpus=$GPUS jobs=$JOBS win=$WIN steps=\"$STEPS\" out=$OUT"
"$PYTHON" runall.py "$MODE" \
  --steps "$STEPS" \
  --out "$OUT" \
  --gpus "$GPUS" \
  --jobs "$JOBS" \
  --tlim "$TLIM" \
  --worlds "$WIN" \
  "${MATCH_ARGS[@]}" \
  -- "${FLAGS[@]}"

"$PYTHON" summarize.py "$OUT" "$SHA"
