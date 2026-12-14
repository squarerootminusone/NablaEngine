#!/usr/bin/env bash
# Copy the step chain from the supermimic nabla/ checkout into parity/hoi (the nabla session still develops it there)
# and commit, recording the source commit. Usage: tools/sync_parity.sh [path to supermimic-nabla checkout]
set -euo pipefail
cd "$(dirname "$0")/.."
N="${1:-$HOME/Documents/source/supermimic-ew/upstream/supermimic-nabla}/nabla"
SRC=$(git -C "$N" rev-parse --short HEAD)
rsync -a --delete --exclude __pycache__ --exclude prof --exclude SOURCE_COMMIT "$N/hoi/" parity/hoi/
echo "$SRC" > parity/hoi/SOURCE_COMMIT
git add -A parity/hoi
git diff --cached --quiet && { echo "parity/hoi already at $SRC"; exit 0; }
git commit -qm "parity: step chain from supermimic nabla/hoi at $SRC"
echo "synced parity/hoi to $SRC"
