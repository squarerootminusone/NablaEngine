#!/usr/bin/env bash
# Copy the step chain from the supermimic nabla/ checkout into parity/hoi (the nabla session still develops it there)
# and commit, recording the source commit.
# Usage: tools/sync_parity.sh [path to supermimic-nabla checkout] [commit]
# With a commit, that commit's nabla/hoi is exported by git archive (the checkout's working tree is not read).
set -euo pipefail
cd "$(dirname "$0")/.."
R="${1:-${SUPERMIMIC_NABLA:?pass path to supermimic-nabla checkout or set SUPERMIMIC_NABLA}}"
N="$R/nabla"
if [ -n "${2:-}" ]; then
  SRC=$(git -C "$R" rev-parse --short "$2")
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  git -C "$R" archive "$SRC" nabla/hoi | tar -x -C "$T"
  N="$T/nabla"
else
  SRC=$(git -C "$N" rev-parse --short HEAD)
fi
rsync -a --delete --exclude __pycache__ --exclude prof --exclude SOURCE_COMMIT "$N/hoi/" parity/hoi/
echo "$SRC" > parity/hoi/SOURCE_COMMIT
git add -A parity/hoi
git diff --cached --quiet && { echo "parity/hoi already at $SRC"; exit 0; }
git commit -qm "parity: step chain from supermimic nabla/hoi at $SRC"
echo "synced parity/hoi to $SRC"
