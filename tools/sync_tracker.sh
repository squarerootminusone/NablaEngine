#!/usr/bin/env bash
# Copy the nabla session's validation data (nabla/report/tracker.json of a supermimic commit) into parity/report/.
# Usage: tools/sync_tracker.sh <commit> [path to supermimic-nabla checkout]
set -euo pipefail
cd "$(dirname "$0")/.."
C="${1:?commit}"; R="${2:-${SUPERMIMIC_NABLA:?pass path to supermimic-nabla checkout or set SUPERMIMIC_NABLA}}"
git -C "$R" show "$C:nabla/report/tracker.json" > parity/report/tracker.json
python3 -c "import json; t=json.load(open('parity/report/tracker.json')); print(len(t['rows']), 'scenes,', len(t['steps']), 'steps, updated', t['updated'])"
git add parity/report/tracker.json
git commit -qm "tracker.json from supermimic $(git -C "$R" rev-parse --short "$C")" && echo committed
