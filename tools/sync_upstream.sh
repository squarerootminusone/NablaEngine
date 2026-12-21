#!/usr/bin/env bash
# Merge sailab-ai/NablaEngine main into our main. Our README.md is kept (.gitattributes: merge=ours); upstream's goes to
# docs/upstream-README.md. Then run parity if the merge touched engine code, and tools/push_mirrors.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(git branch --show-current)" = main ] || { echo "check out main first"; exit 1; }
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/sailab-ai/NablaEngine.git
git config merge.ours.driver true   # the driver .gitattributes names; per clone, so set it every time
git fetch -q upstream
N=$(git rev-list --count main..upstream/main)
[ "$N" = 0 ] && { echo "main already has all of upstream"; exit 0; }
U=$(git rev-parse --short upstream/main)
git merge --no-ff upstream/main -m "Sync with sailab-ai/NablaEngine main ($U)"
M=$(git rev-parse HEAD)
git show upstream/main:README.md > docs/upstream-README.md
git add docs/upstream-README.md
git diff --cached --quiet || git commit -qm "docs: upstream README at $U"
echo "merged $N upstream commits ($U)"
C=$(git diff --name-only "$M^1" "$M" -- src | grep -v -e '^src/nablaengine/metal/' -e '^src/nablaengine/mlx_ffi.py$' || true)
if [ -n "$C" ]; then echo "engine code changed, run the parity chain (25% first) before pushing:"; echo "$C"
else echo "no CUDA engine code changed; push with tools/push_mirrors.sh"; fi
