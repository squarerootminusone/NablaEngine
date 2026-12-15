#!/usr/bin/env bash
# Publish https://paulm.ist/NablaEngine/ (GitHub Pages, branch gh-pages): index.html at the root, built by
# parity/report/status.py, and under validation/ the nabla session's tracker with every scene's clips (its
# nabla/report/preview.py site). Either part can be published without the other's build: the part not given is kept
# as gh-pages has it.
#
#   tools/publish_status.sh                                   # rebuild index.html, keep validation/
#   tools/publish_status.sh --validation DIR                  # also replace validation/ with the built tracker DIR
#   tools/publish_status.sh --validation DIR --no-status      # only validation/
#
# gh-pages is always one commit (clips would pile up in history otherwise). The push is a force push with a lease on
# the commit this script started from, so two publishes at once cannot drop each other's part: the later one fails
# and is simply rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
VAL=""; STATUS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --validation) VAL="$2"; shift 2 ;;
    --no-status) STATUS=0; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
[ -z "$VAL" ] || [ -f "$VAL/index.html" ] || { echo "$VAL has no index.html"; exit 1; }
URL="$(git remote get-url origin)"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git -C "$T" init -q
OLD=""
if git -C "$T" fetch -q "$URL" gh-pages 2>/dev/null; then
  OLD=$(git -C "$T" rev-parse FETCH_HEAD)
  git -C "$T" checkout -q FETCH_HEAD
fi
if [ "$STATUS" = 1 ]; then
  python3 parity/report/status.py
  cp parity/report/site/index.html "$T/index.html"
fi
if [ -n "$VAL" ]; then
  rm -rf "$T/validation"; mkdir -p "$T/validation"
  rsync -a --exclude .git --exclude .DS_Store "$VAL/" "$T/validation/"
fi
touch "$T/.nojekyll"
git -C "$T" checkout -q --orphan publish
git -C "$T" add -A
git -C "$T" -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" \
  commit -qm "status page at main $(git rev-parse --short main)$([ -n "$VAL" ] && echo ", validation from $(git -C "$VAL" rev-parse --short HEAD 2>/dev/null || basename "$VAL")")"
if [ -n "$OLD" ]; then
  git -C "$T" push -q --force-with-lease="refs/heads/gh-pages:$OLD" "$URL" publish:refs/heads/gh-pages
else
  git -C "$T" push -q "$URL" publish:refs/heads/gh-pages
fi
echo "published: index.html $([ "$STATUS" = 1 ] && echo rebuilt || echo kept), validation/ $([ -n "$VAL" ] && echo replaced || echo kept)"
